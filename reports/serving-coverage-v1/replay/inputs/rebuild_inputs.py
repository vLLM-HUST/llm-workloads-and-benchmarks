"""Rebuild six text-only serving inputs offline, from user-supplied originals."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import zipfile


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, expected):
    check(path.is_file(), f"Missing original: {path.name}")
    data = path.read_bytes()
    check(digest(data) == expected, f"SHA-256 mismatch: {path.name}")
    return data


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def bbh(data, _source, _folder, _path):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        files = sorted(
            p for p in archive.namelist() if "/bbh/" in p and p.endswith(".json")
        )
        check(len(files) == 27, "Expected 27 BBH files")
        return [
            row["input"]
            for p in files
            for row in json.loads(archive.read(p))["examples"]
        ]


def member(data, source, key=None):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        result = archive.read(source["member"], pwd=key)
    check(digest(result) == source["member_sha256"], "Archive member SHA-256 mismatch")
    return result


def bfcl(data, source, _folder, _path):
    prompts = []
    for line in member(data, source).splitlines():
        row = json.loads(line)
        [[message]] = row["question"]
        check(message["role"] == "user" and row["function"], "Unexpected BFCL fields")
        prompts.append(
            "Available functions:"
            + "\n"
            + compact(row["function"])
            + "\n\n"
            + message["content"]
        )
    return prompts


def gpqa(data, source, folder, _path):
    readme = verified(folder / source["readme_file"], source["readme_sha256"])
    tick = chr(96)
    match = re.search(
        r"password: " + tick + "([^" + tick + "]+)" + tick, readme.decode(), re.I
    )
    check(match, "Expected public archive instructions in the upstream README")
    raw_csv = member(data, source, match.group(1).encode())
    prompts = []
    for i, row in enumerate(csv.DictReader(io.StringIO(raw_csv.decode("utf-8-sig")))):
        answers = [row["Correct Answer"]] + [
            row[f"Incorrect Answer {j}"] for j in range(1, 4)
        ]
        random.Random(i).shuffle(answers)
        choices = "\n".join(
            f"{letter}. {option}" for letter, option in zip("ABCD", answers)
        )
        prompts.append(row["Question"] + "\n\n" + choices)
    return prompts


def parquet(path, sql):
    try:
        import duckdb
    except ImportError:
        try:
            import _duckdb as duckdb
        except ImportError:
            raise ValueError("Install duckdb==1.4.4 to read Parquet inputs") from None
    with duckdb.connect(
        ":memory:", config={"threads": "1", "autoinstall_known_extensions": "false"}
    ) as db:
        return db.execute(sql, [str(path.resolve())]).fetchall()


def livecodebench(_data, _source, _folder, path):
    rows = parquet(
        path,
        """
        SELECT question_content, starter_code, function_name, test
        FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number
    """,
    )
    prompts = []
    for question, starter, name, test in rows:
        [case] = json.loads(test)
        check(case["testtype"] == "functional", "Unexpected test type")
        prompts.append(
            question
            + "\n\nStarter code:"
            + "\n"
            + starter
            + "\n\nPredict the output of "
            + name
            + " for this input:"
            + "\n"
            + case["input"]
            + "\nReturn the output only."
        )
    return prompts


def structeval(_data, _source, _folder, path):
    rows = parquet(
        path,
        """
        SELECT query FROM read_parquet(?, file_row_number=true)
        WHERE input_type='Text' AND NOT rendering ORDER BY file_row_number
    """,
    )
    return [query for (query,) in rows]


def references(value):
    if isinstance(value, list):
        for item in value:
            yield from references(item)
    elif isinstance(value, dict):
        for name, item in value.items():
            if name in {"$ref", "$dynamicRef", "$recursiveRef"} and isinstance(
                item, str
            ):
                yield item
            yield from references(item)


def schemastore(data, _source, _folder, _path):
    drafts = {
        "http://json-schema.org/draft-07/schema#",
        "https://json-schema.org/draft/2020-12/schema",
    }
    instruction = "Generate a JSON instance that satisfies the following JSON Schema. Return only the JSON instance.\n"
    prompts = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        files = sorted(
            p
            for p in archive.namelist()
            if "/src/schemas/json/" in p and p.endswith(".json")
        )
        check(len(files) == 1006, "Expected 1006 schema files")
        for p in files:
            raw = archive.read(p)
            if len(raw) > 16000:
                continue
            obj = json.loads(raw)
            if obj.get("$schema") not in drafts:
                continue
            if any(not ref.startswith("#") for ref in references(obj)):
                continue
            prompts.append(instruction + raw.decode("utf-8-sig"))
    return prompts


BUILD = {
    "bbh": bbh,
    "bfcl-v4": bfcl,
    "gpqa": gpqa,
    "livecodebench-test-generation": livecodebench,
    "schemastore": schemastore,
    "structeval": structeval,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--originals",
        type=Path,
        required=True,
        help="Folder containing the named originals",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Local private output folder"
    )
    parser.add_argument(
        "--only", nargs="+", choices=list(BUILD), help="Defaults to all six datasets"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Recompute and compare with existing JSONL",
    )
    args = parser.parse_args()
    sources = json.loads(Path(__file__).with_name("sources.json").read_bytes())
    outputs = {}
    for key in args.only or BUILD:
        source = sources[key]
        path = args.originals / source["file"]
        data = verified(path, source["source_sha256"])
        pool = BUILD[key](data, source, args.originals, path)
        check(
            len(pool) == source["pool_size"], f"{key}: unexpected selection pool size"
        )
        picks = random.Random(0).sample(range(len(pool)), 200)
        items = [pool[i] for i in picks]
        check(
            len(set(items)) == source["count"] == 200,
            f"{key}: duplicate or missing requests",
        )
        check(
            all(isinstance(p, str) and p.strip() for p in items),
            f"{key}: invalid prompt",
        )
        blob = "".join(compact({"prompt": p}) + "\n" for p in items).encode("utf-8")
        check(
            len(blob) == source["output_bytes"], f"{key}: unexpected output byte count"
        )
        check(
            digest(blob) == source["output_sha256"], f"{key}: rebuilt SHA-256 mismatch"
        )
        dst = args.out / f"{key}.jsonl"
        if args.check_only or dst.exists():
            check(
                verified(dst, source["output_sha256"]) == blob,
                f"{key}: output mismatch",
            )
        outputs[dst] = blob

    if not args.check_only:
        args.out.mkdir(parents=True, exist_ok=True)
    for dst, blob in outputs.items():
        if not args.check_only and not dst.exists():
            with dst.open("xb") as stream:
                stream.write(blob)
        check(dst.read_bytes() == blob, f"{dst.name}: readback mismatch")
        print(f"OK  {dst.name}  200  {len(blob)}  {digest(blob)}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        raise SystemExit(str(exc)) from None
