"""Verify conditional jobs, ordered still images and permitted issue inputs without execution."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from .studio_decisions import TOKENIZER, TEMPLATE, restricted
from .studio_plan import canonical, decode, read, require, LIMIT
from .studio_plan_records import placement
from .studio_project_defaults import verify
from .studio_results import digest


def record(key, body, anchor, offset, **extra):
    ids = body["prompt_token_ids"]
    require(
        isinstance(ids, list)
        and ids
        and all(type(i) is int and 0 <= i < 2**32 for i in ids)
    )
    require(
        type(offset) is int
        and offset >= 0
        and anchor in ("run_start", "after_online_drain")
    )
    return dict(
        key=digest(key),
        payload_sha256=digest(body),
        anchor=anchor,
        offset_ms=offset,
        planned_ns=offset * 1000000 if anchor == "run_start" else None,
        input_tokens=len(ids),
        max_tokens=body["max_tokens"],
        **extra,
    )


def jobs(rows):
    info = placement(rows)
    require(info["requests"] == 90 and info["jobs"] == 4)
    out = []
    for r in rows:
        if r["kind"] == "online_request":
            require(r["anchor"] == "run_start")
            out.append(
                record(
                    r["request_id"], r["request"], r["anchor"], r["offset_ms"], job=None
                )
            )
        else:
            require(r["kind"] == "offline_job" and len(r["requests"]) == 4)
            j = r["job"]
            for member in r["requests"]:
                out.append(
                    record(
                        member["request_id"],
                        member["request"],
                        r["anchor"],
                        j["submitted_ms"],
                        job=digest(j["id"]),
                        deadline_offset_ms=j["deadline_ms"],
                    )
                )
    require(len(set(x["key"] for x in out)) == 90)
    return out


def frames(root, m, rows):
    from PIL import Image

    receipt = restricted(root, m, rows)
    require(receipt["scope"] == "vision_grid" and len(rows) == 1)
    r = rows[0]
    require(len(r["frames"]) == len(r["images"]) == len(r["slots"]))
    for path, frame in zip(r["images"], r["frames"], strict=True):
        with Image.open(BytesIO(read(root / path, LIMIT))) as im:
            require(
                im.format == "PNG"
                and im.size == (frame["width"], frame["height"]) == (960, 540)
            )
            require(
                sha256(im.convert("RGB").tobytes()).hexdigest() == frame["rgb_sha256"]
            )
    return [
        record(
            r["id"],
            r,
            "run_start",
            r["arrival_ms"],
            frames=len(r["frames"]),
            visual_tokens=r["visual_tokens"],
            processor_sha256=digest(m["processor"]),
        )
    ]


def render(m, positions):
    from llm_serving_workloads.studio import pro_material
    from tokenizers import Tokenizer

    require(m["origin"] == pro_material.ORIGIN and m["tokenizer"] == TOKENIZER)
    file = (
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots"
        / TOKENIZER["revision"]
        / "tokenizer.json"
    )
    raw = read(file.resolve(), LIMIT)
    require(sha256(raw).hexdigest() == TOKENIZER["sha256"])
    tokenizer = Tokenizer.from_buffer(raw)
    ids = {}
    for i, row in enumerate(pro_material.rows()):
        if i in positions:
            prompt = row["problem_statement"] + "\n\n" + row["requirements"]
            require("<|im_" not in prompt and "<|endoftext|>" not in prompt)
            ids[i] = tokenizer.encode(
                TEMPLATE[0] + prompt + TEMPLATE[1], add_special_tokens=False
            ).ids
    require(ids.keys() == positions)
    return ids


def issues(rows, tokens):
    require(
        len(rows) == len(tokens) == 8 and {r["ordinal"] for r in rows} == tokens.keys()
    )
    out = []
    for r in rows:
        i = r["ordinal"]
        require(r["request_id"] == f"pro-{i}" and len(tokens[i]) == r["input_tokens"])
        require(
            r["chunks"] == (r["input_tokens"] + 511) // 512 and r["max_tokens"] == 256
        )
        body = dict(prompt_token_ids=tokens[i], max_tokens=r["max_tokens"])
        out.append(
            record(
                r["request_id"], body, "run_start", r["arrival_ms"], chunks=r["chunks"]
            )
        )
    return out


def export(config_id, directory, allow_materials=False):
    require(allow_materials is True)
    root = Path(directory).absolute()
    identity = verify(config_id, root)
    raw = read(root / "manifest.json", 131072)
    require(sha256(raw).hexdigest() == identity["manifest_sha256"])
    m = decode(raw)
    mode = m["spec"]["mode"]
    require(mode in ("pro_pair", "visual_control_pair", "placement_pair"))
    groups = {}
    tokens = None
    for name, pin in sorted(m["files_sha256"].items()):
        if not name.endswith(".jsonl"):
            continue
        data = read(root / name, LIMIT)
        require(sha256(data).hexdigest() == pin)
        rows = list(map(decode, data.splitlines()))
        if mode == "placement_pair":
            entries = jobs(rows)
        elif mode == "visual_control_pair":
            entries = frames(root, m, rows)
        else:
            if tokens is None:
                tokens = render(m, {r["ordinal"] for r in rows})
            entries = issues(rows, tokens)
        groups[name] = dict(
            group_sha256=pin, records_sha256=digest(entries), records=entries
        )
    require(len(groups) == 2)
    return dict(
        schema="studio-special-roster/1",
        config_id=config_id,
        manifest_sha256=identity["manifest_sha256"],
        mode=mode,
        groups=groups,
        executed=False,
        scored=False,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_id")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--allow-materials", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    doc = export(args.config_id, args.directory, args.allow_materials)
    from importlib.resources import files

    raw = (
        files("llm_serving_workloads.studio")
        .joinpath("project-special-rosters-v1.json")
        .read_bytes()
    )
    require(
        sha256(raw).hexdigest()
        == "a3cc2d561b1cf539024956b783d0b20b9191472af456b5a4e803c1696acd19bb"
    )
    require(digest(doc) == decode(raw)[args.config_id]["digest"])
    with args.output.open("xb") as f:
        f.write(canonical(doc) + b"\n")
    print(
        canonical(
            dict(config_id=args.config_id, sha256=digest(doc), executed=False)
        ).decode()
    )
