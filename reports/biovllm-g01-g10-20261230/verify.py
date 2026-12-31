"""Check the six sealed client captures, offline, with the repository under review."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WINDOWS = ("idle/off", "idle/on", "real/off", "real/on")
PROTOCOL = ("protocol/controlled", "protocol/protocol-noisy")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def require(value, field):
    if not value:
        raise ValueError(field)


def restore(dest):
    manifest = read(HERE / "manifest.json")
    archive = HERE / "client.zip"
    require(digest(archive) == manifest["archive"]["sha256"], "client.zip")
    files = manifest["files"]
    with ZipFile(archive) as z:
        require(sorted(z.namelist()) == sorted(files), "member inventory")
        for name, entry in files.items():
            path = (dest / name).resolve()
            require(path.is_relative_to(dest) and not path.exists(), name)
            require(z.getinfo(name).file_size == entry["bytes"], name)
            data = z.read(name)
            require(hashlib.sha256(data).hexdigest() == entry["sha256"], name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


def check(dest):
    sys.path.insert(0, str(ROOT / "tests"))
    from bio_embeddings_review import review

    seals = read(dest / "receipts.json")
    require(set(seals) == set(WINDOWS), "four receipts")
    source = dest / "public.json"
    require(
        digest(dest / "reference.json") == read(source)["reference_sha256"], "reference"
    )
    require(
        digest(dest / "oracle.py") == read(dest / "reference.json")["script"], "oracle"
    )
    frozen = (dest / "frozen.txt").read_text().strip()
    for name in PROTOCOL:
        seals[name] = digest(dest / name / "seal.json")

    checked = {}
    for name, seal in seals.items():
        spec = source if name in WINDOWS else dest / "protocol/controlled.json"
        row = review(dest / name, seal, spec)
        require(not row["differences"], (name, row["differences"]))
        require(row["coverage"]["completed"] and row["coverage"]["input_binding"], name)
        diag = row["diagnostics"]
        if name in WINDOWS:
            require(row["plan"] == frozen and not diag["distorted"], name)
            require(diag["idle"] == name.startswith("idle/"), name)
            require(diag["observe"] == name.endswith("/on"), name)
            require(diag["wake"]["observed"] == diag["wake"]["planned"] == 8, name)
            samples = diag["samples"]
            require(
                samples["observed"]
                == samples["planned"]
                == (129 if diag["observe"] else 0),
                name,
            )
            if not diag["idle"]:
                counts = row["counts"]
                require(
                    counts["planned_results"] == counts["on_time_unique"] == 8, name
                )
                require(counts["group_count"] == counts["complete_groups"] == 4, name)
                require(counts["total_device_time"] is None, name)
        else:
            require(
                diag["planned"] == 13
                and diag["attempts_sent"] == diag["terminal_rows"] == 14,
                name,
            )
            require(diag["distorted"] == (name == PROTOCOL[1]), name)
        checked[name] = row

    normal, noisy = (checked[k] for k in PROTOCOL)
    require(normal["counts"] == noisy["counts"], "protocol counts")
    require(
        normal["diagnostics"]["terminal_by_reason"]
        == noisy["diagnostics"]["terminal_by_reason"],
        "terminal reasons",
    )
    monitor = noisy["diagnostics"]["monitoring"]
    require(
        monitor["skipped_ticks"] == 1 and monitor["affected_attempts"],
        "receive overlap",
    )
    require(noisy["diagnostics"]["scope"] == "diagnostic_only", "scope")
    require(
        not any(k.startswith("vllm_hust_benchmark") for k in sys.modules),
        "product imported during audit",
    )

    sys.path.insert(0, str(ROOT / "src"))
    from vllm_hust_benchmark.bio_embeddings.cli import verify

    for name, seal in seals.items():
        require(verify(dest / name, seal)["replay"] == "identical", name)
        row = checked[name]
        print(name, row["diagnostics"]["scope"], row.get("counts", {}))


if __name__ == "__main__":
    if not (sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise SystemExit("Use python -IBS verify.py")
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        restore(root)
        check(root)
