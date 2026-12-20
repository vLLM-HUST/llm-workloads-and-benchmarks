"""Negative controls on copies of a complete calibration. No timings enter the study."""

from pathlib import Path
import shutil
import json
import tempfile
from ..bio_metrics import rebuild
from .evidence import index
from ..bio_catalog import digest as sha
from ..bio_acquire import require as check
from ..bio_registry import read_document as read


def encode(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False).encode() + b"\n"


def run(root, source):
    check(read(source / "plan.json")["mode"] == "stability", "Expected a calibration")
    rebuild(root, source)
    original = read(source / "sealed.json")
    index(source, original, ["sealed.json"])
    with tempfile.TemporaryDirectory() as d:
        dst = Path(d) / "work"
        output = Path(d) / "report"
        shutil.copytree(source, dst)
        first = dst / "launch-00"
        stream = first / "requests.jsonl"
        evidence = first / "comparison.json"
        lines = stream.read_bytes().splitlines(keepends=True)
        trials = []

        def exercise(name, src, content, message, reseal=True):
            backup = src.read_bytes()
            marker = dst / "sealed.json"
            src.write_bytes(content)
            if reseal:
                marker.write_bytes(
                    encode(original | {str(src.relative_to(dst)): sha(src)})
                )
            try:
                rebuild(root, dst, output)
            except ValueError as exc:
                check(
                    message in str(exc) and not output.exists(),
                    f"Unexpected error in {name}: {exc}",
                )
                trials.append(
                    dict(control=name, blocked=True, reason=str(exc), reindexed=reseal)
                )
            else:
                raise AssertionError("Expected rejection " + name)
            src.write_bytes(backup)
            shutil.copyfile(source / "sealed.json", marker)

        exercise(
            "damaged_index",
            stream,
            b"".join(lines) + b" ",
            "Sealed files changed",
            False,
        )
        exercise("missing_call", stream, b"".join(lines[1:]), "Incomplete launch")
        exercise(
            "duplicate_call",
            stream,
            b"".join([lines[1], *lines[1:]]),
            "Incorrect request order",
        )
        row = json.loads(lines[0])
        exercise(
            "negative_latency",
            stream,
            encode(row | {"finished_ns": row["started_ns"] - 1}) + b"".join(lines[1:]),
            "Invalid clock",
        )
        row["memory_before"]["pid"] += 1
        exercise(
            "different_process",
            stream,
            encode(row) + b"".join(lines[1:]),
            "Worker changed",
        )
        failed = read(evidence)
        failed["comparisons"][0]["metrics"][0]["passed"] = False
        exercise("failed_metric", evidence, encode(failed), "quality_failed")
        failed = read(evidence)
        failed["comparisons"][0]["metrics"][0]["scientific_output_valid"] = False
        exercise("invalid_output", evidence, encode(failed), "explicitly invalid")
        row = json.loads(lines[0])
        row["work"]["jobs"] += 1
        exercise(
            "inflated_jobs",
            stream,
            encode(row) + b"".join(lines[1:]),
            "Work counters differ",
        )
        index(source, original, ["sealed.json"])
        index(dst, original, ["sealed.json"])
    return dict(
        source=sha(source / "sealed.json"),
        mode="negative_controls_only",
        tests=trials,
        passed=True,
    )
