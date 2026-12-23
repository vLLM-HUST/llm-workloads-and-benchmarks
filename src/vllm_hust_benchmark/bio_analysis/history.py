"""Portable timing evidence. Full tensor replay is done once by bio_history."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import shutil

from ..bio_acquire import hashes, require, save
from ..bio_catalog import digest, fingerprint
from ..bio_registry import read_document as read
from ..bio_history import historical_matrix, historical_row, exclusions
from ..bio_special import project
from .evidence import child, member, index, publishing


def export(root, archives, destination, pilots):
    """Write original request clocks, gate records and timeline, without copying model tensors."""
    with publishing(destination, [archives, *pilots]) as stage:
        # The original writer expects a fresh directory.
        data = stage / "tables"
        totals = historical_matrix(root, archives, data, pilots)
        for f in data.iterdir():
            f.rename(stage / f.name)
        data.rmdir()
        traces = stage / "traces"
        timeline = []

        def copy(src, rel, expected=None):
            target = child(traces, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
            if expected:
                require(
                    digest(target) == expected, f"Trace changed while exporting {rel}"
                )
            return target

        for name in ("regression_matrix.json", "model_task_coverage.json"):
            rel = Path("docs/benchmark") / name
            copy(root / rel, rel)
        for entry in read(stage / "special.json")["items"]:
            path = entry["path"]
            copy(child(root, path), path, entry["sha256"])
        for meta in read(stage / "archives.json"):
            name = member(meta["archive"])
            folder = child(archives, name)
            receipt = copy(
                folder / "result.json", name + "/result.json", meta["receipt_sha256"]
            )
            for item in read(receipt)["evidence"]:
                rel = item["path"]
                if rel in (
                    "manifest.json",
                    "summary.json",
                    "suite.json",
                    "report.md",
                    "device.json",
                    "registry.json",
                ) or Path(rel).name in ("requests.jsonl", "comparison.json"):
                    copy(child(folder, rel), name + "/" + rel, item["sha256"])
            timeline.append(
                dict(
                    run=name,
                    start=meta["started"],
                    status="accepted" if meta["group"] else "superseded",
                    trace=name + "/result.json",
                )
            )
        for item in read(stage / "other_runs.json"):
            name = member(item["id"])
            base = "other/" + name + "/"
            if item["evidence"] == "manifest.json":
                src = child(archives, name) / "manifest.json"
                if item["result_sha256"]:
                    copy(
                        src.parent / "result.json",
                        base + "result.json",
                        item["result_sha256"],
                    )
                stamp = src
            else:
                matches = [
                    child(p.parent, item["evidence"])
                    for p in pilots
                    if Path(item["evidence"]).parts[0] == p.name
                ]
                require(len(matches) == 1, "Ambiguous pilot path")
                src = matches[0]
                stamp = src.with_name("native.json")
                if stamp.exists():
                    copy(stamp, base + "native.json")
            path = base + src.name
            copy(src, path, item["sha256"])
            timeline.append(
                dict(
                    run=name,
                    status=item["status"],
                    start=read(stamp).get("started_at_utc") if stamp.exists() else None,
                    trace=path,
                    failed_requests=item.get("failed_requests"),
                )
            )
        save(
            stage / "timeline.json",
            sorted(timeline, key=lambda x: (x["start"] or "", x["run"])),
        )
        save(stage / "sealed.json", hashes(stage))
        audit(stage)
    return totals


def matches_history(entry, result, rows):
    """Accept the two recorded v1 float sums, never a tolerance or a mixed pair."""
    if all(entry[k] == value for k, value in result.items()):
        return True
    if any(
        entry[k] != value
        for k, value in result.items()
        if k not in {"active_s", "gap_share"}
    ):
        return False
    # Python 3.12 changed float sum. Older archives used left-to-right addition.
    elapsed = [
        (r["finished_ns"] - r["started_ns"]) / 1e6
        for r in rows
        if r["phase"] == "steady"
    ]
    sequential = 0.0
    for duration in elapsed:
        sequential += duration
    for total in (sequential, math.fsum(elapsed)):
        active = total / 1000
        if (entry["active_s"], entry["gap_share"]) == (
            active,
            1 - active / result["steady_window_s"],
        ):
            return True
    return False


def audit(folder):
    index(folder, read(folder / "sealed.json"), ["sealed.json"])
    traces = folder / "traces"
    docs = traces / "docs/benchmark"

    def load(name):
        return read(folder / (name + ".json"))

    archives = load("archives")
    matrix = load("matrix")
    receipt = load("receipt")
    require(
        digest(docs / "regression_matrix.json") == receipt["matrix_sha256"]
        and digest(docs / "model_task_coverage.json") == receipt["coverage_sha256"],
        "Changed historical definitions",
    )
    require(
        read(docs / "regression_matrix.json")["pr"]["archives"]
        == [r["archive"] for r in archives],
        "Missing archive",
    )
    require(project(traces) == load("special"), "Special comparisons differ")
    invalid = exclusions(docs)
    counts = Counter()
    identities = set()
    cases = {}
    for meta in archives:
        name = member(meta["archive"])
        d = traces / name
        require(
            digest(d / "result.json") == meta["receipt_sha256"], "Wrong archive receipt"
        )
        res = read(d / "result.json")
        require(res["passed"], "Unaccepted history")
        expected = {i["path"]: i["sha256"] for i in res["evidence"]}
        for path in d.rglob("*"):
            if path.is_file() and path != d / "result.json":
                require(
                    digest(path) == expected[path.relative_to(d).as_posix()],
                    "Changed history trace",
                )
        manifest = read(d / "manifest.json")
        cases[name] = (
            {c["id"]: c for c in manifest["resolved_cases"]},
            manifest["effective_protocol"],
        )
        records = defaultdict(list)
        for run in manifest["runs"]:
            if run["fault"]:
                continue
            for line in (
                (child(d, run["directory"]) / "requests.jsonl").read_text().splitlines()
            ):
                r = json.loads(line)
                require(r["status"] == "passed", "Failed historical call")
                records[r["case_id"]].append(r)
        details = {c["case_id"]: c for c in read(d / "summary.json")["cases"]}
        for entry in (e for e in matrix if e["archive"] == name):
            c = entry["case"]
            key = (entry["group"], entry["profile"], entry["task"], c)
            require(
                entry["group"] == meta["group"]
                and entry["configuration"] == manifest["suite_sha256"]
                and entry["id"] == fingerprint([name, entry["configuration"], *key]),
                "Inconsistent historic identity",
            )
            measured = records.pop(c)
            result = historical_row(details[c], measured, invalid[name, c])
            require(
                matches_history(entry, result, measured),
                "Reconstructed history differs",
            )
            if key[0]:
                identities.add(key)
            counts.update(
                rows=1,
                steady=entry["steady"],
                requests=entry["requests"],
                invalid=len(entry["invalid_ids"]),
                invalid_steady=entry["invalid_steady"],
            )
        require(not records, "Incomplete historical rows")
    counts.update(current=len(identities), archives=len(archives))
    require(
        len(matrix) == counts["rows"]
        and all(receipt[k] == v for k, v in counts.items()),
        "History totals differ",
    )
    for item in load("other_runs"):
        d = traces / "other" / member(item["id"])
        require(
            digest(d / Path(item["evidence"]).name) == item["sha256"], "Changed pilot"
        )
        if item.get("result_sha256"):
            require(
                digest(d / "result.json") == item["result_sha256"],
                "Changed acceptance record",
            )
    return cases


def connect(folder, core):
    """A measured case is only a link, never a replacement of the old measurement."""
    cases = audit(folder)

    def load(name):
        return read(folder / (name + ".json"))

    matrix = load("matrix")
    for row in matrix:
        k = (row["group"], row["profile"], row["task"], row["case"])
        current = core.get(k)
        if current is None:
            continue
        old, protocol = cases[row["archive"]]
        exact = current["resolved_sha256"] == fingerprint(old[row["case"]])
        match = protocol == current["protocol"]
        current["history"].append(
            dict(
                id=row["id"],
                archive=row["archive"],
                resolved_input_equal=exact,
                protocol_equal=match,
                performance_reused=False,
            )
        )
        row.update(
            target_retested=exact,
            target_case=row["case"],
            target_role=current["role"],
            target_trace=current["raw"],
            protocol_equal=match,
        )
    return dict(
        counts=load("receipt"),
        timings=matrix,
        archives=load("archives"),
        other_runs=load("other_runs"),
        timeline=load("timeline"),
        special=load("special"),
        seal=digest(folder / "sealed.json"),
    )
