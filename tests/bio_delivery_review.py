"""Black-box review of synthetic fixtures. No imports from the product.

Run with an installed base wheel. The SQL and discrete device ticks are a
small-case test oracle only. They never run in a delivery command.
"""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "bio_delivery"


def write(path, data):
    path.write_bytes((json.dumps(data, sort_keys=True, indent=2) + "\n").encode())


def inputs(case, folder, reverse=False):
    """Split independent verdicts out of the handoff's compact row notation."""
    folder.mkdir()
    plan = dict(schema="bio.delivery-plan.v1", unit="tick", manifest=[])
    events = dict(schema="bio.delivery-events.v1", attempts=[], quality=[])
    for row in case["manifest"]:
        plan["manifest"].append(dict(row, arrival=0, criterion="independent-v1"))
    for row in case["attempts"]:
        events["attempts"].append({k: v for k, v in row.items() if k != "quality"})
        if row["quality"] != "unobserved":
            events["quality"].append(
                dict(
                    attempt=row["attempt"],
                    criterion="independent-v1",
                    verdict=row["quality"],
                )
            )
    if "allocations" in case:
        events["allocations"] = list(case["allocations"])
    if reverse:
        for rows in [
            plan["manifest"],
            events["attempts"],
            events["quality"],
            events.get("allocations", []),
        ]:
            rows.reverse()
    write(folder / "plan.json", plan)
    events["plan_sha256"] = hashlib.sha256(
        (folder / "plan.json").read_bytes()
    ).hexdigest()
    write(folder / "events.json", events)


def oracle(case):
    """Derive key quantities from original rows, before the CLI transformation."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE plan (id TEXT PRIMARY KEY, team TEXT, due INTEGER);
            CREATE TABLE observation (id TEXT, finish INTEGER, eligible INTEGER, leak INTEGER);
            CREATE VIEW items AS
                SELECT p.*, (SELECT MIN(finish) FROM observation o
                        WHERE o.id = p.id AND o.eligible
                          AND NOT EXISTS (SELECT 1 FROM observation x WHERE x.id = p.id AND x.leak)
                ) AS t FROM plan p;
            CREATE VIEW teams AS
                SELECT team, COUNT(*) = SUM(COALESCE(t <= due, 0)) AS ok,
                       CASE WHEN COUNT(t) = COUNT(*) THEN MAX(t) END AS last
                FROM items GROUP BY team;
        """)
        wanted = {}
        for row in case["manifest"]:
            wanted[row["result"]] = sorted(row["fields"])
            db.execute("INSERT INTO plan VALUES (:result, :group, :due)", row)
        for row in case["attempts"]:
            needed = wanted[row["result"]]
            ok = (
                row["outcome"] == "delivered"
                and row["quality"] == "pass"
                and sorted(row["fields"]) == needed
            )
            leak = any(f not in needed for f in row["fields"])
            db.execute(
                "INSERT INTO observation VALUES (?, ?, ?, ?)",
                (row["result"], row["end"], ok, leak),
            )

        results = [x[0] for x in db.execute("SELECT t FROM items ORDER BY id")]
        groups = [x[0] for x in db.execute("SELECT last FROM teams ORDER BY team")]
        qualified, timely = db.execute(
            "SELECT COUNT(t), COUNT(CASE WHEN t <= due THEN 1 END) FROM items"
        ).fetchone()
        complete = db.execute("SELECT COUNT(*) FROM teams WHERE ok").fetchone()[0]

    spans = case.get("allocations", [])
    occupied = set()
    closed = bool(spans)
    for span in spans:
        if span["release"] is None:
            closed = False
        else:
            occupied.update(
                (span["device"], t) for t in range(span["begin"], span["release"])
            )
    return dict(
        qualified_unique=qualified,
        on_time_unique=timely,
        complete_groups=complete,
        group_count=len(groups),
        qualified_at=results,
        completed_at=groups,
        total_device_time=len(occupied) if closed else None,
        visible_device_time=len(occupied) if spans else None,
    )


def facts(report):
    counts = report["counts"]
    return {
        **{
            k: counts[k]
            for k in (
                "qualified_unique",
                "on_time_unique",
                "complete_groups",
                "group_count",
                "unknown_groups",
                "total_device_time",
            )
        },
        "qualified_at": [r["qualified_at"] for r in report["results"]],
        "completed_at": [g["completed_at"] for g in report["groups"]],
        "reasons": [r["reasons"] for r in report["results"]],
        "visible_device_time": report["resources"]["visible_device_time"],
    }


def review(root, executable):
    cases = json.loads((FIXTURES / "inputs.json").read_bytes())
    expected = json.loads((FIXTURES / "expected.json").read_bytes())
    if cases.keys() != expected.keys() or len(cases) != 16:
        raise ValueError("fixture coverage")
    root.mkdir()
    checks = {}
    for key, case in sorted(cases.items()):
        folder = root / key
        folder.mkdir()
        commands = []

        def invoke(*args):
            cmd = ["-I", "-B", "-m", "vllm_hust_benchmark.bio", "delivery", *args]
            proc = subprocess.run(
                [executable, *cmd], cwd=folder, capture_output=True, check=True
            )
            receipt = json.loads(proc.stdout)
            commands.append(dict(args=cmd, exit_code=proc.returncode, receipt=receipt))
            return receipt

        independent = oracle(case)
        for name, reverse in [("original", False), ("reversed", True)]:
            source = "input-" + name
            inputs(case, folder / source, reverse)
            receipt = invoke(
                "evaluate",
                source + "/plan.json",
                source + "/events.json",
                "--output",
                name,
            )
            for path in (folder / source).iterdir():
                if path.read_bytes() != (folder / name / path.name).read_bytes():
                    raise ValueError("archive differs from fixture input")
            replay = invoke("verify", name, "--sha256", receipt["seal_sha256"])
            if replay["replay"] != "identical" or replay["counts"] != receipt["counts"]:
                raise ValueError("replay mismatch")
        report = json.loads((folder / "original/report.json").read_bytes())
        actual = facts(report)
        diff = [k for k in expected[key] if actual[k] != expected[key][k]]
        diff.extend("oracle." + k for k, v in independent.items() if actual[k] != v)
        for file in ("report.json", "summary.md"):
            if (folder / "original" / file).read_bytes() != (
                folder / "reversed" / file
            ).read_bytes():
                diff.append("order." + file)
        checks[key] = dict(
            expected=expected[key],
            actual=actual,
            independent=independent,
            differences=diff,
        )
        write(folder / "commands.json", commands)
        print(key, diff or "OK")
    write(root / "comparison.json", checks)
    if any(check["differences"] for check in checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--python", default=sys.executable)
    options = parser.parse_args()
    review(options.output, options.python)
