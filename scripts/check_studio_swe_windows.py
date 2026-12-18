"""Cross-check SWE window summaries from public Git-pinned returns and their publication."""

from collections import defaultdict
from hashlib import sha1, sha256
import csv
import gzip
import io
import json
import math
from pathlib import Path
import subprocess
import sys

REV = "bd50b07b39d4f5e836348f4f5f1e9c2a9e548ced"
REPORT = "reports/swe-bench-pro-real-agent-threeway128-1h-20261022-r2/"
ARMS = ("native", "thunderagent_original", "controller_original")


def require(ok):
    if not ok:
        raise ValueError("Unverified SWE window evidence")


def published(root, name):
    path = REPORT + name
    raw = (root / path).read_bytes()
    repository = Path(__file__).resolve().parents[1]
    oid = subprocess.check_output(
        ["git", "-C", str(repository), "rev-parse", REV + ":" + path], text=True
    ).strip()
    require(sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == oid)
    return raw


def check_group(group, summary):
    n = len(group)
    inputs = sorted(int(r["input"]) for r in group)
    outputs = [int(r["output"]) for r in group]
    long = [x for x in outputs if x >= 1024]
    expected = dict(
        count=n,
        programs=len(set(r["program"] for r in group)),
        output=sum(outputs),
        input_median=(inputs[(n - 1) // 2] + inputs[n // 2]) / 2 if n else None,
        long_count=len(long),
        long_output=sum(long),
    )
    require(
        summary == expected and all(not isinstance(v, bool) for v in summary.values())
    )


def verify(root, file):
    raw = file.read_bytes()
    d = json.loads(raw)
    require(
        d["schema"] == "studio-swe-windows/1"
        and d["ranking_eligible"] is False
        and d["long_output_threshold"] == 1024
    )
    for name in ("README.md", "data/normal-client-returns.csv.gz"):
        blob = published(root, name)
        require(d["evidence"][REPORT + name] == sha256(blob).hexdigest())
        if name == "README.md":
            table = [
                [v.strip() for v in line.split("|")[1:-1]]
                for line in blob.decode().splitlines()
                if line.startswith("|")
            ]
            remaining = {}
            for arm, label in zip(
                ARMS, ("Native", "ThunderAgent original", "Controller original")
            ):
                (cell,) = [x for x in table if len(x) == 3 and x[0] == label]
                remaining[arm] = int(cell[1])
            require(remaining == d["unfinished_at_3600"])
    records = list(csv.DictReader(io.StringIO(gzip.decompress(blob).decode())))
    published_windows = list(
        csv.DictReader(
            io.StringIO(
                gzip.decompress(published(root, "data/summary.csv.gz")).decode()
            )
        )
    )
    require(len(records) == 12814 and len(published_windows) == 12)
    expected = {"0-3600", "0-600", "600-1800"} | {
        f"{i}-3600" for i in range(1200, 2401, 150)
    }
    require(set(d["windows"]) == expected)
    cells = 0
    for arm in ARMS:
        rows = sorted(
            (x for x in records if x["arm"] == arm), key=lambda r: float(r["t"])
        )
        first = {}
        for row in rows:
            first.setdefault(row["program"], row["input"])
        require(len(first) == 128)
        for window, arms in d["windows"].items():
            require(set(arms) == set(ARMS))
            lo, hi = map(int, window.split("-"))
            groups = defaultdict(list)
            for row in rows:
                if lo <= float(row["t"]) < hi:
                    groups["all"].append(row)
                    groups["local" if float(row["start"]) >= lo else "carry"].append(
                        row
                    )
            for key in ("all", "carry", "local"):
                check_group(groups[key], arms[arm][key])
                cells += 1
            for ref in published_windows:
                if (ref["arm"], ref["phase_seconds"]) == (arm, window):
                    require(
                        math.isclose(
                            len(groups["all"]) / (hi - lo),
                            float(ref["client_returns_per_s"]),
                        )
                    )
                    require(
                        math.isclose(
                            arms[arm]["all"]["output"] / (hi - lo),
                            float(ref["client_output_tokens_per_s"]),
                        )
                    )
            if lo == 1800:
                strata = arms[arm]["initial_input"]
                require(set(strata) == set(first.values()))
                for key, item in strata.items():
                    check_group(
                        [r for r in groups["all"] if first[r["program"]] == key], item
                    )
                    cells += 1
    return dict(
        sha256=sha256(raw).hexdigest(), cells=cells, returns=len(records), revision=REV
    )


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2]))))
