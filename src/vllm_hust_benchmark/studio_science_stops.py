"""Independently audit all early cutoffs using verified paired files and frozen historical judgments."""

import argparse
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

from .studio_science import check, canonical, read, PIN
from .studio_science_blocks import verify, TRACKS

HISTORY = "31868c547adbbebb99aa6751d11ea035c9beb22244dcd80224d12ba1441335d7"
JUDGES = "47f32974e0d222027751eb860cb25d2bdc81d31a5670d7f83cc444e23f3dab1e"


def bounds(included, excluded, values, ignored):
    def tally(indices):
        confirmed = sum(values[i][1] == 1 and i not in ignored for i in indices)
        possible = sum(values[i][1] != 0 or i in ignored for i in indices)
        return confirmed, possible

    lo, hi = tally(included)
    low, high = tally(excluded)
    return [lo - high, hi - low]


def audit(track, directory, count=50, block=25, interval_ms=100):
    plan = verify(track, directory, count, block, interval_ms)

    def asset(name, pin):
        raw = files("llm_serving_workloads.studio").joinpath(name).read_bytes()
        check(sha256(raw).hexdigest() == pin)
        return json.loads(raw)

    history = asset("science-outcomes-v1.json", HISTORY)
    judges = asset("science-judges-v1.json", JUDGES)
    check(
        history["registry"] == PIN
        and all(history[k] == judges[k] for k in ("files", "revision", "registry"))
    )
    arms = []
    for name in ("cluster.jsonl", "spread.jsonl"):
        raw = read(Path(directory) / name)
        check(sha256(raw).hexdigest() == plan["files"][name])
        arms.append([json.loads(line)["source_index"] for line in raw.splitlines()])
    rows = []
    for stop in range(1, count + 1):
        a, b = (set(arm[:stop]) for arm in arms)
        x, y = a - b, b - a
        check(len(x) == len(y) and (not x or stop not in plan["boundaries"]))
        batches = {}
        for ref, values in history["tracks"][track].items():
            excluded = set(judges["tracks"][track][ref])
            batches[ref] = dict(
                solver_cut=sum(values[i][0] for i in x) - sum(values[i][0] for i in y),
                reported=bounds(x, y, values, set()),
                sensitive=bounds(x, y, values, excluded),
            )
        rows.append(dict(stop=stop, unshared=len(x), batches=batches))
    return dict(
        config_id=plan["config_id"],
        timeline_sha256=sha256(canonical(rows)).hexdigest(),
        history_sha256=HISTORY,
        judge_sha256=JUDGES,
        rows=rows,
        executed=False,
        scored=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("track", choices=TRACKS)
    p.add_argument("directory", type=Path)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--block", type=int, default=25)
    p.add_argument("--interval-ms", type=int, default=100)
    print(json.dumps(audit(**vars(p.parse_args()))))
