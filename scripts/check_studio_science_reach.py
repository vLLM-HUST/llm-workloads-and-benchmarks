"""Recount repeated failures directly from paired solver and judge records."""

from collections import defaultdict
import json
from pathlib import Path
import sys

from check_studio_science_transitions import export, check


def count(rows):
    errors, possible = set(), set()
    repeat, maybe = set(), set()
    cut, ever, correct = set(), set(), set()
    keys = set()
    for key, a, x, b, y in rows:
        check(
            key not in keys
            and a in (0, 1)
            and b in (0, 1)
            and x in (0, 1, 2)
            and y in (0, 1, 2)
        )
        keys.add(key)
        if y == 0:
            errors.add(key)
        if y != 1:
            possible.add(key)
        if x == y == 0:
            repeat.add(key)
        if x != 1 and y != 1:
            maybe.add(key)
        if b:
            cut.add(key)
        if a or b:
            ever.add(key)
        if y == 1:
            correct.add(key)
    return dict(
        n=len(keys),
        cut=len(cut),
        cut_correct=len(cut & correct),
        cut_errors=[len(errors & cut), len(possible & cut)],
        intact_errors=[len(errors - cut), len(possible - cut)],
        repeat=[len(repeat), len(maybe)],
        missed=[len(repeat - ever), len(maybe - ever)],
        repeat_cut=len(repeat & cut),
        repeat_recovered_cut=len((repeat & ever) - cut),
    )


def review(hle, frontier):
    results = {}
    for kind, root in (("hle", hle), ("frontier", frontier)):
        source = export(root, kind)
        for batch, rows in source["groups"].items():
            groups = defaultdict(list)
            for key, t, s, m, f, a, j, x, b, k, y in rows:
                for label in ("all", m, f) if kind == "hle" else ("all", s):
                    groups[t + "/" + label].append((key, a, x, b, y, j, k))
            for cell, values in groups.items():
                for mode in ("reported", "judge_intact"):
                    selected = [
                        v[:5] for v in values if mode == "reported" or not any(v[5:])
                    ]
                    results[f"{batch}/{cell}/{mode}"] = dict(
                        revision=source["revision"],
                        excluded=len(values) - len(selected),
                        **count(selected),
                    )
    return results


if __name__ == "__main__":
    print(json.dumps(review(*map(Path, sys.argv[1:])), sort_keys=True))
