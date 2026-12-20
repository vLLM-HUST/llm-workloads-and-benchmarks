"""Independently audit local source-row selections. Never deserialize prompts or send requests."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


METHODS = ["random", "x", "y", "margins", "best_margins", "joint"]
TRACKS = {
    "AI2_ARC": {"easy-train", "challenge-train"},
    "STSB": {"train"},
    "MBPP": {"full-train"},
    "DAILYTALK": {"train"},
    "GSM8K": {"train"},
}


def require(value):
    if not value:
        raise ValueError("Invalid split-sampling evidence")


def load(path, pin):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 64 << 20)
    data = path.read_bytes()
    require(sha256(data).hexdigest() == pin)
    return json.loads(data)


def edges(train, i):
    freq = Counter(r[1][i] for r in train)
    require(all(type(k) is int and k >= 0 for k in freq))
    cumulative, found = 0, set()
    for x, count in sorted(freq.items()):
        for q in (1, 2, 3):
            if cumulative * 4 < len(train) * q <= (cumulative + count) * 4 and x < max(
                freq
            ):
                found.add(x)
        cumulative += count
    return sorted(found)


def encode(rows, indices, cuts):
    return [
        (
            sum(r[1][indices[0]] > x for x in cuts[0]),
            sum(r[1][indices[1]] > y for y in cuts[1]),
        )
        for r in rows
    ]


def tv(a, b):
    # 1 - common probability mass, evaluated with integer cross products.
    n, m = sum(a.values()), sum(b.values())
    shared = sum(min(a[k] * m, b[k] * n) for k in a.keys() & b.keys())
    return (n * m - shared) / (n * m)


def stats(values):
    return dict(minimum=min(values), maximum=max(values), median=median(values))


def verify_selection(indices, size, cells, method):
    require(
        len(indices) == size
        and all(type(i) is int and 0 <= i < len(cells) for i in indices)
        and indices == sorted(set(indices))
    )
    return Counter(cells[i] for i in indices)


def quota_check(population, subset, size, method):
    def project(values):
        counts = Counter()
        for (x, y), v in values.items():
            counts[{"x": x, "y": y, "joint": (x, y)}[method]] += v
        return counts

    full, observed = project(population), project(subset)
    n = sum(full.values())
    remainders = []
    for k, count in full.items():
        base, rest = divmod(count * size, n)
        require(observed[k] == base or (rest and observed[k] == base + 1))
        remainders.append((rest, observed[k] - base))
    require(
        min((r for r, extra in remainders if extra), default=n)
        >= max((r for r, extra in remainders if not extra), default=0)
    )


def verify_track(local, track):
    train, held = local["train"], local["held"]
    require(len(train) == track["train"] == len({row[0] for row in train}))
    require(
        set(held) == set(track["held"])
        and len(local["choices"]) == len(track["contrasts"])
    )
    seen = {part for row in train for part in row[4]}
    for name, data in held.items():
        require(
            len(data)
            == track["held"][name]["retained"]
            == len({row[0] for row in data})
            > 0
        )
        require(not any(part in seen for row in data for part in row[4]))
    audited = assignments = 0
    for trial, report in zip(local["choices"], track["contrasts"], strict=True):
        fields = report["indices"]
        cuts = [edges(train, k) for k in fields]
        require(
            fields == trial["indices"]
            and cuts == trial["upper_cuts"] == report["upper_cuts"]
        )
        cells = encode(train, fields, cuts)
        population = Counter(cells)
        x, y = map(Counter, zip(*cells))
        product = Counter({(a, b): x[a] * y[b] for a in x for b in y})
        require(
            set(trial["selected"]) == {"32", "64", "128"}
            and set(report["results"]) == set(held)
        )
        for key, choices in trial["selected"].items():
            size = int(key)
            require(set(choices) == set(METHODS))
            plans = {}
            for method, batches in choices.items():
                require(len(batches) == 32)
                plans[method] = [
                    verify_selection(ids, size, cells, method) for ids in batches
                ]
                if method in ("x", "y", "joint"):
                    for batch in plans[method]:
                        quota_check(population, batch, size, method)
                assignments += len(batches)
            for name, data in held.items():
                ref = Counter(encode(data, fields, cuts))
                r = report["results"][name]
                require(
                    tv(population, ref) == r["train_tv"]
                    and tv(product, ref) == r["independent_tv"]
                )
                require(
                    sum(ref[k] for k in ref.keys() - population.keys())
                    == r["unsupported"]
                )
                summary = r["budgets"][key]
                scores = {m: [tv(plan, ref) for plan in plans[m]] for m in METHODS}
                for method in METHODS:
                    require(stats(scores[method]) == summary[method])
                best = min(METHODS[:-1], key=lambda m: median(scores[m]))
                require(
                    best == summary["closest_baseline"]
                    and median(scores[best]) - median(scores["joint"])
                    == summary["delta"]
                )
                require(
                    stats([tv(plan, population) for plan in plans["joint"]])
                    == summary["joint_train_tv"]
                )
                require(
                    sum(a < b for a, b in zip(scores["joint"], scores["random"]))
                    == summary["beats_random"]
                )
                audited += 1
    return audited, assignments


def audit(folder, sha):
    report = load(folder / "summary.json", sha)
    require(
        report["schema"] == "studio-split-sampling/1"
        and report["runtime"] == "not_executed"
        and report["methods"] == METHODS
        and report["seeds"] == list(range(32))
        and report["budgets"] == [32, 64, 128]
        and set(report["sources"]) == set(TRACKS)
    )
    contrasts = batches = 0
    for source, data in report["sources"].items():
        require(
            {r["split"] for r in data["tracks"]} == TRACKS[source]
            and len(data["tracks"]) == len(TRACKS[source])
        )
        for track in data["tracks"]:
            split = track["split"]
            local = load(
                folder / (source + "-" + split + ".json"), track["selection_sha256"]
            )
            require(local["source"] == source and local["split"] == split)
            count, n = verify_track(local, track)
            contrasts += count
            batches += n
    return dict(
        summary_sha256=sha,
        contrasts=contrasts,
        selections=batches,
        runtime="not_executed",
        scope="Local metadata, split separation, proportional quotas and distances. Raw data verified upstream.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.sha256), sort_keys=True))
