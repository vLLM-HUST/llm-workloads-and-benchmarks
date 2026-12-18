"""Check rendered MMLU-Pro token sequences against every registered default, offline."""

from collections import Counter, defaultdict
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_studio_default_rosters import frozen, MANIFESTS
from vllm_hust_benchmark.studio_plan import canonical, decode, read, require, LIMIT

VIEW = "988d2e90c4ae17c625334a4aadcb9774ae521fc3382a549990e36eaee078c537"


def fingerprint(ids):
    require(
        isinstance(ids, list)
        and ids
        and all(type(i) is int and 0 <= i < 2**32 for i in ids)
    )
    return sha256(canonical(ids)).hexdigest()


def check_sample(raw, pool, hits, other):
    rows = [decode(x) for x in raw.splitlines()]
    require(len(rows) == 16)
    keys = []
    for r in rows:
        ids = r["prompt_token_ids"]
        require(len(ids) <= 4096)
        keys.append(fingerprint(ids))
    return dict(
        sample_sha256=sha256(raw).hexdigest(),
        repeated=16 - len(set(keys)),
        outside_split=sum(k not in pool for k in keys),
        also_in_other_split=sum(k in other for k in keys),
        seen_in_defaults=sum(k in hits for k in keys),
        matched_configs=sorted(set().union(*(hits.get(k, ()) for k in keys))),
    )


def scan(studio, root, sample=None, split=None):
    sources = decode(
        gzip.decompress(frozen(studio / "length-view-index-v1.json.gz", VIEW))
    )["sources"]
    pools = {
        s: {h: n for n, h, _ in sources["MMLU_PRO~" + s]}
        for s in ("test", "validation")
    }
    keys = set().union(*pools.values())
    packages = decode(frozen(studio / "workload-manifests-v1.json", MANIFESTS))
    hits = defaultdict(set)
    count = Counter()
    cache = {}
    for cid, (pin, *_) in sorted(packages.items()):
        folder = root / cid
        manifest = decode(frozen(folder / "manifest.json", pin))
        seen = False
        for name, stamp in manifest["files_sha256"].items():
            if not name.endswith(".requests.jsonl"):
                continue
            seen = True
            raw = frozen(folder / name, stamp)
            if stamp not in cache:
                matches = Counter()
                absent = 0
                for line in raw.splitlines():
                    row = decode(line)
                    if "prompt_token_ids" not in row:
                        absent += 1
                        continue
                    k = fingerprint(row["prompt_token_ids"])
                    if k in keys:
                        matches[k] += 1
                cache[stamp] = matches, absent, len(raw.splitlines())
            matches, absent, total = cache[stamp]
            count.update(
                files=1,
                rows=total,
                no_token_ids=absent,
                matched_rows=sum(matches.values()),
            )
            for k in matches:
                hits[k].add(cid)
        count["configs_with_files"] += int(seen)
    result = dict(
        view=VIEW,
        manifests=MANIFESTS,
        configs=len(packages),
        scan=dict(count),
        unique_files=len(cache),
        matching_configs=len(set().union(*hits.values())),
        cross_split=len(pools["test"].keys() & pools["validation"].keys()),
        splits={},
        executed=False,
        independent_holdout_verified=False,
    )
    for s, pool in pools.items():
        known = pool.keys() & hits.keys()
        under = {k for k, n in pool.items() if n <= 4096}
        result["splits"][s] = dict(
            all=len(pool),
            matched=len(known),
            within_limit=len(under),
            unmatched_within_limit=len(under - known),
            reused_by_configs=dict(Counter(len(hits[k]) for k in known)),
        )
    if sample is not None:
        other = "test" if split == "validation" else "validation"
        result["sample"] = dict(
            split=split,
            **check_sample(read(sample, LIMIT), pools[split], hits, pools[other]),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio", type=Path)
    parser.add_argument("plans", type=Path)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--split", choices=["test", "validation"])
    a = parser.parse_args()
    require(bool(a.sample) == bool(a.split))
    result = scan(
        a.studio.resolve(),
        a.plans.resolve(),
        a.sample.absolute() if a.sample else None,
        a.split,
    )
    print(json.dumps(result, sort_keys=True, indent=2))
    if a.sample and any(
        result["sample"][k]
        for k in (
            "repeated",
            "outside_split",
            "also_in_other_split",
            "seen_in_defaults",
        )
    ):
        raise SystemExit(2)
