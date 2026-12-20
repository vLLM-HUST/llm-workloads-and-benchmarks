"""Check the installed CLI sweep against a frozen registry and independently re-read every directory."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

from vllm_hust_benchmark.studio_plan import canonical, decode, read, require, LIMIT
from vllm_hust_benchmark.studio_registered_plan import PIN, verify
from vllm_hust_benchmark.studio_science import verify as science

FRAMES = {
    "ee8a3ac901e12f92ad15ba2c410fb368dd2509baed325b44387b233a50f7ef65",
    "34a9da0258b21420e708a7f66ebc03fe0019e155a50bc50a17e30880da499f3f",
}


def digest(value):
    return sha256(canonical(value)).hexdigest()


def exact(a, b):
    require(canonical(a) == canonical(b))


def keys(folder):
    require(folder.resolve() == folder and folder.is_dir())
    names = set()
    for p in folder.iterdir():
        require(p.is_dir() and not p.is_symlink())
        names.add(p.name)
    return names


def inventory(frame, catalog, manifests):
    require(digest(frame) in FRAMES)
    registry = {}
    uses = defaultdict(set)
    for row in catalog["use_coverage"]["records"]:
        if row["stage"] != "verified_generation":
            continue
        cid = digest(row["local"])
        uses[cid].add(row["direction"] + "/" + row["use"])
        registry[cid] = row["local"]["mode"]
    require(registry.keys() == manifests.keys() and len(registry) == 1397)
    require(
        sorted(frame["frames"]["7"]["members"])
        == sorted("linux-aarch64/" + x for x in [*registry, *frame["science_plans"]])
    )
    return registry, uses


def command_hash(cid, track):
    if track is not None:
        require(track in ("gold", "revision", "olympiad", "research"))
        args = track + " --interval-ms 100"
        s = (
            "work=$(mktemp -d) && python -I -m llm_serving_workloads.studio.science_plans "
            + args
            + ' --output "$work/plan" && python -I -m vllm_hust_benchmark.studio_science '
            + args
            + ' "$work/plan"'
        )
    else:
        s = (
            "work=$(mktemp -d) &&\npython -I -m llm_serving_workloads.studio.registered_plan build "
            + cid
            + ' --output "$work/plan" --allow-materials &&\npython -I -m vllm_hust_benchmark.studio_registered_plan '
            + cid
            + ' "$work/plan" &&\nprintf \'%s\\n\' "$work/plan"'
        )
    return sha256(s.encode()).hexdigest()


def verify_standalone(root, configs, tracks):
    require(keys_only(root) == configs | tracks)
    receipts = read(root / "verification.jsonl", LIMIT).splitlines()
    require(len(receipts) == 8)
    result = {}
    for line in receipts:
        row = decode(line)
        cid = row["config_id"]
        require(cid in configs | tracks and cid not in result)
        (folder,) = (root / cid).glob("tmp.*/plan")
        if cid in tracks:
            require(row["track"] in ("gold", "revision", "olympiad", "research"))
            receipt = science(row["track"], 100, folder)
        else:
            require(row["track"] is None)
            receipt = verify(cid, folder)
        require(
            receipt["config_id"] == cid
            and row["command_sha256"] == command_hash(cid, row["track"])
        )
        exact(receipt, row["receipt"])
        result[cid] = row
    require(result.keys() == configs | tracks)
    return result


def keys_only(root):
    require(root.resolve() == root and root.is_dir())
    paths = [p for p in root.iterdir() if p.name != "verification.jsonl"]
    require(all(p.is_dir() and not p.is_symlink() for p in paths))
    return {p.name for p in paths}


def review(frame, catalog, run, standalone):
    raw = (
        files("llm_serving_workloads.studio")
        .joinpath("workload-manifests-v1.json")
        .read_bytes()
    )
    require(sha256(raw).hexdigest() == PIN)
    manifests = decode(raw)
    modes, uses = inventory(frame, catalog, manifests)
    receipts = run / "receipts"
    require(
        receipts.resolve() == receipts
        and {p.name for p in receipts.iterdir()} == {cid + ".json" for cid in modes}
    )
    failed, verified = {}, {}
    counts = Counter()
    directories = keys(run / "plans")
    require(directories <= modes.keys())
    for cid, mode in sorted(modes.items()):
        r = decode(read(receipts / (cid + ".json"), 65536))
        if r["stage"] != "verified":
            require(r["stage"] in ("build", "check", "verify"))
            failed[cid] = r
            continue
        require(cid in directories)
        actual = verify(cid, run / "plans" / cid)
        exact(r, dict(mode=mode, stage="verified", receipt=actual))
        verified[cid] = actual
        counts.update(
            {
                key: actual[key]
                for key in ("verified_files", "plans", "requests", "media")
            }
        )
    project = catalog["project_five"]["datasets"]
    configs = {
        catalog["mod_routes"]["config_ids"][d][k]
        for d, k in (
            ("E02/eviction", "prefix_pair/locomo"),
            ("H02/main", "pulse_pair/H02/MMLU_PRO~test"),
        )
    }
    for key in ("swe-bench-pro", "terminal-bench-2.1"):
        (one,) = project[key]["defaults"]["configs"]
        configs.add(one["config_id"])
    checks = verify_standalone(standalone, configs, set(frame["science_plans"]))
    return dict(
        schema="studio-installed-sweep/1",
        inventory_sha256=digest(frame),
        manifest_index_sha256=PIN,
        registered=len(modes),
        confirmed=len(verified),
        failures=failed,
        totals=counts,
        modes=Counter(modes[k] for k in verified),
        uses=Counter(u for k in verified for u in uses[k]),
        project_defaults={
            name: sum(
                item["config_id"] in verified for item in d["defaults"]["configs"]
            )
            for name, d in project.items()
        },
        standalone=checks,
        receipt_sha256=digest(verified),
        all_verified=not failed,
        formal_acceptance=False,
        new_inference=False,
        new_scores=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("frame", "catalog", "run", "standalone"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    report = review(
        decode(read(a.frame.absolute(), LIMIT)),
        decode(read(a.catalog.absolute(), LIMIT)),
        a.run.absolute(),
        a.standalone.absolute(),
    )
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    raise SystemExit(0 if report["all_verified"] else 1)
