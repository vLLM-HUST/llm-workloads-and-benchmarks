"""Expand the pinned T1 plan offline and check selection bias against measured C200 pairs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from studio_t1_preflight import HISTORY, PLAN, pinned, require
from check_studio_mmlu_request_times import extract

ARMS = (
    ("main-off", False, True),
    ("main-on", True, True),
    ("probe-plain", False, False),
    ("probe-instrumented", False, True),
)


def roster(plan_dir, history):
    plan = json.loads(pinned(plan_dir / "plan.json", PLAN))
    env = json.loads(pinned(history, HISTORY))["contract"]
    raw = pinned(plan_dir / "inputs.jsonl", plan["sha256"])
    records = plan["records"]
    for row, entry in zip(raw.splitlines(), records, strict=True):
        prompt = json.loads(row)
        require(
            set(prompt) == {"prompt"}
            and sha256(prompt["prompt"].encode()).hexdigest() == entry["prompt_sha256"],
            "wrong prompt",
        )
    entries = []
    for arm, enabled, instrumented in ARMS:
        selected = [r for r in records if not arm.startswith("probe") or r["probe"]]
        for slot, item in enumerate(selected):
            pos = item["position"]
            entries.append(
                dict(
                    arm=arm,
                    local_slot=slot,
                    position=pos,
                    planned_key=f"t1-{arm}-{pos:03d}",
                    microflow=enabled,
                    instrumented=instrumented,
                    prompt_sha256=item["prompt_sha256"],
                    historical_tokens=item["observed_input_tokens"],
                )
            )
    require(
        len(entries)
        == len({r["planned_key"] for r in entries})
        == plan["requests"]
        == 48,
        "coverage",
    )
    total = sum(r["historical_tokens"] for r in entries)
    require(
        total == plan["historical_input_sum"]
        and max(r["historical_tokens"] for r in entries) <= 2502,
        "input budget",
    )
    return dict(
        schema="studio-t1-roster/1",
        plan=PLAN,
        history=HISTORY,
        input_sha256=plan["input_sha256"],
        model=env["model"],
        microflow_revision=env["microflow"],
        kv_revision=env["kvmat"],
        tp=env["tp"],
        soc=env["soc"],
        parallel=8,
        input_cap=2502,
        output_cap=256,
        output_budget=12288,
        historical_tokens=total,
        rows=entries,
        trials_per_arm=1,
        max_failures=1,
        max_retries=0,
        card_seconds=7200,
        wall_seconds=3600,
        order="inventory_only",
        new_inference=0,
        authorized=False,
        ranking_eligible=False,
        quality_eligible=False,
    )


def counts(off, on, positions):
    require(
        len(off) == len(on) == 200 and len(set(positions)) == len(positions),
        "bad comparison",
    )
    require(
        positions and all(type(i) is int and 0 <= i < 200 for i in positions),
        "bad position",
    )
    cutoff = sorted(off, reverse=True)[9]
    require(sum(x >= cutoff for x in off) == 10, "tied cutoff")
    return dict(
        n=len(positions),
        off_tail=sum(off[j] >= cutoff for j in positions),
        on_above_off_cut=sum(on[j] >= cutoff for j in positions),
        entered=sum(off[j] < cutoff <= on[j] for j in positions),
        recovered=sum(on[j] < cutoff <= off[j] for j in positions),
        slower=sum(on[j] > off[j] for j in positions),
        mean_change_us=round(
            sum(on[j] - off[j] for j in positions) * 1e6 / len(positions)
        ),
    )


def historical(root, history, plan):
    measured = extract(root)
    require(measured["input_sha256"] == plan["input_sha256"], "historical workload")
    archive = json.loads(pinned(history, HISTORY))
    selected = [v for v in plan["rows"] if v["arm"] == "main-off"]
    populations = {
        "all": list(range(200)),
        "main": [v["position"] for v in selected],
        "probe": [v["position"] for v in plan["rows"] if v["arm"] == "probe-plain"],
    }
    cases = []
    for k in range(0, 6, 2):
        refs = archive["runs"][k : k + 2]
        require([r["arm"] for r in refs] == ["off", "on"], "historical arm order")
        arms = [measured["runs"][ref["key"]] for ref in refs]
        for arm in arms:
            require(
                all(arm[x["position"]][0] == x["historical_tokens"] for x in selected),
                "length mismatch",
            )
        metrics = {}
        for name, getter in (
            ("ttft", lambda r: r[1]),
            ("e2e", lambda r: r[2]),
            ("tpot", lambda r: (r[2] - r[1]) / 255),
        ):
            off, on = [[getter(x) for x in arm] for arm in arms]
            metrics[name] = {
                key: counts(off, on, ids) for key, ids in populations.items()
            }
        cases.append(dict(off=refs[0]["key"], on=refs[1]["key"], metrics=metrics))
    return dict(
        schema="studio-t1-c200-overlap/1",
        source=archive["revision"],
        pairs=cases,
        scope="same positions in original burst only",
        measured_t1=False,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("history", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument(
        "--timing", type=Path, help="Optional archived C200 evidence root"
    )
    args = parser.parse_args()
    result = roster(args.plan, args.history)
    output = {"roster": result}
    if args.timing:
        output["historical"] = historical(args.timing, args.history, result)
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
