"""Check the recorded work counts and summarize changes without a device."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT / name).read_bytes())


def compare(name, metrics, count, quality):
    a, b = metrics["wide"], metrics["singleton"]
    for arm in (a, b):
        if arm["requests"] != count or arm["tokens"] != 32 * count:
            raise ValueError(f"Unexpected workload in {name}")
    rate = a["seconds"] / b["seconds"] - 1
    preload = a["seconds_with_prefix_preload"] / b["seconds_with_prefix_preload"] - 1
    tail = b["p95_ms"] / a["p95_ms"] - 1
    print(
        f"{name} n={count} rate={rate:+.2%} with_preload={preload:+.2%} "
        f"batch_p95={tail:+.2%} score_delta_pp={100 * quality:+.2f}"
    )


def main():
    replay = load("operator-validation.json")["dynamic_replay"]
    print(len(replay), "checks, max error", max(x["max_abs_error"] for x in replay))
    q = load("qasper-singleton.json")
    scores = q["scores"]
    delta = scores["full-singleton"]["answer_f1"] - scores["full-wide"]["answer_f1"]
    compare("QASPER", q["full.summary"]["summary"], 1451, delta)
    print("QASPER token mismatches", q["compare"]["token_id_mismatch_requests"])
    data = load("longbench.json")["datasets"]
    for name in ("narrativeqa", "multifieldqa_en", "gov_report"):
        row = data[name]
        quality = row["quality"]
        delta = quality["singleton"] - quality["wide"]
        compare(name, row["metrics"], row["documents"], delta)


if __name__ == "__main__":
    main()
