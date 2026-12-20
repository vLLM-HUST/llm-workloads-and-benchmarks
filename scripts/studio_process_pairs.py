"""Verify public process-summary pairs without promoting them to raw request evidence."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median

PINS = {
    "graph-coverage": "b358b1768bb81102d5bc80cf864678caff3afee720ea2526d1667574c678a68b",
    "prefill-admission": "45edd5d110578abd237b71400dc1bed02257be8f28c855e48a097ae09e858848",
    "sglang-prepared-dispatch": "720793fb69191609dc0a499e0f7a56f45207f80e3ff89460b35f7b2b36d475a8",
}


def verify(condition):
    if not condition:
        raise ValueError("Pairing, version or median mismatch")


def paired(rows, fixed, off, on):
    values = [[r[arm] for r in rows] for arm in (off, on)]
    verify(len(rows) == 5 and all(x > 0 for arm in values for x in arm))
    left, right = map(median, values)
    verify(left == fixed[off] and right == fixed[on])
    changes = [100 * (b / a - 1) for a, b in zip(*values)]
    return dict(
        off=left, on=right, change_pct=100 * (right / left - 1), pairs_pct=changes
    )


def export(root):
    result = {}
    for key, pin in PINS.items():
        raw = (root / key / "result.json").read_bytes()
        verify(sha256(raw).hexdigest() == pin)
        data = json.loads(raw)
        service = data.get("service", {})
        if key == "graph-coverage":
            rows = service["processes"]
            verify(len(rows) == len({(r["block"], r["arm"]) for r in rows}) == 10)
            groups = [
                {r["arm"]: r["batch_ms"] for r in rows if r["block"] == i}
                for i in range(5)
            ]
            batch = paired(groups, service["median_batch_ms"], "default", "expanded")
            verify(isclose(-batch["change_pct"], service["reduction_percent"]))
            metrics = {"batch_completion_ms": batch}
        elif key == "prefill-admission":
            metrics = {}
            for name, ref in service["metrics"].items():
                rows = [
                    {a: r[a][name] for a in ("baseline", "candidate")}
                    for r in service["paired"]
                ]
                metrics[name] = paired(rows, ref, "baseline", "candidate")
            verify(
                isclose(
                    metrics["batch_completion_ms"]["change_pct"],
                    service["batch_completion_increase_percent"],
                )
            )
            verify(
                isclose(
                    -metrics["short_first_output_ms"]["change_pct"],
                    service["short_ttft_reduction_percent"],
                )
            )
        else:
            ratios = data["pair_ratios"]
            verify(len(ratios) == data["pairs"] == 4 and min(ratios) > 0)
            verify(isclose(median(ratios), data["throughput_ratio_median"]))
            metrics = {
                "throughput_ratio": {
                    "ratio": median(ratios),
                    "pairs_pct": [100 * (v - 1) for v in ratios],
                }
            }
        result[key] = dict(
            sha256=pin,
            workload=data.get("workload", data["label"]),
            metrics=metrics,
            plan_sha256=service.get("plan_sha256"),
            package_status=data.get("new_package_status"),
            token_agreement_reported=service.get("exact_token_agreement"),
            token_top1_id_mismatch=data.get("token_top1_id_mismatch"),
        )
    return dict(
        source="de1931ebd96859b84ef6b87c3d42bbdf13604827",
        report="independent-inference-optimizations-20261113",
        series=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    value = export(args.report)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
