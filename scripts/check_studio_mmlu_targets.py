"""Recompute historical target values from public C200 run archives only."""

import json
from pathlib import Path
import sys

from check_studio_mmlu_request_times import extract
from check_studio_mmlu_switches import audit, check


def metric(rows, seconds, target):
    check(len(rows) > 0 and len(rows) % 200 == 0 and seconds > 0)
    if target == "throughput":
        return 256 * len(rows) / seconds
    check(target in ("ttft", "tpot", "tail"))
    values = []
    for _, first, end in rows:
        check(0 < first < end)
        values.append(dict(ttft=first, tpot=(end - first) / 255, tail=end)[target])
    # With 200, 400 or 600 records the 95th nearest rank is an integer.
    return sorted(values)[len(rows) * 19 // 20 - 1] * 1000


def review(root):
    docs = audit(root)
    data = extract(root)
    check(docs["input_sha256"] == data["input_sha256"])
    result = {}
    for name, study in docs["studies"].items():
        component = {"microflow": "prefill-microflow", "vspec": "vspec"}[name]
        text = (
            root
            / "reports/vllm-hust-midterm-20261019"
            / (name + "-school028")
            / "README.md"
        ).read_text()
        check(study["commit"] in text)
        check(
            ("仅替换MTP草稿token选择" if name == "vspec" else "GDN及draft保持原路径")
            in text
        )
        targets = {}
        for target in ("ttft", "tpot", "tail", "throughput"):
            groups = []
            for subset in ((0, 1, 2), (0,), (1,), (2,), (1, 2), (0, 2), (0, 1)):
                pair = {}
                for side in ("off", "on"):
                    runs = [study["pairs"][i][side] for i in subset]
                    rows = [r for run in runs for r in data["runs"][run["run"]]]
                    pair[side] = metric(
                        rows, sum(run["duration"] for run in runs), target
                    )
                delta = (pair["on"] - pair["off"]) * 100 / pair["off"]
                groups.append(
                    dict(
                        **pair,
                        improvement_pct=delta if target == "throughput" else -delta,
                    )
                )
            targets[target] = groups
        result[component] = dict(commit=study["commit"], targets=targets)
    return dict(
        revision=docs["revision"],
        input_sha256=data["input_sha256"],
        launcher_sha256=data["launcher_sha256"],
        switches=result,
        quality=None,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1])), sort_keys=True, indent=2))
