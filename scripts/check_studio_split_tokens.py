"""Recheck empirical token distances by monotone matching, independent of Studio's CDF code."""

import argparse
import json
from pathlib import Path
from statistics import median

from vllm_hust_benchmark.studio_split_plan import (
    SOURCE,
    SUMMARY,
    READER,
    digest,
    locked,
    rank_selection,
    require,
)
from vllm_hust_benchmark.studio_plan import offline_encoder


def match(values, reference):
    """Integrate absolute distances between sorted empirical quantiles."""
    sample = sorted(values)
    n, m = len(sample), len(reference)
    require(n > 0 and m > 0)
    i = j = cost = 0
    a, b = m, n
    while i < n:
        units = min(a, b)
        cost += units * abs(sample[i] - reference[j])
        a -= units
        b -= units
        if not a:
            i += 1
            a = m
        if not b:
            j += 1
            b = n
    require(j == m)
    return cost / (m * n)


def raw_inputs(source, info, local, profile, encoder):
    """Project approved inputs independently, without relying on Studio prompt code."""
    import os
    from importlib.metadata import distribution

    dist = distribution("vllm-hust-workload-data")
    require(
        json.loads(dist.read_text("direct_url.json"))["archive_info"]["hashes"][
            "sha256"
        ]
        == READER
    )
    from vllm_hust_workload_data.adapters import iter_source_rows
    from vllm_hust_workload_data.assets import verify_file
    from vllm_hust_workload_data.registry import adapter_spec, source_spec

    spec = source_spec(source)
    require(spec["revision"] == info["revision"])
    base = (
        Path(os.environ["LOCALAPPDATA"])
        / "workload-recommendation-research/inventory-public-assets"
        / source
        / info["revision"].removeprefix("sha256:")
    )
    expected = {}
    for records, frozen in [(local["train"], profile["train"])] + [
        (v, profile["held"][s]) for s, v in local["held"].items()
    ]:
        for r, length, pin in zip(
            records, frozen["lengths"], frozen["fingerprints"], strict=True
        ):
            key = (r[2], r[3][0])
            require(key not in expected)
            expected[key] = (length, pin)
    count = len(expected)
    for asset in spec["files"]:
        name = asset["path"]
        if not any(k[0] == name for k in expected):
            continue
        require(verify_file(base, asset)["sha256"] == info["assets"][name])
        for index, row in enumerate(
            iter_source_rows(base / name, adapter_spec(source))
        ):
            if (name, index) not in expected:
                continue
            if source == "DAILYTALK":
                require(row["turn_index"] == 0)
                body = row["text"]
            elif source == "STSB":
                body = dict(sentence1=row["sentence1"], sentence2=row["sentence2"])
            elif source == "AI2_ARC":
                choices = row["choices"]
                body = dict(
                    question=row["question"],
                    choices=dict(text=choices["text"], label=choices["label"]),
                )
            elif source == "MBPP":
                body = row["text"]
            else:
                require(source == "GSM8K")
                body = row["question"]
            if isinstance(body, dict):
                body = json.dumps(
                    body, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                )
            require("<|" not in body and body.strip())
            text = "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n"
            tokens = encoder.encode(text, add_special_tokens=False).ids
            require((len(tokens), digest(tokens)) == expected.pop((name, index)))
    require(not expected)
    return count


def check(directory, profiles, *, allow_materials=False):
    report = locked(profiles / "summary.json", SUMMARY)
    original = locked(directory / "summary.json", SOURCE)
    require(report["selection"] == SOURCE)
    conditions = comparisons = 0
    wins = ranks = 0
    cases = {}
    encoder = offline_encoder() if allow_materials else None
    original_counts = {}
    for group in report["groups"]:
        key, split, label = (group[k] for k in ("source", "train", "evaluation"))
        name = key + "-" + split + ".json"
        profile = locked(profiles / name, group["profile_sha256"])
        (track,) = [
            t for t in original["sources"][key]["tracks"] if t["split"] == split
        ]
        require(profile["selection_sha256"] == track["selection_sha256"])
        local = locked(directory / name, track["selection_sha256"])
        if allow_materials and name not in original_counts:
            original_counts[name] = raw_inputs(
                key, original["sources"][key], local, profile, encoder
            )
        train = profile["train"]
        held = profile["held"][label]
        seen = set(train["fingerprints"])
        remaining = {}
        for token, n in zip(held["fingerprints"], held["lengths"], strict=True):
            if token not in seen:
                remaining[token] = n
        target = sorted(remaining.values())
        require(
            len(seen) == group["train_unique"]
            and len(target) == group["held_unique"]
            and len(train["lengths"]) == group["train_rows"] == track["train"]
            and len(held["lengths"])
            == group["held_rows"]
            == track["held"][label]["retained"]
        )
        require(
            match(train["lengths"], target) == group["train_w1"]
            and sum(target) / len(target) == group["held_mean"]
        )
        for c in group["cases"]:
            conditions += 1
            budget, i = c["budget"], c["contrast"]
            ref = local["choices"][i]["selected"][str(budget)]
            require(
                c["original_tv_delta"]
                == track["contrasts"][i]["results"][label]["budgets"][str(budget)][
                    "delta"
                ]
            )
            cache_key = key, split, budget
            if cache_key not in cases:
                cases[cache_key] = [
                    rank_selection(train["lengths"], budget, seed)
                    for seed in original["seeds"]
                ]
            scores = {}
            for method, batches in dict(ref, token_strata=cases[cache_key]).items():
                results = []
                repeated = 0
                for batch in batches:
                    require(len(batch) == len(set(batch)) == budget)
                    repeated = max(
                        repeated,
                        budget - len({train["fingerprints"][j] for j in batch}),
                    )
                    results.append(match([train["lengths"][j] for j in batch], target))
                    comparisons += 1
                scores[method] = median(results)
                require(
                    c["scores"][method]
                    == dict(
                        minimum=min(results),
                        maximum=max(results),
                        median=scores[method],
                        max_duplicate_prompts=repeated,
                    )
                )
            best = min(original["methods"][:-1], key=scores.get)
            require(
                best == c["closest_baseline"]
                and scores[best] - scores["joint"] == c["delta"]
            )
            require(
                c["token_strata_minus_joint"]
                == scores["token_strata"] - scores["joint"]
            )
            wins += scores["joint"] < scores[best]
            ranks += scores["token_strata"] < min(
                scores[k] for k in original["methods"]
            )
    return dict(
        summary=SUMMARY,
        original_counts=original_counts or None,
        conditions=conditions,
        distances=comparisons,
        joint_better_than_previous_controls=wins,
        token_better_than_all=ranks,
        unique_token_strata_batches=sum(map(len, cases.values())),
        runtime="not_executed",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("--allow-materials", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            check(
                args.directory.resolve(),
                args.profiles.resolve(),
                allow_materials=args.allow_materials,
            ),
            sort_keys=True,
        )
    )
