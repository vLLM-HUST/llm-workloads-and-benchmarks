"""Offline audit of the 2026-12-20 AoH pair. No model, network or third-party packages."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = ("b0", "b1")
SIZES = {"mmlu": 200, "hle": 200, "frontier": 160, "swe": 64, "terminal": 48}
NAMES = ["MMLU-Pro", "HLE", "Frontier", "SWE", "Terminal"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def quantile(ordered, p):
    x = p * (len(ordered) - 1)
    i = int(x)
    return ordered[i] * (1 - (x - i)) + ordered[math.ceil(x)] * (x - i)


def measure(batch, budget):
    delays = {"ttft_s": [], "tpot_ms": [], "e2e_s": []}
    tokens = 0
    end = 0
    for row in batch:
        a, b, c, k = (
            int(row[x])
            for x in ("submit_ns", "first_content_ns", "end_ns", "output_tokens")
        )
        check(0 <= a <= b <= c and 1 < k <= budget, "Unexpected timing or length")
        check(row["finish"] in ("length", "stop"), "Unexpected finish reason")
        delays["ttft_s"].append((b - a) / 1e9)
        delays["tpot_ms"].append((c - b) / (k - 1) / 1e6)
        delays["e2e_s"].append((c - a) / 1e9)
        tokens += k
        end = max(end, c)
    check(min(int(x["submit_ns"]) for x in batch) == 0, "Batch origin")
    wall = end / 1e9
    result = {
        "requests": len(batch),
        "output_tokens": tokens,
        "length_stops": sum(x["finish"] == "length" for x in batch),
        "wall_s": wall,
        "tokens_per_s": tokens / wall,
    }
    for key, values in delays.items():
        values.sort()
        result[key] = {
            "mean": mean(values),
            "p95": quantile(values, 0.95),
            "p99": quantile(values, 0.99),
        }
    return result


def quality(pairs):
    valid = {"correct", "incorrect"}
    differences = []
    common = [0, 0]
    count = 0
    for x, y in pairs:
        a, b = x["grade"], y["grade"]
        differences.append(int(b == "correct") - int(a == "correct"))
        if a in valid and b in valid:
            count += 1
            common[0] += a == "correct"
            common[1] += b == "correct"
    n = len(differences)
    rng = random.Random(17)
    trials = sorted(100 * sum(rng.choices(differences, k=n)) / n for _ in range(10000))
    result = {
        "change_pp": 100 * sum(differences) / n,
        "bootstrap95_pp": [quantile(trials, q) for q in (0.025, 0.975)],
        "gained": differences.count(1),
        "lost": differences.count(-1),
        "both_resolved": count,
        "correct_on_common": common,
    }
    for j, arm in enumerate(ARMS):
        rows = [p[j] for p in pairs]
        strata = sorted({x["stratum"] for x in rows})
        result[arm] = {
            "correct": sum(x["grade"] == "correct" for x in rows),
            "unresolved": sum(x["grade"] == "unresolved" for x in rows),
            "judge_length_stops": sum(x["judge_finish"] == "length" for x in rows),
            "by_stratum": {
                s: dict(Counter(x["grade"] for x in rows if x["stratum"] == s))
                for s in strata
            },
        }
    return result


def recompute(prov):
    with (HERE / "observations.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 2 * sum(SIZES.values()), "Incomplete record count")
    results = {}
    for name, size in SIZES.items():
        spec = prov["datasets"][name]
        check(
            spec["requests_per_arm"] == spec["matched_token_ids"] == size
            and spec["body_hashes_match_excluding_cache_salt"],
            name,
        )
        batch = {
            a: [x for x in rows if x["arm"] == a and x["dataset"] == name] for a in ARMS
        }
        for group in batch.values():
            check([int(x["ordinal"]) for x in group] == list(range(1, size + 1)), name)
            for x in group:
                if name in ("swe", "terminal"):
                    check(
                        x["grade"] == "unmeasured" and x["judge_finish"] == "none", name
                    )
                elif name == "mmlu":
                    check(
                        x["grade"] in ("correct", "incorrect")
                        and x["judge_finish"] == "none",
                        name,
                    )
                else:
                    check(
                        x["grade"] in ("correct", "incorrect", "unresolved")
                        and x["judge_finish"] in ("stop", "length"),
                        name,
                    )
                    if name == "hle":
                        check(
                            (x["grade"] == "unresolved")
                            == (x["judge_finish"] == "length"),
                            name,
                        )
        pairs = list(zip(batch["b0"], batch["b1"], strict=True))
        check(all(x["stratum"] == y["stratum"] for x, y in pairs), name)
        item = {a: measure(batch[a], spec["generation"]["max_tokens"]) for a in ARMS}
        if name not in ("swe", "terminal"):
            item["quality"] = quality(pairs)
        if name in ("hle", "frontier"):
            stages = {x["stage"]: x["elapsed_s"] for x in prov["stages"]}
            item["judge_stage_s"] = {
                a: round(
                    stages[f"judge {a} {name} end"] - stages[f"judge {a} {name} start"],
                    2,
                )
                for a in ARMS
            }
        results[name] = item
    combined = {}
    for a in ARMS:
        totals = {
            k: sum(x[a][k] for x in results.values())
            for k in ("requests", "output_tokens", "length_stops")
        }
        totals["wall_s"] = math.fsum(x[a]["wall_s"] for x in results.values())
        totals["tokens_per_s"] = totals["output_tokens"] / totals["wall_s"]
        combined[a] = totals
    for item in [*results.values(), combined]:
        item["change_percent"] = {
            k: 100 * (item["b1"][k] / item["b0"][k] - 1)
            for k in ("tokens_per_s", "wall_s", "output_tokens")
        }
    return {"run_id": prov["run_id"], "datasets": results, "combined": combined}


def verify_originals(folder, prov, summary):
    # Read a local copy only. Never execute code from an archive.
    hashes = prov["private_archive"]
    for name, digest in {
        "SHA256SUMS": hashes["run_manifest_sha256"],
        **hashes["run_files"],
    }.items():
        path = (folder / name).resolve()
        check(path.is_relative_to(folder.resolve()), name)
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        check(h.hexdigest() == digest, name)
    reference = read(folder / "audit.json")
    for name, item in summary["datasets"].items():
        original = reference["datasets"][name]
        for arm in ARMS:
            d = original["solver"][arm]
            m = d["metrics"]
            x = item[arm]
            check(
                x["requests"] == d["succeeded"] == d["planned"]
                and x["output_tokens"] == m["output_tokens"]
                and x["length_stops"] == d["length_stops"],
                name,
            )
            for u, v in [
                (x["wall_s"], m["wall_seconds"]),
                (x["tokens_per_s"], m["throughput"]),
                *(
                    (x[key][q], m[src + "_" + q] * scale)
                    for key, src, scale in [
                        ("ttft_s", "ttft", 1),
                        ("tpot_ms", "tpot", 1000),
                    ]
                    for q in ("mean", "p95")
                ),
            ]:
                check(math.isclose(u, v, rel_tol=1e-8, abs_tol=1e-6), name)
            if "quality" in item:
                q = item["quality"]
                grades = original.get("judge", original["solver"])[arm]
                if "judge" in original:
                    check(
                        q[arm]["judge_length_stops"] == grades["length_stops"]
                        and grades["succeeded"] == x["requests"],
                        name,
                    )
                    for key, counts in grades["quality"]["by_stratum"].items():
                        observed = q[arm]["by_stratum"][key.replace(":", "-")]
                        check(
                            all(
                                observed.get(k, 0) == counts[k]
                                for k in ("correct", "incorrect", "unresolved")
                            ),
                            key,
                        )
                check(
                    q[arm]["correct"] == grades["quality"]["correct"]
                    and q[arm]["unresolved"] == grades["quality"].get("unresolved", 0),
                    name,
                )
                check(
                    q["correct_on_common"]
                    == original["quality_delta"]["paired_correct"]
                    and q["both_resolved"]
                    == original["quality_delta"]["both_judgeable"],
                    name,
                )
                check(
                    q["bootstrap95_pp"] == original["quality_delta"]["interval_pp"],
                    name,
                )
    print("Original checksums and retained campaign metrics verified.")


def chart(summary):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="342" viewBox="0 0 960 342" role="img">',
        "<title>AoH vs B0 | Output throughput and paired accuracy changes</title>",
        '<rect width="960" height="342" fill="#f5f8fc" rx="14"/>',
        '<g font-family="Arial, sans-serif" fill="#163351" font-size="16">',
        '<text x="24" y="35" font-size="21" font-weight="bold">AoH   /   Qwen3.5-35B-A3B</text>',
        '<text x="932" y="34" text-anchor="end">2 × Ascend 910B2     •     BF16     •     2026-12-20</text>',
        '<text x="142" y="75">Output throughput change (%)</text>',
        '<text x="524" y="75">Accuracy change (pp)  ·  95% paired interval</text>',
        '<path d="M142 88 V290 M746 88 V208" stroke="#8b9daf" stroke-dasharray="4 3"/>',
    ]
    for i, (name, item) in enumerate(
        zip(NAMES, summary["datasets"].values(), strict=True)
    ):
        y = 110 + i * 42
        change = item["change_percent"]["tokens_per_s"]
        width = change * 3.25
        svg.extend(
            [
                f'<text x="24" y="{y + 5}">{name}</text>',
                f'<rect x="142" y="{y - 9}" width="{width:.2f}" height="18" rx="2" fill="#087c7d"/>',
                f'<text x="{152 + width:.2f}" y="{y + 5}">{change:+.2f}%</text>',
            ]
        )
        if "quality" in item:
            q = item["quality"]
            lo, hi = q["bootstrap95_pp"]
            point = q["change_pp"]
            svg.extend(
                [
                    f'<path d="M{746 + 18 * lo:.2f} {y} H{746 + 18 * hi:.2f}" stroke="#a74a1c" stroke-width="3"/>',
                    f'<circle cx="{746 + 18 * point:.2f}" cy="{y}" r="6" fill="#a74a1c"/>',
                    f'<text x="922" y="{y + 5}" text-anchor="end">{point:+.2f}</text>',
                ]
            )
        else:
            svg.append(
                f'<text x="554" y="{y + 5}" fill="#52647a">Inference replay only</text>'
            )
    svg.extend(
        [
            '<text x="746" y="230" text-anchor="middle" font-size="13">0</text>',
            '<text x="24" y="323" font-size="15">Fixed denominators. Unresolved HLE grades (B0 / AoH) = 115 / 117 of 200. Output lengths vary by arm.</text>',
            "</g></svg>",
        ]
    )
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--originals", type=Path, help="Optional protected run directory"
    )
    parser.add_argument(
        "--write", action="store_true", help="Regenerate summary and chart"
    )
    args = parser.parse_args()
    prov = read(HERE / "provenance.json")
    summary = recompute(prov)
    if args.originals:
        verify_originals(args.originals, prov, summary)
    outputs = {
        "summary.json": json.dumps(
            summary, ensure_ascii=False, indent=2, allow_nan=False
        )
        + "\n",
        "comparison.svg": chart(summary),
    }
    for name, text in outputs.items():
        path = HERE / name
        if args.write:
            path.write_text(text, encoding="utf-8")
        else:
            check(path.read_text(encoding="utf-8") == text, name + " differs")
    for k, x in summary["datasets"].items():
        print(
            f"{k:10} {x['b0']['tokens_per_s']:8.2f} -> {x['b1']['tokens_per_s']:8.2f} tok/s"
        )
    print("Verified 1,344 solver observations and 720 judge outcomes.")


if __name__ == "__main__":
    main()
