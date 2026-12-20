"""Verify SHA256SUMS and recompute summary.json from raw SliceGPT hardware receipts."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def verify_checksums() -> None:
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    require(bool(lines), "SHA256SUMS is empty")
    for line in lines:
        digest, rel = line.split("  ", 1)
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        require(actual == digest, f"SHA-256 mismatch for {rel}")


def main() -> None:
    verify_checksums()
    summary = read_json("summary.json")
    require(
        hashlib.sha256((ROOT / "contract.json").read_bytes()).hexdigest()
        == summary["contract_sha256"],
        "contract_sha256 mismatch",
    )
    require(
        summary["execution_mode"] == "enforce_eager",
        "Expected enforce_eager disclosure",
    )
    require(summary["runtime_effective"] is None, "runtime_effective must remain null")

    # 1. Serving gates
    gates = read_json("raw/gates/serving_gates.json")
    require(gates["result"] == "passed", "Serving gates did not pass")
    require(
        len(gates["gates"]["gate6_rejections"])
        == summary["serving_gates_910b2"]["gate6_rejection_count"],
        "Gate 6 count mismatch",
    )
    require(
        all(v["rejected"] for v in gates["gates"]["gate6_rejections"].values()),
        "Not all Gate 6 checks rejected",
    )

    # 2. Qwen2.5-14B Stage-2 ShareGPT 3-round ablation
    s2 = summary["qwen14b_sharegpt_910b2_stage2"]
    for var, rec in s2["variants"].items():
        vals = [
            read_json(f"raw/qwen14b-stage2-sharegpt/tput-{var}-r{r}.json")[
                "tokens_per_second"
            ]
            for r in (1, 2, 3)
        ]
        require(
            close(statistics.mean(vals), rec["tokens_per_second_mean"]),
            f"s2 {var} mismatch",
        )
    dense_tps = s2["variants"]["dense"]["tokens_per_second_mean"]
    s1_tps = s2["variants"]["s1"]["tokens_per_second_mean"]
    s2_tps = s2["variants"]["s2-both"]["tokens_per_second_mean"]
    require(
        close((s2_tps / dense_tps - 1.0) * 100.0, s2["s2_both_vs_dense_pct"]),
        "s2 vs dense pct mismatch",
    )
    require(
        close((s2_tps / s1_tps - 1.0) * 100.0, s2["s2_both_vs_s1_pct"]),
        "s2 vs s1 pct mismatch",
    )
    ppl_s2 = read_json("raw/qwen14b-stage2-sharegpt/ppl-s2.json")
    require(close(ppl_s2["ppl"], s2["wikitext2_ppl_s2_fp16"]), "s2 PPL mismatch")

    # 3. Random-online request-rate=1 and inf
    ro = summary["qwen14b_random_online_910b2"]
    for rate_key, prefix, arm_rounds in (
        ("request_rate_1", "r1", {"dense": (1, 2, 3), "s2-both": (1, 2, 3)}),
        ("request_rate_inf", "inf", {"dense": (1, 2, 3), "s2-both": (2, 3)}),
    ):
        for arm, rounds in arm_rounds.items():
            arm_key = arm.replace("-", "_")
            items = [
                read_json(f"raw/qwen14b-random-online/online-{prefix}-{arm}-r{r}.json")
                for r in rounds
            ]
            for metric in ("mean_tpot_ms", "median_ttft_ms", "total_token_throughput"):
                require(
                    close(
                        statistics.mean(float(x[metric]) for x in items),
                        ro[rate_key][arm_key][metric],
                    ),
                    f"random-online {rate_key} {arm} {metric} mismatch",
                )

    # 4. Llama-2-7B NPU & CUDA cross-platform parity
    ln = summary["llama2_7b_910b2"]
    for mode in ("eager", "stage1", "stage2"):
        vals = [
            read_json(f"raw/llama2-7b-npu/tput-{mode}-r{r}.json")["tokens_per_second"]
            for r in (1, 2)
        ]
        require(
            close(
                statistics.mean(vals), ln["variants"][mode]["tokens_per_second_mean"]
            ),
            f"llama npu {mode} mismatch",
        )
    toks = [
        read_json(f"raw/llama2-7b-npu/smoke-{m}.json")["generated_token_ids"]
        for m in ("eager", "stage1", "stage2")
    ] + [
        read_json(f"raw/llama2-7b-cuda/smoke-{m}.json")["generated_token_ids"]
        for m in ("eager", "fused")
    ]
    require(all(t == toks[0] for t in toks), "Llama cross-platform token mismatch")

    # 5. BF16 CUDA PPL
    bf16 = read_json("raw/qwen14b-bf16-cuda/ppl.json")
    require(
        close(
            bf16["ppl"], summary["qwen14b_bf16_cuda_a800"]["wikitext2_ppl_serving_bf16"]
        ),
        "BF16 PPL mismatch",
    )

    print("PASS: SliceGPT 2026-12-06 hardware evidence capsule verified.")


if __name__ == "__main__":
    main()
