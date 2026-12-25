#!/usr/bin/env python3
"""Self-contained integrity and consistency verifier for slicegpt-qwen38-27b-a800-20261226."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "vllm-hust-evidence-manifest/v1"
    assert manifest["report_id"] == "slicegpt-qwen38-27b-a800-20261226"

    for entry in manifest["files"]:
        fp = ROOT / entry["path"]
        assert fp.is_file(), f"Missing manifest file: {entry['path']}"
        assert fp.stat().st_size == entry["bytes"], f"Size mismatch: {entry['path']}"
        assert sha256_file(fp) == entry["sha256"], f"SHA-256 mismatch: {entry['path']}"

    # Verify SHA256SUMS matches every listed file
    for raw_line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        digest, rel = line.split("  ", 1)
        fp = ROOT / rel
        assert fp.is_file(), f"Missing SHA256SUMS file: {rel}"
        assert sha256_file(fp) == digest, f"SHA256SUMS mismatch: {rel}"

    summary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    dense = json.loads(
        (ROOT / "evidence" / "a800_dense_serving.json").read_text(encoding="utf-8")
    )
    s020 = json.loads(
        (ROOT / "evidence" / "a800_s020_wikitext_serving.json").read_text(
            encoding="utf-8"
        )
    )
    s020_chat = json.loads(
        (ROOT / "evidence" / "a800_s020_chatcal_serving.json").read_text(
            encoding="utf-8"
        )
    )
    s025 = json.loads(
        (ROOT / "evidence" / "a800_s025_wikitext_serving.json").read_text(
            encoding="utf-8"
        )
    )
    tk = json.loads(
        (ROOT / "evidence" / "qwen38_27b_toolkit_ppl.json").read_text(encoding="utf-8")
    )

    # Check serving PPL aligns with PyTorch toolkit reference PPL within <= 0.005
    tk_by_name = {r["name"]: r["ppl"] for r in tk["runs"]}
    assert abs(dense["serving_ppl"] - tk["dense_ppl"]) < 0.005
    assert abs(s020["serving_ppl"] - tk_by_name["s020-u4096"]) < 0.005
    assert abs(s025["serving_ppl"] - tk_by_name["s025-u3840"]) < 0.005

    # Check throughput speedups match summary
    dense_tps = dense["bench_total_tok_s"]
    assert (
        abs(
            (s020["bench_total_tok_s"] / dense_tps - 1.0) * 100.0
            - summary["a800_serving_runs"]["s020_wikitext"]["throughput_gain_pct"]
        )
        < 0.1
    )
    assert (
        abs(
            (s020_chat["bench_total_tok_s"] / dense_tps - 1.0) * 100.0
            - summary["a800_serving_runs"]["s020_chatcal"]["throughput_gain_pct"]
        )
        < 0.1
    )
    assert (
        abs(
            (s025["bench_total_tok_s"] / dense_tps - 1.0) * 100.0
            - summary["a800_serving_runs"]["s025_wikitext"]["throughput_gain_pct"]
        )
        < 0.1
    )

    gates_path = ROOT / "evidence" / "a800_serving_gates.json"
    assert gates_path.is_file(), "Missing a800_serving_gates.json"
    gates = json.loads(gates_path.read_text(encoding="utf-8"))
    assert gates.get("result") == "passed", "Serving acceptance gates did not all pass"
    assert (
        gates["gates"]["gate1_disabled_dense"]["generated_token_ids"]
        == gates["gates"]["gate5a_disable_dense"]["generated_token_ids"]
    )
    assert (
        gates["gates"]["gate1_disabled_dense"]["generated_token_ids"]
        == gates["gates"]["gate5b_config_rollback_dense"]["generated_token_ids"]
    )
    assert (
        gates["gates"]["gate1_disabled_dense"]["generated_token_ids"]
        == gates["gates"]["gate5c_forget_dense"]["generated_token_ids"]
    )

    print("OK: slicegpt-qwen38-27b-a800-20261226 capsule verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
