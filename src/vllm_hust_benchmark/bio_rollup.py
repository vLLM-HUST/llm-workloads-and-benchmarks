"""Cross-suite reporting. Only verified, complete archives supply measurements."""

from collections import Counter
from pathlib import Path

from .bio_catalog import digest
from .bio_registry import read_document


def extract(root):
    """Call after bio.verify, which checks hashes, clocks, counters and raw tensors."""
    root = Path(root)
    manifest = read_document(root / "manifest.json")
    summary = read_document(root / "summary.json")
    invalid = Counter()
    for run in manifest["runs"]:
        if run["fault"]:
            continue
        reference = read_document(root / run["directory"] / "comparison.json")
        for req in reference["comparisons"]:
            if any(m.get("scientific_output_valid") is False for m in req["metrics"]):
                invalid[req["case_id"]] += 1
    rows = []
    for case in summary["cases"]:
        q = case["pooled_steady"]["quantiles_ms"]
        starts = case["per_start"]
        active = sum(start["active_call_seconds"] for start in starts)
        window = case["sum_steady_windows_seconds"]
        rows.append(
            {
                "case": case["case_id"],
                "profile": case["profile_id"],
                "task": case["task_id"],
                "scale": case["scale"],
                "starts": len(starts),
                "steady": case["pooled_steady"]["count"],
                "p50_ms": q["0.5"],
                "p90_ms": q["0.9"],
                "active_s": active,
                "window_s": window,
                "gap_fraction": 1 - active / window,
                "work": case["work"],
                "rates_per_second": case["rates_per_second"],
                "peak_allocated_bytes": max(s["peak_allocated_bytes"] for s in starts),
                "peak_reserved_bytes": max(s["peak_reserved_bytes"] for s in starts),
                "reference_parity": "passed",
                "explicitly_invalid_all_phases": invalid[case["case_id"]],
            }
        )
    return {
        "archive": str(root),
        "result_sha256": digest(root / "result.json"),
        "manifest_sha256": digest(root / "manifest.json"),
        "suite_sha256": manifest["suite_sha256"],
        "registry": manifest["registry"],
        "pilot": summary["pilot"],
        "protocol": summary["protocol"],
        "scientist": manifest["sources"]["scientist"]["head"],
        "benchmark": manifest["sources"]["benchmark"]["head"],
        "device": read_document(root / "device.json")["name"],
        "requests": summary["request_count"],
        "checks": summary["numerical_checks"],
        "recoveries": summary["rejected_inputs"],
        "faults": len(summary["faults"]),
        "cases": rows,
        "explicitly_invalid_all_phases": sum(invalid.values()),
    }


def render(receipt):
    lines = [
        "# BioVLLM · 分组执行报告",
        "",
        "计划摘要 " + receipt["plan_sha256"],
        "",
        "整体检查" + ("通过" if receipt["passed"] else "未通过或未完成"),
        "",
        "| 组 | 状态 | 尝试 | 详情 |",
        "|---|---|---:|---|",
    ]
    for name, group in receipt["groups"].items():
        reason = group.get("reason", "").replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {name} | {group['status']} | {len(group['attempts'])} | {reason} |"
        )
    lines += [
        "",
        "只汇总通过独立参考与原件复核的结果。显式无效数含所有阶段，零不代表下游质量通过。",
        "延迟为准备好输入至原生调用返回 CPU 结果。吞吐按含调用间隔的稳态窗口计算。",
        "峰值为各次调用后观测到的最大分配量。各任务的实际工作量与速率见 summary.json。",
    ]
    for name, group in receipt["groups"].items():
        if group["status"] != "passed":
            continue
        r = group["measurements"]
        mode = "试跑，不能用作正式基线" if r["pilot"] else "正式协议"
        lines += [
            "",
            f"## {name} · {mode}",
            "",
            f"Scientist {r['scientist'][:12]} / Benchmark {r['benchmark'][:12]} / {r['device']}",
            "",
            (
                f"请求 {r['requests']}，参考判据 {r['checks']}，拒绝恢复 {r['recoveries']}，"
                f"异常关闭 {r['faults']}，显式无效请求 {r['explicitly_invalid_all_phases']}。"
            ),
            "",
            f"原始记录 `{r['archive']}`",
            "",
            "| 任务 | 用例 | 稳态次数 | p50 ms | p90 ms | jobs/s | 间隔占比 | 峰值 MiB | 显式无效 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for c in r["cases"]:
            lines.append(
                f"| {c['task']} | {c['case']} | {c['steady']} | {c['p50_ms']:.3f} | "
                f"{c['p90_ms']:.3f} | {c['rates_per_second']['jobs']:.3f} | "
                f"{c['gap_fraction']:.2%} | {c['peak_allocated_bytes'] / 2**20:.1f} | "
                f"{c['explicitly_invalid_all_phases']} |"
            )
        workload = [
            (c["case"], key, count, c["rates_per_second"][key])
            for c in r["cases"]
            for key, count in c["work"].items()
            if count
            and key
            in ("input_sequences", "input_residues", "generated_tokens", "cells")
        ]
        if workload:
            lines += [
                "",
                "| 用例 | 工作单位 | 稳态总量 | 每秒完成量 |",
                "|---|---|---:|---:|",
            ]
            for case, key, count, rate in workload:
                lines.append(f"| {case} | {key} | {count} | {rate:.3f} |")
    if "output_quality" in receipt:
        from .bio_quality_report import markdown

        lines[2:2] = [markdown(receipt["output_quality"]), ""]
    return "\n".join(lines) + "\n"
