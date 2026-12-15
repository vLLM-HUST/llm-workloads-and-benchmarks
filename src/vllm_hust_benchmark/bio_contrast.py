"""Matched-start statistics and decisions. Never pool launches as independent calls."""

import math
import random
import statistics
from collections import Counter

import numpy as np

from .bio_acquire import require
from .bio_catalog import CORE, fingerprint


def estimate(ratios, bootstrap):
    require(
        len(ratios) > 0 and all(math.isfinite(v) and v > 0 for v in ratios),
        "Nonpositive or nonfinite ratio",
    )
    logs = np.log(ratios)
    n = len(ratios)
    value = {"ratio": math.exp(float(logs.mean())), "pairs": n, "by_pair": ratios}
    if n == 1:
        return value
    rng = random.Random(bootstrap["seed"])
    size = bootstrap["resamples"]
    draws = np.array(rng.choices(range(n), k=size * n)).reshape(size, n)
    points = np.exp(logs[draws].mean(axis=1))
    tail = (1 - bootstrap["confidence"]) / 2
    low, high = np.quantile(points, [tail, 1 - tail], method="linear")
    return value | {
        "ci95": [float(low), float(high)],
        "log_sd": float(logs.std(ddof=1)),
        "AB": statistics.geometric_mean(ratios[::2]),
        "BA": statistics.geometric_mean(ratios[1::2]),
    }


def verdict(estimate, gain, regression, *, complete=True, valid=True, matched=True):
    if not complete:
        return "incomplete"
    if not valid:
        return "quality_failed"
    if not matched:
        return "incomparable"
    if estimate["pairs"] < 6 or "ci95" not in estimate:
        return "insufficient"
    left, right = estimate["ci95"]
    require(0 < left <= right and math.isfinite(right), "Invalid confidence interval")
    if left > 1 + gain:
        return "improved"
    if right < 1 - regression:
        return "regressed"
    if left >= 1 - regression and right <= 1 + gain:
        return "within_tolerance"
    return "insufficient"


def pair_budget(log_sd):
    require(math.isfinite(log_sd) and log_sd >= 0, "Invalid calibration")
    return 8 if log_sd > 0.05 else 6


def arm_summary(records):
    work = Counter()
    for row in records:
        work.update(row["work"])
    elapsed = math.fsum(r["window_s"] for r in records)
    active = math.fsum(r["active_s"] for r in records)
    result = {
        "steady": sum(r["count"] for r in records),
        "window_s": elapsed,
        "active_s": active,
        "gap_s": elapsed - active,
        "work": dict(work),
        "rates_per_s": {name: count / elapsed for name, count in work.items()},
    }
    for metric in ("p50_ms", "p90_ms", "first_ms"):
        result[metric] = statistics.geometric_mean(r[metric] for r in records)
    for metric in (
        "peak_allocated_bytes",
        "peak_reserved_bytes",
        "rss_bytes",
        "allocated_growth_bytes",
    ):
        result[metric] = max(r[metric] for r in records)
    return result


def aggregate(plan, pairs, usage):
    require(
        [p["pair"] for p in pairs] == list(range(len(plan["orders"])))
        and [p["order"] for p in pairs] == plan["orders"],
        "Incomplete pair set",
    )
    config = plan["config"]
    formal = plan["mode"] == "compare"
    matrix = []
    for key in CORE:
        a, b = ([p["arms"][arm][key] for p in pairs] for arm in "AB")
        latency = estimate(
            [
                base["p50_ms"] / candidate["p50_ms"]
                for base, candidate in zip(a, b, strict=True)
            ],
            plan["bootstrap"],
        )
        rate = estimate(
            [
                candidate["rates_per_s"]["jobs"] / base["rates_per_s"]["jobs"]
                for base, candidate in zip(a, b, strict=True)
            ],
            plan["bootstrap"],
        )
        decision = (
            verdict(latency, config["gain"], config["regression"])
            if formal
            else "descriptive"
        )
        role = (
            "primary"
            if key == plan["primary"]
            else "control"
            if key in plan["controls"]
            else "guard"
        )
        matrix.append(
            {
                "case": key,
                "role": role,
                "A": arm_summary(a),
                "B": arm_summary(b),
                "input": a[0]["input_sha256"],
                "latency": latency,
                "jobs_per_second": rate,
                "verdict": decision,
                "status": "passed",
                "reference": "passed",
                "explicit_invalid": 0,
                "downstream_quality": "not_evaluated",
            }
        )
    primary = next(r for r in matrix if r["role"] == "primary")
    worst = min(matrix, key=lambda r: r["latency"]["ratio"])
    guards = [
        r["case"]
        for r in matrix
        if r["case"] in plan["guards"]
        and r["verdict"] not in {"improved", "within_tolerance"}
    ]
    engines = [engine for pair in pairs for engine in pair["engines"]]
    order_warning = []
    if formal:
        for row in matrix:
            lat = row["latency"]
            if (
                max(lat["AB"], lat["BA"]) > 1 + config["gain"]
                and min(lat["AB"], lat["BA"]) < 1 - config["regression"]
            ):
                order_warning.append(row["case"])
    recommend = (
        formal
        and primary["verdict"] == "improved"
        and not (
            guards
            or order_warning
            or plan["prereqs"]["calibration_warnings"]
            or usage["seconds"]["unknown"]
        )
    )
    summary = {
        "plan_sha256": fingerprint(plan),
        "mode": plan["mode"],
        "device": plan["device"],
        "arms": {k: v["head"] for k, v in config["arms"].items()},
        "planned_pairs": len(plan["orders"]),
        "complete_pairs": len(pairs),
        "total_starts": len(engines),
        "cases": matrix,
        "worker_usage": usage,
        "primary": primary["case"],
        "worst_case": worst["case"],
        "guards_blocking": guards if formal else [],
        "order_warning": order_warning,
        "recommend": recommend,
        "pairs": pairs,
        "startup": {
            arm: {
                profile: {
                    metric: statistics.median(
                        e[metric]
                        for e in engines
                        if e["arm"] == arm and e["profile"] == profile
                    )
                    for metric in ("engine_construct_ms", "process_to_first_call_ms")
                }
                for profile in plan["profiles"]
            }
            for arm in "AB"
        },
        "steady": sum(r[arm]["steady"] for r in matrix for arm in "AB"),
        **{
            metric: sum(e[metric] for e in engines)
            for metric in ("requests", "checks", "recoveries")
        },
    }
    if plan["mode"] == "calibrate":
        summary["formal_pairs"] = pair_budget(primary["latency"]["log_sd"])
        summary["calibration_warnings"] = [
            r["case"]
            for r in matrix
            if not 1 - config["regression"]
            <= r["latency"]["ratio"]
            <= 1 + config["gain"]
        ]
    return summary


LABELS = {
    "improved": "改善",
    "regressed": "退化",
    "insufficient": "证据不足",
    "within_tolerance": "容忍范围内",
    "descriptive": "仅描述",
}


def render(plan, summary):
    mode = plan["mode"]
    names = {
        "calibrate": "同版本 A/A 校准",
        "qualify": "双版本预跑",
        "compare": "跨版本 A/B 评价",
    }
    lines = [
        "# " + names[mode],
        "",
        "同一份基线分别安装到两个环境，估计正常波动和运行顺序的影响。"
        if mode == "calibrate"
        else plan["config"]["hypothesis"],
        "",
        (
            f"单卡 {plan['device'][1]}，A 为 `{summary['arms']['A'][:12]}`，B 为 `{summary['arms']['B'][:12]}`。"
            f"已完成 {summary['complete_pairs']} 对，{summary['requests']} 条请求，其中 {summary['steady']} 条稳态，"
            f"{summary['recoveries']} 条拒绝后恢复。{summary['checks']} 项参考判据通过，0 条显式无效。未评价下游质量。"
        ),
        "",
    ]
    if mode == "compare":
        primary = next(r for r in summary["cases"] if r["role"] == "primary")
        worst = next(r for r in summary["cases"] if r["case"] == summary["worst_case"])
        recommendation = (
            "本协议支持在所测范围内考虑合入。"
            if summary["recommend"]
            else "本实验不自动推荐合入。"
        )
        lines += [
            f"**主用例 {primary['case']} 判定为{LABELS[primary['verdict']]}。{recommendation}**",
            f"延迟比最低的是 {worst['case']}，为 {worst['latency']['ratio']:.4f}。"
            "保护项未满足条件的用例为 "
            + ("、".join(summary["guards_blocking"]) or "无")
            + "。",
            "校准偏移告警为 "
            + ("、".join(plan["prereqs"]["calibration_warnings"]) or "无")
            + "。正式顺序分组方向明显相反的用例为 "
            + ("、".join(summary["order_warning"]) or "无")
            + "。",
            "任何退化均待独立归因，整体计时不能定位瓶颈。",
            "",
        ]
    elif mode == "calibrate":
        lines += [
            (
                f"依据主用例配对对数比标准差和预先约定的预算规则，正式实验采用 {summary['formal_pairs']} 对。"
                "校准数据仅用于估计波动和顺序影响。"
            ),
            "",
        ]
    else:
        lines += ["本次仅核对两版功能与协议。单对数据不作性能判定。", ""]
    lines += [
        "| 用例 | A p50 ms | B p50 ms | A/B | 95% 区间 | 吞吐 B/A | 判定 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary["cases"]:
        x = r["latency"]
        ci = "–".join(f"{v:.4f}" for v in x.get("ci95", [])) or "未估计"
        lines.append(
            f"| {r['case']} | {r['A']['p50_ms']:.3f} | {r['B']['p50_ms']:.3f} | {x['ratio']:.4f} | {ci} | {r['jobs_per_second']['ratio']:.4f} | {LABELS[r['verdict']]} |"
        )
    lines += [
        "",
        (
            "计时从输入准备完成至完整输出抵达 CPU。每次启动计算 10 次稳态调用的中位数，表中跨启动取几何平均。"
            "吞吐按完整稳态窗口的调用次数计算。两种比值均以大于 1 表示改善。仅 p50 用于正式判定。"
        ),
        (
            f"改善门槛为 {1 + plan['config']['gain']:.3f}，退化门槛为 {1 - plan['config']['regression']:.3f}。"
            "按整对启动重采样 20,000 次，报告百分位区间。样本量较小，区间仅反映本轮观察到的波动。"
        ),
        "",
        "| 用例 | 峰值 allocated MiB A / B | 峰值 reserved MiB A / B | 最大观测 RSS MiB A / B |",
        "|---|---:|---:|---:|",
    ]
    for r in summary["cases"]:
        cols = [
            " / ".join(f"{r[k][m] / 2**20:.1f}" for k in "AB")
            for m in ("peak_allocated_bytes", "peak_reserved_bytes", "rss_bytes")
        ]
        lines.append("| " + r["case"] + " | " + " | ".join(cols) + " |")
    lines += [
        "",
        "峰值来自工作进程分配器，RSS 为请求完成后采样。引擎构造、首调用、窗口间隔、逐对数据及证据相对路径见同目录 `summary.json`。",
        f"冻结计划 SHA-256 为 `{summary['plan_sha256']}`。",
    ]
    if mode != "qualify":
        lines += [
            "",
            "| 用例 | AB 顺序延迟比 | BA 顺序延迟比 | 对数比标准差 |",
            "|---|---:|---:|---:|",
        ]
        for row in summary["cases"]:
            lat = row["latency"]
            lines.append(
                f"| {row['case']} | {lat['AB']:.4f} | {lat['BA']:.4f} | {lat['log_sd']:.4f} |"
            )
        lines += [
            "",
            "两种顺序分别汇总，作为顺序影响的诊断。小样本无法分离顺序、时段和主机负载的贡献。",
        ]
    return "\n".join(lines) + "\n"
