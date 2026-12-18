"""Read nine pinned, tracked benchmark summaries. Never read prompts, answers or private logs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


FILES = {
    "AGENTBENCH": (
        "agentbench-alfworld-all109-native-20261024.json",
        "7a5dc2ed6397a125f443b6628efd57a6c0b5da1addfc88f82ef953a2ba80534a",
    ),
    "FULL_DUPLEX_BENCH": (
        "full-duplex-fixed27-native-delivery-20261107.json",
        "d9ff71c420d067bb272e58ab92c8c24ed0f036da9bf7c301664d48cdf5a5082e",
    ),
    "GAIA": (
        "gaia-original-native-delivery-20261103.json",
        "5e556daca553a17801591da0a5ffe36992e6c6cf23bbc3a0cd75d03c7c1907bf",
    ),
    "LMSYS_CHAT": (
        "lmsys-original-native-delivery-20261103.json",
        "b2722d3dfc589cced594ff81421278f160b66c8fb0ad99d3570d1f8a14332e2a",
    ),
    "MLEBENCH": (
        "mlebench-nomad-native-delivery-20261108.json",
        "703642b3eb0909ac7809fc9bf1c7a77ea15311685481d1f69a821468f8735db8",
    ),
    "NATUREBENCH": (
        "naturebench-fixed3-native-delivery-20261106.json",
        "452b6761b16c3967eb4adb6135b6c0e1accd4726fa4e717671db5df4c61a1c02",
    ),
    "OSWORLD": (
        "osworld-fixed3-native-delivery-20261106.json",
        "55b833926f19a7273f484f9e2593e869b2455627b813f306e740e84a3b8e8ff6",
    ),
    "TAUBENCH": (
        "tau2-telecom-original-npu-20261022.json",
        "0a73b92c44cdb66ee181e03cfadeb119c31a34b4b2a092a3a37d67b52c118274",
    ),
    "WILDCHAT": (
        "wildchat-original-continuation-20261026.json",
        "9c1e0ab5586e0d0ec32ab19a1fa6b119baf4ca18cff61384e0aa9010e46a84b0",
    ),
}


def require(condition):
    if not condition:
        raise ValueError("Inconsistent historical receipt")


def read(root, source):
    name, pin = FILES[source]
    p = root / name
    require(p.is_file() and not p.is_symlink() and p.stat().st_size < 65536)
    raw = p.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == pin)
    data = json.loads(raw)
    require(data["source_id"] == source)
    return data


def table(counts, n):
    require(
        sum(counts.values()) == n > 0
        and all(type(v) is int and v >= 0 for v in counts.values())
    )
    x = sorted({a for a, _ in counts})
    y = sorted({b for _, b in counts})
    return dict(
        n=n,
        x=x,
        y=y,
        cells=[[counts.get((a, b), 0) for a in x] for b in y],
        labels="exact",
    )


def chat(data, wild):
    profile = data["native_profile"] if wild else data
    cap = profile["max_tokens" if wild else "output_budget"]
    n = profile[
        "all_original_assistant_positions_requested"
        if wild
        else "native_complete_original_prefix_requests"
    ]
    prompt, output = profile["prompt_tokens"], profile["completion_tokens"]
    require(
        len(prompt) == len(output) == n
        and all(type(v) is int and v > 0 for v in prompt + output)
    )
    require(max(output) <= cap and sum(profile["finish_reasons"].values()) == n)
    joint = {"输入 token × 实际输出 token": table(Counter(zip(prompt, output)), n)}
    if wild:
        ids, prefixes = (
            profile["request_original_row_indices"],
            profile["request_original_prefix_lengths"],
        )
        require(
            len(ids) == len(prefixes) == n
            and len(set(ids)) == profile["conversations_completed"]
        )
        joint["原始历史消息条数 × 输入 token"] = table(
            Counter(zip(prefixes, prompt)), n
        )
        require(profile["complete_original_history_teacher_forced"])
    return dict(
        joint=joint,
        totals={
            "输入 token 合计": sum(prompt),
            "实际输出 token 合计": sum(output),
            "每次输出上限": cap,
            "输出等于上限的请求数": output.count(cap),
            "会话数": len(
                profile[
                    "selected_original_rows"
                    if wild
                    else "fixed_original_conversation_positions"
                ]
            ),
        },
        bars={"停止原因": profile["finish_reasons"]},
        rows=n,
    )


def project(root):
    data = {k: read(root, k) for k in FILES}
    views = {}

    def add(k, scope, note, rows, bars, joint=None, totals=None):
        require(all(sum(g.values()) == rows for g in bars.values()))
        require(all(g["n"] == rows for g in (joint or {}).values()))
        views[k] = dict(
            source=k,
            sha=FILES[k][1],
            receipt_file=FILES[k][0],
            scope=scope,
            kind="历史执行复核",
            note=note,
            rows=rows,
            bars=bars,
            joint=joint or {},
            values=totals or {},
            metrics={},
            quantiles={},
        )

    for k in ("LMSYS_CHAT", "WILDCHAT"):
        wild = k == "WILDCHAT"
        note = (
            "Qwen3.5-27B，TP2。取原始完整历史，同一会话有两个续写位置。"
            if wild
            else "Qwen3-14B，TP1。全部触及上限，无法推断自然停止长度。"
        )
        add(
            k,
            "固定三段会话 · 续写请求",
            note + "依回执数组顺序配对，停止原因只有总数。未评分，无时序。"
            "不同模型和上限不可混排。",
            **chat(data[k], wild),
        )

    agent = data["AGENTBENCH"]
    groups = agent["groups"]
    require(
        sorted(i for g in groups for i in g["original_indices"]) == list(range(109))
    )
    names = dict(
        pick_and_place="拿取放置",
        pick_clean_then_place="清洁后放置",
        pick_heat_then_place="加热后放置",
        pick_cool_then_place="冷却后放置",
        look_at_obj="查看物体",
        pick_two_obj="拿取两件物品",
    )
    counts = {}
    for g in groups:
        score = g["official_overall"]["overall"]
        require(
            g["original_saved_score_equal"]
            and score["total"]
            == len(g["original_indices"])
            == g["original_tasks"]
            == score["pass"] + score["wrong"]
        )
        for label, key in (("通过", "pass"), ("未通过", "wrong")):
            counts[names[g["official_group"]], label] = score[key]
    total = agent["official_overall"]["overall"]
    require(
        sum(v for (_, label), v in counts.items() if label == "通过") == total["pass"]
    )
    add(
        "AGENTBENCH",
        "ALFWorld · 任务类别与原评分",
        "109 个任务，复用历史成绩。调用总量不能分配到任务类别。"
        "不外推其他 AgentBench 环境。",
        109,
        {"任务结果": {"通过": total["pass"], "未通过": total["wrong"]}},
        {"任务类别 × 结果": table(counts, 109)},
        {"历史调用总数": agent["native_model_calls_audited"]},
    )

    full = data["FULL_DUPLEX_BENCH"]
    keys = full["selected_samples"]
    require(len(set(keys)) == len(keys) == full["native_cases"] == 27)
    cells = Counter(tuple(k.split("/")[:2]) for k in keys)
    add(
        "FULL_DUPLEX_BENCH",
        "语音版本与场景 · 固定用例",
        "版本与场景绑定。空格表示未选入组合，不说明不支持。"
        "同一用例可有多个会话，不能用会话数作独立题量。",
        27,
        {"版本": dict(Counter(k.split("/")[0] for k in keys))},
        {"版本 × 场景": table(cells, 27)},
        {"会话数": full["native_sessions"]},
    )

    profiles = data["GAIA"]["profiles"]
    counts = {}
    for key in ("original_fixed_first3", "failed_second_task_only"):
        g = profiles[key]
        require(
            g["returned_tasks"] + g["failed_tasks"] == g["count"]
            and g["official_correct"] == 0
        )
        label = (
            ("首轮 " if key == "original_fixed_first3" else "重试 ")
            + str(g["model_timeout_seconds"])
            + " 秒"
        )
        counts[label, "返回"] = g["returned_tasks"]
        counts[label, "失败"] = g["failed_tasks"]
    add(
        "GAIA",
        "固定验证集 · 任务尝试",
        "首轮第二题失败后单独重试。两次选择范围不同，不能估计延长超时的收益。"
        "返回不代表答对，两轮均无正确答案。",
        4,
        {"任务尝试": {"返回": 3, "失败": 1}},
        {"尝试与超时条件 × 状态": table(counts, 4)},
        {"不同任务数": 3, "正确数": 0},
    )

    science = data["NATUREBENCH"]["tasks"]
    require(len({r["task_id"] for r in science}) == 3)
    attempts = [r["scientific_attempts"] for r in science]
    improvements = [r["best_aggregate_improvement"] for r in science]
    add(
        "NATUREBENCH",
        "固定三题 · 科研尝试与历史指标",
        "横轴为科研尝试次数，纵轴为回执字段 best_aggregate_improvement 原值。"
        "保留失败与空缺，25 次尝试的任务存在 11 次最终预测校验失败，最终相关系数和准确率为空。"
        "指标不能用作模型调用次数或推理加速比。",
        3,
        {"科研尝试次数": dict(Counter(map(str, attempts)))},
        {
            "科研尝试次数 × 历史最佳聚合改进值": table(
                Counter(zip(attempts, improvements)), 3
            )
        },
    )

    cases = data["OSWORLD"]["native_cases"]
    require(
        len({r["task_id"] for r in cases}) == 3
        and all(not r["uninterrupted_unmodified_run"] for r in cases)
    )
    add(
        "OSWORLD",
        "固定三题 · 已保存的界面操作与评分",
        "三条运行均有中断或修改。操作行数不能代表自然任务长度，"
        "评分无变化，无法据此判断关联。",
        3,
        {
            "已保存操作行数": dict(
                Counter(str(r["saved_gui_action_rows"]) for r in cases)
            )
        },
        {
            "已保存操作行数 × 原评分": table(
                Counter(
                    (r["saved_gui_action_rows"], r["original_score"]) for r in cases
                ),
                3,
            )
        },
    )

    tau = data["TAUBENCH"]
    tasks = tau["tasks"]
    require(
        [t["task_id"] for t in tasks] == tau["selected_samples"] and len(tasks) == 3
    )
    add(
        "TAUBENCH",
        "telecom_full · 加载器前三题",
        "仅固定三题，全部由用户侧停止。奖励来自环境断言，"
        "停止原因相同仍有失败。与 2285 条预检构成分开。",
        3,
        {"奖励": dict(Counter(str(t["reward"]) for t in tasks))},
        {
            "停止原因 × 奖励": table(
                Counter((t["termination_reason"], t["reward"]) for t in tasks), 3
            )
        },
    )

    mle = data["MLEBENCH"]
    run, grade = mle["original_run"], mle["frozen_submission_and_grade"]
    require(run["agent_exit_code"] == 124 and grade["original_grader_valid_submission"])
    add(
        "MLEBENCH",
        "NOMAD · 一次限时任务",
        "任务达到时间上限退出。保留的提交通过原评分器。"
        "46 次成功响应同属一次任务，不能把任务分数复制给每个请求。",
        1,
        {"任务退出": {"超时": 1}},
        totals={
            "模型请求": run["real_model_requests"],
            "成功响应": run["successful_model_responses"],
            "原评分器 mean-column-wise-rmsle": grade["official_score"],
        },
    )
    return dict(schema="studio-native-receipts/1", views=views)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--receipts",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs/workload-data/validation",
    )
    args = parser.parse_args()
    report = project(args.receipts)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        f.write("\n")
