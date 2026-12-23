"""One presentation for archive, campaign, analytics and release reports."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .bio_acquire import require, save
from .bio_analysis.evidence import publishing
from .bio_analysis.render import Report
from .bio_catalog import digest
from .bio_quality import SCHEMA, aggregate, observe
from .bio_quality_inputs import (
    archive,
    attempts,
    campaign,
    candidate,
    historical,
    views,
)
from .bio_registry import read_document as read

FILTER = """<div class="quality-filter">
<label>筛选 <input type="search" placeholder="用例、任务、配置 ID 或档案"></label>
<select aria-label="任务结果">
<option value="">全部状态</option><option>无效</option><option>未定义</option>
<option>未知</option><option>未完成</option><option>参考不一致</option><option>已核验</option>
</select> <span aria-live="polite"></span></div>"""
SCRIPT = """<script>
(() => {
 const table = document.currentScript.previousElementSibling;
 const search = table.previousElementSibling;
 const [query, status, counter] = search.querySelectorAll('input,select,span');
 const rows = table.querySelectorAll("tbody tr");
 function filter() {
   let count = 0;
   const text = query.value.trim().toLowerCase();
   for (const row of rows) {
     row.hidden = !(row.textContent.toLowerCase().includes(text) &&
                    row.cells[1].textContent.includes(status.value));
     if (!row.hidden) count++;
   }
   counter.textContent = count + ' / ' + rows.length + ' 行';
 }
 for (const field of [query,status]) field.addEventListener('input', filter);
 filter();
})();
</script>"""


def speed(value):
    if value is None:
        return "未知"
    return f"{value:.3f}" if value == 0 or value >= 0.001 else f"{value:.3g}"


def label(case):
    states = case["validity"]
    flags = [
        text
        for key, text in (
            ("invalid", "无效"),
            ("undefined", "未定义"),
            ("unknown", "未知"),
            ("not_applicable", "未完成"),
        )
        if states.get(key)
    ]
    if case["reference"].get("failed"):
        flags.append("参考不一致")
    if case["reason"] and case["reason"] != "unverified":
        flags.append(case["reason"])
    if case["reference"].get("unknown"):
        flags.append("参考未知")
    return " · ".join(flags) or "已核验"


def sections(out, data):
    require(data["schema"] == SCHEMA, "Unknown quality schema")
    out.section("离线任务有效产出")
    if data["source"] == "synthetic":
        out.text("教学示例使用合成时钟与判据，仅用于练习读表。")
    else:
        out.text(
            "当前指输入运行或候选包所对应的版本。历史仅用于追溯，跨版本性能不可直接复用。"
        )
    out.text(
        "范围为离线套件与分组运行。当前与历史独立统计，专项实验和 HTTP 请求不混入。"
        "参考一致、任务有效与下游质量分别判定。下游质量未评估。"
    )
    out.text(
        "旧表中的显式无效只统计参考指标标记。下表另计已记录的任务判据。原始和有效吞吐共用稳态窗口，含失败与调用间隔。有效要求执行完成、参考通过且任务判据满足。"
        "未知表示证据不足，此时只读已证实的下界。有效列的 0.000 表示已确认零产出。"
        "核验率按已完成工作量计算，窗口异常时不计算速率。"
    )
    for scope, title in (("current", "当前"), ("history", "历史")):
        entries = data[scope]
        if not entries:
            out.text(title + "没有纳入离线套件记录。")
            continue
        cases = [(e, c) for e in entries for c in e["cases"]]
        totals = Counter()
        for _, c in cases:
            totals.update(c["validity"])
        faults = sum(f["requests"] for e in entries for f in e["faults"])
        out.section(f"{title} · {len(cases)} 行")
        out.sections.append(
            '<div class="metrics">'
            + "".join(
                f'<div class="stat">{k}<strong>{value:,}</strong></div>'
                for k, value in (
                    ("稳态请求", sum(totals.values())),
                    ("任务无效", totals["invalid"]),
                    ("未定义", totals["undefined"]),
                    ("未知", totals["unknown"]),
                )
            )
            + "</div>"
        )
        out.text(
            f"全部阶段 {sum(c['requests'] for _, c in cases):,} 条，其中任务无效 {sum(c['all_validity'].get('invalid', 0) for _, c in cases):,} 条。稳态 {sum(totals.values()):,} 条。"
            f"稳态任务有效 {totals['valid']:,}，无效 {totals['invalid']:,}，未定义 {totals['undefined']:,}，"
            f"未知 {totals['unknown']:,}，未完成 {totals['not_applicable']:,}。另有 {faults:,} 条故障注入记录。"
        )

        def rank(pair):
            c = pair[1]
            return (
                0
                if c["failed"]
                or c["validity"].get("invalid")
                or c["validity"].get("undefined")
                or c["reference"].get("failed")
                else 1
                if c["reason"]
                else 2
            )

        rows = []
        detail = []
        for e, c in sorted(cases, key=rank):
            v = c["validity"]
            coverage = c["verification_fraction"]
            rows.append(
                [
                    c["case"],
                    label(c),
                    speed(c["raw_jobs_s"]),
                    speed(c["effective_jobs_s"]),
                    speed(c["verified_lower_jobs_s"]),
                    f"{coverage:.1%}" if coverage is not None else "—",
                    c["steady"],
                    v.get("invalid", 0),
                    v.get("undefined", 0),
                    v.get("unknown", 0),
                    c["failed"],
                    c["reference"].get("passed", 0),
                    c["requests"],
                    c["all_validity"].get("invalid", 0),
                    f"{c['window_ns'] / 1e9:.6f}" if c["window_ns"] else "—",
                    f"{c['gap_fraction']:.1%}"
                    if c["gap_fraction"] is not None
                    else "—",
                    e["group"] or "—",
                    c["task"],
                    c["profile"],
                    "未知"
                    if e.get("prerequisites") is None
                    else "前置"
                    if c["case"] in e["prerequisites"]
                    else "目标",
                    c["configuration_id"][:12],
                    e["archive"],
                    c.get("mapping", "—"),
                    "试跑" if e.get("pilot") else "—",
                ]
            )
            if c["sample_unit"] and c["sample_unit"] != "jobs":
                detail.append(
                    [
                        c["case"],
                        c["sample_unit"],
                        c["samples"],
                        c["verified_samples"],
                        speed(c["effective_samples_s"]),
                        speed(c["verified_lower_samples_s"]),
                        e["archive"],
                    ]
                )
        out.sections.append(FILTER)
        out.table(
            "用例|状态|原始 jobs/s|有效 jobs/s|下界 jobs/s|核验率|稳态|无效|未定义|未知|失败|参考通过|全期|全期无效|窗口 s|间隔|分组|任务|配置名|角色|配置 ID|档案|历史映射|试跑",
            rows,
        )
        out.sections.append(SCRIPT)
        if detail:
            out.text(
                "批内有独立判据的样本按下列单位计数。整批引用同一判据的任务只计 jobs。"
            )
            out.table("用例|样本单位|总数|有判据|有效样本/s|下界样本/s|档案", detail)
    if data["attempts"]:
        out.table(
            "分组|尝试|状态|复用|原因",
            [
                [a["group"], a["attempt"], a["status"], a["reused"], a["reason"]]
                for a in data["attempts"]
            ],
        )


def markdown(data):
    out = Report()
    sections(out, data)
    return "\n\n".join(out.markdown[1:])


def write(dest, data):
    out = Report()
    sections(out, data)
    out.markdown[0] = "# BioVLLM 离线任务有效产出"
    md, html = out.finish(title="BioVLLM 离线任务有效产出", heading="离线任务有效产出")
    save(dest / "quality.json", data)
    (dest / "quality.md").write_text(md, encoding="utf-8")
    (dest / "quality.html").write_text(html, encoding="utf-8")


def demo():
    from .bio_catalog import fingerprint

    cases = []
    for name, flag in (
        ("example_valid", True),
        ("example_invalid", False),
        ("example_unknown", None),
    ):
        row = {
            "request_id": "example",
            "start_index": 0,
            "phase": "steady",
            "status": "passed",
            "work": {"jobs": 1},
            "started_ns": 0,
            "finished_ns": 500_000_000,
        }
        metrics = [] if flag is None else [{"scientific_output_valid": flag}]
        records = [observe("demo", row, {"passed": True, "metrics": metrics})]
        cases.append(
            dict(
                case=name,
                profile="demo",
                task="demo",
                configuration_id=fingerprint(name),
                records=records,
                **aggregate(records),
            )
        )
    return views(
        [
            {
                "group": "training",
                "archive": "demo",
                "prerequisites": [],
                "faults": [],
                "cases": cases,
            }
        ],
        source="synthetic",
    )


def released(package, expected):
    from .bio_analysis.delivery import unpack
    from .bio_service.packet import rebuild

    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / "replayed"
        rebuild(package, expected, dest, False)
        matrix = read(dest / "matrix.json")
        if "output_quality" in matrix:
            return matrix["output_quality"]
        with unpack(package, None) as folder:
            result = candidate(folder / "inputs", matrix)
            require(digest(package) == expected, "Changed release")
            return result


def main(argv):
    parser = argparse.ArgumentParser(
        description="Rebuild recorded offline output quality without inference."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo", action="store_true")
    for key in ("archive", "campaign", "history", "release"):
        src.add_argument("--" + key, type=Path)
    parser.add_argument(
        "--sha256", help="Pinned release digest, required for --release"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if bool(args.release) != bool(args.sha256):
        parser.error("Use --release with --sha256")
    sources = [
        p for p in (args.archive, args.campaign, args.history, args.release) if p
    ]
    with publishing(args.output, sources) as dest:
        if args.demo:
            data = demo()
        elif args.archive:
            data = views([archive(args.archive)])
        elif args.campaign:
            data = views(
                campaign(args.campaign),
                attempts=attempts(read(args.campaign / "summary.json")),
            )
        elif args.history:
            data = views(history=historical(args.history))
        else:
            data = released(args.release, args.sha256)
        write(dest, data)
    print(args.output / "quality.html")
