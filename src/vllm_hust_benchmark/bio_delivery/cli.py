"""Freeze a plan, evaluate observations or verify a delivery archive offline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from ..bio_io import publishing
from .account import account
from .contract import Invalid, plan, require

FILES = ("plan.json", "events.json", "report.json", "summary.md")


REASONS = {
    "not_sent": "未发出",
    "no_record": "无观测记录",
    "missing_terminal": "缺终态",
    "missing_criterion": "未登记判据",
    "quality_unknown": "缺质量结论",
    "quality_failed": "质量未通过",
    "missing_fields": "缺必需字段",
    "unauthorized_fields": "返回未授权字段，整项失格",
    "repeat_delivery": "重复交付",
    "late": "迟到",
    "failed": "尝试失败",
    "rejected": "拒绝",
    "cancelled": "取消",
    "timeout": "超时",
}


def encode(data):
    return (
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n"
    ).encode()


def show(value):
    return "未知" if value is None else str(value)


def completion(value, state):
    if value is None and state == "not_met":
        return "未达标"
    return show(value)


def summary(report):
    counts = report["counts"]
    cost = report["resources"]
    rate = counts["confirmed_group_rate"]
    resource_status = {
        "absent": "无资源记录",
        "partial": "缺少释放记录",
        "recorded": "所报区间均已闭合",
    }
    lines = [
        "# 离线交付复核 · v1",
        "",
        f"计划 {counts['planned_results']} 项，最终合格 {counts['qualified_unique']} 项，"
        f"准时合格 {counts['on_time_unique']} 项。",
        f"准时交齐 {counts['complete_groups']}/{counts['group_count']} 组"
        + (f"（已证实比例 {rate:.2%}）" if rate is not None else "（空清单）")
        + f"，证据不足的组数为 {counts['unknown_groups']}。",
        f"{resource_status[cost['state']]}。设备占用合计 {show(cost['total_device_time'])}，已闭合区间合计 "
        f"{show(cost['visible_device_time'])}，时间单位 {report['unit']}。",
        "",
        "仅核算本次观测。样本不可用于部署比较，候选收益未评估，未提供发行授权。",
        "",
        "| 组 | 交齐判定 | 最后一项合格时刻 |",
        "| --- | --- | --- |",
    ]
    for g in report["groups"]:
        lines.append(
            f"| {g['group']} | {g['state']} | {completion(g['completed_at'], g['state'])} |"
        )
    lines.extend(
        [
            "",
            "| 结果 | 组 | 截止 | 首次合格 | 判定 | 观测原因（含先前尝试） |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in report["results"]:
        reasons = "、".join(REASONS[code] for code in r["reasons"])
        lines.append(
            f"| {r['result']} | {r['group']} | {r['due']} | "
            f"{completion(r['qualified_at'], r['state'])} | {r['state']} | {reasons or '—'} |"
        )
    lines.extend(
        [
            "",
            "on_time 为准时，not_met 为已知未达标，unknown 为缺证。"
            "编号按各类原始标识分别升序编排，从 1 开始。详见 report.json。",
        ]
    )
    return ("\n".join(lines) + "\n").encode()


def outputs(plan_bytes, event_bytes):
    report = account(plan_bytes, event_bytes)
    return report["counts"], {
        "report.json": encode(report),
        "summary.md": summary(report),
    }


def seal(contents):
    return encode(
        dict(
            schema="bio.delivery-seal.v1",
            files={
                key: dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
                for key, raw in contents.items()
            },
        )
    )


def read_file(path):
    require(not path.is_symlink() and path.is_file(), "invalid_file")
    return path.read_bytes()


def evaluate(frozen, events, output):
    originals = {"plan.json": read_file(frozen), "events.json": read_file(events)}
    counts, reports = outputs(originals["plan.json"], originals["events.json"])
    contents = originals | reports
    index = seal(contents)
    try:
        with publishing(output, (frozen, events)) as stage:
            for key, raw in (contents | {"seal.json": index}).items():
                (stage / key).write_bytes(raw)
    except ValueError:
        raise Invalid("output_conflict") from None
    return dict(counts=counts, seal_sha256=sha256(index).hexdigest())


def verify(root, digest):
    require(root.is_dir() and not root.is_symlink(), "invalid_directory")
    require(
        {p.name for p in root.iterdir()} == {*FILES, "seal.json"}, "archive_members"
    )
    index = read_file(root / "seal.json")
    require(sha256(index).hexdigest() == digest, "seal_digest")
    contents = {key: read_file(root / key) for key in FILES}
    require(seal(contents) == index, "file_digest")
    counts, fresh = outputs(contents["plan.json"], contents["events.json"])
    require(all(contents[k] == raw for k, raw in fresh.items()), "replay_mismatch")
    return dict(counts=counts, seal_sha256=digest, replay="identical")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="bio-benchmark delivery", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="Validate and print the plan SHA-256")
    freeze.add_argument("plan", type=Path)
    run = commands.add_parser("evaluate", help="Create a new sealed directory")
    run.add_argument("plan", type=Path)
    run.add_argument("events", type=Path)
    run.add_argument("--output", type=Path, required=True)
    check = commands.add_parser(
        "verify", help="Check the trusted seal and rebuild both reports"
    )
    check.add_argument("archive", type=Path)
    check.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            raw = read_file(args.plan)
            plan(raw)
            print(sha256(raw).hexdigest())
            return
        if args.command == "evaluate":
            result = evaluate(args.plan, args.events, args.output)
        else:
            result = verify(args.archive, args.sha256)
        print(json.dumps(result, sort_keys=True))
    except (Invalid, OSError) as exc:
        print(
            json.dumps({"error": str(exc) if isinstance(exc, Invalid) else "io_error"}),
            file=sys.stderr,
        )
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
