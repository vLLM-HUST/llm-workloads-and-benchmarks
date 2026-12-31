"""Offline deployment checks and trace reconstruction. No remote service access."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from ..bio_delivery.cli import encode, read_file
from ..bio_delivery.contract import Invalid, decode, require
from ..bio_io import publishing
from .identity import compare
from .trace import trace


def summary(doc):
    if "components" in doc:
        lines = [
            "# 部署身份检查",
            "",
            "身份准入" + ("通过" if doc["identity_admitted"] else "阻断"),
            "",
            "| 组件 | 变化项 | 复测范围 |",
            "| --- | --- | --- |",
        ]
        for row in doc["components"]:
            lines.append(
                f"| {row['component']} | {', '.join(row['changed']) or '相同'} | {', '.join(row['select']) or '—'} |"
            )
        lines.extend(["", "## 阻断项", ""])
        for row in doc["blockers"]:
            lines.append("- " + " ".join(row.values()))
        if not doc["blockers"]:
            lines.append("无。选测项仍须单独执行。")
    else:
        counts, cost = doc["counts"], doc["resources"]
        full = cost["total_device_ns"]
        lines = [
            "# 调用与资源复核",
            "",
            f"来源 {doc['origin']}，请求 {counts['requests']}，派发 {counts['scheduled']}，已绑定物理调用 {counts['bound_physical']}，联合派发 {counts['shared']}。",
            f"占用范围 {cost['scope']}，可见并集 {cost['visible_union_ns'] if cost['visible_union_ns'] is not None else '未知'} ns。完整设备占用 {full if full is not None else '未知'} ns。",
            "",
            "| 任务 | API | 组 | 结果 | 调用路径 | 服务终态 | 客户端观测 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in doc["requests"]:
            chain = " → ".join(p["call"] or "?" for p in r["path"])
            lines.append(
                f"| {r['task']} | {r['api']} | {r['group']} | {r['result']} | {chain} | {r['terminal'] or '未知'} | {r['client'] or '未知'} |"
            )
        lines.extend(["", "## 证据缺口", ""])
        reasons = sorted(
            set(doc["gaps"] + doc["client_gaps"])
            | {x["reason"] for x in cost["gaps"] + doc["identity_gaps"]}
        )
        lines.append("、".join(reasons) or "已提供的记录中未见缺口。")
        lines.append("客户端没有回执时不可推断收齐。不同单调时钟域之间不作差。")
    return (
        "\n".join(lines) + "\n\n本报告不判断候选收益、实验可比性或发行资格。\n"
    ).encode()


def build(mode, raw):
    outcome = (compare if mode == "compare" else trace)(decode(raw))
    contents = {
        "input.json": raw,
        "report.json": encode(outcome),
        "summary.md": summary(outcome),
    }
    contents["seal.json"] = encode(
        dict(
            schema="bio.attribution-seal.v1",
            mode=mode,
            files={
                k: dict(bytes=len(v), sha256=sha256(v).hexdigest())
                for k, v in contents.items()
            },
        )
    )
    status = (
        {"identity_admitted": outcome["identity_admitted"]}
        if mode == "compare"
        else {"counts": outcome["counts"], "scope": outcome["scope"]}
    )
    return contents, dict(
        seal_sha256=sha256(contents["seal.json"]).hexdigest(), **status
    )


def verify(root, pin):
    require(root.is_dir() and not root.is_symlink(), "invalid_directory")
    raw = read_file(root / "seal.json")
    require(sha256(raw).hexdigest() == pin, "seal_digest")
    info = decode(raw)
    require(
        isinstance(info, dict) and info.get("mode") in ("compare", "trace"),
        "invalid_mode",
    )
    contents, status = build(info["mode"], read_file(root / "input.json"))
    require({p.name for p in root.iterdir()} == set(contents), "archive_members")
    require(
        all(read_file(root / key) == body for key, body in contents.items()),
        "replay_mismatch",
    )
    return dict(**status, replay="identical")


def client_view(root, pin):
    """Retain a sealed phase-two measurement without guessing server IDs or timestamps."""
    from ..bio_embeddings.cli import verify as verify_client

    receipt = verify_client(root, pin)
    stats = receipt["diagnostics"]
    view = dict(
        schema="bio.unlinked-client.v1",
        seal_sha256=pin,
        measurement=stats["scope"],
        diagnostics=stats,
        physical_calls=None,
        total_device_ns=None,
        attribution=None,
        gaps=["no_gateway_binding"],
    )
    if not stats["idle"]:
        seal = read_file(root / "seal.json")
        raw = read_file(root / "report.json")
        require(sha256(seal).hexdigest() == pin, "seal_digest")
        require(
            sha256(raw).hexdigest() == decode(seal)["files"]["report.json"]["sha256"],
            "file_digest",
        )
        report = decode(raw)
        view.update(
            {k: report[k] for k in ("counts", "timings", "groups", "results", "unit")}
        )
    return view


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="bio-benchmark attribution", description=__doc__
    )
    commands = parser.add_subparsers(dest="mode", required=True)
    for key in ("compare", "trace", "verify", "client"):
        sub = commands.add_parser(key)
        sub.add_argument("path", type=Path)
        sub.add_argument("--sha256", required=key in ("verify", "client"))
        if key not in ("verify", "client"):
            sub.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.mode == "client":
            status = client_view(args.path, args.sha256)
        elif args.mode == "verify":
            status = verify(args.path, args.sha256)
        else:
            raw = read_file(args.path)
            if args.sha256 is not None:
                require(sha256(raw).hexdigest() == args.sha256, "input_digest")
            contents, status = build(args.mode, raw)
            with publishing(args.output, (args.path,)) as stage:
                for key, data in contents.items():
                    (stage / key).write_bytes(data)
        print(json.dumps(status, sort_keys=True))
    except (OSError, ValueError, RecursionError, OverflowError) as exc:
        reason = str(exc) if isinstance(exc, Invalid) else "input_or_output_error"
        print(json.dumps(dict(error=reason)), file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
