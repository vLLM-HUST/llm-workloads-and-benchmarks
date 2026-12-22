"""Loopback execution and text-free Studio reports. No model startup or automatic retry."""

import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from . import studio_transport as tr, studio_replay as replay
from .studio_decisions import inspect_group, input_binding
from .studio_plan import read, decode, require, canonical, LIMIT
from .studio_registered_plan import verify
from .studio_results import digest
from .studio_run_status import inspect_run


def sha(raw):
    return sha256(raw).hexdigest()


def prepare(args):
    root = args.plan.absolute()
    raw = read(root / "manifest.json", 131072)
    manifest = decode(raw)
    budget = tr.Budget(**{k: getattr(args, k) for k in tr.Budget.__annotations__})
    opts = dict(cache_usage=True, journal_batch=1, event_times=True)
    mapping = getattr(args, "routes_json", None)
    require(mapping is None or (args.config and not args.receipt))
    schema = None
    if getattr(args, "mixed_manifest", None):
        from .studio_token_mix import inspect

        require(not args.file and not args.score and not mapping)
        roster, rows = inspect(root, args.mixed_manifest, args.tokenizer_sha256)
        require(
            sha(raw) == args.mixed_manifest and manifest["spec"]["model"] == args.model
        )
        header, requests = tr._serialize(root, roster, rows, budget, **opts)
    elif args.receipt:
        require(not args.file)
        receipt = decode(read(args.receipt.absolute(), 65536))
        header, requests = tr.prepare(root, receipt, budget, **opts)
    else:
        name = args.file
        require(name and Path(name).name == name and name in manifest["files_sha256"])
        pin = manifest["files_sha256"][name]
        if args.config:
            cid = args.config
            require(verify(cid, root)["manifest_sha256"] == sha(raw))
        else:
            from llm_serving_workloads.studio import prefix_pair

            require(
                args.prefix_manifest == sha(raw)
                and manifest["schema"] == "studio-prefix-pressure/1"
            )
            require(prefix_pair.validate(root)["valid"])
            cid = digest(manifest["spec"])
        schema = manifest.get("schema")
        if schema == "studio-offer-windows/1":
            require(mapping is None and args.config)
            require(name.endswith(".plan.jsonl"))
            if manifest["origin"]["source"] == "MMLU_PRO":
                header, requests = tr.prepare_offer(
                    root, cid, name.removesuffix(".plan.jsonl"), budget, **opts
                )
            else:
                require(not args.score)
                roster, rows = replay.offer(root, manifest, name, cid, sha(raw))
                header, requests = tr._serialize(root, roster, rows, budget, **opts)
        else:
            require(name.endswith(".requests.jsonl"))
            receipt, roster = inspect_group(root, cid, sha(raw), pin)
            payload = read(root / name, LIMIT)
            require(sha(payload) == pin)
            rows = [decode(line) for line in payload.splitlines()]
            if roster is None:
                require(args.config and mapping is None)
                image_plan = replay.single_image(manifest, receipt, rows)
                roster = dict(
                    config_id=cid,
                    manifest_sha256=sha(raw),
                    group_sha256=pin,
                    plan=image_plan,
                    plan_sha256=digest(image_plan),
                )
                models = None
            else:
                models = replay.prepare_rows(manifest, rows, roster, mapping)
            header, requests = tr._serialize(
                root, roster, rows, budget, models=models, **opts
            )
    plan = header["workload"]["plan"]
    require(
        plan
        and all(0 <= x["planned_ns"] <= y["planned_ns"] for x, y in zip(plan, plan[1:]))
    )
    require(all(0 < p["input_tokens"] <= args.context - p["max_tokens"] for p in plan))
    require(re.fullmatch("[0-9a-f]{64}", args.tokenizer_sha256))
    vocab = (
        args.tokenizer_sha256
        if getattr(args, "mixed_manifest", None)
        else input_binding(manifest)["tokenizer_sha256"]
    )
    if schema == "studio-offer-windows/1":
        vocab = replay.TOKENIZER["sha256"]
    require(vocab is None or args.tokenizer_sha256 == vocab)
    require(re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}", args.environment))
    if args.mod != "baseline":
        from llm_serving_workloads.studio.mod_matches import sources

        require(
            args.mod in sources() and sources()[args.mod]["visibility"] != "unverified"
        )
        from llm_serving_workloads.studio.mod_matches import RULES

        require(args.mod in RULES)
    require(args.arm == "off" or args.mod != "baseline")
    quality = None
    if args.score:
        from llm_serving_workloads.studio.mmlu_projection import prepare as scoring

        require(manifest.get("schema") == "studio-offer-windows/1")
        quality = scoring(header, args.tokenizer_sha256)
    contract = dict(
        environment_sha256=digest(args.environment),
        context=args.context,
        model_sha256=header["budget"]["model"],
        tokenizer_sha256=args.tokenizer_sha256,
        group=args.file,
        routes_sha256=digest(decode(mapping.encode())) if mapping else None,
        mod=args.mod,
        quality=quality[0] if quality else None,
    )
    if getattr(args, "prefill_only", False):
        require(
            not quality
            and all(
                type(row["max_tokens"]) is int and row["max_tokens"] == 1
                for row in plan
            )
        )
        header["diagnostic"] = contract["diagnostic"] = "prefill-1"
    return header, requests, budget, contract, quality


def summarize(
    directory, header, run, contract, arm, quality, captured, study=None, goal=None
):
    state = inspect_run(directory)
    require(
        state["state"] == "recorded"
        and not state["unresolved"]
        and not state["torn"]
        and not state["dispatch_without_result"]
        and state["sha256"] == run["sha256"]
    )
    raw = read(directory / "result.json", LIMIT)
    require(sha(raw) == state["sha256"])
    doc = decode(raw)
    require(
        doc["approval"] == digest(header)
        and doc["header"] == header
        and doc["run_id"] == run["run_id"]
    )
    work = header["workload"]
    values = []
    for i, (r, p) in enumerate(zip(doc["rows"], work["plan"], strict=True)):
        e = r["event"]
        require(
            r["index"] == i
            and e["key"] == p["key"]
            and e["payload_sha256"] == p["payload_sha256"]
        )
        if e["status"] in ("ok", "truncated"):
            require(r["returned_prompt_sha256"] == header["prompt_sha256"][i])
        values.append(
            [
                p["input_tokens"],
                p["planned_ns"],
                e["submitted_ns"],
                e["first_token_ns"],
                e["last_token_ns"],
                e["finished_ns"],
                e["output_tokens"],
                r.get("reported_cached_tokens"),
                e["status"],
            ]
        )
    comparison_header = header
    if "service_pair" in contract:
        # Only compare an explicitly paired batch. Preserve actual endpoint and
        # approval in the raw journal; do not pool unrelated ports or studies.
        peers = contract["service_pair"]
        require(study and header["budget"]["port"] in peers)
        comparison_header = dict(
            header, budget=dict(header["budget"], port=[study, peers])
        )
    report = dict(
        schema="studio-experiment/1",
        config=work["config_id"],
        plan=work["plan_sha256"],
        run=doc["run_id"],
        arm=arm,
        mod=contract["mod"],
        conditions=digest([comparison_header, contract]),
        group=contract["group"],
        environment=digest(
            [
                comparison_header["budget"],
                {
                    k: v
                    for k, v in contract.items()
                    if k not in ("mod", "group", "quality")
                },
            ]
        ),
        inputs=digest([header["prompt_sha256"], header["wire_sha256"]]),
        result_sha256=state["sha256"],
        journal_sha256=sha(read(directory / "journal.jsonl", LIMIT)),
        responses=digest([x["event"]["output_sha256"] for x in doc["rows"]]),
        columns="input planned_ns submitted_ns first_ns last_ns finished_ns output cached status",
        rows=values,
        score=None,
        ranking_eligible=False,
        activation_verified=False,
    )
    if contract.get("diagnostic"):
        report["diagnostic"] = contract["diagnostic"]
    if quality:
        from .studio_mmlu_quality import score

        report["score"] = score(
            doc, dict(run_id=doc["run_id"], rows=captured), quality[2], quality[1]
        )
    if goal:
        report["goal"] = goal
    if study:
        report["study"] = study
    data = canonical(report)
    with (directory / "studio-report.json").open("xb") as stream:
        tr.durable(stream, dict(payload=data.decode(), sha256=sha(data)))
    return dict(
        file="studio-report.json",
        counts=run["counts"],
        retry=False,
        ranking_eligible=False,
    )


def execute(args):
    h, requests, budget, contract, quality = prepare(args)
    from . import studio_receipt

    study = studio_receipt.validate_tag(getattr(args, "record_id", None))
    offer = getattr(args, "offer_return", False)
    require(not offer or study is not None)
    goal = studio_receipt.validate_goal(getattr(args, "goal", None))
    if contract.get("diagnostic") and goal:
        require(goal.startswith(("ttft:", "success:", "tail:")))
    if goal and goal.startswith("correct:"):
        require(bool(quality))
    binding = [
        "studio-experiment/1",
        h,
        contract,
        args.arm,
        str(args.output.absolute()),
    ]
    if study:
        binding.extend([study, offer])
    if goal:
        binding.append({"goal": goal})
    confirm = digest(binding)
    require(not args.output.exists())
    if not args.send:
        require(args.confirm is None)
        return dict(
            stage="preflight_only",
            **(
                {"diagnostic": contract["diagnostic"]}
                if contract.get("diagnostic")
                else {}
            ),
            requests=len(requests),
            max_output_tokens=sum(p[0]["max_tokens"] for p in requests),
            arm=args.arm,
            mod=args.mod,
            confirm=confirm,
            **({"goal": goal} if goal else {}),
            activation_verified=False,
        )
    require(args.confirm == confirm)
    captured = [] if quality else None
    run = asyncio.run(tr._run(h, requests, budget, args.output, digest(h), captured))
    try:
        result = summarize(
            args.output.resolve(),
            h,
            run,
            contract,
            args.arm,
            quality,
            captured,
            study,
            goal,
        )
        sharing = studio_receipt.finish(args.output, study, offer)
        if study:
            result.update(record_id=study, receipt_status=sharing)
        return result
    finally:
        if captured is not None:
            captured.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("plan", type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config")
    src.add_argument("--receipt", type=Path)
    src.add_argument("--prefix-manifest")
    src.add_argument(
        "--mixed-manifest", help="SHA-256 from the local token mix builder"
    )
    p.add_argument(
        "--prefill-only",
        action="store_true",
        help="Require one output token per plan row. Keep length stops as first-token observations, never as scored completions.",
    )
    p.add_argument("--file")
    p.add_argument(
        "--routes-json",
        help="Local JSON object mapping logical routes to distinct served model aliases",
    )
    for key in tr.Budget.__annotations__:
        p.add_argument(
            "--" + key.replace("_", "-"),
            type=str if key == "model" else int,
            required=True,
        )
    p.add_argument("--environment", required=True)
    p.add_argument("--tokenizer-sha256", required=True)
    p.add_argument("--context", type=int, required=True)
    p.add_argument("--mod", default="baseline")
    p.add_argument("--arm", choices=("off", "on"), required=True)
    p.add_argument("--score", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--goal", help="Optional absolute run target, e.g. success:100 or ttft:500"
    )
    p.add_argument(
        "--record-id",
        help="Browser-generated experiment identifier; never a credential",
    )
    p.add_argument(
        "--offer-return",
        action="store_true",
        help="Ask on an interactive terminal after saving, default no",
    )
    p.add_argument("--send", action="store_true")
    p.add_argument("--confirm")
    args = p.parse_args()
    try:
        outcome = execute(args)
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        ArithmeticError,
        ImportError,
        IndexError,
        AttributeError,
    ):
        p.error(
            "检查配置、输入文件、环境、确认摘要和预算。专用计划禁止通用回放。若已发起，请先查日志，不要重复提交。"
        )
    print(json.dumps(outcome, ensure_ascii=False))
    if args.send and set(outcome["counts"]) != {"ok"}:
        sys.exit(1)


if __name__ == "__main__":
    main()
