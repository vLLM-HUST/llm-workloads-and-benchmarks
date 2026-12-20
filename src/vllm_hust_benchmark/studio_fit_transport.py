"""Preflight a verified MMLU fit for the local streaming client. Never retry an uncertain send."""

import argparse
import asyncio
from hashlib import sha256
from pathlib import Path
import sys

from .studio_plan import canonical, decode, read, require
from .studio_results import digest, plan_row
from .studio_project_fit import verify
from .studio_transport import Budget, _serialize, run


def prepare(
    rows,
    split,
    max_error,
    scope,
    approved_id,
    plan,
    fit,
    allow_materials,
    budget,
    preserve_step=None,
):
    receipt = verify(
        rows,
        split,
        max_error,
        approved_id,
        plan,
        fit,
        allow_materials,
        scope,
        preserve_step,
    )
    plan_root = fit.absolute()
    payload = read(plan_root / "fit.requests.jsonl", 2**20)
    manifest = read(plan_root / "manifest.json", 8192)
    require(sha256(payload).hexdigest() == receipt["sha256"])
    require(
        manifest
        == canonical(
            {k: receipt[k] for k in ("config_id", "sha256", "requests", "executed")}
        )
        + b"\n"
    )
    inputs = list(map(decode, payload.splitlines()))
    planned = [
        plan_row(
            i,
            r["request_id"],
            digest(r),
            r["arrival_ms"],
            r["max_new_tokens"],
            len(r["prompt_token_ids"]),
        )
        for i, r in enumerate(inputs)
    ]
    roster = dict(
        config_id=approved_id,
        manifest_sha256=sha256(manifest).hexdigest(),
        plan=planned,
        plan_sha256=digest(planned),
        group_sha256=receipt["sha256"],
    )
    return _serialize(plan_root, roster, inputs, budget, True, True, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--plan", type=Path)
    p.add_argument("--split", choices=("test", "validation"), required=True)
    p.add_argument("--scope", choices=("b01", "full"), default="b01")
    p.add_argument("--max-error", type=int)
    p.add_argument("--preserve-step", type=int, choices=(256, 512, 4096))
    p.add_argument("--approved-id", required=True)
    p.add_argument("--allow-materials", action="store_true", required=True)
    for name in Budget.__annotations__:
        p.add_argument(
            "--" + name.replace("_", "-"),
            required=True,
            type=str if name == "model" else int,
        )
    p.add_argument("--send", action="store_true")
    p.add_argument("--confirm")
    p.add_argument("--run", type=Path)
    a = p.parse_args()
    if not (
        (a.send and a.confirm and a.run)
        or (not a.send and a.confirm is None and a.run is None)
    ):
        p.error(
            "Use --send, --confirm and a fresh --run together only after explicit authorization."
        )
    try:
        budget = Budget(**{k: getattr(a, k) for k in Budget.__annotations__})
        raw = sys.stdin.buffer.read(8193)
        require(len(raw) <= 8192)
        header, requests = prepare(
            decode(raw),
            a.split,
            a.max_error,
            a.scope,
            a.approved_id,
            a.plan,
            a.fit,
            a.allow_materials,
            budget,
            a.preserve_step,
        )
        if not a.send:
            result = dict(
                stage="preflight_only",
                config_id=a.approved_id,
                confirm=digest(header),
                requests=len(requests),
                output_cap=sum(r[0]["max_tokens"] for r in requests),
                effective_parallel=min(
                    budget.parallel, budget.max_failures, len(requests)
                ),
                plan_sha256=header["workload"]["plan_sha256"],
                executed=False,
            )
        else:
            result = asyncio.run(run(header, requests, budget, a.run, a.confirm))
            result["journal_sha256"] = sha256(
                read(a.run.absolute() / "journal.jsonl", 64 << 20)
            ).hexdigest()
    except (
        ImportError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        OSError,
        ArithmeticError,
        RecursionError,
    ):
        p.error(
            "Check fit, approval, environment and limits. Inspect any existing journal. Do not resubmit."
        )
    print(canonical(result).decode())
    if a.send and result["counts"].get("ok", 0) != len(requests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
