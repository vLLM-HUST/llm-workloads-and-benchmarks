"""Build portable, text-free per-request evidence. No server or model invocation."""

from hashlib import sha256
import json
from pathlib import Path

from .studio_plan import REQUESTS, canonical, decode, inspect, read, LIMIT


def digest(obj):
    return sha256(canonical(obj)).hexdigest()


def plan_row(
    ordinal,
    key,
    payload,
    scheduled_ms,
    budget,
    tokens=None,
    expected=None,
    reload_bytes=None,
):
    return dict(
        ordinal=ordinal,
        key=digest(key),
        payload_sha256=payload,
        planned_ns=round(scheduled_ms * 1_000_000),
        max_tokens=budget,
        input_tokens=tokens,
        expected_sha256=expected,
        reload_bytes=reload_bytes,
    )


def plan_from_directory(root, receipt):
    """One ordered request sequence from the independently checked Studio output."""
    root = Path(root).resolve()
    identity = inspect(root, receipt)
    payload = read(root / REQUESTS, LIMIT)
    manifest = read(root / "manifest.json", 131072)
    if (
        sha256(manifest).hexdigest() != identity["manifest_sha256"]
        or sha256(payload).hexdigest() != decode(manifest)["files_sha256"][REQUESTS]
    ):
        raise ValueError("Plan changed after inspection")
    plan = []
    for i, line in enumerate(payload.splitlines()):
        row = decode(line)
        plan.append(
            plan_row(
                i,
                row["id"],
                digest(row),
                row["arrival_ms"],
                row["max_tokens"],
                len(row["prompt_token_ids"]),
            )
        )
    return dict(
        config_id=identity["config_id"],
        manifest_sha256=identity["manifest_sha256"],
        plan=plan,
        plan_sha256=digest(plan),
        group_sha256=sha256(payload).hexdigest(),
    )


def observation(
    planned,
    *,
    request_id,
    payload_sha256,
    status,
    submitted_ns,
    finished_ns,
    first_token_ns=None,
    last_token_ns=None,
    received_ns=None,
    output_tokens=None,
    output_sha256=None,
    score=None,
    trigger_count=None,
    input_tokens=None,
    loaded_bytes=None,
):
    """All timestamps must share the round-relative client clock, or be omitted."""
    if payload_sha256 != planned["payload_sha256"]:
        raise ValueError("Captured input differs from plan")
    return dict(
        key=planned["key"],
        request_id=digest(request_id),
        payload_sha256=payload_sha256,
        planned_ns=planned["planned_ns"],
        status=status,
        submitted_ns=submitted_ns,
        received_ns=received_ns,
        first_token_ns=first_token_ns,
        last_token_ns=last_token_ns,
        finished_ns=finished_ns,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        output_sha256=output_sha256,
        score=score,
        trigger_count=trigger_count,
        loaded_bytes=loaded_bytes,
    )


def contract(workload, *, environment, quality, clock, protocol, limits):
    return dict(
        schema="studio-campaign/v1",
        workload=workload,
        environment=environment,
        quality=quality,
        clock=clock,
        protocol=protocol,
        limits=limits,
    )


def run(
    header,
    *,
    pair,
    process,
    attempt,
    arm,
    receipt_sha256,
    rounds,
    peak_bytes=None,
    cost_usd=None,
):
    return dict(
        contract_id=digest(header),
        pair=pair,
        process=digest(process),
        attempt=attempt,
        arm=arm["id"],
        arm_sha256=digest(arm),
        receipt_sha256=receipt_sha256,
        rounds=rounds,
        peak_bytes=peak_bytes,
        cost_usd=cost_usd,
    )


def save(path, header, arms, runs, *, origin, source_sha256):
    """Save with exclusive create. Origin labels never grant trust to a consumer."""
    record = dict(
        header=header,
        contract_id=digest(header),
        origin=origin,
        source_sha256=source_sha256,
        arms=arms,
        runs=runs,
    )
    raw = canonical(record) + b"\n"
    with Path(path).open("xb") as stream:
        stream.write(raw)
    return sha256(raw).hexdigest()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    roster = plan_from_directory(
        args.directory, decode(read(args.receipt.resolve(), 65536))
    )
    with args.output.open("xb") as output:
        output.write(canonical(roster) + b"\n")
    print(
        json.dumps(
            dict(
                requests=len(roster["plan"]),
                plan_sha256=roster["plan_sha256"],
                config_id=roster["config_id"],
                stage="plan_only",
            )
        )
    )
