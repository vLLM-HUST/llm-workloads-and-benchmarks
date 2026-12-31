"""Read only the pinned dual-dev3 ordinary text export. No service or engine imports."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

# vllm-hust-engine-bio 9c6dda09, distributions/bio/serving/dual-dev3.
MANIFEST = "fd9fbc23792c0e9823f5ccc9c28a7cea8cd89e6dae4c68775f0842b26916a4b0"  # pragma: allowlist secret
ROUTES = {
    "literature": ["h"],
    "general": ["h"],
    "comparison": ["h", "compare"],
    "relatedness": ["y"],
}


def checked(value, message):
    if not value:
        raise ValueError(message)


def read(path, pin):
    data = path.read_bytes()
    checked(sha256(data).hexdigest() == pin, "source_digest")
    return data


def lines(raw):
    return [json.loads(row) for row in raw.splitlines()]


def emit(path, doc):
    path.write_text(
        json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def host_index(files):
    # Here each recorded selection had exactly one rid. Larger batches need their own adapter.
    by_rid = defaultdict(dict)
    for path, raw in files.items():
        if not path.startswith("hosts/"):
            continue
        endpoint = path.split("/")[1]
        for row in lines(raw):
            if "rid" in row:
                ids = [row["rid"]]
            elif "selected" in row:
                ids = list(row["selected"])
            else:
                ids = row["outputs"]
            checked(len(ids) == 1, "unexpected_batch")
            records = by_rid[endpoint, ids[0]]
            checked(row["kind"] not in records, "duplicate_host_event")
            records[row["kind"]] = row
    result = {}
    for (endpoint, rid), ev in sorted(by_rid.items()):
        select, grant = ev["select"], ev["grant"]
        checked(
            grant["ok"]
            and grant["fit"]
            and ev["forget"]["absent"]
            and ev["forget"]["reclaimed"],
            "host_state",
        )
        checked(
            all(
                ev[k]["selected"] == select["selected"]
                for k in ("begin", "forward", "forward_return", "end", "output")
            ),
            "batch_mismatch",
        )
        checked(
            ev["sync"]["outputs"] == ev["output"]["outputs"] == [rid], "sync_binding"
        )
        for seq in (
            ("bind", "grant", "select", "free", "forget", "output"),
            ("begin", "add", "forward", "forward_return", "end", "sync", "remove"),
        ):
            checked(len({ev[k]["pid"] for k in seq}) == 1, "pid_change")
            times = [ev[k]["t"] for k in seq]
            checked(times == sorted(times), "host_clock")
        add, remove = ev["add"], ev["remove"]
        checked(
            add["valid"]
            and remove["valid"]
            and (add["pool"], add["slot"]) == (remove["pool"], remove["slot"]),
            "slot_mismatch",
        )
        wire = ev["bind"]["wire"]
        checked(wire not in result, "duplicate_wire")
        batch = f"p{select['pid']}.{select['t']}"
        result[wire] = dict(
            endpoint=endpoint,
            rid=rid,
            batch=batch,
            worker=add["pid"],
            begin=add["t"],
            sync=ev["sync"]["t"],
            remove=remove["t"],
            free=ev["free"]["t"],
        )
    return result


def ns(seconds):
    return None if seconds is None else round(seconds * 1_000_000_000)


def gateway_event(row, seq):
    kind = row["event"]
    out = dict(kind=kind, seq=seq, at=row["ns"])
    for key in (
        "task",
        "step",
        "field",
        "state",
        "remaining",
        "valid",
        "candidates",
        "reason",
    ):
        if key in row:
            out[key] = row[key]
    if "call" in row:
        out["call"] = "c" + str(row["call"])
    if kind == "admit":
        checked(row["api"] == row["api_id"], "api_id")
        # Callback time plus an initial budget isn't the exact scheduler deadline.
        out.update(api=row["api_id"], due=None)
    if kind == "dispatch":
        out.update(
            estimate=ns(row["estimate_s"]),
            capability=None,
            members=[
                dict(
                    task=s["task"],
                    step=s["step"],
                    field=s["field"],
                    budget=ns(s["step_budget_s"]),
                )
                for s in row["steps"]
            ],
        )
    if kind == "receipt":
        checked(
            row["service_call"] == row["call"]
            or (not row["valid"] and row["service_call"] is None),
            "service_call",
        )
        out["elapsed"] = ns(row["elapsed_s"])
    return out


def normalize(rows, hosts, deliveries, plan, seen):
    run = rows[0]["run"]
    requests, calls, events, bindings, intervals = [], [], [], [], []
    clients = {r["api"]: r for r in rows if r["event"] == "client" and r["api"]}
    for seq, row in enumerate(rows):
        kind = row["event"]
        checked(row["run"] == run, "mixed_runs")
        if kind == "admit":
            api = row["api_id"]
            item = plan.get(api)
            actual = clients.get(api)
            if item:
                checked(item["model"] == deliveries[api], "sdk_model")
                model = item["model"]
                client = "complete"
            elif actual:
                model = actual["model"]
                client = {200: "complete", 502: "failed", 504: "timeout"}[
                    actual["status"]
                ]
            else:
                # The diagnostic pair is submitted in fixed order in accept.py.
                checked(
                    row.get("case") in ("one", "both") and row["request"] in (2, 3),
                    "unknown_client",
                )
                model = {2: "literature", 3: "relatedness"}[row["request"]]
                client = None
            steps = [dict(field=f, key=None, share="unknown") for f in ROUTES[model]]
            checked(len(steps) == row["steps"], "step_count")
            requests.append(
                dict(
                    api=api,
                    task=row["task"],
                    group=item["study"] if item else "diagnostic",
                    result=item["study"] + "." + item["item"] if item else row["task"],
                    steps=steps,
                    client=None
                    if client is None
                    else dict(state=client, sent=None, end=None, clock="caller"),
                )
            )
        if kind == "wire":
            wire = row["wire"]
            h = hosts[wire]
            checked(
                wire not in seen and row["endpoint"] == h["endpoint"], "wire_mismatch"
            )
            seen[wire] = dict(run=run, call=row["call"])
            if row["call"] <= 0:
                continue
            calls.append(
                dict(call="c" + str(row["call"]), wire=wire, endpoint=h["endpoint"])
            )
            bindings.append(
                dict(
                    wire=wire,
                    endpoint=h["endpoint"],
                    physical=h["rid"],
                    batches=[h["batch"]],
                    leases=[h["rid"]],
                )
            )
            intervals.append(
                dict(
                    lease=h["rid"],
                    device=h["endpoint"],
                    clock="p" + str(h["worker"]),
                    begin=h["begin"],
                    last=h["sync"],
                    end=h["remove"],
                )
            )
        if kind in (
            "admit",
            "dispatch",
            "receipt",
            "step",
            "detach",
            "abort",
            "terminal",
        ):
            events.append(gateway_event(row, seq))
    return dict(
        schema="bio.attribution.v1",
        origin="historical",
        run=run,
        snapshot=None,
        snapshot_sha256=None,
        coverage="slot",
        gateway_clock="gateway",
        requests=requests,
        calls=calls,
        events=events,
        hosts=bindings,
        intervals=intervals,
    )


def convert(folder, output):
    parent = folder.parent
    evidence = json.loads(read(folder / "evidence.json", MANIFEST))
    files = {k: read(folder / k, x["sha256"]) for k, x in evidence["files"].items()}
    items = json.loads(
        read(parent / "sdk-plan.json", evidence["fingerprints"]["sdk-plan.json"])
    )
    plan = dict(zip(json.loads(files["sdk-delivery.json"]), items, strict=True))
    delivered = {
        line.split()[1]: line.split()[0]
        for line in files["logs/sdk"].decode().splitlines()
    }
    checked(plan.keys() == delivered.keys(), "delivery_set")
    hosts = host_index(files)
    groups = defaultdict(list)
    for row in lines(files["accept.jsonl"]):
        groups[row["case"]].append(row)
    groups["sdk"] = lines(files["sdk.jsonl"])
    seen = {}
    for case, rows in sorted(groups.items()):
        emit(output / (case + ".json"), normalize(rows, hosts, delivered, plan, seen))
    emit(
        output / "_host-index.json",
        {wire: dict(**h, source=seen.get(wire)) for wire, h in hosts.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checked(not args.output.exists() and not args.output.is_symlink(), "output_exists")
    checked(
        not args.output.resolve().is_relative_to(args.folder.resolve()), "inside_input"
    )
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "runs"
        dest.mkdir()
        convert(args.folder, dest)
        dest.rename(args.output)


if __name__ == "__main__":
    main()
