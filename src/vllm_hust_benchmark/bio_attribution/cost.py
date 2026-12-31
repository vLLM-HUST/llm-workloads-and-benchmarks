"""Keep request, physical execution, batch and allocation identities separate."""

from collections import defaultdict

from ..bio_delivery.account import resources
from ..bio_delivery.contract import fields, name, record, require, tick
from .contract import index, optional_time


def host(row):
    record(row, "wire endpoint physical batches leases")
    name(row["endpoint"])
    name(row["physical"])
    fields(row["batches"])
    fields(row["leases"])


def interval(row):
    record(row, "lease device clock begin last end", "last_clock end_clock")
    name(row["device"])
    name(row["clock"])
    tick(row["begin"])
    optional_time(row["last"])
    optional_time(row["end"])
    points = defaultdict(list)
    for k in ("begin", "last", "end"):
        clock = name(row.get(k + "_clock", row["clock"]))
        if row[k] is not None:
            points[clock].append(row[k])
    require(all(v == sorted(v) for v in points.values()), "invalid_release_order")


def account_hosts(doc, calls):
    hosts = index(doc["hosts"], "wire", host, repeat=True)
    leases = index(doc["intervals"], "lease", interval, repeat=True)
    require(hosts.keys() <= {v["wire"] for v in calls.values()}, "unknown_wire")
    require(
        len({r["physical"] for r in hosts.values()}) == len(hosts), "reused_physical"
    )
    expected = set()
    batches = set()
    gaps = []
    links = {}
    for key, row in sorted(calls.items()):
        bound = hosts.get(row["wire"])
        if bound is None:
            gaps.append(dict(call=key, reason="missing_host"))
            continue
        require(bound["endpoint"] == row["endpoint"], "endpoint_mismatch")
        for kind in ("batches", "leases"):
            if not bound[kind]:
                gaps.append(dict(call=key, reason="missing_" + kind))
        expected.update(bound["leases"])
        batches.update((row["endpoint"], v) for v in bound["batches"])
        links[key] = dict(
            physical=bound["physical"],
            batches=sorted(bound["batches"]),
            leases=sorted(bound["leases"]),
        )
    for key in sorted(leases.keys() - expected):
        gaps.append(dict(lease=key, reason="unbound_allocation"))
    leases = {k: v for k, v in leases.items() if k in expected}
    for key in sorted(expected - leases.keys()):
        gaps.append(dict(lease=key, reason="missing_allocation"))
    clocks = defaultdict(set)
    costs = []
    for key, row in sorted(leases.items()):
        clocks[row["device"]].add(row["clock"])
        for k, reason in (("end", "missing_release"), ("last", "missing_last_access")):
            if row[k] is None:
                gaps.append(dict(lease=key, reason=reason))
            elif row.get(k + "_clock", row["clock"]) != row["clock"]:
                gaps.append(dict(lease=key, reason=k + "_clock_mismatch"))
    for device, domains in sorted(clocks.items()):
        if len(domains) > 1:
            gaps.append(dict(device=device, reason="unrelated_clocks"))
    for row in leases.values():
        if len(clocks[row["device"]]) == 1:
            end = (
                row["end"]
                if row.get("end_clock", row["clock"]) == row["clock"]
                else None
            )
            costs.append((row["device"], row["begin"], end))
    ledger = resources(costs)
    devices = sorted(d for d in clocks if len(clocks[d]) == 1)
    # A closed *slot* interval or a subset of allocations cannot establish full card cost.
    if doc["coverage"] != "allocation":
        gaps.append(dict(reason="limited_" + doc["coverage"]))
    if not calls:
        gaps.append(dict(reason="no_call_inventory"))
    return dict(
        scope=doc["coverage"],
        physical_calls=len(hosts),
        batches=len(batches),
        visible_union_ns=ledger["visible_device_time"],
        total_device_ns=None if gaps else ledger["total_device_time"],
        per_device=[
            dict(
                device=d,
                clock=next(iter(clocks[d])),
                visible_union_ns=r["visible"],
                open_intervals=r["open_intervals"],
            )
            for d, r in zip(
                devices,
                ledger["devices"],
                strict=True,
            )
        ],
        intervals=[leases[k] for k in sorted(leases)],
        gaps=gaps,
    ), links
