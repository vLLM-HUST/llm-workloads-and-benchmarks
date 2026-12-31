"""Check causal bounds within each named clock domain of one run."""

from collections import defaultdict

from ..bio_delivery.contract import require


def check_times(clock, tasks, events, requests, ledger, links):
    # Per call, the use of *each* bound lease must be possible. Merge lower and
    # upper bounds from all participants, never timestamps from different clocks.
    earliest = defaultdict(dict)
    latest = defaultdict(dict)

    def bound(index, key, domain, value, choose):
        if value is not None:
            points = index[key]
            points[domain] = choose(points.get(domain, value), value)

    for call, dispatch in events["dispatch"].items():
        bound(earliest, call, clock, dispatch["at"], max)
    for call, receipt in events["receipt"].items():
        if receipt["valid"]:
            bound(latest, call, clock, receipt["at"], min)

    for row in requests:
        task = row["task"]
        client = tasks[task]["client"]
        sent = client and client["sent"]
        success = client and client["state"] == "complete"
        end = client["end"] if success else None
        local = client and client["clock"] == clock
        ready = events["admit"].get(task, {}).get("at")
        # Termination and cleanup may be logged after the client has its result.
        observations = [ready]
        for item in row["path"]:
            key = item["call"]
            if not key:
                continue
            pos = (task, item["step"])
            step = events["step"].get(pos, {}).get("at")
            observations.extend(
                (events[k].get(key, {}).get("at") for k in ("dispatch", "receipt"))
            )
            observations.append(step)
            bound(earliest, key, clock, ready, max)
            bound(latest, key, clock, step, min)
            if step is not None:
                ready = step
            if client:
                bound(earliest, key, client["clock"], sent, max)
                bound(latest, key, client["clock"], end, min)
        known = [x for x in observations if x is not None]
        if local and end is not None:
            require(all(t <= end for t in known), "client_before_result")
        if local and sent is not None:
            for kind in ("detach", "terminal"):
                if task in events[kind]:
                    known.append(events[kind][task]["at"])
            require(all(sent <= t for t in known), "client_after_service")

    leases = {r["lease"]: r for r in ledger["intervals"]}
    for key in sorted(earliest.keys() | latest.keys()):
        starts = earliest.get(key, {})
        limits = latest.get(key, {})
        require(
            all(starts[d] <= limits[d] for d in starts.keys() & limits.keys()),
            "client_call_order",
        )
        for lease in links.get(key, {}).get("leases", []):
            row = leases.get(lease)
            if not row:
                continue
            for point in ("last", "end"):
                domain = row.get(point + "_clock", row["clock"])
                if row[point] is not None and domain in starts:
                    require(
                        starts[domain] <= row[point], "lease_" + point + "_before_call"
                    )
            if row["clock"] in limits:
                require(row["begin"] <= limits[row["clock"]], "lease_after_success")
