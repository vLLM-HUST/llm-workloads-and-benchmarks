"""Check the existence of a causal order without converting between clocks."""

from collections import defaultdict
from graphlib import CycleError, TopologicalSorter
from itertools import pairwise

from ..bio_delivery.contract import Invalid


class Timeline:
    """Edges express precedence, including events indistinguishable at tick resolution."""

    def __init__(self):
        self.order = TopologicalSorter()
        self.ticks = defaultdict(lambda: defaultdict(list))

    def observe(self, key, domain, tick):
        if tick is not None:
            self.ticks[domain][tick].append(key)
        return key

    def chain(self, *nodes):
        for a, b in pairwise(n for n in nodes if n is not None):
            self.order.add(b, a)

    def validate(self):
        # All observations at a tick precede the next *distinct* tick. A single
        # barrier per tick avoids the cross product and leaves ties unordered.
        for domain, groups in self.ticks.items():
            prior = None
            for t in sorted(groups):
                barrier = ("tick", domain, t)
                for point in groups[t]:
                    self.chain(prior, point, barrier)
                prior = barrier
        try:
            self.order.prepare()
        except CycleError as exc:
            # Keep the v1 reason codes. Never expose arbitrary input identifiers.
            cycle = set(exc.args[1])
            domains = {n[1] for n in cycle if n[0] == "tick"}
            if len(domains) != 1:
                raise Invalid("causal_order") from None
            # Only name observations actually comparable on the conflicting
            # clock. A missing or remote last access cannot explain an early end.
            kinds = {
                n[0]
                for group in self.ticks[domains.pop()].values()
                for n in group
                if n in cycle
            }
            for kind, code in (
                ("last", "lease_last_before_call"),
                ("end", "lease_end_before_call"),
                ("begin", "lease_after_success"),
                ("sent", "client_after_service"),
                ("success", "client_before_result"),
            ):
                if kind in kinds:
                    raise Invalid(code) from None
            raise Invalid("causal_order") from None


def check_times(clock, tasks, ordered, events, requests, ledger, links):
    line = Timeline()

    def event(kind, key):
        row = events[kind].get(key)
        return ("gateway", row["seq"]) if row else None

    # Unobserved boundaries can carry a dependency, never a fabricated timestamp.
    def start(call):
        return event("dispatch", call) or ("start", call)

    def done(call):
        if events["receipt"].get(call, {}).get("valid"):
            return event("receipt", call)
        return ("done", call)

    previous = None
    for row in ordered:
        node = line.observe(("gateway", row["seq"]), clock, row["at"])
        line.chain(previous, node)
        previous = node
        if row["kind"] == "dispatch":
            for task in row["candidates"]:
                line.chain(("sent", task), node)
        if row["kind"] in ("receipt", "abort", "detach"):
            line.chain(start(row["call"]), node)

    for row in requests:
        task = row["task"]
        client = tasks[task]["client"]
        sent, success = ("sent", task), None
        if client:
            line.observe(sent, client["clock"], client["sent"])
            if client["state"] == "complete":
                success = line.observe(
                    ("success", task), client["clock"], client["end"]
                )

        admission = event("admit", task)
        terminal = event("terminal", task)
        detach = event("detach", task)
        line.chain(sent, admission, detach, terminal)
        ready = admission or sent
        for item in row["path"]:
            call = item["call"]
            if call is None:
                continue
            step = event("step", (task, item["step"]))
            # Each known call has to wait for all participating dependencies.
            # A missing projection does not undo the order of known steps.
            line.chain(ready, start(call), done(call), step)
            line.chain(start(call), detach, terminal)
            # Even negative feedback is an observed service event. It does not
            # establish that a lease was finished or released by that time.
            line.chain(event("receipt", call), success)
            ready = step or done(call)
        line.chain(ready, success)
        if row["terminal"] == "complete":
            line.chain(ready, terminal)
        if row["detached"]:
            key = row["detached"]
            if key not in events["dispatch"]:
                # Detachment proves membership even when its dispatch was lost.
                line.chain(ready, start(key), detach)

    leases = {}
    for row in ledger["intervals"]:
        key = row["lease"]
        leases[key] = [
            line.observe((k, key), row.get(k + "_clock", row["clock"]), row[k])
            for k in ("begin", "last", "end")
        ]
    for call, link in links.items():
        for key in link["leases"]:
            if key in leases:
                # Each binding needs a possible use. Neither simultaneous use of
                # different leases nor disjoint reservations are required.
                begin, last, end = leases[key]
                use = ("use", call, key)
                line.chain(start(call), use, done(call))
                line.chain(begin, use, last, end)
    line.validate()
