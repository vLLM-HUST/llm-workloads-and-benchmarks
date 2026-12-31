"""Timing and admission constraints on client evidence, before aggregation."""

from collections import Counter, defaultdict

from ..bio_delivery.contract import require, tick
from .workload import MS


def cutoff(start, timeout, drain, cancel):
    # A tie belongs to explicit cancellation, then drain, then timeout.
    return min((drain, "drain"), (cancel, "cancelled"), (start + timeout, "timeout"))


def release(row):
    return row.get("settled", row["end"])


def dispatch_skip(start, window, cancel, stopped, full):
    if stopped:
        return "stopped"
    if cancel < window and start >= cancel:
        return "cancelled"
    if start >= window:
        return "window"
    if full:
        return "capacity"
    return None


def admitted(row):
    # v1 has no release clock. A non-instantaneous guard ran inside a slot.
    return (
        "settled" in row
        or row["start"] != row["end"]
        or "sent" in row
        or row["reason"] not in ("capacity", "idle", "window", "cancelled", "stopped")
    )


def check_timer(row, cfg, stop, *, cancel=None, warm=False, version2=False):
    reason, start, end = row["reason"], row["start"], row["end"]
    window = 2**63 if warm else cfg["window_ms"] * MS
    drain = window + cfg["drain_ms"] * MS
    if cancel is None:
        cancel = drain + 1
    require(end <= tick(release(row)) <= stop, "invalid_settlement")
    if warm:
        require(
            reason not in ("capacity", "window", "stopped", "idle"), "invalid_warmup"
        )
    if not version2:
        require("settled" not in row, "unexpected_settlement")
    if not admitted(row):
        if reason not in ("stopped", "idle"):
            wanted = dispatch_skip(start, window, cancel, False, True)
            # The original collector checked window before cancellation.
            if not version2 and start >= window:
                wanted = "window"
            require(reason == wanted, "invalid_dispatch")
        return
    require(not version2 or "settled" in row, "missing_settlement")
    require(reason not in ("capacity", "idle"), "unexpected_settlement")
    require(start < min(window, cancel), "invalid_admission")
    limit, expiry = cutoff(start, cfg["timeout_ms"] * MS, drain, cancel)
    if reason == "stopped":
        return
    if reason == "window":
        require(end >= window and (not version2 or window <= limit), "invalid_window")
        return
    if "sent" in row:
        require(row["sent"] < limit, "after_cutoff")
    if reason in ("timeout", "drain", "cancelled"):
        require(reason == expiry and end >= limit, "invalid_expiry")
        # At equality the unsent guard wins if the window has closed. A
        # transport finishing strictly later can beat an overdue timer, in
        # which case request() records the expiry, even with no send trace.
        require("sent" in row or limit < window or end > limit, "invalid_expiry")
    else:
        require(end <= limit, "after_cutoff")


def _error(row, modern):
    return row["reason"] not in ("complete", "stopped") and (
        not modern or row["reason"] != "window"
    )


def _stop_boundary(
    ending, errors, required, prohibited, before_stop, busy, spanning, slots
):
    """Find a common cut immediately before the error that stops admission.

    All new starts must fit on the earlier side. Each eligible release with
    a retry has to precede the cut. Those without one stay on the later side.
    Other errors can fill the remaining budget in either order.
    """
    require(len(required) <= before_stop, "retry_after_stop")
    require(before_stop <= len(errors) - len(prohibited), "missing_retry")
    stopped = [r for r in ending if r["reason"] == "stopped"]
    # Ongoing intervals, unreleased errors (including the trigger), and
    # stopped guards all have to coexist immediately before the trigger.
    require(busy + len(errors) - before_stop + len(stopped) <= slots, "after_stop")
    # Instantaneous operations need a spare slot *before* the trigger too.
    # Prefer releasing old, flexible errors before admitting any points.
    old_errors = sum(r["start"] < release(r) for r in errors)
    forced_points = sum(r["start"] == release(r) for r in required)
    blocked_old = sum(r["start"] < release(r) for r in prohibited)
    return (
        spanning
        + sum(r["start"] < release(r) for r in stopped)
        + max(blocked_old, old_errors - before_stop + forced_points)
    )


def check_schedule(plan, data, failed):
    cfg = plan["limits"]
    slots = cfg["concurrency"]
    modern = data["schema"] == "bio.embedding-capture.v2"
    rows = [r for group in data["cases"] for r in group]
    if failed:
        require(
            all(r["reason"] == "stopped" and not admitted(r) for r in rows),
            "preflight_failed",
        )
        return "consistent"
    starts, ends, errors = defaultdict(list), defaultdict(list), defaultdict(list)
    full = set()
    for r in rows:
        if admitted(r):
            starts[r["start"]].append(r)
            ends[release(r)].append(r)
            if _error(r, modern):
                errors[release(r)].append(r)
        elif r["reason"] == "capacity":
            full.add(r["start"])
    remaining = cfg["stop_errors"]
    stop = None
    for t in sorted(errors):
        if len(errors[t]) >= remaining:
            stop = t
            break
        remaining -= len(errors[t])

    ambiguous = False
    for r in rows:
        if r["reason"] == "stopped":
            require(stop is not None and stop <= r["end"], "premature_stop")
            require(not admitted(r) or r["start"] <= stop, "after_stop")
            ambiguous |= stop in (r["start"], r["end"])
        elif stop is not None:
            stamp = r["end"] if r["reason"] == "window" else r.get("sent", r["start"])
            require(stamp <= stop, "after_stop")
            ambiguous |= stamp == stop

    required, prohibited = [], []
    dependent = Counter()
    for case, group in zip(plan["cases"], data["cases"], strict=True):
        close = min(cfg["window_ms"], case.get("cancel_ms", cfg["window_ms"])) * MS
        for index, r in enumerate(group, 1):
            eligible = (
                index < cfg["max_attempts"]
                and r["reason"] == "http"
                and r["status"] in (429, 503)
                and r["end"] + cfg["backoff_ms"] * MS < close
            )
            retried = index < len(group)
            t = release(r)
            if retried:
                nxt = group[index]
                require(eligible and nxt["start"] >= t, "invalid_retry")
                # A retry and its own predecessor cannot fill two slots.
                if nxt["start"] == t and (admitted(nxt) or nxt["reason"] == "capacity"):
                    dependent[t] += 1
            if not eligible:
                continue
            if stop == t:
                (required if retried else prohibited).append(r)
                ambiguous |= remaining > 1
            elif stop is None or t < stop:
                require(retried, "missing_retry")
            else:
                require(not retried, "retry_after_stop")

    busy = 0
    for t in sorted(starts.keys() | ends.keys() | full):
        points = sum(release(r) == t for r in starts[t])
        spanning = busy - (len(ends[t]) - points)
        peak = busy + len(starts[t]) - dependent[t]
        busy += len(starts[t]) - len(ends[t])
        require(busy <= slots, "concurrency_exceeded")
        if t == stop:
            spanning = _stop_boundary(
                ends[t],
                errors[t],
                required,
                prohibited,
                remaining - 1,
                busy,
                spanning,
                slots,
            )
        require(not points or spanning < slots, "concurrency_exceeded")
        if t in full:
            require(peak >= slots, "invalid_capacity")
            ambiguous |= busy < slots
        ambiguous |= peak > slots
    return "insufficient" if ambiguous else "consistent"
