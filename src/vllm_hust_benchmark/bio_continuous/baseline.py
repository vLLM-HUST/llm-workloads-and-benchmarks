"""Append-only, reviewable changes to an engineering baseline. No release authority."""

import math
import time

from ..bio_acquire import require
from ..bio_catalog import fingerprint, digest
from ..bio_registry import read_document as read
from ..bio_service.common import save
from .plan import approved, checked_path, lookup, mutex, NS
from .queue import history, slot_dir


def observation(queue, pin, index, name, at):
    root = checked_path(queue, pin)
    p = lookup(queue, pin)
    require(type(index) is int and 0 <= index < len(p["slots"]), "Unknown overlap slot")
    slot = p["slots"][index]
    with mutex(slot_dir(root, index) / "slot.lock"):
        receipts, accepted = history(root, pin, slot)
        require(
            receipts and receipts[-1] and receipts[-1]["passed"] and name in accepted,
            "Overlap must be completed and passed",
        )
        ref = accepted[name]
        run = slot_dir(root, index) / f"run-{ref['run']:04d}"
        require(
            read(run / "trigger.json")["approval"] == approved(queue, pin, p),
            "Unapproved overlap",
        )
        record = read(run / ("group-" + ref["token"]) / "result.json")
        require(
            0 <= at - record["ended_ns"] <= p["spec"]["fresh_s"] * NS
            and record["cleanup"] == "confirmed",
            "Stale or unclean overlap",
        )
        require(
            record["job"]["kind"] in ("full", "representative"),
            "No timing contract for this action",
        )
        scope = p["binding"]
        metrics = record["details"]["items"]
        require(
            metrics
            and all(math.isfinite(m["p50_ms"]) and m["p50_ms"] > 0 for m in metrics),
            "Invalid reference times",
        )
        return dict(
            plan=pin,
            index=index,
            name=name,
            stamp=record["ended_ns"],
            revision=record["job"]["revision"],
            receipt=ref["digest"],
            contract=fingerprint(
                [
                    scope["host"],
                    scope["device"],
                    scope["environment"],
                    scope["launcher"],
                    scope["deployment"],
                    scope["implementation"],
                    record["job"]["kind"],
                    [[m["key"], m["identity"]] for m in metrics],
                ]
            ),
            values={m["key"]: m["p50_ms"] for m in metrics},
        )


def proposal(queue, spec, events, now):
    require(
        set(spec) == {"action", "previous", "plan", "index", "old", "new", "threshold"},
        "Unexpected baseline fields",
    )
    require(
        spec["previous"] == (fingerprint(events[-1]) if events else None),
        "Stale baseline generation",
    )
    limit = spec["threshold"]
    require(
        type(limit) in (int, float) and 0 < limit < 1,
        "Expected relative investigation threshold",
    )
    op = spec["action"]
    if op == "rollback":
        require(
            len(events) >= 2
            and spec["new"] is None
            and spec["old"] is None
            and spec["index"] is None
            and spec["plan"] is None,
            "Expected previous generation rollback",
        )
        require(
            limit == events[-2]["proposal"]["threshold"], "Rollback threshold changed"
        )
        prior = events[-2]["baseline"]
        restored = observation(queue, prior["plan"], prior["index"], prior["name"], now)
        require(prior == restored, "Rollback target drift")
        return restored, None
    current = observation(queue, spec["plan"], spec["index"], spec["new"], now)
    if not events:
        require(
            op == "initialize" and spec["old"] is None,
            "Initialize the first generation",
        )
        return current, None
    prev = events[-1]["baseline"]
    require(
        op == "replace"
        and spec["old"] == prev["name"]
        and prev["revision"] != current["revision"],
        "Expected distinct revisions and old arm",
    )
    other = observation(queue, spec["plan"], spec["index"], spec["old"], now)
    require(
        prev["contract"] == current["contract"] == other["contract"]
        and prev["revision"] == other["revision"]
        and min(other["stamp"], current["stamp"]) >= events[-1]["utc_ns"],
        "Incompatible or outdated overlap",
    )
    return current, other


def generations(q):
    entries = []
    for i, p in enumerate(sorted((q / "baselines").glob("generation-*.json")), 1):
        item = read(p)
        require(
            p.name == f"generation-{i:05d}.json"
            and item["generation"] == i
            and item["operator"].strip()
            and item["reason"].strip(),
            "Broken baseline history",
        )
        parent = item["proposal"]
        current, other = proposal(q, parent, entries, item["utc_ns"])
        require(
            current == item["baseline"] and other == item["overlap"],
            "Rewritten overlap evidence",
        )
        entries.append(item)
    return entries


def change(queue, path, sha, operator, reason):
    require(
        operator.strip() and reason.strip() and digest(path) == sha,
        "Pin a reviewed proposal and supply operator and reason",
    )
    spec = read(path)
    require(digest(path) == sha, "Edited proposal")
    dest = queue / "baselines"
    with mutex(dest / "change.lock"):
        events = generations(queue)
        now = time.time_ns()
        current, other = proposal(queue, spec, events, now)
        event = dict(
            generation=len(events) + 1,
            utc_ns=now,
            operator=operator,
            reason=reason,
            sha256=sha,
            proposal=spec,
            baseline=current,
            overlap=other,
        )
        save(dest / f"generation-{len(events) + 1:05d}.json", event)
        return dict(
            generation=event["generation"],
            head=fingerprint(event),
            baseline=current["name"],
        )


def trends(queue, rows, now):
    events = generations(queue)
    output = []
    for idx, event in enumerate(events):
        start = event["utc_ns"]
        require(start <= now, "Baseline change after report time")
        end = events[idx + 1]["utc_ns"] if idx + 1 < len(events) else now + 1
        base = event["baseline"]
        for key, initial in base["values"].items():
            points = []
            for row in rows:
                if not (row["final"] and not row["expired"]):
                    continue
                for detail in row["details"]:
                    if not (
                        detail["status"] == "passed"
                        and detail["name"].split(":")[0] == base["name"].split(":")[0]
                    ):
                        continue
                    path = queue / detail["path"] / "result.json"
                    time_ns = read(path)["ended_ns"]
                    if not start <= time_ns < end:
                        continue
                    obs = observation(
                        queue, row["plan"], row["index"], detail["name"], now
                    )
                    if obs["contract"] != base["contract"]:
                        continue
                    value = obs["values"][key]
                    points.append(
                        dict(
                            utc_ns=time_ns,
                            plan=row["plan"],
                            slot=row["index"],
                            revision=obs["revision"],
                            ms=value,
                            relative=value / initial - 1,
                        )
                    )
            last = base["stamp"]
            deviation = regression = None
            points.sort(key=lambda p: p["utc_ns"])
            for p in points:
                change = p["relative"]
                if abs(change) >= event["proposal"]["threshold"] and not deviation:
                    deviation = [last, p["utc_ns"]]
                if change >= event["proposal"]["threshold"] and not regression:
                    regression = [last, p["utc_ns"]]
                last = p["utc_ns"]
            output.append(
                dict(
                    generation=idx + 1,
                    baseline=base,
                    case=key,
                    start=start,
                    threshold=event["proposal"]["threshold"],
                    points=points,
                    first_deviation_ns=deviation,
                    first_slowdown_ns=regression,
                )
            )
    return output
