"""Independent stdlib audit of v1 observations. No client or accounting imports."""

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


def sha(raw):
    return sha256(raw).hexdigest()


def score(a, b):
    # Decimal arithmetic, independent normalization and dot product.
    with localcontext() as ctx:
        ctx.prec = 50
        x = list(map(Decimal, a))
        y = list(map(Decimal, b))

        def dot(v, w):
            return sum(i * j for i, j in zip(v, w, strict=True))

        return float(dot(x, y) / (dot(x, x) * dot(y, y)).sqrt())


def ranks(items, n):
    def quantile(percent):
        if items:
            return sorted(items)[math.ceil(percent * len(items) / 100) - 1]

    return dict(planned=n, observed=len(items), p95=quantile(95), p99=quantile(99))


def review(root, trusted, source=None):
    def read(file):
        return json.loads((root / file).read_bytes())

    differences = []

    def check(label, expected, actual):
        if expected != actual:
            differences.append(dict(field=label, expected=expected, actual=actual))

    if sha((root / "seal.json").read_bytes()) != trusted:
        raise ValueError("seal mismatch")
    members = read("seal.json")["files"]
    if set(members) != {p.name for p in root.iterdir()} - {"seal.json"}:
        raise ValueError("members mismatch")
    for path, meta in members.items():
        raw = (root / path).read_bytes()
        if meta != dict(bytes=len(raw), sha256=sha(raw)):
            raise ValueError("file mismatch")
    workload = read("workload.json")
    capture = read("capture.json")
    check(
        "workload_digest",
        sha((root / "workload.json").read_bytes()),
        capture["plan_sha256"],
    )
    n = len(workload["cases"])
    if source:
        private = json.loads(source.read_bytes())
        check("input_size", len(private["cases"]), n)
        check("model", sha(private["model"].encode()), workload["model_sha256"])
        for key in ("limits", "dimensions", "min_cosine", "reference_sha256", "kind"):
            check(key, private[key], workload[key])
        for i, case in enumerate(private["cases"]):
            text = case.pop("input")
            body = {
                "encoding_format": "float",
                "input": text,
                "model": private["model"],
            }
            wire = (json.dumps(body, ensure_ascii=False, indent=2) + "\n").encode()
            check(
                f"input{i}",
                case | dict(input_sha256=sha(text.encode()), request_sha256=sha(wire)),
                workload["cases"][i],
            )
    cfg = workload["limits"]
    idle = capture["endpoint_sha256"] is None
    stats = read("diagnostics.json")
    if not idle:
        actual = read("report.json")
        actual_scores = {e["attempt"]: e["cosine"] for e in read("scores.json")}
    ms = 10**6
    wake, sends, delivery, elapsed = [], [], [], []
    results = []
    groups = {}
    terminals = Counter()
    missed = Counter()
    attempts = sent = drain = references = delivered = 0
    max_diff = 0.0
    for i, (case, rows) in enumerate(
        zip(workload["cases"], capture["cases"], strict=True), 1
    ):
        arrival = ms * case["arrival_ms"]
        wake.append(rows[0]["start"] - arrival)
        if idle:
            check("idle", ["idle"], [r["reason"] for r in rows])
            continue
        due = ms * case["due_ms"]
        references += int("reference" in case)
        if "sent" in rows[0]:
            sends.append(rows[0]["sent"] - arrival)
        else:
            missed[rows[0]["reason"]] += 1
        at = None
        state = "not_met"
        reasons = set()
        observations = []
        for j, row in enumerate(rows, 1):
            check("request", case["request_sha256"], row["request_sha256"])
            attempts += 1
            code = row["reason"]
            terminals[code] += 1
            sent += int("sent" in row)
            quality = None
            if code == "complete":
                outcome = "delivered"
                delivered += 1
                end = row["end"]
                drain += int(end > cfg["window_ms"] * ms)
                delivery.append(end - row["sent"])
                elapsed.append(end - arrival)
                value = None
                if end > due:
                    reasons.add("late")
                if "reference" not in case:
                    quality = "unknown"
                    reasons.add("quality_unknown")
                    if end <= due:
                        state = "unknown"
                else:
                    value = score(row["vector"], case["reference"])
                    if value >= workload["min_cosine"]:
                        quality = "pass"
                        at = end
                        if end <= due:
                            state = "on_time"
                    else:
                        quality = "fail"
                        reasons.add("quality_failed")
                observed = actual_scores[f"r{i:04d}.{j}"]
                if value is None or observed is None:
                    check("missing_score", value, observed)
                else:
                    max_diff = max(max_diff, abs(value - observed))
            else:
                if "sent" not in row:
                    outcome = "not_sent"
                elif code in ("drain", "timeout"):
                    outcome = "timeout"
                elif code == "cancelled":
                    outcome = "cancelled"
                elif code == "http" and row["status"] in {401, 403, 429, 503}:
                    outcome = "rejected"
                else:
                    outcome = "failed"
                reasons.add(outcome)
                if code == "unauthorized":
                    reasons.add("unauthorized_fields")
            observations.append(
                dict(
                    outcome=outcome,
                    quality=quality,
                    sent=row.get("sent"),
                    first=row.get("first"),
                    end=row["end"] if "sent" in row else None,
                )
            )
        label = f"r{i}"
        item = dict(
            result=label,
            arrival=arrival,
            due=due,
            qualified_at=at,
            qualified=at is not None,
            state=state,
            on_time=state == "on_time",
            reasons=sorted(reasons),
        )
        row = actual["results"][i - 1]
        check(label, item, {k: row[k] for k in item})
        check(
            label + ".attempts",
            observations,
            [{k: r[k] for k in observations[0]} for r in row["attempts"]],
        )
        results.append(item)
        groups.setdefault(case["group"], []).append(item)
    late = sum(t > cfg["max_lag_ms"] * ms for t in (wake if idle else sends))
    expected = dict(
        planned=n,
        wake=ranks(wake, n),
        late=late,
        idle=idle,
        observe=capture["observe"],
        warmup_count=len(capture["warmup"]),
        window_ns=cfg["window_ms"] * ms,
        drain_ns=capture["drained_ns"] - cfg["window_ms"] * ms,
        cleanup_ns=capture["cleanup_end_ns"] - capture["drained_ns"],
        samples=ranks(
            [b - a for a, b in capture["samples"]],
            (cfg["window_ms"] - 1) // cfg["sample_ms"] if capture["observe"] else 0,
        ),
    )
    out = dict(
        seal=trusted,
        plan=capture["plan_sha256"],
        differences=differences,
        diagnostics=expected,
    )
    if not idle:
        check("score_tolerance_1e-12", True, max_diff <= 1e-12)
        check("scored_rows", delivered, len(actual_scores))
        grouped = []
        for j, (_, members) in enumerate(sorted(groups.items()), 1):
            state = (
                "on_time"
                if all(m["state"] == "on_time" for m in members)
                else (
                    "not_met"
                    if any(m["state"] == "not_met" for m in members)
                    else "unknown"
                )
            )
            grouped.append(
                dict(
                    group=f"g{j}",
                    results=[r["result"] for r in members],
                    state=state,
                    completed_at=max(m["qualified_at"] for m in members)
                    if all(m["qualified"] for m in members)
                    else None,
                )
            )
        check("groups", grouped, actual["groups"])
        check("denominator", n, len(actual["results"]))
        good = sum(g["state"] == "on_time" for g in grouped)
        counts = dict(
            planned_results=n,
            observation_rows=attempts,
            attempt_count=sent,
            qualified_unique=sum(r["qualified"] for r in results),
            on_time_unique=sum(r["on_time"] for r in results),
            complete_groups=good,
            group_count=len(grouped),
            unknown_groups=sum(g["state"] == "unknown" for g in grouped),
            confirmed_group_rate=good / len(grouped),
            total_device_time=None,
        )
        timing = dict(
            arrival_to_send=ranks(sends, n),
            send_to_delivery=ranks(delivery, n),
            arrival_to_delivery=ranks(elapsed, n),
            without_delivery=n - delivered,
        )
        check("counts", counts, actual["counts"])
        check("timings", timing, actual["timings"])
        distorted = bool(late or sent != attempts)
        scope = "diagnostic_only" if distorted else "caller_observation"
        check("scope", scope, actual["scope"]["measurement"])
        expected.update(
            distorted=distorted,
            scope=scope,
            sent_results=len(sends),
            missed=n - len(sends),
            missed_by_reason=dict(missed),
            attempts_sent=sent,
            retries_sent=sent - len(sends),
            skipped_retries=attempts - sent - sum(missed.values()),
            terminal_rows=attempts,
            terminal_by_reason=dict(terminals),
            references=references,
            in_drain=drain,
        )
        out.update(
            counts=counts,
            timings=timing,
            groups=grouped,
            results=results,
            max_abs_cosine_diff=max_diff,
        )
    else:
        expected.update(distorted=bool(late), scope="scheduler_only")
    check("diagnostics", expected, {key: stats[key] for key in expected})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    result = review(args.archive, args.sha256, args.input)
    print(json.dumps(result, sort_keys=True, indent=2))
    sys.exit(int(bool(result["differences"])))
