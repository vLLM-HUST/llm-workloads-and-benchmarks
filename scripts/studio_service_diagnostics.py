"""Recompute two bounded public historical diagnostics without starting any service."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy
from statistics import median
import tarfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / "reports"
SIM = ROOT / "simllm-issue3-ttft-admission-20261102"
MUX = ROOT / "muxpd-perf-workload-default-vs-native-20261107"
SIM_PIN = "74f0ee11e4c4f7a6f5f93b59488bad30ddfacf4f2408d76980829ada4b892f5a"
MUX_PIN = "28f195374dc537e667c909a4f332122f0a3fbb8cfe3e094f536ef5cc632a3550"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inventory(root, name, pin):
    path = root / name
    check(digest(path) == pin, "Unreviewed inventory")
    return {
        str(Path(k)): v
        for v, k in (s.split("  ") for s in path.read_text().splitlines())
    }


def verified(root, hashes, key):
    path = root / key
    check(path.resolve() == path and digest(path) == hashes[key], "Changed evidence")
    return path


def simllm():
    sums = inventory(SIM, "SHA256SUMS", SIM_PIN)
    script = runpy.run_path(str(verified(SIM, sums, "analyze.py")))
    saved = json.loads(verified(SIM, sums, "comparisons.json").read_bytes())
    cells = []
    for band, (filename, arms) in script["ARMS"].items():
        path = verified(SIM, sums, "evidence/" + filename)
        workload = script["read_rows"](path)
        check(
            len({row["id"] for row in workload}) == len(workload) == 12,
            "Invalid workload",
        )
        results = {}
        for name, folder in arms.items():
            for file in ("outputs.jsonl", "server.log.gz"):
                verified(SIM, sums, f"evidence/{folder}/{file}")
            summary, rows = script["summarize_arm"](SIM / "evidence" / folder, workload)
            check(
                saved[band][name] == dict(summary=summary, requests=rows),
                "Arm not reproduced",
            )
            results[name] = summary, rows
        for name, (summary, rows) in results.items():
            if "baseline" in name:
                continue
            baseline = "first_baseline" if name.startswith("first_") else "baseline"
            ref, original = results[baseline]
            check(
                [(r["id"], r["prompt_tokens"]) for r in original]
                == [(r["id"], r["prompt_tokens"]) for r in rows],
                "Mismatched prompts",
            )
            if name in ("rollback", "guarded_short"):
                check(
                    [r["output_text"] for r in rows]
                    == [r["output_text"] for r in original],
                    "Output rollback mismatch",
                )
            targets = [
                (a, b) for a, b in zip(original, rows) if not a["id"].endswith("_0")
            ]
            check(len(targets) == 8, "Unexpected target count")
            by_id = {r["id"]: r for r in rows}
            reused = [r for r in rows if r["reuse"]]
            wrong = [r for r in reused if not r["correct"]]
            restored = sum(
                r["output_text"].strip() == by_id[r["reuse"]["source_id"]]["expected"]
                for r in wrong
            )
            cells.append(
                dict(
                    band=band,
                    variant=name,
                    baseline=baseline,
                    input_sha256=digest(path),
                    off=ref,
                    on=summary,
                    target_count=len(targets),
                    target_faster=sum(b["ttft_s"] < a["ttft_s"] for a, b in targets),
                    incorrect_hits=len(wrong),
                    stale_answers=restored,
                    ttft_change_pct=100
                    * (
                        median(b["ttft_s"] for _, b in targets)
                        / median(a["ttft_s"] for a, _ in targets)
                        - 1
                    ),
                    quality_loss=ref["correct"] - summary["correct"],
                    adjacent=name != "guarded_short",
                )
            )
    return dict(
        report=SIM.name,
        inventory=SIM_PIN,
        cells=cells,
        arm_count=sum(map(len, saved.values())),
    )


def quantile(values, percent):
    values = sorted(values)
    pos = (len(values) - 1) * percent / 100
    i = math.floor(pos)
    return values[i] + (pos - i) * (values[math.ceil(pos)] - values[i])


def timing(r, start, end):
    ev = r["events"]
    clocks = [start, r["sched"], r["sent"], *ev, end]
    check(
        not r["error"]
        and ev
        and all(type(x) in (float, int) and math.isfinite(x) for x in clocks)
        and clocks == sorted(clocks),
        "Incomplete response or invalid clock",
    )
    check(
        r["kind"] in ("short", "long")
        and type(r["out"]) is int
        and r["out"] > 1
        and type(r["in"]) is int
        and r["in"] > 0,
        "Invalid workload",
    )
    return dict(
        ttft=ev[0] - r["sched"],
        after_send=ev[0] - r["sent"],
        tpot=(ev[-1] - ev[0]) / (r["out"] - 1),
        max_gap=max((b - a for a, b in zip(ev, ev[1:])), default=0),
        sent=r["sent"],
        gaps=[(a, b) for a, b in zip(ev, ev[1:]) if b - a > 0.5],
    )


def reasons(m, kind, clock="ttft"):
    return (
        "+".join(
            k
            for k, failed in (
                ("first", m[clock] > (3 if kind == "long" else 1)),
                ("mean", m["tpot"] > 0.1),
                ("gap", m["max_gap"] > 0.5),
            )
            if failed
        )
        or "pass"
    )


def summarize(result, plan, published, detail=None):
    rows = result["rows"]
    n = plan["requests"]
    check(
        len(rows) == n and {x["id"] for x in rows} == {f"r{i}" for i in range(n)},
        "Request membership",
    )
    identities, outcomes, metrics = {}, {}, []
    for r in rows:
        ev = r["events"]
        m = timing(r, result["t0"], result["end"])
        if detail is not None:
            detail[r["id"]] = m
        check(
            r["usage"]["prompt_tokens"] == r["in"]
            and r["usage"]["completion_tokens"] == r["out"],
            "Usage mismatch",
        )
        offset = r["sched"] - result["t0"]
        check(abs(round(offset, 4) - offset) < 1e-7, "Schedule precision")
        identities[r["id"]] = (r["kind"], r["in"], r["out"], round(offset, 4))
        service, clock, tpot, stall = (
            m[k] for k in ("after_send", "ttft", "tpot", "max_gap")
        )
        outcomes[r["id"]] = reasons(m, r["kind"]) == "pass"
        metrics.append(
            dict(
                ttft=clock,
                after_send=service,
                tpot=tpot,
                max_gap=stall,
                good_from_send=reasons(m, r["kind"], "after_send") == "pass",
                lag=r["sent"] - r["sched"],
                event_mismatch=len(ev) != r["out"],
                e2e=ev[-1] - r["sched"],
            )
        )
    span = max(r["events"][-1] for r in rows) - result["t0"]
    good = sum(outcomes.values())
    stats = dict(
        requests=n,
        goodput_req=good,
        out_tok_s=sum(r["out"] for r in rows) / span,
        goodput_frac=good / n,
        goodput_req_s=good / span,
        span_s=span,
    )
    for k in ("ttft", "tpot", "after_send", "e2e"):
        for q in (50, 95, 99):
            stats[f"{k}_p{q}"] = quantile([x[k] for x in metrics], q)
    for k in (
        "out_tok_s",
        "goodput_req",
        "goodput_frac",
        "goodput_req_s",
        "ttft_p50",
        "ttft_p99",
        "tpot_p50",
        "tpot_p99",
        "span_s",
    ):
        check(round(stats[k], 4) == published[k], "Different published metric: " + k)
    stats.update(
        good_from_send=sum(m["good_from_send"] for m in metrics),
        max_lag=max(m["lag"] for m in metrics),
        max_gap=max(m["max_gap"] for m in metrics),
        event_mismatch=sum(m["event_mismatch"] for m in metrics),
    )
    for kind, expected in plan["by_kind"].items():
        part = [r for r in rows if r["kind"] == kind]
        check(
            len(part) == expected["n"]
            and all(
                sum(r[k] for r in part) == expected[k]["sum"] for k in ("in", "out")
            ),
            "Stratum mismatch",
        )
    return stats, identities, outcomes


def windows(identity, off, on):
    check(identity.keys() == off.keys() == on.keys(), "Unmatched requests")
    longs = [k for k, x in identity.items() if x[0] == "long"]
    # Integer ticks avoid assigning an exact boundary to different sides on different hosts.
    tick = {k: round(x[3] * 10000) for k, x in identity.items()}

    def group(keys):
        transitions = Counter()
        for k in keys:
            a, b = (reasons(side[k], identity[k][0]) for side in (off, on))
            transitions[a + ">" + b] += 1

        def arm(side):
            stalled = [k for k in keys if side[k]["gaps"]]
            return dict(
                good=sum(reasons(side[k], identity[k][0]) == "pass" for k in keys),
                stalled=len(stalled),
                long_send_in_gap=sum(
                    any(
                        a < side[j]["sent"] < b
                        for j in longs
                        for a, b in side[k]["gaps"]
                    )
                    for k in stalled
                ),
                changed_clock=sum(
                    reasons(side[k], identity[k][0])
                    != reasons(side[k], identity[k][0], "after_send")
                    for k in keys
                ),
            )

        return dict(
            n=len(keys),
            transitions=dict(transitions),
            off=arm(off),
            on=arm(on),
            output_tokens=sum(identity[k][2] for k in keys),
            rescued=sum(
                n
                for t, n in transitions.items()
                if t.endswith(">pass") and t != "pass>pass"
            ),
            lost=sum(
                n
                for t, n in transitions.items()
                if t.startswith("pass>") and t != "pass>pass"
            ),
        )

    result = {}
    for ms in (500, 1000, 2000):
        bins = {}
        for k, (kind, _, _, _) in identity.items():
            if kind == "long":
                label = "long"
            else:
                before = any(0 <= tick[k] - tick[j] <= ms * 10 for j in longs)
                after = any(0 < tick[j] - tick[k] <= ms * 10 for j in longs)
                label = (
                    ("both" if after else "prior")
                    if before
                    else ("next" if after else "neither")
                )
            bins.setdefault(label, []).append(k)
        result[str(ms)] = {label: group(keys) for label, keys in bins.items()}
    return dict(all=group(list(identity)), windows=result)


def muxpd(*, with_windows=False):
    sums = inventory(MUX, "SHA256SUMS-v1", MUX_PIN)

    def file(name):
        return verified(MUX, sums, "data/" + name)

    manifest = json.loads(file("plans-MANIFEST.json").read_bytes())
    hashes = {
        name: sha
        for sha, name in (
            s.split("  ") for s in file("plans.SHA256SUMS").read_text().splitlines()
        )
    }
    check(
        hashes["MANIFEST.json"] == digest(file("plans-MANIFEST.json")),
        "Plan manifest changed",
    )
    summary = json.loads(file("summary.json").read_bytes())
    arms, details = {}, {}
    with tarfile.open(file("raw-loadgen-results.tar.gz")) as archive:
        for member in archive:
            if member.isdir():
                continue
            match = re.fullmatch(
                r"results/wl37-(tp[24])/(native|mux43)/pass1/([^/]+)\.json", member.name
            )
            check(
                member.isfile() and match and member.size < 32_000_000,
                "Unexpected member",
            )
            tp, label, name = match.groups()
            key = tp, name, label
            check(key not in arms, "Duplicate service pass")
            a = json.load(archive.extractfile(member))
            plan = manifest["plans"][name]
            check(
                a["label"] == label
                and a["params"]["name"] == name
                and a["params"]["rate"] == plan["rate"],
                "Wrong recipe",
            )
            details[key] = {}
            arms[key] = summarize(
                a,
                plan,
                summary[tp][name]["native" if label == "native" else "mux"],
                details[key],
            )
    check(len(arms) == 12, "Incomplete pass matrix")
    cells = []
    for name, plan in manifest["plans"].items():
        for tp in ("tp2", "tp4"):
            off, left, before = arms[tp, name, "native"]
            on, right, after = arms[tp, name, "mux43"]
            check(left == right == arms["tp2", name, "native"][1], "Unmatched plan")
            changes = Counter((before[k], after[k]) for k in before)
            cells.append(
                dict(
                    plan=name,
                    tp=int(tp[-1]),
                    plan_sha256=hashes[name + ".json"],
                    target_rps=plan["rate"],
                    strata=plan["by_kind"],
                    off=off,
                    on=on,
                    rescued=changes[False, True],
                    lost=changes[True, False],
                )
            )
            if with_windows:
                cells[-1]["paired"] = windows(
                    left, details[tp, name, "native"], details[tp, name, "mux43"]
                )
    return dict(
        report=MUX.name,
        inventory=MUX_PIN,
        cells=cells,
        source_sha256=manifest["source_sha256"],
        excluded_long=len(manifest["long_excluded_over_context"]),
        eligible_long=manifest["long_pool"],
    )


SL_PIN = "875c17fe5f9c710521de96f675059577bac8527dd1f14c8b490eba1206ece96a"
SUMMARY_PIN = "6e7022c04e72ff5cf0d1f475c0a8bb424d6036ec6aaf8288b757c338e8708012"


def summary_stats(trials):
    rows = [r for trial in trials for r in trial]

    def p95(values):
        return sorted(values)[math.ceil(len(values) * 0.95) - 1]

    elapsed = sum(
        max(x["finished_ms"] for x in trial) - min(x["arrival_ms"] for x in trial)
        for trial in trials
    )
    return dict(
        requests=len(rows),
        rounds=len(trials),
        elapsed_ms=elapsed,
        output_tokens_per_s=1000 * sum(x["output_tokens"] for x in rows) / elapsed,
        ttft_p95_ms=p95([r["ttft_ms"] for r in rows]),
        low_ttft_p95_ms=p95([r["ttft_ms"] for r in rows if r["blocks"] <= 6]),
        high_ttft_p95_ms=p95([r["ttft_ms"] for r in rows if r["blocks"] >= 32]),
        connector_ready_p95_ms=p95([r["kv_ready_ms"] for r in rows]),
        max_arrival_deviation_ms=max(
            abs(r["arrival_ms"] - r["planned_arrival_ms"]) for r in rows
        ),
    )


def validate_request(r, expected, seed, event, page):
    size = page * expected["blocks"]
    check(
        r["blocks"] == expected["blocks"] == seed["blocks"] == event["blocks"]
        and r["planned_arrival_ms"] == expected["arrival_ms"]
        and r["cached_tokens"] == 128 * r["blocks"]
        and r["kv_bytes"] == size == event["bytes"]
        and r["kv_ready_ms"] == event["ready_ms"],
        "Plan, reservation or connector mismatch",
    )
    check(
        r["output_tokens"] == seed["output_tokens"] == 16
        and r["output_sha256"] == seed["output_sha256"],
        "Output mismatch",
    )
    check(
        0 < r["ttft_ms"] <= r["finished_ms"] - r["arrival_ms"] + 1e-5, "Invalid timing"
    )


def superload(root):
    file = root / "measurements.zip"
    check(
        digest(file) == SL_PIN and digest(root / "summary.json") == SUMMARY_PIN,
        "Changed SuperLoad data",
    )
    summary = json.loads((root / "summary.json").read_bytes())
    with ZipFile(file) as z:
        plan = json.loads(z.read("plan.json"))
        seed = json.loads(z.read("seed.json"))["requests"]
        store = json.loads(z.read("prefix-store/manifest.json"))
        page = store["page_bytes"]
        check(
            plan["model"] == summary["model"]
            and plan["block_size"] == store["block_size"] == 128
            and len(seed) == len(plan["requests"]) == 8
            and page == summary["page_bytes"],
            "Wrong model or prefix inventory",
        )
        for req in plan["requests"]:
            check(
                store["prefixes"][req["prefix_sha256"]]["blocks"] == req["blocks"],
                "Prefix mismatch",
            )
        results = {}
        for name, config in summary["configurations"].items():
            starts = []
            for label in (name, name + "-reverse"):
                arm = json.loads(z.read(label + ".json"))
                reload = arm["reload_config"]
                check(
                    arm["label"] == label
                    and arm["phase"] == ("fifo" if name == "fifo" else "superload")
                    and arm["io"] == summary["io"]
                    and arm["vllm_version"] == summary["vllm_version"]
                    and reload["buffer_pages"] * 3 * page == summary["host_pool_bytes"]
                    and [
                        reload[k]
                        for k in (
                            "chunk_pages",
                            "first_chunk_pages",
                            "tail_chunk_pages",
                        )
                    ]
                    == [config[k] for k in ("body_pages", "first_pages", "tail_pages")],
                    "Changed settings",
                )
                events = {}
                for line in z.read(label + "-loads.jsonl").splitlines():
                    event = json.loads(line)
                    key = event["request_id"].rsplit("-", 1)[0]
                    check(key not in events, "Duplicate connector acknowledgment")
                    events[key] = event
                check(
                    len(events) == 32 and len(arm["trials"]) == 3,
                    "Trial count mismatch",
                )
                for i, trial in enumerate(arm["trials"]):
                    for j, (row, req, ref) in enumerate(
                        zip(trial, plan["requests"], seed, strict=True)
                    ):
                        key = f"{label}-{i}-{j}"
                        check(
                            row["request_id"] == key
                            and ref["request_id"] == f"seed-{j}",
                            "Wrong ordinal",
                        )
                        validate_request(row, req, ref, events.pop(key), page)
                check(
                    set(events) == {f"{label}--1-{j}" for j in range(8)},
                    "Unmatched warmups",
                )
                starts.append(arm["trials"])
            combined = summary_stats(starts[0] + starts[1])
            for metric, value in combined.items():
                if metric in summary["metrics"][name]:
                    check(
                        math.isclose(
                            value, summary["metrics"][name][metric], rel_tol=1e-10
                        ),
                        "Published metric mismatch: " + metric,
                    )
            results[name] = dict(
                config=config,
                pooled=combined,
                starts=[summary_stats(t) for t in starts],
            )
        return dict(
            source="KimmoZAG/SuperLoad",
            revision="eeecf7c9986e539863f931826b26d64b5b4b603a",
            zip_sha256=SL_PIN,
            summary_sha256=SUMMARY_PIN,
            plan_sha256=sha256(z.read("plan.json")).hexdigest(),
            environment={
                k: summary[k]
                for k in (
                    "device",
                    "model",
                    "vllm_version",
                    "io",
                    "storage",
                    "page_bytes",
                    "host_pool_bytes",
                    "block_tokens",
                )
            },
            order=summary["run_order"],
            plan=summary["requests"],
            quality="seed_output_fingerprint",
            scope="historical_configuration_comparison",
            results=results,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--superload", type=Path)
    mode.add_argument("--muxpd-windows", action="store_true")
    args = parser.parse_args()
    path = args.output
    if args.muxpd_windows:
        report = muxpd(with_windows=True)
        result = dict(
            schema="studio-muxpd-windows/v1",
            inventory=report["inventory"],
            cells=[
                {k: cell[k] for k in ("plan", "tp", "plan_sha256", "paired")}
                for cell in report["cells"]
            ],
        )
    else:
        result = dict(
            schema="studio-service-diagnostics/v1",
            simllm=simllm(),
            muxpd=muxpd(),
            superload=superload(args.superload),
        )
    with path.open("x", encoding="utf-8") as stream:
        json.dump(
            result, stream, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
        stream.write("\n")
