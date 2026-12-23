"""Replay a registered RPC trial on CPU, without the controller or Scientist checkout."""

import argparse
import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from collections import Counter
import numpy as np
from safetensors.numpy import load_file


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    def unique(items):
        d = dict(items)
        check(len(d) == len(items), "Duplicate JSON field")
        return d

    return json.loads(path.read_text(), object_pairs_hook=unique)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fp(d):
    return sha(
        json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )


def same(a, b, label):
    check(math.isclose(a, b, rel_tol=2e-12, abs_tol=1e-12), label)


def stream(root, plan, config, pin):
    seen = set()
    workers = set()
    previous = 0
    spec = plan["spec"]
    policy = config["policy"]
    n = policy["aa_pairs"]
    check(
        n >= 4 and n % 2 == 0 and spec["pairs"] % 2 == 0 and spec["pairs"] >= 4,
        "Insufficient pairs",
    )
    for phase, count, seed in [
        ("aa", n, spec["seed"] + 1),
        ("qualification", 1, None),
        ("formal", spec["pairs"], spec["seed"]),
    ]:
        rng = random.Random(seed)
        orders = []
        for _ in range(count // 2):
            block = ["AB", "BA"]
            rng.shuffle(block)
            orders.extend(block)
        if seed is None:
            orders = ["BA"]
        if phase == "formal":
            check(orders == plan["orders"], "Schedule drift")
        table = read(root / (phase + ".json"))
        check(
            table["protocol_sha256"] == pin
            and table["plan_sha256"] == fp(plan)
            and table["phase"] == phase
            and len(table["pairs"]) == count,
            "Wrong phase",
        )
        folder = root / phase
        check(
            sorted(p.name for p in folder.iterdir())
            == [f"pair-{i:03d}" for i in range(count)],
            "Pair count",
        )
        for i, order in enumerate(orders):
            pair = table["pairs"][i]
            check(
                pair["pair"] == i
                and pair["order"] == order
                and set(pair["arms"]) == set("AB"),
                "Pair order",
            )
            attempts = sorted((folder / f"pair-{i:03d}").iterdir())
            check(1 <= len(attempts) <= policy["retries"] + 1, "Retry count")
            for index, directory in enumerate(attempts):
                t = read(directory / "terminal.json")
                check(
                    directory.name == t["attempt"] == f"attempt-{index:02d}"
                    and t["phase"] == phase
                    and t["pair"] == i
                    and t["pin"] == pin
                    and t["order"] == order,
                    "Attempt drift",
                )
                check(previous < t["time_ns"] < t["end_ns"], "Overlapping attempts")
                previous = t["end_ns"]
                if directory != attempts[-1]:
                    check(
                        t["status"] == "operator_interrupt" and len(t["starts"]) < 2,
                        "Dropped failure",
                    )
                    continue
                check(
                    t["status"] == "passed"
                    and directory.name == pair["attempt"]
                    and sha((directory / "terminal.json").read_bytes())
                    == pair["receipt"],
                    "Receipt mismatch",
                )
                for slot in order:
                    physical = "A" if phase == "aa" else slot
                    arm = pair["arms"][slot]
                    path = directory / slot
                    record = t["starts"][slot]
                    check(
                        set(record["files"])
                        == {
                            "start.json",
                            "overlay.json",
                            "identity.json",
                            "device.log",
                            "log",
                        },
                        "Missing receipt",
                    )
                    for file, digest in record["files"].items():
                        check(
                            digest == sha((path / file).read_bytes()),
                            "Broken file " + file,
                        )
                    check(
                        arm == read(path / "start.json")
                        and arm["status"] == "passed"
                        and arm["plan_sha256"] == fp(plan),
                        "Unbound summary",
                    )
                    identity = read(path / "identity.json")
                    sid = record["start_id"]
                    check(
                        identity
                        == dict(
                            slot=slot,
                            arm=physical,
                            pair=i,
                            phase=phase,
                            start_id=sid,
                            pin=pin,
                        )
                        and sid == arm["start_id"]
                        and sid not in seen,
                        "Reused start",
                    )
                    seen.add(sid)
                    check(
                        arm["arm"] == physical
                        and arm["revision"]
                        == spec["base" if physical == "A" else "head"],
                        "Wrong commit",
                    )
                    overlay = read(path / "overlay.json")
                    check(
                        overlay["passed"]
                        and not overlay["errors"]
                        and overlay["loaded_native_modules"]
                        and overlay["files"],
                        "No import audit",
                    )
                    for row in overlay["files"].values():
                        check(
                            row["expected_sha256"]
                            == row["source_sha256"]
                            == row["installed_sha256"],
                            "Wrong installation",
                        )
                    for k, origin in arm["origins"].items():
                        check(
                            Path(origin).is_relative_to(
                                Path(config["roots"][physical]) / k
                            ),
                            "Import outside arm",
                        )
                    device = (path / "device.log").read_text()
                    check(
                        "No running processes found in NPU 0" in device
                        and "910B2" in device,
                        "Unverified device",
                    )
                    worker = arm["items"][0]["memory"][0]
                    identity = (worker["pid"], worker["pid_start_ticks"])
                    check(identity not in workers, "Worker reuse")
                    workers.add(identity)
                    yield phase, i, slot, arm, identity


def verify_output(full, ref, first, singles, token):
    check(set(full) == set(ref) == set(first), "Output schema")
    check(len(singles) == len(full["embedding"]), "Singleton count")
    for k, y in full.items():
        x = y.astype(np.float64)
        b = ref[k].astype(np.float64)
        limit = 1e-5 if k == "embedding" else 0.001
        check(
            x.shape == b.shape and np.isfinite(x).all() and np.isfinite(b).all(),
            "Shape or nonfinite values",
        )
        check(np.max(np.abs(x - b)) <= limit, "Absolute parity")
        check(
            np.linalg.norm(x - b) / max(np.linalg.norm(b), 1e-12) <= 1e-4,
            "Relative parity",
        )
        check(np.max(np.abs(x - first[k])) <= 1e-6, "Repeatability")
        for i, s in enumerate(singles):
            right = s[k][0]
            left = x[i, : len(right)] if k == "token_embeddings" else x[i]
            check(
                right.shape == left.shape and np.max(np.abs(left - right)) <= limit,
                "Batch versus singleton",
            )
    if token:
        check(
            np.array_equal(full["token_embeddings"][:, 0], full["cell_emb"]),
            "CLS mismatch",
        )
    check(
        np.max(np.abs(np.linalg.norm(full["embedding"], axis=1) - 1)) <= 1e-5,
        "Norm mismatch",
    )


def verify_starts(root, plan, config, pin):
    for name in ["reference.safetensors", "reference.json"]:
        path = root / "oracle" / name
        hashes = {v for k, v in config["pins"].items() if k.endswith("/oracle/" + name)}
        check(hashes == {sha(path.read_bytes())}, "Changed oracle")
    reference = load_file(root / "oracle/reference.safetensors")
    oracle = read(root / "oracle/reference.json")
    seen = set()
    counters = Counter()
    identities = {}
    results = []
    times = {}

    def load(h):
        check(
            len(h) == 64 and all(c in "0123456789abcdef" for c in h), "Bad object name"
        )
        file = root / "objects" / h
        check(sha(file.read_bytes()) == h, "Changed output")
        return load_file(file)

    for phase, i, slot, arm, worker in stream(root, plan, config, pin):
        counters[phase + "_starts"] += 1
        last = 0
        for item, row in zip(plan["selection"]["items"], arm["items"], strict=True):
            key = item["id"]
            group, name = key.split("/")
            check(
                row["id"] == key and row["case_sha256"] == item["case_sha256"],
                "Selection mismatch",
            )
            check(
                oracle[key]["input"] == row["input_sha256"] == config["inputs"][key],
                "Changed input",
            )
            identity = fp([row["work"], row["input_sha256"], row["timing_scope"]])
            check(
                row["work"]["jobs"] > 0
                and identity == identities.setdefault(key, identity),
                "Workload drift",
            )
            check(
                row["reference"] == "passed" and row["validity"] == "unknown",
                "Unexpected quality claim",
            )
            expected = arm["arm"] == "B" and key in config["packed"]
            path = row["path"]
            ref = {
                k.split(".", 1)[1]: v
                for k, v in reference.items()
                if k.startswith(name + ".")
            }
            check(
                path["packed"] == path["requested"] == expected
                and path["byte_count"]
                == (ref["token_embeddings"].nbytes if expected else 0),
                "Wrong branch",
            )
            counters[phase + "_packed_probes"] += int(expected)
            protocol = plan["selection"]["suites"][group]["protocol"]
            events = row["events"]
            check(
                [v["phase"] for v in events]
                == ["first"]
                + ["warmup"] * protocol["warmup_repetitions"]
                + ["steady"] * protocol["steady_repetitions"],
                "Wrong phases",
            )
            active = []
            for e in events:
                check(last < e["begin"] < e["end"], "Clock error")
                last = e["end"]
                counters[phase + "_requests"] += 1
                if e["phase"] == "steady":
                    active.append(e["end"] - e["begin"])
                    counters[phase + "_steady"] += 1
                signature = (
                    name,
                    e["output"],
                    events[0]["output"],
                    tuple(row["singletons"]),
                )
                if signature not in seen:
                    verify_output(
                        load(e["output"]),
                        ref,
                        load(events[0]["output"]),
                        [load(h) for h in row["singletons"]],
                        "token_embeddings" in ref,
                    )
                    seen.add(signature)
            mid = statistics.median(active) / 1e6
            same(mid, row["p50_ms"], "Median mismatch")
            times[phase, i, slot, key] = mid
            before, after = row["memory"]
            for m in [before, after]:
                check(
                    worker == (m["pid"], m["pid_start_ticks"])
                    and m["rss_bytes"] > 0
                    and m["peak_allocated_bytes"] > 0,
                    "Wrong memory sample",
                )
            results.append(
                dict(
                    phase=phase,
                    pair=i,
                    slot=slot,
                    case=key,
                    p50_ms=mid,
                    peak_bytes=after["peak_allocated_bytes"],
                    rss_bytes=after["rss_bytes"],
                    startup_ns=arm["startup_ns"],
                    worker=worker,
                    work=row["work"],
                    start=arm["start_id"],
                    path=path,
                )
            )
    return times, dict(counters), len(seen), results


def bootstrap(logs, orders, seed):
    # Rebuild the controller's deterministic draw stream using uniforms and
    # integer indices, without importing the implementation or its quantile code.
    rng = random.Random(seed)
    groups = [
        [x for x, order in zip(logs, orders, strict=True) if order == label]
        for label in dict.fromkeys(orders)
    ]
    check(
        len(groups) == 2 and len(groups[0]) == len(groups[1]) >= 2, "Unbalanced strata"
    )
    points = []
    for _ in range(10000):
        sample = [pool[int(rng.random() * len(pool))] for pool in groups for _ in pool]
        points.append(1 - math.exp(sum(sample) / len(sample)))
    return np.quantile(points, [0.025, 0.975]).tolist()


def simulation(n, sigma, seed, gain):
    # Common resampling indices across simulations, preserving each order stratum.
    rng = np.random.default_rng(seed)
    trials = 4000
    h = n // 2
    weights = (
        np.concatenate(
            [rng.multinomial(h, [1 / h] * h, size=10000) for _ in range(2)], axis=1
        )
        / n
    )
    coverage = false_alarm = detect = 0
    for _ in range(trials // 100):
        logs = rng.normal(0, sigma, (100, n))
        lo, hi = np.quantile(logs @ weights.T, [0.025, 0.975], axis=1)
        coverage += int(np.count_nonzero((lo <= 0) & (hi >= 0)))
        false_alarm += int(np.count_nonzero(hi < 0))
        detect += int(np.count_nonzero(hi + math.log1p(-gain) < 0))
    return dict(
        simulations=trials,
        log_sd=sigma,
        seed=seed,
        resamples=10000,
        nominal=0.95,
        coverage=coverage / trials,
        one_sided_false_positive=false_alarm / trials,
        detection_at_target_vs_zero=detect / trials,
        precision_ok=coverage / trials >= 0.93 and false_alarm / trials <= 0.07,
    )


def audit(root, pin):
    config = read(root / "protocol.json")
    plan = read(root / "plan.json")
    spec = plan["spec"]
    check(fp(config) == pin and fp(plan) == config["plan_sha256"], "Pin mismatch")
    times, counts, unique, rows = verify_starts(root, plan, config, pin)
    aa = read(root / "aa.json")["calibration"]
    formal = read(root / "formal.json")
    report = formal.pop("statistics")
    check(
        fp(formal) == report["measurements_sha256"]
        and report["calibration"] == aa
        and not report["recommend"],
        "Statistics provenance",
    )
    expected = [
        r["id"] for r in plan["selection"]["items"] if r["role"] != "prerequisite"
    ]
    check(expected == [r["id"] for r in report["results"]], "Missing endpoint")
    summary = {}
    policy = config["policy"]
    for item, r in zip(
        (r for r in plan["selection"]["items"] if r["role"] != "prerequisite"),
        report["results"],
        strict=True,
    ):
        key = r["id"]
        check(
            r["role"] == item["role"]
            and r["protected"] == item["protected"]
            and not r["all_valid"],
            "Role drift",
        )
        a, b = [
            [times["formal", i, slot, key] for i in range(spec["pairs"])]
            for slot in "AB"
        ]
        check(r["A"] == a and r["B"] == b, "Pair result mismatch")
        logs = [math.log(y) - math.log(x) for x, y in zip(a, b, strict=True)]
        ratio = math.exp(sum(logs) / len(logs))
        ci = bootstrap(logs, plan["orders"], spec["seed"])
        same(ratio, r["ratio_b_over_a"], "Effect")
        same(1 - ratio, r["improvement"], "Sign")
        for v, w in zip(ci, r["ci95"], strict=True):
            same(v, w, "Interval")
        aa_logs = [
            math.log(times["aa", i, "B", key] / times["aa", i, "A", key])
            for i in range(policy["aa_pairs"])
        ]
        sd = float(np.std(aa_logs, ddof=1))
        same(sd, aa["statistics"][key]["log_sd"], "Calibration")
        noise = max(policy["log_sd_floor"], sd * policy["sd_factor"])
        n = max(4, 2 * math.ceil(((2.8 * noise) / -math.log1p(-spec["gain"])) ** 2 / 2))
        check(n == aa["statistics"][key]["required_pairs"], "Budget")
        orders = [pair["order"] for pair in read(root / "aa.json")["pairs"]]
        gap = abs(
            sum(
                v * (1 if o == "AB" else -1)
                for v, o in zip(aa_logs, orders, strict=True)
            )
            * 2
            / len(aa_logs)
        )
        same(gap, aa["statistics"][key]["order_gap"], "Order effect")
        summary[key] = dict(
            role=r["role"],
            protected=r["protected"],
            baseline_median=statistics.median(a),
            candidate_median=statistics.median(b),
            ratio=ratio,
            improvement=1 - ratio,
            interval=ci,
            aa_sd=sd,
            aa_order_gap=gap,
            noise=noise,
            required_pairs=n,
            by_order=r["by_order"],
        )
    primary = summary[spec["primary"]]
    enough = (
        primary["required_pairs"] <= spec["pairs"]
        and primary["aa_order_gap"] <= policy["order_limit"]
    )
    check(aa["budget_sufficient"] == enough, "Precision decision")
    sim = simulation(spec["pairs"], primary["noise"], spec["seed"] + 2, spec["gain"])
    return dict(
        schema="bio.trial.audit.v2",
        passed=True,
        protocol=pin,
        plan=fp(plan),
        counts=counts,
        numerical_comparisons=unique,
        summary=summary,
        simulation=sim,
        exploratory_only=not (enough and sim["precision_ok"]),
        recommend=False,
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--pin", required=True)
    args = p.parse_args()
    print(json.dumps(audit(args.root, args.pin), allow_nan=False, indent=2))
