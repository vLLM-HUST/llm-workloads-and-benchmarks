"""Serial, append-only, whole-pair trial collection. No release decisions."""

import argparse
import fcntl
import math
import os
import signal
import statistics
import subprocess
import time
import uuid
from pathlib import Path

from .bio_acquire import require, save
from .bio_catalog import fingerprint, digest
from .bio_registry import read_document as read
from .bio_trial import confirm, schedule
from .bio_impact import verify_files
from .bio_trial_stats import analyze


def stages(plan, policy):
    spec = plan["spec"]
    for name in ["log_sd_floor", "sd_factor", "order_limit"]:
        value = policy[name]
        require(
            type(value) in (float, int) and math.isfinite(value) and value > 0,
            "Invalid calibration policy",
        )
    require(policy["sd_factor"] >= 1, "Cannot reduce observed noise")
    n = policy["aa_pairs"]
    require(type(n) is int and n >= 4 and n % 2 == 0, "Insufficient A/A budget")
    require(
        type(policy["retries"]) is int and 0 <= policy["retries"] <= 3,
        "Invalid retry limit",
    )
    require(
        spec["purpose"] == "preview"
        and spec["metric"] == "p50_ms"
        and schedule(spec) == plan["orders"]
        and spec["pairs"] >= 4
        and 0 < spec["gain"] < 1,
        "Expected a balanced latency trial",
    )
    return {
        "aa": schedule(spec | {"pairs": n, "seed": spec["seed"] + 1}),
        "qualification": ["BA"],
        "formal": plan["orders"],
    }


def calibrate(plan, policy, pairs):
    spec = plan["spec"]
    orders = stages(plan, policy)["aa"]
    require(len(pairs) == len(orders), "Incomplete A/A")
    measures = {}
    for i, item in enumerate(plan["selection"]["items"]):
        values = []
        for j, (pair, order) in enumerate(zip(pairs, orders, strict=True)):
            require(pair["order"] == order and pair["pair"] == j, "Wrong A/A order")
            lr = []
            for side in "AB":
                arm = pair["arms"][side]
                require(
                    arm["revision"] == spec["base"] and arm["status"] == "passed",
                    "Wrong A/A baseline",
                )
                row = arm["items"][i]
                require(row["id"] == item["id"], "Wrong A/A case")
                lr.append(row["p50_ms"])
            values.append(math.log(lr[1] / lr[0]))
        sd = statistics.stdev(values)
        noise = max(policy["log_sd_floor"], sd * policy["sd_factor"])
        n = (2.8 * noise / -math.log1p(-spec["gain"])) ** 2
        needed = max(4, 2 * math.ceil(n / 2))
        by_order = {
            o: statistics.fmean(
                v for v, k in zip(values, orders, strict=True) if k == o
            )
            for o in ("AB", "BA")
        }
        measures[item["id"]] = dict(
            log_ratios=values,
            log_sd=sd,
            noise=noise,
            required_pairs=needed,
            by_order=by_order,
            order_gap=abs(by_order["AB"] - by_order["BA"]),
        )
    primary = measures[spec["primary"]]
    enough = (
        primary["required_pairs"] <= spec["pairs"]
        and primary["order_gap"] <= policy["order_limit"]
    )
    return dict(
        statistics=measures,
        primary=spec["primary"],
        pairs=len(pairs),
        budget_sufficient=enough,
        scope="precision_screen" if enough else "exploratory_only",
        recommend=False,
    )


def check_start(arm, plan, physical, start_id, store):
    require(
        arm.get("status") == "passed"
        and arm["start_id"] == start_id
        and arm["arm"] == physical
        and arm["revision"] == plan["spec"]["base" if physical == "A" else "head"]
        and arm["plan_sha256"] == fingerprint(plan),
        "Start identity mismatch",
    )
    require(len(arm["items"]) == len(plan["selection"]["items"]), "Start incomplete")
    worker = None
    last = 0
    verified = set()
    for item, row in zip(plan["selection"]["items"], arm["items"], strict=True):
        key = item["id"]
        require(
            row["id"] == key
            and row["case_sha256"] == item["case_sha256"]
            and row["reference"] == "passed",
            "Case mismatch",
        )
        protocol = plan["selection"]["suites"][key.split("/")[0]]["protocol"]
        events = row["events"]
        phases = (
            ["first"]
            + ["warmup"] * protocol["warmup_repetitions"]
            + ["steady"] * protocol["steady_repetitions"]
        )
        require([r["phase"] for r in events] == phases, "Missing or reordered request")
        for event in events:
            require(last < event["begin"] < event["end"], "Invalid request clock")
            last = event["end"]
        for memory in row["memory"]:
            identity = (memory["pid"], memory["pid_start_ticks"])
            if worker is None:
                worker = identity
            require(worker == identity, "Changed worker")
        require(len(row["memory"]) == 2, "Missing resource record")
        p50 = statistics.median(
            (v["end"] - v["begin"]) / 1e6 for v in events if v["phase"] == "steady"
        )
        require(row["p50_ms"] == p50, "Summary time drift")
        outputs = {v["output"] for v in events}
        require(
            outputs == set(row["checks"])
            and row["singletons"]
            and all(
                metrics and all(m["passed"] is True for m in metrics)
                for metrics in row["checks"].values()
            ),
            "Incomplete numerical checks",
        )
        for h in outputs | set(row["singletons"]):
            require(
                len(h) == 64 and all(c in "0123456789abcdef" for c in h),
                "Bad output ID",
            )
            if h not in verified:
                require(digest(store / h) == h, "Changed raw tensor")
                verified.add(h)
    return worker


def check_inputs(config):
    for path, sha in config["pins"].items():
        require(digest(Path(path)) == sha, "Changed input " + path)
    for path, rev in config["sources"].items():
        require(
            subprocess.check_output(
                ["git", "-C", path, "rev-parse", "HEAD"], text=True
            ).strip()
            == rev
            and not subprocess.check_output(
                ["git", "-C", path, "status", "--porcelain"]
            ),
            "Changed source " + path,
        )


def launch(command, folder, timeout):
    with (folder / "log").open("xb") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = process.wait(timeout=timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                process.wait()
            raise
    require(code == 0, f"Start exited with {code}. See {folder}/log")


def attempt(plan, protocol, root, folder, phase, i, order):
    record = {
        "pin": fingerprint(protocol),
        "phase": phase,
        "pair": i,
        "order": order,
        "time_ns": time.time_ns(),
        "attempt": folder.name,
        "starts": {},
    }
    save(folder / "running.json", record)
    try:
        for side in order:
            physical = "A" if phase == "aa" else side
            target = folder / side
            target.mkdir()
            start_id = uuid.uuid4().hex
            save(
                target / "identity.json",
                dict(
                    start_id=start_id,
                    arm=physical,
                    slot=side,
                    phase=phase,
                    pair=i,
                    pin=record["pin"],
                ),
            )
            cmd = protocol["command"] + [
                physical,
                str(root),
                str(root / "plan.json"),
                str(target),
                start_id,
            ]
            print(phase, i, folder.name, side, physical, start_id, flush=True)
            launch(cmd, target, protocol["timeout"])
            actual = read(target / "start.json")
            check_start(actual, plan, physical, start_id, root / "objects")
            for row in actual["items"]:
                require(
                    row["input_sha256"] == protocol["inputs"][row["id"]], "Input drift"
                )
                require(
                    row["path"]["packed"]
                    == (physical == "B" and row["id"] in protocol["packed"]),
                    "Path mismatch",
                )
            record["starts"][side] = {
                "start_id": start_id,
                "files": {
                    n: digest(target / n)
                    for n in (
                        "identity.json",
                        "start.json",
                        "log",
                        "overlay.json",
                        "device.log",
                    )
                },
            }
            save(folder / "running.json", record)
    except KeyboardInterrupt:
        save(
            folder / "terminal.json",
            record | {"status": "operator_interrupt", "end_ns": time.time_ns()},
        )
        raise
    except BaseException as exc:
        save(
            folder / "terminal.json",
            record | {"status": "failed", "reason": str(exc), "end_ns": time.time_ns()},
        )
        raise
    save(
        folder / "terminal.json",
        record | {"status": "passed", "end_ns": time.time_ns()},
    )


def collect_pair(plan, protocol, root, phase, i, order, run):
    folder = root / phase / f"pair-{i:03d}"
    if run:
        folder.mkdir(exist_ok=True, parents=True)
    attempts = sorted(folder.glob("attempt-*"))
    for index, directory in enumerate(attempts):
        require(
            index <= protocol["policy"]["retries"]
            and directory.name == f"attempt-{index:02d}",
            "Attempt gap or retry limit",
        )
        terminal = read(directory / "terminal.json")
        require(
            all(
                terminal[k] == v
                for k, v in dict(
                    pin=fingerprint(protocol),
                    phase=phase,
                    pair=i,
                    order=order,
                    attempt=directory.name,
                ).items()
            ),
            "Attempt identity changed",
        )
        if terminal["status"] == "operator_interrupt":
            require(
                terminal.get("starts") is not None
                and not all(k in terminal["starts"] for k in "AB"),
                "Complete attempt cannot be discarded",
            )
            continue
        require(
            terminal["status"] == "passed" and directory == attempts[-1],
            "Failed start cannot be excluded",
        )
        arms = {}
        for side in order:
            rec = terminal["starts"][side]
            require(
                set(rec["files"])
                == {"start.json", "identity.json", "device.log", "overlay.json", "log"}
                and all(
                    digest(directory / side / n) == h for n, h in rec["files"].items()
                ),
                "Changed attempt files",
            )
            physical = "A" if phase == "aa" else side
            target = directory / side
            identity = read(target / "identity.json")
            require(
                identity
                == dict(
                    start_id=rec["start_id"],
                    slot=side,
                    arm=physical,
                    phase=phase,
                    pair=i,
                    pin=fingerprint(protocol),
                ),
                "Start receipt binding drift",
            )
            arm = read(target / "start.json")
            check_start(arm, plan, physical, rec["start_id"], root / "objects")
            arms[side] = arm
        return dict(
            pair=i,
            order=order,
            arms=arms,
            attempt=directory.name,
            receipt=digest(directory / "terminal.json"),
        )
    require(
        run and len(attempts) <= protocol["policy"]["retries"],
        "Missing complete pair or retries exhausted",
    )
    directory = folder / f"attempt-{len(attempts):02d}"
    directory.mkdir()
    check_inputs(protocol)
    attempt(plan, protocol, root, directory, phase, i, order)
    check_inputs(protocol)
    return collect_pair(plan, protocol, root, phase, i, order, False)


def execute(root, pin, run=True, through="formal"):
    config = read(root / "protocol.json")
    require(
        fingerprint(config) == pin and config["schema"] == "bio.trial.collection.v2",
        "Protocol digest mismatch",
    )
    plan = confirm(read(root / "plan.json"), config["plan_sha256"])
    if run:
        check_inputs(config)
        verify_files(plan["changes"], config["roots"])
    policy = config["policy"]
    identities = set()
    workers = set()
    inputs = {}
    results = {}
    for phase, orders in stages(plan, policy).items():
        pairs = []
        require(
            {p.name for p in (root / phase).glob("pair-*")}
            <= {f"pair-{i:03d}" for i in range(len(orders))},
            "Extra pair",
        )
        for i, order in enumerate(orders):
            pair = collect_pair(plan, config, root, phase, i, order, run)
            for side, arm in pair["arms"].items():
                mem = arm["items"][0]["memory"][0]
                key = (mem["pid"], mem["pid_start_ticks"])
                require(
                    arm["start_id"] not in identities and key not in workers,
                    "Reused start or worker",
                )
                workers.add(key)
                identities.add(arm["start_id"])
                for row in arm["items"]:
                    name = row["id"]
                    signature = fingerprint(
                        [row["work"], row["input_sha256"], row["timing_scope"]]
                    )
                    require(
                        inputs.setdefault(name, signature) == signature
                        and row["input_sha256"] == config["inputs"][name],
                        "Workload drift",
                    )
                    require(
                        row["path"]["packed"]
                        == (phase != "aa" and side == "B" and name in config["packed"]),
                        "Unexpected execution path",
                    )
            pairs.append(pair)
        outcome = dict(
            schema="bio.trial.starts.v2",
            phase=phase,
            pairs=pairs,
            plan_sha256=fingerprint(plan),
            protocol_sha256=pin,
        )
        if phase == "aa":
            calibration = calibrate(plan, policy, pairs)
            outcome["calibration"] = calibration
        if phase == "formal":
            stats = analyze(plan, outcome)
            outcome["statistics"] = stats | {
                "calibration": calibration,
                "scope": "fixed_budget_exploratory"
                if not calibration["budget_sufficient"]
                else "fixed_budget_paired",
                "recommend": False,
            }
        file = root / (phase + ".json")
        if run and not file.exists():
            save(file, outcome)
        require(read(file) == outcome, "Result drift")
        results[phase] = digest(file)
        print("complete", phase, len(pairs), results[phase], flush=True)
        if phase == through:
            break
    return results


def main(argv):
    p = argparse.ArgumentParser(description="Run or recheck a pinned local trial")
    p.add_argument("root", type=Path)
    p.add_argument("--pin", required=True)
    p.add_argument(
        "--through", choices=["aa", "qualification", "formal"], default="formal"
    )
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args(argv)
    root = args.root.resolve()
    with (root / "protocol.json").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(root, args.pin, not args.verify_only, args.through)


if __name__ == "__main__":
    import sys

    main(sys.argv[1:])
