"""Device-side collector for the registered cell RPC transport trial."""

import os
import json
import time
import sys
import statistics
import hashlib
import subprocess
from pathlib import Path
from vllm_hust_benchmark.bio_catalog import fingerprint, digest
from vllm_hust_benchmark.bio_acquire import require

clock = time.perf_counter_ns


def trace(rt, driver, b, c, pre, arm):
    raw = rt.engine.collective_rpc
    info = []

    def inspect(method, *args, **kwargs):
        ys = raw(method, *args, **kwargs)
        if method == "bio_scgpt":
            y = ys[0]
            buf = y.get("_tokens_fp32")
            info.append(
                dict(
                    packed=bool(buf),
                    byte_count=len(buf[0]) if buf else 0,
                    keys=sorted(y),
                    requested=kwargs["kwargs"].get("pack_tokens", False),
                )
            )
        return ys

    rt.engine.collective_rpc = inspect
    try:
        driver.execute(rt, b, c, pre)
    finally:
        rt.engine.collective_rpc = raw
    wanted = b.operation == "cell_tokens" and arm == "B"
    require(
        len(info) == 1 and info[0]["requested"] == info[0]["packed"] == wanted,
        "Wrong transport",
    )
    require(not wanted or info[0]["byte_count"] > 0, "Empty transport")
    return info[0]


def run(root, planfile, dest, arm, start_id):
    launch = clock()
    from .bio_trial_inputs import rows, suite, assets
    from safetensors.torch import load_file
    import torch
    import vllm
    import vllm_ascend
    from safetensors.torch import save
    from runtime import scgpt_client

    plan = json.loads(planfile.read_text())
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(rev == plan["spec"]["base" if arm == "A" else "head"], "Wrong revision")
    origins = {}
    for tag, mod in [
        ("core", vllm),
        ("plugin", vllm_ascend),
        ("scientist", scgpt_client),
    ]:
        path = Path(mod.__file__).resolve()
        require(path.is_relative_to(Path(os.environ["ARM"]) / tag), "Wrong import")
        origins[tag] = str(path)
    ref = load_file(root / "oracle/reference.safetensors")
    expected = json.loads((root / "oracle/reference.json").read_text())
    jobs = list(rows(plan))
    _, _, b, _ = jobs[0]
    runtime = b.component("driver").open(b.profile, assets, suite["engine_options"])
    startup = clock() - launch
    result = dict(
        schema="bio.start.trace.v1",
        start_id=start_id,
        revision=rev,
        arm=arm,
        plan_sha256=fingerprint(plan),
        startup_ns=startup,
        pid=os.getpid(),
        origins=origins,
        items=[],
    )
    objects = root / "objects"
    objects.mkdir(exist_ok=True)

    def store(obj):
        payload = save(
            {
                k: torch.as_tensor(v, dtype=torch.float32).contiguous()
                for k, v in obj.items()
            }
        )
        h = hashlib.sha256(payload).hexdigest()
        where = objects / h
        if not where.exists():
            temp = dest / "pending"
            temp.write_bytes(payload)
            temp.replace(where)
        require(digest(where) == h, "Tensor digest mismatch")
        return h

    try:
        for item, c, b, pre in jobs:
            name = item["id"]
            oracle = expected[name]
            require(fingerprint(pre) == oracle["input"], "Prepared input drift")
            want = oracle["meta"] | {
                k.split(".", 1)[1]: v
                for k, v in ref.items()
                if k.split(".", 1)[0] == c["id"]
            }
            driver = b.component("driver")
            collect = b.component("collector")
            before = collect.snapshot(runtime, b.profile, reset=True)
            observed = []
            events = []
            require(before["pid"] > 0, "No worker")
            protocol = suite["protocol"]
            phases = (
                ["first"]
                + ["warmup"] * protocol["warmup_repetitions"]
                + ["steady"] * protocol["steady_repetitions"]
            )
            for phase in phases:
                t = clock()
                y = driver.execute(runtime, b, c, pre)
                end = clock()
                observed.append(y)
                events.append(dict(phase=phase, begin=t, end=end))
            after = collect.snapshot(runtime, b.profile)
            probe = trace(runtime, driver, b, c, pre, arm)
            # The worker and its source tree are constant for the whole start.
            # Audit the loaded overlay once. Keep singleton comparisons per case.
            if not result["items"] or b.operation != "cell_tokens":
                diag = driver.diagnostics(runtime, b, c, pre, observed[0])
                (dest / "overlay.json").write_text(
                    json.dumps(diag["overlay_audit"], sort_keys=True)
                )
            else:
                require(
                    before["pid"] == result["items"][0]["memory"][0]["pid"],
                    "Worker changed",
                )
                request = pre["request"]
                diag = {"first": observed[0], "singletons": []}
                for i, mask in enumerate(request["attention_mask"]):
                    single = {k: [v[i][: sum(mask)]] for k, v in request.items()}
                    diag["singletons"].append(
                        driver.execute(runtime, b, c, {"request": single})
                    )
            work = driver.work(b, c, pre, observed[0])
            ev = b.component("evaluator")
            checked = {}
            for event, y in zip(events, observed, strict=True):
                h = event["output"] = store(y)
                if h not in checked:
                    actual = {
                        k: v.numpy() if isinstance(v, torch.Tensor) else v
                        for k, v in y.items()
                    }
                    metrics = ev.compare(b, c, pre, actual, want, diag, suite["gates"])
                    require(
                        metrics and all(v["passed"] for v in metrics),
                        "Reference failed "
                        + name
                        + " "
                        + str([m for m in metrics if not m["passed"]]),
                    )
                    checked[h] = metrics
            singles = diag["singletons"]
            singletons = (
                [store(s) for s in singles]
                if isinstance(singles, list)
                else [store({k: torch.stack(v) for k, v in singles.items()})]
            )
            durations = [
                (v["end"] - v["begin"]) / 1e6 for v in events if v["phase"] == "steady"
            ]
            row = dict(
                id=name,
                case_sha256=item["case_sha256"],
                input_sha256=fingerprint(pre),
                timing_scope="prepared_public_call_to_cpu",
                reference="passed",
                validity="unknown",
                work=work,
                p50_ms=statistics.median(durations),
                memory=[before, after],
                events=events,
                path=probe,
                checks=checked,
                singletons=singletons,
            )
            result["items"].append(row)
            (dest / "partial.json").write_text(json.dumps(result, allow_nan=False))
            print(name, row["p50_ms"], probe, flush=True)
    finally:
        runtime.close()
    result.update(status="passed", elapsed_ns=clock() - launch)
    (dest / "start.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), *sys.argv[4:])
