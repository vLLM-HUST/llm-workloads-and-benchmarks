"""Measure registered native calls in a new process, retaining every output."""

import json
from pathlib import Path
from time import perf_counter_ns as clock

from .bio_acquire import require, save
from .bio_catalog import digest
from .bio_affinity import watch_worker
from .bio_design import schedule
from .bio_registry import read_document


def reject(runtime, registry, suite, cases, family, index, identities):
    """Distinguish the public context guard from the adapter batch-size guard."""
    options = suite["engine_options"]
    if index == 0:
        context = options["max_model_len"]
        require(runtime.runtime.limit == context, "Runtime context changed")
        if family == "esm":
            key = family + "_n1022"
            tokens = identities[key]["token_ids"][0]
            require(len(tokens) == context, "Expected a full context")

            def call():
                runtime.runtime.encode(
                    [tokens[:-1] + [tokens[-2], tokens[-1]]], residue_only=True
                )
        else:
            key = family + "_n1015"
            tokens = identities[key]["token_ids"][0]
            settings = cases[key]["options"]
            require(
                len(tokens) + settings["max_new_tokens"] == context,
                "Wrong generation boundary",
            )

            def call():
                runtime.runtime.generate([tokens + [tokens[-1]]], **settings)

        probe = {
            "kind": "context",
            "layer": "public_api",
            "limit": context,
            "attempted": context + 1,
        }
    else:
        key = family + "_equal4"
        case = cases[key]
        binding = registry.bind(case["profile_id"], case["task_id"])
        require(
            len(case["sequences"]) == options["max_num_seqs"] == 4,
            "Expected a full batch",
        )

        def call():
            binding.component("input").validate(
                binding,
                case | {"sequences": case["sequences"] + case["sequences"][:1]},
                options,
            )

        probe = {"kind": "batch", "layer": "input_adapter", "limit": 4, "attempted": 5}
    start = clock()
    try:
        call()
    except ValueError as exc:
        return probe | dict(
            error=str(exc), started_ns=start, finished_ns=clock(), status="rejected"
        )
    raise ValueError(f"Expected rejection: {probe}")


def capture(plan, folder, step, suite, cases, registry):
    from experiments.benchmark.representative.native import (
        create_runtime,
        invoke,
        work_counts,
    )
    from experiments.benchmark.representative.suite import prepare
    from experiments.benchmark.native_trial import store_output
    from safetensors.torch import save_file
    from datetime import datetime, timezone

    assets, upstream = (Path(plan["settings"][k]) for k in ("assets", "upstream"))
    mode = plan["mode"]
    (profile,) = {v["profile_id"] for v in cases}
    catalog = {c["id"]: c for c in cases}
    identities = {}
    timing = {}
    for name in step["targets"]:
        start = clock()
        identities[name] = prepare(catalog[name], assets, upstream, registry)
        timing[name] = [start, clock()]
    native = dict(
        profile_id=profile,
        registry=registry.identity(),
        inputs=identities,
        launch=step,
        prepared_ns=timing,
        diagnostics={},
        rejections=[],
        closed=False,
        passed=False,
        started_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    tensors = {}
    runtime = None
    folder.mkdir()
    save(folder / "native.json", native)
    t0 = clock()
    try:
        runtime = create_runtime(profile, assets, suite["engine_options"], registry)
        native["engine_ns"] = [t0, clock()]
        native["worker_initial"] = runtime.observe(reset=True)
        with (
            watch_worker(folder, native["worker_initial"], "affinity" in plan),
            (folder / "requests.jsonl").open("x") as stream,
        ):
            for i, (name, phase, level, rep) in enumerate(schedule(mode, step)):
                case = catalog[name]
                identity = identities[name]
                rid = f"{profile}/{step['index']}/{name}/{phase}/{level}/{rep}"
                if phase == "recovery":
                    probe = reject(
                        runtime,
                        registry,
                        suite,
                        catalog,
                        step["family"],
                        rep,
                        identities,
                    )
                    native["rejections"].append(probe | {"recovery_id": rid})
                window = clock()
                before = (
                    runtime.observe(reset=True) if level == "full" or rep == 0 else None
                )
                start = clock()
                value = invoke(runtime, case, identity, registry)
                end = clock()
                after = runtime.observe() if level == "full" or rep == 9 else None
                work = work_counts(case, identity, value, registry)
                output = store_output(value, rid, tensors)
                row = dict(
                    request_id=rid,
                    case_id=name,
                    phase=phase,
                    mode=level,
                    repetition=rep,
                    started_ns=start,
                    finished_ns=end,
                    window_ns=window,
                    memory_before=before,
                    memory_after=after,
                    output=output,
                    work=work,
                    status="passed",
                    captured_ns=clock(),
                )
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
        native.update(worker_final=runtime.observe(), requests=i + 1, passed=True)
    finally:
        try:
            if runtime is not None:
                runtime.close()
                native["closed"] = True
        finally:
            save_file(tensors, str(folder / "outputs.safetensors"))
            native["tensors_sha256"] = digest(folder / "outputs.safetensors")
            save(folder / "native.json", native)


def worker(root, index):
    from .bio import configure_scientist

    plan = read_document(root / "plan.json")
    configure_scientist(plan["scientist"])
    from experiments.benchmark.representative.suite import load_registry, validate_suite

    step = plan["launches"][index]
    family = step["family"]
    job = plan["jobs"][family]
    registry = load_registry(Path(job["registry"]))
    suite, cases = validate_suite(
        root / (family + ".json"), Path(job["data"]), registry
    )
    require(
        suite == job["suite"]
        and registry.identity() == plan["verified"][family]["registry"],
        "Inputs changed",
    )
    folder = root / f"launch-{index:02d}"
    capture(plan, folder, step, suite, cases, registry)


if __name__ == "__main__":
    import sys

    worker(Path(sys.argv[1]), int(sys.argv[2]))
