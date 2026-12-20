"""Inspect one isolated installation. This file runs under the arm's interpreter."""

import importlib.metadata
import importlib.util
import json
import os
import site
import subprocess
import sys
from pathlib import Path

from experiments.benchmark.audit import check_assets, runtime_environment
from experiments.benchmark.contracts import ROOT
from experiments.benchmark.representative.suite import load_registry, validate_suite

from vllm_hust_benchmark.bio import BENCHMARK_ROOT, source_snapshot
from vllm_hust_benchmark.bio_catalog import digest, select


def clean(repo):
    if subprocess.check_output(["git", "-C", repo, "status", "--porcelain"]):
        raise ValueError(f"Dirty project checkout: {repo}")


def inspect(out, starts):
    arm = Path(os.environ["ARM"])
    env = Path(os.environ["VIRTUAL_ENV"])
    if (
        ROOT != arm / "scientist"
        or BENCHMARK_ROOT != arm / "benchmark"
        or Path(sys.prefix) != env
        or sys.prefix == sys.base_prefix
        or site.ENABLE_USER_SITE
    ):
        raise ValueError("Unexpected source or virtual environment")
    clean(ROOT)
    clean(BENCHMARK_ROOT)
    clean(arm / "plugin")
    origins = {}
    for module, expected in {
        "vllm": arm / "core",
        "vllm_ascend": arm / "plugin",
        "vllm_hust_benchmark": BENCHMARK_ROOT,
        "experiments.benchmark.contracts": ROOT,
        **dict.fromkeys(
            ("torch", "torch_npu", "triton", "transformers", "safetensors", "numpy"),
            env,
        ),
    }.items():
        origin = Path(importlib.util.find_spec(module).origin).resolve()
        if not origin.is_relative_to(expected):
            raise ValueError(f"Unexpected import of {module} from {origin}")
        origins[module] = str(origin)
    (job,) = select(ROOT, suite="core")
    suite = job["suite"]
    suite["protocol"]["independent_starts"] = starts
    (out / "suite.json").write_text(json.dumps(suite, indent=2, allow_nan=False) + "\n")
    registry = load_registry(Path(job["registry"]))
    _, cases = validate_suite(out / "suite.json", Path(job["data"]), registry)
    profiles = sorted(suite["coverage"])
    assets = check_assets(
        ROOT / ".local/models",
        ROOT / ".local/upstream",
        registry.asset_definitions(profiles),
    )
    runtime = runtime_environment()
    if not runtime["passed"] or not assets["passed"]:
        raise ValueError(
            f"Unqualified runtime or assets: {runtime['errors']}, {assets['passed']}"
        )
    source = source_snapshot(ROOT, registry)
    receipt = {
        "assets": assets,
        "runtime": runtime,
        "source": source,
        "job": job,
        "cases": cases,
        "packages": sorted(
            (d.name, d.version) for d in importlib.metadata.distributions()
        ),
        "origins": origins,
        "python_sha256": digest(sys.executable),
        "overlay": runtime["installed_overlay"],
        "settings": {
            k: os.environ.get(k)
            for k in (
                "PYTHONHASHSEED",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VLLM_WORKER_MULTIPROC_METHOD",
                "TORCH_DEVICE_BACKEND_AUTOLOAD",
                "VLLM_PLUGINS",
                "ASCEND_RT_VISIBLE_DEVICES",
            )
        },
    }
    (out / "identity.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    inspect(Path(sys.argv[1]), int(sys.argv[2]))
