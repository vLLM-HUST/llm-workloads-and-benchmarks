"""Adapters to existing CPU, device and archive regression entry points."""

import os
import subprocess
import sys
from xml.etree import ElementTree
from ..bio import BENCHMARK_ROOT
from ..bio_acquire import require
from .common import load, save
from .policy import resolve, assess, trend
from .audit import verify


def invoke(directory, *command, timeout):
    with (directory / "command.log").open("xb") as log:
        subprocess.run(
            [sys.executable, *command],
            cwd=BENCHMARK_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=timeout,
            env=dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE="1",
                PYTEST_ADDOPTS="-p no:cacheprovider",
            ),
        )


def run_job(folder, job, base, rotation):
    kind = job["kind"]
    if kind == "cpu":
        from jsonschema import Draft202012Validator

        data = BENCHMARK_ROOT / "src/vllm_hust_benchmark/data"
        schemas = sorted(data.glob("bio*.schema.json"))
        audits = sorted((BENCHMARK_ROOT / "scripts").glob("audit_bio*.py"))
        require(schemas and audits, "PR requires tracked schema and audit scripts")
        for schema in schemas:
            Draft202012Validator.check_schema(load(schema))
        for script in audits:
            compile(script.read_bytes(), str(script), "exec")
        files = sorted((BENCHMARK_ROOT / "tests").glob("test_bio*.py"))
        require(files, "PR requires a source checkout")
        invoke(
            folder,
            "-m",
            "pytest",
            "-q",
            *map(str, files),
            "--junitxml",
            str(folder / "tests.xml"),
            timeout=900,
        )
        cases = ElementTree.parse(folder / "tests.xml").findall(".//testcase")
        require(
            cases
            and not any(
                t.find("skipped") is not None
                or t.find("failure") is not None
                or t.find("error") is not None
                for t in cases
            ),
            "Incomplete CPU tests",
        )
        return "passed", dict(
            tests=len(cases),
            files=[p.name for p in files],
            schemas=[p.name for p in schemas],
            audits=[p.name for p in audits],
        )
    if kind == "archive":
        from ..bio_analysis.delivery import verify as replay
        from ..bio import configure_scientist
        from pathlib import Path

        root = configure_scientist(Path(os.environ["BENCHMARK_SCIENTIST_ROOT"]))
        receipt = replay(resolve(base, job["input"]), root=root, expected=job["sha256"])
        require(receipt["passed"] and receipt["numeric_replay"], "Invalid archive")
        return "passed", receipt
    if kind == "core":
        from ..bio_analysis.campaign import derive

        group = job["groups"][rotation % len(job["groups"])]
        path = folder / "core"
        invoke(
            folder,
            "-m",
            "vllm_hust_benchmark.bio",
            "run",
            "--suite",
            job.get("suite", "analytics"),
            "--group",
            group,
            "--telemetry",
            "--output",
            str(path),
            timeout=7200,
        )
        report = derive(path)
        save(folder / "costs.json", report)
        return "passed", dict(
            group=group,
            suite=job.get("suite", "analytics"),
            counts=report["counts"],
            benchmark=report["benchmark"],
            scientist=report["scientist"],
        )
    if kind == "measure":
        from .run import execute
        from .load import capacity_plan
        from .stability import run

        path = folder / "service"
        model = resolve(base, job["model"])
        fixture = load(resolve(base, job["fixture"]))
        mode = job["mode"]
        limit = job.get("limit", 8)
        if mode == "stability":
            opts = dict(job["settings"])
            run(path, model, fixture, limit, slo=opts.pop("slo_ms"), **opts)
        else:
            params = capacity_plan(**job["settings"]) if mode == "capacity" else None
            execute(path, mode, model, fixture, job.get("cpus"), limit, params)
    else:
        path = resolve(base, job["input"])
    receipt = verify(path, job.get("sha256"))
    status, details = assess(job, load(path / "report.json"))
    if "baseline" in job:
        ref = job["baseline"]
        other = resolve(base, ref["input"])
        verify(other, ref["sha256"])
        details["trend"] = trend(other, path)
        if status == "passed" and not details["trend"]["comparable"]:
            status = "insufficient"
    return status, details | {"seal": receipt["seal"]}
