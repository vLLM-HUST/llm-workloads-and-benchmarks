"""Freeze a finite UTC calendar before dispatch. Only registered actions are executable."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
import sys
import time

from ..bio import BENCHMARK_ROOT
from ..bio_acquire import require, sample
from ..bio_catalog import CORE, catalog, digest, fingerprint
from ..bio_measure_capture import REVISIONS, sources
from ..bio_measure_env import identity
from ..bio_measure_inputs import CELL
from ..bio_measure_preflight import preflight
from ..bio_registry import read_document as read
from ..bio_service.common import revision, save

NS = 10**9
HEX = re.compile("[a-f0-9]{64}")
FIELDS = {
    "tier",
    "owner",
    "start_ns",
    "interval_s",
    "slots",
    "grace_s",
    "fresh_s",
    "retain_days",
    "reserve_bytes",
    "timeout_s",
    "rotation",
}
HISTORY = "a16603d45f6d5ca737e247d2c40b5b286f056416e07fddde064b6fa276774527"


def checked_path(base, name):
    require(HEX.fullmatch(name), "Invalid plan pin")
    return base / "raw" / name


@contextmanager
def mutex(path, block=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("rb" if path.exists() else "ab") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB))
        yield


def action(name):
    fields = name.split(":")
    if name == "history":
        return dict(
            name=name,
            kind="history",
            device=False,
            items=["stage3"],
            estimate=3 * 1024**3,
        )
    require(
        len(fields) in (2, 3) and fields[1] in REVISIONS,
        "Expected a registered action and revision",
    )
    kind, arm = fields[:2]
    if kind == "text":
        from ..bio_extension.reference import NAME

        require(
            len(fields) == 3 and NAME.fullmatch(fields[2]),
            "Expected registered text profile",
        )
        items = ["lookup", "control"]
    elif kind == "matrix":
        require(
            len(fields) == 3 and re.fullmatch("[a-zA-Z0-9_-]+", fields[2]),
            "Expected a matrix group",
        )
        items = [fields[2]]
    else:
        require(
            kind in ("representative", "full") and len(fields) == 2,
            "Unknown measurement",
        )
        items = list(CORE[:3]) if kind == "representative" else [CELL]
    return dict(
        name=name,
        kind=kind,
        device=True,
        arm=arm,
        revision=REVISIONS[arm],
        items=items,
        estimate=(1024 if kind == "matrix" else 128) * 1024**2,
    )


def calendar(spec):
    require(
        set(spec) == FIELDS and spec["tier"] in ("periodic", "device", "candidate"),
        "Wrong schedule fields or tier",
    )
    require(
        isinstance(spec["owner"], str) and 0 < len(spec["owner"].strip()) <= 120,
        "Missing owner",
    )
    for key in FIELDS - {"owner", "rotation", "tier"}:
        require(type(spec[key]) is int and 0 < spec[key] < 2**63, "Invalid " + key)
    require(
        spec["slots"] <= 10000
        and spec["timeout_s"] <= 86400
        and spec["grace_s"] <= spec["interval_s"],
        "Invalid slot, timeout or grace",
    )
    rotation = spec["rotation"]
    require(
        isinstance(rotation, list) and 0 < len(rotation) <= spec["slots"],
        "Invalid rotation",
    )
    for row in rotation:
        require(
            isinstance(row, list)
            and row
            and all(isinstance(v, str) for v in row)
            and len(row) == len(set(row)),
            "Empty or duplicate group",
        )
        jobs = [action(n) for n in row]
        if spec["tier"] in ("device", "candidate"):
            require(any(j["device"] for j in jobs), "Fresh device work required")
        if spec["tier"] == "candidate":
            require(
                "full:B" in row and "full:A" in row,
                "Candidate needs a frozen overlap pair",
            )
    slots = []
    for i in range(spec["slots"]):
        due = spec["start_ns"] + i * spec["interval_s"] * NS
        require(due + spec["grace_s"] * NS < 2**63, "Calendar overflow")
        slots.append(
            dict(
                index=i,
                due_ns=due,
                deadline_ns=due + spec["grace_s"] * NS,
                jobs=[action(n) for n in rotation[i % len(rotation)]],
            )
        )
    return slots


def files(root):
    return {
        str(p.relative_to(root)): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.suffix in (".json", ".py", ".sh", ".so")
    }


def snapshot(work, slots):
    jobs = [j for slot in slots for j in slot["jobs"]]
    code = BENCHMARK_ROOT
    binding = dict(
        benchmark=revision(code),
        implementation=fingerprint(files(code / "src/vllm_hust_benchmark")),
        launcher=fingerprint(files(code / "scripts/bio_measure")),
        python=digest(Path(sys.executable).resolve()),
        host=identity(),
    )
    if any(j["device"] for j in jobs):
        require(
            str(Path(sys.executable).absolute()) == str(work / "device/bin/python"),
            "Use the checked device interpreter",
        )
        check = preflight("device", work)
        require(check["passed"], str(check["issues"]))
        dev = sample()["device"]
        require(binding["host"]["product_uuid"] and dev[1], "Missing physical identity")
        binding.update(
            device=dev,
            environment=check,
            revisions=REVISIONS,
            deployment=fingerprint(sources(work)),
            affinity=sorted(os.sched_getaffinity(0)),
        )
        matrices = {}
        for j in jobs:
            if j["kind"] == "matrix":
                src = work / j["arm"] / "scientist"
                group = j["items"][0]
                selected = {
                    name: (reg, suite, data) for name, reg, suite, data in catalog(src)
                }
                require(group in selected, "Unregistered matrix group")
                reg, suite, data = selected[group]
                require(data.is_dir(), "Missing matrix data")
                matrices[j["name"]] = dict(
                    matrix=digest(src / "docs/benchmark/regression_matrix.json"),
                    registry=digest(reg),
                    suite=digest(suite),
                    data=fingerprint(
                        {
                            str(p.relative_to(data)): digest(p)
                            for p in sorted(data.rglob("*"))
                            if p.is_file()
                        }
                    ),
                )
        binding["matrix"] = matrices
        for name in sorted(
            {j["name"].split(":")[2] for j in jobs if j["kind"] == "text"}
        ):
            from ..bio_extension.reference import binding as text_binding

            proof = text_binding(work / "text" / name)
            require(proof["name"] == name, "Text name mismatch")
            binding.setdefault("text", {})[name] = proof
    if any(j["kind"] == "history" for j in jobs):
        require(digest(work / "phase3.tar.zst") == HISTORY, "Archive digest mismatch")
        from ..bio_measure_preflight import PHASE3
        from ..bio_measure_env import inspect_files

        src = work / "A/scientist"
        require(
            revision(src) == REVISIONS["A"] and inspect_files(src, PHASE3)["passed"],
            "Unbound replay checkout or inputs",
        )
        binding.update(
            archive=HISTORY,
            archive_engine=REVISIONS["A"],
            tensor=digest(work / "tensor/bin/python"),
        )
    return binding


def register(queue, spec, workspace):
    slots = calendar(spec)
    workspace = workspace.resolve()
    binding = snapshot(workspace, slots)
    plan = dict(
        schema="bio.continuous.v1",
        spec=spec,
        slots=slots,
        binding=binding,
        workspace=str(workspace),
    )
    pin = fingerprint(plan)
    root = checked_path(queue, pin)
    with mutex(queue / "registry.lock", True):
        if root.exists():
            require(read(root / "plan.json") == plan, "Damaged existing calendar")
        else:
            root.mkdir(parents=True)
            save(root / "plan.json", plan)
            save(
                root / "registered.json",
                dict(plan=pin, registered_ns=time.time_ns(), process=os.getpid()),
            )
    return pin


def lookup(queue, pin):
    root = checked_path(queue, pin)
    plan = read(root / "plan.json")
    require(
        fingerprint(plan) == pin
        and plan["schema"] == "bio.continuous.v1"
        and plan["slots"] == calendar(plan["spec"]),
        "Calendar changed",
    )
    require(read(root / "registered.json")["plan"] == pin, "Unregistered schedule")
    return plan


def check_runtime(plan):
    require(
        snapshot(Path(plan["workspace"]), plan["slots"]) == plan["binding"],
        "Approved revision, deployment, input or environment drift",
    )


def approve(queue, pin, operator, reason, commit):
    plan = lookup(queue, pin)
    require(
        operator.strip() and reason.strip() and commit == plan["binding"]["benchmark"],
        "Review operator, reason and exact commit required",
    )
    check_runtime(plan)
    folder = queue / "approvals"
    folder.mkdir(mode=0o700, exist_ok=True)
    record = dict(
        plan=pin,
        commit=commit,
        operator=operator,
        reason=reason,
        approved_ns=time.time_ns(),
        binding=fingerprint(plan["binding"]),
    )
    save(folder / (pin + ".json"), record)
    return record


def approved(queue, pin, plan):
    path = queue / "approvals" / (pin + ".json")
    require(path.is_file() and not path.is_symlink(), "Plan not approved")
    proof = read(path)
    require(
        proof["plan"] == pin
        and proof["commit"] == plan["binding"]["benchmark"]
        and proof["binding"] == fingerprint(plan["binding"])
        and proof["operator"].strip()
        and proof["reason"].strip(),
        "Unapproved commit or plan",
    )
    return digest(path)
