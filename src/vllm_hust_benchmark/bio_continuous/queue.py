"""Occurrence locks, immutable group receipts, explicit retries and real waiting."""

from contextlib import nullcontext
import os
from pathlib import Path
import time
import uuid

from ..bio_acquire import require
from ..bio_catalog import digest
from ..bio_registry import read_document as read
from ..bio_service.common import save, seal
from .plan import approved, check_runtime, checked_path, lookup, mutex, NS
from .runner import capacity, guard, launch


def process():
    return dict(
        pid=os.getpid(),
        ppid=os.getppid(),
        boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        ticks=int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19]),
    )


def event(root, kind, **data):
    stamp = time.time_ns()
    row = dict(event=kind, utc_ns=stamp, actor=process(), **data)
    folder = root / "events"
    folder.mkdir(exist_ok=True)
    save(folder / f"{stamp}-{uuid.uuid4().hex}.json", row)
    return row


def slot_dir(root, index):
    return root / f"slot-{index:05d}"


def inspect(folder, ref, job, pin, index):
    require(folder.is_dir() and not folder.is_symlink(), "Missing or linked attempt")
    result = read(folder / "result.json")
    require(
        digest(folder / "result.json") == ref["digest"]
        and result["job"] == job
        and result["plan"] == pin
        and result["index"] == index
        and result["token"] == ref["token"],
        "Attempt identity changed",
    )
    require(result["evidence"] == seal(folder / "evidence"), "Evidence digest changed")
    expected = dict(
        plan=pin,
        index=index,
        job=job,
        token=ref["token"],
        queued_ns=result["queued_ns"],
        cleanup="not_acquired",
        status="blocked",
    )
    require(read(folder / "intent.json") == expected, "Intent content changed")
    if "intent" in result:
        require(
            digest(folder / "intent.json") == result["intent"], "Edited group intent"
        )
        cancel = folder / "evidence.cancel"
        require(
            result.get("interrupt") == (read(cancel) if cancel.exists() else None),
            "Edited cancellation",
        )
    return result


def history(root, pin, slot):
    index = slot["index"]
    path = slot_dir(root, index)
    events = [read(f) for f in sorted((root / "events").glob("*.json"))]
    events = [e for e in events if e.get("index") == index]
    completed = {e["run"]: e["digest"] for e in events if e["event"] == "finished"}
    groups = {e["ref"]["token"]: e["ref"] for e in events if e["event"] == "group"}
    require(
        len(completed) == sum(e["event"] == "finished" for e in events)
        and len(groups) == sum(e["event"] == "group" for e in events),
        "Duplicate journal event",
    )
    jobs = {j["name"]: j for j in slot["jobs"]}
    reused = {}
    receipts = []
    seen = set()
    runs = sorted(path.glob("run-*"))
    require(
        len(runs) == sum(e["event"] == "trigger" for e in events),
        "Run journal mismatch",
    )
    for i, run in enumerate(runs):
        require(
            run.name == f"run-{i:04d}" and not run.is_symlink(),
            "Non-contiguous attempts",
        )
        trigger = read(run / "trigger.json")
        require(
            trigger["plan"] == pin
            and trigger["index"] == index
            and trigger["run"] == i
            and any(e == trigger for e in events),
            "Detached trigger",
        )
        for start in sorted(run.glob("group-*")):
            token = start.name.removeprefix("group-")
            if token not in groups:
                intent = read(start / "intent.json")
                require(
                    intent["plan"] == pin
                    and intent["index"] == index
                    and intent["token"] == token
                    and intent["job"] in slot["jobs"],
                    "Detached interrupted group",
                )
                require(
                    not (start / "result.json").exists() and i not in completed,
                    "Unjournaled group",
                )
                continue
            ref = groups[token]
            require(
                ref["run"] == i and token not in seen and ref["name"] in jobs,
                "Invalid attempt reference",
            )
            seen.add(token)
            result = inspect(start, ref, jobs[ref["name"]], pin, index)
            require(ref["status"] == result["status"], "Wrong group status")
            if result["status"] == "passed":
                require(ref["name"] not in reused, "Duplicate successful group")
                reused[ref["name"]] = ref
        if i not in completed:
            require(not (run / "receipt.json").exists(), "Unjournaled slot receipt")
            receipts.append(None)
            continue
        require(digest(run / "receipt.json") == completed[i], "Slot receipt changed")
        receipt = read(run / "receipt.json")
        require(
            receipt["plan"] == pin
            and receipt["index"] == index
            and receipt["run"] == i
            and receipt["triggered_ns"] == trigger["utc_ns"]
            and receipt["release_evidence"] is False
            and [v["name"] for v in receipt["jobs"]] == list(jobs),
            "Wrong slot or scope",
        )
        for ref in receipt["jobs"]:
            require(
                ref["token"] in seen
                and groups[ref["token"]] == ref
                and (ref["run"] == i or ref["status"] == "passed"),
                "Unbound group result",
            )
        require(
            receipt["passed"] == all(r["status"] == "passed" for r in receipt["jobs"]),
            "Bad completion state",
        )
        receipts.append(receipt)
    require(
        seen == groups.keys()
        and len(completed) == sum(x is not None for x in receipts),
        "Missing journaled results",
    )
    require(
        sum(bool(r and r["passed"]) for r in receipts) <= 1, "Duplicate formal receipt"
    )
    return receipts, reused


def attempt(queue, pin, plan, slot, job, seq, run, approval):
    token = uuid.uuid4().hex
    name = job["name"]
    folder = run / ("group-" + token)
    work = folder / "evidence"
    work.mkdir(parents=True)
    record = dict(
        plan=pin,
        index=slot["index"],
        job=job,
        token=token,
        queued_ns=time.time_ns(),
        cleanup="not_acquired",
        status="blocked",
    )
    save(folder / "intent.json", record)
    try:
        capacity(work, job, plan["spec"]["reserve_bytes"])
        directory = guard(plan["binding"]) if job["device"] else None
        with mutex(directory / "lock") if directory else nullcontext():
            require(approved(queue, pin, plan) == approval, "Authorization changed")
            if directory:
                require(
                    not (directory / "pending.json").exists()
                    and not (directory / "active.json").exists(),
                    "Unresolved device cleanup",
                )
            check_runtime(plan)
            record.update(started_ns=time.time_ns(), status="failed")
            require(
                not (folder / "evidence.cancel").exists(),
                "Operator interruption before launch",
            )
            result = launch(plan, job, work, token, record, directory)
            check_runtime(plan)
            require(
                approved(queue, pin, plan) == approval,
                "Authorization changed during execution",
            )
            require(
                not (folder / "evidence.cancel").exists(),
                "Operator interruption during validation",
            )
            record.update(status="passed", details=result)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    record.update(ended_ns=time.time_ns(), evidence=seal(work))
    if (folder / "evidence.cancel").exists():
        record["interrupt"] = read(folder / "evidence.cancel")
    record["intent"] = digest(folder / "intent.json")
    save(folder / "result.json", record)
    ref = dict(
        name=name,
        run=seq,
        token=token,
        status=record["status"],
        digest=digest(folder / "result.json"),
    )
    event(checked_path(queue, pin), "group", index=slot["index"], ref=ref)
    print(
        time.strftime("%FT%TZ", time.gmtime()),
        slot["index"],
        name,
        record["status"],
        record.get("error", ""),
        flush=True,
    )
    return ref


def dispatch(queue, pin, index, resume=False, origin="manual"):
    root = checked_path(queue, pin)
    plan = lookup(queue, pin)
    require(type(index) is int and 0 <= index < len(plan["slots"]), "Unknown slot")
    slot = plan["slots"][index]
    path = slot_dir(root, index)
    now = time.time_ns()
    require(now >= slot["due_ns"], "Not due")
    with mutex(path / "slot.lock"):
        try:
            approval = approved(queue, pin, plan)
            receipts, accepted = history(root, pin, slot)
        except Exception as exc:
            event(root, "refused", index=index, error=str(exc))
            raise
        missed = (path / "missed.json").is_file()
        if (receipts and (not resume or (receipts[-1] and receipts[-1]["passed"]))) or (
            missed and not resume
        ):
            return event(root, "duplicate", index=index, passed=False)
        if not receipts and not missed and now > slot["deadline_ns"]:
            marker = event(root, "missed", index=index, passed=False)
            save(path / "missed.json", marker)
            if not resume:
                return marker
        require(
            not resume or receipts or missed or now > slot["deadline_ns"],
            "No previous attempt to resume",
        )
        # A changed source must never cause reuse, even if every group completed
        # before an interrupted controller published its final receipt.
        if accepted:
            try:
                check_runtime(plan)
            except Exception as exc:
                event(root, "refused", index=index, error=str(exc))
                raise
        seq = len(receipts)
        run = path / f"run-{seq:04d}"
        run.mkdir()
        trigger = event(
            root,
            "trigger",
            index=index,
            run=seq,
            plan=pin,
            approval=approval,
            origin=origin,
            resume=resume,
            due_ns=slot["due_ns"],
        )
        save(run / "trigger.json", trigger)
        refs = []
        for job in slot["jobs"]:
            old = accepted.get(job["name"])
            ref = old or attempt(queue, pin, plan, slot, job, seq, run, approval)
            refs.append(ref)
        receipt = dict(
            schema="bio.continuous.receipt.v1",
            plan=pin,
            index=index,
            run=seq,
            tier=plan["spec"]["tier"],
            jobs=refs,
            triggered_ns=trigger["utc_ns"],
            ended_ns=time.time_ns(),
            passed=all(x["status"] == "passed" for x in refs),
            release_evidence=False,
        )
        save(run / "receipt.json", receipt)
        event(
            root, "finished", index=index, run=seq, digest=digest(run / "receipt.json")
        )
        return receipt


def tick(queue, pin, index, resume=False, origin="manual"):
    try:
        return dispatch(queue, pin, index, resume, origin)
    except BlockingIOError:
        return event(checked_path(queue, pin), "duplicate", index=index, passed=False)


def watch(queue, pin):
    plan = lookup(queue, pin)
    root = checked_path(queue, pin)
    approved(queue, pin, plan)
    event(root, "scheduler_started", plan=pin)
    states = []
    for slot in plan["slots"]:
        while (remaining := slot["due_ns"] - time.time_ns()) > 0:
            time.sleep(min(5, remaining / NS))
        result = tick(queue, pin, slot["index"], origin="scheduler")
        states.append(result.get("passed", False))
    event(root, "scheduler_finished", plan=pin)
    return dict(passed=all(states), slots=states)
