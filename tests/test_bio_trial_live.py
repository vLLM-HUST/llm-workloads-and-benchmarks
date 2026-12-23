"""Exercise the persistent controller using synthetic starts and actual temporary files."""

import json
import hashlib
import sys
from pathlib import Path
import pytest
from vllm_hust_benchmark import bio_trial_live as live
from vllm_hust_benchmark.bio_catalog import fingerprint
from vllm_hust_benchmark.bio_acquire import save
from vllm_hust_benchmark.bio_trial import schedule


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    root = tmp_path
    spec = dict(
        purpose="preview",
        pairs=4,
        metric="p50_ms",
        gain=0.05,
        regression=0.05,
        seed=7,
        primary="test/main",
        base="a" * 40,
        head="b" * 40,
    )
    items = [
        dict(
            id="test/" + role,
            case_sha256=fingerprint(role),
            role=classification,
            protected=role != "main",
        )
        for role, classification in (("main", "primary"), ("ctrl", "control"))
    ]
    plan = dict(
        schema="bio.trial.v2",
        spec=spec,
        orders=schedule(spec),
        changes={},
        selection=dict(
            items=items,
            suites={
                "test": {"protocol": dict(warmup_repetitions=1, steady_repetitions=2)}
            },
        ),
    )
    save(root / "plan.json", plan)
    trees = {k: str(root / k) for k in "AB"}
    for tree in trees.values():
        (Path(tree) / "scientist").mkdir(parents=True)
    record = root / "input"
    record.write_bytes(b"fixture")
    config = dict(
        schema="bio.trial.collection.v2",
        roots=trees,
        plan_sha256=fingerprint(plan),
        policy=dict(
            aa_pairs=4, retries=1, sd_factor=1.5, log_sd_floor=0.02, order_limit=0.05
        ),
        timeout=30,
        inputs={r["id"]: fingerprint(r) for r in items},
        packed=["test/main"],
        command=["fixture"],
        pins={str(record): live.digest(record)},
        sources={},
    )
    save(root / "protocol.json", config)
    objects = root / "objects"
    objects.mkdir()
    key = hashlib.sha256(b"raw").hexdigest()
    (objects / key).write_bytes(b"raw")
    state = {"calls": [], "interrupt": [], "fail": []}

    def start(cmd, dest, timeout):
        _, arm, _, _, _, start_id = cmd
        state["calls"].append(start_id)
        index = len(state["calls"])
        (dest / "log").write_text("fixture")
        if index in state["interrupt"]:
            raise KeyboardInterrupt()
        if index in state["fail"]:
            raise ValueError("Candidate failed")
        for name in ["device.log", "overlay.json"]:
            (dest / name).write_text("{}")
        rows = []
        for j, item in enumerate(items):
            packed = arm == "B" and j == 0
            duration = 900000 if packed else 1000000
            begin = 20000000 * j + 1
            mem = {"pid": index, "pid_start_ticks": 1000 + index}
            events = []
            for phase in ("first", "warmup", "steady", "steady"):
                events.append(
                    dict(phase=phase, begin=begin, end=begin + duration, output=key)
                )
                begin += duration + 2
            rows.append(
                dict(
                    id=item["id"],
                    case_sha256=item["case_sha256"],
                    input_sha256=fingerprint(item),
                    reference="passed",
                    validity="unknown",
                    work={"jobs": 1},
                    p50_ms=duration / 1e6,
                    memory=[mem, mem],
                    events=events,
                    path={"packed": packed},
                    checks={key: [{"passed": True}]},
                    singletons=[key],
                    timing_scope="test",
                )
            )
        save(
            dest / "start.json",
            dict(
                arm=arm,
                status="passed",
                revision=spec["base" if arm == "A" else "head"],
                items=rows,
                start_id=start_id,
                plan_sha256=fingerprint(plan),
            ),
        )

    monkeypatch.setattr(live, "launch", start)
    return root, fingerprint(config), state


def test_real_process_launch(tmp_path):
    live.launch([sys.executable, "-c", "print('complete')"], tmp_path, 10)
    assert (tmp_path / "log").read_text().strip() == "complete"
    (tmp_path / "err").mkdir()
    with pytest.raises(ValueError, match="exited"):
        live.launch([sys.executable, "-c", "raise SystemExit(8)"], tmp_path / "err", 10)


def test_full_restart_and_rebuild(campaign):
    root, pin, state = campaign
    state["interrupt"] = [12]
    with pytest.raises(KeyboardInterrupt):
        live.execute(root, pin)
    base = root / "formal/pair-000"
    incomplete = json.loads((base / "attempt-00/terminal.json").read_text())
    assert (
        incomplete["status"] == "operator_interrupt" and len(incomplete["starts"]) == 1
    )
    result = live.execute(root, pin)
    assert len(state["calls"]) == 20
    assert set(state["calls"][10:12]).isdisjoint(state["calls"][12:])
    formal = json.loads((root / "formal.json").read_text())
    assert formal["pairs"][0]["attempt"] == "attempt-01"
    assert all(h not in json.dumps(formal) for h in state["calls"][:12])
    assert formal["statistics"]["results"][0]["improvement"] == pytest.approx(0.1)
    assert formal["statistics"]["calibration"]["pairs"] == 4
    assert not formal["statistics"]["recommend"]
    assert live.execute(root, pin, False) == result
    assert live.execute(root, pin) == result and len(state["calls"]) == 20


def test_permanent_failure(campaign):
    root, pin, state = campaign
    state["fail"] = [9]
    with pytest.raises(ValueError, match="Candidate failed"):
        live.execute(root, pin)
    with pytest.raises(ValueError, match="cannot be excluded"):
        live.execute(root, pin)
    assert len(state["calls"]) == 9 and not (root / "formal").exists()


def test_retry_cap(campaign):
    root, pin, state = campaign
    state["interrupt"] = [1, 2]
    for _ in state["interrupt"]:
        with pytest.raises(KeyboardInterrupt):
            live.execute(root, pin)
    with pytest.raises(ValueError, match="retries exhausted"):
        live.execute(root, pin)
    assert len(state["calls"]) == 2


@pytest.mark.parametrize(
    "path",
    [
        "protocol.json",
        "plan.json",
        "input",
        "aa/pair-000/attempt-00/A/log",
        "aa.json",
        "objects",
    ],
)
def test_changed_evidence(campaign, path):
    root, pin, state = campaign
    live.execute(root, pin, through="aa")
    target = root / path
    if path == "objects":
        target = next(target.iterdir())
    target.write_text("{}")
    with pytest.raises((ValueError, KeyError)):
        live.execute(root, pin)
    assert len(state["calls"]) == 8


def test_noise_and_insufficient_calibration(campaign):
    root, pin, state = campaign
    live.execute(root, pin, through="aa")
    pairs = live.read(root / "aa.json")["pairs"]
    plan = live.read(root / "plan.json")
    policy = live.read(root / "protocol.json")["policy"]
    with pytest.raises(ValueError, match="Incomplete"):
        live.calibrate(plan, policy, pairs[:-1])
    with pytest.raises(ValueError, match="Insufficient"):
        live.calibrate(plan, policy | {"aa_pairs": 2}, pairs[:2])
    pairs[0]["arms"]["B"]["items"][0]["p50_ms"] = 2
    assert not live.calibrate(plan, policy, pairs)["budget_sufficient"]


def test_signal_while_controller_waits(tmp_path):
    """Only signal a new isolated test process. No accelerator or shared inputs."""
    import subprocess
    import os

    source = """
from pathlib import Path
import os
import sys
from vllm_hust_benchmark.bio_trial_live import launch
# A child informs just its own parent controller of an interruption.
fake = "import os,signal,time;print('began',flush=True);os.kill(os.getppid(),signal.SIGINT);time.sleep(40)"
try:
    launch([sys.executable, '-c',fake],Path(sys.argv[1]),15)
except KeyboardInterrupt:
    print("interrupted")
"""
    proc = subprocess.run(
        [sys.executable, "-c", source, str(tmp_path)],
        timeout=25,
        text=True,
        capture_output=True,
        start_new_session=True,
        env={**os.environ, "PYTHONPATH": str(Path(live.__file__).resolve().parents[1])},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "interrupted"
    assert "began" in (tmp_path / "log").read_text()


@pytest.mark.parametrize(
    "change",
    ["output", "clock", "duration", "probe", "reference", "worker", "calibration"],
)
def test_start_corruption(campaign, change):
    root, pin, state = campaign
    live.execute(root, pin, through="aa")
    plan = live.read(root / "plan.json")
    record = live.read(root / "aa/pair-000/attempt-00/A/start.json")
    row = record["items"][0]
    if change == "output":
        row["events"][0]["output"] = "0" * 64
    elif change == "clock":
        row["events"][1]["begin"] = 1
    elif change == "duration":
        row["p50_ms"] = 999
    elif change == "probe":
        row["events"].pop()
    elif change == "reference":
        row["reference"] = "failed"
    elif change == "worker":
        row["memory"][0]["pid"] = -1
    elif change == "calibration":
        record["revision"] = "b" * 40
    with pytest.raises(ValueError):
        live.check_start(record, plan, "A", record["start_id"], root / "objects")
