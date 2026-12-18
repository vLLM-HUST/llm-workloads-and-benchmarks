"""Contract, provenance, and negative controls for candidate reports."""

import pytest

from vllm_hust_benchmark.bio_catalog import digest
from vllm_hust_benchmark.bio_service import regression, provenance, packet
from vllm_hust_benchmark.bio_service.common import save
from vllm_hust_benchmark.bio_service.release import decide


def example():
    spec = dict(required_cases=["a"], required_modes=["probe", "capacity", "stability"])
    reports = {
        t: dict(
            latest=dict(passed=True, tier=t, jobs=[]),
            spec=dict(
                jobs=[dict(mode=m, min_rate=1) for m in ["capacity", "stability"]]
            ),
        )
        for t in ["pr", "device", "periodic", "candidate"]
    }
    core = [
        dict(
            cases=[
                dict(
                    case="a",
                    role="target",
                    reference_parity="passed",
                    explicitly_invalid_all_phases=0,
                )
            ]
        )
    ]
    services = {
        m: dict(
            name=m,
            data=dict(
                mode=m, totals=dict(failed=0), starts=[dict(plugin_warning=False)]
            ),
        )
        for m in spec["required_modes"]
    }
    return (
        spec,
        reports,
        core,
        services,
        set(services),
        [dict(matrix=[dict(case="a", needs_review=False)])],
    )


def test_eligibility_is_separate_from_integrity():
    args = example()
    assert decide(*args)["status"] == "eligible"
    args[-1][0]["matrix"][0]["needs_review"] = True
    assert decide(*args)["status"] == "review"
    args[1]["candidate"]["latest"]["passed"] = False
    assert decide(*args)["status"] == "blocked"


@pytest.mark.parametrize(
    "issue",
    [
        "case",
        "service",
        "threshold",
        "pr",
        "quality",
        "reclassification",
        "calibration",
        "offline",
    ],
)
def test_block_incomplete_release(issue):
    args = example()
    if issue == "case":
        args[0]["required_cases"].append("b")
    if issue == "service":
        args[4].remove("capacity")
    if issue == "threshold":
        args[1]["candidate"]["spec"]["jobs"].pop()
    if issue == "pr":
        args[1].pop("pr")
    if issue == "quality":
        args[3]["probe"]["data"]["totals"]["failed"] = 1
    if issue == "reclassification":
        args[1]["device"]["negative_control"] = True
    if issue == "calibration":
        args[-1].clear()
    if issue == "offline":
        args[2][0]["cases"][0]["reference_parity"] = "failed"
    assert decide(*args)["status"] == "blocked"


def test_provenance_keeps_old_failures(tmp_path, monkeypatch):
    spec = dict(
        schema="bio.regression.v1",
        tier="pr",
        jobs=[dict(name="base", kind="cpu", reason="contract")],
    )
    monkeypatch.setattr(
        regression, "environment", lambda *args: dict(source=dict(benchmark="v1"))
    )
    states = iter(["failed", "passed"])

    def execute(folder, *args):
        save(folder / "sample.json", {})
        return next(states), {}

    monkeypatch.setattr(regression, "run_job", execute)
    root = tmp_path / "run"
    for i in range(3):
        regression.run(spec, root, tmp_path, 0, i > 0)
    key = digest(root / "latest.json")
    result = provenance.audit_run(root, key)
    assert [h["passed"] for h in result["history"]] == [False, True, True]
    assert result["history"][-1]["jobs"][0]["reused"]
    (root / "base/attempt-0001/artifacts/sample.json").write_text("changed")
    with pytest.raises(ValueError, match="Damaged"):
        provenance.audit_run(root, key)


def test_wrong_outer_digest(tmp_path):
    raw = tmp_path / "bad.tar.zst"
    raw.write_bytes(b"fake")
    with pytest.raises(ValueError, match="digest"):
        packet.rebuild(raw, "0" * 64, tmp_path / "output", False)
    assert not (tmp_path / "output").exists()


def test_no_input_escape(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    spec = dict(
        schema="bio.release.v1",
        scientist="f" * 40,
        runs={"../outside": dict(path=".", sha256="a" * 64)},
    )
    save(tmp_path / "plan.json", spec)
    with pytest.raises(ValueError, match="name"):
        packet.collect(tmp_path / "plan.json", root)


def test_tamper_rejected_before_render(tmp_path, monkeypatch):
    from contextlib import contextmanager

    @contextmanager
    def temp(*args):
        yield tmp_path / "extract"

    raw = tmp_path / "dummy"
    raw.write_bytes(b"trusted")
    monkeypatch.setattr(packet, "unpack", temp)
    folder = tmp_path / "extract"
    (folder / "inputs").mkdir(parents=True)
    (folder / "reports").mkdir()
    save(folder / "index.json", dict(inputs={"catalog.json": "a" * 64}, reports={}))
    save(folder / "inputs/catalog.json", dict())
    with pytest.raises(ValueError, match="Changed evidence"):
        packet.rebuild(raw, digest(raw), tmp_path / "result", False)
    assert not (tmp_path / "result").exists()
