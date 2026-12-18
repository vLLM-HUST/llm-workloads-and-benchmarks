from copy import deepcopy
import pytest
from vllm_hust_benchmark import studio_pipeline_trace as trace


def sample():
    ref = dict(keys=["1"], payloads=["x"])
    plan = [dict(index=i, units=[ref]) for i in range(4)]
    unit = dict(ref, stage0=[1, 4], stage1=[6, 8], transfer=dict(span=[4, 6], bytes=32))
    pulses = [dict(index=0, status="ok", submitted_ns=1, units=[unit])]
    pulses.extend(
        dict(index=i, status="failed", submitted_ns=None, units=None)
        for i in range(1, 4)
    )
    return dict(run_sha256="a" * 64, environment_sha256="b" * 64, pulses=pulses), plan


def test_adjacent_boundaries_and_missing_transfer():
    arm, plan = sample()
    trace.validate_arm(arm, plan)
    arm["pulses"][0]["units"][0]["transfer"] = None
    trace.validate_arm(arm, plan)
    other = deepcopy(arm["pulses"][0])
    other["index"] = 1
    arm["pulses"][1] = other
    with pytest.raises(ValueError):
        trace.validate_arm(arm, plan)


@pytest.mark.parametrize(
    "bad",
    [
        dict(stage0=[True, 4]),
        dict(stage1=[4, 3]),
        dict(keys=["2"]),
        dict(transfer=dict(span=[3, 5], bytes=1)),
        dict(payloads=["y"]),
        dict(text="forbidden"),
    ],
)
def test_bad_unit(bad):
    arm, plan = sample()
    arm["pulses"][0]["units"][0].update(bad)
    with pytest.raises(ValueError):
        trace.validate_arm(arm, plan)
