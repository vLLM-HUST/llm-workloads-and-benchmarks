from pathlib import Path
import runpy
import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_studio_mmlu_load.py")
)


def test_systematic_rotation_period():
    a = api["phases"]([1, 0, -1, 0, 1, 0], 2)
    assert a["period"] == 3 and a["inclusions"] == 1
    assert a["histogram"] == {1: 2, -1: 1}
    b = api["phases"]([1, -1, 0, 1, 0], 2)
    assert b["period"] == 5 and b["inclusions"] == 2
    with pytest.raises(ValueError):
        api["phases"]([1, 0], 3)


def test_service_contract_requires_full_coverage():
    r = dict(
        num_prompts=200,
        completed=200,
        failed=0,
        total_output_tokens=51200,
        total_input_tokens=280000,
        duration=100,
        output_throughput=512,
        mean_ttft_ms=1000,
        mean_tpot_ms=20,
    )
    assert api["service"](r)["after_first_s"] == 5.1
    for k, v in (
        ("failed", 1),
        ("completed", 199),
        ("total_output_tokens", 51199),
        ("duration", 110),
    ):
        with pytest.raises(ValueError):
            api["service"](dict(r, **{k: v}))
