from copy import deepcopy
import pytest
from vllm_hust_benchmark.studio_revisit_grid import CELLS, check_contrasts, check_clock


def material():
    result = {}
    for name in CELLS:
        rows = []
        for i, t in enumerate(
            [
                0,
                500 if name.startswith("short") else 1000,
                100 if name.endswith("heavy") else 1100,
                1200,
            ]
        ):
            rows.append(
                dict(
                    id=f"mix-{i + 1:06}",
                    source="s",
                    max_tokens=10,
                    arrival_ms=t,
                    prompt_token_ids=[max(1, i)] * 16 + [i],
                )
            )
        result[name] = sorted(rows, key=lambda r: r["arrival_ms"])
    return result


def test_four_way_identity_and_times():
    original = material()
    report = check_contrasts(original, 16)
    assert report["requests"] == 4
    assert report["cells"]["short_light"]["requests"] == 0
    assert report["cells"]["long_heavy"]["input_tokens"] == 17
    for patch in (
        dict(arrival_ms=101),
        dict(prompt_token_ids=[3] * 16 + [8]),
        dict(max_tokens=12),
        dict(source="s2"),
        dict(id="other"),
    ):
        changed = deepcopy(original)
        changed["long_heavy"][1].update(patch)
        with pytest.raises(ValueError):
            check_contrasts(changed, 16)


def test_explicit_clock_rejects_drift_and_label_substitution():
    rows = material()["short_heavy"]
    rows[1]["arrival_ms"] = 250
    rows[-1]["arrival_ms"] = 1500
    clock = dict(cell="short_heavy", short_ms=500, long_ms=1000, light=0, heavy=1)
    spec = dict(mix=dict(sharing=dict(tokens=16, pairs=1), revisit=clock))
    receipt = dict(
        plan=dict(timing="revisit_grid", rate_rps=None), sharing=dict(revisit=clock)
    )
    args = spec, [(i, "s") for i in range(4)], receipt
    assert check_clock(rows, *args)["inside"] == 1
    for t in (249, 251):
        rows[1]["arrival_ms"] = t
        with pytest.raises(ValueError):
            check_clock(rows, *args)
    rows[1]["arrival_ms"] = 250
    clock["cell"] = "long_heavy"
    with pytest.raises(ValueError):
        check_clock(rows, *args)
