from itertools import permutations
import pytest
from vllm_hust_benchmark import studio_project_fit as fit


@pytest.mark.parametrize("cap", [None, 24, 23, 25, 50])
def test_compare_with_unordered_permutations(cap):
    target = [68, 57, 100]
    pool = [32, 78, 92, 106, 120]
    costs = []
    for assignment in permutations(pool, len(target)):
        errors = [abs(a - b) for a, b in zip(target, assignment)]
        if cap is None or max(errors) <= cap:
            costs.append(sum(errors))
    if not costs:
        with pytest.raises(ValueError):
            fit.optimum(target, pool, cap)
    else:
        cost, choice = fit.optimum(target, pool, cap)
        assert cost == min(costs) and len(set(choice.values())) == 3


def test_approval(tmp_path):
    row = dict(arrival_ms=1, input_tokens=1)
    for rows, auth in [
        ([row], False),
        ([row], True),
        ([dict(row, prompt="x")], True),
        ([row] * 17, True),
    ]:
        with pytest.raises(ValueError):
            fit.verify(rows, "test", None, "bad", tmp_path, tmp_path, auth)


@pytest.mark.parametrize("cap", [None, 0, 1, 2, 6])
def test_suffix_optimization_matches_enumeration(cap):
    from itertools import product

    entries = [[n] for n in (6, 3, 3, 1, 9)]
    order = [3, 1, 2, 0, 4]
    pool = [entries[i][0] for i in order]
    for target in product([1, 2, 3, 4, 7], repeat=3):
        try:
            cost, path = fit.optimum(target, pool, cap)
        except ValueError:
            with pytest.raises(ValueError):
                fit.full_optimum(target, entries, cap)
        else:
            assert fit.full_optimum(target, entries, cap) == (
                cost,
                {k: order[j] for k, j in path.items()},
            )


@pytest.mark.parametrize("step", [256, 512, 4096])
def test_side_preservation(step):
    entries = [[n] for n in (20, 255, 256, 299, 502, 515)]
    for target in ([255, 256, 257], [260, 510, 500], [100, 100, 513]):
        for cap in (None, 0, 40, 1000):
            try:
                result = fit.optimum(target, [r[0] for r in entries], cap, step)
            except ValueError:
                with pytest.raises(ValueError):
                    fit.full_optimum(target, entries, cap, step)
            else:
                assert result == fit.full_optimum(target, entries, cap, step)
                assert all(
                    (target[i] > step) == (entries[j][0] > step)
                    for i, j in result[1].items()
                )


def test_client_pair_overlap_requires_strict_intersection(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_fit_pairs import count

    result = count([(0, 2, 513), (1, 4, 512), (2, 4, 512), (0.5, 3, 100)], 512)
    assert result == dict(
        long=1, short=3, near=1, overlap=2, already_open=2, overlap_not_near=1
    )
    with pytest.raises(ValueError):
        count([(0, 1, 513)], 512)
