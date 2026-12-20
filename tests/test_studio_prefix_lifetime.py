from pathlib import Path
import runpy
import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_studio_prefix_lifetime.py")
)


def test_phases():
    rows = [[1] * 17] * 64
    for mode in api["MODES"]:
        item = api["expected"](rows, 16, mode)
        assert item["router_phases"] == (2 if mode == "alternate_zero" else 0)
        assert item["counts"]["ready"] == (
            62 if mode in ("alternate_zero", "local_zero", "unknown_hit") else 0
        )
    assert api["expected"](rows, 32, "alternate_zero")["counts"]["short"] == 64


def test_runtime_tamper(tmp_path):
    path = tmp_path / "report"
    path.write_text('{"runtime":"executed","rows":[]}')
    with pytest.raises(ValueError):
        api["verify"](tmp_path, tmp_path, tmp_path, path)


def test_real_router_join():
    root = Path(__file__).resolve().parents[1]
    router = runpy.run_path(str(root / "scripts/studio_router_scope.py"))
    tables = [
        router["load"](root / "reports" / router["SOURCE"], k) for k in router["PINS"]
    ]
    result = router["reconcile"](*tables)
    assert result["matched"] == 504 and result["request_cache_hits"] is None
    assert len(result["comparisons"]) == 12 and not result["ranking_eligible"]
    tables[1][3]["node_id"] = "changed"
    with pytest.raises(ValueError):
        router["reconcile"](*tables)


def test_triplets_reject_duplicated_observation():
    root = Path(__file__).resolve().parents[1]
    router = runpy.run_path(str(root / "scripts/studio_router_scope.py"))
    metrics = router["load"](root / "reports" / router["SOURCE"], "request-metrics")
    study = dict(
        component="prefix-router-migration", ranking=None, evidence={"datasets": {}}
    )
    with pytest.raises(ValueError):
        router["verify_repeats"](metrics + metrics[:1], study)
