import importlib
from pathlib import Path
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("check_studio_swe_quality")


def test_recovery_identity_and_denominator(api):
    row = dict(patch_sha256="hash", patch_bytes=5, official_resolved=0, run_id="one")
    d = dict(
        patch_sha256="hash",
        patch_bytes=5,
        original_result=dict(official=False),
        original_Agent_patch_reused=True,
        after_equals_graded=True,
        Agent_attempts_added=0,
        model_requests_added=0,
        task_attempts_added=0,
        derived_dependency_recovery_result=dict(official=True),
    )
    assert api.same_patch([row], d) == "one"
    for rows, rec in [
        ([row, row], d),
        ([row], dict(d, model_requests_added=1)),
        ([row], dict(d, patch_sha256="other")),
    ]:
        with pytest.raises(ValueError):
            api.same_patch(rows, rec)


def test_rejection_is_not_a_successful_call(api):
    agent = dict(
        status="ContextWindowExceededError",
        model_calls=19,
        agent_submitted=False,
        elapsed_seconds=125,
        patch_bytes=0,
        patch_sha256="hash",
    )
    d = dict(
        agent=agent,
        grading=dict(official_result=False),
        run_id="a",
        budget=dict(step_limit=100, max_tokens=4096),
    )
    r = dict(
        agent,
        run_id="a",
        official_resolved=0,
        official_denominator=1,
        confirmed_patch_application_failure=True,
        patch_application_evidence_limited=False,
        request_audit=dict(
            attempts=20, successful_returns=19, rejected=1, http_retries=0
        ),
    )
    assert api.verify_row(r, d)["attempts"] == 20
    r["request_audit"]["attempts"] = 19
    with pytest.raises(ValueError):
        api.verify_row(r, d)


def test_official_name_counts_and_missing(api):
    from check_studio_swe_grading import coverage

    target = dict(expected=2, passed=0, not_passed=2, missing=1)
    tests = dict(
        fail_to_pass=target,
        pass_to_pass=dict(expected=0, passed=0, not_passed=0, missing=0),
    )
    g = dict(model_calls=0, official_result=False)
    assert coverage(g) is None
    g.update(official_test_coverage=tests, independently_recomputed_official_rule=False)
    assert coverage(g) == tests
    for bad in (
        dict(missing=3),
        dict(passed=1),
        dict(not_passed=True),
        dict(expected=-1),
    ):
        with pytest.raises(ValueError):
            coverage(
                dict(
                    g,
                    official_test_coverage=dict(
                        tests, fail_to_pass=dict(target, **bad)
                    ),
                )
            )
    for bad in (
        dict(official_result=True),
        dict(model_calls=1),
        dict(independently_recomputed_official_rule=True),
    ):
        with pytest.raises(ValueError):
            coverage(dict(g, **bad))
