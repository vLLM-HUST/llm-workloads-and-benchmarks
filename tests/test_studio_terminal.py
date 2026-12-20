from pathlib import Path
import importlib
import pytest


@pytest.fixture
def terminal(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("check_studio_terminal")


def test_context_boundary(terminal):
    a = dict(
        exception="ContextLengthExceededError",
        exact_rejected_input_tokens=None,
        task_complete=False,
        verifier_started=False,
        reward=None,
        HTTP_requests=18,
        HTTP200=17,
        HTTP400=1,
        context_window=32768,
        requested_output_tokens=4096,
        rejected_input_tokens_lower_bound=28673,
    )
    assert terminal.context(a)["input_limit"] == 28672
    for field, value in [
        ("reward", 0),
        ("HTTP200", 18),
        ("rejected_input_tokens_lower_bound", 28672),
    ]:
        with pytest.raises(ValueError):
            terminal.context({**a, field: value})


def test_control_identity(terminal):
    a = dict(task="t", derived_image="same", platform="linux/arm64")
    c = dict(
        a,
        task_revision="rev",
        controls=[
            dict(role="nop", passed=0, tests=6),
            dict(role="oracle", passed=6, tests=6),
        ],
    )
    a["recovery"] = dict(
        additional_Agent_attempts=0,
        additional_model_calls=0,
        original_tests_unchanged=True,
        tests=6,
    )
    t = dict(task_id="t", source_revision="rev")
    terminal.bind(c, a, t)
    with pytest.raises(ValueError):
        terminal.bind(dict(c, derived_image="other"), a, t)
    a["recovery"]["additional_model_calls"] = 1
    with pytest.raises(ValueError):
        terminal.bind(c, a, t)


def test_terminal_fallback_separate_from_recorded_steps(terminal):
    from check_studio_terminal_context import reconcile

    receipt = dict(
        original_result_not_overwritten=True,
        exception="ContextLengthExceededError",
        reward=None,
        verifier=None,
        CTRF=None,
    )
    data = dict(
        official_scored=False,
        exception_type=receipt["exception"],
        trajectory_agent_steps=9,
        HTTP_success=10,
        HTTP_requests=11,
        HTTP_rejected=1,
        output_length_fallback=1,
        completed_API_latency_entries=9,
        Harbor_n_episodes=10,
        context_tokens=32768,
        budget=dict(max_tokens=4096),
        trajectory_usage=dict(
            total_prompt_tokens=125594, total_completion_tokens=10818
        ),
        API_metric_usage=dict(prompt_tokens=131043, completion_tokens=14914),
        usage_delta=dict(prompt_tokens=5449, completion_tokens=4096),
        reward=None,
        verifier=None,
        CTRF=None,
    )
    reconcile(data, data, receipt)
    for patch in (
        dict(HTTP_success=9),
        dict(HTTP_requests=10),
        dict(output_length_fallback=0),
        dict(usage_delta=dict(prompt_tokens=5448, completion_tokens=4096)),
        dict(reward=0),
    ):
        changed = dict(data, **patch)
        with pytest.raises(ValueError):
            reconcile(changed, changed, receipt)
    with pytest.raises(ValueError):
        reconcile(data, dict(data, HTTP_success=9), receipt)
    with pytest.raises(ValueError):
        reconcile(data, {}, receipt)
    with pytest.raises(ValueError):
        reconcile(data, dict(data, HTTP_rejected=True), receipt)
