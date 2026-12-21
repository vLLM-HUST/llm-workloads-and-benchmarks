from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_hust_benchmark import studio_experiment as experiment


@pytest.fixture
def preflight(tmp_path, monkeypatch):
    args = SimpleNamespace(
        arm="off", mod="fixture", output=tmp_path / "off", confirm=None, send=False
    )
    contract = {"mod": "fixture", "context": 4096}
    requests = [({"max_tokens": 8},), ({"max_tokens": 4},)]
    monkeypatch.setattr(
        experiment,
        "prepare",
        lambda a: ({"plan": "fixed"}, requests, None, contract, None),
    )
    dispatch = Mock(side_effect=AssertionError("Unexpected inference"))
    monkeypatch.setattr(experiment.tr, "_run", dispatch)
    receipt = experiment.execute(args)
    assert receipt["stage"] == "preflight_only"
    assert (receipt["requests"], receipt["max_output_tokens"]) == (2, 12)
    assert not receipt["activation_verified"]
    dispatch.assert_not_called()
    args.confirm = receipt["confirm"]
    args.send = True
    return args, contract, dispatch


@pytest.mark.parametrize(
    "change",
    [
        "arm",
        "output",
        "existing",
        "mod",
        "context",
        "missing",
        "record",
        "offer",
        "goal",
    ],
)
def test_changed_preflight_blocks_dispatch(preflight, change):
    args, contract, dispatch = preflight
    if change == "arm":
        args.arm = "on"
    elif change == "output":
        args.output = args.output.parent / "new"
    elif change == "existing":
        args.output.mkdir()
    elif change == "record":
        args.record_id = "1" * 32
    elif change == "goal":
        args.goal = "ttft:250"
    elif change == "offer":
        args.offer_return = True
    elif change == "missing":
        args.confirm = None
    else:
        contract[change] = "different"
    with pytest.raises(ValueError):
        experiment.execute(args)
    dispatch.assert_not_called()
