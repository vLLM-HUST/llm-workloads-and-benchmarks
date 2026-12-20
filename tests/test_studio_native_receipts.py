from hashlib import sha256
from pathlib import Path
import runpy

import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/studio_native_receipts.py")
)


def test_normalized_receipt(tmp_path):
    path = tmp_path / "data.json"
    data = b'{\n"source_id": "fixture"\n}\n'
    api["FILES"]["fixture"] = (path.name, sha256(data).hexdigest())
    path.write_bytes(data.replace(b"\n", b"\r\n"))
    assert api["read"](tmp_path, "fixture")["source_id"] == "fixture"
    path.write_bytes(data + b" ")
    with pytest.raises(ValueError):
        api["read"](tmp_path, "fixture")


def test_stop_reason_and_request_denominator():
    item = dict(
        prompt_tokens=[23, 45],
        completion_tokens=[6, 7],
        output_budget=7,
        native_complete_original_prefix_requests=2,
        fixed_original_conversation_positions=[0],
        finish_reasons={"length": 1, "stop": 1},
    )
    result = api["chat"](item, False)
    assert result["rows"] == 2 and result["totals"]["会话数"] == 1
    for patch in (
        dict(prompt_tokens=[2]),
        dict(output_budget=6),
        dict(finish_reasons={"stop": 1}),
    ):
        with pytest.raises(ValueError):
            api["chat"](dict(item, **patch), False)


def test_group_denominator():
    assert api["table"]({(0, 1): 3}, 3)["cells"] == [[3]]
    with pytest.raises(ValueError):
        api["table"]({(0, 1): 3}, 4)
