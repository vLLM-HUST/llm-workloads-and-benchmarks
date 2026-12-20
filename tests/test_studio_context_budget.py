from pathlib import Path
import pytest


def test_preserve_order_and_duplicate_program_shapes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_context_budget import lengths

    rows = [
        dict(program=f"task-{i:03d}", start=0, t=1, latency=1, input=20, output=5)
        for i in range(128)
    ]
    later = dict(rows[0], start=2, t=3, input=22)
    assert lengths([later] + rows) == [[[20, 5]]] * 127 + [[[20, 5], [22, 5]]]
    for bad in [rows[:-1], rows + [rows[0]], [dict(later, program="task-128")] + rows]:
        with pytest.raises(ValueError):
            lengths(bad)


def test_refusal_evidence_is_not_inferred_from_error_name(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_context_budget import refusal_floor

    doc = dict(
        context_tokens=32768,
        budget=dict(max_tokens=4096),
        cause="Original32768 context exceeded by at least28673 prompt+4096 reserved output=32769; original",
    )
    for name in ("circuit", "cobol", "codeimage"):
        assert refusal_floor(name, doc) == 28673
        for bad in (
            dict(doc, context_tokens=65536),
            dict(doc, cause="ContextLengthExceededError"),
            dict(doc, budget=dict(max_tokens=2048)),
        ):
            with pytest.raises(ValueError):
                refusal_floor(name, bad)
    assert refusal_floor("cython", doc) is None
