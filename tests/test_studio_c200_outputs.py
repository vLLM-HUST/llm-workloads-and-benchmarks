from pathlib import Path
import pytest


@pytest.fixture
def t1(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for folder in ("scripts", "src"):
        monkeypatch.syspath_prepend(str(root / folder))
    import check_studio_c200_outputs

    return check_studio_c200_outputs


def test_output_class(t1):
    assert t1.output_class("The answer is (A)") == "pattern"
    assert t1.output_class("Answer: B") == "pattern"
    assert t1.output_class("Compare A with B first") == "fallback"
    assert t1.output_class("still computing") == "unparsed"
    with pytest.raises(ValueError):
        t1.output_class("")


def test_position_budget(t1):
    selected, probe = t1.selection([100] * 200)
    assert len(selected) == 16 and len(probe) == 8 and set(probe) < set(selected)
    assert selected[:4] == [6, 18, 31, 43]
    for lengths in ([2503] * 200, [200] * 199, [True] * 200):
        with pytest.raises(ValueError):
            t1.selection(lengths)


def test_mismatched_prompt(t1):
    rows = [
        dict(
            question_id=i,
            question=f"item{i}",
            options=["one", "two"],
            answer_index=0,
            answer="A",
        )
        for i in range(12032)
    ]
    ids = [f"mmlu-pro-{i:05d}" for i in range(200)]
    prompts = [t1.adapter.format_example(r, answered=False) for r in rows[:200]]
    t1.join(rows, ids, prompts)
    with pytest.raises(ValueError):
        t1.join(rows, ids, prompts[::-1])
    with pytest.raises(ValueError):
        t1.join(rows, ids[:-1] + ids[:1], prompts)
