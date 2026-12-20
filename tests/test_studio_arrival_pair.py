import pytest

from vllm_hust_benchmark.studio_arrival_pair import compare


def example():
    def item(i, t, source, n):
        return dict(
            id=str(i),
            arrival_ms=t,
            source=source,
            prompt_token_ids=[n] * n,
            max_tokens=8,
        )

    first = [
        item(0, 0, "S", 2),
        item(1, 70, "L", 10),
        item(2, 100, "S", 1),
        item(3, 200, "S", 2),
    ]
    second = [
        item(0, 0, "S", 2),
        item(1, 100, "S", 1),
        item(2, 130, "L", 10),
        item(3, 200, "S", 2),
    ]
    return first, second


def test_shift():
    result = compare(*example(), "L", "S", 10, 2)
    assert result["changed_slots"] == 2 and result["repeated_inputs"] == 1
    assert result["matches"][0]["after"] == 2 and result["shift_ms"] == 30
    assert result["peaks"]["before"]["100"]["input_tokens"] == 12


@pytest.mark.parametrize(
    "i,change",
    [
        (1, dict(prompt_token_ids=[3])),
        (1, dict(arrival_ms=101)),
        (1, dict(max_tokens=9)),
        (2, dict(arrival_ms=129)),
        (2, dict(source="S")),
        (2, dict(source_row=18)),
        (3, dict(arrival_ms=201)),
        (3, dict(arrival_ms=False)),
    ],
)
def test_confounded(i, change):
    first, second = example()
    second[i].update(change)
    with pytest.raises(ValueError):
        compare(first, second, "L", "S", 10, 2)
