import pytest
from vllm_hust_benchmark import (
    studio_engine_link as links,
    studio_prefill_grants as grants,
)
from vllm_hust_benchmark.studio_plan import canonical


def fixture():
    rid = "a" * 32 + "-0"
    body = canonical(dict(prompt=[1, 2, 3, 4, 5]))
    row = links.observation(
        rid,
        body,
        "engine",
        [1, 2, 3, 4, 5],
        "clock",
        1,
        scheduled_ns=10,
        first_ns=40,
        cached_tokens=1,
    )
    first = grants.observation(rid, "engine", "clock", "b1", 10, 4, 2, 1)
    last = grants.observation(rid, "engine", "clock", "b2", 20, 4, 2, 3)
    return {0: row}, first, last


def pack(*rows):
    return b"".join(canonical(r) + b"\n" for r in rows)


def test_complete_and_partial():
    rows, first, last = fixture()
    assert grants.bind(rows, pack(last, first))["complete"] == {0}
    assert grants.bind(rows, pack(last))["complete"] == set()
    rows[0]["cached_tokens"] = None
    assert not grants.bind(rows, pack(first, last))["complete"]


@pytest.mark.parametrize(
    "change",
    [
        dict(at_ns=41),
        dict(at_ns=9),
        dict(at_ns=10),
        dict(tokens=0),
        dict(start_token=2),
        dict(start_token=0),
        dict(start_token=4),
        dict(tokens=True),
        dict(start_token=False),
        dict(clock_sha256="c" * 64),
        dict(engine_sha256="b" * 64),
        dict(raw="private"),
    ],
)
def test_invalid_grants(change):
    rows, first, last = fixture()
    with pytest.raises(ValueError):
        grants.bind(rows, pack(first, dict(last, **change)))


def test_cross_request_budget_and_clock():
    rows, first, last = fixture()
    rid = "a" * 32 + "-1"
    rows[1] = dict(
        rows[0], request_sha256=links.digest(rid), engine_sha256=links.digest("other")
    )
    second = grants.observation(rid, "other", "clock", "b1", 10, 4, 2, 1)
    assert grants.bind(rows, pack(first, second))["tokens"] == 4
    for bad in (dict(tokens=3), dict(budget=5), dict(at_ns=11)):
        with pytest.raises(ValueError):
            grants.bind(rows, pack(first, dict(second, **bad)))
    for bad in (pack(first, first), pack(first)[:-1], b""):
        with pytest.raises(ValueError):
            grants.bind(rows, bad)
