from hashlib import sha256
import pytest
from vllm_hust_benchmark.studio_engine_link import observation, bind, digest
from vllm_hust_benchmark.studio_plan import canonical


def sample():
    run = "a" * 32
    body = canonical(dict(prompt=[1, 2]))
    header = dict(
        wire_sha256=[sha256(body).hexdigest()] * 3,
        prompt_sha256=[digest([1, 2])] * 3,
        workload=dict(plan=[dict(input_tokens=2)] * 3),
    )
    records = []
    rows = []
    for i in range(3):
        rid = f"{run}-{i}"
        records.append(
            observation(
                rid,
                body,
                "engine-" + rid,
                [1, 2],
                "clock",
                100,
                response_id=rid,
                scheduled_ns=120,
                first_ns=130,
                cached_tokens=0,
            )
        )
        rows.append(
            dict(
                index=i,
                event=dict(
                    request_id=digest(rid),
                    submitted_ns=1 if i < 2 else None,
                    input_tokens=2,
                ),
                response_id_sha256=digest(rid),
                reported_cached_tokens=0,
                wire_sha256=header["wire_sha256"][i],
            )
        )
    return dict(header=header, run_id=run, rows=rows), records


def test_reversed_partial_and_invalid_joins():
    doc, (a, b, unsent) = sample()

    def raw(*rows):
        return b"".join(canonical(r) + b"\n" for r in rows)

    assert bind(doc, raw(b, a)) == {0: a, 1: b}
    assert bind(doc, raw(a)) == {0: a}
    for patch in (
        dict(request_sha256=a["request_sha256"]),
        dict(engine_sha256=a["engine_sha256"]),
        dict(clock_sha256="b" * 64),
        dict(wire_sha256="b" * 64),
        dict(prompt_sha256="b" * 64),
        dict(response_sha256=a["response_sha256"]),
        dict(scheduled_ns=99),
        dict(first_ns=119),
        dict(cached_tokens=True),
        dict(cached_tokens=1),
        dict(cached_tokens=3),
        dict(input_tokens=4),
        dict(extra="untrusted"),
    ):
        with pytest.raises(ValueError):
            bind(doc, raw(a, dict(b, **patch)))
    for bad in (raw(unsent), raw(a, a), raw(a)[:-1], b""):
        with pytest.raises(ValueError):
            bind(doc, bad)


def test_prompt_mismatch_and_unobserved_schedule():
    args = ("b" * 32 + "-0", canonical(dict(prompt=[2])), "engine")
    row = observation(*args, [2], "clock", 1)
    assert row["first_ns"] is None and row["cached_tokens"] is None
    with pytest.raises(ValueError):
        observation(*args, [3], "clock", 1)
    with pytest.raises(ValueError):
        observation(*args, [2], "clock", 1, first_ns=5)


def test_durations_use_only_same_clock_and_bound_keys():
    from vllm_hust_benchmark.studio_engine_link import durations

    doc, (a, b, _) = sample()
    doc["header"]["workload"]["plan"] = [
        dict(input_tokens=2, key=str(i)) for i in range(3)
    ]
    for r in doc["rows"]:
        r["event"]["key"] = str(r["index"])
    b = dict(b, scheduled_ns=None, first_ns=None, cached_tokens=None)

    def raw(offset):
        x = dict(a, admitted_ns=offset, scheduled_ns=offset + 20, first_ns=offset + 30)
        return canonical(b) + b"\n" + canonical(x) + b"\n"

    d = durations(doc, raw(100))
    assert d == durations(doc, raw(10**15))
    assert d["0"] == dict(
        queue_ns=20, after_schedule_ns=10, to_first_ns=30, cached_tokens=0
    )
    assert d["1"] == dict(
        queue_ns=None, after_schedule_ns=None, to_first_ns=None, cached_tokens=None
    )
    assert "2" not in d
    doc["rows"][0]["event"]["key"] = "1"
    with pytest.raises(ValueError):
        durations(doc, raw(100))
