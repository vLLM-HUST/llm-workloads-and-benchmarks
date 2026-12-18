import json

import pytest

from vllm_hust_benchmark.studio_run_status import inspect_run
from vllm_hust_benchmark.studio_transport import (
    Budget,
    InvalidResponse,
    TokenStream,
    digest,
)


def chunk(**kwargs):
    return dict(id="x", model="fixture", choices=[dict(index=0, **kwargs)])


def test_first_payload_and_coalesced_last():
    stream = TokenStream([2], 2, "fixture")
    stream.push(chunk(delta={"role": "assistant"}, prompt_token_ids=[2]), 13)
    stream.push(chunk(token_ids=[4, 6], finish_reason="stop"), 30)
    stream.push(
        dict(
            id="x",
            model="fixture",
            choices=[],
            usage=dict(prompt_tokens=1, completion_tokens=2),
        ),
        42,
    )
    assert stream.result()["first_token_ns"] == 30
    assert stream.result()["last_token_ns"] is None


@pytest.mark.parametrize(
    "bad",
    [
        chunk(token_ids=[1, 2, 3]),
        chunk(prompt_token_ids=[3]),
        chunk(text="a"),
        chunk(token_ids=[True]),
        chunk(finish_reason="error"),
        dict(chunk(), model="other"),
        dict(chunk(), id="other"),
        dict(chunk(), usage={}),
    ],
)
def test_bad_stream(bad):
    stream = TokenStream([2], 2, "fixture")
    stream.push(chunk(), 11)
    with pytest.raises(InvalidResponse):
        stream.push(bad, 12)


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_output_tokens", 3),
        ("max_requests", 1),
        ("duration_s", 1),
        ("max_failures", 4),
        ("parallel", 0),
        ("port", 65536),
    ],
)
def test_budget(field, value):
    args = dict(
        port=8080,
        model="mock",
        max_requests=2,
        max_output_tokens=4,
        duration_s=2,
        parallel=1,
        timeout_s=1,
        max_failures=2,
    )
    args[field] = value
    with pytest.raises(ValueError):
        Budget(**args).validate(
            [dict(max_tokens=2, planned_ns=i * 10**9) for i in range(2)]
        )


def test_torn_journal(tmp_path):
    header = dict(workload=dict(plan=[dict(key="k")]), wire_sha256=["w"])
    meta = dict(header=header, approval=digest(header))
    rows = [meta, dict(dispatch=0, key="k", wire_sha256="w")]
    log = tmp_path / "journal.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows) + '{"event"')
    status = inspect_run(tmp_path)
    assert status["state"] == "unknown" and not status["retry"]
    assert status["torn"] and status["dispatch_without_result"] == [0]
    (tmp_path / "result.json").write_text("{}")
    with pytest.raises(InvalidResponse):
        inspect_run(tmp_path)


def test_optional_cached_usage():
    from vllm_hust_benchmark.studio_transport import reported_cache

    assert reported_cache({}, 10) is None
    for value in (0, 10, None):
        assert (
            reported_cache({"prompt_tokens_details": {"cached_tokens": value}}, 10)
            == value
        )
    for invalid in (
        {"cached_tokens": True},
        {"cached_tokens": -1},
        {"cached_tokens": 11},
        [],
    ):
        with pytest.raises(InvalidResponse, match="usage"):
            reported_cache({"prompt_tokens_details": invalid}, 10)


def test_event_budget_and_clock():
    from vllm_hust_benchmark.studio_transport import check_event_budget

    check_event_budget([dict(max_tokens=1_000_000)])
    with pytest.raises(InvalidResponse):
        check_event_budget([dict(max_tokens=1_000_000), dict(max_tokens=1)])
    stream = TokenStream([9], 4, "fixture", event_times=True)
    stream.push(chunk(delta={"role": "assistant"}, prompt_token_ids=[9]), 1)
    stream.push(chunk(token_ids=[8, 9]), 50)
    stream.push(chunk(token_ids=[2]), 50)
    assert stream.events == [[50, 2], [50, 1]]
    with pytest.raises(InvalidResponse):
        stream.push(chunk(token_ids=[1]), 49)
    assert TokenStream([], 1, "fixture").events is None


def test_journal_barrier_coalesces_only_ready_rows(tmp_path, monkeypatch):
    import asyncio
    from vllm_hust_benchmark import studio_transport as tr

    sync = []

    def synced(fd):
        sync.append(len((tmp_path / "journal").read_bytes().splitlines()))

    monkeypatch.setattr(tr.os, "fsync", synced)

    async def exercise():
        with (tmp_path / "journal").open("xb") as f:
            barrier = tr.JournalBarrier(f, 2, lambda: 1)
            receipts = await asyncio.gather(
                *(barrier.append(dict(dispatch=i)) for i in range(5))
            )
            assert sync == [2, 4, 5]
            assert [r["batch"] for r in receipts] == [1, 1, 2, 2, 3]
            assert [r["records"] for r in receipts] == [2, 2, 2, 2, 1]
            assert (await barrier.append(dict(dispatch=5)))["records"] == 1

    asyncio.run(exercise())


def test_no_intent_ack_after_sync_failure(tmp_path, monkeypatch):
    import asyncio
    from vllm_hust_benchmark import studio_transport as tr

    def fail(fd):
        raise OSError("fixture")

    monkeypatch.setattr(tr.os, "fsync", fail)

    async def exercise():
        with (tmp_path / "journal").open("xb") as f:
            barrier = tr.JournalBarrier(f, 2, lambda: 1)
            values = await asyncio.gather(
                *(barrier.append(dict(dispatch=i)) for i in range(4)),
                return_exceptions=True,
            )
            assert all(isinstance(x, OSError) for x in values)
            with pytest.raises(OSError):
                await barrier.append(dict(dispatch=5))

    asyncio.run(exercise())


def test_pinned_journal_rejects_ambiguous_dispatch(tmp_path):
    from hashlib import sha256

    header = dict(workload=dict(plan=[dict(key="k")]), wire_sha256=["w"])
    meta = dict(header=header, approval=digest(header))
    path = tmp_path / "journal.jsonl"
    for extra in ({}, {"index": 0}):
        raw = b"".join(
            json.dumps(r).encode() + b"\n"
            for r in [meta, dict(dispatch=0, key="k", wire_sha256="w", **extra)]
        )
        path.write_bytes(raw)
        pin = sha256(raw).hexdigest()
        if extra:
            with pytest.raises(InvalidResponse):
                inspect_run(tmp_path, journal_sha256=pin)
        else:
            assert inspect_run(tmp_path, journal_sha256=pin)[
                "dispatch_without_result"
            ] == [0]
            with pytest.raises(InvalidResponse):
                inspect_run(tmp_path, journal_sha256="0" * 64)
