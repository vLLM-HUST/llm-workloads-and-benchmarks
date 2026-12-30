"""Local-only public API contracts and caller-side negative controls."""

import asyncio
from copy import deepcopy
import json
import socket
import sys

import pytest

from bio_embeddings_review import review
from bio_embeddings_faults import exercise, interference, SOURCE
from vllm_hust_benchmark.bio_delivery.contract import Invalid
from vllm_hust_benchmark.bio_embeddings import cli, collect, workload
from vllm_hust_benchmark.bio_embeddings.replay import rebuild


def test_protocol(tmp_path):
    dest = tmp_path / "archive"
    exercise(dest, sys.executable)
    trusted = cli.digest((dest / "seal.json").read_bytes())
    assert not review(dest, trusted, SOURCE)["differences"]


def test_load_controls(tmp_path):
    interference(tmp_path / "controls")


def test_no_socket_on_idle_or_mismatched_plan(monkeypatch, tmp_path, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("attempted connection")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    path = tmp_path / "private"
    data = json.loads(SOURCE.read_bytes())
    data["cases"] = [dict(data["cases"][0], due_ms=45, input="discard-this")]
    data["limits"].update(window_ms=45)
    path.write_text(json.dumps(data))
    cli.main(["freeze", str(path)])
    expected = capsys.readouterr().out.strip()
    dest = tmp_path / "result"
    cli.main(
        ["idle", str(path), "--sha256", expected, "--observe", "--output", str(dest)]
    )
    result = json.loads(capsys.readouterr().out)
    assert (
        result["diagnostics"]["scope"] == "scheduler_only"
        and not (dest / "report.json").exists()
    )
    assert cli.verify(dest, result["seal_sha256"])["replay"] == "identical"
    with pytest.raises(Invalid, match="seal_digest"):
        cli.verify(dest, "0" * 64)
    args = [
        "run",
        str(path),
        "--sha256",
        expected,
        "--base-url",
        "http://127.0.0.1:1/v1",
        "--key-env",
        "CLIENT_KEY",
        "--output",
        str(dest),
    ]
    with pytest.raises(SystemExit):
        cli.main(args)
    data["limits"]["concurrency"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        cli.main(args[:-1] + [str(tmp_path / "other")])
    assert "plan_digest" in capsys.readouterr().err
    assert b"discard-this" not in b"".join(p.read_bytes() for p in dest.iterdir())
    (dest / "summary.md").write_bytes(b"tamper")
    with pytest.raises(Invalid, match="modified_report"):
        cli.verify(dest, result["seal_sha256"])


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "https://a:b@example.com",
        "https://foo/?api_key=foo",
        "https://foo#frag",
        "http://127.0.0.1\\@example.com",
        "//abc",
        "http://[::1]:90000",
    ],
)
def test_reject_endpoint(url):
    with pytest.raises(Invalid, match="invalid_endpoint"):
        collect.connection(url, "EXAMPLE")


@pytest.mark.parametrize(
    "change",
    [
        {"cases": []},
        {"dimensions": True},
        {"min_cosine": 2},
        {"reference_sha256": None},
        {"kind": "certified"},
        {"secret": "abc"},
        {"model": ""},
    ],
)
def test_invalid_workload(change):
    with pytest.raises(Invalid):
        workload.freeze(cli.encode(json.loads(SOURCE.read_bytes()) | change))


@pytest.mark.parametrize(
    "field,value",
    [
        ("arrival_ms", 950),
        ("arrival_ms", -1),
        ("due_ms", 951),
        ("reference", [0, 0]),
        ("cancel_ms", 0),
        ("group", True),
        ("input", ["not_text"]),
    ],
)
def test_invalid_case(field, value):
    obj = json.loads(SOURCE.read_bytes())
    obj["cases"][0][field] = value
    with pytest.raises(Invalid):
        workload.freeze(cli.encode(obj))


def test_protocol_shape():
    plan, _ = workload.freeze(SOURCE.read_bytes())
    entry = dict(index=0, object="embedding", embedding=[1, 0])
    body = dict(model="test-only", object="list", data=[entry])
    for data in [
        [],
        [entry, entry],
        [entry | dict(index=False)],
        [entry | dict(embedding=[0, 0])],
        [entry | dict(embedding=[1])],
    ]:
        assert workload.response(cli.encode(body | dict(data=data)), plan) == {
            "reason": "malformed"
        }
    assert workload.response(cli.encode(body | dict(model="wrong")), plan) == {
        "reason": "malformed"
    }
    assert workload.response(cli.encode(body | dict(verdict="pass")), plan) == {
        "reason": "unauthorized"
    }
    for raw in [b'{"a":1,"a":2}', b'{"a":NaN}', b"not json", b"\xff"]:
        assert workload.response(raw, plan) == {"reason": "malformed"}


def test_connect_failure_not_sent(monkeypatch):
    monkeypatch.setenv("EMBED_TEST", "placeholder")
    source = json.loads(SOURCE.read_bytes())
    source["cases"] = [dict(source["cases"][0], due_ms=120)]
    source["limits"].update(warmup=0, window_ms=120)
    plan, bodies = workload.freeze(cli.encode(source))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        capture = asyncio.run(
            collect.collect(
                plan,
                bodies,
                False,
                f"http://127.0.0.1:{sock.getsockname()[1]}/v1",
                "EMBED_TEST",
            )
        )
    capture["plan_sha256"] = cli.digest(cli.encode(plan))
    stats, files = rebuild(cli.encode(plan), cli.encode(capture))
    assert stats["missed_by_reason"] == {"transport": 1}
    assert stats["attempts_sent"] == 0 and stats["distorted"]
    assert json.loads(files["events.json"])["attempts"] == [
        dict(result="r0001", attempt="r0001.1", fields=[], outcome="not_sent")
    ]


def test_replay_rejects_invalid_receipts_and_keeps_boundary():
    source = json.loads(SOURCE.read_bytes())
    source["cases"] = source["cases"][:1]
    source["limits"]["warmup"] = 0
    plan, _ = workload.freeze(cli.encode(source))
    raw = cli.encode(plan)
    row = dict(
        start=0,
        sent=0,
        first=2,
        end=900000000,
        status=200,
        vector=[1, 0],
        reason="complete",
        request_sha256=plan["cases"][0]["request_sha256"],
        response_sha256="a" * 64,
    )
    plan["limits"]["timeout_ms"] = 950
    raw = cli.encode(plan)
    capture = dict(
        schema="bio.embedding-capture.v1",
        utc="2026-01-01T00:00:00+00:00",
        endpoint_sha256="0" * 64,
        observe=False,
        samples=[],
        warmup=[],
        cases=[[row]],
        warmup_ns=0,
        drained_ns=950000000,
        cleanup_end_ns=950000000,
        plan_sha256=cli.digest(raw),
    )
    assert (
        json.loads(rebuild(raw, cli.encode(capture))[1]["report.json"])["counts"][
            "complete_groups"
        ]
        == 1
    )
    for bad in [
        [],
        [[]],
        [[row, row]],
        [[row | {"request_sha256": "b" * 64}]],
        [[row | {"first": 950000001}]],
        [[row | {"sent": False}]],
        [[row | {"status": 500}]],
        [[row | {"reason": "missing"}]],
        [[row | {"vector": [1]}]],
    ]:
        with pytest.raises(Invalid):
            rebuild(raw, cli.encode(capture | dict(cases=bad)))
    for key in ("end", "sent", "reason", "response_sha256", "status"):
        broken = deepcopy(capture)
        del broken["cases"][0][0][key]
        with pytest.raises(Invalid):
            rebuild(raw, cli.encode(broken))


@pytest.mark.parametrize(
    "raw,reason",
    [
        ({"error": {"metadata": {"data": [{"embedding": [1, 0]}]}}}, "unauthorized"),
        ([{"detail": {"embeddings": []}}], "unauthorized"),
        (
            {"error": {"message": "busy", "param": "embedding", "info": {"retry": 2}}},
            "http",
        ),
        ({"detail": [{"loc": ["input"], "msg": "embedding unavailable"}]}, "http"),
        ({"error": {"data": {"quota": 42}}}, "http"),
        ({"error": "busy", "private": 1}, "unauthorized"),
        ({"error": "embedding: [1,0]"}, "http"),
    ],
)
def test_error_payload_and_opaque_diagnostics(raw, reason):
    assert workload.error_reason(cli.encode(raw)) == reason


@pytest.mark.parametrize(
    "change", ["entry", "usage", "top", "other_level", "second_member"]
)
def test_extra_is_not_hidden_by_another_shape_error(change):
    plan, _ = workload.freeze(SOURCE.read_bytes())
    entry = dict(object="embedding", index=0)
    body = dict(object="list", model="test-only", data=[entry])
    if change == "entry":
        entry.update(private=123)
    elif change == "usage":
        body.update(usage={"private": 1})
    elif change == "top":
        del body["model"]
        body["private"] = True
    elif change == "other_level":
        del body["object"]
        entry["private"] = 1
    else:
        body["data"].append({"private": True})
    assert workload.response(cli.encode(body), plan) == {"reason": "unauthorized"}
