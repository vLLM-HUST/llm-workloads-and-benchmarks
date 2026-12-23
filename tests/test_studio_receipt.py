"""No model, no external traffic. Check opt-in and report projection separately."""

from hashlib import sha256
from io import StringIO
import json

import pytest

from vllm_hust_benchmark import studio_receipt as sr


class Terminal(StringIO):
    def isatty(self):
        return True


def report():
    return dict(
        schema="studio-experiment/1",
        columns=sr.COLUMNS,
        config="a" * 64,
        inputs="b" * 64,
        plan="c" * 64,
        environment="d" * 64,
        result_sha256="e" * 64,
        conditions="f" * 64,
        mod="demo",
        group=None,
        arm="off",
        run="a" * 32,
        ranking_eligible=False,
        activation_verified=False,
        rows=[
            [20, 0, 1, 1000001, 2000001, 3000001, 2, 0, "ok"],
            [10, 20, 100, None, None, 200, 0, None, "error"],
        ],
        score={
            "planned": 2,
            "correct_fraction": 0.5,
            "outcomes": {"correct": 1, "error": 1},
        },
        private_note="not-shared",
    )


def write(path, data=None):
    raw = sr.canonical(data or report())
    (path / "studio-report.json").write_bytes(
        sr.canonical(dict(payload=raw.decode(), sha256=sha256(raw).hexdigest()))
    )


def test_no_io_without_interactive_explicit_opt_in(tmp_path):
    calls = []
    for i, (ask, reply, expected) in enumerate(
        [
            (False, Terminal("y"), "local"),
            (True, StringIO("y"), "local"),
            (True, Terminal("\n"), "local"),
            (True, Terminal("no"), "local"),
            (True, Terminal("y"), "saved"),
        ]
    ):
        folder = tmp_path / str(i)
        folder.mkdir()
        write(folder)
        assert (
            sr.finish(
                folder,
                "1" * 32,
                ask,
                terminal=reply,
                send=lambda r: calls.append(r) or True,
            )
            == expected
        )
        doc = json.loads((folder / "studio-record.json").read_text())
        assert sha256(doc["receipt"].encode()).hexdigest() == doc["digest"]
    assert len(calls) == 1
    row = calls[0]
    assert row["version"] == row["finished"] == row["submitted"] == 2
    assert row["success"] == row["correct"] == 1 and row["planned"] == 2
    assert row["ttft_ms"] == 1 and row["tail_ms"] == 3 and row["tpot_ms"] == 1
    assert "rows" not in row and "not-shared" not in str(row)


def test_refuse_corruption_and_impossible_score(tmp_path):
    (tmp_path / "studio-report.json").write_text('{"payload":"{}","sha256":"invalid"}')
    assert (
        sr.finish(tmp_path, "1" * 32, True, terminal=Terminal("yes")) == "report_only"
    )
    row = report()
    row["score"]["outcomes"]["correct"] = 2
    with pytest.raises(ValueError):
        sr.summary(row)
    with pytest.raises(ValueError):
        sr.summary(dict(report(), columns="wrong"))
    with pytest.raises(ValueError):
        sr.validate_tag("bad")


def test_one_transfer_and_no_run_retry(tmp_path):
    row = sr.summary(report())
    out = StringIO()
    calls = []

    def post(key, data):
        calls.append((key, data))
        return ["waiting", "ready", "received", "saved"][len(calls) - 1]

    assert sr.hand_off(row, post=post, stream=out, sleep=lambda _: None)
    assert [x for _, x in calls if x] == [row]
    proof = calls[0][0]
    assert (
        proof not in out.getvalue()
        and sha256(proof.encode()).hexdigest() in out.getvalue()
    )
    assert row["config"] not in out.getvalue()
    write(tmp_path)
    assert (
        sr.finish(
            tmp_path, "2" * 32, True, terminal=Terminal("yes"), send=lambda _: 1 / 0
        )
        == "unconfirmed"
    )
    assert (tmp_path / "studio-report.json").is_file()
    assert (tmp_path / "studio-record.json").is_file()


@pytest.mark.parametrize("group", [None, "baseline.requests.jsonl"])
def test_baseline_does_not_require_an_optimization(tmp_path, group):
    write(tmp_path, dict(report(), mod="baseline", group=group))
    sent = []
    assert (
        sr.finish(
            tmp_path,
            "1" * 32,
            True,
            terminal=Terminal("y"),
            send=lambda r: sent.append(r) or True,
        )
        == "saved"
    )
    assert sent[0]["group"] == group and sent[0]["mod"] == "baseline"
    assert sent[0]["finished"] == sent[0]["planned"] == 2
    assert sent[0]["success"] == 1


def test_stopped_batch_remains_local_even_when_terminal_would_say_yes(tmp_path):
    data = report()
    data["rows"][1] = [10, 20, None, None, None, None, 0, None, "not_sent"]
    data["score"]["outcomes"] = {"correct": 1, "not_sent": 1}
    write(tmp_path, data)
    prompt = Terminal("y")
    sent = []
    assert (
        sr.finish(tmp_path, "1" * 32, True, terminal=prompt, send=sent.append)
        == "local"
    )
    assert prompt.tell() == 0 and not sent
    envelope = json.loads((tmp_path / "studio-record.json").read_text())
    row = json.loads(envelope["receipt"])
    assert row["finished"] == row["submitted"] == 1 < row["planned"]
    assert (tmp_path / "studio-report.json").exists()


def test_browser_rounding_boundary():
    assert [sr._quantile([n], 0.5) for n in (31249, 31250, 31251)] == [
        0.0312,
        0.0313,
        0.0313,
    ]


def test_impossible_timing_cannot_be_submitted_as_success():
    data = report()
    data["rows"][0][3] = data["rows"][0][5] + 1
    with pytest.raises(ValueError):
        sr.summary(data)


def test_optional_run_goal():
    assert "goal" not in sr.summary(report())
    for goal in ("correct:50", "ttft:200", "throughput:1", "tail:30", "success:100"):
        assert sr.summary(dict(report(), goal=goal))["goal"] == goal
    for goal in ("success:101", "correct:0", "tail:-1", "ttft:1.2", "unknown:50", True):
        with pytest.raises(ValueError):
            sr.summary(dict(report(), goal=goal))


def test_prefill_is_opt_in_and_never_scored():
    doc = report()
    doc["score"] = None
    doc["rows"][0] = [20, 0, 1, 1000001, 1000001, 3000001, 1, 0, "truncated"]
    normal = sr.summary(doc)
    assert normal["success"] == 0 and normal["ttft_ms"] is None
    doc["diagnostic"] = "prefill-1"
    r = sr.summary(doc)
    assert r["version"] == 3 and r["at_limit"] == r["success"] == 1
    assert r["input_tokens"] == 20 and r["finished"] == 2 and r["ttft_ms"] == 1
    assert r["tpot_ms"] is None and r["correct"] is None
    doc["rows"][0][8] = "ok"
    assert sr.summary(doc)["at_limit"] == 0
    for patch in ({"diagnostic": "other"}, {"score": {}}, {"goal": "throughput:1"}):
        with pytest.raises(ValueError):
            sr.summary({**doc, **patch})
    doc["rows"][0][6] = 2
    with pytest.raises(ValueError):
        sr.summary(doc)
