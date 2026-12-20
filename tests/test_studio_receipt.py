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
            [10, 20, None, None, None, None, 0, None, "not_sent"],
        ],
        score={
            "planned": 2,
            "correct_fraction": 0.5,
            "outcomes": {"correct": 1, "not_sent": 1},
        },
        private_note="not-shared",
    )


def write(path):
    raw = sr.canonical(report())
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
