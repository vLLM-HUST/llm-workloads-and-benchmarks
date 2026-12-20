from copy import deepcopy
import pytest
from vllm_hust_benchmark.studio_special_roster import jobs, issues, export


def test_no_implicit_source_read(tmp_path):
    with pytest.raises(ValueError):
        export("invalid", tmp_path)


def test_job_anchor_and_member_closure():
    def req(i):
        return dict(
            request_id=str(i), request=dict(prompt_token_ids=[1, 2], max_tokens=4)
        )

    rows = [
        dict(req(i), anchor="run_start", offset_ms=i, kind="online_request")
        for i in range(74)
    ]
    for j in range(4):
        members = [req(74 + 4 * j + k) for k in range(4)]
        job = dict(
            id=str(j),
            submitted_ms=j,
            deadline_ms=j + 25,
            roster_complete=True,
            required_request_ids=[m["request_id"] for m in members],
        )
        rows.append(
            dict(
                kind="offline_job",
                requests=members,
                job=job,
                anchor="after_online_drain",
            )
        )
    result = jobs(rows)
    assert len(result) == 90 and result[1]["planned_ns"] == 1000000
    assert all(r["planned_ns"] is None for r in result[74:])
    assert result[-1]["deadline_offset_ms"] == 28
    bad = deepcopy(rows)
    bad[-1]["requests"].pop()
    with pytest.raises(ValueError):
        jobs(bad)
    rows[-1]["anchor"] = "unknown"
    with pytest.raises(ValueError):
        jobs(rows)


def test_rendered_issues_sensitive_to_same_length_change():
    tokens = {i: [i, i] for i in range(8)}
    rows = [
        dict(
            request_id=f"pro-{i}",
            ordinal=i,
            input_tokens=2,
            max_tokens=256,
            arrival_ms=0,
            chunks=1,
        )
        for i in tokens
    ]
    a = issues(rows, tokens)
    tokens[0] = [3, 4]
    assert a[0]["payload_sha256"] != issues(rows, tokens)[0]["payload_sha256"]
    rows[0]["input_tokens"] = 3
    with pytest.raises(ValueError):
        issues(rows, tokens)
