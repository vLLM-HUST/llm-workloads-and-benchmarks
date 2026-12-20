import pytest
from vllm_hust_benchmark.studio_split_plan import check_rows, digest, rank_selection


def test_selection():
    row = dict(
        id="selected-000001",
        source_row=3,
        prompt_token_ids=[1, 2],
        max_tokens=4,
        arrival_ms=0,
    )
    expected = [(3, digest([1, 2]))]
    check_rows([row], expected)
    for patch in (
        dict(source_row=4),
        dict(prompt_token_ids=[1, 1]),
        dict(answer="bad"),
        dict(id="other"),
    ):
        with pytest.raises(ValueError):
            check_rows([dict(row, **patch)], expected)


def test_equal_token_ranks_stay_distinct():
    values = rank_selection([9] * 20, 4, 32)
    assert [i // 5 for i in values] == list(range(4))


def test_selection_markers_preserve_reserved_identity():
    from vllm_hust_benchmark.studio_split_plan import selection_marker

    plain = {"spec": {}, "provenance": {}}
    assert not selection_marker(plain, [{"id": "pool-000001"}])
    assert selection_marker(plain, [{"id": "pool-000001"}, {"id": "selected-000002"}])
    assert selection_marker(dict(plain, spec={"split_sampling": {}}), [])
    assert selection_marker(dict(plain, provenance={"selected_positions": "pin"}), [])


def test_preflight_declared_selection_cannot_fall_through(monkeypatch, tmp_path):
    from vllm_hust_benchmark import studio_transport as tr
    from vllm_hust_benchmark import studio_split_plan as sp
    from hashlib import sha256

    budget = tr.Budget(
        model="fixture",
        port=1,
        duration_s=3,
        timeout_s=1,
        max_output_tokens=32,
        max_requests=1,
        parallel=1,
        max_failures=1,
    )
    raw = b'{"id":"selected-000001"}\n'
    roster = dict(
        plan=[dict(max_tokens=32, planned_ns=0)],
        group_sha256=sha256(raw).hexdigest(),
        manifest_sha256="fixture",
    )
    monkeypatch.setattr(tr, "plan_from_directory", lambda *args: roster.copy())
    monkeypatch.setattr(tr, "read", lambda *args: raw)
    monkeypatch.setattr(sp, "locked", lambda *args: {"spec": {}})
    receipt = {"schema": "studio-plan-receipt/v2"}
    for kwargs in (
        {},
        {"selection_directory": tmp_path},
        {"selection_profiles": tmp_path},
    ):
        with pytest.raises(tr.InvalidResponse, match="selection_required"):
            tr.prepare(tmp_path, receipt, budget, **kwargs)
