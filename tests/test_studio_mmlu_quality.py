from types import SimpleNamespace
import pytest

from vllm_hust_benchmark.studio_mmlu_quality import score, digest


def sample():
    plan, rows, outputs = [], [], []
    tok = SimpleNamespace(
        id_to_token=lambda t: "x" if t < 5 else None,
        decode=lambda ids, **kw: ["A", "B", "J", "?"][ids[0]],
    )
    states = ["ok"] * 4 + ["truncated", "not_sent", "error", "timeout"]
    for i, status in enumerate(states):
        p = dict(key=str(i), payload_sha256=digest(i), max_tokens=1)
        plan.append(p)
        e = dict(p, request_id=str(i), status=status)
        if i < 5:
            ids = [i % 4]
            outputs.append(dict(request_id=str(i), token_ids=ids))
            e.update(output_tokens=1, output_sha256=digest(ids))
        rows.append(dict(index=i, event=e, returned_prompt_sha256="p"))
    doc = dict(
        run_id="r",
        rows=rows,
        header=dict(workload=dict(plan=plan), prompt_sha256=["p"] * 8),
    )
    return doc, dict(run_id="r", rows=outputs[::-1]), {"p": ("A", 4)}, tok


def test_denominator_and_repeats():
    r = score(*sample())
    assert r["outcomes"] == dict(
        correct=1, incorrect=1, invalid=2, truncated=1, not_sent=1, error=1, timeout=1
    )
    assert r["correct_fraction"] == 1 / 8 and r["sometimes_correct"] == 1
    assert not r["official"] and not r["ranking_eligible"]


@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "missing",
        "extra",
        "run",
        "changed",
        "prompt",
        "request",
        "unknown",
        "split",
    ],
)
def test_reject(case):
    doc, out, refs, tok = sample()
    a = out["rows"]
    if case == "duplicate":
        a.append(a[0])
    if case == "missing":
        a.pop()
    if case == "extra":
        a.append(dict(request_id="7", token_ids=[1]))
    if case == "run":
        out["run_id"] = "x"
    if case == "changed":
        a[-1]["token_ids"] = [1]
    if case == "prompt":
        doc["rows"][0]["returned_prompt_sha256"] = "q"
    if case == "request":
        doc["rows"][1]["event"]["request_id"] = "0"
    if case == "unknown":
        a[-1]["token_ids"] = [5]
        doc["rows"][0]["event"]["output_sha256"] = digest([5])
    if case == "split":
        refs.clear()
    with pytest.raises(ValueError):
        score(doc, out, refs, tok)
