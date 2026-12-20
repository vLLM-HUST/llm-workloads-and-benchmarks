from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import check_studio_mmlu_admission_order

    return check_studio_mmlu_admission_order


def test_match_by_salt_not_line(api):
    policies = [
        dict(
            runtime_cache_salt="kvmat:recompute:" + key,
            request_id=key,
            timestamp_s=1,
            runtime_effective_decision="recompute",
            decision="recompute",
            prompt_tokens=n,
            output_tokens=256,
            reused_tokens=0,
            reusable_prefix_tokens=0,
        )
        for key, n in (("a", 4), ("b", 7))
    ]
    events = [
        dict(
            cache_salt_sha256=sha256(p["runtime_cache_salt"].encode()).hexdigest(),
            request_id="x-" + p["request_id"],
            timestamp_s=4 - i,
            prompt_tokens=p["prompt_tokens"],
            event="school028_request_salt_admitted",
        )
        for i, p in enumerate(policies)
    ]
    assert api.reconcile(policies[::-1], events, [4, 7], 0, 5) == [7, 4]
    for patch in (
        dict(cache_salt_sha256=events[0]["cache_salt_sha256"]),
        dict(request_id="other"),
        dict(timestamp_s=0),
        dict(timestamp_s=4),
        dict(prompt_tokens=8),
    ):
        with pytest.raises(ValueError):
            api.reconcile(policies, [events[0], dict(events[1], **patch)], [4, 7], 0, 5)


def test_joint_permutation_extrema(api):
    lengths = [1, 2, 1, 2, 3]
    off, on = [1, 2, 2, 3, 1], [2, 1, 3, 1, 2]
    changes = [1, -1, 1, 0, -1]

    def valid(seq):
        return [p for p in permutations(range(5)) if [seq[i] for i in p] == lengths]

    counts = [
        sum((b - a) * c < 0 for a, b, c in zip(x, y, changes))
        for x, y in product(valid(off), valid(on))
    ]
    assert api.bounds(lengths, off, on, changes)["opposite"] == [
        min(counts),
        max(counts),
    ]
    with pytest.raises(ValueError):
        api.bounds(lengths, off, on[::-1][1:], changes)
