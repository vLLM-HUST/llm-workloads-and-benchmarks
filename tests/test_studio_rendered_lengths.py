from pathlib import Path
import pytest


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_studio_rendered_lengths

    return audit_studio_rendered_lengths


def test_equal_length_does_not_prove_shared_prefix(replay):
    rows = [list(range(32)) + [x] for x in range(3)]
    changed = [rows[0], rows[1], rows[2][:15] + [99] + rows[2][16:]]
    data = replay.inspect_sequences(rows, changed, width=32)
    assert (
        data["first_length_matches"]
        and data["before"]["tokens"] == data["after"]["tokens"]
    )
    assert data["before"]["pairs"] == 3 and data["after"]["pairs"] == 1
    assert data["differences"][0]["first_changed"] == 15
    assert data["before"]["repeated_full_blocks"]["16"] == 4
    assert data["after"]["repeated_full_blocks"]["16"] == 2


def test_suffix_only_is_not_prefix_loss(replay):
    seq = [list(range(32)), list(range(32))]
    result = replay.inspect_sequences(seq, [seq[0], seq[1] + [88]], width=32)
    assert not result["differences"][0]["inside_prefix"]
    assert result["before"]["pairs"] == result["after"]["pairs"] == 1
    assert (
        result["before"]["repeated_full_blocks"]
        == result["after"]["repeated_full_blocks"]
    )
    with pytest.raises(ValueError):
        replay.inspect_sequences(seq, seq[:1])
