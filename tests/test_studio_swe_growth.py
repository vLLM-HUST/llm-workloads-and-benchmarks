from pathlib import Path


def test_peer_programs_and_output_boundary(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_swe_growth import reference

    row = (1, "self", 120, 10, 45)
    peers = [
        row,
        (1, "b", 23, 18, 4),
        (2, "b", 42, 10, 8),
        (2, "c", 24, 2, 11),
        (2, "z", 34, 19, 70),
    ]
    assert reference(row, peers) is None
    assert reference(row, peers + [(3, "d", 70, 10, 1)]) == 6


def test_sign_and_missing_peer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_swe_growth import summarize

    assert summarize([])["adjusted"] is None
    x = summarize(
        [("a", 1024, 4, -1), ("b", 1, -2, 1), ("b", 2, 1, None), ("b", 2, 0, 0)]
    )
    assert x["n"] == 4 and x["matched"] == 3
    assert x["matched_raw"]["tied"] == 1
    assert x["slower_to_faster"] == x["faster_to_slower"] == 1
    assert x["program_median_s"] == -0.25
