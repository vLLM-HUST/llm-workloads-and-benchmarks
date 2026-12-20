from pathlib import Path


def test_count_time_frontier(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_attempt_diagnostics import profile

    rows = [
        dict(http=x, seconds=y)
        for x, y in [(2, 1), (2, 5.1), (3, 4), (4, 5), (None, 2), (None, 10)]
    ]
    assert profile(rows, "http", 2, 2) == dict(
        n=6, known=4, covered=[1, 2], next_limits=[[2, 6], [3, 4]]
    )
    assert profile(rows, "http", 4, 6)["next_limits"] == []
