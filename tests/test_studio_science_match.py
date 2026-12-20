from pathlib import Path
import pytest


def test_identity_and_metadata(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_science_match import classify

    row = dict(source_index=0, source_row_sha256="a", subject="math", prompt_tokens=60)
    plans = [["a", 0, 60]]
    assert classify("research", [row], plans) == [["math", None]]
    for change in (
        dict(subject=""),
        dict(source_index=1),
        dict(source_row_sha256="b"),
        dict(prompt_tokens=59),
    ):
        with pytest.raises(ValueError):
            classify("research", [dict(row, **change)], plans)
    hle = dict(
        row, category="Math", answer_type="exactMatch", problem_image_present=False
    )
    assert classify("gold", [hle], plans) == [["Math", "exactMatch"]]
    with pytest.raises(ValueError):
        classify("gold", [dict(hle, problem_image_present=True)], plans)
