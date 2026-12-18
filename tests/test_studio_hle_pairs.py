from pathlib import Path
import runpy
import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_studio_hle_pairs.py")
)


def test_image_weights_and_missing_support():
    good = dict(correct=True, limited=False, unknown=False)
    bad = dict(correct=False, limited=True, unknown=False)
    missing = dict(correct=False, limited=True, unknown=True)
    cells = [
        dict(image=[good, good], text=[missing]),
        dict(image=[bad], text=[good, good]),
        dict(image=[], text=[bad]),
    ]
    r = api["standardize"](cells, 1)
    assert (r["image"], r["text"], r["cells"]) == (3, 3, 2)
    assert r["correct_gap"] == pytest.approx(1 / 3)
    assert r["possible_gap"] == pytest.approx([-1 / 3, 1 / 3])
    with pytest.raises(ValueError):
        api["standardize"](cells, 2)


def test_same_id_wrong_subject_rejected():
    row = dict(
        case_id="one",
        track="gold",
        subject="a",
        modality="image",
        answer_type="exactMatch",
        correct=False,
        judge_status="ok",
        solver_status="ok",
        solver_truncated=True,
    )
    right = dict(row, correct="True")
    assert api["summarize"]([api["pair"](row, right)])["gained"] == 1
    for changed in [dict(subject="b"), dict(modality="text"), dict(correct=None)]:
        with pytest.raises(ValueError):
            api["pair"](row, {**right, **changed})
