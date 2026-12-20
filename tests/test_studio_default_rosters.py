from hashlib import sha256
from pathlib import Path
import runpy
import pytest

mod = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_studio_default_rosters.py")
)


def test_index_pin_and_uniqueness():
    rows = [["a" * 64, "b" * 64, "c" * 64, 2]]
    pin = sha256(mod["canonical"](rows)).hexdigest()
    assert mod["validate"](rows, pin) == mod["canonical"](rows)
    rows[0][-1] = 3
    with pytest.raises(ValueError):
        mod["validate"](rows, pin)
    duplicate = rows * 2
    with pytest.raises(ValueError):
        mod["validate"](duplicate, sha256(mod["canonical"](duplicate)).hexdigest())
