from pathlib import Path
import runpy
import pytest

api = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/check_studio_assessor_records.py")
)


def test_local_proof_digest_and_rejection(tmp_path):
    import hashlib

    folder = tmp_path / "evidence"
    folder.mkdir()
    data = b"synthetic"
    stamp = hashlib.sha256(data).hexdigest()
    f = folder / stamp
    f.write_bytes(data)
    api["artifact"](tmp_path, stamp)
    f.write_bytes(b"changed")
    for bad in (stamp, "0" * 64, "../../x"):
        with pytest.raises(ValueError):
            api["artifact"](tmp_path, bad)
    with pytest.raises(ValueError):
        api["unique"]([("n", 1), ("n", 2)])
