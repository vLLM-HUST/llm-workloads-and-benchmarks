"""Build an isolated view of a trusted Ascend image, excluding video I/O.

Link read-only image packages to avoid copying multiple GiB of driver binaries.
No wheel or dist-info file is edited. pip check still reports the unmet video
requirement of the full vLLM distribution. Only offline text/tensor paths run.
"""

import sys
import sysconfig
import venv
import subprocess
from pathlib import Path

root = Path(sys.argv[1]).resolve()
target = root / "device"
if target.exists():
    raise FileExistsError(target)
venv.EnvBuilder(with_pip=True, symlinks=True).create(target)
lib = target / "lib" / ("python" + sysconfig.get_python_version()) / "site-packages"
python = target / "bin/python"
wheels = root / "wheels"
subprocess.run(
    [
        python,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--no-deps",
        "--find-links",
        wheels,
        "prometheus-fastapi-instrumentator==7.1.0",
        "biopython==1.86",
    ],
    check=True,
)
source = Path(sysconfig.get_path("purelib"))
for file in source.iterdir():
    n = file.name
    if (
        n.startswith(
            (
                "cv2",
                "opencv_",
                "prometheus_fastapi_instrumentator",
                "pip-",
                "biopython-",
                "__pycache__",
                "__editable__",
            )
        )
        or n in ("Bio", "BioSQL", "pip")
        or (lib / n).exists()
    ):
        continue
    (lib / n).symlink_to(file, target_is_directory=file.is_dir())
