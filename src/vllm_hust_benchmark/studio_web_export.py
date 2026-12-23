"""Build a temporary run using approved public inputs and a closed set of runtime files."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .studio_plan import canonical, decode, require
from .studio_results import digest

MODULES = (
    "catalog",
    "plan",
    "results",
    "transport",
    "run_status",
    "receipt",
    "experiment",
    "decisions",
    "replay",
    "registered_plan",
    "project_defaults",
    "trial_binding",
    "managed",
    "web_run",
)
WHEELS = {
    "anyio-4.16.0-py3-none-any.whl": "sha256:c66ae634e0b8228396b801741beb3294326d4b6102f7bba4041c0dfb58c29026",
    "certifi-2026.11.20-py3-none-any.whl": "sha256:7422df25243767b9877031a2248cb14d09ddac9beee846f4cef3d5c9191d488f",
    "h11-0.16.0-py3-none-any.whl": "sha256:63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c86",
    "httpcore-1.0.9-py3-none-any.whl": "sha256:2d400746a40668fc9dec9810239072b40b4484b640a8c38fd654a024c7a1bf55",
    "httpx-0.29.0-py3-none-any.whl": "sha256:6734dcf742ced6e8018e45d3f9f7728975b6b3e1085a24f3e2c056069d858bd1",
    "idna-3.22-py3-none-any.whl": "sha256:31a31af1332d71003834bba75d6ace36b5c68932a27e803d745d3fb0e78988e4",
    "typing_extensions-4.16.0-py3-none-any.whl": "sha256:481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8",
}


def freeze(prepared, arm, goal, study):
    header, requests, budget, contract, quality = prepared
    require(
        quality is None
        and header["workload"]["plan_sha256"] == digest(header["workload"]["plan"])
    )
    return dict(
        header=header,
        contract=contract,
        budget=vars(budget),
        arm=arm,
        goal=goal,
        study=study,
        requests=[[decode(body), ids] for _, body, ids, _, _ in requests],
    )


def archive(jobs, deps, nonce):
    require(1 <= len(jobs) <= 4)
    raw = canonical(dict(schema="studio-web-run/1", jobs=jobs, nonce=nonce))
    require(len(raw) <= 48 * 1024 * 1024)
    buf = BytesIO()
    package = Path(__file__).resolve().parent
    with ZipFile(buf, "w", ZIP_DEFLATED, compresslevel=2) as out:
        out.writestr(
            "__main__.py",
            "from vllm_hust_benchmark.studio_web_run import main\nmain()\n",
        )
        out.writestr("vllm_hust_benchmark/__init__.py", "")
        out.writestr("plan.json", raw)
        for key in MODULES:
            name = f"studio_{key}.py"
            out.writestr("vllm_hust_benchmark/" + name, (package / name).read_bytes())
        # Only pinned pure Python wheels; retain upstream metadata and licenses.
        for name, pin in WHEELS.items():
            data = (deps / name).read_bytes()
            if "sha256:" + sha256(data).hexdigest() != pin:
                raise ValueError("Unexpected runtime dependency")
            with ZipFile(BytesIO(data)) as wheel:
                for member in wheel.namelist():
                    if not member.endswith("/"):
                        require(
                            member not in out.NameToInfo
                            and not member.startswith("/")
                            and ".." not in member.split("/")
                        )
                        out.writestr(member, wheel.read(member))
    return buf.getvalue()
