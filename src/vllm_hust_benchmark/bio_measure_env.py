"""Profile-scoped dependency and input checks without importing models."""

from importlib import metadata
import hashlib
import platform
from pathlib import Path

from .bio_catalog import digest, fingerprint

NATIVE = (
    "biopython",
    "jsonschema",
    "numpy",
    "packaging",
    "safetensors",
    "scipy",
    "torch",
    "torch-npu",
    "triton-ascend",
    "transformers",
    "vllm",
    "vllm-ascend",
    "starlette",
    "prometheus-fastapi-instrumentator",
)
PROFILES = {"archive": (), "tensor": ("numpy", "safetensors"), "device": NATIVE}
VIDEO = "opencv-python-headless"
FILES = (
    "native_registry.json",
    "registered_suite.json",
    "registered_scgpt_tasks_registry.json",
    "registered_scgpt_tasks_suite.json",
    "data/scgpt/pbmc3k_cells.json",
    "registered_suite.schema.json",
)
REFERENCES = ("esm.json", "esm.safetensors", "reference.json", "reference.safetensors")


def identity(dmi=Path("/sys/class/dmi/id")):
    def field(name):
        p = dmi / name
        try:
            return p.read_text().strip().lower()
        except OSError:
            return ""

    def code(name):
        value = field(name)
        if (
            value in ("", "unknown", "none", "default string", "to be filled by o.e.m.")
            or len(set(value.replace("-", ""))) < 3
        ):
            return None
        return hashlib.sha256(value.encode()).hexdigest()

    return dict(
        product_uuid=code("product_uuid"),
        board_serial=code("board_serial"),
        product_serial=code("product_serial"),
        model=field("product_name"),
        machine=platform.machine(),
    )


def versions(profile):
    names = PROFILES[profile]
    results = {}
    for name in names + ((VIDEO,) if profile == "device" else ()):
        try:
            results[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            results[name] = None
    return results


def inspect_environment(profile, locked=None):
    names = PROFILES[profile]
    versions_here = versions(profile)
    problems = []
    optional = []
    for name in names:
        v = versions_here[name]
        if not v:
            problems.append(dict(code="missing_library", name=name))
        elif locked is not None and locked.get(name) != v:
            problems.append(
                dict(
                    code="version_drift", name=name, expected=locked.get(name), actual=v
                )
            )
    if profile == "device" and versions_here["packaging"]:
        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name

        # Traverse active distribution requirements. Video is outside these
        # two registered routes, and remains visible as an optional conflict.
        pending = list(names) + [VIDEO]
        visited = set()
        while pending:
            name = pending.pop()
            if name in visited:
                continue
            visited.add(name)
            try:
                dist = metadata.distribution(name)
            except metadata.PackageNotFoundError:
                if name == VIDEO:
                    optional.append(dict(code="missing_video_backend", name=name))
                continue
            for raw in dist.requires or []:
                req = Requirement(raw)
                if req.marker and not req.marker.evaluate({"extra": ""}):
                    continue
                dep = canonicalize_name(req.name)
                if dep != VIDEO:
                    pending.append(dep)
                try:
                    got = metadata.version(dep)
                except metadata.PackageNotFoundError:
                    got = None
                if got is None or not req.specifier.contains(got, prereleases=True):
                    target = optional if VIDEO in (name, dep) else problems
                    target.append(
                        dict(
                            code="library_conflict" if got else "missing_library",
                            name=dep,
                            required_by=name,
                            spec=str(req.specifier),
                            actual=got,
                        )
                    )
    return dict(
        profile=profile,
        interpreter=platform.python_version(),
        versions=versions_here,
        issues=problems,
        optional=optional,
        passed=not problems,
    )


def inspect_files(base, expected):
    issues = []
    actual = {}
    for rel, expected_sha in sorted(expected.items()):
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("Expected relative input path")
        path = base / p
        if not path.is_file():
            issues.append(
                dict(
                    code="missing_registry"
                    if p.name.endswith("registry.json")
                    else "missing_file",
                    file=rel,
                )
            )
            continue
        actual[rel] = digest(path)
        if expected_sha is not None and actual[rel] != expected_sha:
            issues.append(
                dict(
                    code="checksum_mismatch",
                    file=rel,
                    expected=expected_sha,
                    actual=actual[rel],
                )
            )
    return dict(
        files=actual, issues=issues, passed=not issues, sha256=fingerprint(actual)
    )


def environment_paths():
    return [
        f"{arm}/scientist/docs/benchmark/{name}" for arm in "AB" for name in FILES
    ] + [f"ref/{name}" for name in REFERENCES]


def doctor(profile, base=None, lock=None):
    result = inspect_environment(profile, None if lock is None else lock["versions"])
    if lock and (
        lock["profile"] != profile or lock["interpreter"] != result["interpreter"]
    ):
        result["issues"].append(dict(code="wrong_environment", profile=profile))
    expected = dict.fromkeys(environment_paths() if profile == "device" else [])
    if lock:
        expected.update(lock["files"])
    if expected and base is None:
        raise ValueError("Input root is required")
    evidence = inspect_files(base, expected)
    result["issues"].extend(evidence["issues"])
    return result | dict(
        files=evidence["files"],
        passed=not result["issues"],
        schema="bio.measure.environment.v1",
        host=identity(),
    )
