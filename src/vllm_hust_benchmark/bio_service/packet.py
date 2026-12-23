"""Self-contained release evidence. Extraction never imports bundled code."""

import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from ..bio_acquire import require
from ..bio_analysis.delivery import add, unpack
from ..bio_analysis.evidence import files, index, publishing
from ..bio_catalog import digest
from .common import load, save


def fingerprint(root):
    return {key: digest(path) for key, path in files(root)}


def collect(plan, folder):
    spec = load(plan)
    require(spec["schema"] == "bio.release.v1", "Unknown candidate schema")
    require(re.fullmatch("[0-9a-f]{40}", spec["scientist"]), "Pin Scientist by commit")
    for group in ("runs", "services", "analytics", "comparisons"):
        for name, item in spec.get(group, {}).items():
            require(
                re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]{0,90}", name),
                "Invalid evidence name",
            )
            src = (plan.parent / item.pop("path")).resolve(strict=True)
            dest = folder / group / name
            require(not folder.resolve().is_relative_to(src), "Nested release input")
            if group in ("runs", "services"):
                require(
                    digest(src / ("latest.json" if group == "runs" else "seal.json"))
                    == item["sha256"],
                    "Input digest mismatch",
                )
                for key, path in files(src):
                    target = dest / key
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
            else:
                require(digest(src) == item["sha256"], "File digest mismatch")
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
    save(folder / "catalog.json", spec)


def compress(folder, path):
    with (
        path.open("xb") as output,
        subprocess.Popen(
            ["zstd", "-q", "-4", "-T1", "--long=26", "-c"],
            stdin=subprocess.PIPE,
            stdout=output,
        ) as proc,
    ):
        with tarfile.open(mode="w|", fileobj=proc.stdin) as tar:
            for key, file in files(folder):
                add(tar, key, file)
        proc.stdin.close()
        require(proc.wait() == 0, "Failed to package release")
    subprocess.run(["zstd", "-tq", str(path)], check=True)


def write(folder, dest, replay, *, legacy=False):
    from .release import matrix
    from .summary import draw

    if replay:
        from .common import revision

        require(
            revision(Path(os.environ["BENCHMARK_SCIENTIST_ROOT"]))
            == load(folder / "catalog.json")["scientist"],
            "Scientist checkout differs from candidate",
        )
    result = matrix(folder, replay)
    if not legacy:
        from ..bio_quality_inputs import candidate

        result["output_quality"] = candidate(folder, result)
    save(dest / "matrix.json", result)
    draw(result).write(dest)
    return result["decision"]


def publish(plan, dest):
    with publishing(dest, [plan]) as out, tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        source = folder / "inputs"
        source.mkdir()
        collect(plan, source)
        initial = fingerprint(source)
        decision = write(source, out, True)
        require(initial == fingerprint(source), "Evidence changed during analysis")
        shutil.copytree(out, folder / "reports")
        save(folder / "index.json", dict(inputs=initial, reports=fingerprint(out)))
        package = out / "release.tar.zst"
        compress(folder, package)
        checksum = digest(package)
        (out / "release.sha256").write_text(checksum + "  " + package.name + "\n")
    return dict(passed=True, sha256=checksum, decision=decision)


def rebuild(package, expected, dest, replay):
    require(digest(package) == expected, "Unexpected release digest")
    with publishing(dest, [package]) as out, unpack(package, None) as folder:
        contents = load(folder / "index.json")
        require(
            set(p.name for p in folder.iterdir())
            == {"inputs", "reports", "index.json"},
            "Unknown package component",
        )
        for key in ("inputs", "reports"):
            index(folder / key, contents[key])
        legacy = "output_quality" not in load(folder / "reports/matrix.json")
        decision = write(folder / "inputs", out, replay, legacy=legacy)
        require(fingerprint(out) == contents["reports"], "Regenerated reports differ")
        require(digest(package) == expected, "Package changed during replay")
    return dict(
        passed=True,
        sha256=expected,
        decision=decision,
        matched=fingerprint(dest),
        numeric_core_replay=replay,
    )
