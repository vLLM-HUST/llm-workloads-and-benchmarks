"""Read pinned local Git objects, compile an isolated C++17 probe and verify its result."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
EXEC = "src/nnopbase/individual_op/executor/"
COLLECTOR = EXEC + "indv_collector.cpp"
SCAN = "NnopbaseCollectorGetDynamicKernelPathAndReadConfig"


def function(text, name):
    pattern = r"(?m)^[a-zA-Z][a-zA-Z0-9_: *]*\b" + re.escape(name) + r"\("
    (start,) = re.finditer(pattern, text)
    block = text[start.start() : text.index("\n}", start.end()) + 2]
    assert block.count("{") == block.count("}"), name
    return block + "\n"


def definition(text, key):
    i = text.index(key + " = ")
    return text[text.rfind("\n", 0, i) + 1 : text.index(";", i) + 1] + "\n"


def generate(repo, pins):
    def read(ref, path):
        return subprocess.check_output(
            [
                "git",
                "--no-optional-locks",
                "-C",
                repo,
                "cat-file",
                "blob",
                pins[ref] + ":" + path,
            ],
            env=dict(
                os.environ,
                GIT_ALLOW_PROTOCOL="",
                GIT_NO_LAZY_FETCH="1",
                GIT_TERMINAL_PROMPT="0",
                GIT_NO_REPLACE_OBJECTS="1",
            ),
        ).decode()

    master = read("master", COLLECTOR)
    older = read("v9.2.5", COLLECTOR)
    manifest = json.loads((HERE.parent / "changes.json").read_bytes())["master"]
    assert manifest["commit"] == pins["master"]
    render = runpy.run_path(str(HERE.parent / "apply.py"))["render"]
    replay = render(master.encode(), manifest["files"][COLLECTOR]).decode()

    # The rejected variant adds three snippets to the pinned file, without copying upstream lines.
    lines = master.splitlines(keepends=True)
    for offset, addition in reversed(pins["skip_insertions"]):
        lines.insert(offset, addition)
    skipped = "".join(lines)
    assert hashlib.sha256(skipped.encode()).hexdigest() == pins["skip_sha256"]

    def extract(source, names):
        return "".join(function(source, name) for name in names.split())

    registry = extract(
        master,
        "NnopbaseCollectorFindRegInfoInTbl NnopbaseCollectorOpRegInfoInit NnopbaseCollectorAddRegInfoToTbl NnopbaseCollectorInsertBinInfo NnopbaseCollectorFindBinInfo",
    )
    register = extract(
        master,
        "NnopbaseCollectorAddRepoInfo NnopbaseCollectorAddRepoInfos NnopbaseCollectorReadDynamicKernelOpInfoConfig",
    )
    for name in (
        "NnopbaseCollectorInsertBinInfo",
        "NnopbaseCollectorFindBinInfo",
        "NnopbaseCollectorAddRepoInfo",
        "NnopbaseCollectorReadDynamicKernelOpInfoConfig",
    ):
        assert function(master, name) == function(older, name)
    lookup = extract(
        read("master", EXEC + "indv_kernel_lookup_helper.cpp"),
        "FindBinInfoWithCustomizedSimplifiedKey KernelLookupHelper::FindDynamicBinInfo",
    )
    lookup += extract(
        read("v9.2.5", EXEC + "indv_executor_ext.cpp"),
        "NnopbaseExecutorFindBinInfoByCustomizedKey NnopbaseExecutorGetDynamicBinInfo",
    )
    scans = []
    for variant, text in (
        ("old925", older),
        ("original", master),
        ("skip", skipped),
        ("candidate", replay),
    ):
        scan = definition(text, "OPS_PATH_VEC")
        scan += extract(
            text,
            "NnopbaseTrim NnopbaseSplitStr GetCustomVendorName GetBuiltInBasePath NnopbaseReadConfigFile NnopbaseGetCustomOppPath NnopbaseGetOppPath NnopbaseGetBasePath "
            + SCAN,
        )
        scans.append("namespace " + variant + " {\n" + scan + "}\n")
    constants = "".join(
        definition(master, k)
        for k in (
            "MAX_BIN_KEY_MULTIPLIER",
            "NNOPBASE_OP_TYPE_INDEX",
            "NNOPBASE_COMPILE_ARGS_INDEX",
        )
    )
    converters = extract(
        master,
        "NnopbaseCollectorConvertCustomizedVerbKey NnopbaseCollectorConvertDynamicVerbKey",
    )
    fixture = (HERE / "fixture.hpp").read_text(encoding="utf-8")
    intro = master[: master.index("#include")] + read(
        "master", "src/nnopbase/individual_op/utils/indv_dlist.h"
    )
    return (
        intro
        + "\n"
        + fixture.replace("// @registry", constants + registry).replace(
            "// @dispatch", converters + register + lookup + "".join(scans)
        )
    )


def run(repo, work, pins):
    if repo in work.parents or repo == work:
        raise ValueError("Choose an output directory outside the checkout")
    source = generate(repo, pins)
    work.mkdir(mode=0o700)
    for vendor in ("A", "B"):
        (work / "tree/vendors" / vendor).mkdir(parents=True)
    (work / "tree/built-in").mkdir()
    (work / "tree/vendors/config.ini").write_bytes(b"load_priority=A\n")
    (work / "probe.cpp").write_bytes(source.encode())
    env = dict(
        os.environ,
        TMPDIR=str(work),
        ASCEND_OPP_PATH="tree",
        ASCEND_CUSTOM_OPP_PATH="tree/vendors/A:tree/vendors/B",
    )
    env.pop("ASCEND_HOME_PATH", None)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O0",
            "-fsanitize=undefined",
            "-fno-sanitize-recover",
            "probe.cpp",
            "-o",
            "probe",
        ],
        cwd=work,
        env=env,
        check=True,
    )
    output = subprocess.check_output(["./probe"], cwd=work, env=env, text=True)
    cases = {}
    for line in output.splitlines():
        version, case, *values = line.split()
        group = cases.setdefault(version, {})
        assert case not in group
        group[case] = [int(x) if x.isdigit() else x for x in values]
    return cases


def main():
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    expected = json.loads((HERE / "expected.json").read_bytes())
    got = run(args.repo.resolve(strict=True), args.work.resolve(), expected["inputs"])
    (args.work / "result.json").write_bytes((json.dumps(got, indent=2) + "\n").encode())
    if got != expected["results"]:
        raise SystemExit("Mismatch. Compare result.json with expected.json results.")
    print("PASS", got["paired"]["cases"][0], "paired cases and all directed checks")


if __name__ == "__main__":
    main()
