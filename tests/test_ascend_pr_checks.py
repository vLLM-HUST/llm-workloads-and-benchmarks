"""Verify the public projection against the redacted diagnostic evidence."""

import hashlib
import json
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/ascend-pr-checks-20270102"
SOURCE = ROOT / "website-publication/data/ascend-pr-checks-v1.json"
RUNS = json.loads((REPORT / "evidence.json").read_bytes())["runs"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probe_sha(name):
    meta = json.loads((REPORT / "evidence.json").read_bytes())["probe_sources"][name]
    raw = (REPORT / "probes" / (name + ".source")).read_bytes()
    lines = raw.split(b"\n")
    for n in meta.get("public_git_blob_lines", []):
        suffix = b"  # pragma: allowlist secret"
        assert lines[n - 1].endswith(suffix)
        lines[n - 1] = lines[n - 1].removesuffix(suffix)
    raw = b"\n".join(lines)
    if meta["restore_extra_lf"]:
        raw += b"\n"
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == meta["original_sha256"]
    return digest


def test_ascend_pr_publication():
    publication = json.loads(SOURCE.read_bytes())
    evidence = json.loads((REPORT / "evidence.json").read_bytes())
    for name in evidence["probe_sources"]:
        probe_sha(name)
    assert evidence["schema"] == "ascend-pr-evidence/v1"
    assert publication["schema"] == "ascend-pr-checks/v1"
    assert publication["date"] == evidence["date"]
    assert publication["category"] == "supplementary"
    assert publication["report"] == REPORT.relative_to(ROOT).as_posix()
    assert publication["evidence_sha256"] == sha(REPORT / "evidence.json")
    assert len(publication["checks"]) == 3
    assert {str(c["number"]) for c in publication["checks"]} == set(RUNS)
    for item in publication["checks"]:
        runs = RUNS[str(item["number"])]
        for arm in ("base", "head"):
            assert re.fullmatch("[a-f0-9]{40}", item[arm])
            assert item[arm] == runs[arm]["commit"]
        assert runs["base"]["blob"] != runs["head"]["blob"]
        for field in ("title", "method", "before", "after", "scope"):
            assert item[field]["zh"].strip() and item[field]["en"].strip()
    lines = (REPORT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    sums = {
        path: checksum for line in lines for checksum, path in [line.split("  ", 1)]
    }
    assert sums == {
        path.relative_to(ROOT).as_posix(): sha(path)
        for path in [
            SOURCE,
            REPORT / "evidence.json",
            REPORT / "README.md",
            *(REPORT / "probes").glob("*.source"),
        ]
    }


def test_installed_wheel_runs():
    runs = RUNS["12316"]
    base = runs["base"]
    head = runs["head"]
    assert base["wheel_sha256"] != head["wheel_sha256"]
    reference = base["cases"]["early"]
    extensions = []
    for run in (base, head):
        assert re.fullmatch("[a-f0-9]{64}", run["wheel_sha256"])
        assert run["probe_sha256"] == probe_sha("probe12316_import.py")
        assert any(path.endswith("/libcust_opapi.so") for path in run["files"])
        (extension,) = [
            v
            for p, v in run["files"].items()
            if "/vllm_ascend_C" in p and p.endswith(".so")
        ]
        extensions.append(extension)
        cases = run["cases"]
        assert set(cases) == {"bare", "late", "early"}
        assert cases["early"]["wheel_op_pass"]
        for name, case in cases.items():
            assert case["opp"] == [name == "early"] * 2 + [name != "bare"] * 2
            assert case["python_plugin_imported"] is False
            for field in (
                "device_name",
                "torch",
                "torch_npu",
                "python",
                "glibc",
                "seed",
                "inputs_sha256",
                "shape",
                "dtype",
                "atol",
                "rtol",
            ):
                assert case[field] == reference[field]
            assert case["wheel_op_pass"] is bool(
                case["rc"] == 0
                and case["call_markers"] == ["begin", "end"]
                and case["wheel_api_bound"]
                and case["dladdr_matches"]
                and case["numeric_ok"]
            )
            if case["numeric_ok"]:
                assert set(case["outputs"]) == {"x", "rstd", "y"}
                for name, output in case["outputs"].items():
                    assert output["sha256"] == reference["outputs"][name]["sha256"]
    assert extensions[0] != extensions[1]


def expected_vector(n):
    # Recompute exact little-endian FP32 reference bytes without Torch or an NPU.
    digest = hashlib.sha256()
    for i in range(n):
        value = (i % 257 - 128) / 8 + ((17 * i) % 509 - 254) / 16
        digest.update(struct.pack("<f", value))
    return {"n": n, "sha256": digest.hexdigest(), "max_abs": 0.0, "mismatches": 0}


def test_npu_controls():
    expected = [expected_vector(n) for n in (65536, 65539)]
    for pr, name, op in (
        ("15543", "native", "triton.jit.add"),
        ("15544", "torch_npu", "torch.add"),
    ):
        pair = RUNS[pr]
        for key in ("python", "versions", "kind"):
            assert pair["base"][key] == pair["head"][key]
        for arm in ("base", "head"):
            run = pair[arm]
            assert run["no_device"] is False
            control = run["cases"][name]
            assert control["operation"] == op
            assert control["device_name"] == pair["base"]["cases"][name]["device_name"]
            assert control["vectors"] == expected
            assert all(case["as_expected"] for case in run["cases"].values())


def test_gluon_fault_injection():
    for arm in ("base", "head"):
        cases = RUNS["15543"][arm]["cases"]
        native = cases["native"]
        assert native["native_gluon"] and not native["isolated_logger"]
        assert native["registered"] == "vllm_ascend.platform.NPUPlatform"
        assert not native["injected"]
        patched = arm == "head"
        for fault in ("absent_parent", "unusable_runtime"):
            row = cases[fault]
            assert row["available"] == (not patched and fault == "unusable_runtime")
            assert row["modules"]["triton.experimental.gluon"] == (
                "absent" if patched else "stub"
            )
        for fault in ("missing_gluon", "missing_experimental"):
            assert cases[fault]["available"]
            assert cases[fault]["modules"]["triton.experimental.gluon"] == "stub"
        for fault, error in (
            ("internal_dependency", "ModuleNotFoundError"),
            ("import_error", "ImportError"),
        ):
            assert cases[fault]["plugin_import"] is not patched
            if patched:
                assert cases[fault]["error"][0] == error


def test_cmake_discovery():
    for arm in ("base", "head"):
        cases = RUNS["15544"][arm]["cases"]
        for name in ("normal", "blocked"):
            row = cases[name]
            imports = row["imports"]
            assert all(not stage["pre"] for stage in imports)
            if name == "blocked" and arm == "base":
                assert row["configure_rc"] != 0 and row["blocked_as_expected"]
                assert imports[0]["blocked"] == ["torch"]
                continue
            assert row["configure_rc"] == 0 and row["discovery_verified"]
            assert row["torch_expected"] == row["detected_version"]
            assert row["prefix_matches"] and row["torch_config_matches"]
            assert [stage["stage"] for stage in imports] == ["prefix", "version"]
            for stage in imports:
                if arm == "head":
                    assert not stage["attempts"] and not stage["loaded"]
                else:
                    assert "torch" in stage["attempts"] and "torch" in stage["loaded"]


def test_cmake_compiled_extension():
    pair = RUNS["15544"]
    base, head = (pair[arm]["compiled_extension"] for arm in ("base", "head"))
    assert base["extension_sha256"] != head["extension_sha256"]
    x = hashlib.sha256()
    for i in range(127 * 1024):
        x.update(struct.pack("<f", (i % 53 - 25) / 16))
    gamma = hashlib.sha256()
    for i in range(1024):
        gamma.update(struct.pack("<f", (i % 37 - 17) / 32))
    for op in (base, head):
        assert op["x"] == x.hexdigest() and op["gamma"] == gamma.hexdigest()
        assert op["operator"] == "torch.ops._C_ascend.npu_gemma_rms_norm"
        assert op["device_name"] == pair["base"]["cases"]["torch_npu"]["device_name"]
        assert op["shape"] == op["y"]["shape"] == [127, 1024]
        assert op["rstd"]["shape"] == [127, 1]
        assert op["dtype"] == "float32" and op["eps"] == 1e-6
        assert op["atol"] == op["rtol"] == 1e-5
        for key in ("y", "rstd"):
            assert op[key]["sha256"] == base[key]["sha256"]
            assert 0 <= op[key]["max_abs"] <= op["atol"]


def test_install_priority_and_package_results():
    evidence = json.loads((REPORT / "evidence.json").read_bytes())
    assert len(evidence["cross_checks"]) == 19 and all(
        evidence["cross_checks"].values()
    )
    runs = RUNS["12316"]
    reference = runs["base"]["cases"]["early"]
    expected = {k: r["sha256"] for k, r in reference["outputs"].items()}
    kernels = []
    for arm in ("base", "head"):
        run = runs[arm]
        patched = arm == "head"
        assert run["installation"]["wheel_sha256"] == run["wheel_sha256"]
        assert run["installation"]["verified_members"] == 2179
        kernels.append({k: v for k, v in run["files"].items() if k.endswith(".o")})
        assert len(kernels[-1]) == run["matching_kernel_objects"] == 3
        cases = run["cases"]
        assert cases["late"]["wheel_op_pass"] is patched
        assert not cases["bare"]["wheel_op_pass"]
        for name, case in cases.items():
            bound = patched or name == "early"
            assert case["wheel_api_bound"] == case["dladdr_matches"] == bound
            symbols = case["symbol_observations"]
            assert set(symbols) == {
                "aclnnAddRmsNormBias",
                "aclnnAddRmsNormBiasGetWorkspaceSize",
            }
            assert all(
                sym["selected_packaged_library"] == bound for sym in symbols.values()
            )
            if not case["numeric_ok"]:
                assert case["error_kind"] == ("EZ1009" if patched else "symbol_lookup")
        priority = run["priority"]
        assert priority["wheel_sha256"] == run["wheel_sha256"]
        assert priority["probe_sha256"] == probe_sha("probe12316_priority.py")
        assert priority["copy"]["files"] == priority["copy"]["wheel_files"] == 948
        assert (
            priority["copy"]["all_copied_files_verified"]
            and priority["copy"]["all_wheel_members_verified"]
        )
        assert priority["late_registration_verified"] and priority["markers_complete"]
        assert priority["pass"] is patched
        assert priority["inputs_sha256"] == reference["inputs_sha256"]
        if patched:
            assert priority["selected"] == "explicit_copy"
            assert priority["output_sha256"] == expected
            assert set(priority["symbols"]) == set(
                cases["early"]["symbol_observations"]
            )
            assert all(
                sym["first_provider"] == sym["first_handle"] == "explicit_copy"
                and sym["dladdr_matches"]
                for sym in priority["symbols"].values()
            )
        else:
            assert priority["error_kind"] == "symbol_lookup"
        for name in ("bare", "early"):
            row = run["package"][name]
            assert row["packaged_api_mapped"] == cases[name]["wheel_api_bound"]
            assert row["inputs_sha256"] == reference["inputs_sha256"]
            assert row["passed"] == (name == "early")
            assert row["extension_sha256"] in run["files"].values()
            if row["passed"]:
                assert {k: row[k] for k in expected} == expected
            else:
                assert row["error_kind"] == cases[name]["error_kind"]
    assert kernels[0] == kernels[1]
