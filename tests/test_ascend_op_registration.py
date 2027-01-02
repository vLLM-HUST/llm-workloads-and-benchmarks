"""Check the diagnostic against the archived wheel run and its published projection."""

import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/ascend-op-registration-20270102"
PUBLIC = ROOT / "website-publication/data/ascend-op-registration-v1.json"
PRIOR = ROOT / "website-publication/data/ascend-pr-checks-v1.json"
PRIOR_EVIDENCE = ROOT / "reports/ascend-pr-checks-20270102/evidence.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def test_registration_projection():
    evidence = read(REPORT / "evidence.json")
    original = read(PRIOR)
    (prior,) = [row for row in original["checks"] if row["number"] == 12316]
    data = read(PUBLIC)
    assert data["schema"] == "ascend-op-registration/v1"
    assert evidence["schema"] == "ascend-op-registration-evidence/v1"
    assert data["category"] == evidence["category"] == "supplementary"
    assert data["report"] == REPORT.relative_to(ROOT).as_posix()
    assert data["prior_head"] == evidence["prior_head"] == prior["head"]
    assert data["number"] == evidence["number"] == 12316
    assert data["date"] == evidence["date"]
    assert data["prior_sha256"] == evidence["prior_sha256"] == digest(PRIOR)
    assert original["evidence_sha256"] == digest(PRIOR_EVIDENCE)
    assert data["evidence_sha256"] == digest(REPORT / "evidence.json")
    for lang in ("zh", "en"):
        for field in ("method", "finding", "scope"):
            assert data[field][lang].strip()
        assert data["cases"]
        for row in data["cases"]:
            assert row["label"][lang].strip() and row["result"][lang].strip()


def test_probes_and_checksums():
    evidence = read(REPORT / "evidence.json")
    for name, meta in evidence["probes"].items():
        raw = (REPORT / "probes" / (name + ".source")).read_bytes()
        if name == "isolated.py":
            raw = raw.replace(b"  # pragma: allowlist secret\n", b"\n", 1)
        raw += b"\n" * meta["extra_lf"]
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
    checks = (REPORT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    expected = {k: v for line in checks for v, k in [line.split("  ", 1)]}
    assert expected == {
        f.relative_to(ROOT).as_posix(): digest(f)
        for f in [
            PUBLIC,
            REPORT / "README.md",
            REPORT / "evidence.json",
            *(REPORT / "probes").glob("*.source"),
        ]
    }


def test_registration_matrix():
    evidence = read(REPORT / "evidence.json")
    prior = read(PRIOR_EVIDENCE)["runs"]["12316"]["head"]
    control = prior["cases"]["early"]
    assert control["wheel_op_pass"]
    assert evidence["head"] == read(PUBLIC)["head"] != prior["commit"]
    for lang in ("en", "zh"):
        assert (
            evidence["head"][:8] in read(PUBLIC)["method"][lang]
            and prior["commit"][:8] in read(PUBLIC)["method"][lang]
        )
    assert evidence["arms"]["previous"]["commit"] == prior["commit"]
    assert evidence["arms"]["current"]["commit"] == evidence["head"]
    assert (
        evidence["arms"]["previous"]["extension_sha256"]
        != evidence["arms"]["current"]["extension_sha256"]
    )
    expected = {
        "previous": "bare late api impl no_index after_device after_copy after_add registered_add warm_late warm_early package early copy retry",
        "current": "bare package early empty override warm warm_package removed torchlib",
    }
    for arm, data in evidence["arms"].items():
        assert set(data["cases"]) == set(expected[arm].split())
        for key in ("summary_sha256", "extension_sha256", "api_sha256", "index_sha256"):
            assert re.fullmatch("[a-f0-9]{64}", data[key])
        for name, case in data["cases"].items():
            assert case["rc"] == 0 and case["passed"] != case["ez1009"]
            assert case["inputs"] == control["inputs_sha256"]
            for when in ("before", "after", "call"):
                assert case[when]["synced"]
            if case["passed"]:
                assert case["phase"] == "done"
                for new, old in (("y", "y"), ("rstd", "rstd"), ("residual", "x")):
                    result = case["outputs"][new]
                    assert result["sha256"] == control["outputs"][old]["sha256"]
                    assert result["max_abs"] == control["outputs"][old]["max_abs"]
            else:
                assert case["error"] == "runtime" and not case["outputs"]
                assert case["phase"] == ("retry" if name == "retry" else "call")
        assert data["cases"]["early"]["passed"]
    prev = evidence["arms"]["previous"]["cases"]
    current = evidence["arms"]["current"]["cases"]
    assert (
        prev["bare"]["before"]["entries"] is None
        and prev["bare"]["call"]["entries"] is None
    )
    assert {name for name, row in prev.items() if row["ez1009"]} == {
        "bare",
        "api",
        "no_index",
        "package",
        "retry",
    }
    assert prev["impl"]["passed"] and set(prev["impl"]["api"]) == {"installed", "other"}
    assert prev["no_index"]["copy_files"] == prev["copy"]["copy_files"] - 1
    assert prev["copy"]["copy_files"] == evidence["arms"]["previous"]["vendor_files"]
    assert current["bare"]["before"]["entries"] is None
    assert current["empty"]["before"]["entries"] == ["empty"]
    assert current["override"]["call"]["entries"] == ["copy"]
    assert current["removed"]["call"]["entries"] is None
    assert current["torchlib"]["after"]["entries"] is None


def test_explicit_priority_and_bindings():
    evidence = read(REPORT / "evidence.json")
    wheel = evidence["arms"]["current"]["installation"]
    priority = evidence["priority"]
    checks = evidence["bindings"]
    assert checks["wheel_sha256"] == priority["wheel_sha256"] == wheel["wheel_sha256"]
    assert (
        priority["probe_sha256"]
        == evidence["adapted"]["registered_priority.py"]["sha256"]
    )
    assert (
        checks["probe_sha256"] == evidence["adapted"]["registered_import.py"]["sha256"]
    )
    assert (
        priority["pass"]
        and priority["explicit_priority_verified"]
        and priority["markers_complete"]
    )
    assert priority["copy"]["files"] == evidence["arms"]["current"]["vendor_files"]
    assert (
        priority["copy"]["all_copied_files_verified"]
        and priority["copy"]["all_wheel_members_verified"]
    )
    assert all(priority["early_control"]["same_output_bits"].values())
    assert set(checks["cases"]) == {"bare", "late", "early"}
    symbols = {"aclnnAddRmsNormBias", "aclnnAddRmsNormBiasGetWorkspaceSize"}
    assert set(priority["symbols"]) == symbols
    for receipt in priority["symbols"].values():
        assert receipt["first_handle"] == receipt["first_provider"] == "explicit_copy"
        assert receipt["dladdr_matches"]
    for case in checks["cases"].values():
        assert case["call_markers"] == ["begin", "end"]
        assert (
            case["wheel_op_pass"]
            and case["numeric_ok"]
            and case["auto_registration_last"]
        )
        assert not case["python_plugin_imported"]
        assert case["inputs_sha256"] == priority["inputs_sha256"]
        assert set(case["symbol_receipts"]) == symbols
        for item in case["symbol_receipts"].values():
            assert item["binding_seen"] and item["dladdr_matches"]
        for src, dst in (("x", "residual"), ("y", "y"), ("rstd", "rstd")):
            assert (
                case["outputs"][src]["sha256"]
                == evidence["arms"]["current"]["cases"]["early"]["outputs"][dst][
                    "sha256"
                ]
            )


def test_precision_pairs():
    pairs = read(REPORT / "evidence.json")["precision"]
    previous, current = (pairs[k]["cases"] for k in ("previous", "current"))
    assert len(previous) == len(current) == 13
    expected = {
        (dtype, m, n)
        for dtype in ("torch.bfloat16", "torch.float16", "torch.float32")
        for m, n in ((1, 8), (1000, 128), (128, 7168), (1000, 15000))
    }
    expected.add(("torch.float16", 77, 3000))
    assert {(item["dtype"], *item["shape"]) for item in current} == expected
    for base, head in zip(previous, current, strict=True):
        assert (base["shape"], base["dtype"]) == (head["shape"], head["dtype"])
        assert base["inputs"] == head["inputs"] and len(base["inputs"]) == 4
        assert base["tolerance"] == head["tolerance"]
        assert set(base["outputs"]) == set(head["outputs"]) == {"y", "rstd", "residual"}
        for key in ("y", "rstd", "residual"):
            before = base["outputs"][key]
            after = head["outputs"][key]
            assert re.fullmatch("[a-f0-9]{64}", before["sha256"])
            assert before == after
        for case in (base, head):
            assert case["kernel_round"]["failures"] == case["outputs"]["y"]["failures"]
            assert (
                not case["outputs"]["rstd"]["failures"]
                and not case["outputs"]["residual"]["failures"]
            )
            for ref in ["kernel_round", "single_round", "reported_rstd"] + (
                ["full_sum", "full_sum_reported_rstd"]
                if case["dtype"] == "torch.bfloat16"
                else []
            ):
                assert 0 <= case[ref]["failures"] <= case[ref]["unequal"]
                assert case[ref]["unequal"] <= case["shape"][0] * case["shape"][1]


def test_old_index_trace_and_host_checks():
    data = read(REPORT / "evidence.json")
    previous = data["index_trace"]["previous"]
    cases = data["arms"]["previous"]["cases"]
    assert set(previous["cases"]) == {"late", "bare", "impl", "retry", "after_add"}
    for name, item in previous["cases"].items():
        assert re.fullmatch("[a-f0-9]{64}", item["log_sha256"])
        assert item["registry_scans"] == 1
        assert item["built_in"] == 6 and item["default"] == 1
        missing = name in {"bare", "retry"}
        assert cases[name]["ez1009"] == missing
        assert (
            item["custom_index"] == item["add_rms_norm_bias_config"] == int(not missing)
        )
        assert item["reports_ez1009"] == (2 if name == "retry" else int(missing))
    assert cases["retry"]["first_ez"] and cases["retry"]["retry"]["entries"] == [
        "installed"
    ]
    assert set(data["previous_probe"]["rerun_with_published_probe"]) == {
        "warm_late",
        "warm_early",
    }
    for name in data["previous_probe"]["rerun_with_published_probe"]:
        assert "api_after_warmup" in cases[name]
    assert data["previous_probe"]["sha256"] != data["probes"]["isolated.py"]["sha256"]
    old = read(PRIOR_EVIDENCE)["runs"]["12316"]["head"]
    assert (
        old["wheel_sha256"] == data["arms"]["previous"]["installation"]["wheel_sha256"]
    )
    for files in (old["files"], data["bindings"]["files"]):
        assert previous["objects"] == {
            Path(k).name: v for k, v in files.items() if k.endswith(".o")
        }
    assert sum(map(len, data["cpu"]["lookup_results"].values())) == 49
    assert set(data["cpu"]["environment_passed"]) == {
        "missing_impl",
        "default_before_packaged",
        "empty",
        "explicit",
        "absent",
        "symlink_first",
        "dedup",
        "no_defaults",
        "colon",
    }
    assert set(data["probes"]) == {"isolated.py", "precision.py", "adapt.py"}
    for item in data["adapted"].values():
        original = PRIOR_EVIDENCE.parent / "probes" / (item["from_report"] + ".source")
        assert digest(original) == item["source_sha256"]
        assert item["extra_lf"] in (0, 1)


def test_registration_regression_and_rounding_diagnostics():
    evidence = read(REPORT / "evidence.json")
    assert evidence["regression"]["previous"]["failure"] == "EZ1009"
    assert (
        evidence["regression"]["previous"]["log_sha256"]
        == evidence["index_trace"]["previous"]["regression"]["sha256"]
    )
    assert evidence["regression"]["current"]["passed"]
    for name in ("previous", "current"):
        record = evidence["arms"][name]
        install = record["installation"]
        assert install["verified_members"] == 2179
        assert re.fullmatch("[a-f0-9]{64}", install["wheel_sha256"])
        precision = evidence["precision"][name]["cases"]
        assert sum(i["shape"][0] * i["shape"][1] for i in precision) == 48_367_536
        assert sum(i["single_round"]["failures"] for i in precision) == 104
        assert sum(i["kernel_round"]["failures"] for i in precision) == 758
        assert sum(i["reported_rstd"]["failures"] for i in precision) == 641
        # Diagnostic replay uses a measured output. It is not an independent reference.
        for row in precision:
            alternative = row["dtype"] == "torch.bfloat16" and row["shape"] == [
                128,
                7168,
            ]
            key = "full_sum_reported_rstd" if alternative else "reported_rstd"
            assert row[key]["unequal"] == 0
    old = evidence["precision"]["previous"]
    assert old == evidence["precision"]["current"]
    assert [
        x["shape"]
        for k, x in zip(old["tiling_keys"], old["cases"], strict=True)
        if k == 30
    ] == [[128, 7168]]
    raw = (REPORT / "evidence.json").read_text(encoding="utf-8")
    assert not re.search(r"(?i)(?:/home/|/tmp/|/mnt/|/root/|[a-z]:\\\\|npu:\d+)", raw)
    assert not re.search(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)", raw)


def test_current_installation_and_trace():
    evidence = read(REPORT / "evidence.json")
    previous, current = [evidence["arms"][k] for k in ("previous", "current")]
    assert previous["index_sha256"] == current["index_sha256"]
    assert previous["api_sha256"] != current["api_sha256"]
    assert previous["vendor_files"] == current["vendor_files"] == 948
    for key, values in (("before", previous), ("after", current)):
        if key == "before":
            files = read(PRIOR_EVIDENCE)["runs"]["12316"]["head"]["files"]
        else:
            files = evidence["bindings"]["files"]
        assert values["extension_sha256"] in files.values()
        assert values["api_sha256"] in files.values()
    trace = evidence["index_trace"]["current"]
    assert trace["objects"] == evidence["index_trace"]["previous"]["objects"]
    assert (
        trace["regression"]["sha256"] == evidence["regression"]["current"]["log_sha256"]
    )
    assert trace["regression"]["passed"]
    for name, entry in trace["cases"].items():
        assert current["cases"][name]["passed"]
        assert entry["custom_index"] == entry["add_rms_norm_bias_config"] == 1
        assert entry["reports_ez1009"] == 0
        assert (
            entry["registry_scans"] == 1
            and entry["default"] == 2
            and entry["built_in"] == 6
        )
    cases = current["cases"]
    assert {k for k, case in cases.items() if case["ez1009"]} == {"removed", "torchlib"}
    for name in (
        "bare",
        "package",
        "warm",
        "warm_package",
        "empty",
        "override",
        "removed",
    ):
        assert cases[name]["after"]["entries"][-1] == "installed"
    assert cases["early"]["before"] == cases["early"]["after"] == cases["early"]["call"]
