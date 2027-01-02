"""Verify the startup measurements and their link to the earlier wheel diagnostics."""

import hashlib
from collections import Counter
from statistics import median
import sys
import subprocess
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/ascend-op-startup-20270102"
PUBLIC = ROOT / "website-publication/data/ascend-op-startup-v1.json"
PRIOR = ROOT / "website-publication/data/ascend-op-registration-v1.json"
PRIOR_EVIDENCE = ROOT / "reports/ascend-op-registration-20270102/evidence.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def test_startup_publication():
    evidence = read(REPORT / "evidence.json")
    previous = read(PRIOR)
    data = read(PUBLIC)
    assert data["schema"] == "ascend-op-startup/v1"
    assert evidence["schema"] == "ascend-op-startup-evidence/v1"
    assert data["category"] == evidence["category"] == "supplementary"
    assert data["report"] == REPORT.relative_to(ROOT).as_posix()
    assert data["number"] == evidence["number"] == 12316
    assert data["date"] == evidence["date"]
    assert data["prior_sha256"] == evidence["prior_sha256"] == digest(PRIOR)
    assert data["prior_head"] == evidence["prior_head"] == previous["head"]
    assert data["head"] == evidence["head"] and re.fullmatch(
        "[a-f0-9]{40}", data["head"]
    )
    assert previous["evidence_sha256"] == digest(PRIOR_EVIDENCE)
    assert data["evidence_sha256"] == digest(REPORT / "evidence.json")
    for lang in ("zh", "en"):
        for name in ("method", "finding", "scope"):
            assert data[name][lang].strip()
        assert data["cases"]
        for item in data["cases"]:
            assert item["label"][lang].strip() and item["result"][lang].strip()


def test_startup_archive_integrity():
    evidence = read(REPORT / "evidence.json")
    assert evidence["probes"]
    for name, info in evidence["probes"].items():
        raw = (REPORT / "probes" / (name + ".source")).read_bytes()
        lines = raw.split(b"\n")
        for position in info.get("digest_lines", []):
            suffix = b"  # pragma: allowlist secret"
            assert lines[position - 1].endswith(suffix)
            lines[position - 1] = lines[position - 1].removesuffix(suffix)
        restored = b"\n".join(lines) + b"\n" * info["extra_lf"]
        assert hashlib.sha256(restored).hexdigest() == info["sha256"]
    checks = (REPORT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    expected = {k: v for line in checks for v, k in [line.split("  ", 1)]}
    assert len(checks) == len(expected) == len(evidence["probes"]) + 4
    assert expected == {
        f.relative_to(ROOT).as_posix(): digest(f)
        for f in [
            PUBLIC,
            REPORT / "summarize.py",
            REPORT / "README.md",
            REPORT / "evidence.json",
            *(REPORT / "probes").glob("*.source"),
        ]
    }


def test_control_installations_and_records():
    data = read(REPORT / "evidence.json")
    prior = read(PRIOR_EVIDENCE)
    first = read(ROOT / "reports/ascend-pr-checks-20270102/evidence.json")
    wheels = data["wheels"]
    previous = {
        "base": first["runs"]["12316"]["base"],
        "prev": prior["arms"]["previous"],
        "head": prior["arms"]["current"],
    }
    for arm, expected in previous.items():
        actual = wheels[arm]
        assert actual["commit"] == expected["commit"]
        for item, value in actual["installation"].items():
            assert value == expected["installation"][item]
        assert actual["objects"] == prior["index_trace"]["current"]["objects"]
    assert (
        data["probes"]["once.patch"]["sha256"] == data["source_build"]["patch_sha256"]
    )
    assert (
        data["vendor_inventory"]["W"]["index_sha256"] == wheels["head"]["index_sha256"]
    )
    assert data["vendor_inventory"]["overlap"] == {
        "top_level_keys": 0,
        "defined_aclnn": 0,
    }
    assert data["head"] == data["prior_head"] == wheels["head"]["commit"]
    reference = prior["arms"]["current"]["cases"]["bare"]
    records = data["records"]
    assert len(records) == 78
    assert len(set(data["runtimes"].values())) == 3
    for record in records:
        assert record["inputs"] == reference["inputs"]
        for n, key in enumerate(("y", "rstd", "residual")):
            assert record["outputs"][n] == reference["outputs"][key]["sha256"]
            assert record["errors"][n] == reference["outputs"][key]["max_abs"]
        library = record["arm"].split("_")[0]
        if library in ("base", "prev", "head"):
            library = "system"
        assert record["runtime"] == data["runtimes"][library]
        assert re.fullmatch("[a-f0-9]{64}", record["runtime"])
        assert record["repeat"] == 50
    original = "".join(json.dumps(row) + "\n" for row in records).encode()
    assert hashlib.sha256(original).hexdigest() == data["records_sha256"]


def test_block_design_and_paired_metrics():
    data = read(REPORT / "evidence.json")
    stats = data["statistics"]
    assert stats["blocks"] == list(range(1, 13)) and stats["excluded_warmup_block"] == 0
    assert stats["bootstrap"]["draws"] == 20000
    assert stats["bootstrap"]["seed"] == 20270102
    permutations = []
    grouped = {}
    for block in range(13):
        rows = [r for r in data["records"] if r["block"] == block]
        assert [r["position"] for r in rows] == list(range(1, 7))
        assert {r["arm"] for r in rows} == set(stats["arms"])
        if block:
            permutations.append([r["arm"] for r in rows])
            grouped[block] = {r["arm"]: r for r in rows}
    neighbors = Counter(
        (a, b) for order in permutations for a, b in zip(order, order[1:])
    )
    assert len(neighbors) == 30 and set(neighbors.values()) == {2}
    for arm in stats["arms"]:
        assert sorted(order.index(arm) for order in permutations) == sorted(
            list(range(6)) * 2
        )
    public = read(PUBLIC)["comparisons"]
    main = (
        "head_auto-base_manual",
        "head_manual-base_manual",
        "head_auto-head_manual",
        "once_auto-stock_auto",
    )
    assert [row["pair"] for row in public] == list(main)
    for row in public:
        pair = stats["paired"][row["pair"]]
        assert all(row["label"][lang].strip() for lang in ("zh", "en"))
        assert set(row["values"]) == {
            "ready",
            "extension",
            "first",
            "extension_plus_first",
            "repeat_mean",
        }
        for key, result in row["values"].items():
            assert result == [pair[key]["median_ms"], *pair[key]["ci95_ms"]]
    assert set(stats["paired"]) == {
        *main,
        "stock_auto-head_auto",
        "head_manual-prev_manual",
    }
    for name, estimates in stats["paired"].items():
        left, right = name.split("-")
        assert (
            sum(order.index(left) < order.index(right) for order in permutations) == 6
        )
        for metric, field in {
            "ready": "launch_ns",
            "extension": "extension_ns",
            "first": "first_ns",
            "repeat_mean": "repeat_total_ns",
        }.items():
            divisor = 50 if metric == "repeat_mean" else 1
            changes = [
                (g[left][field] - g[right][field]) / (divisor * 1e6)
                for g in grouped.values()
            ]
            assert all(
                abs(x - y) < 1e-9
                for x, y in zip(
                    changes, estimates[metric]["block_deltas_ms"], strict=True
                )
            )
            assert abs(median(changes) - estimates[metric]["median_ms"]) < 1e-9
    subprocess.run(
        [sys.executable, "-B", str(REPORT / "summarize.py"), "--check"], check=True
    )


def test_independent_instrumentation():
    evidence = read(REPORT / "evidence.json")
    local = evidence["local_index"]
    rows = local["records"]
    assert [r["block"] for r in rows] == list(range(13))
    assert len({r["runtime"] for r in rows}) == 1
    assert rows[0]["runtime"] not in evidence["runtimes"].values()
    for row in rows:
        assert row["outputs"] == evidence["reference"]["outputs"]
    for name in ("default", "duplicate", "wheel", "builtin"):
        values = [r[name + "_ns"] for r in rows[1:]]
        expected = local["statistics"][name]
        assert median(values) / 1e6 == expected["median_ms"]
        assert [min(values) / 1e6, max(values) / 1e6] == expected["range_ms"]


def test_vendor_priority_and_precision():
    data = read(REPORT / "evidence.json")
    expected = {
        "system": "W",
        "forward": "A",
        "reverse": "B",
        "explicit": "E",
        "mixed": "B",
        "wheel_first": "W",
        "missing": "W",
    }
    expected.update(retry="W", alias="E")
    checks = {}
    for group in data["vendor_checks"]:
        for row in group["records"]:
            case = row["case"]
            build = row["build"]
            key = (build, case)
            assert key not in checks
            checks[key] = row
            target = expected[case]
            assert row["expected"] == target
            assert set(row["kernel"]) == {target}
            assert set(row["api"]) == {
                "aclnnAddRmsNormBias",
                "aclnnAddRmsNormBiasGetWorkspaceSize",
            }
            for owners in row["api"].values():
                assert owners == [target, target]
            lib = "system" if build == "head" else build
            assert row["runtime"] == data["runtimes"][lib]
            assert row["outputs"] == data["reference"]["outputs"]
    for build in ("head", "stock", "once"):
        for case in expected:
            assert (build, case) in checks
        row = checks[build, "system"]
        assert row["indexes"].count("D") == (1 if build == "once" else 2)
    prior = read(PRIOR_EVIDENCE)
    assert set(data["precision"]) == {"factory", "stock", "once"}
    for run in data["precision"].values():
        assert run["cases"] == prior["precision"]["current"]["cases"]
        assert run["source_sha256"] == prior["precision"]["current"]["source_sha256"]
        assert len(run["cases"]) == 13
        assert all(
            set(item["outputs"]) == {"y", "rstd", "residual"} for item in run["cases"]
        )

    expected_indexes = {
        "system": ("DWD", "DW"),
        "forward": ("ABWAB", "ABW"),
        "reverse": ("BAWBA", "BAW"),
        "explicit": ("EAB", "EAB"),
        "mixed": ("BEAB", "BEA"),
        "wheel_first": ("WAB", "WAB"),
        "missing": ("WAB", "WAB"),
        "retry": ("WAB", "WAB"),
        "alias": ("EAB", "EAB"),
    }
    for (build, case), row in checks.items():
        expected_index = expected_indexes[case][int(build == "once")]
        for field in ("attempts", "indexes"):
            sequence = "".join(v for v in row[field] if not v.startswith("ops_"))
            if field == "attempts" and case in ("retry", "missing"):
                assert sequence == ("MWMAB" if case == "retry" else "MWAB")
            else:
                assert sequence == expected_index
            assert [v for v in row[field] if v.startswith("ops_")] == [
                "ops_math",
                "ops_nn",
                "ops_cv",
                "ops_transformer",
                "ops_oam",
                "ops_legacy",
            ]
    assert len(checks) == 27
    for run in data["precision"].values():
        cases = run["cases"]
        assert sum(item["shape"][0] * item["shape"][1] for item in cases) == 48367536
        assert sum(item["single_round"]["failures"] for item in cases) == 104
        assert sum(item["kernel_round"]["failures"] for item in cases) == 758
        assert all(
            item["outputs"][key]["failures"] == 0
            for item in cases
            for key in ("rstd", "residual")
        )


def test_raw_run_hashes():
    data = read(REPORT / "evidence.json")
    for group in [
        *data["vendor_checks"],
        data["local_index"],
        data["path_checks"],
        data["historical_vendor_checks"],
    ]:
        lines = "".join(json.dumps(row) + "\n" for row in group["records"])
        assert hashlib.sha256(lines.encode()).hexdigest() == group["source_sha256"]
    for run in data["precision"].values():
        source = json.dumps(run["cases"], indent=2) + "\n"
        assert hashlib.sha256(source.encode()).hexdigest() == run["source_sha256"]


def test_prior_vendor_selection():
    data = read(REPORT / "evidence.json")
    current = {
        (v["build"], v["case"]): v
        for group in data["vendor_checks"]
        for v in group["records"]
    }
    prior = data["historical_vendor_checks"]["records"]
    assert len(prior) == 8
    assert {(v["build"], v["case"]) for v in prior} == {
        (build, case)
        for build in ("prev", "base")
        for case in ("forward", "reverse", "explicit", "mixed")
    }
    for v in prior:
        row = current["head", v["case"]]
        for key in ("api", "expected", "runtime", "outputs"):
            assert v[key] == row[key]
        assert set(v["kernel"]) == set(row["kernel"])


def test_path_admission():
    data = read(REPORT / "evidence.json")
    rows = data["path_checks"]["records"]
    assert len(rows) == 6
    assert {(r["build"], r["case"]) for r in rows} == {
        (a, b) for a in ("head", "stock", "once") for b in ("symlink", "dotted")
    }
    for r in rows:
        valid = int(r["case"] == "dotted")
        assert r["valid"] == r["alias"] == valid
        assert r["skipped"] == 1 - valid
        assert r["normal"] == r["first"] == r["second"] == 1
        assert r["outputs"] == data["reference"]["outputs"]
        build = "system" if r["build"] == "head" else r["build"]
        assert r["runtime"] == data["runtimes"][build]
