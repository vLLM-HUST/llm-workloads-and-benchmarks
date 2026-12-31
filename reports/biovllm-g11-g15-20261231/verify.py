"""Offline reconstruction and independent checks of the pinned G11–G15 samples."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MEMBERS = ("input.json", "report.json", "summary.md", "seal.json")
# Explicit expectations for these nine single-config changes, not a general selector.
CHECKS = {
    "api": "protocol request_binding field_projection",
    "engine": "admission physical_batch cancel release",
    "backend": "physical_batch last_access release",
    "model": "quality field_projection reference",
    "harness": "dependencies sharing feedback cancel",
    "mod": "loaded_operation fallback field_projection quality",
    "access": "discovery_on_off authorization capability_expiry",
    "benchmark": "denominator timing_controls independent_replay",
    "topology": "clock_domains device_union release",
}


def digest(raw):
    return sha256(raw).hexdigest()


def encode(value):
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()


def expect(fn, expected, *args):
    try:
        result = fn(*args)
    except ValueError as exc:
        if expected == "ok" or str(exc) != expected:
            raise
        return
    assert expected == "ok", (fn.__name__, expected, "unexpected success")
    return result


def omitted_check(folder, report, role, product, audit):
    """Reseal one synthetic omission to test semantics after integrity succeeds."""
    (row,) = [r for r in report["components"] if r["changed"]]
    assert row["roles"] == [role] and report["identity_admitted"] is True
    required = CHECKS[role].split()
    for items in (row["select"], report["required_checks"], report["unverified"]):
        assert items == sorted(required), role
        items.remove(required[0])
    (folder / "report.json").write_bytes(encode(report))
    (folder / "summary.md").write_bytes(product.summary(report))
    path = folder / "seal.json"
    seal = json.loads(path.read_bytes())
    for name in seal["files"]:
        raw = (folder / name).read_bytes()
        seal["files"][name] = {"bytes": len(raw), "sha256": digest(raw)}
    path.write_bytes(encode(seal))
    test_pin = digest(path.read_bytes())
    audit.read_archive(folder, test_pin)
    expect(product.verify, "replay_mismatch", folder, test_pin)
    scope = audit.review(folder, test_pin)
    assert "role_specific_test_completeness" in scope["not_checked"]


def ready_controls(product, original):
    for keep in (None, 4, 6, 7):
        data = dict(
            original,
            events=[
                e
                for e in original["events"]
                if e["seq"] not in {4, 6, 7} or e["seq"] == keep
            ],
        )
        if keep is None:
            expect(product.trace, "wrong_ready_set", data)
        else:
            report = product.trace(data)
            assert report["counts"]["requests"] == 3
            assert not report["scope"]["full_cost"]
            assert report["resources"]["total_device_ns"] is None


def samples(product, audit, archive, pins):
    history, terminals = Counter(), Counter()
    seen = set()
    for group, size, refusals in (
        ("reports", 51, 0),
        ("identity", 17, 15),
        ("chronology", 15, 6),
    ):
        cases = pins[group]
        assert len(cases) == size
        assert sum(v["product"] != "ok" for v in cases.values()) == refusals
        for name, case in cases.items():
            path = f"{group}/{name}/"
            with TemporaryDirectory() as temp:
                folder = Path(temp)
                for member in MEMBERS:
                    (folder / member).write_bytes(archive.read(path + member))
                    seen.add(path + member)
                pin = case["pin"]
                mode, data, report = audit.read_archive(folder, pin)
                assert (case["product"] == "ok") == (case["review"] == "ok")
                expect(product.verify, case["product"], folder, pin)
                review = expect(audit.review, case["review"], folder, pin)
                if case["review"] == "ok":
                    assert not review["differences"]
                if group == "chronology" and name == "original-01":
                    ready_controls(product, data)
                if group != "reports":
                    continue
                if name == "cpu":
                    assert report["identity_admitted"] is False
                    missing = {
                        "api",
                        "backend",
                        "harness",
                        "benchmark",
                        "topology",
                        "mod",
                        "access",
                    }
                    assert len(report["blockers"]) == 15
                    for side in ("before", "after"):
                        assert {
                            b["role"]
                            for b in report["blockers"]
                            if b.get("side") == side and b["reason"] == "missing_role"
                        } == missing
                    assert {
                        "component": "engine",
                        "reason": "undeclared_change",
                    } in report["blockers"]
                elif name.startswith("toy-change-"):
                    omitted_check(
                        folder, report, name.removeprefix("toy-change-"), product, audit
                    )
                elif data.get("origin") == "historical":
                    assert (
                        mode == "trace"
                        and report["resources"]["total_device_ns"] is None
                    )
                    if name == "sdk":
                        assert report["resources"]["visible_union_ns"] == 117286925
                    history.update(
                        cases=1,
                        requests=len(data["requests"]),
                        calls=len(data["calls"]),
                        steps=sum(len(r["steps"]) for r in data["requests"]),
                        shared=report["counts"]["shared"],
                    )
                    terminals.update(r["terminal"] for r in report["requests"])
    assert {"cpu", "sdk", *("toy-change-" + role for role in CHECKS)} <= pins[
        "reports"
    ].keys()
    assert "original-01" in pins["chronology"]
    assert history == dict(cases=22, requests=67, calls=61, steps=72, shared=9), history
    assert terminals == dict(complete=58, failed=5, cancelled=3, timeout=1), terminals
    assert len(pins["reject"]) == 8
    for name, case in pins["reject"].items():
        path = f"reject/{name}.json"
        seen.add(path)
        raw = archive.read(path)
        assert digest(raw) == case["input_sha256"]
        expect(product.build, case["error"], "trace", raw)
    assert len(seen) == len(archive.infolist()) and seen == set(archive.namelist())
    return dict(
        history=history,
        terminals=terminals,
        cpu_blockers=15,
        sealed=51,
        former_chains=15,
        identity=17,
        invalid_inputs=8,
        coordinated_omissions=9,
        ready_controls=4,
    )


def main():
    if not (sys.flags.isolated and sys.flags.no_site) or sys.flags.optimize:
        raise SystemExit("Run with python -IBS, without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [
        str(args.wheel.resolve(strict=True) if args.wheel else ROOT / "src"),
        str(ROOT / "tests"),
    ]
    import bio_attribution_review as audit
    from vllm_hust_benchmark.bio_attribution import cli

    if args.wheel:
        assert Path(cli.__file__).is_relative_to(args.wheel.resolve())
    metadata = json.loads((HERE / "audit-summary.json").read_bytes())["samples"]
    archive = HERE / "samples.zip"
    raw = (HERE / "pins.json").read_bytes()
    assert digest(raw) == metadata["pins_sha256"]
    assert digest(archive.read_bytes()) == metadata["sha256"]
    with ZipFile(archive) as z:
        assert len(z.infolist()) == metadata["members"]
        assert sum(i.file_size for i in z.infolist()) == metadata["unpacked_bytes"]
        result = samples(cli, audit, z, json.loads(raw))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
