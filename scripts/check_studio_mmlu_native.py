"""Reconcile MMLU C200 outcomes without exporting answers or equating runtime stacks."""

from collections import Counter
import csv
import gzip
from hashlib import sha1, sha256
import io
import json
from pathlib import Path
import subprocess
import sys

from check_studio_mmlu_pairs import REV, BASE, check

A = "reports/mmlu-quality018-20261022/"
B = "reports/vllm-hust-midterm-20261019/"
P = B + "quality-regression/"
C = B + "m01-recovery/corrected-quality-20261025/summary.json"
RUNS = {
    "kvmat": "mmlu-quality-kvmat-r1",
    "microflow": "mmlu-quality-microflow-r1",
    "recovery": "m01-recovery-model-quality-r1",
}


def index(rows, ids):
    by = {r["case_id"]: r for r in rows}
    check(len(rows) == len(by) == len(ids) == len(set(ids)) and set(by) == set(ids))
    return by


def outcome(r):
    check(r["success"] is True and type(r["truncated"]) is type(r["correct"]) is bool)
    return [int(r["correct"]), int(r["truncated"])]


def audit(root):
    pins = {}
    repo = Path(__file__).resolve().parents[1]

    def read(path):
        raw = (root / path).read_bytes()
        oid = subprocess.check_output(
            ["git", "-C", repo, "rev-parse", REV + ":" + path], text=True
        ).strip()
        check(sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == oid)
        pins[path] = sha256(raw).hexdigest()
        return raw

    def load(path):
        return json.loads(read(path))

    sums = {
        line.split()[1][2:]: line.split()[0]
        for line in read(A + "SHA256SUMS").decode().splitlines()
    }
    read(A + "README.md")
    d = load(A + "quality018-completed-audit-r1.json")
    identity = load(A + "quality-input-identity-r1.json")
    release = load(A + "quality018-release-followup-r1.json")
    final = load(A + "quality018-finalization-r1.json")
    check(
        all(
            sums[name[len(A) :]] == pin
            for name, pin in pins.items()
            if not name.endswith("SHA256SUMS")
        )
    )
    check(
        d["release_followup_sha256"]
        == pins[A + "quality018-release-followup-r1.json"]
        == final["release_followup_sha256"]
    )
    check(d["finalization_sha256"] == pins[A + "quality018-finalization-r1.json"])
    check(
        d["original_all_devices_released"]
        is release["original_all_devices_released"]
        is False
    )
    check(
        d["eventual_release_verified"] is release["all_devices_released"] is True
        and release["original_controller_exit_code"] == 1
    )
    check(all(r["status"] == "passed" for r in (d, identity, release, final)))
    check(
        len(identity["files"]) == 7
        and all(f["matches_prior_plan"] is True for f in identity["files"])
    )
    ids = load(BASE.split("results/")[0] + "bench/materialized.200.cases.json")
    check([r["case_id"] for r in d["cases"]] == ids and len(ids) == 200)
    native = index(d["cases"], ids)
    subjects = {
        r["case_id"]: r["category"]
        for r in csv.DictReader(io.StringIO(gzip.decompress(read(BASE)).decode()))
    }
    check(
        len(subjects) == 12032
        and d["actual_runtime"] == dict(vllm="0.18.0", ascend="0.18.0")
    )
    check(
        all(
            r["unparsed"] is False and set(r["candidates"]) == set(RUNS.values())
            for r in native.values()
        )
    )
    base = [outcome(native[i]) for i in ids]
    check(
        d["counts"]
        == dict(
            total=200,
            completed=200,
            failed=0,
            correct=sum(x for x, _ in base),
            truncated=sum(y for _, y in base),
            unparsed=0,
        )
    )
    pairs = {key: load(P + key + "-pair.json") for key in ("kvmat", "microflow")}
    check(len({r["request_plan_sha256"] for r in pairs.values()}) == 1)
    original = None
    for key, r in pairs.items():
        check(r["engines"] == ["mmlu-quality-b0-r4", RUNS[key]])
        table = index(r["cases"], ids)
        dev = [int(table[i]["b0"] == table[i]["gold"]) for i in ids]
        check(sum(dev) == r["b0"]["correct"] and (original is None or original == dev))
        original = dev
        for i in ids:
            check(
                (table[i]["b1"] == table[i]["gold"])
                is native[i]["candidates"][RUNS[key]]["correct"]
            )
    candidates = {}
    for key, run in RUNS.items():
        (cmp,) = [r for r in d["comparisons"] if r["candidate_run"] == run]
        check(
            cmp["requests_byte_content_equivalent"]
            and cmp["scorer_identical"]
            and cmp["candidate_failed"] == 0
        )
        samples = [outcome(native[i]["candidates"][run]) for i in ids]
        changes = Counter(x[0] - y[0] for x, y in zip(samples, base, strict=True))
        check(
            (changes[1], changes[-1]) == (cmp["improved_cases"], cmp["regressed_cases"])
        )
        check(
            (sum(x for x, _ in samples), sum(y for _, y in samples))
            == (cmp["candidate_correct"], cmp["candidate_truncated"])
        )
        candidates[key] = samples
    finishes = load(P + "finish-breakdown.json")["runs"]
    (dev_finish,) = [
        r["finish_breakdown"] for r in finishes if r["run"] == "mmlu-quality-b0-r4"
    ]
    check(
        dev_finish["length"]["count"]
        == pairs["kvmat"]["b0"]["truncated"]
        == pairs["microflow"]["b0"]["truncated"]
    )
    check(sum(v["scorer_matches"] for v in dev_finish.values()) == sum(original))
    for key in pairs:
        (finish,) = [r["finish_breakdown"] for r in finishes if r["run"] == RUNS[key]]
        for k, flag in (("stop", 0), ("length", 1)):
            values = [v for v, t in candidates[key] if t == flag]
            check(finish[k] == dict(count=len(values), scorer_matches=sum(values)))
    corrected = load(C)
    q = corrected["quality"]
    check(
        q["B0"]["reused"]
        and q["B0"]["correct"] == d["counts"]["correct"]
        and all(r["total"] == 200 for r in q.values())
    )
    check(
        corrected["quality_output_limit"] == 8192
        and corrected["own_compute_output_limit"] == 256
    )
    return dict(
        revision=REV,
        files=pins,
        subjects=[subjects[i] for i in ids],
        native=base,
        development=original,
        candidates=candidates,
        corrected=q,
        runs=RUNS,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
