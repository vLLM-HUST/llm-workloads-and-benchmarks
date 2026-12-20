"""Check original SWE attempts, the same-patch recovery and the separate service cohort."""

from hashlib import sha1, sha256
import json
from pathlib import Path
import subprocess
import sys

from check_studio_project_five import REV

BASE = "reports/swe-native018-wave2-final-20261027/"
SERVICE = "reports/swe-bench-pro-real-agent-threeway128-1h-20261022-r2/"
RECOVERY = "reports/swe-protonmail-dependency-recovery-20261027/summary.json"


def require(ok):
    if not ok:
        raise ValueError("SWE quality evidence mismatch")


def same_patch(rows, recovery):
    matches = [r for r in rows if r["patch_sha256"] == recovery["patch_sha256"]]
    require(len(matches) == 1 and matches[0]["patch_bytes"] == recovery["patch_bytes"])
    require(
        matches[0]["official_resolved"] == 0
        and recovery["original_result"]["official"] is False
    )
    require(recovery["original_Agent_patch_reused"] and recovery["after_equals_graded"])
    require(
        recovery["Agent_attempts_added"]
        == recovery["model_requests_added"]
        == recovery["task_attempts_added"]
        == 0
    )
    require(recovery["derived_dependency_recovery_result"]["official"] is True)
    return matches[0]["run_id"]


def verify_row(row, doc):
    require(row["run_id"] == doc["run_id"] and row["official_denominator"] == 1)
    if "task_identity_sha256" in doc:
        require(row["task_identity_sha256"] == doc["task_identity_sha256"])
    require(
        all(
            row[k] == doc["agent"][k]
            for k in (
                "status",
                "model_calls",
                "agent_submitted",
                "elapsed_seconds",
                "patch_bytes",
                "patch_sha256",
            )
        )
    )
    require(doc["grading"]["official_result"] is bool(row["official_resolved"]))
    require(doc["budget"]["step_limit"] == 100 and doc["budget"]["max_tokens"] == 4096)
    require(row["agent_submitted"] == (row["status"] == "Submitted"))
    raw = row.get("raw_test_coverage") or {}
    audit = row.get("request_audit")
    attempts = rejected = None
    if audit:
        attempts, rejected = audit["attempts"], audit["rejected"]
        require(
            audit["successful_returns"] == row["model_calls"]
            and audit["http_retries"] == 0
        )
    elif "http_attempts" in raw:
        attempts, rejected = raw["http_attempts"], raw["context_rejections"]
        require(
            raw["successful_responses"] == row["model_calls"]
            and raw["http_retries"] == 0
        )
    if attempts is not None:
        require(attempts == row["model_calls"] + rejected)
    if row["status"] == "ContextWindowExceededError":
        require(rejected == 1 and not row["agent_submitted"])
    flags = [
        k
        for k in (
            "target_test_build_failed",
            "dependency_build_failed",
            "original_test_source_missing",
        )
        if raw.get(k)
    ]
    if row["confirmed_patch_application_failure"]:
        flags.append("patch_application_failed")
    if row["patch_application_evidence_limited"]:
        flags.append("application_uncertain")
    return dict(
        status=row["status"],
        submitted=row["agent_submitted"],
        calls=row["model_calls"],
        seconds=row["elapsed_seconds"],
        patch_bytes=row["patch_bytes"],
        flags=flags,
        original=row["official_resolved"],
        attempts=attempts,
        rejected=rejected,
    )


def export(root):
    repo = Path(__file__).resolve().parents[1]
    lines = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", REV, "--", "reports"], text=True
    )
    tree = {s.split("\t")[1]: s.split()[2] for s in lines.splitlines()}
    files = {}

    def load(path):
        require(
            path in tree
            and ".." not in Path(path).parts
            and path.startswith("reports/swe-")
        )
        raw = (root / path).read_bytes()
        require(sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == tree[path])
        files[path] = sha256(raw).hexdigest()
        return json.loads(raw)

    cat = load(BASE + "catalog.json")
    aggregate = load(BASE + "current-aggregate.json")
    require(aggregate["recovery_source"] == RECOVERY)
    rows = cat["entries"]
    require(
        len(rows)
        == len({r["task_identity_sha256"] for r in rows})
        == len({r["run_id"] for r in rows})
        == 29
    )
    recovered = same_patch(rows, load(RECOVERY))
    cases = []
    for r in rows:
        path = r["source"]
        doc = load(path)
        require(files[path] == r["source_sha256"])
        require(all(doc[k] == cat[k] for k in ("model", "vllm", "vllm_ascend")))
        cases.append(
            dict(verify_row(r, doc), source=path, recovered=r["run_id"] == recovered)
        )
    require(
        sum(r["original"] for r in cases)
        == cat["recorded_official_resolved"]
        == aggregate["original_official_positives"]
    )
    require(
        aggregate["positives_after_disclosed_recovery"]
        == cat["recorded_official_resolved"] + 1
    )
    require(
        cat["recorded_official_denominator"]
        == aggregate["recovery_denominator"]
        == len(cases)
    )
    require(cat["dataset_tasks"] == len(cases) + aggregate["unattempted_tasks"] == 731)
    report = load(SERVICE + "report.json")
    manifest = load(SERVICE + "manifest.json")
    require(manifest["report.json"] == files[SERVICE + "report.json"])
    require(
        report["quality_gate"] is False
        and report["complete_batch_makespan_claim"] is False
    )
    return dict(
        revision=REV,
        files=files,
        cases=cases,
        total=cat["dataset_tasks"],
        model=cat["model"],
        vllm=cat["vllm"],
        service_returns_sha256=manifest["data/normal-client-returns.csv.gz"],
        service_quality_gate=False,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    print(json.dumps(export(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
