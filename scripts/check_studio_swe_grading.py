"""Check named-test counts against the original SWE task outcomes, before recovery."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from check_studio_swe_quality import BASE, export, require


def coverage(grading):
    require(grading["model_calls"] == 0 and type(grading["official_result"]) is bool)
    if "official_test_coverage" not in grading:
        require("independently_recomputed_official_rule" not in grading)
        return None
    tests = grading["official_test_coverage"]
    require(set(tests) == {"fail_to_pass", "pass_to_pass"})
    for counts in tests.values():
        require(set(counts) == {"expected", "passed", "not_passed", "missing"})
        require(all(type(v) is int and v >= 0 for v in counts.values()))
        require(counts["passed"] + counts["not_passed"] == counts["expected"])
        require(counts["missing"] <= counts["not_passed"])
    require(tests["fail_to_pass"]["expected"] > 0)
    passed = all(t["not_passed"] == 0 for t in tests.values())
    require(
        grading["official_result"] is passed
        and grading["independently_recomputed_official_rule"] is passed
    )
    return tests


def audit(root):
    data = export(root)

    def read(path):
        raw = (root / path).read_bytes()
        require(sha256(raw).hexdigest() == data["files"][path])
        return json.loads(raw)

    tasks = []
    for row, case in zip(
        read(BASE + "catalog.json")["entries"], data["cases"], strict=True
    ):
        require(
            row["source"] == case["source"] and row["official_unresolved_grading"] == 0
        )
        doc = read(case["source"])
        grading = doc["grading"]
        require(doc["run_id"] == row["run_id"])
        tests = coverage(grading)
        if tests is not None:
            require(grading["patch_applied"] is row["patch_applied"])
            require(type(grading["patch_applied"]) is bool)
        tasks.append(
            dict(
                source=case["source"], tests=tests, applied=grading.get("patch_applied")
            )
        )
    return dict(revision=data["revision"], tasks=tasks)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
