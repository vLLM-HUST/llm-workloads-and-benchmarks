"""Versioned offline accounting. Only evidence present on a request may qualify it."""

from collections import Counter, defaultdict

SCHEMA = "bio.quality.v1"
# The observation index addresses these units. A pose file check, for example,
# covers the compound, not each pose independently.
SCOPES = {
    "genie.sample_ca": ("ca_geometry_v1", "structures"),
    "esmfold.full_fold": ("folding_structure_and_confidence", "structures"),
    "difflinker.scientific_files": ("molecular_reconstruction", "jobs"),
    "diffsbdd.scientific_files": ("molecular_reconstruction", "jobs"),
    "dynamicbind.scientific_files": ("docking_pose_files", "compounds"),
}


def _count(n):
    return type(n) is int and n > 0


def _samples(task, output, work):
    if task not in SCOPES:
        return None
    scope, unit = SCOPES[task]
    observations = output.get("scientific_quality", [])
    # The archived relaxation check is distinct from the pose-only check.
    if task == "dynamicbind.scientific_files" and work.get("relaxations", 0) > 0:
        scope = "docking_relaxation_files"
    expected = work.get(unit)
    if not _count(expected):
        return {"unit": unit, "scope": scope, "expected": None, "known": 0, "valid": 0}
    seen = {}
    for item in observations:
        index = item["sample_index"]
        if type(index) is not int or not 0 <= index < expected or index in seen:
            raise ValueError("Duplicate or out-of-range sample index")
        seen[index] = item.get("valid") if item.get("scope") == scope else None
    flags = [v for v in seen.values() if type(v) is bool]
    return {
        "unit": unit,
        "scope": scope,
        "expected": expected,
        "known": len(flags),
        "valid": sum(flags),
        "valid_indices": sorted(k for k, v in seen.items() if v is True),
    }


def _validity(task, output, metrics, samples):
    flags = [
        m["scientific_output_valid"] for m in metrics if "scientific_output_valid" in m
    ]
    if task == "difflinker.score":
        defined = output.get("score_defined")
        if defined is False:
            return "undefined", "score_defined=false"
        if defined is not True and False not in flags:
            return "unknown", "missing_score_defined"
    if any(v is False for v in flags):
        return "invalid", "scientific_output_valid=false"
    if samples:
        if samples["known"] > samples["valid"]:
            return "invalid", "failed_sample"
        if samples["known"] != samples["expected"]:
            return "unknown", "incomplete_sample_evidence"
    if any(type(v) is not bool for v in flags):
        return "unknown", "missing_flag"
    if samples:
        return "valid", samples["scope"]
    if task == "difflinker.score":
        return "valid", "score_defined=true"
    if flags:
        return "valid", "scientific_output_valid=true"
    return "unknown", "no_task_rule_evidence"


def observe(task, row, comparison):
    output = row.get("output")
    output = output if isinstance(output, dict) else {}
    work = row.get("work") or {}
    completed = row.get("status") == "passed" and row.get("error") is None
    passed = comparison.get("passed")
    reference = (
        "passed" if passed is True else "failed" if passed is False else "unknown"
    )
    samples = _samples(task, output, work) if completed else None
    validity, reason = (
        _validity(task, output, comparison.get("metrics", []), samples)
        if completed
        else ("not_applicable", "execution_not_completed")
    )
    return {
        "request_id": row["request_id"],
        "start_index": row["start_index"],
        "phase": row["phase"],
        "started_ns": row.get("started_ns"),
        "finished_ns": row.get("finished_ns"),
        "work": work,
        "execution": row.get("status"),
        "completed": completed,
        "reference": reference,
        "validity": validity,
        "reason": reason,
        "samples": samples,
        "downstream": "not_evaluated",
    }


def _timing(rows):
    windows = defaultdict(list)
    for row in rows:
        start, end = row["started_ns"], row["finished_ns"]
        if type(start) is not int or type(end) is not int or start < 0 or end <= start:
            return None, None, "invalid_clock"
        windows[row["start_index"]].append((start, end))
    if not windows:
        return None, None, "no_steady_requests"
    window = active = 0
    for intervals in windows.values():
        # Use interval union even if records are concurrent or out of order.
        intervals.sort()
        last = first = intervals[0][0]
        for begin, end in intervals:
            active += max(0, end - max(last, begin))
            last = max(last, end)
        window += last - first
    return window, active, None


def aggregate(requests):
    """One case, one archive. Independent starts have disjoint clock domains."""
    steady = [r for r in requests if r["phase"] == "steady"]
    completed = [r for r in steady if r["completed"]]
    window, active, reason = _timing(steady)
    if any(not _count(r["work"].get("jobs")) for r in completed):
        reason = reason or "missing_jobs"
    confirmed = [
        r for r in completed if r["reference"] == "passed" and r["validity"] == "valid"
    ]
    unknown = [
        r
        for r in completed
        if r["reference"] != "failed"
        and (
            r["validity"] == "unknown"
            or (r["reference"] == "unknown" and r["validity"] == "valid")
        )
    ]

    def rate(count):
        return (
            count * 1_000_000_000 / window if not reason and count is not None else None
        )

    units = sorted({"jobs"}.union(*(r["work"] for r in completed)))
    work = {}
    for unit in units:
        values = [r["work"].get(unit) for r in completed]
        known = all(type(v) is int and v >= 0 for v in values) and (
            unit != "jobs" or all(values)
        )
        raw = sum(values) if known else None
        lower = sum(r["work"][unit] for r in confirmed) if known else None
        work[unit] = {
            "completed": raw,
            "confirmed": lower,
            "raw_s": rate(raw),
            "verified_lower_s": rate(lower),
            "effective_s": None if unknown else rate(lower),
            "reason": reason
            or ("missing_unit" if not known else "unverified" if unknown else None),
        }
    jobs = work["jobs"]
    verified = None
    if jobs["completed"]:
        verified = (jobs["completed"] - sum(r["work"]["jobs"] for r in unknown)) / jobs[
            "completed"
        ]
    samples = [r for r in completed if r["samples"]]
    sample_unit = total = verified_samples = sample_rate = lower_rate = None
    if samples:
        sample_unit = samples[0]["samples"]["unit"]
        if all(r["samples"]["expected"] for r in samples):
            total = sum(r["samples"]["expected"] for r in samples)
            verified_samples = sum(r["samples"]["known"] for r in samples)
            eligible = sum(
                r["samples"]["valid"]
                for r in samples
                if r["reference"] == "passed"
                and r["reason"] not in ("scientific_output_valid=false", "missing_flag")
            )
            lower_rate = rate(eligible)
            if verified_samples == total and not any(
                r["reference"] == "unknown" or r["reason"] == "missing_flag"
                for r in samples
            ):
                sample_rate = lower_rate
    return {
        "requests": len(requests),
        "steady": len(steady),
        "failed": len(steady) - len(completed),
        "all_validity": dict(Counter(r["validity"] for r in requests)),
        "validity": dict(Counter(r["validity"] for r in steady)),
        "reference": dict(Counter(r["reference"] for r in steady)),
        "starts": len({r["start_index"] for r in steady}),
        "window_ns": window,
        "active_ns": active,
        "gap_fraction": (window - active) / window if window else None,
        "work": work,
        "raw_jobs_s": jobs["raw_s"],
        "effective_jobs_s": jobs["effective_s"],
        "verified_lower_jobs_s": jobs["verified_lower_s"],
        "verification_fraction": verified,
        "reason": jobs["reason"],
        "sample_unit": sample_unit,
        "samples": total,
        "verified_samples": verified_samples,
        "effective_samples_s": sample_rate,
        "verified_lower_samples_s": lower_rate,
    }
