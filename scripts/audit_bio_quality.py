"""Independent, standard-library cross-check of a sealed historical export.

Uses only recorded decisions and clocks. This does not replace tensor replay.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def inside(folder, name):
    path = (folder / name).resolve(strict=True)
    check(path.is_relative_to(folder.resolve()), "Unbounded input path")
    return path


def read(path):
    return json.loads(path.read_bytes())


def state(task, row, ref):
    output = row.get("output")
    output = output if isinstance(output, dict) else {}
    flags = [
        v["scientific_output_valid"]
        for v in ref["metrics"]
        if "scientific_output_valid" in v
    ]
    if task == "difflinker.score" and output.get("score_defined") is False:
        return "undefined"
    if False in flags:
        return "invalid"
    if "scientific_quality" in output:
        observations = output["scientific_quality"]
        expected = {
            "genie.sample_ca": "structures",
            "esmfold.full_fold": "structures",
            "dynamicbind.scientific_files": "compounds",
        }.get(task, "jobs")
        if any(o["valid"] is False for o in observations):
            return "invalid"
        if len(observations) == row["work"][expected] and all(
            o["valid"] is True for o in observations
        ):
            return "valid"
        return "unknown"
    if task == "difflinker.score":
        return "valid" if output.get("score_defined") is True else "unknown"
    return "valid" if flags and all(f is True for f in flags) else "unknown"


def audit(folder, report):
    matrix = read(folder / "matrix.json")
    known = {(e["archive"], e["case"]): e for e in matrix}
    check(len(known) == len(matrix), "Duplicate historical row")
    quality = read(report)
    quality = quality.get("output_quality", quality)
    check(quality["schema"] == "bio.quality.v1", "Unexpected schema")
    receipts = {
        r["archive"]: r["receipt_sha256"] for r in read(folder / "archives.json")
    }
    files = {}
    totals = Counter()
    flags = Counter()
    phase = Counter()
    steady = Counter()
    ids = set()
    names = defaultdict(set)
    configurations = {}
    observations = set()
    anomalies = []
    for a in quality["history"]:
        name = a["archive"]
        root = inside(folder / "traces", name)
        result = inside(root, "result.json").read_bytes()
        check(receipts.pop(name) == sha(result), "Wrong source")
        expected = {e["path"]: e["sha256"] for e in json.loads(result)["evidence"]}

        def source(key, root=root, name=name, expected=expected):
            b = inside(root, key).read_bytes()
            check(expected[key] == sha(b), key)
            files[name + "/" + key] = sha(b)
            return b

        manifest = source("manifest.json")
        check(sha(manifest) == a["manifest_sha256"], name)
        raw = defaultdict(dict)
        for run in json.loads(manifest)["runs"]:
            if run["fault"]:
                continue
            path = run["directory"] + "/requests.jsonl"
            refs = json.loads(source(run["directory"] + "/comparison.json"))[
                "comparisons"
            ]
            lines = source(path).splitlines()
            for n, (line, ref) in enumerate(zip(lines, refs, strict=True), 1):
                row = json.loads(line)
                case = row["case_id"]
                rid = row["request_id"]
                check(
                    (rid, case) == (ref["request_id"], ref["case_id"])
                    and ref["passed"]
                    and row["status"] == "passed",
                    rid,
                )
                key = (name, path, rid)
                check(key not in observations, rid)
                observations.add(key)
                ids.add(rid)
                raw[case][path, n] = row, ref
        for c in a["cases"]:
            case = c["case"]
            old = known.pop((name, case))
            config = (a["group"], a["suite_sha256"], c["profile"], c["task"], case)
            check(
                config
                == (
                    old["group"],
                    old["configuration"],
                    old["profile"],
                    old["task"],
                    old["case"],
                ),
                case,
            )
            check(
                old["id"] == c["historical_id"] and old["mapping"] == c["mapping"], case
            )
            if c["mapping"] != "superseded":
                cfg = c["configuration_id"]
                check(configurations.setdefault(config, cfg) == cfg, case)
                names[case].add(cfg)
            data = raw.pop(case)
            all_states = Counter()
            states = Counter()
            blocks = defaultdict(list)
            jobs = good = missing = 0
            for entry in c["records"]:
                row, ref = data.pop((entry["trace"], entry["line"]))
                for k in (
                    "phase",
                    "request_id",
                    "work",
                    "start_index",
                    "started_ns",
                    "finished_ns",
                ):
                    check(row[k] == entry[k], case + " " + k)
                status = state(c["task"], row, ref)
                check(
                    entry["validity"] == status
                    and entry["reference"] == "passed"
                    and entry["completed"],
                    case,
                )
                all_states[status] += 1
                explicit = [
                    m["scientific_output_valid"]
                    for m in ref["metrics"]
                    if "scientific_output_valid" in m
                ]
                flags[
                    "false"
                    if False in explicit
                    else "true"
                    if True in explicit
                    else "absent"
                ] += 1
                if row["phase"] != "steady":
                    continue
                states[status] += 1
                blocks[row["start_index"]].append(row)
                work = row["work"]["jobs"]
                jobs += work
                good += work * (status == "valid")
                missing += work * (status == "unknown")
            check(
                not data
                and c["validity"] == states
                and c["all_validity"] == all_states,
                case,
            )
            window = sum(
                b[-1]["finished_ns"] - b[0]["started_ns"] for b in blocks.values()
            )
            active = sum(
                r["finished_ns"] - r["started_ns"] for b in blocks.values() for r in b
            )
            check((window, active) == (c["window_ns"], c["active_ns"]), case)
            check(math.isclose(jobs * 1e9 / window, old["reported_jobs_s"]), case)
            check(
                c["raw_jobs_s"] == jobs * 10**9 / window
                and c["verified_lower_jobs_s"] == good * 10**9 / window,
                case,
            )
            check(
                c["effective_jobs_s"] == (None if missing else good * 10**9 / window),
                case,
            )
            check(c["verification_fraction"] == (jobs - missing) / jobs, case)
            check(c["gap_fraction"] == (window - active) / window, case)
            check(
                c["requests"] == sum(all_states.values()) == old["requests"]
                and c["steady"] == sum(states.values()) == old["steady"],
                case,
            )
            if states["invalid"] or states["undefined"]:
                anomalies.append(
                    {
                        k: c[k]
                        for k in (
                            "case",
                            "all_validity",
                            "validity",
                            "raw_jobs_s",
                            "effective_jobs_s",
                            "legacy_valid_jobs_s",
                        )
                    }
                )
            phase.update(all_states)
            steady.update(states)
            totals.update(
                rows=1,
                large_gaps=(window - active) * 4 > window,
                superseded=c["mapping"] == "superseded",
            )
        check(not raw, name)
    check(not known and not receipts, "Incomplete history")
    check(
        len(set(configurations.values())) == len(configurations),
        "Configuration collision",
    )
    duplicates = {k: sorted(v) for k, v in names.items() if len(v) > 1}
    return dict(
        archives=len(quality["history"]),
        requests=len(observations),
        steady=sum(steady.values()),
        unique_request_names=len(ids),
        configurations=len(configurations),
        names=len(names),
        duplicate_names=len(duplicates),
        **totals,
        explicit_flags=flags,
        all_validity=phase,
        steady_validity=steady,
        anomalies=anomalies,
        duplicate_configurations=duplicates,
        files=files,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("history", type=Path)
    parser.add_argument("quality", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.history, args.quality), indent=2, sort_keys=True))
