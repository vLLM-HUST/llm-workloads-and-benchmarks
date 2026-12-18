"""Export lengths alone for offline context and output-budget compatibility checks."""

import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

from check_studio_swe_progress import trajectory
from check_studio_swe_windows import ARMS, REPORT, REV, published, require
from check_studio_terminal_context import check


def lengths(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["program"], []).append(r)
    require(set(groups) == {f"task-{i:03d}" for i in range(128)})
    return sorted(
        [list(x[1:3]) for x in trajectory(group)] for group in groups.values()
    )


def refusal_floor(name, doc):
    # Only these pinned receipts record the numerical admission inequality.
    if name == "async":
        d = doc["original_attempt"]
        require(d["context_window"] == 32768 and d["requested_output_tokens"] == 4096)
        require(
            d["exact_rejected_input_tokens"] is None
            and d["rejected_input_tokens_lower_bound"] == 28673
        )
        return 28673
    if name == "cython":
        return None
    require(name in ("circuit", "cobol", "codeimage"))
    require(doc["context_tokens"] == 32768 and doc["budget"]["max_tokens"] == 4096)
    require(
        doc["cause"].startswith(
            "Original32768 context exceeded by at least28673 prompt+4096 reserved output=32769;"
        )
    )
    return 28673


def export(swe, terminal):
    name = "data/normal-client-returns.csv.gz"
    raw = published(swe, name)
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(raw).decode())))
    require(len(rows) == 12814 and {r["arm"] for r in rows} == set(ARMS))
    arms = {a: lengths([r for r in rows if r["arm"] == a]) for a in ARMS}
    evidence = check(terminal)
    require(evidence["revision"] == REV)
    cases = {}
    for k, r in evidence["cases"].items():
        content = (terminal / r["source"]).read_bytes()
        require(sha256(content).hexdigest() == evidence["files"][r["source"]])
        doc = json.loads(content)
        lower = refusal_floor(k, doc)
        if k == "async":
            d = doc["original_attempt"]
            require(d["successful_steps"] == d["HTTP200"])
            usage = [
                d["model_usage"]["total_" + f]
                for f in ("prompt_tokens", "completion_tokens")
            ]
        else:
            d = doc["usage_successes" if k == "cython" else "API_metric_usage"]
            usage = [d[f] for f in ("prompt_tokens", "completion_tokens")]
        require(all(type(x) in (int, float) and 0 <= x == int(x) for x in usage))
        extra = doc.get("output_length_fallback", 0)
        require(extra in (0, 1))
        known = None
        if extra:
            known = [
                int(doc["usage_delta"][f])
                for f in ("prompt_tokens", "completion_tokens")
            ]
            require(known[1] == 4096)
        cases[k] = dict(
            n=r["successful"],
            totals=list(map(int, usage)),
            extra=known,
            rejected_min=lower,
        )
    return dict(
        revision=REV,
        swe_sha256=sha256(raw).hexdigest(),
        source=REPORT + name,
        terminal_files=evidence["files"],
        terminal=cases,
        swe=arms,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            export(*map(Path, sys.argv[1:])), sort_keys=True, separators=(",", ":")
        )
    )
