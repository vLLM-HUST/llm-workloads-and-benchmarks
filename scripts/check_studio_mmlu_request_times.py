"""Extract timing arrays from the exact run inside each pinned public C200 archive."""

from hashlib import sha1, sha256
import io
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, quantiles
import subprocess
import sys
import tarfile

from check_studio_mmlu_switches import REV, BASE, audit, check


def timing(raw, metrics):
    arrays = (
        "input_lens",
        "output_lens",
        "ttfts",
        "latencies",
        "start_times",
        "errors",
    )
    check(
        raw["completed"] == raw["num_prompts"] == 200
        and raw["failed"] == 0
        and not any(raw["errors"])
    )
    check(all(len(raw[k]) == 200 for k in arrays))
    check(
        raw["request_rate"] == "inf"
        and set(raw["output_lens"]) == {256}
        and raw["total_output_tokens"] == 51200
    )
    check(sum(raw["input_lens"]) == raw["total_input_tokens"] == 282265)
    check(raw["start_times"] == sorted(raw["start_times"]))
    rows = []
    for length, start, first, elapsed in zip(
        *(raw[k] for k in ("input_lens", "start_times", "ttfts", "latencies")),
        strict=True,
    ):
        check(
            type(length) is int
            and length > 0
            and all(
                type(x) in (int, float) and isfinite(x) for x in (start, first, elapsed)
            )
        )
        check(0 < first < elapsed)
        rows.append([length, first, elapsed])
    tpot = sorted((elapsed - first) * 1000 / 255 for _, first, elapsed in rows)
    check(len(set(tpot)) == 200)
    derived = [
        51200 / raw["duration"],
        1000 * mean(raw["ttfts"]),
        mean(tpot),
        quantiles(tpot, n=100, method="inclusive")[98],
        tpot[197],
    ]
    check(
        all(isclose(x, y, rel_tol=1e-9) for x, y in zip(derived, metrics, strict=True))
    )
    return rows


def extract(root):
    repo = Path(__file__).resolve().parents[1]
    evidence = audit(root)
    common = None
    runs = {}
    for name, study in evidence["studies"].items():
        for pair in study["pairs"]:
            for ref in pair.values():
                key = ref["run"]
                path = BASE + name + "-school028/" + key + "-evidence.tar.gz"
                data = (root / path).read_bytes()
                oid = subprocess.check_output(
                    ["git", "-C", repo, "rev-parse", REV + ":" + path], text=True
                ).strip()
                check(
                    sha1(b"blob %d\0" % len(data) + data).hexdigest() == oid
                    and sha256(data).hexdigest() == ref["archive"]
                )
                with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
                    entries = tar.getmembers()

                    def read(filename):
                        (member,) = [m for m in entries if m.name == filename]
                        check(member.isfile() and 0 < member.size < 2**21)
                        return tar.extractfile(member).read()

                    receipt = json.loads(read(key + "/receipt.json"))
                    check(
                        receipt["status"] == "measured"
                        and receipt["all_devices_released"] is True
                    )
                    check(
                        receipt["child_exit_codes"] == [0, 130]
                        and not receipt.get("startup_foreign_context_observations")
                    )
                    source = read("materialized.200.jsonl")
                    check(
                        sha256(source).hexdigest()
                        == receipt["input_hashes"]["materialized.200.jsonl"]
                        == evidence["input_sha256"]
                    )
                    check(
                        len(set(source.splitlines())) == len(source.splitlines()) == 200
                    )
                    launcher = read("bench.sh")
                    check(
                        sha256(launcher).hexdigest()
                        == receipt["input_hashes"]["bench.sh"]
                    )
                    check(
                        b"--disable-shuffle" in launcher
                        and b"--custom-output-len 256" in launcher
                    )
                    blob = read(key + "/mmlu-pro.json")
                    check(sha256(blob).hexdigest() == ref["raw"])
                    rows = timing(json.loads(blob), ref["metrics"])
                    identity = ([r[0] for r in rows], sha256(launcher).hexdigest())
                    check(common is None or common == identity)
                    common = identity
                    runs[key] = rows
    check(len(runs) == 12)
    return dict(
        input_sha256=evidence["input_sha256"], launcher_sha256=common[1], runs=runs
    )


if __name__ == "__main__":
    print(json.dumps(extract(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
