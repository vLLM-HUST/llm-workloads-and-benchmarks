"""Recompute streamed throughput, cache, TTFT, TPOT and request tails from public rows."""

import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def verify(folder):
    pair = read(folder / "pair.json")
    rates = []
    first = []
    for side in ("direct", "controller"):
        data = read(folder / (side + "-requests.json"))
        assert len(data) == 336 and all(r["status"] == "ok" for r in data)
        assert len({(r["session_id"], r["round_idx"]) for r in data}) == 336
        prompts = sum(r["engine_prompt_tokens"] for r in data)
        completions = sum(r["engine_completion_tokens"] for r in data)
        assert (prompts, completions) == (5992408, 43516)
        initial = [r for r in data if r["round_idx"] == 0]
        assert len(initial) == 112 and not any(
            r["engine_cached_tokens"] for r in initial
        )
        first.append({r["session_id"]: r["prompt_token_ids_sha256"] for r in initial})
        seconds = round(
            max(r["finished_seconds"] for r in data)
            - min(r["program_arrival_seconds"] for r in data),
            4,
        )
        out = pair["streaming"][side]
        assert seconds == out["elapsed_seconds"]
        rates.append(completions / seconds)
        assert math.isclose(rates[-1], out["output_tokens_per_second"])
        cached = sum(r["engine_cached_tokens"] for r in data)
        assert math.isclose(100 * cached / prompts, out["cached_input_percent"])
        for key, values in {
            "ttft": [r["first_token_seconds"] - r["sent_seconds"] for r in data],
            "tpot": [
                (r["finished_seconds"] - r["first_token_seconds"])
                / (r["engine_completion_tokens"] - 1)
                for r in data
                if r["engine_completion_tokens"] > 1
            ],
            "end_to_end": [r["finished_seconds"] - r["sent_seconds"] for r in data],
        }.items():
            q = statistics.quantiles(values, n=100, method="inclusive")
            assert math.isclose(statistics.fmean(values) * 1000, out[f"mean_{key}_ms"])
            for p in (95, 99):
                assert math.isclose(q[p - 1] * 1000, out[f"{key}_p{p}_ms"])
    assert first[0] == first[1]
    print(folder.name, *rates, "relative gain (%)", 100 * (rates[1] / rates[0] - 1))


if __name__ == "__main__":
    assert __debug__, "Run with Python assertions enabled"
    receipts = ROOT.glob("myc-r11-*/[cd]*-receipt.json")
    digests = {
        f["sha256"]
        for path in receipts
        for f in read(path)["files"]
        if f["name"] == "sessions.csv"
    }
    with gzip.open(ROOT / "sessions.csv.gz") as source:
        assert {hashlib.sha256(source.read()).hexdigest()} == digests
    for path in sorted(ROOT.glob("myc-r11-*/pair.json")):
        verify(path.parent)
