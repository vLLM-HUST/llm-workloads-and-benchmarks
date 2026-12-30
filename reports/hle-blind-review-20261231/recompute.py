"""Join blinded follow-up decisions to the frozen HLE cap trial. No score changes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "hle-reasoning-cap-20261230"
PUB = HERE.parents[1] / "website-publication/data"
OUTPUT = PUB / "hle-blind-review-20261231-v1.json"
RUNS = {
    "023": "official-0.23.0",
    "028": "candidate-0.28.0rc1-source",
    "030": "official-0.30.0",
    "r4B0": "r4B0",
    "r4B1": "r4B1",
}
LABELS = ("correct", "incorrect")
BASIS = {
    "final_match": "correct",
    "corrected_then_confirmed": "correct",
    "both_values_differ": "incorrect",
    "no_final_answer": "incorrect",
    "earlier_estimate_rejected": "incorrect",
    "numerical_mismatch": "incorrect",
    "partial_set": "incorrect",
}


def require(ok, field):
    if not ok:
        raise ValueError(field)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def csv_rows(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows):
    return {
        "n": len(rows),
        "capped_correct": sum(x["capped"] == "correct" for x in rows),
        "review_correct": [
            sum(x["reviews"][j] == "correct" for x in rows) for j in range(2)
        ],
        "differences": [
            sum(x["reviews"][j] != x["capped"] for x in rows) for j in range(2)
        ],
        "split": sum(x["reviews"][0] != x["reviews"][1] for x in rows),
        "to_correct": sum(
            x["capped"] == "incorrect" and x["reviews"] == ["correct"] * 2 for x in rows
        ),
        "to_incorrect": sum(
            x["capped"] == "correct" and x["reviews"] == ["incorrect"] * 2 for x in rows
        ),
    }


def join(cap, records, follow):
    require(
        cap["formal_pair"] is False
        and cap["score_updates"] == 0
        and cap["review"]["passes"] == 2
        and cap["review"]["scope"] == "final_answer_only",
        "protocol",
    )
    by_pair = {r["pair_sha256"]: r for r in follow}
    require(len(follow) == len(by_pair) == cap["review"]["held"], "new decisions")
    require(
        len(records) == len({x["pair_sha256"] for x in records}) == 149,
        "source population",
    )
    rows = []
    for r in records:
        if r["cohort"] != "target":
            continue
        pair = r["pair_sha256"]
        require(r["B1"] == r["B2"] and r["B1"] in LABELS, "capped grade")
        lengths = [int(r[c + "_chars"]) for c in ("B1", "B2")]
        require(0 < min(lengths) <= max(lengths) <= cap["limit_chars"], "length")
        hit = max(lengths) == cap["limit_chars"]
        require(hit == (pair in by_pair), "selection")
        if hit:
            require(
                not any(r[k] for k in ("review_1", "review_2", "reason")),
                "previously reviewed",
            )
            decision = by_pair.pop(pair)
            require(
                (r["run"], r["probe"]) == (decision["run"], decision["probe"]),
                "identity",
            )
            require(
                all(
                    BASIS.get(decision["basis_" + i]) == decision["review_" + i]
                    for i in "12"
                ),
                "basis",
            )
        else:
            decision = r
        votes = [decision[k] for k in ("review_1", "review_2")]
        require(all(x in LABELS for x in votes), "review")
        rows.append(
            dict(
                run=RUNS[r["run"]],
                probe=int(r["probe"]),
                hit=hit,
                capped=r["B1"],
                reviews=votes,
            )
        )
    require(not by_pair and len(rows) == cap["target"]["n"], "coverage")
    for key in RUNS.values():
        group = [x for x in rows if x["run"] == key]
        ref = cap["runs"][key]
        require(
            sorted(r["probe"] for r in group) == list(range(1, ref["n"] + 1)),
            "probe sequence",
        )
        require(
            sum(r["hit"] for r in group) == ref["any_hit"]
            and summarize(group)["capped_correct"] == ref["B1"][0] == ref["B2"][0],
            "per-run totals",
        )
    earlier = summarize([x for x in rows if not x["hit"]])
    require(
        earlier["n"] == cap["review"]["checked"]
        and earlier["review_correct"] == [cap["review"]["matched"]] * 2
        and earlier["differences"] == [cap["review"]["disagreements"]] * 2,
        "previous decisions",
    )
    return rows


def generate():
    previous = SOURCE / "pairs.csv"
    follow = HERE / "reviews.csv"
    cap = json.loads((PUB / "hle-reasoning-cap-20261230-v1.json").read_bytes())
    require(digest(previous) == cap["ledger_sha256"], "cap ledger digest")
    require(
        digest(HERE.parent / "hle-judge-recheck-20261230/decisions.csv")
        == cap["decisions_sha256"],
        "original decisions digest",
    )
    rows = join(cap, csv_rows(previous), csv_rows(follow))
    return dict(
        schema="hle-blind-review/v1",
        date="2026-12-31",
        formal_pair=False,
        score_updates=0,
        passes=2,
        scope="final_answer_only",
        ledger_sha256=cap["ledger_sha256"],
        decisions_sha256=cap["decisions_sha256"],
        review_sha256=digest(follow),
        added=summarize([x for x in rows if x["hit"]]),
        combined=summarize(rows),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    raw = (json.dumps(generate(), ensure_ascii=False, indent=2) + "\n").encode()
    if parser.parse_args().write:
        OUTPUT.write_bytes(raw)
    require(OUTPUT.read_bytes() == raw, "public projection")
    print("Verified both review passes and the frozen cap ledger", digest(OUTPUT))
