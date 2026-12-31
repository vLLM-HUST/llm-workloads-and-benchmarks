"""Check the R10 adjudication against the frozen ledger and derive supplemental totals."""

import argparse
import csv
import hashlib
import json
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "hle-remaining-20261231"
PUB = HERE.parents[1] / "website-publication"
SOURCE = "data/hle-remaining-20261231-v1.json"
OUTPUT = PUB / "data/hle-r10-decision-20261231-v1.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def adjudicate(prior, rows, review):
    splits = [r for r in rows if r["review_1"] != r["review_2"]]
    require(len(splits) == 1 and len(rows) == prior["rows"] == 29, "coverage")
    case = splits[0]
    require(
        all(
            review[k] == case[k]
            for k in (
                "run",
                "track",
                "prompt_sha256",
                "solver_record_sha256",
                "judge_record_sha256",
                "review_1",
                "review_2",
            )
        ),
        "binding",
    )
    require(
        case["run"] == "r10B0"
        and case["track"] == "revision"
        and {case["review_1"], case["review_2"]} == {"correct", "incorrect"},
        "scope",
    )
    require(
        review["solver_finish"] == "stop"
        and review["judge_finish"] == "length"
        and review["judge_status"] == "invalid_judge"
        and review["judge_completion_tokens"] == review["judge_max_tokens"] == 8192
        and review["correct_field_present"] is False,
        "incomplete judge",
    )
    require(
        review["explicit_answers"] == review["matches_extracted"] == 4
        and review["special_case_in_explanation"] is True
        and review["special_case_in_extracted_answer"] is False
        and review["rule"] == "exact_final_answer"
        and review["reason"] == "undefined_at_required_case"
        and review["decision"] == "incorrect",
        "decision",
    )
    pairs = {}
    yes = no = 0
    for name, base in prior["pairs"].items():
        pair = {}
        for side in ("B0", "B1"):
            arm = base[side]
            group = [r for r in rows if r["run"] == name + side]
            decisions = [
                r["review_1"] if r["review_1"] == r["review_2"] else review["decision"]
                for r in group
            ]
            added = decisions.count("correct")
            wrong = decisions.count("incorrect")
            resolved = int(name + side == case["run"])
            require(
                arm["missing"] == 0
                and resolved == arm["split"]
                and added == arm["added_correct"]
                and wrong == arm["added_incorrect"] + resolved
                and added + wrong == len(group) == arm["unresolved"],
                "arm coverage",
            )
            yes += added
            no += wrong
            correct = arm["original"] + added
            require(correct == arm["correct"], "unchanged numerator")
            pair[side] = dict(correct=correct, incorrect=200 - correct, pending=0)
        pair["gap_pp"] = (pair["B1"]["correct"] - pair["B0"]["correct"]) / 2
        require(pair["gap_pp"] == base["gap_pp"], "gap")
        pairs[name] = pair
    require(yes + no == len(rows), "all rows accounted for")
    return dict(
        pairs=pairs,
        total=dict(rows=len(rows), correct=yes, incorrect=no, pending=0, adjudicated=1),
    )


def generate():
    previous = runpy.run_path(str(OLD / "recompute.py"))["generate"]()
    require(previous == json.loads((PUB / SOURCE).read_bytes()), "source")
    with (OLD / "reviews.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    review = json.loads((HERE / "review.json").read_bytes())
    result = adjudicate(previous, rows, review)
    return dict(
        schema="hle-r10-decision/v1",
        date=previous["date"],
        formal_pair=False,
        score_updates=0,
        official_changed=False,
        denominator=200,
        sources={SOURCE: digest(PUB / SOURCE)},
        review_sha256=digest(HERE / "review.json"),
        ledger_sha256=digest(OLD / "reviews.csv"),
        review=review,
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    data = (json.dumps(generate(), indent=2) + "\n").encode()
    if parser.parse_args().write:
        OUTPUT.write_bytes(data)
    require(OUTPUT.read_bytes() == data, "projection")
    print("Verified supplemental R10 decision", digest(OUTPUT))
