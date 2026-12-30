"""Rebuild an isolated HLE judge diagnostic from anonymized response-level measurements."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1] / "website-publication/data"
OUTPUT = PUB / "hle-reasoning-cap-20261230-v1.json"
OLD = HERE.parent / "hle-judge-recheck-20261230/decisions.csv"
NAMES = {
    "023": "official-0.23.0",
    "028": "candidate-0.28.0rc1-source",
    "030": "official-0.30.0",
    "r4B0": "r4B0",
    "r4B1": "r4B1",
}
OUTCOMES = ("correct", "incorrect", "unresolved")
COLUMNS = ("A1", "B1", "A2", "B2")
LIMIT = 1024
LONGER_THAN = 768
REASONS = {
    ("023", "1"): "omitted_branch",
    ("023", "2"): "incomplete_pair",
    ("028", "1"): "partial_set",
    ("r4B0", "1"): "additional_assumption",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ledger(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def hit(row, c):
    return int(row[c + "_chars"]) == LIMIT


def inspect(row, old):
    target = old["new"] == "unresolved"
    require(old["run"] == row["run"] and row["run"] in NAMES, "run")
    require(
        row["cohort"] in {"target", "main", "tail"}
        and (row["cohort"] == "target") == target,
        "cohort",
    )
    require(row["order"] in {"ABBA", "BAAB"}, "order")
    if target:
        require(
            row["previous_chars"] == ""
            and row["probe"].isdigit()
            and all(row["previous_" + s] in OUTCOMES for s in ["8192", "16384"]),
            "probe",
        )
    else:
        require(
            int(row["previous_chars"]) > 0
            and not any(row[s] for s in ["probe", "previous_8192", "previous_16384"]),
            "previous",
        )
        if row["cohort"] == "tail":
            require(int(row["previous_chars"]) > LONGER_THAN, "tail")
    for c in COLUMNS:
        grade = row[c]
        require(grade in OUTCOMES and 0 < int(row[c + "_tokens"]) <= 8192, "judgment")
        if grade == "unresolved":
            require(
                c[0] == "A" and row[c + "_tokens"] == "8192" and not row[c + "_chars"],
                "incomplete",
            )
        else:
            n = int(row[c + "_chars"])
            require(n > 0, "empty")
            if c[0] == "B":
                require(0 <= int(row[c + "_loop"]) <= n <= LIMIT, "cap")
    for j in "12":
        common, same = row["common" + j], row["same_extraction" + j]
        if row["A" + j] == "unresolved":
            require(common == same == "", "unresolved pair")
        else:
            require(
                same in {"0", "1"}
                and 0 <= int(common) <= min(int(row[c + j + "_chars"]) for c in "AB"),
                "pair",
            )
    selected = target and not any(hit(row, c) for c in ["B1", "B2"])
    reason = REASONS.get((row["run"], row["probe"]))
    require(selected == (reason is not None), "scope")
    if selected:
        require(
            row["reason"] == reason
            and row["review_1"] == row["review_2"] == "incorrect",
            "review",
        )
    else:
        require(
            not any(row[k] for k in ("reason", "review_1", "review_2")), "outside scope"
        )


def group(rows):
    def transition(left, right, before, after):
        return sum(x[left] == before and x[right] == after for x in rows)

    def flip_count(c):
        return sum({x[c + "1"], x[c + "2"]} == set(OUTCOMES[:2]) for x in rows)

    return {
        "n": len(rows),
        **{c: [sum(x[c] == s for x in rows) for s in OUTCOMES] for c in COLUMNS},
        "hits": [sum(hit(x, c) for x in rows) for c in ("B1", "B2")],
        "any_hit": sum(hit(x, "B1") or hit(x, "B2") for x in rows),
        "repeated_at_limit": sum(
            hit(x, c) and 2 * int(x[c + "_loop"]) >= LIMIT
            for x in rows
            for c in ("B1", "B2")
        ),
        "same_B": sum(x["B1"] == x["B2"] != "unresolved" for x in rows),
        "flips": [
            transition("A" + j, "B" + j, u, v)
            for j in "12"
            for u, v in (("incorrect", "correct"), ("correct", "incorrect"))
        ],
        "repeat_flips": [flip_count(c) for c in "AB"],
    }


def generate():
    meta = read(HERE / "experiment.json")
    prior = read(PUB / "hle-judge-recheck-20261230-v1.json")
    source = HERE / "pairs.csv"
    require(
        digest(OLD) == prior["decisions_sha256"] == meta["decisions_sha256"]
        and digest(source) == meta["ledger_sha256"],
        "source digest",
    )
    require(
        meta["formal_pair"] is False
        and meta["score_updates"] == meta["retries"] == 0
        and meta["max_tokens"] == prior["max_tokens"] == 8192
        and meta["limit_chars"] == LIMIT
        and meta["excluded_pilot"] == 17,
        "protocol",
    )
    require(
        all(
            re.fullmatch("[0-9a-f]{64}", v)
            for v in [
                meta["private_archive_sha256"],
                meta["selection_sha256"],
                meta["prior_budget_archive_sha256"],
                *meta["member_sha256"].values(),
            ]
        ),
        "digest format",
    )
    old = {x["pair_sha256"]: x for x in ledger(OLD)}
    rows = ledger(source)
    require(
        len(old) == 1000
        and len({x["pair_sha256"] for x in rows}) == len(rows) == 149
        and 4 * len(rows) == meta["requests"],
        "population",
    )
    for row in rows:
        require(row["pair_sha256"] in old, "unknown pair")
        inspect(row, old[row["pair_sha256"]])
    target, main, extra = (
        [x for x in rows if x["cohort"] == group_name]
        for group_name in ("target", "main", "tail")
    )
    require(
        {x["pair_sha256"] for x in target}
        == {k for k, x in old.items() if x["new"] == "unresolved"}
        and len(target) == 13,
        "coverage",
    )
    require(Counter(x["run"] for x in main) == {k: 24 for k in NAMES}, "sample")
    stress = [x for x in main + extra if int(x["previous_chars"]) > LONGER_THAN]
    require(
        len(extra) == 16
        and len(stress) == 20
        and sum(int(x["previous_chars"]) > LIMIT for x in stress) == 4,
        "long controls",
    )
    by_run = {v: [x for x in target if x["run"] == k] for k, v in NAMES.items()}
    for sub in by_run.values():
        require(
            sorted(int(x["probe"]) for x in sub) == list(range(1, len(sub) + 1)),
            "probe ids",
        )
    checked = [x for x in target if x["reason"]]
    require(
        len(checked) == len(REASONS) and all(x["B1"] == x["B2"] for x in target),
        "review coverage",
    )
    return {
        "schema": "hle-reasoning-cap/v1",
        "date": "2026-12-30",
        "judge": prior["judge"],
        **{
            k: meta[k]
            for k in (
                "formal_pair",
                "score_updates",
                "decisions_sha256",
                "ledger_sha256",
                "max_tokens",
                "limit_chars",
                "requests",
                "retries",
                "excluded_pilot",
            )
        },
        "target": group(target),
        "main": group(main),
        "extra": group(extra),
        "stress": group(stress),
        "stress_min_exclusive": LONGER_THAN,
        "overlap": len(stress) - len(extra),
        "runs": {k: group(v) for k, v in by_run.items()},
        "review": {
            "passes": 2,
            "scope": "final_answer_only",
            "checked": len(checked),
            "matched": sum(x["review_1"] == "correct" for x in checked),
            "unmatched": sum(x["review_1"] == "incorrect" for x in checked),
            "disagreements": sum(x["review_1"] != x["B1"] for x in checked),
            "omitted_branch": sum(x["reason"] == "omitted_branch" for x in checked),
            "held": len(target) - len(checked),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    data = (json.dumps(generate(), ensure_ascii=False, indent=2) + "\n").encode()
    if parser.parse_args().write:
        OUTPUT.write_bytes(data)
    require(data == OUTPUT.read_bytes(), "publication")
    print("Verified 149 HLE records and 596 paired judge calls", digest(OUTPUT))
