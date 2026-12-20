"""Recompute an assessor's ordered batches offline from a separately verified draw."""

import argparse
from collections import Counter
from hashlib import sha256, file_digest
import json
from pathlib import Path


def check(ok):
    if not ok:
        raise ValueError("Assessor chain, evidence or outstanding obligations differ")


def unique(pairs):
    check(len(pairs) == len(dict(pairs)))
    return dict(pairs)


def load(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def digest(obj):
    return sha256(
        json.dumps(
            obj,
            sort_keys=True,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def artifact(root, pin):
    check(
        type(pin) is str
        and len(pin) == 64
        and all(c in "0123456789abcdef" for c in pin)
    )
    f = root / "evidence" / pin
    check(f.is_file() and f.resolve() == f.absolute() and f.stat().st_size > 0)
    with f.open("rb") as stream:
        check(file_digest(stream, "sha256").hexdigest() == pin)


def audit(root, records, expected, prior, retained):
    draw, spec, commit = [
        load(root / f"{k}.json") for k in ("order", "spec", "commitment")
    ]
    check(sha256((root / "commitment.json").read_bytes()).hexdigest() == prior)
    check(
        commit["specification"] == digest(spec)
        and commit["inventory"] == spec["inventory"]
    )
    check(draw["precommit"] == digest(commit) and spec["independent"] is True)
    check(
        sha256(draw["seed"].encode("ascii")).hexdigest()
        == spec["seed_commitment"]
        == commit["seed_commitment"]
    )
    inventory = load(root / "inventory.json")
    check(digest(inventory) == spec["inventory"])
    for k, pin in spec["protocols"].items():
        check(k in {str(i) for i in range(1, 12)})
        check(
            sha256((root / "protocols" / (k + ".json")).read_bytes()).hexdigest() == pin
        )

    def ranked(k, ids):
        return sorted(ids, key=lambda x: digest([draw["seed"], k, x]))

    check(
        draw["schema"] == "studio-assessor-order/1"
        and draw["release_eligible"] is False
        and type(draw["independent_passed"]) is int
        and draw["independent_passed"] == 0
        and draw["unresolved_scope"] == sorted(inventory["gaps"])
    )
    checks = {str(n) for n in range(1, 12)}
    check(
        set(spec["protocols"])
        == set(draw["draws"])
        == set(inventory["frames"])
        == checks
    )
    windows_seen = set()
    check(not spec["traffic"].keys() & spec["experiments"].keys())
    for panel in (spec["traffic"], spec["experiments"]):
        for family in panel.values():
            ids = family["windows"]
            check(ids and len(set(ids)) == len(ids) and windows_seen.isdisjoint(ids))
            windows_seen.update(ids)
    pools = {}
    gates = {}
    for k in map(str, range(1, 12)):
        members = inventory["frames"][k]["members"]
        if k in {"4", "5", "9"}:
            members = spec[{"4": "new_tasks", "5": "traffic", "9": "experiments"}[k]]
        ranking = ranked(k, members)
        check(draw["draws"][k]["order"] == ranking)
        available = [x for x in ranking if k != "6" or x != pools["2"][0]["item"]]
        check(available and draw["draws"][k]["first"] == available[0])
        pool = []
        for item in available:
            window = None
            if k in {"5", "9"}:
                windows = ranked(k + "/" + item, members[item]["windows"])
                check(windows == draw["draws"][k]["window_orders"][item])
                window = windows[0]
            pool.append(dict(item=item, window=window))
        item = draw["draws"][k]
        check(item["skipped"] == ranking[: ranking.index(available[0])])
        check(item["next_for_retest"] == (available[1] if len(available) > 1 else None))
        if k in {"5", "9"}:
            check(
                item["window"] == pool[0]["window"]
                and set(item["window_orders"]) == set(available)
            )
        pools[k] = pool
        gates[k] = dict(
            state="initial", rounds=0, last_release=None, counts=Counter(), due=pool[:1]
        )

    head = digest(draw)
    check(type(records) is list)
    for row in records:
        k = row["gate"]
        gate = gates[k]
        check(
            set(row)
            == {
                "gate",
                "previous",
                "assessor",
                "protocol",
                "change",
                "release",
                "results",
            }
        )
        check(
            row["previous"] == head
            and row["protocol"] == spec["protocols"][k]
            and row["assessor"] == spec["assessor"]
        )
        if not gate["rounds"]:
            check(row["release"] == spec["inventory"] and row["change"] is None)
        else:
            artifact(root, row["change"])
            if row["release"] != spec["inventory"]:
                artifact(root, row["release"])
            if gate["state"] == "repair":
                check(row["release"] != gate["last_release"])
        check(gate["due"] and len(gate["due"]) == len(row["results"]))
        states = set()
        for target, case in zip(gate["due"], row["results"], strict=True):
            check(set(case) == {"item", "window", "proofs", "status"})
            check(target == dict(item=case["item"], window=case["window"]))
            roles = set(case["proofs"])
            check(
                "conclusion" in roles
                and roles
                <= {
                    "positive",
                    "counterexample",
                    "source_check",
                    "observations",
                    "conclusion",
                    "restriction",
                }
            )
            verdict = case["status"]
            if verdict == "pass":
                check(len(roles) == 5 and "restriction" not in roles)
            elif verdict == "fail":
                check("observations" in roles)
            else:
                check(verdict == "restricted" and "restriction" in roles)
            if verdict == "pass" and k in {"4", "5", "9"}:
                if k == "4":
                    for ref in spec["new_tasks"][case["item"]].values():
                        artifact(root, ref)
                else:
                    ref = spec["traffic" if k == "5" else "experiments"][case["item"]][
                        "permission"
                    ]
                    artifact(root, ref)
            for key in case["proofs"].values():
                artifact(root, key)
            gate["counts"][verdict] += 1
            states.add(verdict)
        gate["rounds"] += 1
        gate["last_release"] = row["release"]
        if "fail" in states:
            n = len(gate["due"])
            if n == len(pools[k]):
                gate.update(state="no_fresh_case", due=[])
            else:
                gate.update(state="repair", due=pools[k][: n + 1])
        elif "restricted" in states:
            gate["state"] = "clearance"
        else:
            gate.update(state="reported_pass", due=[])
        head = digest(row)
    check(head == retained)
    result = dict(
        schema="studio-assessor-review/1",
        order_sha256=digest(draw),
        head=head,
        batches=len(records),
        gates=gates,
        independent_verified=False,
        release_eligible=False,
    )
    check(digest(result) == digest(expected))
    return dict(
        batches=len(records), summary_sha256=digest(result), release_eligible=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "ledger", "summary"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--head", required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(
                args.root,
                load(args.ledger),
                load(args.summary),
                args.archive_sha256,
                args.head,
            )
        )
    )
