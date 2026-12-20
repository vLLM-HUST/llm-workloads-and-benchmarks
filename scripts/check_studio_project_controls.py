"""Rebuild five-project control facts from original historical records."""

import json
from pathlib import Path
import sys

import check_studio_attempt_diagnostics as tasks
import check_studio_mmlu_tails as tails
import check_studio_science_reach as science
from check_studio_project_five import REV


def rebuild(mmlu, hle, frontier, swe, terminal):
    timers = tails.review(mmlu)
    grades = science.review(hle, frontier)
    agents = tasks.review(swe, terminal)
    tasks.require(timers["revision"] == agents["revision"] == REV)
    facts = {}
    for key, value in timers["results"].items():
        name, metric, pct = key.split("/")
        if pct != "5":
            continue
        mod = {"microflow": "prefill-microflow", "vspec": "vspec"}[name]
        facts[f"{mod}/{metric}"] = dict(
            delta=[p["crossed"] - p["recovered"] for p in value["pairs"]],
            emerging=value["emerging"],
            escaped=value["escaped"],
        )
    for key, g in grades.items():
        batch, track, group, mode = key.split("/")
        tasks.require(g["revision"] == REV)
        if batch != "earlier" and group in ("all", "image") and mode == "judge_intact":
            facts[f"{track}/{group}"] = {
                k: g[k] for k in ("n", "excluded", "repeat", "missed", "cut_correct")
            }
    for name, setting in [
        ("swe-bench-pro", "50/600"),
        ("terminal-bench-2.1", "10/900"),
    ]:
        for unit in ("recorded", "http"):
            group = agents["profiles"][f"{name}/{unit}/{setting}"]
            for tag in ("refusal", "no_submission"):
                if tag == "refusal" or name == "swe-bench-pro" and unit == "recorded":
                    facts[f"{name}/{unit}/{tag}"] = group[tag]
    tasks.require(len(facts) == 17)
    return dict(revision=REV, facts=facts)


if __name__ == "__main__":
    print(json.dumps(rebuild(*map(Path, sys.argv[1:])), sort_keys=True))
