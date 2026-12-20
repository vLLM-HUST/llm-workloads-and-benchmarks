"""Bind an offline trial to the registered configuration and its exact selected file."""

import argparse
from hashlib import sha256
from importlib.resources import files
import json
import re
from pathlib import Path

from .studio_project_defaults import PIN, check, verify, digest, registry
from .studio_catalog import unique

PROFILE_PIN = "a5b73d6d92253bfc2564439ea76ae79a7093719caaaba33932205b2778bab648"


def check_new_trial(component):
    # The archived profile predates source verification. Do not rewrite old receipts.
    check(component not in {"instance-controller", "kv-controller"})


def selection(config_id, component, target, profile):
    raw = (
        files("llm_serving_workloads.studio")
        .joinpath("project-profiles-v1.json")
        .read_bytes()
    )
    check(sha256(raw).hexdigest() == PROFILE_PIN)
    profiles = json.loads(raw, object_pairs_hook=unique)
    check(profiles["registry"] == PIN and profiles["measured"] is False)
    match = (
        profiles["results"]
        .get(config_id, {})
        .get("hits", {})
        .get(profile, {})
        .get(component)
    )
    check(match is not None and target in match["targets"])
    return match["file"], match["sha256"]


def identity(
    config_id, component, target, profile, manifest_sha256, name, group_sha256
):
    doc = dict(
        schema="studio-trial-binding/1",
        config_id=config_id,
        component=component,
        target=target,
        profile=profile,
        profile_sha256=PROFILE_PIN,
        manifest_sha256=manifest_sha256,
        file=name,
        group_sha256=group_sha256,
    )
    raw = json.dumps(
        doc, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return dict(**doc, binding_sha256=sha256(raw).hexdigest())


def pipeline_margin(units):
    """Schedule each stage separately. Use a fresh pipeline for each pulse."""
    check(len(units) == 8 and all(type(v) is int and v > 0 for v in units))

    def finish(chunks, ratio):
        first = second = 0
        for length in chunks:
            first += 14 * length
            second = max(first, second) + 14 * length * ratio
        return second

    results = []
    for ratio in (0.5, 1, 2):
        saved = []
        for i in range(0, 8, 2):
            chunks = units[i : i + 2]
            saved.append(finish([sum(chunks)], ratio) - finish(chunks, ratio))
        results.append(
            dict(
                stage2_cost_ratio=ratio,
                per_pulse=saved,
                mean_break_even=sum(saved) / len(saved),
            )
        )
    return results


def pipeline_review(root, result):
    from .studio_decisions import roster
    from .studio_structured import inspect

    cid = result["config_id"]
    manifest = result["manifest_sha256"]
    report = inspect(root, cid, manifest)
    check(report["recipe"] == "H02")
    base = report["files"]["baseline.plan.jsonl"]
    candidate = report["files"]["candidate.plan.jsonl"]
    check(base["name"] == "whole" and candidate["name"] == "micro")
    check(
        candidate["sha256"] == result["group_sha256"]
        and base["events"] == candidate["events"]
    )
    check([t for t, _ in base["events"]] == [1000 * (i // 4) for i in range(16)])
    sizes = candidate["summary"]["tokens_per_unit"]
    check(
        [sum(sizes[i : i + 2]) for i in range(0, 8, 2)]
        == base["summary"]["tokens_per_unit"]
    )
    common = roster(root, cid, manifest, report["requests_sha256"])
    check(
        len(common["plan"]) == 16
        and all(r["max_tokens"] == 256 for r in common["plan"])
    )
    record = dict(
        schema="studio-pipeline-pair/1",
        config_id=cid,
        manifest_sha256=manifest,
        baseline_sha256=base["sha256"],
        candidate_sha256=candidate["sha256"],
        requests_sha256=report["requests_sha256"],
        plan_sha256=common["plan_sha256"],
        requests=len(common["plan"]),
        stage_layers=[14, 14],
        gap_ms=1000,
        microbatch_tokens=sizes,
    )
    return dict(
        pair_sha256=sha256(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        plan_sha256=common["plan_sha256"],
        requests=16,
        gap_ms=1000,
        margin=pipeline_margin(sizes),
        executed=False,
        scored=False,
        ranking_eligible=False,
    )


ROUTES_PIN = "6edd588319736304fe305f8f699371c498ba2c9a065eb107655516ce224c1bae"


def check_use(config_id, component, binding, use, use_sha256):
    raw = (
        files("llm_serving_workloads.studio")
        .joinpath("mod-routes-v1.json")
        .read_bytes()
    )
    check(sha256(raw).hexdigest() == ROUTES_PIN)
    mods = json.loads(raw, object_pairs_hook=unique)["rows"]
    (mod,) = [r for r in mods if r["id"] == component and r["role"] == "optimization"]
    check(isinstance(use, str) and use in mod["uses"])
    case = registry().get(config_id)
    check(case is not None and any(row["use"] == use for row in case["bindings"]))
    record = dict(
        schema="studio-use-binding/1",
        use=use,
        binding_sha256=binding,
        routes_sha256=ROUTES_PIN,
    )
    pin = sha256(
        json.dumps(record, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    check(pin == use_sha256)
    return dict(record, use_sha256=pin)


def bind(
    directory,
    config_id,
    component,
    target,
    profile,
    expected,
    *,
    use=None,
    use_sha256=None,
):
    check_new_trial(component)
    name, pin = selection(config_id, component, target, profile)
    verified = verify(config_id, directory)
    root = Path(directory)
    result = identity(
        config_id, component, target, profile, verified["manifest_sha256"], name, pin
    )
    check(result["binding_sha256"] == expected)
    if use is not None or use_sha256 is not None:
        result["use_binding"] = check_use(
            config_id, component, expected, use, use_sha256
        )
    raw = (root / "manifest.json").read_bytes()
    check(sha256(raw).hexdigest() == result["manifest_sha256"])
    manifest = json.loads(raw, object_pairs_hook=unique)
    hashes = manifest["files_sha256"]
    check(hashes.get(name) == pin == digest(root / name))
    paired = {}
    if component == "pipeline-microbatch-migration":
        check(name == "candidate.plan.jsonl")
        for k in ("baseline.plan.jsonl", "evaluation.requests.jsonl"):
            check(hashes.get(k) == digest(root / k))
            paired[k] = hashes[k]
        result["pipeline"] = pipeline_review(root.absolute(), result)
    result.update(companion_files=paired, executed=False, scored=False)
    if manifest["spec"]["mode"] == "offer_pair":
        from .studio_offer_roster import scheduled

        group = name.removesuffix(".plan.jsonl")
        roster, _ = scheduled(root.absolute(), config_id, group)
        check(roster["group_sha256"] == pin)
        result.update(
            offer_group=group,
            plan_sha256=roster["plan_sha256"],
            requests=len(roster["plan"]),
        )
    return result


def check_offer(workload, config_id, group, component, target, profile, expected):
    name, pin = selection(config_id, component, target, profile)
    check(
        workload["config_id"] == config_id
        and group + ".plan.jsonl" == name
        and workload["group_sha256"] == pin
    )
    doc = identity(
        config_id, component, target, profile, workload["manifest_sha256"], name, pin
    )
    check(expected == doc["binding_sha256"])
    return doc


def check_pair(header):
    if "offer_pair" in header:
        pair = header["offer_pair"]
        check(
            "offer_trial" in header
            and isinstance(pair, dict)
            and set(pair) == {"id", "arm"}
        )
        check(
            isinstance(pair["id"], str)
            and re.fullmatch("[0-9a-f]{32}", pair["id"])
            and pair["arm"] in ("off", "on")
        )
        return pair


def receipt_trial(header):
    """Return verified selectors only, never free text embedded in an external receipt."""
    trial = header["offer_trial"]
    work = header["workload"]
    check(isinstance(trial, dict) and isinstance(trial.get("file"), str))
    group = trial["file"].removesuffix(".plan.jsonl")
    check(group in ("baseline", "candidate", "contrast"))
    args = tuple(trial[k] for k in ("component", "target", "profile", "binding_sha256"))
    check(all(isinstance(x, str) for x in args))
    expected = check_offer(work, work["config_id"], group, *args)
    check(
        trial == expected
        and work["config_id"] in registry()
        and registry()[work["config_id"]]["manifest"] == work["manifest_sha256"]
    )
    return args


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--use")
    parser.add_argument("--use-sha256")
    for field in (
        "directory",
        "config_id",
        "component",
        "target",
        "profile",
        "expected",
    ):
        parser.add_argument(field)
    try:
        print(json.dumps(bind(**vars(parser.parse_args())), sort_keys=True))
    except (ValueError, OSError, KeyError, TypeError):
        parser.error(
            "Trial, configuration, file or binding does not match the registered plan."
        )
