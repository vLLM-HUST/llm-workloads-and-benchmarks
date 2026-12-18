"""Adapter for a deterministic token-generation service and an independent reference."""

import math
from ..bio_acquire import require
from ..bio_catalog import digest
from .common import inventory, load, rows


def prepare(directory, model, cases):
    """Use the author graph from a previously verified representative run."""
    from safetensors.numpy import load_file

    native = load(directory / "native.json")
    ref = load(directory / "comparison.json")
    manifest = load(directory.parents[1] / "manifest.json")
    require(
        native["passed"]
        and native["closed"]
        and not native["pilot"]
        and ref["passed"]
        and native["registry"] == ref["registry"]
        and native["profile_id"] == ref["profile_id"],
        "Unqualified reference",
    )
    assets = inventory(model)
    for filename in ["assets.json", "assets-after.json"]:
        audit = load(directory.parents[1] / filename)
        profile = audit["profiles"][native["profile_id"]]
        require(
            audit["passed"]
            and profile["passed"]
            and all(
                checksum
                == (
                    profile["runtime_config_sha256"]
                    if name == "config.json"
                    else profile["files"]["runtime/" + name]["sha256"]
                )
                for name, checksum in assets.items()
            ),
            "Model differs from registered reference",
        )
    expected = directory / "reference.safetensors"
    require(digest(expected) == ref["tensors_sha256"], "Changed reference tensor")
    tensors = load_file(expected)
    source = {
        p.name: digest(p)
        for p in (
            directory / "native.json",
            directory / "comparison.json",
            directory / "requests.jsonl",
            expected,
            directory.parents[1] / "manifest.json",
        )
    }
    records = {r["request_id"]: r for r in rows(directory / "requests.jsonl")}
    suite = {c["id"]: c for c in manifest["resolved_cases"]}
    require(cases and len(set(cases)) == len(cases), "Duplicate or empty case list")
    profiles = {}
    for name in cases:
        options = suite[name]["options"]
        require(
            options.get("temperature") == 0
            and options.get("ignore_eos")
            and options.get("num_return_sequences", 1) == 1,
            "Expected fixed greedy generation",
        )
        prompts = native["inputs"][name]["token_ids"]
        require(len(prompts) == 1, "Expected one sequence per request")
        checks = [c for c in ref["comparisons"] if c["case_id"] == name]
        require(
            checks and all(c["passed"] for c in checks), "Missing passing comparisons"
        )
        c = checks[0]
        require(records[c["request_id"]]["case_id"] == name, "Reference case mismatch")
        (seq,) = ref["references"][c["reference_id"]][0]["sequences"]
        tensor = tensors[seq["logprobs"]["tensor"]]
        ids = tensor.argmax(axis=1).tolist()
        require(
            ids == seq["argmax"] == seq["token_ids"]
            and len(ids) == options["max_new_tokens"],
            "Reference is not deterministic",
        )
        (tol,) = [
            m["threshold"]
            for m in c["metrics"]
            if m["name"].endswith("/selected_logprob")
        ]
        require(0 <= tol <= 0.05, "Unqualified tolerance")
        profiles[name] = dict(
            payload=dict(prompts=prompts, **options),
            tokens=ids,
            logprob=[float(tensor[i, t]) for i, t in enumerate(ids)],
            tolerance=tol,
        )
    return dict(
        schema="bio.http.oracle.v1",
        model=load(model / "config.json")["bio_profile"],
        registry=native["registry"],
        profile=native["profile_id"],
        assets=assets,
        reference=ref["reference"],
        source=source,
        options=native["engine_options"],
        cases=profiles,
    )


def score(item, body):
    """All outputs checked. Malformed, mismatched and non-finite outputs fail closed."""
    try:
        (row,) = body["outputs"]
        require(
            row["prompt_token_ids"] == item["payload"]["prompts"][0]
            and row["token_ids"] == item["tokens"]
            and row["finish_reason"] == "length"
            and all(type(i) is int for i in row["token_ids"]),
            "Wrong tokens",
        )
        errors = []
        for t, step, value in zip(
            item["tokens"], row["logprobs"], item["logprob"], strict=True
        ):
            x = step[str(t)]
            require(
                type(x) in (int, float) and math.isfinite(x) and math.isfinite(value),
                "Invalid logprob",
            )
            errors.append(abs(x - value))
        err = max(errors)
        return dict(passed=err <= item["tolerance"], error=err, tokens=len(errors))
    except (ValueError, KeyError, IndexError, TypeError, RuntimeError, OverflowError):
        return dict(passed=False, error=None, tokens=0)


def body_for(item, action):
    return {"prompts": []} if action == "invalid" else item["payload"]
