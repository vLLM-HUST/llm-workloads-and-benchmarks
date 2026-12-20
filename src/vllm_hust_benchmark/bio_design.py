"""Fixed offline studies. Preserve the identity of the registered five-case suite."""

from copy import deepcopy
from pathlib import Path
from .bio_catalog import CORE, derive, fingerprint, select
from .bio_registry import read_document
from .bio_acquire import require

MODES = ("stability", "scale")
FAMILIES = ("esm", "progen")
CASE_LIMITS = {"esm": 1022, "progen": 1015}
STEADY = {"stability": 10, "scale": 5}
BOOTSTRAP = {"resamples": 20000, "seed": 1729, "confidence": 0.95}


def scale_suite(parent, family):
    """Construct batched controls using identical inputs, in identical order."""
    index = {c["id"]: c for c in parent["cases"]}
    base = index[CORE[0 if family == "esm" else 3]]
    context = parent["engine_options"]["max_model_len"]
    require(
        context == 1024 and parent["engine_options"]["max_num_seqs"] == 4,
        "Unsupported engine limits",
    )
    if family == "progen":
        require(
            base["options"]["max_new_tokens"] == 8
            and base["options"]["ignore_eos"]
            and not base["options"]["temperature"],
            "Generation budget changed",
        )
    cases = []
    for length in (32, 128, 512, CASE_LIMITS[family]):
        sample = {"record_id": "P0A8V2", "length": length, "start": 0}
        cases.append(
            base
            | dict(
                id=f"{family}_n{length}",
                samples=[sample],
                scale={32: "short", 128: "medium", 512: "long"}.get(
                    length, "boundary_max"
                ),
            )
        )
    for key, lengths in (
        ("equal2", [128] * 2),
        ("equal4", [128] * 4),
        ("mixed4", [32, 128, 256, 512]),
    ):
        samples = []
        for i, length in enumerate(lengths):
            sample = {
                "record_id": "P0A8V2",
                "length": length,
                "start": sum(lengths[:i]),
            }
            samples.append(sample)
            cases.append(
                base
                | dict(
                    id=f"{family}_{key}_item{i}",
                    samples=[sample],
                    scale={32: "short", 128: "medium", 256: "medium", 512: "long"}[
                        length
                    ],
                )
            )
        cases.append(
            base | dict(id=f"{family}_{key}", samples=samples, scale="mixed_batch")
        )
    suite = derive(parent, [base["id"]])
    suite["cases"] = cases
    suite["id"] = "scale_" + family + "_" + fingerprint(cases)[:12]
    suite["protocol"] = suite["protocol"] | {
        "independent_starts": 3,
        "steady_repetitions": 5,
    }
    return suite


def design(root, mode):
    require(mode in MODES, "Unknown study")
    (job,) = select(Path(root), suite="core")
    parent = read_document(job["parent"])
    if mode == "stability":
        suite = deepcopy(derive(parent, CORE[:3]))
        suite["protocol"]["independent_starts"] = 8
        suite["id"] = "stability_" + fingerprint(suite)[:12]
        return {"esm": job | {"suite": suite}}
    return {family: job | {"suite": scale_suite(parent, family)} for family in FAMILIES}


def launches(mode, jobs):
    steps = []
    if mode == "stability":
        require(list(jobs) == ["esm"], "Need an ESM calibration")
        for pair, order in enumerate(("AB", "BA", "AB", "BA")):
            for arm in order:
                steps.append(
                    dict(
                        family="esm",
                        pair=pair,
                        arm=arm,
                        order=order,
                        modes=["full", "light"]
                        if pair in (0, 3)
                        else ["light", "full"],
                    )
                )
    else:
        require(
            mode == "scale" and set(jobs) == set(FAMILIES), "Need both scaling profiles"
        )
        for idx in range(3):
            for f in FAMILIES if idx != 1 else FAMILIES[::-1]:
                steps.append(dict(family=f, repeat=idx, modes=["full"]))
    for i, step in enumerate(steps):
        cases = [c["id"] for c in jobs[step["family"]]["suite"]["cases"]]
        offset = len(cases) * step.get("repeat", 0) // 3
        step.update(index=i, targets=cases[offset:] + cases[:offset])
    return steps


def schedule(mode, step):
    for case in step["targets"]:
        yield case, "first", "full", 0
        for r in range(2):
            yield case, "warmup", "full", r
        for level in step["modes"]:
            for r in range(STEADY[mode]):
                yield case, "steady", level, r
    if mode == "scale":
        for r in (0, 1):
            yield step["family"] + "_n32", "recovery", "full", r
