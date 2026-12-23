"""Only frozen, registered fixtures. Keep model imports out of offline review."""

from pathlib import Path

from .bio_catalog import catalog, fingerprint, CORE, digest
from .bio_acquire import save
from .bio_design import scale_suite

CELL = "scgpt_mixed_tokens"
SIZES = ("esm_n32", "esm_n128", "esm_n512", "esm_n1022")
ASSETS = Path(".local/models")
UPSTREAM = Path(".local/upstream")


def inputs(group):
    from experiments.benchmark.representative.suite import (
        load_registry,
        validate_suite,
        prepare,
    )

    family = "scgpt_tasks" if group == "cell" else "sequence_prototypes"
    _, reg, path, data = next(x for x in catalog(Path(".")) if x[0] == family)
    registry = load_registry(reg)
    s, cases = validate_suite(path, data, registry)
    if group == "scale":
        s = scale_suite(s, "esm")
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            spec = Path(tmp) / "scale.json"
            save(spec, s)
            s, cases = validate_suite(spec, data, registry)
    wanted = {"scale": SIZES, "cell": (CELL,), "esm": CORE[:3]}[group]
    jobs = []
    for key in wanted:
        c = next(c for c in cases if c["id"] == key)
        b = registry.bind(c["profile_id"], c["task_id"])
        pre = prepare(c, ASSETS, UPSTREAM, registry)
        jobs.append((c, b, pre))
    return s, registry, jobs


def oracle(out):
    import torch
    from safetensors.torch import save_file

    out.mkdir()
    state = None
    table = {}
    tensors = {}
    with torch.inference_mode():
        for group in ("esm", "scale"):
            suite, _, jobs = inputs(group)
            for c, b, pre in jobs:
                key = c["id"]
                source = b.component("reference")
                if state is None:
                    state = source.load(b.profile, ASSETS, UPSTREAM)
                expected = source.expected(state, b, c, pre, None)
                table[key] = dict(
                    case=fingerprint(c),
                    prepared=fingerprint(pre),
                    gates=fingerprint(suite["gates"]),
                    count=len(expected),
                )
                for i, row in enumerate(expected):
                    for k in ("token_embeddings", "mean_embedding"):
                        tensors[f"{key}.{i}.{k}"] = (
                            torch.as_tensor(row[k]).cpu().contiguous()
                        )
                print(key, len(expected), flush=True)
    save_file(tensors, out / "esm.safetensors")
    save(out / "esm.json", dict(items=table, sha256=digest(out / "esm.safetensors")))


if __name__ == "__main__":
    import sys

    oracle(Path(sys.argv[1]))
