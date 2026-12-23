"""Prepare a registered, fixed input set and independent numerical references."""

import json
from pathlib import Path
from experiments.benchmark.representative.suite import (
    load_registry,
    validate_suite,
    prepare,
)
from vllm_hust_benchmark.bio_catalog import fingerprint

docs = Path("docs/benchmark")
reg = load_registry(docs / "registered_scgpt_tasks_registry.json")
suite, cases = validate_suite(
    docs / "registered_scgpt_tasks_suite.json", docs / "data/scgpt", reg
)
assets, upstream = Path(".local/models"), Path(".local/upstream")


def rows(plan):
    if list(plan["selection"]["suites"]) != ["scgpt_tasks"]:
        raise ValueError("Expected the registered cell workload")
    for item in plan["selection"]["items"]:
        name = item["id"].split("/")[1]
        c = next(c for c in cases if c["id"] == name)
        if (
            fingerprint(next(row for row in suite["cases"] if row["id"] == name))
            != item["case_sha256"]
        ):
            raise ValueError("Case definition drift")
        b = reg.bind(c["profile_id"], c["task_id"])
        pre = prepare(c, assets, upstream, reg)
        yield item, c, b, pre


def oracle(plan, dest):
    import torch
    from safetensors.torch import save_file

    dest.mkdir()
    info = {}
    state = None
    tensors = {}
    with torch.inference_mode():
        for item, c, b, pre in rows(plan):
            ref = b.component("reference")
            if state is None:
                state = ref.load(b.profile, assets, upstream)
            expected = ref.expected(state, b, c, pre, None)
            meta = {}
            for k, v in expected.items():
                if k in {"embedding", "cell_emb", "token_embeddings"}:
                    tensors[c["id"] + "." + k] = (
                        torch.as_tensor(v, dtype=torch.float32).contiguous().clone()
                    )
                else:
                    meta[k] = v
            info[item["id"]] = {"input": fingerprint(pre), "meta": meta}
            print(c["id"], list(meta), flush=True)
    save_file(tensors, dest / "reference.safetensors")
    (dest / "reference.json").write_text(
        json.dumps(info, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    import sys

    oracle(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
