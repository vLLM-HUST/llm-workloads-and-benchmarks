"""Prepare an independent CPU oracle from the pinned, original text encoder."""

from pathlib import Path
import re
import subprocess
from ..bio_acquire import require
from ..bio_catalog import digest, fingerprint
from ..bio_service.common import load, save, seal

AUTHOR = "48715468b8daa08236d05ff3310cd61db1896e94"
NAME = re.compile(r"[a-z][a-z0-9_]{0,47}")
TEMPLATE = Path(__file__).parents[1] / "data/bio_text_task.json"


def validate(spec):
    sample = load(TEMPLATE)
    require(
        set(spec) == set(sample)
        and all(
            spec[k] == sample[k]
            for k in sample
            if k not in ("name", "cases", "http", "data")
        ),
        "Unsupported text contract",
    )
    require(
        all(
            isinstance(spec[k], str)
            and NAME.fullmatch(spec[k].replace("-", "_") if k == "data" else spec[k])
            for k in ("name", "data")
        ),
        "Expected stable identities",
    )
    require(
        set(spec["cases"]) == {"lookup", "control"}
        and set(spec["http"]) == {"short", "long"},
        "Missing required scenario",
    )
    for name, values in {**spec["cases"], **spec["http"]}.items():
        require(
            isinstance(values, list)
            and all(isinstance(v, str) and 0 < len(v.strip()) <= 512 for v in values),
            "Invalid text",
        )
        if name in spec["cases"]:
            require(
                3 <= len(values) <= 8
                and len(set(values[1:])) == len(values) - 1
                and values[0] in values[1:],
                "Each retrieval case needs a unique exact-match control",
            )
        else:
            require(len(values) == 1, "One text per call")
    require(
        len(spec["http"]["short"][0]) < len(spec["http"]["long"][0]), "Length order"
    )
    return spec


def binding(root):
    task = validate(load(root / "task.json"))
    ref = load(root / "oracle.json")
    require(
        ref["task"] == fingerprint(task)
        and ref["author"] == AUTHOR
        and ref["view"] == seal(root / "view")
        and ref["view"],
        "Unbound text assets",
    )
    return dict(
        oracle=digest(root / "oracle.json"),
        task=digest(root / "task.json"),
        name=task["name"],
        assets=fingerprint(ref["view"]),
    )


def prepare(scientist, spec, root):
    import importlib.util
    import torch
    from safetensors.torch import load_file
    from models.protein.protrek.prepare_checkpoint import prepare as export

    original = scientist / ".local/models/protrek35-original"
    repo = scientist / ".local/upstream/ProTrek"
    source = repo / "model/ProTrek/text_encoder.py"

    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args])

    require(
        git("rev-parse", "HEAD").decode().strip() == AUTHOR
        and git("show", "HEAD:model/ProTrek/text_encoder.py") == source.read_bytes(),
        "Author drift",
    )
    manifest = (
        scientist / "docs/modularization/evidence/stage3-remaining-assets-20261201.json"
    )
    asset_rows = load(manifest)["models"]["m20"]["files"]
    orig = {}
    for row in asset_rows:
        rel = row["file"].split("protrek35-original/")[1]
        require(
            row["revision"] == spec["revision"]
            and row["repository"] == spec["model"]
            and digest(original / rel) == row["sha256"],
            "Edited original",
        )
        orig[rel] = row["sha256"]
    require(
        "ProTrek_35M.pt" in orig
        and "license: mit" in (original / "README.md").read_text().lower(),
        "Original source or license missing",
    )
    validate(spec)
    root.mkdir(parents=True)
    save(root / "task.json", spec)
    view = root / "view"
    export(original, view)
    state = torch.load(
        original / "ProTrek_35M.pt", map_location="cpu", weights_only=True, mmap=True
    )["model"]
    mapped = load_file(str(view / "model.safetensors"))
    require(len(mapped) == len(state) == 633, "Weight count")
    for key, t in state.items():
        i, _, suffix = key.partition(".")
        converted = (
            "temperature"
            if key == "0"
            else {
                "1": "protein_encoder.",
                "2": "text_encoder.",
                "3": "structure_encoder.",
            }[i]
            + suffix
        )
        require(
            mapped[converted].dtype == t.dtype and torch.equal(mapped[converted], t),
            "Weight conversion",
        )
    mod = importlib.util.spec_from_file_location("author_text", source)
    author = importlib.util.module_from_spec(mod)
    mod.loader.exec_module(author)
    model = author.TextEncoder(
        str(original / "BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"),
        1024,
        load_pretrained=False,
    )
    raw = {k[2:]: v for k, v in state.items() if k.startswith("2.")}
    k = "model.embeddings.position_ids"
    if k in raw and k not in model.state_dict():
        model.model.embeddings.register_buffer(
            "position_ids", raw[k].long(), persistent=True
        )
    model.load_state_dict(raw, strict=True)
    model.eval().float()
    cases = {}
    with torch.inference_mode():
        for key, docs in {**spec["cases"], **spec["http"]}.items():
            inp = model.tokenizer(
                docs, padding=True, truncation=False, return_tensors="pt"
            )
            require(inp["input_ids"].shape[1] <= 512, "Text too long")
            token = model.model(**inp).last_hidden_state
            projected = model(inp)
            emb = torch.nn.functional.normalize(projected, dim=-1)
            result = {
                "text/token_embeddings": token.tolist(),
                "text/projected": projected.tolist(),
                "text/embedding": emb.tolist(),
                "temperature": state["0"].float().tolist(),
            }
            cases[key] = dict(
                inputs={k: t.tolist() for k, t in inp.items()}, expected=result
            )
            if key in spec["cases"]:
                sims = (emb[1:].double() @ emb[0].double()).tolist()
                idx = docs[1:].index(docs[0])
                require(
                    sims.index(max(sims)) == idx
                    and sorted(sims)[-1] - sorted(sims)[-2] > 0.02,
                    "Ambiguous oracle",
                )
                cases[key].update(scores=sims, match=idx)
    require(
        len(cases["short"]["inputs"]["input_ids"][0])
        < len(cases["long"]["inputs"]["input_ids"][0]),
        "Tokenizer did not separate lengths",
    )
    save(
        root / "oracle.json",
        dict(
            author=AUTHOR,
            source=digest(source),
            manifest=digest(manifest),
            original=orig,
            view=seal(view),
            task=fingerprint(spec),
            cases=cases,
        ),
    )
    return binding(root)
