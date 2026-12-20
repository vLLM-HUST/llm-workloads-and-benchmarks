"""Local T1 static preflight. Does not import the engine, send requests or authorize execution."""

import argparse
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import sys

HISTORY = "d175c3e7f43bc4a41ad9f77841d4450203a993a79d6e6a6096aa51a07e937685"
PLAN = "839721248894d599e011c6356d920dc308355958da2f8737902e9f3da6c29951"
ROOTS = ("microflow", "kvmat", "betterscale", "vllm", "vllm_ascend")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def pinned(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, "input_digest_mismatch")
    return data


def source_status(root, files):
    result = {"expected": len(files), "matching": 0, "different": [], "missing": []}
    if root is None:
        return dict(result, status="not_supplied")
    base = root.resolve(strict=True)
    require(base.is_dir(), "invalid_package_directory")
    for path, expected in files.items():
        target = base / path
        require(target.resolve().is_relative_to(base), "package_path_escape")
        if not target.is_file():
            result["missing"].append(path)
        elif digest(target.read_bytes()) != expected:
            result["different"].append(path)
        else:
            result["matching"] += 1
    result["status"] = "matched" if result["matching"] == len(files) else "blocked"
    return result


def versions(expected):
    result = {}
    for package, pin in expected.items():
        try:
            actual = metadata.version(package)
        except metadata.PackageNotFoundError:
            actual = None
        result[package] = dict(expected=pin, installed=actual, match=actual == pin)
    return result


def model_status(folder, contract):
    if not folder:
        return {"status": "not_supplied"}
    files = {}
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
    ):
        f = folder / name
        if f.is_file():
            files[name] = digest(f.read_bytes())
    require("config.json" in files, "missing_model_config")
    cfg = json.loads((folder / "config.json").read_bytes())
    template = "chat_template.jinja" in files
    if "tokenizer_config.json" in files:
        template = template or bool(
            json.loads((folder / "tokenizer_config.json").read_bytes()).get(
                "chat_template"
            )
        )
    architecture = contract["architecture"] in (cfg.get("architectures") or [])
    complete = (
        architecture
        and template
        and {"tokenizer.json", "tokenizer_config.json"} <= files.keys()
    )
    return dict(
        status="metadata_only" if complete else "blocked",
        architecture_match=architecture,
        template_present=template,
        metadata_sha256=files,
        weights_verified=False,
    )


def compare_lengths(lengths, records):
    require(
        len(lengths) == len(records) == 16
        and all(type(n) is int and n > 0 for n in lengths),
        "invalid_rendered_lengths",
    )
    changed = [
        r["position"]
        for n, r in zip(lengths, records)
        if n != r["observed_input_tokens"]
    ]
    return dict(
        status="lengths_only" if not changed and max(lengths) <= 2502 else "blocked",
        mismatched_positions=changed,
        over_limit=sum(n > 2502 for n in lengths),
        max_tokens=max(lengths),
        total=sum(n * (4 if r["probe"] else 2) for n, r in zip(lengths, records)),
        token_identity_verified=False,
    )


def render(folder, rows, records):
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(folder.resolve(strict=True)), local_files_only=True, trust_remote_code=False
    )
    lengths = []
    for r in rows:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )["input_ids"]
        require(
            isinstance(ids, list) and all(type(x) is int and x >= 0 for x in ids),
            "invalid_token_ids",
        )
        lengths.append(len(ids))
    return compare_lengths(lengths, records)


def audit(history, plan_dir, roots, model_dir=None, render_chat=False):
    contract = json.loads(pinned(history, HISTORY))["contract"]
    plan = json.loads(pinned(plan_dir / "plan.json", PLAN))
    rows = list(
        map(json.loads, pinned(plan_dir / "inputs.jsonl", plan["sha256"]).splitlines())
    )
    require(
        len(rows) == 16
        and sum(r["probe"] for r in plan["records"]) == 8
        and not plan["authorized"],
        "bad_plan",
    )
    for r, p in zip(rows, plan["records"], strict=True):
        require(
            set(r) == {"prompt"} and digest(r["prompt"].encode()) == p["prompt_sha256"],
            "changed_prompt",
        )
    files = {}
    for k in ROOTS:
        group = {
            path.split("/", 1)[1]: v
            for path, v in contract["files"].items()
            if path.startswith(k + "/")
        }
        require(group, "empty_package")
        files[k] = source_status(roots.get(k), group)
    packages = versions(contract["versions"])
    model = model_status(model_dir, contract)
    encoding = {"status": "not_checked"}
    if render_chat:
        require(model["status"] == "metadata_only", "missing_or_wrong_model")
        encoding = render(model_dir, rows, plan["records"])
    missing = ["package:" + k for k, r in packages.items() if not r["match"]]
    missing += ["source:" + k for k, r in files.items() if r["status"] != "matched"]
    if model["status"] != "metadata_only":
        missing.append("model_metadata")
    if encoding["status"] != "lengths_only":
        missing.append("chat_lengths")
    return dict(
        schema="studio-t1-preflight/1",
        history=HISTORY,
        plan=PLAN,
        python=list(sys.version_info[:3]),
        packages=packages,
        source_files=files,
        model=model,
        rendering=encoding,
        static_gaps=missing,
        static_match=not missing,
        requires_manual_review=[
            "image_and_driver_identity",
            "weight_revision",
            "tokenizer_and_serving_template_identity",
            "imports_and_runtime_flags",
            "exclusive_device_capacity",
            "probe_and_budget_approval",
        ],
        authorized=False,
        device_checked=False,
        new_inference=0,
        score=None,
        ranking_eligible=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("history", type=Path)
    p.add_argument("plan", type=Path)
    for k in ROOTS:
        p.add_argument("--" + k.replace("_", "-"), type=Path)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--render-chat", action="store_true")
    a = p.parse_args()
    try:
        result = audit(
            a.history,
            a.plan,
            {k: getattr(a, k) for k in ROOTS},
            a.model_dir,
            a.render_chat,
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        ImportError,
        OSError,
        RuntimeError,
    ):
        p.error(
            "Cannot verify local inputs or render chat. Check locked artifacts and compatible local packages."
        )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["static_match"] else 3


if __name__ == "__main__":
    sys.exit(main())
