from hashlib import sha256
from types import SimpleNamespace
import pytest
from vllm_hust_benchmark.studio_experiment import execute
from vllm_hust_benchmark.studio_plan import REQUESTS, canonical
from vllm_hust_benchmark.studio_results import digest


def test_independent_mixed_preflight(tmp_path):
    data = b"".join(
        canonical(dict(group=g, arrival_ms=i, prompt_token_ids=list(range(i + 1))))
        + b"\n"
        for i, g in enumerate(["A", "B", "C"])
    )
    (tmp_path / REQUESTS).write_bytes(data)
    pin = sha256(data).hexdigest()
    spec = dict(
        model="example",
        tokenizer_sha256="a" * 64,
        template_sha256="b" * 64,
        counts=dict(A=1, B=1, C=1),
        max_tokens=1,
        sequence_sha256=pin,
    )
    manifest = dict(
        schema="studio-token-mix/1", spec=spec, files_sha256={REQUESTS: pin}
    )
    args = SimpleNamespace(
        plan=tmp_path,
        mixed_manifest=digest(manifest),
        tokenizer_sha256="a" * 64,
        model="example",
        port=8000,
        max_requests=3,
        max_output_tokens=6,
        parallel=1,
        duration_s=2,
        timeout_s=1,
        max_failures=1,
        file=None,
        context=32,
        mod="baseline",
        arm="off",
        score=False,
        prefill_only=True,
        environment="cpu",
        output=tmp_path / "out",
        send=False,
        confirm=None,
    )
    (tmp_path / "manifest.json").write_bytes(canonical(manifest))
    check = execute(args)
    assert check["diagnostic"] == "prefill-1" and check["requests"] == 3
    assert (
        check["confirm"]
        != execute(SimpleNamespace(**{**vars(args), "prefill_only": False}))["confirm"]
    )
    for patch in (
        {"model": "other"},
        {"tokenizer_sha256": "0" * 64},
        {"score": True},
        {"goal": "throughput:5"},
    ):
        with pytest.raises(ValueError):
            execute(SimpleNamespace(**{**vars(args), **patch}))
    for patch in ({"counts": {"A": 3}}, {"max_tokens": 2}):
        changed = {**manifest, "spec": {**spec, **patch}}
        (tmp_path / "manifest.json").write_bytes(canonical(changed))
        args.mixed_manifest = digest(changed)
        with pytest.raises(ValueError):
            execute(args)
    (tmp_path / "manifest.json").write_bytes(canonical(manifest))
    args.mixed_manifest = digest(manifest)
    (tmp_path / REQUESTS).write_bytes(data + b"\n")
    with pytest.raises(ValueError):
        execute(args)
