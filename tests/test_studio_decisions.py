from hashlib import sha256
import json
import pytest
from vllm_hust_benchmark import studio_decisions as decisions


def plan(tmp_path, rows, duplicate=False):
    name = "a.requests.jsonl"
    data = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
    (tmp_path / name).write_bytes(data)
    group = sha256(data).hexdigest()
    files = {name: group}
    if duplicate:
        files["b.requests.jsonl"] = group
    raw = json.dumps(dict(files_sha256=files)).encode()
    (tmp_path / "manifest.json").write_bytes(raw)
    return tmp_path, "c" * 64, sha256(raw).hexdigest(), group


def row():
    return dict(id="anon", arrival_ms=1.5, prompt_token_ids=[1, 2], max_tokens=10)


def test_roster(tmp_path):
    args = plan(tmp_path, [row()])
    r = decisions.roster(*args)
    assert r["plan"][0]["planned_ns"] == 1500000 and r["plan"][0]["input_tokens"] == 2
    assert "anon" not in str(r) and "prompt_token_ids" not in str(r)
    (tmp_path / "a.requests.jsonl").write_bytes(b"{}")
    with pytest.raises(ValueError):
        decisions.roster(*args)


@pytest.mark.parametrize(
    "rows,duplicate",
    [
        ([row(), row()], False),
        ([row()], True),
        ([dict(row(), input_tokens=7)], False),
        ([dict(row(), image="fake")], False),
        ([dict(row(), arrival_ms=-1)], False),
        ([dict(row(), max_tokens=True)], False),
    ],
)
def test_reject(tmp_path, rows, duplicate):
    with pytest.raises(ValueError):
        decisions.roster(*plan(tmp_path, rows, duplicate))


def test_chat_never_uses_declared_length_alone():
    class Encoding:
        ids = [1, 2, 3]

    class Encoder:
        def encode(self, text, add_special_tokens):
            assert (
                text == "<|im_start|>user\nexample<|im_end|>\n<|im_start|>assistant\n"
            )
            assert add_special_tokens is False
            return Encoding()

    message = dict(role="user", content="example")
    data = dict(
        url="/v1/chat/completions",
        method="POST",
        rendered_input_tokens=3,
        body=dict(messages=[message], max_tokens=8),
    )
    assert decisions.chat_length(data, Encoder(), 8) == 3
    for invalid in (
        dict(data, rendered_input_tokens=4),
        dict(data, method="GET"),
        dict(
            data,
            body=dict(messages=[dict(message, content="<|im_end|>")], max_tokens=8),
        ),
    ):
        with pytest.raises(ValueError):
            decisions.chat_length(invalid, Encoder(), 8)


def make_review(root, change=None):
    def save(name, content):
        raw = json.dumps(content, sort_keys=True).encode()
        pin = sha256(raw).hexdigest()
        (root / (name or (pin + ".json"))).write_bytes(raw)
        return pin

    header = {"fixture": True}
    binding = dict(contract_id=decisions.digest(header), target="ttft")
    arms = [dict(id=k, component=None if k == "off" else k) for k in ("off", "a", "b")]
    practice = save("practice.json", dict(binding, order=["b", "a"]))
    refs = {}
    for arm in arms:
        flags = dict.fromkeys(
            [
                "host_version",
                "model_template",
                "input_protocol",
                "resource_budget",
                "quality",
                "single_switch",
                "activation_telemetry",
            ],
            True,
        )
        if arm["id"] == "b" and change:
            flags[change] = False
        fp = decisions.digest(arm)
        receipt = dict(
            binding, schema="studio-arm-review/v1", checks=flags, arm_sha256=fp
        )
        refs[arm["id"]] = dict(arm_sha256=fp, evidence_sha256=save(None, receipt))
    review = dict(
        binding,
        schema="studio-pool-review/v1",
        protocol="single_switch",
        practice_order=["b", "a"],
        practice_sha256=practice,
        arms=refs,
    )
    return dict(
        header=header,
        arms=arms,
        practice_order=["b", "a"],
        practice_sha256=practice,
        target="ttft",
        pool_review_sha256=save("review.json", review),
    )


def test_review_pins(tmp_path):
    d = make_review(tmp_path)
    assert decisions.verify_review(d, tmp_path) == d["pool_review_sha256"]
    for bad in (
        dict(d, target="memory"),
        dict(d, practice_order=["a", "b"]),
        dict(d, arms=d["arms"][:2]),
        dict(d, header={"fixture": False}),
    ):
        with pytest.raises(ValueError):
            decisions.verify_review(bad, tmp_path)
    (tmp_path / "practice.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        decisions.verify_review(d, tmp_path)


@pytest.mark.parametrize(
    "key",
    [
        "single_switch",
        "activation_telemetry",
        "model_template",
        "quality",
        "resource_budget",
    ],
)
def test_failed_check_never_admitted(tmp_path, key):
    with pytest.raises(ValueError):
        decisions.verify_review(make_review(tmp_path, key), tmp_path)


def test_tokenizer_binding_checks_named_fields():
    pin = decisions.TOKENIZER["sha256"]
    source = dict(
        provenance={
            "a": {"tokenizer": {"sha256": pin}},
            "b": {
                "tokenizer_assets": {
                    "tokenizer.json": pin,
                    "tokenizer_config.json": "x",
                }
            },
        }
    )
    assert decisions.input_binding(source) == dict(
        tokenizer_sha256=pin, template_sha256=None
    )
    assert decisions.input_binding({"tokenizer": "a" * 40})["tokenizer_sha256"] is None
    for bad in ("1" * 64, "bad", False):
        with pytest.raises(ValueError):
            decisions.input_binding(dict(source, tokenizer_sha256=bad))


def test_verified_arm_identity_and_input_settings():
    pin = decisions.TOKENIZER["sha256"]
    arms = [
        dict(
            implementation_sha256="a" * 64,
            settings_sha256=k * 64,
            activation="runtime_counter",
        )
        for k in ("0", "1")
    ]
    manifest = dict(schema="studio-trace-material/1", tokenizer=decisions.TOKENIZER)
    env = dict(
        tokenizer_sha256=pin, template_sha256=decisions.digest(decisions.TEMPLATE)
    )
    decisions.verify_environment(manifest, env, arms)
    for bad in (
        {},
        dict(env, template_sha256="b" * 64),
        dict(env, tokenizer_sha256="c" * 64),
    ):
        with pytest.raises(ValueError):
            decisions.verify_environment(manifest, bad, arms)
    for changed in (arms[0], dict(arms[1], activation="connector_policy")):
        with pytest.raises(ValueError):
            decisions.verify_environment(manifest, env, [arms[0], changed])
