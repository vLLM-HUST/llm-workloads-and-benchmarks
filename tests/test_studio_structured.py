from hashlib import sha256

import pytest

from vllm_hust_benchmark import studio_structured as s


def offer_fixture(root, change=None):
    spec = dict(mode="offer_pair", recipe="I06", cycles=1, view="fixture")
    names = dict(zip(("steady", "burst", "sorted"), s.FILES))
    requests = [
        dict(input_id=i, prompt_token_ids=[i], max_new_tokens=256) for i in range(16)
    ]
    selected = [dict(ordinal=i, n=1, sha256=s.digest([i])) for i in range(16)]
    files = {s.REQUESTS: requests}
    summaries = {}
    for key, filename in names.items():
        order = (
            range(16)
            if key == "sorted"
            else [0, 15, 1, 14, 2, 13, 3, 12, 4, 11, 5, 10, 6, 9, 7, 8]
        )
        width = 1 if key == "steady" else 4
        files[filename] = [
            dict(
                request_id=f"c0-p{i}",
                input_id=i,
                cohort=None,
                input_tokens=1,
                arrival_ms=j // width * 1000,
            )
            for j, i in enumerate(order)
        ]
        n = 16 // width
        summaries[key] = dict(
            requests=16,
            input_tokens=16,
            peak_input=width,
            peak_requests=width,
            empty_seconds=16 - n,
            seconds=[[width, width]] * n + [[0, 0]] * (16 - n),
        )
    if change:
        change(files)
    pins = {}
    for file, rows in files.items():
        raw = b"".join(s.canonical(r) + b"\n" for r in rows)
        (root / file).write_bytes(raw)
        pins[file] = sha256(raw).hexdigest()
    manifest = dict(
        schema=s.OFFER,
        runtime="not_executed",
        arrival="synthetic",
        recipe="I06",
        spec=dict(spec, authorized=True),
        scheduled_ms=16000,
        selection=selected,
        files=names,
        inputs=s.REQUESTS,
        arms=summaries,
        files_sha256=pins,
    )
    (root / "manifest.json").write_bytes(s.canonical(manifest))
    return root, s.digest(spec), s.digest(manifest)


def test_join(tmp_path):
    args = offer_fixture(tmp_path)
    result = s.inspect(*args)
    assert len(result["files"]) == 3
    assert result["files"][s.FILES[1]]["events"][:4] == [(0, 1)] * 4
    with pytest.raises(ValueError):
        s.inspect(tmp_path, "0" * 64, args[2])
    (tmp_path / s.REQUESTS).write_bytes(b"")
    with pytest.raises(ValueError):
        s.inspect(*args)


@pytest.mark.parametrize(
    "change",
    [
        lambda f: f[s.REQUESTS][0].update(prompt_token_ids=[2]),
        lambda f: f[s.REQUESTS][0].update(max_new_tokens=257),
        lambda f: f[s.FILES[0]][0].update(input_id=15),
        lambda f: f[s.FILES[1]][0].update(arrival_ms=1),
        lambda f: f[s.FILES[2]][1].update(cohort="A"),
        lambda f: f[s.FILES[2]][1].update(input_tokens=True),
    ],
)
def test_rehashed_changes(tmp_path, change):
    with pytest.raises(ValueError):
        s.inspect(*offer_fixture(tmp_path, change))


def test_microbatch():
    keys = list("abcd")
    sizes = dict(zip(keys, (1, 2, 3, 4)))
    row = s.pulse("micro", keys, sizes, 1000)
    assert [u["packed_tokens"] for u in row["units"]] == [3, 7]
    assert row["stage_dependencies"][-1]["wait_for"] == [[0, 1], [1, 0]]
    assert row["units"][0]["hidden_state_bytes"] == 3 * 3584 * 2
    assert s.pulse("skew", keys, sizes, 1000)["units"][0]["layers_half_open"] == [
        [0, 7],
        [7, 28],
    ]
