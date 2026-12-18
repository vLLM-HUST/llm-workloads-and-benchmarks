"""Independent, offline readback of pinned offer schedules and prefill layouts."""

from hashlib import sha256
from pathlib import Path

from .studio_plan import canonical, decode, read, require

OFFER = "studio-offer-windows/1"
PULSE = "studio-prefill-pulses/1"
REQUESTS = "evaluation.requests.jsonl"
FILES = ("baseline.plan.jsonl", "candidate.plan.jsonl", "contrast.plan.jsonl")
ARMS = {k: ("steady", "burst", "sorted") for k in ("B01", "C01", "I02", "I06")}
ARMS.update(
    B02=("balanced", "short_A", "long_A"),
    I05=("together", "A_first", "B_first"),
    H01=("two_replicas", "tp2", "tp2_alt"),
    H02=("whole", "micro", "skew"),
    H06=("serial", "overlap"),
    H07=("device", "cpu_mlp", "copy_only"),
)
MIX = tuple(i for j in range(8) for i in (j, 15 - j))


def digest(value):
    return sha256(canonical(value)).hexdigest()


def offer(name, sizes, cycles):
    events = []
    for c in range(cycles):
        for j, i in enumerate(range(16) if name == "sorted" else MIX):
            sec = j if name == "steady" else j // 4
            cohort = None
            if name in ("together", "A_first", "B_first"):
                cohort = "AB"[i // 8]
                sec = i % 8 + 8 * (name != "together" and not name.startswith(cohort))
            elif name in ("balanced", "short_A", "long_A"):
                a = j % 4 < 2 if name == "balanced" else (i < 8) == (name == "short_A")
                cohort = "A" if a else "B"
            events.append(
                dict(
                    request_id=f"c{c}-p{i}",
                    arrival_ms=1000 * (16 * c + sec),
                    input_id=i,
                    input_tokens=sizes[i],
                    cohort=cohort,
                )
            )
    return sorted(events, key=lambda e: e["arrival_ms"])


def unit(name, ids, sizes, index):
    n = sum(sizes[k] for k in ids)
    size = 2 * 3584 * n
    base = dict(ids=ids, packed_tokens=n)
    if name in ("whole", "micro", "skew"):
        split = 7 if name == "skew" else 14
        return dict(
            base, layers_half_open=[[0, split], [split, 28]], hidden_state_bytes=size
        )
    if name in ("device", "cpu_mlp", "copy_only"):
        return dict(
            base,
            mlp_layer=0,
            mlp_device="cpu" if name == "cpu_mlp" else "accelerator",
            round_trip_bytes=0 if name == "device" else 2 * size,
            copy_barrier_before_residual=name != "device",
        )
    replicas = name == "two_replicas"
    tp = 1 if replicas else 2
    return dict(
        base,
        tp=tp,
        ranks=[index] if replicas else [0, 1],
        down_projection_mkn_per_rank=[n, 18944 // tp, 3584],
        logical_sum_operand_bytes_per_rank=0 if replicas else size,
        allreduce="none"
        if replicas
        else "alternate"
        if name == "tp2_alt"
        else "default",
    )


def pulse(name, keys, sizes, arrival):
    parts = [keys]
    if name in ("micro", "skew", "serial", "overlap"):
        parts = [keys[:2], keys[2:]]
    elif name == "two_replicas":
        parts = [[keys[0], keys[-1]], keys[1:3]]
    out = dict(
        arrival_ms=arrival,
        units=[unit(name, ids, sizes, j) for j, ids in enumerate(parts)],
    )
    if name in ("serial", "overlap"):
        out["streams"] = dict(project=["P0", "P1"], communication=["R0", "R1"])
        out["predecessors"] = dict(
            P0=[],
            P1=["P0" if name == "overlap" else "R0"],
            R0=["P0"],
            R1=["P1", "R0"],
            B0=["R0"],
            B1=["R1"],
        )
    if name in ("whole", "micro", "skew"):
        nodes = []
        for stage in range(2):
            for idx in range(len(parts)):
                deps = [[stage - 1, idx]] if stage else []
                if idx:
                    deps.append([stage, idx - 1])
                nodes.append(dict(stage=stage, microbatch=idx, wait_for=deps))
        out["stage_dependencies"] = nodes
    return out


def inspect(root, config_id, manifest_sha256):
    """Caller supplies independently pinned digests. Return quantities, never token IDs."""
    root = Path(root).absolute()
    raw = read(root / "manifest.json", 131072)
    require(sha256(raw).hexdigest() == manifest_sha256)
    m = decode(raw)
    spec = m["spec"]
    require(digest({k: v for k, v in spec.items() if k != "authorized"}) == config_id)
    require(m["runtime"] == "not_executed" and m["arrival"] == "synthetic")
    recipe = m["recipe"]
    require(recipe in ARMS and spec["recipe"] == recipe)
    layout = recipe.startswith("H")
    require(m["schema"] == (PULSE if layout else OFFER))
    require(spec["mode"] == ("pulse_pair" if layout else "offer_pair"))
    require(m["requests" if layout else "inputs"] == REQUESTS)
    mapping = dict(zip(ARMS[recipe], FILES))
    require(mapping == m["files"] and set(mapping) == m["arms"].keys())
    require(m["files_sha256"].keys() == {REQUESTS, *mapping.values()})

    def load(name):
        body = read(root / name, 6 * 1024 * 1024)
        require(sha256(body).hexdigest() == m["files_sha256"][name])
        return [decode(line) for line in body.splitlines()]

    selected = m["selected" if layout else "selection"]
    requests = load(REQUESTS)
    require(
        len(requests) == len(selected) == 16
        and len({x["ordinal"] for x in selected}) == 16
    )
    if layout:
        require(m["execution_ready"] is False and spec["order"] == "mixed")
        require(type(spec["gap_ms"]) is int and 1 <= spec["gap_ms"] <= 60000)
        require(
            m["structural_config"]
            == dict(
                hidden_size=3584,
                intermediate_size=18944,
                num_hidden_layers=28,
                num_attention_heads=28,
                num_key_value_heads=4,
                torch_dtype="bfloat16",
            )
        )
    else:
        require(type(spec["cycles"]) is int and 1 <= spec["cycles"] <= 16)
        require(m["scheduled_ms"] == spec["cycles"] * 16000)
    keys, sizes = [], {}
    for i, (r, source) in enumerate(zip(requests, selected)):
        ids = r["prompt_token_ids"]
        require(
            isinstance(ids, list)
            and ids
            and all(type(v) is int and 0 <= v < 2**32 for v in ids)
        )
        require(digest(ids) == source["sha256"] and len(ids) == source["n"])
        key = "p" + str(source["ordinal"]) if layout else i
        identity = (
            dict(request_id=key, arrival_ms=(i // 4) * spec["gap_ms"])
            if layout
            else dict(input_id=i)
        )
        require(
            canonical(r)
            == canonical(dict(identity, prompt_token_ids=ids, max_new_tokens=256))
        )
        keys.append(key)
        sizes[key] = len(ids)
    files = {}
    for name, filename in mapping.items():
        actual = load(filename)
        if layout:
            expected = [
                pulse(name, keys[i : i + 4], sizes, i // 4 * spec["gap_ms"])
                for i in range(0, 16, 4)
            ]
            units = [u for e in expected for u in e["units"]]
            (label,) = {k for u in units for k in u if "bytes" in k}
            summary = dict(
                requests=16,
                microbatches=len(units),
                logical_quantity=label,
                logical_bytes=[u[label] for u in units],
                runtime=None,
                actual_link_bytes=None,
                tokens_per_unit=[u["packed_tokens"] for u in units],
                tokens_per_pulse=[
                    sum(u["packed_tokens"] for u in e["units"]) for e in expected
                ],
            )
            require(canonical(summary) == canonical(m["arms"][name]))
            events = [(r["arrival_ms"], sizes[r["request_id"]]) for r in requests]
        else:
            expected = offer(name, sizes, spec["cycles"])
            events = [(r["arrival_ms"], r["input_tokens"]) for r in expected]
            series = [[0, 0] for _ in range(spec["cycles"] * 16)]
            for t, size in events:
                series[t // 1000][0] += 1
                series[t // 1000][1] += size
            summary = dict(
                requests=len(events),
                input_tokens=sum(s for _, s in events),
                peak_requests=max(n for n, _ in series),
                peak_input=max(s for _, s in series),
                empty_seconds=series.count([0, 0]),
                seconds=series[:16],
            )
            require(
                canonical(summary)
                == canonical({k: m["arms"][name][k] for k in summary})
            )
        require(canonical(actual) == canonical(expected))
        files[filename] = dict(
            name=name,
            sha256=m["files_sha256"][filename],
            rows=len(actual),
            events=events,
            summary=summary,
        )
    return dict(
        schema=m["schema"],
        recipe=recipe,
        view=spec["view"],
        files=files,
        selection=sorted((r["ordinal"], r["sha256"]) for r in selected),
        requests_sha256=m["files_sha256"][REQUESTS],
        output_cap=256,
    )
