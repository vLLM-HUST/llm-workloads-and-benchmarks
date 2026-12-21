"""Independently inspect Studio's planned inputs. No network or model access."""

import argparse
from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from .studio_catalog import unique

REQUESTS = "candidate.requests.jsonl"
LIMIT = 64 * 1024 * 1024


def require(ok):
    if not ok:
        raise ValueError("Invalid or inconsistent Studio plan")


def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def read(path, limit):
    require(path.resolve() == path and path.is_file() and path.stat().st_size <= limit)
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(len(raw) <= limit)
    return raw


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


def clock(spec, count):
    rate = spec["rate_rps"]
    require(type(rate) in (int, float) and 0 < rate <= 100000)
    require(spec["timing"] in {"uniform", "burst", "poisson"})
    rng = random.Random(spec["seed"])
    now = 0
    for i in range(count):
        if spec["timing"] == "uniform":
            now = 1000 * i / rate
        elif spec["timing"] == "burst":
            cycle, offset = divmod(i, 10)
            now = cycle * 10000 / rate + offset * 250 / rate
        elif i:
            now += 1000 * rng.expovariate(rate)
        yield round(now)


def expected_events(spec, counts):
    mix = spec.get("mix", {})
    if "timeline" in mix:
        names = spec["pool"].split("+")
        slots = mix["timeline"]
        require(set(mix) == {"timeline", "options", "unit", "values"})
        require(mix["unit"] == "count" and mix["values"] == counts)
        require(type(slots) is list and 1 <= len(slots) == spec["count"] <= 256)
        require(spec["timing"] == "uniform" and spec["rate_rps"] == 1)
        require(set(mix["options"]) == set(names))
        events = []
        for slot in slots:
            require(
                type(slot) is list
                and len(slot) == 3
                and all(type(v) is int for v in slot)
            )
            at, index, target = slot
            require(0 <= index < len(names) and 0 <= at <= 604800000)
            require(at >= events[-1][0] if events else at == 0)
            name = names[index]
            limits = mix["options"][name]
            require(set(limits) == {"min_input_tokens", "max_input_tokens"})
            require(all(type(v) is int for v in limits.values()))
            require(
                1
                <= limits["min_input_tokens"]
                <= target
                <= limits["max_input_tokens"]
                <= 32768 - spec["max_new_tokens"]
            )
            events.append((at, name))
        require(Counter(name for _, name in events) == counts)
        return events
    shared = {}
    events = []
    for name in spec["pool"].split("+"):
        opt = spec.get("mix", {}).get("options", {}).get(name, {})
        if {"offset_ms", "timing", "rate_rps"}.intersection(opt):
            events.extend(
                (at + opt.get("offset_ms", 0), name)
                for at in clock({**spec, **opt}, counts[name])
            )
        else:
            shared[name] = counts[name]
    total = sum(shared.values())
    used = Counter()
    for rank, at in enumerate(clock(spec, total), 1):
        name = max(
            (k for k in shared if used[k] < shared[k]),
            key=lambda k: rank * shared[k] - total * used[k],
        )
        events.append((at, name))
        used[name] += 1
    return sorted(events, key=lambda pair: pair[0])


def single_image_grid(row):
    """The frozen Studio image renderer uses one contiguous Qwen image pad span."""
    t, h, w = row["image_grid_thw"]
    count = row["visual_tokens"]
    ids = row["prompt_token_ids"]
    require(
        all(
            type(x) is int and x > 0
            for x in (t, h, w, count, row["width"], row["height"])
        )
    )
    require(
        t == 1
        and h % 2 == w % 2 == 0
        and h * w == 4 * count
        and ids.count(151655) == count
    )
    first = ids.index(151655)
    require(ids[first : first + count] == [151655] * count)


def offline_encoder():
    import os

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError("Tokenizers required for v2 plan inspection") from exc
    default = (
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots"
        / "a09a35458c702b33eeacc393d103063234e8bc28"
        / "tokenizer.json"
    )
    path = Path(os.environ.get("STUDIO_TOKENIZER_JSON", default))
    if (
        not path.exists()
        and "STUDIO_TOKENIZER_JSON" not in os.environ
        and "LOCALAPPDATA" in os.environ
    ):
        path = (
            Path(os.environ["LOCALAPPDATA"])
            / "workload-recommendation-research/qwen25vl-processor"
            / "cc594898137f460bfe9f0759e9844b3ce807cfb5"
            / "tokenizer.json"
        )
    raw = read(path.resolve(), LIMIT)
    require(
        sha256(raw).hexdigest()
        == "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    )
    return Tokenizer.from_buffer(raw)


def verify_rendering(payload, encoder):
    """Independently encode the frozen one-turn templates, then count equal prefixes."""
    records = []
    counters = {str(k): Counter() for k in (16, 32, 64, 128, 3840)}
    for line in payload.splitlines():
        row = decode(line)
        ids = row["prompt_token_ids"]
        path = row.get("image")
        if path:
            question = row["question"]
            require(
                isinstance(question, str) and question.strip() and "<|" not in question
            )
            text = (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                "<|im_start|>user\n<|vision_start|>"
                + "<|image_pad|>" * row["visual_tokens"]
                + "<|vision_end|>"
                + question
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
            offset = ids.index(151655)
        else:
            require(
                ids[:3] == [151644, 872, 198]
                and ids[-5:] == [151645, 198, 151644, 77091, 198]
            )
            question = (
                row["question"]
                if "question" in row
                else encoder.decode(ids[3:-5], skip_special_tokens=False)
            )
            require(
                isinstance(question, str)
                and question.strip()
                and "<|im_" not in question
                and "<|endoftext|>" not in question
            )
            text = (
                "<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n"
            )
        require(encoder.encode(text, add_special_tokens=False).ids == ids)
        records.append(
            [
                row["id"],
                "chat" if path else "ids",
                path,
                sha256(canonical(ids)).hexdigest(),
            ]
        )
        for width, groups in counters.items():
            n = int(width)
            if len(ids) >= n:
                fingerprint = sha256(
                    canonical([ids[:n], path if path and offset < n else None])
                ).digest()
                groups[fingerprint] += 1
    return dict(
        schema="studio-render-check/v1",
        rows=len(records),
        image_requests=sum(r[1] == "chat" for r in records),
        ordered_sha256=sha256(canonical(records)).hexdigest(),
        sharing_pairs={
            w: sum(v * (v - 1) // 2 for v in c.values()) for w, c in counters.items()
        },
    )


def check_sharing(spec, receipt, rendering, payload, total, peak):
    goal = spec["mix"]["sharing"]
    require(
        "rendering" in rendering
        and isinstance(goal, dict)
        and set(goal) == {"tokens", "pairs", "extra"}
    )
    require(all(type(v) is int for v in goal.values()) and 0 <= goal["extra"] <= 5000)
    width = str(goal["tokens"])
    counts = rendering["rendering"]["sharing_pairs"]
    require(width in counts and counts[width] == goal["pairs"])
    witness = receipt["sharing"]
    require(
        witness["status"] == "selected"
        and canonical(witness["request"]) == canonical(goal)
        and type(witness["actual_pairs"]) is int
        and witness["actual_pairs"] == counts[width]
    )
    require(
        canonical(witness["selected_exposure"])
        == canonical(dict(total=total, peak_1000ms=peak))
    )
    seen = set()
    for line in payload.splitlines():
        row = decode(line)
        pin = sha256(canonical([row["prompt_token_ids"], row.get("image")])).digest()
        require(pin not in seen)
        seen.add(pin)
    return dict(
        tokens=goal["tokens"],
        requested_pairs=goal["pairs"],
        actual_pairs=counts[width],
        unique_requests=len(seen),
        candidate_search_verified=False,
    )


def profile_factors(times, sizes, source_order, prefixes, caps, slots=None):
    """Aggregate the verified order. Never export prompt tokens or per-request times."""
    active = deque()
    short = long = near = across = 0
    by_source = Counter()
    seen = set()
    revisits = 0
    for at, n, key, prefix in zip(times, sizes, source_order, prefixes, strict=True):
        if prefix is not None:
            revisits += prefix in seen
            seen.add(prefix)
        while active and at - active[0][0] >= 1000:
            _, large, src = active.popleft()
            by_source[src, large] -= 1
            long -= large
            short -= not large
        large = n > 4096
        pairs = short if large else long
        near += pairs
        across += pairs - by_source[key, not large]
        by_source[key, large] += 1
        active.append((at, large, key))
        long += large
        short += not large
    result = dict(
        mixed_pairs_1s=near,
        cross_source_pairs_1s=across,
        repeated_first32=revisits,
        eligible_first32=sum(v is not None for v in prefixes),
        max_output_budget=max(caps),
    )
    if slots is not None:
        targets = [r[2] for r in slots]
        errors = [abs(x - y) for x, y in zip(sizes, targets, strict=True)]
        windows = Counter()
        observed = Counter()
        for at, x, y in zip(times, targets, sizes, strict=True):
            windows[at // 1000] += x
            observed[at // 1000] += y
        result["fidelity"] = dict(
            aligned=len(slots),
            mean_absolute_tokens=sum(errors) / len(errors),
            max_absolute_tokens=max(errors),
            target_tokens=sum(targets),
            window_absolute_tokens=sum(
                abs(v - observed[k]) for k, v in windows.items()
            ),
            peak_overlap=any(
                v == max(windows.values()) and observed[k] == max(observed.values())
                for k, v in windows.items()
            ),
        )
    return result


def inspect(root, receipt, *, profile=False):
    """The receipt must come from the trusted build, outside the plan directory."""
    root = root.resolve()
    if receipt.get("schema") == "studio-flores-release/1":
        require(not profile)
        from .studio_release import inspect_release

        return inspect_release(root, receipt, read(root / "manifest.json", 131072))
    require(
        receipt["schema"] in ("studio-plan-receipt/v1", "studio-plan-receipt/v2")
        and receipt["runtime"] == "not_executed"
    )
    raw = read(root / "manifest.json", 131072)
    require(sha256(raw).hexdigest() == receipt["manifest_sha256"])
    m = decode(raw)
    require(
        m["schema"] in ("studio-public-pool-recipe/1", "studio-view-images/1")
        and m["request_file"] == REQUESTS
        and m["arrival_origin"] == "synthetic"
        and m["runtime"] == "not_executed"
    )
    spec = m["spec"]
    config = {k: v for k, v in spec.items() if k != "authorized"}
    require(
        spec["mode"] == "pool_recipe"
        and sha256(canonical(config)).hexdigest() == receipt["config_id"]
    )
    files = m["files_sha256"]
    media = set(files) - {REQUESTS}
    require(
        {p.name for p in root.iterdir()}
        == {REQUESTS, "manifest.json"} | ({"media"} if media else set())
    )
    remaining = LIMIT
    if media:
        folder = root / "media"
        require(
            not folder.is_symlink()
            and {"media/" + p.name for p in folder.iterdir()} == media
        )
    for name in sorted(media):
        require(
            re.fullmatch(r"media/[0-9a-f]{64}\.img", name) and files[name] == name[6:-4]
        )
        image = read(root / name, remaining)
        require(sha256(image).hexdigest() == files[name])
        remaining -= len(image)
    payload = read(root / REQUESTS, remaining)
    require(sha256(payload).hexdigest() == files[REQUESTS])
    n = spec["count"]
    require(
        type(n) is int
        and 1 <= n <= 5000
        and payload.count(b"\n") == n
        and payload.endswith(b"\n")
    )
    totals = defaultdict(Counter)
    times, sizes, names, order_seen = [], [], set(), []
    caps, prefixes = [], []
    observed_media = set()
    pool = spec["pool"]
    sources = pool.split("+")
    options = spec.get("mix", {}).get("options", {})
    fixed = {k: v for k, v in spec.items() if k not in ("timing", "rate_rps", "seed")}
    inputs = sha256(canonical(fixed) + b"\n")
    for line in payload.splitlines():
        row = decode(line)
        key = row["id"]
        require(isinstance(key, str) and key and key not in names)
        names.add(key)
        source = row["source"] if "mix" in spec else pool
        require(source in sources)
        opt = options.get(source, {})
        bounds = {**spec["filters"], **opt}
        at = row.pop("arrival_ms")
        require(type(at) is int and (times[-1] if times else 0) <= at <= 604800000)
        ids = row["prompt_token_ids"]
        require(
            isinstance(ids, list)
            and ids
            and all(type(x) is int and x >= 0 for x in ids)
        )
        size, cap = len(ids), row["max_tokens"]
        require(
            type(cap) is int
            and 0 < cap <= 32768 - size
            and cap == opt.get("max_new_tokens", spec["max_new_tokens"])
            and bounds.get("min_input_tokens", 0)
            <= size
            <= bounds.get("max_input_tokens", 32768)
        )
        require(not row.keys() & {"images", "media", "audio", "video"})
        if "image" in row:
            single_image_grid(row)
            require(
                row["image"] in media
                and isinstance(row["question"], str)
                and row["question"].strip()
            )
            observed_media.add(row["image"])
        totals[source].update(
            requests=1, input_tokens=size, output_budget=cap, images=int("image" in row)
        )
        inputs.update(canonical(row) + b"\n")
        order_seen.append((at, source))
        times.append(at)
        sizes.append(size)
        if profile:
            caps.append(cap)
            prefixes.append(
                tuple(ids[:32]) if size >= 32 and "image" not in row else None
            )
    require(len(times) == n and observed_media == media and set(totals) == set(sources))
    counts = {k: v["requests"] for k, v in totals.items()}
    if "mix" in spec:
        values = spec["mix"]["values"]
        denom = sum(values.values())
        quotas = {s: n * values[s] // denom for s in sources}
        order = sorted(sources, key=lambda s: -(n * values[s] % denom))
        for source in order[: n - sum(quotas.values())]:
            quotas[source] += 1
        require(counts == quotas == m["selected_source_counts"])
    original = expected_events(spec, counts)
    slots = spec.get("mix", {}).get("timeline")
    if slots is not None:
        require(not media)
        for source in sources:
            points = sorted(
                (slot[2], n)
                for slot, (_, key), n in zip(slots, order_seen, sizes, strict=True)
                if key == source
            )
            require([n for _, n in points] == sorted(n for _, n in points))
    intervention = {}
    if "revisit" in spec.get("mix", {}):
        from .studio_revisit_grid import check_clock

        intervention["revisit"] = check_clock(
            [decode(line) for line in payload.splitlines()], spec, original, receipt
        )
    else:
        require(order_seen == original)
    plan = receipt["plan"]
    if slots is not None:
        require(plan["timing"] == "relative_slots" and plan["rate_rps"] is None)
    require(
        plan["origin"] == "synthetic"
        and inputs.hexdigest() == plan["inputs_and_settings_sha256"]
        and sha256(canonical(times) + b"\n").hexdigest() == plan["times_sha256"]
    )
    facts = dict(
        count=n,
        total_input=sum(sizes),
        distinct_ms=len(set(times)),
        at_once=max(Counter(times).values()),
        elapsed_ms=times[-1] - times[0],
    )
    require(all(type(plan[k]) is int and plan[k] == v for k, v in facts.items()))
    peaks = []
    for width in (10, 100, 1000):
        active = deque()
        current = high = count = 0
        for at, size in zip(times, sizes):
            active.append((at, size))
            current += size
            while at - active[0][0] >= width:
                current -= active.popleft()[1]
            count = max(count, len(active))
            high = max(high, current)
        peaks.append(dict(width_ms=width, requests=count, input_tokens=high))
    require(
        len(plan["peaks"]) == len(peaks)
        and all(
            all(
                type(expected[k]) is int and expected[k] == v for k, v in actual.items()
            )
            for actual, expected in zip(peaks, plan["peaks"])
        )
    )
    rendering = {}
    if receipt["schema"] == "studio-plan-receipt/v2":
        verified = verify_rendering(payload, offline_encoder())
        require(canonical(verified) == canonical(receipt["rendering"]))
        rendering["rendering"] = verified
    else:
        require("rendering" not in receipt)
    if "sharing" in spec.get("mix", {}):
        rendering["sharing"] = check_sharing(
            spec, receipt, rendering, payload, sum(sizes), peaks[-1]["input_tokens"]
        )
    else:
        require("sharing" not in receipt)
    if "spacing" in spec.get("mix", {}):
        from .studio_spacing import check_arm

        require("sharing" in rendering)
        rendering["spacing"] = check_arm(payload, spec, receipt)
    if profile:
        # Only validated aggregates leave this function. Do not copy the spec,
        # user text, content hashes of individual prompts, paths or row IDs.
        histograms = {key: Counter() for key in sources}
        for (_, key), size in zip(order_seen, sizes, strict=True):
            histograms[key][size] += 1
        return dict(
            schema="studio-local-profile/1",
            config_id=receipt["config_id"],
            manifest_sha256=receipt["manifest_sha256"],
            count=n,
            lengths={k: sorted(v.items()) for k, v in histograms.items()},
            factors=profile_factors(
                times, sizes, [name for _, name in order_seen], prefixes, caps, slots
            ),
            peaks=peaks,
            runtime="not_executed",
        )
    return dict(
        stage="planned_inputs_only",
        runtime="not_executed",
        config_id=receipt["config_id"],
        manifest_sha256=receipt["manifest_sha256"],
        sources=dict(totals),
        distinct_media=len(media),
        peaks=peaks,
        **intervention,
        **rendering,
        **facts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Emit validated pool length histograms and burst statistics only",
    )
    args = parser.parse_args()
    try:
        result = inspect(
            args.directory,
            decode(read(args.receipt.resolve(), 65536)),
            profile=args.profile,
        )
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ):
        parser.error("Invalid plan, mismatched receipt or unsupported schema")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
