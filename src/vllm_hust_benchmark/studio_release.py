"""Reconstruct release order from frozen FLORES split/row/token commitments, without a service."""

from hashlib import sha256
import json
from pathlib import Path

from .studio_plan import REQUESTS, LIMIT, read, canonical, decode, require

SCHEMA = "studio-flores-release/1"
TOKENIZER = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
ARMS = ("arrival", "buffered", "sorted")
# Each commitment hashes the 64 original [source_row, rendered token IDs] pairs, in source order.
PINS = {
    "devtest/eng_Latn": "7f795456a9c914e765ba6927cd88e56efca8ec4480d63886386e566d1cb1cbb9",
    "devtest/hin_Deva": "3c7d96c023f1ab690fb2787276a5d8e001458c8b897f53c27cc94f5f38e0c1aa",
    "devtest/fra_Latn": "685db0c11163008ebdce3493d034a4e9cebbc84f52b3c429ce9a1abc3b6a180c",
    "dev/eng_Latn": "56596f42e470582a24f73c52c3fc510df3e272e5049f5873de3e66958dce4069",
    "dev/hin_Deva": "47fb4643315addc89c0204e087cd2eede8df2370c93223780fd7201c89022025",
    "dev/zho_Hans": "f08df4a2ba361c59e508ed40fea887ae5dae843b63e32dfbe8ed1723736d6d0e",
    "devtest/zho_Hans": "a886ffdd43c536f98d7cc77d796bc2ce42236d3c250995077b7a9ff11e56b573",
    "dev/fra_Latn": "5bf0646ce3352baf8e9deb43062502c1614b429ec2d5b3ff7b0364c58095f7fe",
}


def digest(x):
    return sha256(canonical(x)).hexdigest()


def inspect_release(root, receipt, raw):
    m = decode(raw)
    cfg = m["spec"]
    require(
        set(cfg)
        == {"mode", "pool", "split", "language", "arm", "count", "input_sha256"}
    )
    arm = cfg["arm"]
    require(
        arm in ARMS
        and cfg["mode"] == "flores_release"
        and cfg["pool"] == "FLORES200"
        and type(cfg["count"]) is int
        and cfg["count"] == 64
    )
    require({p.name for p in root.iterdir()} == {"manifest.json", REQUESTS})
    data = read(root / REQUESTS, LIMIT)
    pin = sha256(raw).hexdigest()
    require(
        raw
        == canonical(
            dict(
                schema=SCHEMA,
                spec=cfg,
                files_sha256={REQUESTS: sha256(data).hexdigest()},
                tokenizer_sha256=TOKENIZER,
                runtime="not_executed",
            )
        )
    )
    require(
        receipt
        == dict(
            schema=SCHEMA,
            config_id=digest(cfg),
            manifest_sha256=pin,
            runtime="not_executed",
        )
    )
    rows = list(map(decode, data.splitlines()))
    require(len(rows) == 64)
    ordered = sorted(rows, key=lambda r: r["source_ordinal"])
    pairs = [[r["source_row"], r["prompt_token_ids"]] for r in ordered]
    require(digest(pairs) == PINS[cfg["split"] + "/" + cfg["language"]])
    original = [
        dict(
            id=f"flores-{key}",
            source_row=key,
            source_ordinal=i,
            original_ms=10 * i,
            prompt_token_ids=values,
            max_tokens=256,
        )
        for i, (key, values) in enumerate(pairs)
    ]
    require(digest(original) == cfg["input_sha256"])
    indices = list(range(64))
    if arm == "sorted":
        indices.sort(key=lambda i: (i // 32, len(pairs[i][1]), i))
    expected = [
        dict(
            original[i],
            arrival_ms=10 * i if arm == "arrival" else 310 + 320 * (i // 32),
        )
        for i in indices
    ]
    require(data == b"".join(canonical(r) + b"\n" for r in expected))
    return dict(
        stage="planned_inputs_only",
        runtime="not_executed",
        config_id=digest(cfg),
        manifest_sha256=pin,
        count=64,
        split=cfg["split"],
        language=cfg["language"],
        input_sha256=cfg["input_sha256"],
        arm=arm,
        release_groups=len({r["arrival_ms"] for r in expected}),
        mean_wait_ms=sum(r["arrival_ms"] - r["original_ms"] for r in expected) / 64,
        moved=sum(i != j for j, i in enumerate(indices)),
        sequence_sha256=digest(
            [[r["arrival_ms"], r["prompt_token_ids"], 256] for r in expected]
        ),
    )


def verify_set(folder):
    reports = []
    for arm in ARMS:
        receipt = decode(read(folder / (arm + ".receipt.json"), 65536))
        root = folder / arm
        report = inspect_release(root, receipt, read(root / "manifest.json", 131072))
        require(report["arm"] == arm)
        reports.append(report)
    require(
        len({r["input_sha256"] for r in reports}) == 1
        and len({r["sequence_sha256"] for r in reports}) == 3
    )
    return dict(stage="offline_readback", arms=reports, ranking_eligible=False)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    try:
        print(json.dumps(verify_set(args.directory.resolve())))
    except (ValueError, KeyError, TypeError, OSError, AttributeError, RecursionError):
        p.error("Unverified FLORES input or release schedule")
