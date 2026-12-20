"""Check each row against frozen publisher positions and offline input token fingerprints."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from .studio_plan import REQUESTS, LIMIT, canonical, decode, inspect, read, require
from .studio_results import digest

SUMMARY = "944c35b4dc9f6605d694ee4880b39a8aabf77c304841b4be044b3db1a9be22b6"
SOURCE = "5edd23604c11418a3c862785b4a3f26da7dbde4fa7433584b7bef9fecd3654eb"
READER = "02a7b9e3354a02e334e6c91010678e05a988cfb7e9278bf94d93b8e2082330de"


def locked(path, pin):
    raw = read(path, LIMIT)
    require(sha256(raw).hexdigest() == pin)
    return decode(raw)


def rank_selection(lengths, count, seed):
    ordered = sorted(enumerate(lengths), key=lambda p: (p[1], p[0]))
    bounds = [len(ordered) * j // count for j in range(count + 1)]
    random = Random(seed)
    return sorted(random.choice(ordered[a:b])[0] for a, b in zip(bounds, bounds[1:]))


def selected(directory, profiles, key, binding):
    original = locked(directory / "summary.json", SOURCE)
    summaries = locked(profiles / "summary.json", SUMMARY)
    data = original["sources"][key]
    split = binding["split"]
    (track,) = [t for t in data["tracks"] if t["split"] == split]
    pins = {
        g["profile_sha256"]
        for g in summaries["groups"]
        if g["source"] == key and g["train"] == split
    }
    require(len(pins) == 1 and binding["selection_sha256"] == track["selection_sha256"])
    name = key + "-" + split + ".json"
    local = locked(directory / name, track["selection_sha256"])
    profile = locked(profiles / name, pins.pop())
    i, seed, size = binding["contrast"], binding["seed"], binding["budget"]
    require(
        type(i) is type(seed) is type(size) is int
        and 0 <= i < len(track["contrasts"])
        and seed in original["seeds"]
        and size in original["budgets"]
    )
    method = binding["method"]
    if method == "token_strata":
        require(i == 0)
        ids = rank_selection(profile["train"]["lengths"], size, seed)
    else:
        ids = local["choices"][i]["selected"][str(size)][method][seed]
    require(len(set(ids)) == len(ids) == size)
    locators = [dict(path=local["train"][j][2], rows=local["train"][j][3]) for j in ids]
    origin = dict(
        summary=SOURCE,
        provider=READER,
        tokenizer=summaries["tokenizer"],
        revision=data["revision"],
        selected_positions=digest(locators),
        assets={r["path"]: data["assets"][r["path"]] for r in locators},
    )
    return origin, [
        (r["rows"][0], profile["train"]["fingerprints"][j])
        for r, j in zip(locators, ids)
    ]


def check_rows(rows, expected):
    require(len(rows) == len(expected))
    for i, (row, (position, pin)) in enumerate(zip(rows, expected)):
        require(
            set(row)
            == {"id", "source_row", "max_tokens", "arrival_ms", "prompt_token_ids"}
        )
        require(
            row["id"] == f"selected-{i + 1:06}"
            and type(row["source_row"]) is int
            and row["source_row"] == position
            and digest(row["prompt_token_ids"]) == pin
        )


def verify_binding(manifest, rows, directory, profiles):
    """Check the exact objects used by the caller, without reopening the plan."""
    require(directory is not None and profiles is not None)
    require(
        set(manifest)
        == {
            "spec",
            "provenance",
            "schema",
            "arrival_origin",
            "runtime",
            "request_file",
            "files_sha256",
        }
    )
    require(
        manifest["schema"] == "studio-public-pool-recipe/1"
        and manifest["runtime"] == "not_executed"
        and manifest["arrival_origin"] == "synthetic"
        and manifest["request_file"] == REQUESTS
        and set(manifest["files_sha256"]) == {REQUESTS}
    )
    spec = manifest["spec"]
    require(
        set(spec)
        == {
            "pool",
            "count",
            "mode",
            "filters",
            "timing",
            "seed",
            "rate_rps",
            "split_sampling",
            "max_new_tokens",
        }
        and spec["filters"] == {}
        and spec["timing"] == "uniform"
    )
    binding = spec["split_sampling"]
    require(
        set(binding)
        == {
            "method",
            "contrast",
            "budget",
            "split",
            "seed",
            "template",
            "selection_sha256",
        }
        and binding["template"] == "studio-input-fields/v1"
        and type(spec["seed"]) is int
        and spec["seed"] == binding["seed"]
        and spec["count"] == binding["budget"]
    )
    origin, expected = selected(directory, profiles, spec["pool"], binding)
    require(canonical(origin) == canonical(manifest["provenance"]))
    check_rows(rows, expected)
    return dict(
        **binding,
        unique_prompts=len({pin for _, pin in expected}),
        checked_rows=len(expected),
        frozen_tokens=SUMMARY,
        frozen_selection=SOURCE,
        selected_positions=origin["selected_positions"],
    )


def selection_marker(manifest, rows):
    return (
        "split_sampling" in manifest["spec"]
        or "selected_positions" in manifest.get("provenance", {})
        or any(str(row.get("id", "")).startswith("selected-") for row in rows)
    )


def check(root, directory, profiles):
    plan = root / "plan"
    receipt = decode(read(root / "receipt.json", 65536))
    require(receipt["schema"] == "studio-plan-receipt/v2")
    report = inspect(plan, receipt)
    manifest = locked(plan / "manifest.json", report["manifest_sha256"])
    raw = read(plan / REQUESTS, LIMIT)
    require(sha256(raw).hexdigest() == manifest["files_sha256"][REQUESTS])
    report["split_sampling"] = verify_binding(
        manifest, [decode(line) for line in raw.splitlines()], directory, profiles
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                check(
                    args.root.resolve(),
                    args.directory.resolve(),
                    args.profiles.resolve(),
                ),
                sort_keys=True,
                allow_nan=False,
            )
        )
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ArithmeticError,
        IndexError,
        AttributeError,
        RecursionError,
    ):
        parser.error("Unverified input selection or changed rendered plan")
