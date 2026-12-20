"""Independently bind four synthetic clocks to the same material and revisit identities."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from .studio_plan import LIMIT, REQUESTS, canonical, decode, inspect, read, require
from .studio_spacing import evidence, between

CELLS = ("short_light", "short_heavy", "long_light", "long_heavy")


def check_clock(rows, spec, original, receipt):
    mix = spec["mix"]
    c = mix["revisit"]
    require("spacing" not in mix and mix["sharing"]["pairs"] == 1)
    require(
        set(c) == {"cell", "short_ms", "long_ms", "light", "heavy"}
        and c["cell"] in CELLS
    )
    require(
        all(type(c[k]) is int for k in c if k != "cell")
        and 0 <= c["light"] < c["heavy"] <= len(rows) - 3
        and c["heavy"] < c["short_ms"] < c["long_ms"] <= 604800000 - len(rows)
    )
    require(canonical(receipt["sharing"]["revisit"]) == canonical(c))
    require(
        receipt["plan"]["timing"] == "revisit_grid"
        and receipt["plan"]["rate_rps"] is None
    )
    ordered = sorted(rows, key=lambda r: r["id"])
    require(
        all(
            r["id"] == f"mix-{i + 1:06}" and r["source"] == original[i][1]
            for i, r in enumerate(ordered)
        )
    )
    _, _, _, edges = evidence(ordered, mix["sharing"]["tokens"])
    ((first, second),) = edges
    gap, level = c["cell"].split("_")
    times = {first: 0, second: c[gap + "_ms"]}
    available = [r["id"] for r in ordered if r["id"] not in times]
    for i, key in enumerate(available, 1):
        times[key] = (
            c["short_ms"] * i // (c["heavy"] + 1)
            if i <= c[level]
            else c["long_ms"] + (c["short_ms"] // (c["heavy"] + 1)) * i
        )
    require(
        [(r["arrival_ms"], r["id"]) for r in rows]
        == sorted((v, k) for k, v in times.items())
    )
    return dict(
        cell=c["cell"], gap_ms=times[second], inside=c[level], grid_verified=False
    )


def check_contrasts(plans, width):
    reference = None
    cells = {}
    for key in CELLS:
        rows = plans[key]
        ids, times, sizes, edges = evidence(rows, width)
        (edge,) = edges
        if reference is None:
            reference = (ids, edge)
        require(reference == (ids, edge) and times == sorted(set(times)))
        at = {r["id"]: r["arrival_ms"] for r in rows}
        start, end = map(at.get, edge)
        (inside,) = between(rows, width)
        cells[key] = dict(
            **inside,
            total_input=sum(sizes),
            end_ms=times[-1],
            between_ids=[r["id"] for r in rows if start < r["arrival_ms"] < end],
            at=at,
        )
    for level in ("light", "heavy"):
        lo, hi = [cells[gap + "_" + level] for gap in ("short", "long")]
        require(lo["gap_ms"] < hi["gap_ms"] and lo["between_ids"] == hi["between_ids"])
        require({k for k in ids if lo["at"][k] != hi["at"][k]} == {edge[1]})
    for gap in ("short", "long"):
        lo, hi = [cells[gap + "_" + level] for level in ("light", "heavy")]
        require(
            lo["gap_ms"] == hi["gap_ms"]
            and set(lo["between_ids"]) < set(hi["between_ids"])
        )
        require(
            {k for k in ids if lo["at"][k] != hi["at"][k]}
            == set(hi["between_ids"]) - set(lo["between_ids"])
        )
    require(len({c["end_ms"] for c in cells.values()}) == 1)
    for cell in cells.values():
        del cell["at"]
        del cell["between_ids"]
    return dict(
        cells=cells,
        requests=len(ids),
        material_sha256=sha256(canonical(ids)).hexdigest(),
        edge_sha256=sha256(canonical(edge)).hexdigest(),
    )


def verify(root):
    plans = {}
    configs = set()
    pins = {}
    for cell in CELLS:
        folder = root / cell
        receipt = decode(read(root / (cell + ".json"), 65536))
        checked = inspect(folder, receipt)
        require(checked["revisit"]["cell"] == cell)
        manifest = read(folder / "manifest.json", 131072)
        require(sha256(manifest).hexdigest() == checked["manifest_sha256"])
        meta = decode(manifest)
        spec = meta["spec"]
        spec["mix"]["revisit"].pop("cell")
        configs.add(canonical(spec))
        payload = read(folder / REQUESTS, LIMIT)
        require(sha256(payload).hexdigest() == meta["files_sha256"][REQUESTS])
        plans[cell] = [decode(line) for line in payload.splitlines()]
        pins[cell] = checked["manifest_sha256"]
    require(len(configs) == 1)
    width = spec["mix"]["sharing"]["tokens"]
    return dict(
        schema="studio-revisit-grid/v1",
        stage="verified_planned_inputs",
        ranking_eligible=False,
        width=width,
        manifests=pins,
        **check_contrasts(plans, width),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root.resolve()), sort_keys=True, indent=2))
