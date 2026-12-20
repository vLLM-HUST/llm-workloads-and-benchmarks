"""Recompute development comparisons and the benchmark figure, offline."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def saving(before, after):
    return 100 * (1 - after / before)


def paired(rows, n, before, after):
    assert len(rows) == n
    a = sum(row[before] for row in rows)
    b = sum(row[after] for row in rows)
    assert a > 0 and b > 0
    print(f"{before} -> {after}: {a:.5f} -> {b:.5f} s, {saving(a, b):.2f}%")
    return saving(a, b)


def aggregate(rows, kind, n):
    waves = [r for r in rows if r["kind"] == kind]
    assert sorted(w["index"] for w in waves) == [0, 1]
    assert all(w["planned"] == w["successful"] == n for w in waves)
    wall = sum(w["wall_s"] for w in waves)
    tokens = sum(w["output_tokens"] for w in waves)
    ttft = sum(w["ttft_s"] for w in waves) / len(waves)
    tpot = sum(w["tpot_ms"] for w in waves) / len(waves)
    truncated = sum(w["truncated"] for w in waves)
    print(
        f"{kind}: {tokens} tokens, {truncated} capped, {wall:.3f} s, "
        f"{tokens / wall:.2f} tok/s, TTFT {ttft:.4f} s, TPOT {tpot:.2f} ms"
    )
    return wall, ttft, tokens / wall


def figure(values):
    labels = [
        ("R19", "Terminal  /  same capture, dispatch off"),
        ("R19", "Terminal  /  decode-only service"),
        ("R20", "Long batch  /  GDN vs GDN + EC"),
        ("R20", "SWE-bench Pro  /  native vs EC"),
        ("R20", "Terminal-Bench  /  native vs EC"),
    ]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 424" '
        'width="960" height="424" role="img">',
        "<title>Exact Chunk | Historical development comparisons</title>",
        '<rect width="960" height="424" rx="16" fill="#f3f7fa"/>',
        '<g font-family="Arial, sans-serif" fill="#13293f">',
        '<text x="30" y="40" font-size="24" font-weight="bold">'
        "Exact Chunk  /  Qwen3.5-35B-A3B</text>",
        '<text x="930" y="39" font-size="16" text-anchor="end">'
        "2 x Ascend 910B2  |  TP2  |  MTP4  |  C8</text>",
        '<path d="M30 59 H930 M30 239 H930" stroke="#cad8e1"/>',
        '<text x="30" y="88" font-size="18" font-weight="bold">'
        "Wall time saved  /  fixed output</text>",
        '<text x="30" y="268" font-size="18" font-weight="bold">'
        "Mean TTFT reduction  /  natural replay, variable output</text>",
    ]
    for i, ((version, label), percent) in enumerate(zip(labels, values, strict=True)):
        y = [121, 162, 203, 301, 342][i]
        color = "#006f64" if i < 3 else "#245daf"
        width = 17 * percent
        lines.extend(
            [
                f'<text x="30" y="{y + 6}" fill="{color}" font-size="16" '
                f'font-weight="bold">{version}</text>',
                f'<text x="86" y="{y + 6}" font-size="18">{label}</text>',
                f'<rect x="451" y="{y - 10}" width="{width:.2f}" height="20" '
                f'rx="4" fill="{color}"/>',
                f'<text x="{465 + width:.2f}" y="{y + 7}" font-size="20" '
                f'font-weight="bold" fill="{color}">{percent:.2f}%</text>',
            ]
        )
    lines.extend(
        [
            '<text x="30" y="396" font-size="16" fill="#425b72">'
            "R19 prototype  /  R20 wheel 0.2.0    ·    Excludes startup    ·    "
            "Development results only</text>",
            "</g>",
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    terminal = data["r19_terminal_s"]
    values = [
        paired(terminal, 6, "captured_off", "ec"),
        paired(terminal, 6, "decode_only", "ec"),
        paired(data["r20_gdn_s"], 2, "gdn", "gdn_ec"),
    ]
    paired(data["r19_stack_s"], 4, "off", "on")
    replay = data["r20_replay"]
    for kind, n in [("swe", 64), ("terminal", 48)]:
        a = aggregate(replay["native"], kind, n)
        b = aggregate(replay["ec"], kind, n)
        print(
            f"wall saved {saving(a[0], b[0]):.2f}%, "
            f"TTFT saved {saving(a[1], b[1]):.2f}%, "
            f"output rate change {-saving(a[2], b[2]):+.2f}%"
        )
        values.append(saving(a[1], b[1]))
    chart = HERE / "comparison.svg"
    svg = figure(values)
    if args.write:
        chart.write_text(svg, encoding="utf-8", newline="\n")
    elif chart.read_text(encoding="utf-8") != svg:
        raise SystemExit("comparison.svg differs from the recomputed summary")


if __name__ == "__main__":
    main()
