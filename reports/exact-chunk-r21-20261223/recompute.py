"""Recompute observed changes from the published aggregates, without model access."""

import json
import math
from pathlib import Path


def main():
    data = json.loads(Path(__file__).with_name("summary.json").read_text())
    for name in ("exact", "zero"):
        arm = data["arms"][name]
        windows = {(w["dataset"], w["state"]): w for w in arm["windows"]}
        if (
            not arm["sealed"]
            or len(windows) != len(arm["windows"])
            or len(windows) != 4
        ):
            raise ValueError(f"{name} needs four distinct sealed windows")
        for task, size in (("swe", 64), ("terminal", 48)):
            off, on = (windows[task, state] for state in ("off", "on"))
            for w in (off, on):
                if not w["sealed"] or w["successful"] != size or w["planned"] != size:
                    raise ValueError(f"Incomplete {name} {task} window")
                if not math.isclose(
                    w["output_tokens"] / w["wall_s"], w["output_tokens_per_second"]
                ):
                    raise ValueError("Throughput and token counts disagree")
            print(
                name, task, "output delta", on["output_tokens"] - off["output_tokens"]
            )
            for key in (
                "wall_s",
                "output_tokens_per_second",
                "mean_ttft_ms",
                "mean_tpot_ms",
            ):
                print(
                    f"  {key} {off[key]:.3f} -> {on[key]:.3f} ({on[key] / off[key] - 1:+.2%})"
                )


if __name__ == "__main__":
    main()
