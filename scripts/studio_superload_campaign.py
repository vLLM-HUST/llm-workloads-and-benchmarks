"""Convert the reviewed public SuperLoad series to Studio's campaign contract."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

from studio_service_diagnostics import superload, SL_PIN
from vllm_hust_benchmark.studio_results import (
    contract,
    digest,
    observation,
    plan_row,
    run,
    save,
)


def convert(root, output):
    verified = superload(root)
    source = (root / "measurements.zip").read_bytes()
    if sha256(source).hexdigest() != SL_PIN:
        raise ValueError("Evidence changed")
    with ZipFile(BytesIO(source)) as z:
        plan = json.loads(z.read("plan.json"))
        seeds = json.loads(z.read("seed.json"))["requests"]
        roster = [
            plan_row(
                i,
                i,
                req["prompt_sha256"],
                req["arrival_ms"],
                16,
                expected=seeds[i]["output_sha256"],
                reload_bytes=req["blocks"] * verified["environment"]["page_bytes"],
            )
            for i, req in enumerate(plan["requests"])
        ]
        workload = dict(
            config_id=None,
            manifest_sha256=verified["plan_sha256"],
            plan=roster,
            plan_sha256=digest(roster),
            group_sha256=verified["plan_sha256"],
        )
        env = dict(
            verified["environment"],
            stack="vllm-ascend",
            tp=1,
            pp=1,
            dp=1,
            replicas=1,
            precision="bf16",
            graphs=False,
            apc=False,
            external_kv=True,
            speculative=False,
            step_tokens=6144,
            context_tokens=6144,
            model_revision=None,
            engine_revision=None,
            template_sha256=None,
            kv_bytes=2**31,
            cache_state="seeded",
            sampling="temperature-0-ignore-eos",
            max_seqs=16,
        )
        header = contract(
            workload,
            environment=env,
            quality=dict(mode="exact", scorer="seed-token-sha256", minimum=None),
            clock=dict(
                domain="client_monotonic", error_ns=None, token_source="engine_stream"
            ),
            protocol=dict(
                pairs=2,
                rounds=3,
                window="first_submit_to_last_finish",
                schedule="open_loop",
                baseline="fifo",
                warmups=1,
                binding="plan_and_connector",
            ),
            limits=dict(max_delay_ns=None, ttft_ms=None, tail_ms=None, tpot_ms=None),
        )
        arms = []
        for name, variant in verified["results"].items():
            arms.append(
                dict(
                    id=name,
                    component="superload" if name != "fifo" else None,
                    implementation_sha256=digest(
                        [verified["revision"], name, variant["config"]]
                    ),
                    activation="connector_policy",
                    settings_sha256=digest(variant["config"]),
                )
            )
        runs = []
        for label in verified["order"]:
            raw = z.read(label + ".json")
            trial = json.loads(raw)
            arm = label.removesuffix("-reverse")
            pair = 1 if label == arm else 2
            rounds = []
            for i, rows in enumerate(trial["trials"]):
                events = []
                for p, row in zip(roster, rows, strict=True):
                    start = round(row["arrival_ms"] * 1e6)
                    events.append(
                        observation(
                            p,
                            request_id=row["request_id"],
                            payload_sha256=p["payload_sha256"],
                            status="ok",
                            submitted_ns=start,
                            first_token_ns=start + round(row["ttft_ms"] * 1e6),
                            finished_ns=round(row["finished_ms"] * 1e6),
                            output_tokens=row["output_tokens"],
                            output_sha256=row["output_sha256"],
                            loaded_bytes=row["kv_bytes"],
                            trigger_count=int(trial["phase"] == "superload"),
                        )
                    )
                rounds.append(dict(index=i, events=events))
            runs.append(
                run(
                    header,
                    pair=pair,
                    process=label,
                    attempt=1,
                    arm=next(item for item in arms if item["id"] == arm),
                    rounds=rounds,
                    receipt_sha256=sha256(raw).hexdigest(),
                )
            )
        return save(
            output, header, arms, runs, origin="historical", source_sha256=SL_PIN
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(convert(args.root, args.output))
