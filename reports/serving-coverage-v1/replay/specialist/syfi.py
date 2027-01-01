"""TraceLab v0.0.2 fixed sessions. Independent, sequential, APC-off load test."""

import json
from pathlib import Path
import random
import time

from probe import digest, replay

source = Path("syfi_input.json").read_bytes()
assert (
    digest(source)
    == "9807a7862e6eb0280b7feae13ea63a5604b2b8019d0f5c9b54ed79195912037b"  # pragma: allowlist secret - dataset revision or content digest
)
rng = random.Random(0)


def pool(n):
    return [rng.randrange(300, 32000) for _ in range(n)]


report = []
for sid, s in json.loads(source).items():
    history = []
    for idx, prefix, append, output, wait, line in s["seq"]:
        prompt = history[:prefix] + pool(max(0, prefix - len(history))) + pool(append)
        assert len(prompt) == prefix + append and len(prompt) + output <= 49152
        k = "syfi-" + sid + "-" + str(idx)
        r = replay(prompt, output, k)
        valid = (
            r["ok"]
            and r["inputs"] == len(prompt)
            and r["outputs"] == len(r["token_ids"]) == output
        )
        report.append(
            dict(
                label=k,
                session=sid,
                idx=idx,
                line=line,
                prefix=prefix,
                append=append,
                output=output,
                wait_ms=wait,
                ok=valid,
            )
        )
        print(k, valid, r["inputs"], r["outputs"], len(r["token_ids"]), flush=True)
        assert valid
        history = prompt + r["token_ids"]
        time.sleep(wait / 1000)
assert len(report) == 20 and sum(x["output"] for x in report) == 6904
Path("syfi_result.json").write_text(json.dumps(report, indent=1))
