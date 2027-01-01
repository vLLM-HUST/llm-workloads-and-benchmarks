import collections
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

p = Path("syfi.jsonl.gz")
assert (
    hashlib.sha256(p.read_bytes()).hexdigest()
    == "11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65"  # pragma: allowlist secret - dataset revision or content digest
)
sessions = collections.defaultdict(list)
with gzip.open(p) as f:
    for r, line in enumerate(f):
        a = json.loads(line)
        sessions[a["session_id"]].append(
            [
                int(a["round_index"]),
                max(0, a["prefix_tokens"]),
                max(1, a["newly_append_tokens"]),
                max(1, a["output_tokens"]),
                sum(max(0, t["tool_wall_latency_ms"] or 0) for t in a["tools"]),
                r,
            ]
        )
assert len(sessions) == 8058 and r + 1 == 665453
ids = list(sessions)
perm = np.random.default_rng(0).permutation(len(sessions))
order = sorted(range(len(ids)), key=str)[:3]
selected = {}
for idx in order:
    k = ids[perm[idx]]
    rows = sorted(sessions[k], key=lambda x: x[0])
    rows[-1][4] = 0
    selected[str(idx)] = {
        "source_sha": hashlib.sha256(k.encode()).hexdigest(),
        "seq": rows,
    }
    print(
        idx,
        len(rows),
        sum(i[3] for i in rows),
        sum(i[4] for i in rows),
        max(sum(i[1:4]) for i in rows),
    )
print("total", sum(i[3] for s in selected.values() for i in s["seq"]))
assert (
    sum(len(s["seq"]) for s in selected.values()) == 20
    and sum(i[3] for s in selected.values() for i in s["seq"]) == 6904
)
assert max(sum(i[1:4]) for s in selected.values() for i in s["seq"]) == 46646
Path("syfi_input.json").write_bytes(json.dumps(selected, indent=1).encode())
