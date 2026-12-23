"""Text retrieval is a new benchmark readout, not an extra native model endpoint."""

import sys
from pathlib import Path
import statistics as st
from ..bio_acquire import require
from ..bio_catalog import fingerprint
from ..bio_service.common import clock, load, save, log, rows
from .reference import validate


def judge(value, reference, protocol):
    import numpy as np

    ref = reference["expected"]
    require(
        set(value)
        == set(ref)
        == {"text/embedding", "text/token_embeddings", "text/projected", "temperature"},
        "Output fields differ",
    )
    metrics = {}
    ok = True
    for name, base in ref.items():
        x = np.asarray(value[name])
        y = np.asarray(base)
        require(
            x.shape == y.shape
            and x.size > 0
            and x.dtype.kind == "f"
            and np.isfinite(x).all()
            and np.isfinite(y).all(),
            "Invalid tensor",
        )
        if name == "temperature":
            require(x.size == 1 and float(x.item()) > 0, "Invalid temperature")
            ok &= bool(np.max(np.abs(x - y)) <= 1e-5)
            continue
        norm = np.linalg.norm(x, axis=-1)
        require(
            (norm > 0).all() and (np.linalg.norm(y, axis=-1) > 0).all(), "Zero vector"
        )
        rms = float(np.sqrt(np.sum((x - y) ** 2) / np.sum(y**2)))
        cosine = float(
            np.min(np.sum(x * y, axis=-1) / (norm * np.linalg.norm(y, axis=-1)))
        )
        metrics[name] = dict(relative_rms=rms, cosine=cosine)
        ok &= rms <= protocol["max_relative_rms"] and cosine >= protocol["min_cosine"]
    z = np.array(value["text/embedding"])
    unit = float(np.max(abs(np.linalg.norm(z, axis=1) - 1)))
    ok &= unit <= protocol["norm_atol"]
    if "scores" in reference:
        scores = z[1:] @ z[0]
        error = float(np.max(abs(scores - reference["scores"])))
        hit = int(np.argmax(scores))
        metrics["ranking"] = dict(top1=hit, error=error)
        ok &= hit == reference["match"] and error <= protocol["score_atol"]
    return dict(passed=bool(ok), norm_error=unit, metrics=metrics)


def tasks(contract):
    p = contract["protocol"]
    for case in contract["cases"]:
        for phase, n in [
            ("first", 1),
            ("warmup", p["warmup"]),
            ("steady", p["steady"]),
        ]:
            for j in range(n):
                yield case, phase, j


def replay(root):
    spec = validate(load(root / "task.json"))
    oracle = load(root / "oracle.json")
    require(oracle["task"] == fingerprint(spec), "Task differs")
    readings = {k: [] for k in spec["cases"]}
    opened = load(root / "opened.json")
    last = opened["ready"]
    count = 0
    for row, (case, phase, j) in zip(
        rows(root / "requests.jsonl"), tasks(spec), strict=True
    ):
        require(
            [case, phase, j] == [row["case"], row["phase"], row["index"]]
            and row["input"] == fingerprint(spec["cases"][case]),
            "Wrong schedule or text",
        )
        require(last <= row["begin"] < row["end"], "Bad timing")
        last = row["end"]
        require(
            isinstance(row["id"], str)
            and len(row["id"]) == 64
            and all(c in "0123456789abcdef" for c in row["id"]),
            "Invalid object name",
        )
        response = load(root / "objects" / (row["id"] + ".json"))
        require(fingerprint(response) == row["id"], "Response digest failed")
        z = response["text/embedding"]
        scores = [sum(a * b for a, b in zip(z[0], item, strict=True)) for item in z[1:]]
        require(
            row["scores"] == scores
            and row["top1"]
            == max(range(len(scores)), key=scores.__getitem__)
            == oracle["cases"][case]["match"],
            "Ranking differs",
        )
        check = judge(response, oracle["cases"][case], spec["protocol"])
        require(check == row["quality"] and check["passed"], "Text quality failed")
        if phase == "steady":
            readings[case].append(row["end"] - row["begin"])
        count += 1
    require(last <= load(root / "closed.json")["end"], "Unclosed offline run")
    return dict(
        passed=True,
        calls=count,
        unit="query",
        cases={
            k: dict(steady=len(v), p50_ms=st.median(v) / 1e6)
            for k, v in readings.items()
        },
        downstream=None,
    )


def capture(base, root):
    from runtime.trimodal_client import ProTrekRuntime

    spec = validate(load(base / "task.json"))
    oracle = load(base / "oracle.json")
    save(root / "task.json", spec)
    save(root / "oracle.json", oracle)
    storage = root / "objects"
    storage.mkdir()
    start = clock()
    model = ProTrekRuntime(str(base / "view"))
    try:
        save(root / "opened.json", dict(construct=start, ready=clock()))
        for case, phase, j in tasks(spec):
            docs = spec["cases"][case]
            begin = clock()
            value = model.embed(texts=docs)
            z = value["text/embedding"]
            scores = [
                sum(a * b for a, b in zip(z[0], item, strict=True)) for item in z[1:]
            ]
            top = max(range(len(scores)), key=scores.__getitem__)
            end = clock()
            key = fingerprint(value)
            path = storage / (key + ".json")
            if not path.exists():
                save(path, value)
            result = judge(value, oracle["cases"][case], spec["protocol"])
            log(
                root / "requests.jsonl",
                dict(
                    case=case,
                    index=j,
                    phase=phase,
                    begin=begin,
                    end=end,
                    input=fingerprint(docs),
                    id=key,
                    quality=result,
                    top1=top,
                    scores=scores,
                ),
            )
            require(
                result["passed"] and top == oracle["cases"][case]["match"],
                "Offline quality failure",
            )
    finally:
        model.close()
        save(root / "closed.json", dict(end=clock()))
    save(root / "assessment.json", replay(root))


if __name__ == "__main__":
    capture(*map(Path, sys.argv[1:]))
