"""Verify a relocated regression tree without following any recorded absolute paths."""

from hashlib import sha256
import json
from zipfile import ZipFile, BadZipFile

from ..bio_acquire import require
from ..bio_catalog import digest
from ..bio_analysis import offline, delivery
from ..bio_analysis.evidence import member
from .common import load, identity
from .policy import validate
from .regression import inspect_attempt, summarize


def audit_run(root, expected):
    frozen = load(root / "plan.json")
    spec = validate(frozen["spec"])
    latest = load(root / "latest.json")
    sources = frozen["environment"]["source"]
    require(
        digest(root / "latest.json") == expected and latest["sequence"] > 0,
        "Untrusted regression receipt",
    )
    accepted = set()
    history = []
    for i in range(1, latest["sequence"] + 1):
        receipt = load(root / f"receipt-{i:04d}.json")
        require(receipt["plan"] == identity(frozen), "Wrong frozen plan")
        results = {}
        for job, item in zip(spec["jobs"], receipt["jobs"], strict=True):
            name = member(job["name"])
            attempt = member(item["attempt"])
            require(
                attempt.startswith("attempt-") and type(item["reused"]) is bool,
                "Invalid attempt",
            )
            folder = root / name / attempt
            record = inspect_attempt(folder)
            require(
                record["kind"] == job["kind"]
                and record["started"] <= record["finished"],
                "Changed attempt",
            )
            key = (name, attempt, item["result_sha256"])
            if item["reused"]:
                require(key in accepted, "Unproven attempt reuse")
            if item["status"] == "passed":
                accepted.add(key)
            results[name] = (folder, item["reused"])
        rebuilt = summarize(root, frozen, i, results)
        if receipt.get("blocked"):
            rebuilt.update(passed=False, blocked=receipt["blocked"])
        require(receipt == rebuilt, "Receipt disagrees with original attempts")
        history.append(
            dict(
                sequence=i,
                passed=receipt["passed"],
                jobs=[
                    {
                        k: j[k]
                        for k in (
                            "name",
                            "status",
                            "attempt",
                            "reused",
                            "result_sha256",
                        )
                    }
                    for j in receipt["jobs"]
                ],
            )
        )
    require(latest == receipt, "Partial or inconsistent regression")
    return dict(
        source=sources,
        rotation=frozen["rotation"],
        spec=spec,
        history=history,
        latest=latest,
    )


def offline_core(folder, details, replay):
    raw = folder / "core"
    data = load(folder / "costs.json")
    for key in ("counts", "scientist", "benchmark"):
        require(data[key] == details[key], "Core receipt mismatch")
    require(
        {r["group"] for r in data["cases"]} == {details["group"]},
        "Core coverage mismatch",
    )
    counts = offline.campaign(raw, data)
    require(
        all(data["counts"][k] == v for k, v in counts.items()), "Core counts changed"
    )
    if replay:
        from ..bio_analysis.campaign import derive

        require(
            identity(derive(raw)) == identity(data),
            "Recomputed quality or cost differs",
        )
    return data


def analytics(path, expected):
    require(digest(path) == expected, "Changed analytics archive")
    with delivery.unpack(path, None) as folder:
        result = offline.verify(folder)
        require(result["passed"], "Archive audit failed")
        data = load(folder / "reports/matrix.json")
        return dict(
            sha256=expected,
            live=result["live"],
            studies=data["studies"],
            history=data["history"]["counts"] if data["history"] else None,
            core_source={
                k: data["core"][k] for k in ("scientist", "benchmark", "device")
            }
            if data["core"]
            else None,
        )


def comparison(path, expected):
    """Import a previously certified comparison. It does not evaluate this candidate."""
    require(digest(path) == expected, "Changed historical comparison")
    try:
        with ZipFile(path) as archive:
            require(
                len(set(archive.namelist())) == len(archive.namelist())
                and archive.testzip() is None,
                "Broken comparison archive",
            )
            data = json.loads(archive.read("reports/formal/summary.json"))
            rows = json.loads(archive.read("reports/formal/matrix.json"))
            proof = json.loads(archive.read("tests/formal-independent.json"))
            raw = sha256(archive.read("archives/formal.tar.zst")).hexdigest()
    except BadZipFile as exc:
        raise ValueError("Invalid historical package") from exc
    require(
        data["mode"] == "compare"
        and proof["passed"]
        and data["complete_pairs"] == proof["pairs"] == data["planned_pairs"] > 0
        and rows == data["cases"]
        and rows
        and len({r["case"] for r in rows}) == len(rows)
        and all(
            r["verdict"] == proof["verdicts"][r["case"]]
            and r["reference"] == "passed"
            and r["plan_sha256"] == data["plan_sha256"]
            and r["engine_heads"] == data["arms"]
            for r in rows
        ),
        "Inconsistent comparison certificate",
    )
    return dict(
        sha256=expected,
        raw_sha256=raw,
        source=data["arms"],
        device=data["device"],
        pairs=data["complete_pairs"],
        primary=data["primary"],
        recommend=data["recommend"],
        rows=rows,
        scope="historical_only",
    )
