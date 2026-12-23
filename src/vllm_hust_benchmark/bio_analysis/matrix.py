"""Build a single-version matrix. No averaging between workloads or campaigns."""

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..bio_acquire import require, save
from ..bio_catalog import digest
from ..bio_registry import read_document

SCHEMA = "bio.analytics.v1"


@dataclass
class Inputs:
    campaign: Path | None = None
    telemetry: Path | None = None
    history: Path | None = None
    studies: dict[str, Path] = field(default_factory=dict)
    proofs: dict[str, Path] = field(default_factory=dict)

    def paths(self):
        require(
            self.campaign or self.studies or self.history,
            "Provide --campaign, --study or --history",
        )
        require(
            self.telemetry is None or self.campaign, "Telemetry requires a campaign"
        )
        require(
            self.proofs.keys() <= self.studies.keys(),
            "Affinity evidence has no matching study",
        )
        entries = {}
        if self.campaign:
            entries["campaign"] = self.campaign
        if self.telemetry:
            entries["telemetry.jsonl"] = self.telemetry
        if self.history:
            entries["history"] = self.history
        for prefix, items in (("studies", self.studies), ("affinity", self.proofs)):
            for name, path in items.items():
                require(
                    re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name),
                    "Invalid study label",
                )
                entries[f"{prefix}/{name}"] = path
        return entries

    @classmethod
    def packaged(cls, folder):
        def optional(key):
            return (folder / key) if (folder / key).exists() else None

        def mapping(key):
            return {p.name: p for p in sorted((folder / key).glob("*"))}

        return cls(
            optional("campaign"),
            optional("telemetry.jsonl"),
            optional("history"),
            mapping("studies"),
            mapping("affinity"),
        )


def totals(core, studies):
    seen = set()
    versions = set()
    counts = Counter()
    for item in ([core] if core else []) + list(studies.values()):
        versions.add((item["scientist"], item["benchmark"], tuple(item["device"])))
        if "root_sha256" in item:
            key = item["root_sha256"]
            require(key not in seen, "Duplicate study")
            seen.add(key)
        record = item.get("counts", item)
        counts.update({k: record[k] for k in ("requests", "steady", "checks")})
    require(len(versions) <= 1, "Mixed versions or devices. Build separate reports")
    return counts


def build(root, inputs, *, legacy=False):
    from ..bio_quality_inputs import campaign, historical, views
    from .campaign import derive
    from .history import connect
    from .studies import study

    inputs.paths()
    core = derive(inputs.campaign, inputs.telemetry) if inputs.campaign else None
    studies = {}
    for label, d in sorted(inputs.studies.items()):
        report = study(root, d, inputs.proofs.get(label))
        plan = read_document(d / "plan.json")
        require(
            all(
                job["sources"][key]["head"] == report[key]
                for job in plan["verified"].values()
                for key in ("benchmark", "scientist")
            ),
            "Study source revision mismatch",
        )
        studies[label] = report
    counts = totals(core, studies)
    lookup = {}
    for item in core["cases"] if core else []:
        key = tuple(item[k] for k in ("group", "profile", "task", "case"))
        require(key not in lookup, "Repeated campaign case")
        lookup[key] = item
    hist = connect(inputs.history, lookup) if inputs.history else None
    result = dict(
        schema=SCHEMA,
        evaluator={
            p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        scope="offline_descriptive",
        auto_recommend=False,
        quality="registered_numerical_only",
        live=counts,
        core=core,
        studies=studies,
        history=hist,
    )
    if not legacy:
        result["output_quality"] = views(
            campaign(inputs.campaign) if core else [],
            historical(inputs.history, hist) if hist else [],
        )
    return result


def write_reports(dest, matrix):
    from .render import render

    require(matrix["schema"] == SCHEMA, "Unknown analysis schema")
    save(dest / "matrix.json", matrix)
    if matrix["core"]:
        save(dest / "costs.json", matrix["core"])
    if matrix["history"]:
        save(dest / "history.json", matrix["history"]["timings"])
    for label, entry in matrix["studies"].items():
        require(
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", label), "Invalid study label"
        )
        save(dest / f"study-{label}.json", entry)
    markdown, html = render(matrix)
    (dest / "report.md").write_text(markdown, encoding="utf-8")
    (dest / "dashboard.html").write_text(html, encoding="utf-8")
    save(
        dest / "reports.sha256.json",
        {p.name: digest(p) for p in sorted(dest.iterdir()) if p.is_file()},
    )
