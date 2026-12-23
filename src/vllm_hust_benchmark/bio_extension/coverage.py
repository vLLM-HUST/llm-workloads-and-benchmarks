"""Join the audited inventory by task identity, never by model or display name."""

from collections import Counter
from ..bio_acquire import require
from ..bio_catalog import digest
from ..bio_service.common import load
from .traffic import protocol, LEGACY

STATES = {
    "accepted_declared_cases": "历史声明用例通过",
    "observed_within_workflow": "仅工作流内观测",
    "not_benchmarked_in_audited_scope": "未测",
    "native_contract_requires_audit": "待核任务语义",
    "not_applicable_selected_publication": "对应发布物不适用",
}
FOLLOW = {
    "accepted_declared_cases": "保留历史原件，当前版本未复测，不能复用为当前成绩",
    "observed_within_workflow": "保留工作流计时，独立调用及参考未验收",
    "not_benchmarked_in_audited_scope": "缺少适用的独立基准证据，列为未测",
    "native_contract_requires_audit": "待模型维护方确认接口和判据，禁止由同名任务推定",
    "not_applicable_selected_publication": "当前选定发布物不提供所列能力",
}


def manifest(root, pin):
    path = root / "version.json"
    require(digest(path) == pin, "Changed version promise")
    v = load(path)
    required = {
        "task.json",
        "oracle.json",
        "recheck.json",
        "recheck-oracle.json",
        "first.json",
        "generation-fixture.json",
        "coverage-A.json",
        "coverage-B.json",
    }
    require(
        v["schema"] == "bio.promise.v1"
        and set(v["priors"]) == required
        and v["priors"]["generation-fixture.json"] == LEGACY,
        "Wrong frozen evidence list",
    )
    for name, sha in v["priors"].items():
        require(digest(root / name) == sha, "Prior changed: " + name)
    first = load(root / "first.json")
    require(
        first["passed"]
        and all(first["candidate"][k] == v[k] for k in ("base", "candidate")),
        "Wrong inherited candidate",
    )
    require(
        v["services"] == {"/generate": "progen2-small", "/embed": "protrek35-text"}
        and v["offline"] == ["document_match", "document_recheck"]
        and v["scenarios"] == protocol()
        and v["require_quality"] is True
        and type(v["require_downstream"]) is bool
        and v["comparison"] == "descriptive_only"
        and v["fresh_s"] == 86400,
        "Unexpected release scope",
    )
    return v


def index(coverage):
    claims = {c["id"]: c for c in coverage["capability_claims"]}
    archives = {e["archive"]: e for e in coverage["accepted_archives"]}
    require(
        coverage["calibration"]["passed"]
        and len(claims) == len(coverage["capability_claims"])
        and len(archives) == len(coverage["accepted_archives"]),
        "Invalid historical index",
    )
    result = {}
    for model in coverage["audited_models"]:
        for t in model["tasks"]:
            key = t["id"]
            status = t["status"]
            require(
                key not in result and status in STATES,
                "Unknown or duplicated historical task",
            )
            refs = set()
            for ident in t["qualified_claims"]:
                claim = claims[ident]
                require(
                    claim["native_task"] == key
                    and claim["status"] == status
                    and claim["evidence"],
                    "Wrong native mapping",
                )
                for e in claim["evidence"]:
                    arc = archives[e["archive"]]
                    require(
                        all(
                            arc["files_sha256"][k] == e["archive_roots"][k]
                            for k in ("registry.json", "manifest.json", "result.json")
                        ),
                        "Archive root mismatch",
                    )
                    refs.add(e["archive"])
            require(
                bool(refs)
                == (status in ("accepted_declared_cases", "observed_within_workflow")),
                "Missing earned mapping",
            )
            result[key] = dict(
                task=key,
                model=model["name"],
                publication=model["publication_scope"],
                scope=t["scope"],
                status=status,
                owner=model["name"] + " 模型维护岗 / Benchmark 复核岗",
                source=t["entrypoint"],
                claims=t["qualified_claims"],
                references=sorted(refs),
                reason=FOLLOW[status],
                next_action=t["next_action"],
                active=False,
                correctness="unmeasured",
                validity="unmeasured",
                performance="unmeasured",
                service="unmeasured",
                downstream="unknown",
            )
    return result


def compare(root, pin):
    v = manifest(root, pin)
    old, current = [index(load(root / ("coverage-" + k + ".json"))) for k in ("A", "B")]
    require(
        len(old) == len(v["history"]) == 74 and set(v["history"]) == set(old),
        "Unaccounted historical denominator",
    )
    added = list(v["added"])
    removed = sorted(set(old) - set(current))
    require(
        removed == v["removed"]
        and added == ["protrek.text_retrieval"]
        and not set(added) & set(current),
        "Incorrect additions or removals",
    )
    return dict(
        history=len(old),
        native_added=sorted(set(current) - set(old)),
        removed=removed,
        new_readouts=added,
        changes=[k for k in sorted(set(current) & set(old)) if current[k] != old[k]],
        historical=dict(Counter(c["status"] for c in old.values())),
        rows=[
            current[k]
            if k in current
            else old[k] | {"active": False, "reason": "不再承诺，保留历史记录"}
            for k in v["history"] + sorted(set(current) - set(old))
        ],
    )
