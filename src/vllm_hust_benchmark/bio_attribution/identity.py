"""Identity admission is narrower than comparability or performance qualification."""

from hashlib import sha256
import re

from ..bio_delivery.cli import encode
from ..bio_delivery.contract import array, fields, name, record, require


# A trace of a fallback is evidence for the fallback, not for the proposed fast path.
IMPACT = {
    "api": ("protocol", "request_binding", "field_projection"),
    "engine": ("admission", "physical_batch", "cancel", "release"),
    "backend": ("physical_batch", "last_access", "release"),
    "model": ("quality", "field_projection", "reference"),
    "harness": ("dependencies", "sharing", "feedback", "cancel"),
    "mod": ("loaded_operation", "fallback", "field_projection", "quality"),
    "access": ("discovery_on_off", "authorization", "capability_expiry"),
    "benchmark": ("denominator", "timing_controls", "independent_replay"),
    "topology": ("clock_domains", "device_union", "release"),
}
LAYERS = ("declared", "installed", "loaded")
ORIGINS = ("historical", "local", "synthetic")


def digest(value):
    require(
        isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "bad_digest"
    )
    return value


def fingerprint(value):
    return sha256(encode(value)).hexdigest()


def inspect_component(row):
    record(row, "id role declared installed loaded config capabilities path")
    name(row["id"])
    role = name(row["role"])
    path = row["path"]
    require(path in ("executed", "fallback", "disabled", "unknown"), "invalid_path")
    digest(row["config"])
    fields(row["capabilities"])
    reasons = []
    if role not in IMPACT:
        reasons.append("unknown_role")
    for key in LAYERS:
        layer = row[key]
        if layer is not None:
            record(layer, "version sha256")
            version = layer["version"]
            require(
                isinstance(version, str)
                and not version.lower().startswith(
                    ("sk-", "ghp_", "github_pat_", "bearer", "authorization")
                )
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+!-]{0,127}", version),
                "invalid_version",
            )
            digest(layer["sha256"])
        elif path != "disabled" or key == "declared":
            reasons.append("missing_" + key)
    if path == "disabled":
        if role not in ("access", "mod") or row["loaded"] is not None:
            reasons.append("inconsistent_disabled")
    if path == "unknown":
        reasons.append("unproven_path")
    if path == "executed" and not row["capabilities"]:
        reasons.append("missing_capability")
    for a, b in (("declared", "installed"), ("installed", "loaded")):
        if row[a] is not None and row[b] is not None and row[a] != row[b]:
            reasons.append(f"{a}_{b}_mismatch")
    return reasons


def inspect_snapshot(doc):
    record(doc, "id origin components")
    name(doc["id"])
    require(doc["origin"] in ORIGINS, "invalid_origin")
    rows, issues = {}, []
    for component in array(doc["components"]):
        reasons = inspect_component(component)
        key = component["id"]
        require(key not in rows, "duplicate_component")
        rows[key] = {**component, "capabilities": sorted(component["capabilities"])}
        for reason in reasons:
            issues.append({"component": key, "reason": reason})
    for role in sorted(IMPACT.keys() - {c["role"] for c in rows.values()}):
        issues.append({"role": role, "reason": "missing_role"})
    return rows, sorted(issues, key=encode)


def active_capabilities(component):
    # Every binding belongs to one instance, including during a rolling replacement.
    if not component or component["path"] == "disabled":
        return frozenset()
    return frozenset(component["capabilities"])


def compare(doc):
    record(doc, "schema before after allow")
    require(doc["schema"] == "bio.deployment-pair.v1", "pair_version")
    a, b = doc["before"], doc["after"]
    before, left = inspect_snapshot(a)
    after, right = inspect_snapshot(b)
    require(a["id"] != b["id"], "duplicate_snapshot")
    allow = {}
    for item in array(doc["allow"]):
        record(item, "id before after")
        key = name(item["id"])
        require(key not in allow, "duplicate_allow")
        allow[key] = tuple(
            None if item[k] is None else digest(item[k]) for k in ("before", "after")
        )
    blockers = [
        dict(side=side, **r)
        for side, items in (("before", left), ("after", right))
        for r in items
    ]
    if a["origin"] != b["origin"]:
        blockers.append(dict(reason="mixed_origins"))
    rows = []
    checks = set()
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key), after.get(key)
        pair = tuple(fingerprint(row) if row else None for row in (old, new))
        roles = sorted({row["role"] for row in (old, new) if row})
        reasons = []
        if old != new:
            if allow.pop(key, None) != pair:
                reasons.append("undeclared_change")
            if len(roles) > 1:
                reasons.append("role_changed")
            if old and new:
                for layer in LAYERS:
                    x, y = old[layer], new[layer]
                    if (
                        x
                        and y
                        and x["version"] == y["version"]
                        and x["sha256"] != y["sha256"]
                    ):
                        reasons.append("same_version_different_digest")
                        break
        blockers.extend(dict(component=key, reason=x) for x in reasons)
        affected = old != new or any(g.get("component") == key for g in left + right)
        paths = [c["path"] if c else None for c in (old, new)]
        tests = set()
        for role in roles:
            if affected:
                tests.update(IMPACT.get(role, ("manual_review",)))
        if active_capabilities(old) != active_capabilities(new):
            tests.add("capability_binding")
        if affected and "fallback" in paths:
            tests.update(("fallback", "loaded_operation"))
        if affected and "disabled" in paths:
            tests.add("disabled_isolation")
        checks.update(tests)
        rows.append(
            dict(
                component=key,
                roles=roles,
                layers=[
                    {layer: c[layer] for layer in LAYERS} if c else None
                    for c in (old, new)
                ],
                config=[c["config"] if c else None for c in (old, new)],
                before=pair[0],
                after=pair[1],
                paths=paths,
                changed=[
                    k
                    for k in sorted((new or old).keys())
                    if (old or {}).get(k) != (new or {}).get(k)
                ],
                capabilities=[c["capabilities"] if c else None for c in (old, new)],
                select=sorted(tests),
            )
        )
    blockers.extend(dict(component=key, reason="unused_allow") for key in sorted(allow))
    if any(g["reason"] == "missing_role" for g in blockers):
        checks.add("inventory")
    return dict(
        schema="bio.identity-report.v1",
        snapshots=[fingerprint(a), fingerprint(b)],
        origins=[a["origin"], b["origin"]],
        identity_admitted=not blockers,
        blockers=blockers,
        components=rows,
        required_checks=sorted(checks),
        unverified=sorted(checks),
        comparable=None,
        benefit=None,
        release_authorized=None,
    )
