"""Build a candidate matrix. Evidence validity and deployment advice are distinct."""

from collections import Counter
from ..bio_acquire import require
from ..bio_catalog import digest
from .common import load, identity
from . import provenance
from .audit import verify
from .policy import assess, trend


def inventory(root, spec):
    services = {}
    for name, entry in spec["services"].items():
        path = root / "services" / name
        rec = verify(path, entry["sha256"])
        data = load(path / "report.json")
        start = path / "start-00" if rec["mode"] == "stability" else path
        fixture = load(start / "oracle.json")
        require(
            rec["mode"] == entry["mode"]
            and data["source"]["scientist"] == spec["scientist"]
            and data["device"] == spec["device"]
            and data["oracle"] == identity(fixture),
            "Service from another target",
        )
        require(rec["seal"] not in services, "Duplicate service run")
        services[rec["seal"]] = dict(
            name=name,
            profile=fixture["profile"],
            cases=sorted(fixture["cases"]),
            data=data,
        )
    return services


def check_service(root, job, item, services, folder):
    details = item["details"]
    key = details["seal"]
    if job["kind"] == "measure":
        require(digest(folder / "service/seal.json") == key, "Device job differs")
    else:
        require(job["sha256"] == key, "Wrong replay")
    entry = services[key]
    report = entry["data"]
    state, computed = assess(job, report)
    require(item["status"] == state, "Service gate differs")
    for field, value in computed.items():
        if field != "windows" or field in details:
            require(details[field] == value, "Changed service metric")
    path = root / "services" / entry["name"]
    if "baseline" in job:
        other = services[job["baseline"]["sha256"]]
        delta = trend(root / "services" / other["name"], path)
        require(
            delta == details["trend"] and delta["comparable"],
            "Invalid capacity comparison",
        )
    if "max_age_h" in job:
        record = load(folder.parent / "result.json")
        plan = path / "start-00" if report["mode"] == "stability" else path
        timestamp = load(plan / "plan.json")["wall_ns"]
        require(
            0
            <= record["started"] - timestamp
            <= record["finished"] - timestamp
            <= job["max_age_h"] * 3.6e12,
            "Stale at evaluation",
        )
    return key


def runs(root, spec, services, archives, replay):
    reports = {}
    core = []
    checked = set()
    verified = set()
    for name, meta in spec["runs"].items():
        path = root / "runs" / name
        run = provenance.audit_run(path, meta["sha256"])
        reports[name] = run
        receipt = run["latest"]
        control = meta.get("expect_status")
        if control:
            require(
                not receipt["passed"]
                and [j["status"] for j in receipt["jobs"]] == control,
                "Negative control unexpectedly passed",
            )
            run["negative_control"] = True
            continue
        if receipt["tier"] != "pr":
            require(
                run["source"]["scientist"] == spec["scientist"],
                "Mixed regression targets",
            )
        for job, item in zip(run["spec"]["jobs"], receipt["jobs"], strict=True):
            if item["status"] != "passed":
                continue
            folder = path / item["name"] / item["attempt"] / "artifacts"
            details = item["details"]
            if job["kind"] == "core":
                data = provenance.offline_core(folder, details, replay)
                require(
                    data["scientist"] == spec["scientist"]
                    and data["benchmark"] == run["source"]["benchmark"]
                    and data["device"] == spec["device"],
                    "Mixed offline sources",
                )
                core.append(
                    data | dict(path=folder.relative_to(root).as_posix() + "/core")
                )
            if job["kind"] in ("service", "measure"):
                key = check_service(root, job, item, services, folder)
                if receipt["tier"] == "candidate" and item["required"]:
                    checked.add(key)
            if job["kind"] == "archive":
                key = job["sha256"]
                audit = archives[key]
                require(
                    details["numeric_replay"]
                    and key == details["sha256"]
                    and audit["live"] == details["live"],
                    "Missing numeric archive replay",
                )
                verified.add(key)
    require(verified == set(archives), "Unverified archive input")
    return reports, core, checked


def decide(spec, reports, core, services, checked, studies):
    blocked = []
    review = []
    active = {name: r for name, r in reports.items() if not r.get("negative_control")}
    tiers = {r["latest"]["tier"] for r in active.values()}
    for tier in sorted({"pr", "device", "periodic", "candidate"} - tiers):
        blocked.append("缺少回归层 " + tier)
    thresholds = set()
    for name, run in active.items():
        if run["latest"]["tier"] == "candidate":
            for action in run["spec"]["jobs"]:
                if action.get("required", True) and action.get("min_rate"):
                    thresholds.add(action["mode"])
        if not run["latest"]["passed"]:
            blocked.append("回归未通过 " + name)
        for j in run["latest"]["jobs"]:
            if not j["required"] and j["status"] != "passed":
                review.append(f"例外 {name} / {j['name']} · {j['status']}")
    cases = [r for c in core for r in c["cases"]]
    ids = [r["case"] for r in cases if r["role"] == "target"]
    require(len(set(ids)) == len(ids), "Duplicate offline target")
    require(
        spec["required_cases"] and spec["required_modes"], "Empty coverage contract"
    )
    for key in sorted(set(spec["required_cases"]) - set(ids)):
        blocked.append("离线缺测 " + key)
    if any(
        r["reference_parity"] != "passed" or r["explicitly_invalid_all_phases"]
        for r in cases
    ):
        blocked.append("离线数值检查失败")
    modes = {services[k]["data"]["mode"] for k in checked}
    for key in sorted(set(spec["required_modes"]) - modes):
        blocked.append("服务缺测 " + key)
    for mode in sorted(
        (set(spec["required_modes"]) & {"capacity", "stability"}) - thresholds
    ):
        blocked.append("未登记服务门槛 " + mode)
    if checked != set(services):
        blocked.append("有服务记录未通过候选版本必测门槛")
    for entry in services.values():
        data = entry["data"]
        if data["totals"]["failed"]:
            blocked.append("服务数值检查失败 " + entry["name"])
        if data["mode"] == "stability" and any(
            r["plugin_warning"] for r in data["starts"]
        ):
            review.append("服务启动出现 CPU 绑定告警，线程采样与插件状态需分别解读")
    if not studies:
        blocked.append("缺少同版本波动校准")
    for study in studies:
        unstable = [x["case"] for x in study["matrix"] if x["needs_review"]]
        if unstable:
            review.append(
                "同版本校准不足以对小幅性能变化作自动判定，涉及 " + "、".join(unstable)
            )
    return dict(
        status="blocked" if blocked else "review" if review else "eligible",
        blocked=blocked,
        review=review,
    )


def matrix(root, replay):
    spec = load(root / "catalog.json")
    require(
        spec["schema"] == "bio.release.v1" and spec["label"].strip(), "Unknown release"
    )
    require(
        set(spec)
        <= {
            "schema",
            "label",
            "scientist",
            "device",
            "required_cases",
            "required_modes",
            "runs",
            "services",
            "analytics",
            "comparisons",
        },
        "Unknown release field",
    )
    for field in ("required_cases", "required_modes"):
        require(
            isinstance(spec[field], list) and len(set(spec[field])) == len(spec[field]),
            "Malformed coverage",
        )
    require(
        set(spec["required_modes"]) <= {"probe", "capacity", "stability"},
        "Unsupported service mode",
    )
    services = inventory(root, spec)
    archives = {}
    studies = []
    for name, item in spec["analytics"].items():
        key = item["sha256"]
        data = provenance.analytics(root / "analytics" / name, key)
        require(key not in archives, "Duplicate analytics archive")
        archives[key] = data | dict(name=name, scope=item["scope"])
        require(
            item["scope"] in ("calibration", "history"), "Unspecified archive usage"
        )
        if item["scope"] == "calibration":
            for s in data["studies"].values():
                require(
                    s["mode"] == "stability"
                    and s["scientist"] == spec["scientist"]
                    and s["device"] == spec["device"],
                    "Unmatched calibration",
                )
                studies.append(s)
    comparisons = {
        k: provenance.comparison(root / "comparisons" / k, v["sha256"])
        for k, v in spec.get("comparisons", {}).items()
    }
    reports, core, checked = runs(root, spec, services, archives, replay)
    decision = decide(spec, reports, core, services, checked, studies)
    counts = Counter()
    for c in core:
        counts.update(c["counts"])
    return dict(
        schema="bio.release.matrix.v1",
        catalog=spec,
        decision=decision,
        runs=reports,
        offline=dict(groups=core, counts=counts),
        services=services,
        analytics=archives,
        comparisons=comparisons,
        downstream_quality="not_evaluated",
    )
