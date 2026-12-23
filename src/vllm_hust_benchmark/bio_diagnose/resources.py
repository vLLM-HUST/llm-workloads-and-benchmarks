"""Report sampling coverage, independent device readings and shared quota pressure."""

from ..bio_acquire import require
from ..bio_service.audit import ordered


def diff(a, b, k):
    require(type(b[k]) is int and 0 <= a[k] <= b[k], "Counter went backwards: " + k)
    return b[k] - a[k]


def resources(window, samples, spec, plan, client, server):
    mask = plan["cpus"]
    first, last = window["first"], window["last"]
    ordered(first["ns"], window["begin"], window["end"], window["drained"], last["ns"])
    require(last["ns"] > first["ns"], "Zero exposure")
    expected = dict(
        client=(client, [mask["client"]]), server=(server, mask["selected"])
    )
    warnings = []
    keys = {}
    if spec["sensors"]:
        if not samples:
            warnings.append("sensors_missing")
        else:
            expected["sampler"] = (
                samples[0]["host"]["tasks"]["sampler"]["pid"],
                [mask["sensor"]],
            )
    else:
        require(not samples, "Sampling active during baseline")
    host = [first, last] + [r["host"] for r in samples]
    for role, (pid, cpus) in expected.items():
        t = [v["tasks"][role] for v in (host[2:] if role == "sampler" else host)]
        require(
            all(r["pid"] == pid and r["start"] == t[0]["start"] for r in t),
            "Process identity changed",
        )
        if any(r["affinity"] != cpus for r in t):
            warnings.append(role + "_affinity")
        keys[role] = dict(
            pid=pid,
            requested=cpus,
            observed=sorted({tuple(r["affinity"]) for r in t}),
            rss_sample_max_bytes=max(v["rss"] for v in t),
        )
        keys[role]["observed"] = [list(q) for q in keys[role]["observed"]]
        if role != "sampler":
            keys[role]["cpu_s"] = diff(t[0], t[1], "ticks") / first["hz"]
    require(
        all(h["hz"] == first["hz"] and h["quota"] == plan["quota"] for h in host),
        "Cgroup exposure changed",
    )
    timeline = sorted(host, key=lambda h: h["ns"])
    for a, b in zip(timeline, timeline[1:]):
        for k in ("nr_periods", "nr_throttled", "usage_usec", "throttled_usec"):
            diff(a["cpu"], b["cpu"], k)
        diff(a, b, "pressure_us")
    cpu = {
        k: diff(first["cpu"], last["cpu"], k)
        for k in ("nr_periods", "nr_throttled", "usage_usec", "throttled_usec")
    }
    cpu.update(
        pressure_us=diff(first, last, "pressure_us"),
        average_cores=cpu["usage_usec"] * 1000 / (last["ns"] - first["ns"]),
        throttled_fraction=cpu["nr_throttled"] / cpu["nr_periods"]
        if cpu["nr_periods"]
        else None,
        memory_sample_max_bytes=max(h["memory_bytes"] for h in host),
    )
    devices = [r["device"] for r in samples]
    sensor = dict(
        enabled=spec["sensors"],
        count=len(devices),
        gap_ms=None,
        covered=None,
        hbm_sample_max_bytes=None,
    )
    if devices:
        for i, (obs, d) in enumerate(zip(samples, devices, strict=True)):
            require(
                obs["seq"] == i and obs["index"] == window["index"],
                "Detached device observation",
            )
            ordered(d["start_ns"], d["end_ns"], obs["host"]["ns"])
            if i:
                ordered(devices[i - 1]["end_ns"], d["start_ns"])
        gap = (
            max(
                (y["start_ns"] - x["start_ns"] for x, y in zip(devices, devices[1:])),
                default=0,
            )
            / 1e6
        )
        cover = (
            devices[0]["start_ns"] <= window["begin"]
            and devices[-1]["end_ns"] >= window["drained"]
        )
        sensor.update(covered=cover, gap_ms=gap)
        if not cover or gap > plan["settings"]["gap_ms"]:
            warnings.append("sample_coverage")
        for metric in (
            "temperature_c",
            "freq_mhz",
            "activity_pct",
            "hbm_used_mib",
            "hbm_total_mib",
        ):
            x = [r.get(metric) for r in devices if r.get(metric) is not None]
            if len(x) != len(devices):
                warnings.append("missing_" + metric)
            sensor[metric] = dict(min=min(x), max=max(x), count=len(x)) if x else None
        valid = [
            d
            for d in devices
            if d["hbm_rc"] == 0
            and d.get("hbm_used_mib") is not None
            and d.get("hbm_total_mib") is not None
        ]
        if valid:
            require(
                len({d["hbm_total_mib"] for d in valid}) == 1
                and all(0 <= d["hbm_used_mib"] <= d["hbm_total_mib"] for d in valid),
                "Impossible device counters",
            )
            sensor["hbm_sample_max_bytes"] = (
                max(d["hbm_used_mib"] for d in valid) * 2**20
            )
        if len(valid) != len(devices):
            warnings.append("missing_hbm")
    return dict(
        cgroup=cpu,
        processes=keys,
        device=sensor,
        warnings=warnings,
        worker_before=window["before"].get("worker"),
        worker_after=window["after"].get("worker"),
    )
