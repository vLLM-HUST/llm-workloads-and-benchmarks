"""Black-box D1–D20 acceptance. Only the CLI under test imports the platform."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from html.parser import HTMLParser


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def check(test, label):
    if not test:
        raise ValueError(label)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.hrefs = []
        self.command = ""
        self.copy = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            check(a["id"] not in self.ids, "Duplicate anchor")
            self.ids.add(a["id"])
        if tag == "a":
            self.hrefs.append(a["href"])
        if tag == "pre":
            self.copy = a.get("id") == "command"

    def handle_endtag(self, tag):
        if tag == "pre":
            self.copy = False

    def handle_data(self, data):
        if self.copy:
            self.command += data


def inspect(folder, d):
    html = (folder / "index.html").read_text()
    parser = Links()
    parser.feed(html)
    for link in parser.hrefs:
        check(
            link[1:] in parser.ids
            if link.startswith("#")
            else (folder / link).is_file(),
            link,
        )
    check(
        "#gaps" in parser.hrefs
        and "#replay" in parser.hrefs
        and d["policy_sha256"] in parser.command,
        "navigation",
    )
    for k in ("merge", "release"):
        check(f'<b class="{d[k]}">{d[k]}</b>' in html, k)
    if d.get("slowest"):
        check(
            "#slow" in parser.hrefs and d["slowest"]["file"] in parser.hrefs, "slowest"
        )
    for i, c in enumerate(d["cases"]):
        check(f"#c{i}" in parser.hrefs and f'data-case="{c["id"]}"' in html, c["id"])
        if c["interval"]:
            check(" ～ ".join(f"{x:+.2%}" for x in c["interval"]) in html, "interval")
    check(all(i["code"] in html for i in d["issues"]), "reasons")
    return parser.command


def invoke(folder, src, policy, request, flags):
    doc = dict(schema="bio.decision.v2", policy=policy, request=request)
    save(folder / "rules.json", doc)
    cmd = [
        "-m",
        "vllm_hust_benchmark.bio",
        "decide",
        str(src),
        "--policy",
        "rules.json",
        "--sha256",
        sha(folder / "rules.json"),
        "--strict",
        "--output",
        "result",
        *flags,
    ]
    proc = subprocess.run(
        [sys.executable, *cmd], cwd=folder, capture_output=True, text=True
    )
    cmd[3] = "fixture.json" if "--synthetic" in flags else "R2"
    save(
        folder / "execution.json",
        dict(argv=cmd, exit=proc.returncode, stdout=proc.stdout, stderr=proc.stderr),
    )
    return proc


def verify(folder, proc, expected, reasons, worst, plan, merge=None):
    name = folder.name
    sub = folder / "result"
    if expected == "error":
        check(proc.returncode == 2 and not sub.exists(), name)
        return dict(
            name=name, expected=expected, actual="error", exit=2, stderr=proc.stderr
        )
    check(
        proc.returncode == int(expected != "eligible"),
        name + " " + proc.stderr + proc.stdout,
    )
    d = read(sub / "decision.json")
    actual = sorted(i["code"] for i in d["issues"])
    check(
        d["version"] == "bio.gate.v2.0"
        and d["status"] == expected
        and sorted(reasons) == actual
        and d["worst"] == worst,
        (name, actual, d["status"], d["worst"]),
    )
    check(d["plan_sha256"] == plan if plan else not d["cases"], "plan mismatch")
    check(
        not d["merge_authorized"]
        and not d["release_authorized"]
        and d["policy_sha256"] == sha(sub / "rules.json"),
        "authorization",
    )
    check(
        d["merge"] == (merge or expected) and d["release"] == expected,
        (name, d["merge"], d["release"]),
    )
    check(
        json.loads(proc.stdout)
        == {k: d[k] for k in ("source", "status", "merge", "release", "worst")},
        "summary",
    )
    if actual:
        check(
            d["issues"][0]["severity"]
            == ("info" if expected == "eligible" else expected),
            "priority",
        )
    inspect(sub, d)
    return dict(
        name=name,
        expected=expected,
        actual=d["status"],
        exit=proc.returncode,
        expected_reasons=sorted(reasons),
        actual_reasons=actual,
        worst=worst,
        version=d["version"],
        plan=plan,
        policy=d["policy_sha256"],
        evidence=name + "/result/decision.json",
    )


def sealed(args, records):
    with tempfile.TemporaryDirectory() as temp:
        raw = Path(temp) / "raw"
        shutil.copytree(args.r2, raw)
        target = next(iter(sorted((raw / "run/objects").iterdir())))
        old = target.read_bytes()
        for name, code in [
            ("tamper", "invalid_evidence"),
            ("missing", "invalid_evidence"),
            ("version", "wrong_candidate"),
            ("expired", "expired"),
            ("retroactive", "unfrozen_policy"),
        ]:
            doc = read(args.rules)
            query = doc["request"]
            flags = ["--historical"]
            if name == "version":
                query["candidate"] = query["base"]
            if name == "tamper":
                target.write_bytes(b"corrupt")
            if name == "missing":
                target.unlink()
            if name == "expired":
                query["max_age_seconds"] = 1
                flags = []
            if name == "retroactive":
                doc["policy"]["intent"] = "functional"
            folder = args.output / ("D01-" + name)
            folder.mkdir()
            p = invoke(folder, raw, doc["policy"], query, flags)
            records.append(verify(folder, p, "blocked", [code], None, None))
            if name in ("tamper", "missing"):
                issue = read(folder / "result/decision.json")["issues"][0]
                check(target.name in str(issue), "missing locator")
                save(
                    folder / "fault.json",
                    dict(
                        path=str(target.relative_to(raw)),
                        before=hashlib.sha256(old).hexdigest(),
                        after=sha(target) if target.exists() else None,
                    ),
                )
                target.write_bytes(old)


def sample(ids):
    slug = "progen_greedy_short"
    chosen = ids[slug][:2]
    items = [
        dict(
            id="fixture/pre",
            profile="test",
            task="setup",
            case_sha256="f" * 64,
            requires=[],
            reasons=["predecessor"],
            role="prerequisite",
            protected=False,
        )
    ]
    for r, role in zip(chosen, ["primary", "guard"], strict=True):
        items.append(
            dict(
                id=r["group"] + "/" + slug,
                profile=r["profile"],
                task=r["task"],
                case_sha256=r["case_hash"],
                parent=r["parent"],
                requires=["fixture/pre"],
                reasons=["identity_test"],
                role=role,
                protected=role == "guard",
            )
        )
    spec = dict(
        pairs=4,
        metric="p50_ms",
        base="a" * 40,
        head="b" * 40,
        gain=0.05,
        regression=0.03,
        seed=17,
        primary=items[1]["id"],
        intent="合成规则测试",
    )
    plan = dict(spec=spec, selection=dict(items=items), orders=["AB", "BA", "BA", "AB"])
    pairs = []
    for i, order in enumerate(plan["orders"]):
        pair = dict(pair=i, order=order, arms={})
        for side in "AB":
            arm = dict(
                start_id=f"{side}{i}",
                revision=spec["base" if side == "A" else "head"],
                status="passed",
                items=[],
                device=dict(sample_interval_ms=10, device_peak_bytes=2000),
            )
            for j, item in enumerate(items):
                arm["items"].append(
                    dict(
                        id=item["id"],
                        profile=item["profile"],
                        task=item["task"],
                        case_sha256=item["case_sha256"],
                        requires=list(item["requires"]),
                        work={"jobs": 1},
                        input_sha256=str(j) * 64,
                        timing_scope="fixture",
                        reference="passed",
                        validity="valid",
                        downstream="passed",
                        p50_ms=100 if side == "A" else [100, 80, 98][j],
                        memory=[
                            dict(
                                rss_bytes=300,
                                peak_allocated_bytes=100,
                                peak_reserved_bytes=200,
                            )
                            for _ in range(2)
                        ],
                    )
                )
            pair["arms"][side] = arm
        pairs.append(pair)
    policy = dict(
        intent="performance",
        quality={item["id"]: ["validity"] for item in items},
        budgets=[dict(metric="peak_allocated_bytes", max_bytes=100)],
        release=dict(promise="noninferiority", services=[]),
    )
    return dict(
        schema="bio.gate.fixture.v2", plan=plan, pairs=pairs, services=[], alerts=[]
    ), policy


def capacity(data, policy, curve, grid, required=True):
    s = dict(
        route="/fixture",
        model="progen2-small",
        scenario="legacy-curve",
        mode="capacity",
        revision=data["plan"]["spec"]["head"],
        load="open",
        slo_ms=1500,
        seconds=12,
    )
    policy["release"]["services"].append(
        dict(service=s, grid=grid, repeats=2, required=required)
    )
    for row in curve:
        if row.get("seconds") == 12:
            data["services"].append(
                dict(
                    service=s,
                    rate=row["rate"],
                    repeat=row["repeat"],
                    valid_load=row["late"] == row["not_sent"] == 0,
                    qualified=row["qualifies"],
                    client_p95_ms=row["client_p95_ms"],
                )
            )


def synthetic(args, records):
    matrix = read(args.legacy)
    check(
        matrix["decision"]["status"] == "review"
        and len(matrix["decision"]["review"]) == 2,
        "legacy decision",
    )
    curve = next(
        v["data"]["curve"]
        for v in matrix["services"].values()
        if v["name"] == "capacity"
    )
    ids = read(args.duplicates)

    def reset():
        return sample(ids)

    data, policy = reset()
    primary, guard = [i["id"] for i in data["plan"]["selection"]["items"][1:]]

    def row(j=1, i=0):
        return data["pairs"][i]["arms"]["B"]["items"][j]

    def case(name, expected, *reasons, worst=guard, merge=None):
        nonlocal data, policy
        folder = args.output / name
        folder.mkdir()
        path = folder / "fixture.json"
        save(path, data)
        p = invoke(
            folder, path, policy, dict(fixture_sha256=sha(path)), ["--synthetic"]
        )
        records.append(
            verify(folder, p, expected, reasons, worst, canonical(data["plan"]), merge)
        )
        if expected != "error":
            d = read(folder / "result/decision.json")
            check(
                d["source"] == "synthetic"
                and sha(path) == sha(folder / "result/fixture.json"),
                name,
            )
            if name.startswith("D02"):
                check(
                    not any(c["confirmed_gain"] for c in d["cases"])
                    and d["cases"][1]["arm_values"][1][0] == 80,
                    name,
                )
            if name.startswith("D04"):
                check(
                    next(c for c in d["cases"] if c["id"] == worst)["protection"]
                    == "failed",
                    name,
                )
            if name.startswith("D05-peak"):
                check(
                    d["issues"][0]["detail"]
                    == dict(
                        measured=1000,
                        budget=100,
                        unit="bytes",
                        metric="peak_allocated_bytes",
                        excess=900,
                    ),
                    name,
                )
            if name.startswith("D10"):
                check(d["cases"][1]["quality"]["total"] == 8, name)
            if name.startswith(("D11", "D12")):
                check(
                    d["cases"][1]["protection"] == "passed"
                    and d["cases"][1]["gain"] == "unresolved",
                    name,
                )
            if name.startswith("D20"):
                check(
                    [s["status"] for s in d["services"]] == ["passed", "insufficient"],
                    name,
                )
        data, policy = reset()

    row()["reference"] = "failed"
    case("D02-reference", "blocked", "reference_failed")
    row()["validity"] = "invalid"
    case("D02-invalid", "blocked", "invalid_output")
    data["pairs"].pop()
    case("D03-pair", "blocked", "missing_pair", worst=None)
    row()["work"]["jobs"] = 2
    case("D03-work", "blocked", "work_drift", worst=None)
    data["pairs"][0]["arms"]["B"]["items"].pop(0)
    case("D03-dependency", "blocked", "missing_prerequisite", worst=None)
    data["pairs"][0]["arms"]["B"]["items"].pop()
    case("D03-case", "blocked", "missing_case", worst=None)
    for j in (1, 2):
        for i in range(4):
            row(j, i)["p50_ms"] *= 10
        if j == 1:
            case("D04-primary", "blocked", "gain_missed", "regression", worst=primary)
        else:
            case("D04-guard", "blocked", "regression")
    row()["memory"][1]["peak_allocated_bytes"] *= 10
    case("D05-peak", "blocked", "memory_limit")
    row()["memory"][1].pop("peak_allocated_bytes")
    case("D05-missing", "blocked", "missing_memory")
    policy["budgets"] = [dict(metric="peak_reserved_bytes", max_growth=0.05)]
    row()["memory"][1]["peak_reserved_bytes"] = 211
    case("D05-growth", "blocked", "memory_growth")
    data["pairs"][0]["arms"]["B"]["oom"] = True
    case("D05-oom", "blocked", "oom")
    for i, x in enumerate([80, 110, 80, 110]):
        row(2, i)["p50_ms"] = x
    case("D06-cross", "review", "noninferiority_unresolved")
    for code in ("order_warning", "binding_warning"):
        data["alerts"] = [code]
        case("D06-" + code, "review", code)
    case("D07-ok", "eligible")
    row()["id"] = "wrong/group"
    case("D08-group", "blocked", "missing_case", "case_identity", worst=None)
    row()["profile"] = "other"
    case("D08-profile", "blocked", "case_identity", worst=None)
    row()["case_sha256"] = "0" * 64
    case("D08-config", "blocked", "case_identity", worst=None)
    row()["requires"] = []
    case("D08-pre", "blocked", "case_identity", worst=None)
    case("D08-both", "eligible")
    row()["validity"] = "undefined"
    policy["quality"][primary] = ["score"]
    case("D09-undefined", "blocked", "undefined_score")
    row()["validity"] = "unknown"
    case("D10-validity", "blocked", "unknown_validity")
    policy["quality"][primary].append("downstream")
    row().pop("downstream")
    case("D10-downstream", "blocked", "downstream_unknown")
    for idx, bounds, status, reason in [
        (11, [-0.01, 0.08], "eligible", []),
        (12, [-0.01, 0.08], "review", ["gain_unresolved"]),
        (13, [0.01, 0.05], "blocked", ["gain_missed"]),
        (14, [-0.03, 0.02], "eligible", []),
        (15, [-0.052, -0.0505], "blocked", ["regression"]),
    ]:
        policy["intent"] = "functional"
        if idx in (12, 13):
            policy["release"]["promise"] = "gain"
        data["intervals"] = {primary: bounds}
        for i in range(4):
            row(1, i)["p50_ms"] = {11: 97, 12: 97, 13: 97, 14: 100, 15: 105.1}[idx]
        if idx == 15:
            data["plan"]["spec"]["regression"] = 0.05
        case(
            f"D{idx}-boundary",
            status,
            *reason,
            worst=primary if idx >= 14 else guard,
            merge="eligible" if idx in (12, 13) else None,
        )
    capacity(data, policy, curve, [5])
    case("D16-missing", "blocked", "service_insufficient", merge="eligible")
    capacity(data, policy, curve, [5], False)
    case("D16-optional", "eligible", "service_insufficient")
    capacity(data, policy, curve, [1, 2, 3, 4, 5, 6])
    case(
        "D16-grid",
        "blocked",
        "service_insufficient",
        "service_target_missed",
        merge="eligible",
    )
    capacity(data, policy, curve, [6])
    case("D17-target", "blocked", "service_target_missed", merge="eligible")
    capacity(data, policy, curve, [4])
    case("D18-met", "eligible")
    capacity(data, policy, curve, [4])
    next(r for r in data["services"] if r["rate"] == 4)["valid_load"] = False
    case("D18-load", "blocked", "service_invalid_load", merge="eligible")
    capacity(data, policy, curve, [5], False)
    data["alerts"] = ["order_warning"]
    row()["memory"][1]["peak_allocated_bytes"] *= 10
    case(
        "D19-priority",
        "blocked",
        "memory_limit",
        "order_warning",
        "service_insufficient",
    )
    capacity(data, policy, curve, [4])
    svc = policy["release"]["services"]
    svc.append(svc[0] | dict(service=svc[0]["service"] | dict(route="/other")))
    case("D20-identity", "blocked", "service_insufficient", merge="eligible")
    row()["p50_ms"] = "bad"
    case("format-error", "error")


def main():
    parser = argparse.ArgumentParser()
    for name in ("r2", "rules", "legacy", "duplicates", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir()
    records = []
    sealed(args, records)
    synthetic(args, records)
    check(
        {r["name"][:3] for r in records[:-1]} == {f"D{i:02d}" for i in range(1, 21)},
        "coverage",
    )
    save(args.output / "results.json", records)
    print(len(records), "scenarios including execution errors, D1–D20 passed")


if __name__ == "__main__":
    main()
