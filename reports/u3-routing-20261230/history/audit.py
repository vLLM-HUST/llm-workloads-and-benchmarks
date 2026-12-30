from pathlib import Path
import csv
import statistics as st
import math

root = Path(__file__).resolve().parent


def save(name, rows):
    with (root / name).open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pct(a, q=0.95):
    return sorted(a)[math.ceil(q * len(a)) - 1]


def audit(rows, margin, fixed=False):
    out = []
    for x in rows:
        a = x["send_us"] + x["queue_us"] - margin
        b = x["end_us"] - x["backend_us"] + margin
        if fixed:
            b = x["send_us"] + x["queue_us"] + 100000 + margin
        assert a <= b
        lo = [0] * 8
        hi = [0] * 8
        for y in rows:
            if y is x or y["rank"] != x["rank"]:
                continue
            j = y["replica"]
            early = y["send_us"] + y["queue_us"] - margin
            late = y["end_us"] - y["backend_us"] + margin
            if late < a and early + y["backend_us"] > b:
                lo[j] += 1
            if early <= b and y["end_us"] + margin >= a:
                hi[j] += 1
        i = x["replica"]
        other = min(hi[:i] + hi[i + 1 :])
        out.append(
            dict(
                wave=x["wave"],
                policy=x["policy"],
                index=x["index"],
                order=x["order"],
                rank=x["rank"],
                replica=i,
                active=x["active"],
                prior_min=lo[i],
                prior_max=hi[i],
                other_upper=other,
                http=x["http_us"] / 1000,
                backend=x["backend_us"] / 1000,
                other=x.get("engine_other_us", 0) / 1000
                if "engine_other_us" in x
                else None,
            )
        )
    return out


matches = []
totals = []
for n in [88, 32]:
    rows = [
        {k: v if k == "policy" else int(v) for k, v in x.items()}
        for x in csv.DictReader((root / f"{n}.csv").open())
    ]
    assert len(rows) == n * 80
    for margin in (1000, 10000):
        data = []
        for wave in range(8):
            z = [x for x in rows if x["wave"] == wave]
            assert len(z) == n * 10 and len(set(x["index"] for x in z)) == len(z)
            data += audit(z, margin)
        if margin == 1000:
            save(f"detail{n}.csv", data)
        for w in [0, 2]:
            for policy in ["static", "dynamic"]:
                z = [x for x in data if x["wave"] >= w and x["policy"] == policy]
                tail = sorted(z, key=lambda x: -x["http"])[: len(z) // 20]

                def high(x):
                    return x["prior_min"] >= 2

                h = [x for x in z if high(x)]
                diff = [x for x in h if x["other_upper"] <= 1]
                if w == 2:
                    for x in diff:
                        candidates = [
                            y
                            for y in z
                            if y["wave"] == x["wave"]
                            and y["rank"] == x["rank"]
                            and y["active"] == x["active"]
                            and y["prior_max"] <= 1
                            and abs(x["order"] - y["order"]) <= 2 * n
                        ]
                        if not candidates:
                            continue
                        y = min(
                            candidates,
                            key=lambda y: (abs(x["order"] - y["order"]), y["order"]),
                        )
                        matches.append(
                            dict(
                                cards=n,
                                margin=margin,
                                policy=policy,
                                wave=x["wave"],
                                rank=x["rank"],
                                active=x["active"],
                                case=x["index"],
                                control=y["index"],
                                gap=x["order"] - y["order"],
                                delta_backend=x["backend"] - y["backend"],
                                delta_http=x["http"] - y["http"],
                                delta_residual=x["other"] - y["other"]
                                if n == 32
                                else "",
                            )
                        )

                def m(a, k):
                    return (
                        round(st.median(x[k] for x in a), 2)
                        if a and a[0][k] is not None
                        else ""
                    )

                v = dict(
                    cards=n,
                    margin_us=margin,
                    first_wave=w,
                    policy=policy,
                    count=len(z),
                    high=len(h),
                    high_peer=len(diff),
                    high_peer_zero=sum(x["other_upper"] == 0 for x in h),
                    tail=len(tail),
                    tail_high=sum(map(high, tail)),
                    tail_high_peer=sum(x in diff for x in tail),
                    median_high=m(h, "backend"),
                    median_all=m(z, "backend"),
                    engine_residual_high=m(h, "other"),
                    engine_residual_all=m(z, "other"),
                )
                totals.append(v)
save("summary.csv", totals)
# Within wave, rank and grant occupancy, nearest dispatch order. Controls can be reused.
save("matched.csv", matches)
for n in (88, 32):
    for m in (1000, 10000):
        for p in ("static", "dynamic"):
            z = [
                x
                for x in matches
                if (x["cards"], x["margin"], x["policy"]) == (n, m, p)
            ]
            print(
                n,
                m,
                p,
                len(z),
                len(set((x["wave"], x["control"]) for x in z)),
                *[
                    round(st.median(x[k] for x in z), 2)
                    for k in ["delta_http", "delta_backend"]
                    + (["delta_residual"] if n == 32 else [])
                ],
                "by wave",
                [
                    round(st.median(x["delta_backend"] for x in z if x["wave"] == w), 2)
                    for w in sorted(set(x["wave"] for x in z))
                ],
            )
# Sensitivity: remove focal request end and backend from label interval.
for n in (88, 32):
    rows = [
        {k: v if k == "policy" else int(v) for k, v in x.items()}
        for x in csv.DictReader((root / f"{n}.csv").open())
    ]
    z = sum(
        [audit([x for x in rows if x["wave"] == w], 1000, True) for w in (2, 4, 7)], []
    )
    assert all(x["policy"] == "dynamic" for x in z)

    def flag(x):
        return x["prior_min"] >= 2 and x["other_upper"] <= 1

    tail = sorted(z, key=lambda x: -x["http"])[: len(z) // 20]
    print(
        n,
        "fixed 100ms retrospective only",
        sum(map(flag, z)),
        len(z),
        sum(map(flag, tail)),
        len(tail),
    )
