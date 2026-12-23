"""Absolute-time scheduling with prestarted threads and deferred evidence writes."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from hashlib import sha256
import os
import time
from threading import Barrier
from ..bio_service.common import encode, clock, log
from ..bio_service.load import NS, planned, token


def case_at(spec, i):
    return spec.get("only", "short" if i % 2 else "long")


def sleep_to(t):
    while (left := t - clock()) > 0:
        time.sleep(left / NS)


def drive(run, spec, index, cpus):
    lanes = spec.get("lanes", spec.get("workers", 24))
    start_gate = Barrier(lanes + 1, timeout=30)

    def start_worker():
        os.sched_setaffinity(0, cpus)
        start_gate.wait()

    def invoke(j, due, dispatched):
        name = token(index, j)
        row = dict(
            id=name,
            case=case_at(spec, j),
            due=due,
            dispatched=dispatched,
            started=clock(),
            sent=None,
        )
        if due and row["started"] >= end:
            return row | dict(state="missed", ended=clock()), None
        return run(row)

    with ThreadPoolExecutor(max_workers=lanes) as workers:
        warm = [workers.submit(start_worker) for _ in range(lanes)]
        start_gate.wait()
        for task in warm:
            task.result()
        if "rate" in spec:
            begin = clock() + 100_000_000
            end = begin + spec["seconds"] * NS
            jobs = []
            for i in range(planned(spec)):
                due = begin + i * NS // spec["rate"]
                sleep_to(due)
                jobs.append(workers.submit(invoke, i, due, clock()))
            sleep_to(end)
            rows = [job.result() for job in jobs]
        else:
            gate = Barrier(lanes + 1, timeout=30)

            def lane(i):
                gate.wait()
                return [
                    invoke(j * lanes + i, None, clock()) for j in range(spec["calls"])
                ]

            jobs = [workers.submit(lane, i) for i in range(lanes)]
            begin = clock()
            gate.wait()
            rows = sorted(
                [r for job in jobs for r in job.result()], key=lambda r: r[0]["id"]
            )
            end = max(r["ended"] for r, _ in rows)
        return dict(
            index=index,
            begin=begin,
            end=end,
            drained=clock(),
            pool_size=lanes,
            worker_cpus=cpus,
        ), rows


def sender(client, fixture):
    bodies = {k: encode(item["payload"]) for k, item in fixture["cases"].items()}

    def request(row):
        con = HTTPConnection("127.0.0.1", client.port, timeout=30)
        case = row["case"]
        try:
            con.request(
                "POST",
                fixture["cases"][case]["route"],
                bodies[case],
                client.headers | {"X-Request-ID": row["id"]},
            )
            row["sent"] = clock()
            reply = con.getresponse()
            row["headers"] = clock()
            raw = reply.read()
            row.update(
                ended=clock(),
                status=reply.status,
                echo=reply.getheader("X-Request-ID"),
                state="ok"
                if reply.status == 200
                else "rejected"
                if reply.status == 429
                else "error",
            )
            return row, raw
        except (OSError, TimeoutError) as exc:
            raise RuntimeError(f"HTTP failure at {row['id']}") from exc
        finally:
            con.close()

    return request


def persist(root, pairs):
    # No JSON conversion, validation or evidence writes in the request interval.
    for row, raw in pairs:
        if raw is not None:
            if not isinstance(raw, bytes):
                from fastapi.encoders import jsonable_encoder

                raw = encode(jsonable_encoder(raw))
            key = sha256(raw).hexdigest()
            target = root / "responses" / key
            if not target.exists():
                with target.open("xb") as stream:
                    stream.write(raw)
            row.update(response_sha256=key, size=len(raw))
        log(root / "client.jsonl", row)
