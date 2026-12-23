"""Local plain HTTP positive and negative controls. These are synthetic, never model scores."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from time import sleep
from hashlib import sha256
from vllm_hust_benchmark.bio_acquire import require
from vllm_hust_benchmark.bio_service.common import clock
from vllm_hust_benchmark.bio_service.transport import Client
from vllm_hust_benchmark.bio_diagnose.attribution import explain
from vllm_hust_benchmark.bio_diagnose.driver import sender
from vllm_hust_benchmark.bio_diagnose.segments import reconcile

MILLION = 10**6
DELAY = 0.080
CASES = [
    "dispatch",
    "executor",
    "prepare",
    "queue",
    "admission",
    "engine_residence",
    "response_preparation",
    "response_read",
    "missing",
    "front_door",
    "service",
]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        name = self.headers["X-Request-ID"]
        if name not in CASES:
            return self.send_error(400)
        events = []
        busy = name == "front_door"
        reject = busy or name == "service"
        origin = "benchmark" if busy else "service"
        stamp = dict(
            id=name,
            received=clock(),
            events=events,
            origin=origin,
            active_before=8 if busy else 0,
            status=429 if reject else 200,
        )
        total = int(self.headers["Content-Length"])
        stamp["input_sha256"] = sha256(self.rfile.read(total)).hexdigest()
        if not reject and name != "missing":
            for step, stage in (
                ("queued", "prepare"),
                ("admit", "queue"),
                ("added", "admission"),
                ("finished", "engine_residence"),
            ):
                if name == stage:
                    sleep(DELAY)
                events.append([step, clock(), None if step == "queued" else name])
        if name == "response_preparation":
            sleep(DELAY)
        data = b'{"reason":"front_door_limit"}' if busy else b"{}"
        stamp.update(response_sha256=sha256(data).hexdigest(), responding=clock())
        self.send_response(stamp["status"])
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Request-ID", name)
        self.end_headers()
        if name == "response_read":
            sleep(DELAY)
        self.wfile.write(data)
        self.server.ledger[name] = stamp | dict(closed=clock())


def run():
    out = []
    with HTTPServer(("127.0.0.1", 0), Handler) as listener:
        listener.ledger = {}
        thread = Thread(target=listener.serve_forever, daemon=True)
        thread.start()
        try:
            send = sender(
                Client(listener.server_port, "local-control"),
                dict(cases=dict(test=dict(payload={}, route="/test"))),
            )
            for name in CASES:
                due = clock()
                if name == "dispatch":
                    sleep(DELAY)
                dispatch = clock()
                if name == "executor":
                    sleep(DELAY)
                c, raw = send(
                    dict(
                        id=name,
                        case="test",
                        due=due,
                        dispatched=dispatch,
                        started=clock(),
                    )
                )
                c.update(response_sha256=sha256(raw).hexdigest(), size=len(raw))
                out.append((c, raw))
        finally:
            listener.shutdown()
            thread.join()
    results = []
    for c, raw in out:
        k = c["id"]
        s = listener.ledger[k]
        code = {
            "missing": "trace.unavailable",
            "dispatch": "driver.late",
            "executor": "driver.late",
            "front_door": "benchmark.limiter",
            "service": "service.rejected",
        }.get(k, "deadline." + k)
        row = reconcile(
            c,
            s,
            c["due"],
            "test",
            dict(route="/generate", limit=8, settings=dict(late_ms=50)),
            dict(mode="limited" if k == "front_door" else "http", trace=True),
            dict(end=clock(), drained=clock(), after=dict(ns=clock())),
            set(),
            lambda *_: (raw == b"{}" and c["status"] == 200, 0),
        )
        got = explain(row, 50 * MILLION)
        require(
            got == code
            and (k not in row["phases_ns"] or row["phases_ns"][k] >= 75 * MILLION),
            "Wrong injected stage: " + k + " observed " + got,
        )
        results.append(
            dict(
                name=k,
                expected=code,
                actual=got,
                client=c,
                server=s,
                phases_ns=row["phases_ns"],
            )
        )
    return dict(synthetic=True, passed=True, sleep_ms=80, deadline_ms=50, cases=results)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
