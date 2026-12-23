"""Same resident runtime for all cells. A limiter exists only in the limited cell."""

from contextlib import contextmanager
import hashlib
import os
from ..bio_acquire import require
from ..bio_service.common import clock, log
from .driver import drive, persist


async def hold_echo(milliseconds):
    """A timer can resume early. Check the same monotonic clock as the audit."""
    import asyncio

    deadline = clock() + milliseconds * 1_000_000
    while (remaining := deadline - clock()) > 0:
        await asyncio.sleep(max(remaining, 1_000_000) / 1_000_000_000)


class Experiment:
    def __init__(self, app, root, plan, runtime, fixture, events):
        self.app, self.root, self.plan, self.events = app, root, plan, events
        self.index = -1
        self.active = 0
        self.pending = []
        self.seen = set()
        self.echo = b"x" * plan["echo_bytes"]

        @app.get("/__select")
        def select(index: int):
            require(
                not self.active and not self.pending and index == self.index + 1,
                "Wrong window",
            )
            self.spec = plan["settings"]["windows"][index]
            self.index = index
            return dict(index=index)

        @app.get("/__native")
        def native(index: int):
            require(
                self.index == index and self.spec["mode"] == "native",
                "Wrong native selection",
            )

            def run(row):
                case = fixture["cases"][row["case"]]
                record = dict(id=row["id"], events=[], received=clock())
                with self.tracing(record):
                    row["sent"] = clock()
                    if plan["route"] == "/embed":
                        body = runtime.embed(**case["payload"])
                    else:
                        body = {"outputs": runtime.generate(**case["payload"])}
                    row.update(ended=clock(), status=200, state="ok")
                record.update(returned=row["ended"])
                self.pending.append(record)
                return row, body

            data, pairs = drive(run, self.spec, index, plan["cpus"]["selected"])
            persist(root, pairs)
            return data

        @app.get("/__flush")
        def flush(index: int):
            require(
                not self.active and self.index == index, "Cannot flush active window"
            )
            for record in sorted(self.pending, key=lambda x: x["id"]):
                log(root / "server.jsonl", record)
            count = len(self.pending)
            self.pending.clear()
            return dict(index=index, count=count)

    @contextmanager
    def tracing(self, record):
        if not self.spec["trace"]:
            yield
            return
        from runtime.admission import trace_admission

        context = self.events.set(record["events"])
        try:
            with trace_admission(record["events"]):
                yield
        finally:
            self.events.reset(context)

    async def __call__(self, scope, receive, send):
        from starlette.responses import JSONResponse, Response

        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        if headers.get(b"x-run") != os.environ["BIO_SERVICE_SESSION"].encode():
            return await JSONResponse({}, 403)(scope, receive, send)
        if scope["path"] in (
            "/__select",
            "/__flush",
            "/__native",
            "/health",
            "/__sample",
            "/__stop",
        ):
            return await self.app(scope, receive, send)
        uid = headers.get(b"x-request-id", b"").decode("ascii")
        if (
            scope["path"] != self.plan["route"]
            or self.index < 0
            or uid in self.seen
            or not uid.startswith(f"w{self.index:03d}-")
            or self.spec["mode"] == "native"
        ):
            return await JSONResponse({}, 409)(scope, receive, send)
        self.seen.add(uid)
        row = dict(id=uid, received=clock(), active_before=self.active, events=[])
        self.active += 1
        request = hashlib.sha256()
        response = hashlib.sha256()

        async def take():
            msg = await receive()
            request.update(msg.get("body", b""))
            return msg

        async def emit(msg):
            if msg["type"] == "http.response.start":
                row.update(status=msg["status"], responding=clock())
                msg.setdefault("headers", []).append((b"x-request-id", uid.encode()))
            if msg["type"] == "http.response.body":
                response.update(msg["body"])
            await send(msg)

        try:
            mode = self.spec["mode"]
            if mode == "calibration" or (
                mode == "limited" and self.active > self.plan["limit"]
            ):
                while (await take()).get("more_body"):
                    pass
                if self.spec.get("hold_ms"):
                    await hold_echo(self.spec["hold_ms"])
                reply = (
                    Response(self.echo)
                    if mode == "calibration"
                    else JSONResponse({"reason": "front_door_limit"}, 429)
                )
                row["origin"] = "echo" if mode == "calibration" else "benchmark"
                await reply(scope, take, emit)
            else:
                row["origin"] = "service"
                with self.tracing(row):
                    await self.app(scope, take, emit)
        finally:
            self.active -= 1
            row.update(
                closed=clock(),
                input_sha256=request.hexdigest(),
                response_sha256=response.hexdigest(),
            )
            self.pending.append(row)
