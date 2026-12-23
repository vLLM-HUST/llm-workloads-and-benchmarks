"""Local measurement host. Scientist owns the HTTP contract and scheduling."""

import hashlib
import json
from .common import identity
import os
import socket
import sys
from pathlib import Path
from contextvars import ContextVar
from .common import clock, load, save, log


_events = ContextVar("active_trace", default=None)


class TimedLock:
    """Measure waiting on the actual serialized service, preserving its lock."""

    def __init__(self, lock):
        self.lock = lock

    def __enter__(self):
        events = _events.get()
        if events is not None:
            events.append(["queued", clock(), None])
        self.lock.acquire()
        if events is not None:
            events.append(["acquired", clock(), None])
        return self

    def __exit__(self, *unused):
        self.lock.release()
        events = _events.get()
        if events is not None:
            events.append(["released", clock(), None])


class Trace:
    """Capture the underlying FastAPI handler, including rejected and late work."""

    def __init__(self, app, directory, limit, route="/generate"):
        self.route = route
        self.app, self.directory, self.limit = app, directory, limit
        self.active = 0
        self.seen = set()

    async def __call__(self, scope, receive, send):
        from runtime.admission import trace_admission
        from starlette.responses import JSONResponse

        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        if headers.get(b"x-run") != os.environ["BIO_SERVICE_SESSION"].encode():
            return await JSONResponse({}, 403)(scope, receive, send)
        if scope["path"] != self.route:
            if scope["path"] not in ("/health", "/__sample", "/__stop"):
                return await JSONResponse({}, 404)(scope, receive, send)
            return await self.app(scope, receive, send)
        uid = headers.get(b"x-request-id", b"").decode("ascii")
        if not uid or uid in self.seen:
            return await JSONResponse({}, 409)(scope, receive, send)
        self.seen.add(uid)
        record = dict(id=uid, received=clock(), events=[], active_before=self.active)
        request = bytearray()
        response = bytearray()

        async def take():
            msg = await receive()
            request.extend(msg.get("body", b""))
            return msg

        async def emit(msg):
            if msg["type"] == "http.response.start":
                record.update(status=msg["status"], responding=clock())
                msg.setdefault("headers", []).append((b"x-request-id", uid.encode()))
            if msg["type"] == "http.response.body":
                response.extend(msg["body"])
            await send(msg)

        context = _events.set(record["events"])
        self.active += 1
        try:
            with trace_admission(record["events"]):
                if self.active > self.limit:
                    while (await take()).get("more_body"):
                        pass
                    await JSONResponse({"reason": "front_door_limit"}, 429)(
                        scope, take, emit
                    )
                else:
                    await self.app(scope, take, emit)
        finally:
            _events.reset(context)
            self.active -= 1
            record.update(
                closed=clock(),
                body_sha256=identity(json.loads(response)) if response else None,
                input_sha256=hashlib.sha256(request).hexdigest(),
                response_sha256=hashlib.sha256(response).hexdigest(),
            )
            log(self.directory / "server.jsonl", record)


def serve(directory):
    import uvicorn
    from runtime.client import BioRuntime
    from runtime.server import create_app

    plan = load(directory / "plan.json")
    fixture = load(directory / "oracle.json")
    start = clock()
    route = plan.get("route", "/generate")
    if route == "/embed":
        from runtime.trimodal_client import ProTrekRuntime
        from runtime.trimodal_server import create_app as trimodal_app

        runtime = ProTrekRuntime(plan["model_path"])
        runtime.lock = TimedLock(runtime.lock)
        create_app = trimodal_app
    else:
        runtime = BioRuntime(plan["model_path"], **fixture["options"])
    built = clock()
    try:
        app = create_app(runtime)
        if plan.get("schema") in ("bio.diagnostics.v1", "bio.diagnostics.v2"):
            from ..bio_diagnose.observer import Experiment

            observed = Experiment(app, directory, plan, runtime, fixture, _events)
        else:
            observed = Trace(app, directory, plan["limit"], route)

        @app.get("/__sample")
        async def sample(reset: bool = False):
            if observed.active:
                return {"active": observed.active}
            if route == "/embed":
                return dict(worker=None, ns=clock(), active=0)
            (row,) = runtime.engine.collective_rpc(
                "benchmark_memory", kwargs=dict(reset=reset)
            )
            return dict(worker=row, ns=clock(), active=0)

        @app.post("/__stop")
        async def stop():
            server.should_exit = True
            return {"stopping": True}

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            server = uvicorn.Server(
                uvicorn.Config(observed, host="127.0.0.1", port=port, access_log=False)
            )
            save(
                directory / "bound.json",
                dict(
                    port=port,
                    pid=os.getpid(),
                    construct=start,
                    built=built,
                    cpus=sorted(os.sched_getaffinity(0)),
                ),
            )
            server.run(sockets=[sock])
    finally:
        runtime.close()
        save(directory / "stopped.json", dict(pid=os.getpid(), stopped=clock()))


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
