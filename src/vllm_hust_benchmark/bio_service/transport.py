"""HTTP transport and owned process lifecycle, always on one monotonic clock."""

from contextlib import contextmanager
from http.client import HTTPConnection
import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
import time
from ..bio_acquire import require
from .common import clock, encode, load, save
from .oracle import body_for


class Client:
    def __init__(self, port, key):
        self.port, self.headers = (
            port,
            {"X-Run": key, "Content-Type": "application/json"},
        )

    def control(self, path):
        con = HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            con.request(
                "POST" if path == "/__stop" else "GET", path, headers=self.headers
            )
            reply = con.getresponse()
            require(reply.status == 200, "Service control failed")
            return json.loads(reply.read())
        finally:
            con.close()

    def send(self, uid, case, item, action="call", due=None, timeout=30):
        body = encode(body_for(item, action))
        path = item.get("route", "/generate")
        require(path in ("/generate", "/embed"), "Unregistered request path")
        con = HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        row = dict(
            id=uid, case=case, action=action, due=due, started=clock(), sent=None
        )
        try:
            con.request("POST", path, body, self.headers | {"X-Request-ID": uid})
            row["sent"] = clock()
            if action == "cancel":
                time.sleep(0.025)
                row["state"] = "cancelled"
            else:
                if action == "timeout":
                    con.sock.settimeout(0.001)
                response = con.getresponse()
                raw = response.read()
                row["ended"] = clock()
                code = response.status
                row.update(
                    echo=response.getheader("X-Request-ID"),
                    status=code,
                    state="ok"
                    if code == 200
                    else "rejected"
                    if 400 <= code < 500
                    else "error",
                    body=json.loads(raw),
                    response_sha256=hashlib.sha256(raw).hexdigest(),
                )
        except TimeoutError:
            row["state"] = "timeout" if row["sent"] else "unsent"
        except (OSError, ValueError) as exc:
            row.update(state="error" if row["sent"] else "unsent", detail=str(exc))
        finally:
            row.setdefault("ended", clock())
            con.close()
        return row

    def drain(self, reset=False):
        end = clock() + 60 * 10**9
        while clock() < end:
            result = self.control("/__sample?reset=" + ("true" if reset else "false"))
            if not result["active"]:
                return result
            time.sleep(0.02)
        raise TimeoutError("Service did not drain")


@contextmanager
def host(root, plan):
    cmd = [
        sys.executable,
        "-m",
        "vllm_hust_benchmark.bio_service.server",
        str(root.resolve()),
    ]
    if plan["cpus"]:
        cmd = ["taskset", "-c", ",".join(map(str, plan["cpus"]["selected"])), *cmd]
    token = secrets.token_hex(16)
    with (root / "process.log").open("xb") as stream:
        start = clock()
        proc = subprocess.Popen(
            cmd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=dict(os.environ, BIO_SERVICE_SESSION=token),
        )
        try:
            while True:
                require(
                    proc.poll() is None,
                    f"Service exited during startup. See {root}/process.log",
                )
                require(clock() - start < 300 * 10**9, "Service readiness timeout")
                if (root / "bound.json").exists():
                    try:
                        client = Client(load(root / "bound.json")["port"], token)
                        health = client.control("/health")
                        break
                    except (ConnectionError, json.JSONDecodeError):
                        pass
                time.sleep(0.05)
            save(
                root / "ready.json",
                dict(start=start, ready=clock(), health=health, pid=proc.pid),
            )
            yield client
            client.control("/__stop")
            require(proc.wait(90) == 0, "Service failed to close")
            save(
                root / "exit.json",
                dict(pid=proc.pid, end=clock(), code=proc.returncode),
            )
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(15)
                except ProcessLookupError:
                    proc.wait(15)
