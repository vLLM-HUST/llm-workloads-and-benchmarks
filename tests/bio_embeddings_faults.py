"""Local HTTP peer and black-box protocol checks. Never contacts a public endpoint."""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from threading import Thread
import time

FIXTURES = Path(__file__).parent / "fixtures/bio_embeddings"
SOURCE = FIXTURES / "controlled.json"


@contextmanager
def peer(key, received=None):
    hits = Counter()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            body = json.loads(payload)
            token = body["input"]
            assert (
                self.path == "/v1/embeddings"
                and self.headers.get("Authorization") == "Bearer " + key
            )
            assert body == dict(input=token, model="test-only", encoding_format="float")
            hits[token] += 1
            if received is not None:
                received()
            if token in ("slow", "late"):
                time.sleep(0.36)
            if token in ("cancel", "timeout"):
                time.sleep(1.1)
            status = {
                "reject": 403,
                "redirect": 307,
                "retry": 429 if hits[token] == 1 else 200,
            }.get(token, 200)
            obj = dict(
                object="list",
                model="test-only",
                data=[
                    dict(
                        index=0,
                        object="embedding",
                        embedding=[0, 1] if token == "wrong" else [1, 0],
                    )
                ],
            )
            if token == "extra":
                obj["data"][0]["private"] = "discard-this"
            if token == "corrupt":
                obj["data"][0]["index"] = 1
            raw = json.dumps(
                obj if status == 200 else {"error": "untrusted-error"}
            ).encode()
            try:
                self.send_response(status)
                if status == 307:
                    self.send_header("Location", "/private")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except OSError:
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.daemon_threads = True
        worker = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", hits
        finally:
            server.shutdown()
            worker.join()


def exercise(output, python):
    assert (
        sha256((FIXTURES / "rule.json").read_bytes()).hexdigest()
        == json.loads(SOURCE.read_bytes())["reference_sha256"]
    )
    key = secrets.token_hex()

    def cli(*args):
        return subprocess.check_output(
            [python, "-IBm", "vllm_hust_benchmark.bio_embeddings.cli", *args],
            env={"PATH": os.environ["PATH"], "EMBED_TEST": key},
            text=True,
        ).strip()

    frozen = cli("freeze", SOURCE)
    with peer(key) as (url, hits):
        measured = json.loads(
            cli(
                "run",
                SOURCE,
                "--sha256",
                frozen,
                "--base-url",
                url,
                "--key-env",
                "EMBED_TEST",
                "--output",
                output,
                "--observe",
            )
        )
    assert hits == Counter(
        "normal normal slow fast reject retry retry timeout cancel wrong missing extra corrupt redirect late".split()
    )
    assert (
        json.loads(cli("verify", output, "--sha256", measured["seal_sha256"]))["replay"]
        == "identical"
    )
    raw = b"".join(p.read_bytes() for p in output.iterdir())
    for val in (
        key,
        url,
        "discard-this",
        "untrusted-error",
        "test-only",
        "Authorization",
    ):
        assert val.encode() not in raw
    report = json.loads((output / "report.json").read_bytes())
    rows = report["results"]
    assert [r["state"] for r in rows] == [
        "on_time",
        "not_met",
        "on_time",
        "not_met",
        "on_time",
        "not_met",
        "not_met",
        "not_met",
        "unknown",
        "not_met",
        "not_met",
        "not_met",
        "not_met",
    ]
    assert [r["reasons"] for r in rows] == [
        [],
        ["late"],
        [],
        ["rejected"],
        ["rejected"],
        ["timeout"],
        ["cancelled"],
        ["quality_failed"],
        ["quality_unknown"],
        ["failed", "unauthorized_fields"],
        ["failed"],
        ["failed"],
        ["late"],
    ]
    assert rows[2]["qualified_at"] < rows[1]["qualified_at"]
    assert rows[4]["attempts"][1]["sent"] >= rows[4]["attempts"][0]["end"] + 50_000_000
    stats = measured["diagnostics"]
    assert stats["in_drain"] == 1 and stats["missed"] == 0 and stats["late"] == 0
    assert (
        stats["attempts_sent"] == stats["terminal_rows"] == 14
        and stats["retries_sent"] == 1
    )
    assert report["counts"]["planned_results"] == 13 and not stats["distorted"]
    print(json.dumps(measured, sort_keys=True))


if __name__ == "__main__":
    exercise(Path(sys.argv[1]), sys.argv[2])


def interference(output):
    """Introduce actual client delay and saturation, without editing any receipt."""
    from unittest.mock import patch
    from vllm_hust_benchmark.bio_embeddings import cli, collect

    output.mkdir()
    workload = json.loads(SOURCE.read_bytes())
    key = secrets.token_hex()
    wait = collect.until

    async def paused(now, target):
        await wait(now, target)
        if target == 0:
            time.sleep(0.16)

    with peer(key) as (url, hits), patch.dict(os.environ, {"EMBED_TEST": key}):
        for name in ("lag", "capacity", "stopped", "warmup", "drain", "retry"):
            plan = json.loads(SOURCE.read_bytes())
            plan["limits"].update(
                max_lag_ms=80, warmup=0, window_ms=600, concurrency=1, stop_errors=1
            )
            items = workload["cases"]
            plan["cases"] = [dict(items[0], due_ms=600)]
            if name == "capacity":
                plan["cases"] = [
                    dict(items[1], arrival_ms=0, due_ms=600),
                    dict(items[2], due_ms=600),
                ]
            if name in ("stopped", "warmup"):
                plan["cases"] = [
                    dict(items[3], arrival_ms=0, due_ms=600),
                    dict(items[2], arrival_ms=300, due_ms=600),
                ]
                plan["limits"]["warmup"] = int(name == "warmup")
            if name == "drain":
                plan["cases"][0].update(input="timeout", due_ms=120)
                plan["limits"].update(window_ms=120, drain_ms=60)
            if name == "retry":
                plan["cases"][0].update(input="retry", due_ms=40)
                plan["limits"].update(stop_errors=2, backoff_ms=120)
            spec = output / (name + ".json")
            spec.write_text(json.dumps(plan))
            frozen = cli.digest(cli.encode(cli.freeze(spec.read_bytes())[0]))
            dest = output / name
            with patch.object(collect, "until", paused if name == "lag" else wait):
                cli.main(
                    [
                        "run",
                        str(spec),
                        "--sha256",
                        frozen,
                        "--base-url",
                        url,
                        "--key-env",
                        "EMBED_TEST",
                        "--output",
                        str(dest),
                    ]
                )
            stats = json.loads((dest / "diagnostics.json").read_bytes())
            report = json.loads((dest / "report.json").read_bytes())
            assert stats["planned"] == stats["sent_results"] + stats["missed"]
            assert stats["terminal_rows"] == stats["attempts_sent"] + stats["missed"]
            if name in ("drain", "retry"):
                assert not stats["distorted"]
                if name == "retry":
                    assert report["results"][0]["reasons"] == ["late", "rejected"]
                else:
                    assert stats["terminal_by_reason"] == {"drain": 1}
                continue
            assert (
                stats["distorted"]
                and report["scope"]["measurement"] == "diagnostic_only"
            )
            assert "发压失真" in (dest / "summary.md").read_text()
            if name == "lag":
                assert stats["late"] == 1 and report["counts"]["on_time_unique"] == 1
            else:
                assert stats["missed_by_reason"] == {
                    ("capacity" if name == "capacity" else "stopped"): 2
                    if name == "warmup"
                    else 1
                }
        assert hits["fast"] == 0 and hits["reject"] == 2
