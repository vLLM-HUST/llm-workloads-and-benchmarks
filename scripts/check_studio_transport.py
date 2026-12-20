"""Exercise both public-pool routes with a loopback fixture only. No inference."""

import argparse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

from vllm_hust_benchmark.studio_results import digest
from vllm_hust_benchmark.studio_transport import Budget, prepare


@contextmanager
def echo_service(rows, mode):
    captured = []
    if any("image" in row for row in rows):
        from vllm_hust_benchmark.studio_plan import offline_encoder

        encoder = offline_encoder()
    errors = []

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                index = int(self.headers["X-Request-Id"].rsplit("-", 1)[1])
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                row = rows[index]
                captured.append(index)
                assert (
                    data["stream"]
                    and data["return_token_ids"]
                    and data["stream_options"]["include_usage"]
                )
                assert (
                    data["max_tokens"] == row["max_tokens"]
                    and data["model"] == "fixture"
                )
                prompt = row["prompt_token_ids"]
                chat = "image" in row
                if chat:
                    assert self.path == "/v1/chat/completions"
                    parts = data["messages"][0]["content"]
                    assert parts[-1]["text"] == row["question"]
                    assert len(parts) == 1 + int("image" in row)
                    if "image" in row:
                        import base64
                        from hashlib import sha256

                        encoded = parts[0]["image_url"]["url"].split(",", 1)[1]
                        assert (
                            sha256(base64.b64decode(encoded)).hexdigest()
                            == row["image"][6:-4]
                        )
                    text = (
                        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                        "<|im_start|>user\n<|vision_start|>"
                        + "<|image_pad|>" * row["visual_tokens"]
                        + "<|vision_end|>"
                        + parts[-1]["text"]
                        + "<|im_end|>\n<|im_start|>assistant\n"
                    )
                    prompt = encoder.encode(text, add_special_tokens=False).ids
                    assert prompt == row["prompt_token_ids"]
                else:
                    assert self.path == "/v1/completions" and data["prompt"] == prompt
                    prompt = data["prompt"]
                if mode == "timeout":
                    time.sleep(1.5)
                    return
                if mode == "redirect":
                    self.send_response(307)
                    self.send_header("Location", "/should-not-follow")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def emit(choices, **extra):
                    packet = dict(
                        id="response-" + str(index),
                        model="fixture",
                        choices=choices,
                        **extra,
                    )
                    raw = ("data: " + json.dumps(packet) + "\r\n\r\n").encode()
                    self.wfile.write(raw[:9])
                    self.wfile.write(raw[9:])
                    self.wfile.flush()

                first = prompt if mode != "wrong_prompt" else list(reversed(prompt))
                if chat:
                    emit(
                        [dict(index=0, delta={"role": "assistant"})],
                        prompt_token_ids=first,
                    )
                else:
                    emit([dict(index=0, prompt_token_ids=first, text="")])
                time.sleep(0.02)
                emit(
                    [
                        dict(
                            index=0,
                            token_ids=[81],
                            **(
                                {"delta": {"content": "fixture-private-marker"}}
                                if chat
                                else {"text": "fixture-private-marker"}
                            ),
                        )
                    ]
                )
                time.sleep(
                    0.61 if mode == "stall" and row.get("source") == "GSM8K" else 0.02
                )
                emit(
                    [
                        dict(
                            index=0,
                            token_ids=[82],
                            finish_reason="length" if mode == "length" else "stop",
                        )
                    ]
                )
                usage = dict(prompt_tokens=len(prompt), completion_tokens=2)
                if mode == "cache_all" or mode == "cache" and index % 3 != 2:
                    usage["prompt_tokens_details"] = dict(
                        cached_tokens=0 if index % 3 else min(32, len(prompt))
                    )
                if mode == "bad_cache":
                    usage["prompt_tokens_details"] = dict(cached_tokens=len(prompt) + 1)
                emit([], usage=usage)
                if mode != "missing_done":
                    self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:
                errors.append(type(error).__name__)

    with ThreadingHTTPServer(("127.0.0.1", 0), Mock) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, captured
        finally:
            server.shutdown()
            thread.join()
    assert not errors, errors


def exercise(
    plan,
    receipt,
    folder,
    mode,
    *,
    event_times=False,
    selection_directory=None,
    selection_profiles=None,
):
    rows = [
        json.loads(s)
        for s in (plan / "candidate.requests.jsonl").read_bytes().splitlines()
    ]
    total = sum(r["max_tokens"] for r in rows)
    with echo_service(rows, mode) as (port, hits):
        base = [
            sys.executable,
            "-m",
            "vllm_hust_benchmark.studio_transport",
            str(plan),
            "--receipt",
            str(receipt),
            "--port",
            str(port),
            "--model",
            "fixture",
            "--max-requests",
            str(len(rows)),
            "--max-output-tokens",
            str(total),
            "--duration-s",
            "15",
            "--parallel",
            "4",
            "--timeout-s",
            "1" if mode == "timeout" else "8",
            "--max-failures",
            "1" if mode not in ("ok", "cache", "cache_all", "stall") else "4",
        ]

        def invoke(argv, expected):
            p = subprocess.run(argv, timeout=25, capture_output=True, text=True)
            assert p.returncode == expected, (p.returncode, p.stderr[-350:])
            return json.loads(p.stdout) if p.stdout else None

        if selection_directory is not None:
            invoke(base, 2)
            options = base[base.index("--max-requests") :]
            limits = {
                k[2:].replace("-", "_"): int(v)
                for k, v in zip(options[::2], options[1::2])
            }
            header, _ = prepare(
                plan,
                json.loads(receipt.read_bytes()),
                Budget(model="fixture", port=port, **limits),
                selection_directory=selection_directory,
                selection_profiles=selection_profiles,
            )
            missing = [
                *base,
                "--output",
                str(folder),
                "--send",
                "--confirm",
                digest(header),
            ]
            invoke(missing, 2)
            del header["workload"]["split_sampling"]
            old_confirmation = digest(header)
            assert not hits and not folder.exists()
            base.extend(
                [
                    "--selection-directory",
                    str(selection_directory),
                    "--selection-profiles",
                    str(selection_profiles),
                ]
            )
        review = invoke(base, 0)
        if selection_directory is not None:
            assert review["split_sampling"]["checked_rows"] == len(rows)
            invoke(
                [
                    *base,
                    "--output",
                    str(folder),
                    "--send",
                    "--confirm",
                    old_confirmation,
                ],
                2,
            )
            assert not hits and not folder.exists()
        assert not hits and review["stage"] == "preflight_only"
        if event_times:
            previous = review["confirm"]
            base.append("--event-times")
            review = invoke(base, 0)
            assert review["confirm"] != previous and not hits
        if mode in ("cache", "cache_all", "bad_cache"):
            previous = review["confirm"]
            base.append("--cache-usage")
            review = invoke(base, 0)
            assert review["confirm"] != previous
            invoke([*base, "--output", str(folder), "--send", "--confirm", previous], 2)
            assert not folder.exists() and not hits
        action = [
            *base,
            "--output",
            str(folder),
            "--send",
            "--confirm",
            review["confirm"],
        ]
        invoke(action[:-1] + ["0" * 64], 2)
        assert not folder.exists() and not hits
        receipt = invoke(
            action, 0 if mode in ("ok", "cache", "cache_all", "stall") else 1
        )
        assert receipt["retry"] is False
        before = list(hits)
        invoke(action, 2)
        assert hits == before
        report = json.loads((folder / "result.json").read_bytes())
        assert len(report["rows"]) == len(rows)
        assert all(
            b"fixture-private-marker" not in f.read_bytes() for f in folder.iterdir()
        )
        if event_times:
            assert report["schema"] == "studio-transport-result/v4"
            for record in report["rows"]:
                e = record["event"]
                assert record["token_events"] == (
                    [[e["first_token_ns"], 1], [e["last_token_ns"], 1]]
                    if e["status"] in ("ok", "truncated")
                    else None
                )
        if mode in ("ok", "cache", "cache_all", "stall"):
            if mode == "cache" and not event_times:
                mixed = len({"image" in r for r in rows}) == 2
                assert report["schema"] == (
                    "studio-transport-result/v3"
                    if mixed
                    else "studio-transport-result/v2"
                )
                assert [r["reported_cached_tokens"] for r in report["rows"]][:3] == [
                    min(32, len(rows[0]["prompt_token_ids"])),
                    0,
                    None,
                ]
            assert sorted(hits) == list(range(len(rows)))
            for record in report["rows"]:
                event = record["event"]
                assert event["status"] == "ok" and event["output_sha256"] == digest(
                    [81, 82]
                )
                assert (
                    event["submitted_ns"]
                    <= record["response_headers_ns"]
                    < event["first_token_ns"]
                )
                assert (
                    event["first_token_ns"]
                    < event["last_token_ns"]
                    <= event["finished_ns"]
                )
        else:
            assert hits == [0]
            reason = dict(
                wrong_prompt="rendered_input_mismatch",
                redirect="http",
                bad_cache="usage",
            ).get(mode, mode)
            assert report["rows"][0]["reason"] == reason, (
                mode,
                report["rows"][0]["reason"],
            )
            assert receipt["counts"]["not_sent"] == len(rows) - 1
        print(plan.name, mode, receipt["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-directory", type=Path)
    parser.add_argument("--selection-profiles", type=Path)
    parser.add_argument("--event-times", action="store_true")
    parser.add_argument(
        "--scenario", choices=("stall", "cache", "length", "wrong_prompt")
    )
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    cases = (
        "ok",
        "cache",
        "cache_all",
        "bad_cache",
        "length",
        "wrong_prompt",
        "missing_done",
        "redirect",
        "timeout",
    )
    for scenario in [args.scenario] if args.scenario else cases:
        exercise(
            args.directory,
            args.receipt,
            args.output / scenario,
            scenario,
            event_times=args.event_times,
            selection_directory=args.selection_directory,
            selection_profiles=args.selection_profiles,
        )
