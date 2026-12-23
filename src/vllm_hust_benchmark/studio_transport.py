"""Local vLLM token-stream diagnostic. Preflight by default; no retries or service control."""

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time
from uuid import uuid4

from .studio_plan import LIMIT, REQUESTS, canonical, decode, read
from .studio_results import digest, observation, plan_from_directory


class InvalidResponse(ValueError):
    pass


def ensure(condition, message="protocol"):
    if not condition:
        raise InvalidResponse(message)


def image_url(content):
    from base64 import b64encode

    if content.startswith(b"\xff\xd8\xff"):
        fmt = "jpeg"
    elif content.startswith(b"\x89PNG\r\n\x1a\n"):
        fmt = "png"
    elif content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        fmt = "webp"
    else:
        raise ValueError("Unsupported image")
    return "data:image/" + fmt + ";base64," + b64encode(content).decode("ascii")


@dataclass(frozen=True)
class Budget:
    port: int
    model: str
    max_requests: int
    max_output_tokens: int
    duration_s: int
    parallel: int
    timeout_s: int
    max_failures: int

    def validate(self, plan):
        for value, high in (
            (self.port, 65535),
            (self.max_requests, 5000),
            (self.max_output_tokens, 5000 * 32768),
            (self.parallel, 128),
            (self.duration_s, 604800),
            (self.timeout_s, 604800),
            (self.max_failures, self.max_requests),
        ):
            if type(value) is not int or not 1 <= value <= high:
                raise ValueError("Invalid limit")
        if not re.fullmatch(r"[A-Za-z0-9][a-zA-Z0-9._:/-]{0,191}", self.model):
            raise ValueError("Invalid model alias")
        if (
            len(plan) > self.max_requests
            or sum(p["max_tokens"] for p in plan) > self.max_output_tokens
            or plan[-1]["planned_ns"] >= self.duration_s * 10**9
        ):
            raise ValueError("Plan exceeds approved limits")


def check_event_budget(plan):
    # Leave room for per-request metadata and dispatch rows in the 64 MiB journal.
    ensure(sum(p["max_tokens"] for p in plan) <= 1_000_000, "event_log_budget")


def prepare(
    root,
    receipt,
    budget,
    *,
    cache_usage=False,
    event_times=False,
    journal_batch=None,
    selection_directory=None,
    selection_profiles=None,
):
    roster, rows = _single(root, receipt, selection_directory, selection_profiles)
    return _serialize(
        root.resolve(), roster, rows, budget, cache_usage, event_times, journal_batch
    )


def _single(root, receipt, selection_directory, selection_profiles):
    root = root.resolve()
    roster = plan_from_directory(root, receipt)
    payload = read(root / REQUESTS, LIMIT)
    ensure(sha256(payload).hexdigest() == roster["group_sha256"], "input_changed")
    rows = [decode(line) for line in payload.splitlines()]
    from .studio_split_plan import locked, selection_marker, verify_binding

    manifest = locked(root / "manifest.json", roster["manifest_sha256"])
    marked = selection_marker(manifest, rows)
    if marked or selection_directory is not None or selection_profiles is not None:
        ensure(
            marked
            and receipt["schema"] == "studio-plan-receipt/v2"
            and selection_directory is not None
            and selection_profiles is not None,
            "selection_required",
        )
        roster["split_sampling"] = verify_binding(
            manifest, rows, selection_directory.resolve(), selection_profiles.resolve()
        )
    return roster, rows


def prepare_offer(
    root,
    config_id,
    group,
    budget,
    *,
    cache_usage=False,
    event_times=False,
    journal_batch=None,
    trial=None,
    pair=None,
):
    from .studio_offer_roster import scheduled

    roster, rows = scheduled(root.absolute(), config_id, group)
    header, requests = _serialize(
        root, roster, rows, budget, cache_usage, event_times, journal_batch
    )
    if trial is not None:
        from .studio_trial_binding import check_offer, check_new_trial

        ensure(
            isinstance(trial, (list, tuple))
            and len(trial) == 4
            and all(isinstance(x, str) for x in trial)
        )
        check_new_trial(trial[0])
        header["offer_trial"] = check_offer(roster, config_id, group, *trial)
    if pair is not None:
        from .studio_trial_binding import check_pair

        ensure(isinstance(pair, (list, tuple)) and len(pair) == 2)
        header["offer_pair"] = dict(id=pair[0], arm=pair[1])
        check_pair(header)
    return header, requests


def _serialize(
    root, roster, rows, budget, cache_usage, event_times, journal_batch, *, models=None
):
    budget.validate(roster["plan"])
    routes = [
        "/v1/chat/completions" if "image" in row else "/v1/completions" for row in rows
    ]
    mixed = len(set(routes)) > 1
    endpoint = routes if mixed else routes[0]
    requests, fingerprints, size = [], [], 0
    for row, planned in zip(rows, roster["plan"], strict=True):
        data = dict(
            model=budget.model if models is None else models[len(requests)],
            temperature=0,
            n=1,
            stream=True,
            return_token_ids=True,
            max_tokens=planned["max_tokens"],
            stream_options={"include_usage": True},
        )
        if "image" in row:
            content = []
            name = row["image"]
            ensure(re.fullmatch(r"media/[0-9a-f]{64}\.img", name), "media_path")
            image = read(root / name, LIMIT)
            ensure(sha256(image).hexdigest() == name[6:-4], "media_changed")
            content.append(dict(type="image_url", image_url=dict(url=image_url(image))))
            ensure(
                isinstance(row.get("question"), str) and row["question"].strip(),
                "missing_question",
            )
            content.append(dict(type="text", text=row["question"]))
            data["messages"] = [dict(role="user", content=content)]
        else:
            data["prompt"] = row["prompt_token_ids"]
        body = canonical(data)
        size += len(body)
        ensure(size <= 2 * LIMIT, "serialized_plan_too_large")
        wire = sha256(body).hexdigest()
        source_hash = sha256(canonical(row)).hexdigest()
        ensure(source_hash == planned["payload_sha256"], "input_changed")
        requests.append((planned, body, row["prompt_token_ids"], wire, source_hash))
        fingerprints.append(wire)
    settings = dict(vars(budget))
    settings["model"] = digest(settings["model"])
    header = dict(
        schema="studio-transport/v2" if cache_usage else "studio-transport/v1",
        stage="unscored_transport",
        endpoint=endpoint,
        budget=settings,
        workload=roster,
        wire_sha256=fingerprints,
        prompt_sha256=[digest(r["prompt_token_ids"]) for r in rows],
        clock="client_monotonic_ns",
    )
    if mixed:
        header.update(schema="studio-transport/v3", cache_usage=cache_usage)
    if event_times or journal_batch is not None:
        check_event_budget(roster["plan"])
        header.update(schema="studio-transport/v4", cache_usage=cache_usage)
    if journal_batch is not None:
        ensure(type(journal_batch) is int and 1 <= journal_batch <= 128)
        header.update(schema="studio-transport/v5", journal_batch=journal_batch)
    return header, requests


def token_list(value):
    return isinstance(value, list) and all(
        type(t) is int and 0 <= t < 2**32 for t in value
    )


def reported_cache(usage, prompt_length):
    details = usage.get("prompt_tokens_details")
    if details is None:
        return None
    ensure(isinstance(details, dict), "usage")
    cached = details.get("cached_tokens")
    ensure(
        cached is None or type(cached) is int and 0 <= cached <= prompt_length, "usage"
    )
    return cached


class TokenStream:
    def __init__(self, expected, budget, model, *, event_times=False):
        self.expected, self.budget, self.model = expected, budget, model
        self.prompt_seen = False
        self.returned_prompt_hash = None
        self.identity = self.first = self.last = self.finish = self.usage = None
        self.tokens = []
        self.events = [] if event_times else None

    def push(self, obj, at):
        ensure(
            isinstance(obj, dict)
            and not obj.get("error")
            and obj.get("model") == self.model,
            "model_or_server_error",
        )
        key = obj.get("id")
        ensure(
            isinstance(key, str) and key and self.identity in (None, key), "response_id"
        )
        self.identity = key
        choices = obj.get("choices")
        ensure(isinstance(choices, list) and len(choices) <= 1)
        choice = choices[0] if choices else {}
        ensure(isinstance(choice, dict))
        for prompt in (obj.get("prompt_token_ids"), choice.get("prompt_token_ids")):
            if prompt is not None:
                ensure(
                    token_list(prompt) and prompt == self.expected,
                    "rendered_input_mismatch",
                )
                self.prompt_seen = True
                self.returned_prompt_hash = digest(prompt)
        if choices:
            ensure(
                type(choice.get("index")) is int
                and choice["index"] == 0
                and self.finish is None
            )
            delta = choice.get("delta") or {}
            ensure(
                isinstance(delta, dict)
                and not delta.get("tool_calls")
                and not delta.get("function_call")
            )
            ids = choice.get("token_ids")
            if ids is None:
                ids = []
            ensure(token_list(ids))
            if not ids:
                ensure(
                    not (
                        choice.get("text")
                        or delta.get("content")
                        or delta.get("reasoning")
                        or delta.get("reasoning_content")
                    ),
                    "missing_token_ids",
                )
            else:
                ensure(len(self.tokens) + len(ids) <= self.budget, "over_budget")
                if self.first is None:
                    self.first = at
                if self.events is not None:
                    ensure(type(at) is int and at >= (self.last or 0))
                    self.events.append([at, len(ids)])
                self.last = at
                self.tokens.extend(ids)
            self.finish = choice.get("finish_reason")
            ensure(self.finish in (None, "stop", "length"), "finish")
        if obj.get("usage") is not None:
            ensure(
                self.usage is None
                and isinstance(obj["usage"], dict)
                and self.finish is not None,
                "usage",
            )
            self.usage = obj["usage"]

    def result(self):
        ensure(self.prompt_seen, "missing_prompt_ids")
        ensure(self.tokens and self.finish and self.usage, "incomplete")
        for k, count in (
            ("prompt_tokens", len(self.expected)),
            ("completion_tokens", len(self.tokens)),
        ):
            ensure(type(self.usage.get(k)) is int and self.usage[k] == count, "usage")
        # A coalesced one-chunk stream does not resolve the last token time separately.
        return dict(
            status="ok" if self.finish == "stop" else "truncated",
            first_token_ns=self.first,
            last_token_ns=self.last
            if self.last > self.first or len(self.tokens) == 1
            else None,
            output_tokens=len(self.tokens),
            output_sha256=digest(self.tokens),
            input_tokens=len(self.expected),
        )


async def receive(response, stream, now):
    ensure(response.status_code == 200, "http")
    ensure(
        response.headers.get("content-type", "").split(";")[0].strip().lower()
        == "text/event-stream"
        and response.headers.get("content-encoding", "identity") == "identity",
        "not_sse",
    )
    size, pending = 0, bytearray()
    async for chunk in response.aiter_raw():
        at = now()
        size += len(chunk)
        ensure(size <= 16 * 1024**2, "response_too_large")
        pending.extend(chunk)
        while True:
            pos = pending.find(b"\n")
            if pos < 0:
                break
            line = bytes(pending[:pos]).rstrip(b"\r")
            del pending[: pos + 1]
            if not line or line.startswith(b":"):
                continue
            ensure(line.startswith(b"data:"), "invalid_sse")
            value = line[5:].strip()
            if value == b"[DONE]":
                return stream.result()
            stream.push(decode(value), at)
    raise InvalidResponse("missing_done")


def durable(stream, item):
    stream.write(canonical(item) + b"\n")
    stream.flush()
    os.fsync(stream.fileno())


class JournalBarrier:
    """Flush ready records on the same loop, without a collection timeout."""

    def __init__(self, stream, limit, now):
        self.stream, self.limit, self.now = stream, limit, now
        self.pending = []
        self.failed = False
        self.sequence = 0

    async def append(self, item):
        if self.failed:
            raise OSError("journal unavailable")
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        if not self.pending:
            loop.call_soon(self.flush)
        self.pending.append((item, future))
        return await future

    def flush(self):
        while self.pending:
            group, self.pending = self.pending[: self.limit], self.pending[self.limit :]
            start = self.now()
            try:
                for item, _ in group:
                    if "dispatch" in item:
                        item = dict(
                            item,
                            batch=self.sequence + 1,
                            records=len(group),
                            begin_ns=start,
                        )
                    self.stream.write(canonical(item) + b"\n")
                self.stream.flush()
                os.fsync(self.stream.fileno())
            except Exception as exc:
                self.failed = True
                for _, future in group + self.pending:
                    if not future.done():
                        future.set_exception(exc)
                self.pending = []
                return
            self.sequence += 1
            receipt = dict(
                batch=self.sequence,
                records=len(group),
                begin_ns=start,
                durable_ns=self.now(),
            )
            for _, future in group:
                if not future.done():
                    future.set_result(receipt)


async def run(header, requests, budget, output, confirmation):
    return await _run(header, requests, budget, output, confirmation, None)


async def _run(header, requests, budget, output, confirmation, captured):
    import httpx

    ensure(confirmation == digest(header), "unapproved_plan")
    from .studio_trial_binding import check_pair

    check_pair(header)
    if "offer_trial" in header:
        from .studio_trial_binding import receipt_trial, check_new_trial

        check_new_trial(receipt_trial(header)[0])
    trace = header["schema"] == "studio-transport/v5"
    if trace:
        ensure(
            type(header["journal_batch"]) is int and 1 <= header["journal_batch"] <= 128
        )
    timed = trace or header["schema"] == "studio-transport/v4"
    if timed:
        check_event_budget(header["workload"]["plan"])
        ensure(type(header["cache_usage"]) is bool)
    mixed = header["schema"] == "studio-transport/v3" or (
        timed and isinstance(header["endpoint"], list)
    )
    if mixed:
        routes = header["endpoint"]
        capture = header["cache_usage"]
        ensure(
            type(capture) is bool
            and isinstance(routes, list)
            and len(routes) == len(requests)
            and set(routes) == {"/v1/completions", "/v1/chat/completions"}
        )
        routes = tuple(routes)
    else:
        ensure(
            timed or header["schema"] in ("studio-transport/v1", "studio-transport/v2")
        )
        capture = (
            header["cache_usage"]
            if timed
            else header["schema"] == "studio-transport/v2"
        )
        ensure(header["endpoint"] in ("/v1/completions", "/v1/chat/completions"))
        routes = (header["endpoint"],) * len(requests)
    budget.validate(header["workload"]["plan"])
    cfg = dict(vars(budget), model=digest(budget.model))
    ensure(cfg == header["budget"], "changed_budget")
    ensure(
        len(requests) == len(header["workload"]["plan"]) == len(header["wire_sha256"])
    )
    for i, (p, body, tokens, wire, source_hash) in enumerate(requests):
        ensure(
            p == header["workload"]["plan"][i]
            and wire == header["wire_sha256"][i]
            and source_hash == p["payload_sha256"]
            and sha256(body).hexdigest() == wire
            and digest(tokens) == header["prompt_sha256"][i]
            and len(tokens) == p["input_tokens"],
            "changed_request",
        )
        data = decode(body)
        if routes[i] == "/v1/completions":
            ensure(
                data.get("prompt") == tokens and "messages" not in data,
                "changed_request",
            )
        else:
            ensure(
                "prompt" not in data
                and data["messages"][0]["content"][0]["type"] == "image_url",
                "changed_request",
            )
    output.mkdir(mode=0o700, exist_ok=False)
    run_id = uuid4().hex
    base_url = f"http://127.0.0.1:{budget.port}"
    stop = asyncio.Event()
    failures = 0
    counts = Counter()
    completed = {}
    # Every in-flight call can fail. Reserve the worst case before dispatch.
    gate = asyncio.Condition()
    active = 0
    async with httpx.AsyncClient(
        trust_env=False,
        follow_redirects=False,
        timeout=budget.timeout_s,
        limits=httpx.Limits(max_connections=budget.parallel),
    ) as client:
        with (output / "journal.jsonl").open("xb") as journal:
            durable(journal, dict(run_id=run_id, approval=confirmation, header=header))
            zero = time.monotonic_ns()

            def now():
                return time.monotonic_ns() - zero

            barrier = (
                JournalBarrier(journal, header["journal_batch"], now) if trace else None
            )

            async def one(index, request):
                nonlocal failures, active
                p, body, tokens, wire, source_hash = request
                entered = now() if trace else None
                dispatch = None
                request_id = f"{run_id}-{index}"
                start = headers_at = None
                stream = TokenStream(
                    tokens, p["max_tokens"], decode(body)["model"], event_times=timed
                )
                cached = None
                reason, fields = None, dict(status="not_sent")

                async def exchange():
                    nonlocal headers_at, start
                    start = now()
                    if start >= budget.duration_s * 10**9:
                        start = None
                        return dict(status="not_sent")
                    async with client.stream(
                        "POST",
                        base_url + routes[index],
                        content=body,
                        headers={
                            "Content-Type": "application/json",
                            "Accept": "text/event-stream",
                            "Accept-Encoding": "identity",
                            "X-Request-Id": request_id,
                        },
                    ) as res:
                        headers_at = now()
                        return await receive(res, stream, now)

                async with gate:
                    await gate.wait_for(
                        lambda: (
                            stop.is_set()
                            or active
                            < min(budget.parallel, budget.max_failures - failures)
                        )
                    )
                    active += 1
                    admitted = now() if trace else None
                try:
                    remaining = budget.duration_s - now() / 1e9
                    if stop.is_set() or remaining <= 0:
                        reason = "failure_limit" if stop.is_set() else "deadline"
                    else:
                        intent = dict(dispatch=index, key=p["key"], wire_sha256=wire)
                        if trace:
                            dispatch = await barrier.append(intent)
                        else:
                            durable(journal, intent)
                        remaining = budget.duration_s - now() / 1e9
                        if trace and barrier.failed:
                            raise OSError("journal unavailable")
                        if remaining <= 0:
                            reason = "deadline"
                        else:
                            try:
                                fields = await asyncio.wait_for(
                                    exchange(), min(remaining, budget.timeout_s)
                                )
                                if capture and start is not None:
                                    cached = reported_cache(stream.usage, len(tokens))
                                if start is None:
                                    reason = "deadline"
                                elif fields["status"] == "truncated" and not (
                                    header.get("diagnostic") == "prefill-1"
                                    and p["max_tokens"] == fields["output_tokens"] == 1
                                ):
                                    reason = "length"
                            except (asyncio.TimeoutError, httpx.TimeoutException):
                                reason = "timeout" if start is not None else "deadline"
                            except httpx.HTTPError:
                                reason = "transport"
                            except InvalidResponse as exc:
                                fields = dict(status="not_sent")
                                reason = str(exc)
                            except (
                                ValueError,
                                RecursionError,
                                OverflowError,
                                TypeError,
                            ):
                                reason = "malformed_response"
                        if reason and start is not None:
                            if fields["status"] == "not_sent":
                                fields = dict(
                                    status="timeout" if reason == "timeout" else "error"
                                )
                            failures += 1
                            if failures >= budget.max_failures:
                                stop.set()
                    end = now() if start is not None else None
                    event = observation(
                        p,
                        request_id=request_id,
                        payload_sha256=source_hash,
                        submitted_ns=start,
                        finished_ns=end,
                        **fields,
                    )
                    counts[event["status"]] += 1
                    if captured is not None and event["status"] in ("ok", "truncated"):
                        captured.append(
                            dict(
                                request_id=event["request_id"], token_ids=stream.tokens
                            )
                        )
                    completed[index] = dict(
                        index=index,
                        event=event,
                        response_headers_ns=headers_at,
                        returned_prompt_sha256=stream.returned_prompt_hash,
                        wire_sha256=sha256(body).hexdigest()
                        if start is not None
                        else None,
                        response_id_sha256=digest(stream.identity)
                        if stream.identity
                        else None,
                        reason=reason,
                    )
                    if capture:
                        completed[index]["reported_cached_tokens"] = cached
                    if timed:
                        completed[index]["token_events"] = (
                            stream.events
                            if event["status"] in ("ok", "truncated")
                            else None
                        )
                    if trace:
                        completed[index]["dispatch_timing"] = dict(
                            entered_ns=entered, admitted_ns=admitted, commit=dispatch
                        )
                        await barrier.append(completed[index])
                    else:
                        durable(journal, completed[index])
                finally:
                    async with gate:
                        active -= 1
                        gate.notify_all()

            tasks = []
            for i, request in enumerate(requests):
                if trace and barrier.failed:
                    break
                delay = request[0]["planned_ns"] / 1e9 - now() / 1e9
                if delay > 0 and not stop.is_set():
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=delay)
                    except asyncio.TimeoutError:
                        pass
                tasks.append(asyncio.create_task(one(i, request)))
            if trace:
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
            else:
                await asyncio.gather(*tasks)
            durable(journal, dict(closed=True, counts=dict(counts)))
    record = dict(
        schema=header["schema"].replace("transport/", "transport-result/"),
        run_id=run_id,
        approval=confirmation,
        header=header,
        rows=[completed[i] for i in range(len(requests))],
    )
    pending = output / "pending.json"
    with pending.open("xb") as f:
        durable(f, record)
    pending.rename(output / "result.json")
    binding = (
        {"trial_binding_sha256": header["offer_trial"]["binding_sha256"]}
        if "offer_trial" in header
        else {}
    )
    if "offer_pair" in header:
        binding["offer_pair"] = header["offer_pair"]
    return dict(
        **binding,
        stage=header["stage"],
        counts=dict(counts),
        run_id=run_id,
        retry=False,
        sha256=sha256((output / "result.json").read_bytes()).hexdigest(),
    )


async def _scored_offer(header, requests, budget, args, prepared):
    from .studio_mmlu_quality import score
    from .studio_run_status import inspect_run
    from llm_serving_workloads.studio import transport_report

    contract, tokenizer, refs = prepared
    ensure(args.confirm == digest([header, contract]), "unapproved_quality")
    captured = []
    folder = args.output.resolve()
    result = await _run(header, requests, budget, args.output, digest(header), captured)
    try:
        journal = sha256(read(folder / "journal.jsonl", LIMIT)).hexdigest()
        state = inspect_run(folder, journal_sha256=journal)
        ensure(
            state["state"] == "recorded"
            and not state["torn"]
            and not state["unresolved"]
            and not state["dispatch_without_result"]
            and state["sha256"] == result["sha256"]
        )
        raw = read(folder / "result.json", LIMIT)
        ensure(sha256(raw).hexdigest() == result["sha256"])
        doc = decode(raw)
        ensure(doc["run_id"] == result["run_id"] and doc["header"] == header)
        root = args.directory.resolve()
        transport_report.review(
            doc,
            None,
            read(root / "manifest.json", 131072),
            read(root / (args.offer_group + ".plan.jsonl"), LIMIT),
            directory=root,
            model_alias=args.model,
            offer_config=args.offer_config,
            offer_group=args.offer_group,
            trial_binding=args.offer_trial[3] if args.offer_trial else None,
        )
        quality = score(
            doc, dict(run_id=result["run_id"], rows=captured), refs, tokenizer
        )
        proof = dict(
            quality=quality,
            contract=contract,
            run_id=result["run_id"],
            confirmation=args.confirm,
            result_sha256=result["sha256"],
            journal_sha256=journal,
        )
        with (folder / "quality.pending").open("xb") as f:
            durable(f, proof)
        (folder / "quality.pending").rename(folder / "quality.json")
        return dict(
            result,
            projected_quality=quality,
            quality_sha256=sha256(canonical(proof) + b"\n").hexdigest(),
        )
    except (
        ValueError,
        OSError,
        ArithmeticError,
        KeyError,
        TypeError,
        AttributeError,
        RecursionError,
    ):
        return dict(
            result, projected_quality=None, quality_error="review_failed_no_resubmit"
        )
    finally:
        captured.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--receipt", type=Path)
    source.add_argument("--offer-config")
    parser.add_argument(
        "--offer-pair",
        nargs=2,
        metavar=("PAIR_ID", "ARM"),
        help="Declare 32 lowercase hex digits and off or on for a bound trial. Does not change the server.",
    )
    parser.add_argument(
        "--offer-trial",
        nargs=4,
        metavar=("COMPONENT", "TARGET", "PROFILE", "BINDING"),
        help="Check the selected group against an offline project trial",
    )
    parser.add_argument("--offer-group", choices=("baseline", "candidate", "contrast"))
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    for name in (
        "max-requests",
        "max-output-tokens",
        "duration-s",
        "parallel",
        "timeout-s",
        "max-failures",
    ):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument(
        "--mmlu-quality-tokenizer-sha256",
        help="Score MMLU-Pro offers in memory. Supply verified serving tokenizer SHA-256.",
    )
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--confirm")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--selection-directory", type=Path, help="Frozen split-sampling index directory"
    )
    parser.add_argument(
        "--selection-profiles", type=Path, help="Frozen rendered input profiles"
    )
    parser.add_argument(
        "--journal-batch",
        type=int,
        help="v5: trace dispatch and sync at most 1-128 already-ready journal rows together",
    )
    parser.add_argument(
        "--event-times",
        action="store_true",
        help="Record client receive times and token counts of nonempty SSE events (v4)",
    )
    parser.add_argument(
        "--cache-usage",
        action="store_true",
        help="Record optional usage.prompt_tokens_details.cached_tokens in the receipt",
    )
    args = parser.parse_args()
    if args.send != bool(args.confirm and args.output) or (
        not args.send and (args.confirm or args.output)
    ):
        parser.error(
            "Sending requires --send, the preflight --confirm digest and a fresh --output directory"
        )
    try:
        budget = Budget(**{k: getattr(args, k) for k in Budget.__annotations__})
        options = dict(
            cache_usage=args.cache_usage,
            event_times=args.event_times,
            journal_batch=args.journal_batch,
        )
        if args.offer_config is not None:
            ensure(
                args.offer_group
                and args.selection_directory is None
                and args.selection_profiles is None
            )
            header, requests = prepare_offer(
                args.directory,
                args.offer_config,
                args.offer_group,
                budget,
                trial=args.offer_trial,
                pair=args.offer_pair,
                **options,
            )
        else:
            ensure(
                args.offer_group is None
                and args.offer_trial is None
                and args.offer_pair is None
            )
            header, requests = prepare(
                args.directory,
                decode(read(args.receipt.resolve(), 65536)),
                budget,
                selection_directory=args.selection_directory,
                selection_profiles=args.selection_profiles,
                **options,
            )
        prepared = None
        if args.mmlu_quality_tokenizer_sha256 is not None:
            ensure(args.offer_config is not None, "offer_only")
            from llm_serving_workloads.studio.mmlu_projection import (
                prepare as quality_plan,
            )

            prepared = quality_plan(header, args.mmlu_quality_tokenizer_sha256)
        if args.send:
            result = asyncio.run(
                _scored_offer(header, requests, budget, args, prepared)
                if prepared
                else run(header, requests, budget, args.output, args.confirm)
            )
        else:
            result = dict(
                stage="preflight_only",
                requests=len(requests),
                endpoint=header["endpoint"],
                effective_parallel=min(
                    budget.parallel, budget.max_failures, len(requests)
                ),
                output_cap=sum(p[0]["max_tokens"] for p in requests),
                confirm=digest(header),
            )
            if prepared:
                result.update(
                    projected_quality=prepared[0], confirm=digest([header, prepared[0]])
                )
            if args.offer_config is not None:
                if args.offer_pair:
                    result["offer_pair"] = header["offer_pair"]
                if args.offer_trial:
                    result["trial_binding_sha256"] = args.offer_trial[3]
                result.update(
                    config_id=args.offer_config,
                    group=args.offer_group,
                    plan_sha256=header["workload"]["plan_sha256"],
                )
            if "journal_batch" in header:
                result["journal_batch"] = header["journal_batch"]
            if "split_sampling" in header["workload"]:
                result["split_sampling"] = header["workload"]["split_sampling"]
    except FileExistsError:
        parser.error(
            "Run directory already claimed. Inspect journal; do not resubmit an unknown outcome."
        )
    except ImportError:
        if args.mmlu_quality_tokenizer_sha256 is not None:
            parser.error(
                "Scoring requires matching Studio, benchmark, provider and offline tokenizer dependencies"
            )
        parser.error("Sending needs the optional studio-transport dependency")
    except InvalidResponse as exc:
        if str(exc) == "selection_required":
            parser.error(
                "Selected plans require --selection-directory and --selection-profiles. Check plan type."
            )
        parser.error(
            "Preflight or confirmation failed. Inspect the journal before further action."
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        ArithmeticError,
        OSError,
        RecursionError,
    ):
        parser.error(
            "Preflight, confirmation or local operation failed. Check the journal before further action."
        )
    print(json.dumps(result, allow_nan=False))
    if args.send and (
        result.get("quality_error") or result["counts"].get("ok", 0) != len(requests)
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
