"""An open-loop, bounded caller. No server hooks, SDK retries or redirects."""

import asyncio
from datetime import datetime, timezone
import os
import re
from time import monotonic_ns
from urllib.parse import urlsplit

from ..bio_delivery.contract import Invalid, decode, require
from .workload import MS, digest, response

MAX_BYTES = 512 * 1024


def connection(base, key_env):
    try:
        url = urlsplit(base)
        valid = (
            base.isascii()
            and not re.search(r"[\s\\?#%]", base)
            and url.hostname
            and all(32 < ord(c) < 127 for c in base)
            and url.username is None
            and url.port != 0
            and (
                url.scheme == "https"
                or (url.scheme == "http" and url.hostname in ("127.0.0.1", "::1"))
            )
        )
    except ValueError:
        valid = False
    require(valid, "invalid_endpoint")
    require(re.fullmatch("[A-Za-z_][A-Za-z_0-9]*", key_env), "invalid_key_reference")
    secret = os.environ.get(key_env, "")
    require(re.fullmatch("[!-~]+", secret), "invalid_credential")
    return base.rstrip("/") + "/embeddings", {
        "Authorization": "Bearer " + secret,
        "Content-Type": "application/json",
        "Accept-Encoding": "identity",
    }


class Cutoff(Exception):
    pass


async def exchange(client, url, payload, plan, row, now, guard):
    import httpx

    async def trace(event, info):
        if event == "http11.send_request_headers.started":
            stamp = now()
            if guard(stamp):
                raise Cutoff
            require("sent" not in row, "implicit_retry")
            row["sent"] = stamp

    try:
        async with client.stream(
            "POST", url, content=payload, extensions={"trace": trace}
        ) as reply:
            require("sent" in row, "missing_send_trace")
            row.update(first=now(), status=reply.status_code)
            if reply.headers.get("content-encoding", "identity").lower() != "identity":
                row.update(end=now(), reason="encoding")
                return
            body = bytearray()
            async for chunk in reply.aiter_raw(chunk_size=8192):
                if len(body) + len(chunk) > MAX_BYTES:
                    row.update(end=now(), reason="too_large")
                    return
                body.extend(chunk)
            row.update(end=now(), response_sha256=digest(body))
            if reply.status_code == 200:
                row.update(response(bytes(body), plan))
            else:
                row.update(reason="http")
                # An error envelope must not smuggle payload fields past a retry.
                try:
                    error = decode(bytes(body))
                except Invalid:
                    error = None
                if isinstance(error, dict) and error.keys() - {
                    "error",
                    "message",
                    "detail",
                    "code",
                    "type",
                }:
                    row.update(reason="unauthorized")
    except httpx.InvalidURL:
        raise Invalid("invalid_endpoint") from None
    except httpx.RequestError:
        if "end" not in row:
            row.update(end=now(), reason="transport")


async def request(
    client, url, payload, plan, row, now, window, deadline, expiry, stopped
):
    def guard(stamp):
        if stopped():
            return "stopped"
        if stamp >= window:
            return "window"
        if stamp >= deadline:
            return expiry
        return None

    start = now()
    reason = guard(start)
    if reason:
        row.update(reason=reason, end=start)
        return
    try:
        await asyncio.wait_for(
            exchange(client, url, payload, plan, row, now, guard),
            (deadline - start) / 1e9,
        )
    except (asyncio.TimeoutError, Cutoff):
        if "end" not in row:
            end = now()
            row.update(
                reason=expiry if "sent" in row else guard(end) or expiry, end=end
            )
    if row["end"] > deadline and row["reason"] not in ("stopped", "window"):
        # A stalled event loop can dispatch a timer after a socket becomes ready.
        row.pop("vector", None)
        row.pop("response_sha256", None)
        row["reason"] = expiry


async def until(now, target):
    while (remaining := target - now()) > 0:
        await asyncio.sleep(remaining / 1e9)


async def measure(data, plan, payloads, client=None, url=None):
    cfg = plan["limits"]
    window = cfg["window_ms"] * MS
    drain = window + cfg["drain_ms"] * MS
    timeout = cfg["timeout_ms"] * MS
    errors = active = 0
    warm_start = monotonic_ns()

    def stopped():
        return errors >= cfg["stop_errors"]

    def warm_clock():
        return monotonic_ns() - warm_start

    if client:
        for i in range(cfg["warmup"]):
            row = dict(start=warm_clock(), request_sha256=digest(payloads[0]))
            await request(
                client,
                url,
                payloads[0],
                plan,
                row,
                warm_clock,
                2**63 - 1,
                row["start"] + timeout,
                "timeout",
                stopped,
            )
            data["warmup"].append(row)
            if row["reason"] != "complete":
                # Failed preflight must never drive the scheduled workload.
                errors = cfg["stop_errors"]
                break
    origin = monotonic_ns()
    data["warmup_ns"] = origin - warm_start

    def now():
        return monotonic_ns() - origin

    async def sample():
        step = cfg["sample_ms"] * MS
        target = step
        while target < window:
            await until(now, target)
            actual = now()
            data["samples"].append([target, actual])
            target = (actual // step + 1) * step

    async def dispatch(index, case):
        nonlocal active, errors
        at = case["arrival_ms"] * MS
        cancel = case.get("cancel_ms", drain // MS + 1) * MS
        rows = data["cases"][index]
        for seq in range(cfg["max_attempts"]):
            await until(now, at)
            start = now()
            row = dict(start=start, request_sha256=digest(payloads[index]))
            rows.append(row)
            if client is None:
                row.update(reason="idle", end=start)
                return
            if (
                stopped()
                or start >= window
                or active >= cfg["concurrency"]
                or start >= cancel
            ):
                reason = (
                    "stopped"
                    if stopped()
                    else "window"
                    if start >= window
                    else "cancelled"
                    if start >= cancel
                    else "capacity"
                )
                row.update(reason=reason, end=start)
                return
            active += 1
            try:
                deadline, expiry = min(
                    (drain, "drain"),
                    (cancel, "cancelled"),
                    (start + timeout, "timeout"),
                )
                await request(
                    client,
                    url,
                    payloads[index],
                    plan,
                    row,
                    now,
                    window,
                    deadline,
                    expiry,
                    stopped,
                )
            finally:
                active -= 1
            if row["reason"] != "complete":
                errors += 1
            at = row["end"] + cfg["backoff_ms"] * MS
            if (
                row["reason"] != "http"
                or row["status"] not in (429, 503)
                or at >= min(window, cancel)
                or stopped()
            ):
                break

    tasks = [dispatch(i, c) for i, c in enumerate(plan["cases"])]
    if data["observe"]:
        tasks.append(sample())
    await asyncio.gather(until(now, window), *tasks)
    data.update(drained_ns=now())
    return origin


async def collect(plan, payloads, observe, base=None, key_env=None):
    data = dict(
        schema="bio.embedding-capture.v1",
        utc=datetime.now(timezone.utc).isoformat(),
        endpoint_sha256=None,
        observe=observe,
        samples=[],
        warmup=[],
        cases=[[] for _ in payloads],
    )
    if base is None:
        origin = await measure(data, plan, payloads)
    else:
        url, headers = connection(base, key_env)
        try:
            import httpx
        except ImportError:
            raise Invalid("install_httpx") from None
        data.update(endpoint_sha256=digest(url.encode()))
        limits = httpx.Limits(
            max_connections=plan["limits"]["concurrency"], max_keepalive_connections=0
        )
        transport = httpx.AsyncHTTPTransport(retries=0, trust_env=False, limits=limits)
        async with httpx.AsyncClient(
            headers=headers,
            transport=transport,
            timeout=None,
            trust_env=False,
            follow_redirects=False,
        ) as client:
            origin = await measure(data, plan, payloads, client, url)
    data["cleanup_end_ns"] = monotonic_ns() - origin
    return data
