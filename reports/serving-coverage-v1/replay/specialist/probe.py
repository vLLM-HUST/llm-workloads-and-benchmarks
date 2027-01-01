"""Loopback-only OAI streaming client. Each invocation owns a private record."""

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

host = "http://127.0.0.1:"
selection = os.environ.get("SPECIALIST_MODEL")
if selection not in ("35b", "14b"):
    raise SystemExit("Set SPECIALIST_MODEL to 35b or 14b")
big = selection == "35b"
model = "qwen3.5-35b" if big else "qwen2.5-14b"
base = host + ("18971" if big else "18972")


def opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def server():
    with opener().open(base + "/v1/models", timeout=10) as r:
        j = json.load(r)["data"][0]
        assert j["id"] == model and j["max_model_len"] >= 46646


def metrics():
    with opener().open(base + "/metrics", timeout=15) as r:
        return {
            line.split("{")[0]: float(line.split()[-1])
            for line in r.read().decode().splitlines()
            if line.startswith(
                (
                    "vllm:prompt_tokens_total{",
                    "vllm:generation_tokens_total{",
                    "vllm:request_success_total{",
                )
            )
        }


def send(d, label, completion=False):
    assert re.fullmatch("[a-z0-9-]+", label)
    out = Path("raw", label + ".json")
    out.parent.mkdir(mode=0o700, exist_ok=True)
    assert not out.exists(), label
    d.update(
        model=model, temperature=0, stream=True, stream_options={"include_usage": True}
    )
    if not completion and big:
        d["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode()
    req = urllib.request.Request(
        base + ("/v1/completions" if completion else "/v1/chat/completions"),
        data=body,
        headers={"Content-Type": "application/json"},
    )
    reason = first = None
    done = False
    usage = {}
    calls = {}
    content = []
    tokens = []
    err = ""
    status = 0
    rawhash = hashlib.sha256()
    client = opener()
    start = time.monotonic_ns()
    try:
        with client.open(req, timeout=300) as s:
            status = s.status
            for line in s:
                now = time.monotonic_ns()
                rawhash.update(line)
                if not line.startswith(b"data:"):
                    continue
                z = line[5:].strip()
                if z == b"[DONE]":
                    done = True
                    break
                x = json.loads(z)
                if x.get("error"):
                    raise ValueError(str(x["error"])[:210])
                if x.get("usage"):
                    usage = x["usage"]
                for item in x.get("choices", []):
                    delta = item if completion else item["delta"]
                    val = delta.get("text" if completion else "content") or ""
                    tc = delta.get("tool_calls") or []
                    tids = item.get("token_ids") or delta.get("token_ids") or []
                    if first is None and (
                        val
                        or tids
                        or any(
                            y.get("function", {}).get("name")
                            or y.get("function", {}).get("arguments")
                            for y in tc
                        )
                    ):
                        first = now
                    content.append(val)
                    tokens.extend(tids)
                    for t in tc:
                        m = calls.setdefault(
                            t["index"],
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if t.get("id"):
                            m["id"] = t["id"]
                        for k in ["name", "arguments"]:
                            m["function"][k] += (t.get("function") or {}).get(k) or ""
                    if item.get("finish_reason"):
                        reason = item["finish_reason"]
    except urllib.error.HTTPError as e:
        status = e.code
        err = e.read(420).decode("utf8", "replace")
    except Exception as ex:
        err = repr(ex)[:420]
    end = time.monotonic_ns()
    text = "".join(content)
    n = usage.get("prompt_tokens", 0)
    o = usage.get("completion_tokens", 0)
    ok = bool(
        status == 200
        and done
        and not err
        and first
        and n > 0
        and o > 0
        and (text.strip() or calls or tokens)
        and (
            reason in ("stop", "tool_calls")
            or (completion and reason == "length" and o == d.get("max_tokens"))
        )
    )
    record = dict(
        label=label,
        model=model,
        request_sha256=digest(body),
        sse_sha256=rawhash.hexdigest(),
        text=text,
        token_ids=tokens,
        calls=list(calls.values()),
        inputs=n,
        outputs=o,
        reason=reason,
        ok=ok,
        done=done,
        start=start,
        first=first,
        end=end,
        error=err,
        http=status,
        usage=usage,
    )
    with out.open("x", encoding="utf8") as f:
        json.dump(record, f, ensure_ascii=False)
    if not ok:
        print("invalid", label, status, reason, err[:124], flush=True)
    return record


def chat(messages, limit, label, tools=None):
    d = dict(messages=messages, max_tokens=limit)
    if tools:
        d.update(tools=tools, tool_choice="auto")
    return send(d, label)


def replay(ids, n, label):
    return send(
        dict(prompt=ids, max_tokens=n, ignore_eos=True, return_token_ids=True),
        label,
        True,
    )


if __name__ == "__main__":
    server()
    print(model, metrics(), flush=True)
    r = chat(
        [{"role": "user", "content": "Return just the two letters OK."}], 32, "warm-a"
    )
    print(r["ok"], r["reason"], r["outputs"], r["text"][:42])
    r = replay([45, 87, 23, 41, 62, 718, 5, 287, 8] * 32, 16, "warm-b")
    print(r["ok"], len(r["token_ids"]), r["outputs"])
    r = chat(
        [{"role": "user", "content": "Call get_temp for Wuhan."}],
        100,
        "warm-t",
        [
            {
                "type": "function",
                "function": {
                    "name": "get_temp",
                    "description": "Get temperature of a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    )
    print(r["ok"], r["reason"], r["calls"], metrics())
