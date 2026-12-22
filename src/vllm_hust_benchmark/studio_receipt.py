"""Local experiment receipts and an optional, user-approved browser hand-off."""

from decimal import Decimal, ROUND_HALF_UP
import hashlib
import http.client
import json
import math
import re
import secrets
import sys
import time
from pathlib import Path

from .studio_plan import canonical, decode, read, require

HOST = "workbench.sage.org.ai"
COLUMNS = (
    "input planned_ns submitted_ns first_ns last_ns finished_ns output cached status"
)
STATES = ("ok", "error", "timeout", "truncated", "not_sent")


def validate_tag(tag):
    if tag is not None:
        require(isinstance(tag, str) and re.fullmatch(r"[0-9a-f]{32}", tag) is not None)
    return tag


def validate_goal(goal):
    if goal is None:
        return None
    require(
        isinstance(goal, str)
        and re.fullmatch(
            r"(success|correct|ttft|throughput|tail):[1-9][0-9]{0,8}", goal
        )
        is not None
    )
    metric, threshold = goal.split(":")
    require(metric not in {"success", "correct"} or int(threshold) <= 100)
    return goal


def _quantile(values, fraction):
    values = sorted(values)
    if values:
        # Match JS Number.toFixed(4) on the exact same binary64 milliseconds.
        ms = values[math.ceil(fraction * len(values)) - 1] / 1_000_000
        return float(
            Decimal.from_float(ms).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        )
    return None


def summary(report, study=None):
    """Project numbers and bounded identifiers only. Do not export timing rows."""
    require(report["columns"] == COLUMNS and report["schema"] == "studio-experiment/1")
    require(
        report["ranking_eligible"] is False and report["activation_verified"] is False
    )
    rows = report["rows"]
    require(0 < len(rows) <= 5000)
    require(all(len(r) == 9 and r[8] in STATES for r in rows))
    diagnostic = "diagnostic" in report
    accepted = {"ok", "truncated"} if diagnostic else {"ok"}
    if diagnostic:
        require(report["diagnostic"] == "prefill-1" and report.get("score") is None)
    for row in rows:
        require((row[8] == "not_sent") == (row[2] is None))
        if row[8] in accepted:
            if diagnostic:
                require(
                    type(row[0]) is int
                    and row[0] > 0
                    and row[6] == 1
                    and row[4] == row[3]
                )
            require(all(type(row[i]) is int for i in (2, 3, 5, 6)))
            require(0 <= row[2] <= row[3] <= row[5] and row[6] >= 0)
            require(
                row[4] is None or (type(row[4]) is int and row[3] <= row[4] <= row[5])
            )
    ok = [r for r in rows if r[8] in accepted]
    sent = [r for r in rows if r[2] is not None]
    finished = [
        r
        for r in sent
        if r[8] != "not_sent"
        and type(r[2]) is int
        and type(r[5]) is int
        and 0 <= r[2] <= r[5]
    ]
    require(len(finished) == len(sent) and len(ok) <= len(sent))
    span = max((r[5] for r in sent), default=0) - min((r[2] for r in sent), default=0)
    output = sum(r[6] for r in ok)
    score = report.get("score")
    correct = None
    if score is not None:
        correct = score["outcomes"].get("correct", 0)
        require(type(correct) is int and 0 <= correct <= len(ok))
        require(
            score["planned"] == len(rows)
            and score["correct_fraction"] == correct / len(rows)
        )
    goal = validate_goal(report.get("goal"))
    result = {
        **({"goal": goal} if goal else {}),
        "version": 2,
        "submitted": len(sent),
        "finished": len(finished),
        "study": validate_tag(study) or report["run"],
        "run": report["run"],
        "config": report["config"],
        "plan": report["plan"],
        "environment": report["environment"],
        "inputs": report["inputs"],
        "conditions": report["conditions"],
        "result": report["result_sha256"],
        "arm": report["arm"],
        "mod": report["mod"],
        "group": report["group"],
        "planned": len(rows),
        "success": len(ok),
        "correct": correct,
        "ttft_ms": _quantile((r[3] - r[2] for r in ok), 0.5),
        "tpot_ms": _quantile(
            ((r[4] - r[3]) / (r[6] - 1) for r in ok if r[6] > 1 and r[4] is not None),
            0.5,
        ),
        "tail_ms": _quantile((r[5] - r[2] for r in ok), 0.95),
        "output_tokens": output,
        "elapsed_ns": span,
    }
    if diagnostic:
        require(not goal or goal.startswith(("ttft:", "tail:", "success:")))
        result.update(
            version=3,
            diagnostic="prefill-1",
            at_limit=sum(row[8] == "truncated" for row in ok),
            input_tokens=sum(row[0] for row in ok),
        )
    require(re.fullmatch("[a-z0-9-]{1,128}", result["mod"]))
    require(
        result["group"] is None
        or re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", result["group"])
    )
    return result


def save(directory, study):
    path = Path(directory).resolve()
    wrapped = decode(read(path / "studio-report.json", 8 * 1024 * 1024))
    payload = wrapped["payload"].encode("utf-8")
    require(hashlib.sha256(payload).hexdigest() == wrapped["sha256"])
    data = summary(decode(payload), study)
    record = canonical(data)
    body = canonical(
        {
            "receipt": record.decode("utf-8"),
            "digest": hashlib.sha256(record).hexdigest(),
        }
    )
    with (path / "studio-record.json").open("xb") as f:
        f.write(body)
    return data


def _post(proof, data):
    # Single pinned origin. Never follow redirects, use browser cookies or read ambient credentials.
    conn = http.client.HTTPSConnection(HOST, timeout=6)
    try:
        conn.request(
            "POST",
            "/api/workloads/v1/deposit",
            canonical(data),
            headers={
                "Content-Type": "application/json",
                "Origin": "https://" + HOST,
                "Authorization": "Workload " + proof,
            },
        )
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("Transfer unavailable")
        return json.loads(response.read(256))["state"]
    finally:
        conn.close()


def hand_off(data, *, post=_post, sleep=time.sleep, stream=None):
    stream = stream or sys.stderr
    proof = secrets.token_hex(32)
    challenge = hashlib.sha256(proof.encode("ascii")).hexdigest()
    print(
        "请在已登录的电脑打开下方链接并确认接收。链接不包含报告或登录凭据，约两分钟内有效。",
        file=stream,
    )
    print(
        "https://" + HOST + "/workloads/index.html#runs/receive/" + challenge,
        file=stream,
        flush=True,
    )
    sent = False
    for _ in range(60):
        state = post(proof, {})
        if state == "ready" and not sent:
            # Never resend a record after an ambiguous transport failure.
            sent = True
            state = post(proof, data)
        if state == "saved":
            return True
        if state not in ("waiting", "ready", "received"):
            break
        sleep(2)
    return False


def finish(directory, study, offer, *, terminal=None, send=hand_off):
    """Never turn a receipt or sharing error into a reason to rerun inference."""
    stream = terminal if terminal is not None else sys.stdin
    try:
        data = save(directory, study)
    except Exception:
        print(
            "报告已保留，精简记录未生成。请导入 studio-report.json，勿重跑实验。",
            file=sys.stderr,
        )
        return "report_only"
    print(
        "已保存 studio-record.json。如需详细比较，请保留同目录的 studio-report.json。",
        file=sys.stderr,
    )
    if data["finished"] != data["planned"] or not data["elapsed_ns"]:
        print(
            "本批次有未发送的请求或缺少有效耗时。报告留在服务器，仅供本地核对。",
            file=sys.stderr,
        )
        return "local"
    try:
        if not offer or not stream.isatty():
            return "local"
        print(
            "是否回传本次摘要到研报站，供本人和指定审核人查看？"
            "只发送配置、运行和环境摘要标识、组别、MOD、目标阈值、计数与性能质量统计。"
            "不含原文、逐请求明细或密钥。[y/N] ",
            end="",
            file=sys.stderr,
            flush=True,
        )
        if stream.readline().strip().lower() not in ("y", "yes", "是"):
            return "local"
        if send(data):
            print("研报站已确认保存。", file=sys.stderr)
            return "saved"
    except (Exception, KeyboardInterrupt):
        pass
    print(
        "未收到回传确认。请在实验记录中核对，必要时导入本地文件。请勿重跑推理。",
        file=sys.stderr,
    )
    return "unconfirmed"
