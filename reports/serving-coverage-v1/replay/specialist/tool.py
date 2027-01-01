"""Private, offline ToolBench reference-call audit. No tool code is executed.

Only probe.chat connects to an inference server. No credentials, online tools,
evaluators or web services are needed. Tool arguments are never interpreted as code.
"""

from pathlib import Path
import argparse
import copy
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
IDS = (588, 608, 1073)
LIMIT = 1024
FORMAT = "toolbench-offline-calls/1"


def require(test, why):
    if not test:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def serial(x):
    return json.dumps(
        x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def document(obj):
    return (
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()


def no_duplicates(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate argument key")
    return result


def params(s):
    if isinstance(s, str):
        s = json.loads(s, object_pairs_hook=no_duplicates)
    require(isinstance(s, dict), "expected one JSON object")
    serial(s)  # reject NaN and infinities even if nested
    return s


def fn_message(name, arguments, label):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": label,
                "type": "function",
                "function": {"name": name, "arguments": serial(arguments)},
            }
        ],
    }


def get_call(response):
    if not response.get("ok"):
        return "", None, "request_failed"
    calls = response.get("calls") or []
    if not calls:
        return "", None, "no_call"
    if not isinstance(calls, list) or len(calls) != 1:
        return "", None, "not_single_call"
    try:
        call = calls[0]
        require(call.get("type", "function") == "function", "call type")
        name = call["function"]["name"]
        require(isinstance(name, str) and name, "call name")
    except (TypeError, AttributeError, KeyError, ValueError):
        return "", None, "malformed_call"
    try:
        arguments = params(call["function"]["arguments"])
    except (ValueError, KeyError, TypeError, RecursionError):
        return name, None, "malformed_arguments"
    return name, arguments, "parsed"


def grade(response, ref, allowed):
    name, args, status = get_call(response)
    name_match = name == ref["name"]
    exact_args = (
        args is not None and digest(serial(args).encode()) == ref["args_sha256"]
    )
    declaration = allowed.get(name)
    keys_ok = False
    if declaration and args is not None:
        p = declaration["parameters"]
        keys_ok = (
            set(p.get("required") or []) <= set(args) <= set(p.get("properties") or {})
        )
    is_finish = ref["name"] == "Finish"
    if is_finish:
        finish_ok = bool(
            name_match
            and keys_ok
            and args.get("return_type") == "give_answer"
            and isinstance(args.get("final_answer"), str)
            and args["final_answer"].strip()
        )
    else:
        finish_ok = False
    return {
        "request_ok": bool(response.get("ok")),
        "status": status,
        "listed_name": bool(declaration),
        "name_match": name_match,
        "listed_keys_and_required_present": keys_ok,
        "arguments_exact": exact_args,
        "call_exact": name_match and exact_args,
        "finish": is_finish,
        "finish_with_answer": finish_ok,
        "finish_mode_match": bool(
            is_finish
            and name_match
            and keys_ok
            and args.get("return_type") == ref["return_type"]
            and (finish_ok or ref["return_type"] == "give_up_and_restart")
        ),
    }


def run_item(item, chat):
    qid = item["id"]
    tools = item["tools"]
    allowed = {t["function"]["name"]: t["function"] for t in tools}
    history = copy.deepcopy(item["messages"])
    steps = []
    aligned = True
    prefix_exact = 0
    for i, ref in enumerate(item["frames"]):
        label = f"tool-{qid}-{i}"
        response = chat(
            copy.deepcopy(history), limit=LIMIT, label=label, tools=copy.deepcopy(tools)
        )
        step = grade(response, ref, allowed)
        step.update(label=label, aligned_prefix=aligned)
        steps.append(step)
        if step["finish"]:
            break
        if aligned and step["call_exact"]:
            prefix_exact += 1
        else:
            aligned = False
        # Each next prediction uses only the original *prior* calls and their
        # recorded observations. After divergence the next probe is conditional
        # and never presented as the response to a mismatched API call.
        cid = f"call_{qid}_{i}"
        history.append(fn_message(ref["name"], ref["arguments"], cid))
        history.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "name": ref["name"],
                "content": ref["observation"],
            }
        )
    nonterminal = steps[:-1]
    terminal = steps[-1]
    require(
        terminal["finish"] and len(steps) == len(item["frames"]), "incomplete reference"
    )
    return {
        "id": qid,
        "requests": len(steps),
        "ok": sum(s["request_ok"] for s in steps),
        "api_count": len(tools) - 1,
        "tool_steps": len(nonterminal),
        "name_hits": sum(s["name_match"] for s in nonterminal),
        "exact_hits": sum(s["call_exact"] for s in nonterminal),
        "prefix_exact": prefix_exact,
        "all_tool_calls_exact": int(aligned),
        "finish_with_answer": int(terminal["finish_with_answer"]),
        "finish_mode_match": int(terminal["finish_mode_match"]),
        "trajectory_and_finish": int(aligned and terminal["finish_with_answer"]),
        "path_and_mode_match": int(aligned and terminal["finish_mode_match"]),
        "reference_finish": item["frames"][-1]["return_type"],
        "steps": steps,
    }


def run(plan, chat):
    require(
        plan["schema"] == FORMAT and [q["id"] for q in plan["items"]] == list(IDS),
        "unexpected scope or order",
    )
    rows = [run_item(q, chat) for q in plan["items"]]
    total = {
        key: sum(r[key] for r in rows)
        for key in (
            "requests",
            "ok",
            "tool_steps",
            "name_hits",
            "exact_hits",
            "prefix_exact",
            "all_tool_calls_exact",
            "finish_with_answer",
            "trajectory_and_finish",
            "finish_mode_match",
            "path_and_mode_match",
        )
    }
    total.update(tasks=len(rows), errors=total["requests"] - total["ok"])
    return {
        "schema": FORMAT,
        "source": plan["source"],
        "input_sha256": digest(document(plan)),
        "method": {
            "suite": "ToolBench G1 · offline, fixed reference prefixes",
            "limit_per_prediction": LIMIT,
            "tool_scoring": "Single native call. Exact case-sensitive function name and JSON object equality. Object key order and formatting ignored. Array order, scalar types and spelling preserved.",
            "context": "Question and all declared APIs. At each position, only prior reference calls and their saved observations are present. No reference thought or target answer. Steps after a miss are conditioned on the original prefix.",
            "prefix_exact": "Number of exact nonterminal actions before the first miss.",
            "finish": "Separate conditional Finish call with give_answer and nonblank final_answer, with all required keys and no unknown keys.",
            "trajectory_and_finish": "All nonterminal calls exact plus the Finish format check. No comparison of answer quality.",
            "path_and_mode_match": "All nonterminal calls exact plus reference Finish disposition, including give_up_and_restart for 588. No requirement that answer wording be identical.",
            "limitations": "No live or simulated API execution, no ToolEval, no FAC and no claim of task-level correctness. Alternative valid actions may fail exact matching.",
        },
        "summary": total,
        "items": rows,
    }


HASHES = {
    "G1_instruction.json": "419b7d5e5b309b0f5582961516995ec28cd9da96ceb422f8d943fc4f63512362",  # pragma: allowlist secret - dataset revision or content digest
    "588_ChatGPT_DFS_woFilter_w2.json": "65cf4726ec467606147187d466311e114d0452502456779eee7c32bb5451ae9d",  # pragma: allowlist secret - dataset revision or content digest
    "608_ChatGPT_DFS_woFilter_w2.json": "2fbc119ebba5452b059c52384459ef1bc8fb4af87cb8d353a07ba1a37eb6b20e",  # pragma: allowlist secret - dataset revision or content digest
    "1073_ChatGPT_DFS_woFilter_w2.json": "359c9bd7a9d53550c056c249a3d1bcbfcb3a161cd870ae4ce12107c8250d7d4b",  # pragma: allowlist secret - dataset revision or content digest
}


def read_exact(file):
    data = (ROOT / file).read_bytes()
    require(digest(data) == HASHES[file], f"input SHA-256 mismatch: {file}")
    return json.loads(data)


def api_name(name):
    return re.sub("[^a-z0-9]+", "_", name.lower()).strip("_")


def verify_tools(q, functions):
    items = q["api_list"]
    names = [f["name"] for f in functions]
    require(
        len(names) == len(set(names)) == len(items) + 1 and names[-1] == "Finish",
        "tool list",
    )
    missing = []
    for api, f in zip(items, functions[:-1]):
        name = api_name(api["api_name"]) + "_for_" + api_name(api["tool_name"])
        require(f["name"] == name, "mismatched function name")
        p = f["parameters"]
        req = {a["name"] for a in api["required_parameters"]}
        opt = {a["name"] for a in api["optional_parameters"]}
        require(set(p["required"]) == req, "unexpected required arguments")
        require(req <= set(p["properties"]) <= (req | opt), "parameter definitions")
        for key in sorted(opt - set(p["properties"])):
            missing.append([name, key])
    expected = (
        [["get_channel_links_for_kick_com_api_kick_api", "channel_name"]]
        if q["query_id"] == 608
        else []
    )
    require(missing == expected, "optional parameter discrepancy")
    return [{"type": "function", "function": f} for f in functions]


def history(messages):
    result = []
    for m in messages:
        if m.get("valid") is False:
            continue
        if m["role"] == "assistant":
            if not m.get("function_call"):
                continue
            f = m["function_call"]
            result.append(("call", f["name"], params(f["arguments"])))
        elif m["role"] == "function":
            result.append(("obs", m["name"], m["content"]))
        else:
            require(m["role"] in ("system", "user"), "unsupported role")
            result.append((m["role"], m["content"]))
    return result


def prepare_item(q, answer):
    qid = q["query_id"]
    a = answer["answer_generation"]
    require(a["query"] == q["query"] and a["valid_data"], "query or trace mismatch")
    tools = verify_tools(q, a["function"])
    allowed = {f["name"]: f["parameters"] for f in a["function"]}
    logs = [history(turn) for turn in a["train_messages"]]
    final = logs[-1]
    require(
        final[0][0] == "system"
        and final[1] == ("user", "\n" + q["query"] + "\nBegin!\n"),
        "prompt",
    )
    require(all(turn == final[: len(turn)] for turn in logs), "inconsistent prefixes")
    frames = []
    for pos in range(2, len(final), 2):
        kind, name, args = final[pos]
        require(kind == "call" and name in allowed, "unknown API")
        p = allowed[name]
        require(
            set(p["required"]) <= set(args) <= set(p["properties"]),
            "invalid trace parameters",
        )
        require(
            all(isinstance(val, str) for val in args.values()), "unexpected arguments"
        )
        frame = {"name": name, "args_sha256": digest(serial(args).encode())}
        if name == "Finish":
            require(
                pos == len(final) - 1 and args == params(a["final_answer"]),
                "terminal event",
            )
            frame["return_type"] = args["return_type"]
            expected = "give_up_and_restart" if qid == 588 else "give_answer"
            require(frame["return_type"] == expected, "terminal mode")
        else:
            kind, observed_name, observed = final[pos + 1]
            require(
                kind == "obs"
                and observed_name == name
                and isinstance(observed, str)
                and observed,
                "missing or mismatched observation",
            )
            frame.update(arguments=args, observation=observed)
        frames.append(frame)
    require(
        len(frames) == (4 if qid == 1073 else 5) and frames[-1]["name"] == "Finish",
        "trace length",
    )
    return {
        "id": qid,
        "tools": tools,
        "frames": frames,
        "messages": [{"role": role, "content": content} for role, content in final[:2]],
    }


def prepare():
    rows = read_exact("G1_instruction.json")
    questions = {row["query_id"]: row for row in rows}
    require(
        len(questions) == len(rows) == 200 and tuple(list(questions)[1:4]) == IDS,
        "split identity",
    )
    return {
        "schema": FORMAT,
        "source": {
            "project": "OpenBMB/ToolBench",
            "split": "G1_instruction, 200 original rows, one-based positions 2-4",
            "ids": list(IDS),
            "files_sha256": HASHES,
            "trace": "ChatGPT_DFS_woFilter_w2, last answer_generation.train_messages path. Exclude invalid search hints, assistant thought text and non-call turns.",
            "api_check": "23/23 API names and required key sets match. Use all archived function declarations without changes. Unused get_channel_links on 608 omits optional channel_name in archived declaration.",
            "caveats": "Retain the archived give-up for 588, duplicate calls, API errors and three already shortened observations for 608. These reference paths are not a correctness oracle.",
        },
        "items": [
            prepare_item(
                questions[qid], read_exact(f"{qid}_ChatGPT_DFS_woFilter_w2.json")
            )
            for qid in IDS
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    args = parser.parse_args()
    input_file = ROOT / "tool_input.json"
    if args.action == "prepare":
        plan = prepare()
        input_file.write_bytes(document(plan))
        print([(q["id"], len(q["tools"]) - 1, len(q["frames"])) for q in plan["items"]])
        print("tool_input.json", digest(input_file.read_bytes()))
    else:
        data = input_file.read_bytes()
        require(digest(data) == PLAN_HASH, "unverified or stale private input")
        from probe import chat

        result = run(json.loads(data), chat)
        (ROOT / "tool_result.json").write_bytes(document(result))
        print(serial(result["summary"]))


PLAN_HASH = "7d207a6ccc8b51b11f9df8e12d91a062839df99ee9d6f97c605ff52cd3525e4b"  # pragma: allowlist secret - dataset revision or content digest

if __name__ == "__main__":
    main()
