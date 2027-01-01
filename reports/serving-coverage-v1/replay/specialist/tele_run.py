import http.server
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

from probe import digest, host, model, send

here = Path.cwd()
root = here
python = root / "tauenv/bin/python"
data = root / "tau/tau2-bench-f8de30c298689cbe0117d76a378e7315a17e5bd8/data"
archive = root / "tau2.zip"
env = dict(
    os.environ,
    TAU2_DATA_DIR=str(data),
    LITELLM_LOCAL_MODEL_COST_MAP="True",
    LITELLM_TELEMETRY="False",
    LANGFUSE_ENABLED="False",
    NO_PROXY="localhost,127.0.0.1",
    no_proxy="localhost,127.0.0.1",
    HF_HUB_OFFLINE="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    TQDM_DISABLE="1",
)
for key in (
    "PYTHONPATH",
    "PYTHONHOME",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AZURE_API_KEY",
    "ALL_PROXY",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
):
    env.pop(key, None)
ids = json.loads(Path("tau_ids.json").read_bytes())


class Local(http.server.BaseHTTPRequestHandler):
    i = 0

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        assert (
            body["model"] == model
            and body["temperature"] == 0
            and not body.get("stream")
        )
        role = self.headers.get("X-Tau-Role")
        assert role in ("user", "agent"), role
        Local.i += 1
        k = "tau-" + role + "-%04d" % Local.i
        try:
            r = send(body, k)
            print(k, r["reason"], r["inputs"], r["outputs"], flush=True)
            if not r["ok"] and r["reason"] != "length":
                raise ValueError(r["error"][:220])
            message = dict(role="assistant", content=r["text"] or None)
            if r["calls"]:
                message["tool_calls"] = r["calls"]
                # Encode no argument bytes as the empty JSON object. Keep tool name,
                # role and all nonempty payloads. The simulator handles invalid tools.
                for call in message["tool_calls"]:
                    fn = call["function"]
                    if fn["arguments"] != "":
                        continue
                    spec = next(
                        (
                            t["function"]
                            for t in body.get("tools", [])
                            if t["function"]["name"] == fn["name"]
                        ),
                        {},
                    )
                    schema = spec.get("parameters", {})
                    kind = (
                        "undeclared"
                        if not spec
                        else "has-fields"
                        if schema.get("properties") or schema.get("required")
                        else "empty-schema"
                    )
                    print("empty-object", k, fn["name"], kind, flush=True)
                    fn["arguments"] = "{}"
            reply = dict(
                id="chatcmpl-" + k,
                object="chat.completion",
                created=int(time.time()),
                model=model,
                usage={
                    x: r["usage"][x]
                    for x in ["completion_tokens", "prompt_tokens", "total_tokens"]
                },
                choices=[dict(index=0, message=message, finish_reason=r["reason"])],
            )
            raw = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except Exception:
            traceback.print_exc()
            self.send_error(500)

    def log_message(self, *a):
        pass


if sys.argv[1] == "score":
    from tau2.run import get_tasks, Results
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

    p = here / "trial/official-results.json"
    data = Results.model_validate_json(p.read_bytes())
    ref = {t.id: t for t in get_tasks("telecom_full")}
    assert len(data.simulations) == len(data.tasks) == len(ids) == 6
    assert (
        set(t.id for t in data.tasks)
        == set(t.task_id for t in data.simulations)
        == set(ids)
    )
    assert all(t == ref[t.id] for t in data.tasks)
    rows = []
    for s in data.simulations:
        sc = evaluate_simulation(
            domain="telecom",
            task=ref[s.task_id],
            simulation=s,
            evaluation_type=EvaluationType.ALL,
            solo_mode=False,
        )
        assert sc.model_dump(mode="json") == s.reward_info.model_dump(mode="json")
        rows.append(
            dict(
                id=s.task_id,
                reason=s.termination_reason.value,
                reward=sc.reward,
                steps=len(s.messages),
            )
        )
    Path("tau_result.json").write_text(
        json.dumps(dict(rows=rows, sha256=digest(p.read_bytes())), indent=1)
    )
elif sys.argv[1] == "run":
    text = Path("telecom.py").read_text()
    for who in ("agent", "user"):
        tag = '"--' + who + '-llm-args",\n        model_args,'
        assert tag in text
        text = text.replace(
            tag,
            tag.split("\n")[0]
            + '\n        json.dumps(dict(json.loads(model_args), extra_headers={"X-Tau-Role":"'
            + who
            + '"})),',
        )
    Path("dual.py").write_text(text)
    with http.server.HTTPServer(("127.0.0.1", 0), Local) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        args = [
            str(python),
            "-Bu",
            "dual.py",
            "--endpoint",
            host + str(server.server_port) + "/v1",
            "--model",
            model,
            "--official-archive",
            str(archive),
            "--data-root",
            str(data),
            "--output",
            "trial",
        ]
        for t in ids:
            args += ["--task-id", t]
        subprocess.run(args, env=env, check=True)
        server.shutdown()
    subprocess.run([str(python), "-Bu", "tele_run.py", "score"], env=env, check=True)
