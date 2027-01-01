import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from probe import digest, metrics, model, server


def ts():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


server()
for key in sys.argv[1:]:
    assert key in ["react", "tool", "vision", "syfi", "tau"]
    out = Path(key + "-clock.json")
    assert not out.exists() and not any(Path("raw").glob(key + "-*.json"))
    script = {"react": "hotpot", "tau": "tele_run"}.get(key, key)
    cmd = [sys.executable, "-Bu", script + ".py", "run"]
    record = dict(
        model=model,
        key=key,
        cmd=cmd,
        script=digest(Path(script + ".py").read_bytes()),
        start=ts(),
        before=metrics(),
    )
    print("starting", ts(), key, flush=True)
    with open(key + ".log", "xb") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    record.update(end=ts(), code=p.returncode)
    time.sleep(2)
    record.update(after=metrics())
    out.write_text(json.dumps(record, indent=1))
    print(ts(), key, p.returncode, record["before"], record["after"], flush=True)
    p.check_returncode()
