"""Compare complete nnopbase_utest suites, retaining no GTest diagnostics."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree


def digest(b):
    return hashlib.sha256(b).hexdigest()


def snapshot(path):
    raw = path.read_bytes()
    rows = {}
    for item in ElementTree.fromstring(raw).iter("testcase"):
        if item.get("status") != "run" or item.get("result") not in {
            "completed",
            "skipped",
        }:
            raise ValueError("Unexpected test state")
        key = [item.attrib["classname"], item.attrib["name"]]
        ident = digest(json.dumps(key, separators=(",", ":")).encode())
        if ident in rows:
            raise ValueError("Duplicate test case")
        state = "pass"
        if item.get("result") == "skipped":
            state = "skip"
        if item.find("failure") is not None or item.find("error") is not None:
            state = "fail"
        rows[ident] = state
    if not rows:
        raise ValueError("Empty suite")
    return {"xml_sha256": digest(raw), "cases": dict(sorted(rows.items()))}


def compare(old, new):
    return {
        "old": dict(Counter(old.values())),
        "new": dict(Counter(new.values())),
        "missing": sorted(old.keys() - new.keys()),
        "changed": sorted(k for k in old.keys() & new.keys() if old[k] != new[k]),
        "added": dict(Counter(new[k] for k in new.keys() - old.keys())),
        "unchanged": sum(new.get(k) == v for k, v in old.items()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--xml",
        nargs=2,
        type=Path,
        metavar=("OLD", "NEW"),
        help="compare a fresh pair of XML reports",
    )
    a = p.parse_args()
    if a.xml:
        data = dict(zip(("old", "new"), map(snapshot, a.xml), strict=True))
    else:
        data = json.loads(Path(__file__).with_name("host_tests.json").read_bytes())
    result = compare(data["old"]["cases"], data["new"]["cases"])
    print(json.dumps(result, indent=2))
    if not a.xml and result != data["comparison"]:
        raise SystemExit("Stored comparison differs")
    if result["changed"] or result["missing"] or result["added"] != {"pass": 7}:
        raise SystemExit("Expected seven added passes and unchanged earlier statuses")


if __name__ == "__main__":
    main()
