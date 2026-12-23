"""Read-only two-tree inventory for offline trials. Do not import the engine."""

import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath

from .bio_acquire import require
from .bio_catalog import digest

MANIFEST = "platform/vllm_hust/model_manifest.py"
MATRIX = "docs/benchmark/regression_matrix.json"


def local(name):
    require(
        isinstance(name, str)
        and name
        and name != "."
        and "\\" not in name
        and not PurePosixPath(name).is_absolute()
        and ".." not in PurePosixPath(name).parts
        and str(PurePosixPath(name)) == name
        and not any(ord(c) < 32 for c in name),
        f"Unsafe relative path: {name}",
    )
    return name


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def blob(repo, revision, name):
    return git(repo, "cat-file", "blob", f"{revision}:{local(name)}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def changes(repo, base, head):
    for revision in (base, head):
        require(
            re.fullmatch("[a-f0-9]{40}", revision)
            and git(repo, "rev-parse", "--verify", revision + "^{commit}")
            .decode()
            .strip()
            == revision,
            "Pin each Scientist commit by full SHA",
        )
    raw = git(
        repo,
        "diff",
        "--name-status",
        "-z",
        "--find-renames",
        "--no-ext-diff",
        "--no-textconv",
        base,
        head,
        "--",
    )
    parts = iter(raw.decode().split("\0")[:-1])
    output = {}
    for tag in parts:
        op = tag[0]
        require(op in "AMDR", f"Unsupported file change: {tag}")
        before = local(next(parts))
        after = local(next(parts)) if op == "R" else before
        require(after not in output, "Ambiguous rename")
        output[after] = {
            "op": op,
            "old": before if op == "R" else None,
            "A": None if op == "A" else sha(blob(repo, base, before)),
            "B": None if op == "D" else sha(blob(repo, head, after)),
        }
    require(output, "Empty change")
    return output


def category(name):
    if name.startswith(("docs/benchmark/", "experiments/benchmark/", "tests/parity/")):
        return "evaluator"
    if name.startswith("docs/"):
        return "documentation"
    if name.startswith("tests/") or "/tests/" in name:
        return "test"
    if name.startswith("tools/") or name.endswith((".cpp", ".cc", ".cu", ".so", ".sh")):
        return "build"
    if name.endswith((".toml", ".json", ".yaml", ".yml", ".ini")):
        return "configuration"
    if name.endswith(".py") and name.startswith(
        ("runtime/", "architectures/", "frameworks/", "platform/", "common/")
    ):
        return "runtime"
    return "unknown"


def installation(repo, revision):
    """Parse the checked-in mapping as literals. Never execute a candidate manifest."""
    if not git(repo, "ls-tree", revision, "--", MANIFEST):
        return []
    tree = ast.parse(blob(repo, revision, MANIFEST))
    assignments = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "INSTALL_TARGETS" for t in n.targets
        )
    ]
    require(len(assignments) == 1, "Unsupported install manifest")
    return [(local(a), local(b)) for a, b in ast.literal_eval(assignments[0].value)]


def destination(name, targets):
    if category(name) in {"test", "documentation"}:
        return None
    if name == "platform/vllm_hust/hyena_pooling.py":
        return "plugin/vllm_ascend/worker/bio_hyena_pooling.py"
    if name.endswith(".py"):
        matches = [
            dest + name[len(src) :]
            for src, dest in targets
            if name == src or name.startswith(src + "/")
        ]
        require(len(matches) <= 1, "Ambiguous install mapping")
        if matches:
            return "core/" + matches[0]
    return "scientist/" + name


def inventory(repo, spec):
    base, head = spec["base"], spec["head"]
    actual = changes(repo, base, head)
    declared = spec["changes"]
    require(
        set(actual) == set(declared),
        f"Undeclared or stale changes: {sorted(set(actual) ^ set(declared))}",
    )
    maps = {"A": installation(repo, base), "B": installation(repo, head)}
    for name, item in actual.items():
        rule = declared[name]
        old = item["old"] or name
        kind = category(name)
        require(
            rule["kind"] == kind and rule["reason"].strip(),
            f"Wrong classification or missing reason: {name}",
        )
        require(rule.get("old") == item["old"], "Undeclared rename")
        require(
            kind not in {"unknown", "evaluator"}
            and category(old) == kind
            and MANIFEST not in (name, old),
            f"Unresolved scope or evaluator change requires separate review: {name}",
        )
        scopes = rule["affects"]
        require(
            isinstance(scopes, list) and len(set(scopes)) == len(scopes),
            "Invalid dependency list",
        )
        if kind in {"test", "documentation"}:
            require(not scopes, "Test and documentation changes are not measured")
        else:
            require(scopes, f"Unexplained impact: {name}")
        if "runtime/admission.py" in (name, old):
            require(scopes == ["*"], "Shared admission requires full coverage")
        item.update(
            rule=rule,
            targets={
                "A": destination(old, maps["A"]),
                "B": destination(name, maps["B"]),
            },
        )
    return actual


def verify_files(impact, roots):
    """Check declared source and installed files including additions and removals."""
    checked = []
    for arm in ("A", "B"):
        root = Path(roots[arm]).resolve(strict=True)
        require((root / "scientist").is_dir(), "Missing Scientist tree")
        for name, record in impact.items():
            source = (record["old"] or name) if arm == "A" else name
            paths = {"scientist/" + source}
            target = record["targets"][arm]
            if target:
                paths.add(target)
            absent = set()
            if record["old"]:
                absent.add("scientist/" + (name if arm == "A" else record["old"]))
                opposite = record["targets"]["B" if arm == "A" else "A"]
                if opposite and opposite != target:
                    absent.add(opposite)
            for rel in sorted(paths | absent):
                path = root / local(rel)
                require(
                    path.resolve().is_relative_to(root) and not path.is_symlink(),
                    "Untrusted installed path",
                )
                expected = None if rel in absent else record[arm]
                if expected is None:
                    require(not path.exists(), f"Stale installation: {arm}/{rel}")
                else:
                    require(
                        path.is_file() and digest(path) == expected,
                        f"Installation mismatch: {arm}/{rel}",
                    )
                checked.append({"arm": arm, "path": rel, "sha256": expected})
    return checked


def groups(repo, base, head):
    def shared(key):
        src = blob(repo, base, key)
        require(blob(repo, head, key) == src, f"Changed benchmark input: {key}")
        return src

    matrix = json.loads(shared(MATRIX))
    result = {}
    for group, (reg, suite, data) in matrix["device"]["groups"].items():
        local(group)
        require(
            "/" not in group and Path(reg).name == reg and Path(suite).name == suite,
            "Invalid catalog path",
        )
        parent = shared("docs/benchmark/" + local(suite))
        registry = shared("docs/benchmark/" + local(reg))
        result[group] = {
            "parent_sha256": sha(parent),
            "registry_sha256": sha(registry),
            "data": local(data),
            "suite": json.loads(parent),
        }
    return result
