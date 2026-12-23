"""Daily catalog audit. Never print private names, source paths, responses or credentials.

The scan compares all repository heads, not just repositories with a declaration.
For an independent new Python MOD that opts into automatic public registration,
put .github/mod-catalog.json at the repository root or inside its package:

{
  "publish": true, "id": "sample-worker", "title": "Example Worker",
  "implementation": "src/example.py", "entry": "example.run",
  "scope": "other", "host": "Example runtime", "platform": "CPU",
  "version": "0.1.0", "creator": "github-login", "workload": "service_cold_start",
  "summary_zh": "示例任务", "summary_en": "Example task", "bonus": false
}

Implementation is relative to repository root. Use an existing workload key and
shared, hust or other for scope. For a task outside the project guidelines, set
bonus to true and provide a YYYY-MM-DD date. Only supply approved public labels.
This lightweight declaration covers experimental standalone runtime workers.
Other layouts need catalog review. It never opts a MOD into a stable release.
"""

import ast
import base64
import io
import json
import os
import posixpath
import re
import subprocess
import sys
import traceback
import zipfile
import zlib
from pathlib import Path

ORG = "vLLM-HUST"
SOURCE = "llm-workloads-and-benchmarks"
SITE = "vllm-hust-website"
ENGINE = "vllm-hust-engine"
DATA = Path("website-publication/data")
QUERY = """
query($cursor:String){
 organization(login:"vLLM-HUST"){
  repositories(first:80, after:$cursor,orderBy:{field:NAME,direction:ASC}){
   totalCount pageInfo{endCursor hasNextPage}
   nodes{databaseId name isPrivate isArchived defaultBranchRef{
    name target{oid ... on Commit{tree{oid}}}
   }}
  }
 }
}
"""


def gh(path, *args, binary=False):
    out = subprocess.run(
        ["gh", "api", path, *args],
        capture_output=True,
        timeout=75,
        check=False,
    )
    if out.returncode:
        raise RuntimeError("GitHub read failed")
    return out.stdout if binary else json.loads(out.stdout)


def inventory():
    rows = {}
    cursor = []
    while True:
        page = gh("graphql", "-f", "query=" + QUERY, *cursor)["data"]["organization"][
            "repositories"
        ]
        for x in page["nodes"]:
            ref = x["defaultBranchRef"] or {}
            target = ref.get("target", {})
            if ref and not target["tree"]["oid"]:
                raise ValueError("Missing tree access")
            rows[x["name"]] = {
                "repo_id": x["databaseId"],
                "branch": ref.get("name"),
                "revision": target.get("oid"),
                "private": x["isPrivate"],
                "archived": x["isArchived"],
            }
        if not page["pageInfo"]["hasNextPage"]:
            break
        cursor = ["-f", "cursor=" + page["pageInfo"]["endCursor"]]
    meta = gh("orgs/" + ORG)
    private = sum(x["private"] for x in rows.values())
    if (
        len(rows) != page["totalCount"]
        or private != meta["total_private_repos"]
        or len(rows) - private != meta["public_repos"]
    ):
        raise ValueError("Incomplete private scope or concurrent inventory change")
    print(
        f"Inventory: {len(rows)} repositories, {private} private, {sum(bool(r['revision']) for r in rows.values())} readable default trees."
    )
    return rows


def content(name, sha, path):
    if (
        not re.fullmatch(r"[a-zA-Z0-9_./-]+", path)
        or ".." in path
        or path.startswith("/")
    ):
        raise ValueError("Unsafe path")
    data = gh(f"repos/{ORG}/{name}/contents/{path}?ref={sha}")
    if data["type"] != "file" or data["encoding"] != "base64" or data["size"] > 800000:
        raise ValueError("Not a small regular file")
    return base64.b64decode(data["content"])


def source(path):
    # Include nested packages and changed gitlinks even when the parent has no MOD label.
    p = Path(path.lower())
    return (
        p.suffix
        in {
            ".py",
            ".pyx",
            ".rs",
            ".cpp",
            ".cc",
            ".c",
            ".cu",
            ".h",
            ".hpp",
            ".cuh",
            ".so",
            ".go",
            ".js",
            ".ts",
            ".sh",
        }
        or p.name
        in {
            "pyproject.toml",
            "setup.cfg",
            "cargo.toml",
            "cmakelists.txt",
            ".gitmodules",
            "registry.json",
            "mod-catalog.json",
        }
        or ("manifest" in p.name and p.suffix in {".json", ".toml", ".yaml", ".yml"})
    )


def changed_files(name, old, new):
    if not old:
        return None
    delta = gh(f"repos/{ORG}/{name}/compare/{old}...{new}?per_page=1")
    if (
        delta.get("status") != "ahead"
        or len(delta.get("files", [])) >= 300
        or "files" not in delta
    ):
        return None
    return [
        path
        for row in delta["files"]
        for path in (row["filename"], row.get("previous_filename"))
        if path
    ]


def project_files(name, head):
    tree = gh(f"repos/{ORG}/{name}/git/trees/{head}?recursive=1")
    if tree["truncated"]:
        raise ValueError("Review truncated tree")
    return {f["path"] for f in tree["tree"] if f["type"] in ("blob", "commit")}


def check_tasks(catalog):
    cards = {
        r["id"]: r
        for r in catalog["ecosystem"]["components"]
        if r.get("public_surface", True)
    }
    bonus = catalog["bonus/catalog"]
    tasks = next(g["items"] for g in bonus["groups"] if g["id"] == "tasks")
    by_id = {t["id"]: t for t in tasks}
    standalone = {r["id"] for r in bonus["entries"]}
    expected = {k for k, r in cards.items() if r.get("bonus_url")}
    for row in tasks:
        if (
            any(s["kind"] == "showcase" for s in row["sources"])
            and row["id"] not in expected
        ):
            raise ValueError("Showcase missing task registration")
    for k in expected:
        task = by_id.get(k, {})
        linked = any(
            s.get("kind") == "mod" and s.get("key") == k
            for s in task.get("sources", [])
        )
        if (
            cards[k]["bonus_url"] != "./bonus.html#" + k
            or catalog["mod-taxonomy"]["components"][k]["kind"] != "runtime_mod"
            or (
                k not in standalone
                and not (linked and task.get("example", {}).get("id") == k)
            )
        ):
            raise ValueError("Incomplete task MOD")
    internal = [
        key for card in cards.values() for key in card.get("internal_component_ids", [])
    ]
    if len(set(internal)) != len(internal) or set(internal).intersection(
        set(cards) | set(by_id) | standalone
    ):
        raise ValueError("Internal component cannot be a standalone MOD")
    # Candidates can have source code, but must not silently enter the public MOD count.
    for plan in catalog["ecosystem"].get("distribution_plans", {}).values():
        members = plan["implemented"] + plan["planned"]
        candidates = [item["id"] for item in plan["candidates"]]
        if (
            len(set(members + candidates)) != len(members + candidates)
            or set(candidates).intersection(set(cards) | set(internal))
            or any(
                key not in cards
                or key not in catalog["mod-taxonomy"]["components"]
                or key not in catalog["plugin-workload-navigation"]["plugins"]
                or key not in catalog["plugin-workshop-metadata"]["plugins"]
                for key in members
            )
        ):
            raise ValueError("Check distribution MOD stages")
    return len(expected)


def load_catalog():
    return {
        key: json.loads((DATA / (key + ".json")).read_bytes())
        for key in (
            "ecosystem",
            "mod-taxonomy",
            "plugin-workload-navigation",
            "plugin-workshop-metadata",
            "bonus/catalog",
        )
    }


def public_text(value):
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"[\w .,+()（）·，。、：/≥≤+-]{1,140}", value)
        or "://" in value
    ):
        raise ValueError("Use short, plain public labels")
    return value


def implemented(name, head, manifest, paths):
    path = manifest["implementation"]
    if path not in paths or not path.endswith(".py"):
        return False
    symbol = public_text(manifest["entry"]).split(".")[-1]
    module = ast.parse(content(name, head, path))
    for item in module.body:
        if (
            isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and item.name == symbol
        ):
            return any(
                not isinstance(stmt, (ast.Pass, ast.Expr, ast.Raise))
                for stmt in item.body
            )
    return False


def register(catalog, name, row, manifest, paths):
    """Accept only explicitly public metadata tied to a concrete implementation."""
    slug = manifest["id"]
    if (
        not re.fullmatch(r"[a-z][a-z0-9-]{2,55}", slug)
        or manifest["publish"] is not True
    ):
        raise ValueError("Not opted in")
    entry = manifest["implementation"]
    if (
        entry not in paths
        or not source(entry)
        or entry.endswith((".toml", ".json", ".cfg", ".yaml"))
    ):
        raise ValueError("Missing implementation")
    if not re.fullmatch(r"[A-Za-z0-9.-]{1,39}", manifest["creator"]):
        raise ValueError("Missing public creator")
    if (
        manifest["scope"] not in ("shared", "hust", "other")
        or manifest["workload"] not in catalog["plugin-workload-navigation"]["traits"]
    ):
        raise ValueError("Unknown scope or workload")
    if manifest.get("bonus") not in (True, False, None):
        raise ValueError("Invalid task flag")
    fields = {
        k: public_text(manifest[k])
        for k in ("title", "host", "entry", "version", "summary_zh", "summary_en")
    }
    if any(
        slug in card.get("internal_component_ids", [])
        for card in catalog["ecosystem"]["components"]
    ):
        raise ValueError("Internal component requires catalog review")
    if slug in {r["id"] for r in catalog["ecosystem"]["components"]}:
        raise ValueError("ID already registered")
    who = gh("users/" + manifest["creator"])
    login = who["login"]
    person = {"login": login, "name": login}
    repo = ORG + "/" + name
    url = "https://github.com/" + repo
    zh = "实验版本。仅核对源码入口，尚未完成独立设备验收。"
    en = "Experimental. Source entry checked. Independent device validation is pending."
    card = {
        "id": slug,
        "name": fields["title"],
        "name_zh": fields["title"],
        "name_en": fields["title"],
        "catalog_mark": "MOD",
        "artifact_type": "runtime_component",
        "system_role": "runtime_extension",
        "integration_contracts": [fields["host"]],
        "integration_surfaces": [fields["entry"]],
        "execution_planes": ["worker"],
        "deployment_topology": "standalone_process",
        "delivery_model": "source_mod",
        "ownership": "hust_owned_subsystem",
        "repository_relationship": "organization_native",
        "maturity": "experimental",
        "canonical_repository": url,
        "repository_visibility": "private" if row["private"] else "public",
        "public_surface": True,
        "maintainers": [login],
        "maintainer_profiles": [person],
        "advisors": [],
        "summary_zh": fields["summary_zh"],
        "summary_en": fields["summary_en"],
        "public_effect_zh": zh,
        "public_effect_en": en,
        "public_effect_status": "preview",
        "public_effect_url": "./data/ecosystem.json",
        "evidence_level": "source_reviewed",
        "catalog_scope": manifest["scope"],
        "source_observation": {
            "revision": row["revision"],
            "version": fields["version"],
        },
        "compatibility": {
            "status": "experimental",
            "host": fields["host"],
            "versions": [fields["version"]],
            "platforms": [public_text(manifest["platform"])],
            "requirements_zh": zh,
            "requirements_en": en,
        },
    }
    if manifest.get("bonus"):
        card["bonus_url"] = "./bonus.html#" + slug
        example = {
            "id": slug,
            "name": fields["title"],
            "platform": fields["host"],
            "date": manifest["date"],
            "environment": fields["version"],
            "source": {
                "repository": repo,
                "revision": row["revision"],
                "files": [".github/mod-catalog.json"],
                "visibility": card["repository_visibility"],
            },
            "verification": {"zh": zh, "en": en},
            "results": [{"label": fields["title"], "status": {"zh": zh, "en": en}}],
        }
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", example["date"]):
            raise ValueError("Bad date")
        tasks = next(
            g["items"] for g in catalog["bonus/catalog"]["groups"] if g["id"] == "tasks"
        )
        if any(t["id"] == slug for t in tasks):
            raise ValueError("Duplicate task")
        tasks.append(
            {
                "id": slug,
                "name": {"zh": fields["title"], "en": fields["title"]},
                "summary": {"zh": fields["summary_zh"], "en": fields["summary_en"]},
                "sources": [{"kind": "mod", "key": slug}],
                "example": example,
            }
        )
    catalog["ecosystem"]["components"].append(card)
    catalog["mod-taxonomy"]["components"][slug] = {
        "kind": "runtime_mod",
        "capability": "execution_optimization",
        "phases": ["service_startup"],
        "lifecycle": "implemented_restricted",
        "evidence": "no_performance_claim",
    }
    catalog["plugin-workload-navigation"]["plugins"][slug] = [manifest["workload"]]
    catalog["plugin-workshop-metadata"]["plugins"][slug] = {
        "repository": repo,
        "repository_url": url,
        "metrics": {"stars": None, "forks": None, "open_pull_requests": None},
        "advisors": [],
        "maintainers": [
            dict(person, profile_url=who["html_url"], avatar_url=who["avatar_url"])
        ],
        "maintainer_source": "ecosystem.json#component.maintainers",
    }
    return card


def mapped_changes(state, name, registry, paths, cards, head):
    # A registry adapter can point at a different source project from the main package.
    # Route only the touched subtree. The source revision never changes release membership.
    mapping = state.get("routing", {}).get(name, {})
    if name == ENGINE:
        mapping = {}
        for entry in registry["entries"]:
            target = state.get("engine_cards", {}).get(entry["id"])
            manifest = entry.get("manifest")
            if target and manifest:
                directory = posixpath.dirname(posixpath.normpath("mods/" + manifest))
                if directory and not directory.startswith(("/", "..")):
                    mapping[directory + "/"] = target
    selected = {
        target
        for prefix, target in mapping.items()
        if any(
            p.startswith(prefix) and (source(p) or p.endswith("mod.json"))
            for p in paths
        )
    }
    changed = 0
    for card in cards:
        if card["id"] not in selected or not card.get("public_surface"):
            continue
        if card.get("source_observation", {}).get("revision") != head:
            card["source_observation"] = {"revision": head}
            changed += 1
    return changed


def process(state, rows, catalog):
    old = state["repos"]
    pending = state["pending"]
    blocked = set(state["blocked"])
    if set(old) - set(rows):
        raise ValueError("Missing or inaccessible repository")
    history = state["engine"]
    registry = json.loads(
        content(ENGINE, rows[ENGINE]["revision"], "mods/registry.json")
    )
    ids = [entry["id"] for entry in registry["entries"]]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Unexpected engine registry")
    if set(history) != set(ids):
        pending[ENGINE] = "engine-registry"
    elif pending.get(ENGINE) == "engine-registry":
        pending.pop(ENGINE)
    print(
        f"Engine registry: {len(ids)} entries, {len(set(ids) ^ set(history))} changed identifiers."
    )
    cards = catalog["ecosystem"]["components"]
    changed = updated = added = 0
    for name, row in rows.items():
        prev = old.get(name)
        if prev == row and name not in pending:
            continue
        if prev and any(row[k] != prev[k] for k in ("repo_id", "private", "archived")):
            pending[name] = "visibility-or-identity"
            continue
        if row["repo_id"] in blocked or row["archived"] or not row["revision"]:
            old[name] = row.copy()
            continue
        head = row["revision"]
        changed += 1
        matches = [
            x
            for x in cards
            if (x.get("canonical_repository") or "").lower()
            == f"https://github.com/{ORG}/{name}".lower()
        ]
        public = [
            x
            for x in matches
            if x.get("public_surface")
            and x.get("repository_visibility")
            == ("private" if row["private"] else "public")
        ]
        # A reviewed standalone task can be published while this scan is queued.
        # A matching immutable source pin supersedes a generated observation.
        if len(public) == 1 and any(
            record.get("id") == public[0]["id"]
            and record.get("source", {}).get("revision") == head
            and record["source"].get("repository") == f"{ORG}/{name}"
            for record in catalog["bonus/catalog"]["entries"]
        ):
            old[name] = row.copy()
            pending.pop(name, None)
            continue
        paths = changed_files(name, prev and prev["revision"], head)
        if paths is not None and name in (SOURCE, SITE):
            paths = [
                p for p in paths if p.startswith(("mods/", "plugins/", "extensions/"))
            ]
        if paths is not None and not any(
            source(p) or p.startswith(("mods/", "extensions/", "plugins/"))
            for p in paths
        ):
            if name not in pending:
                old[name] = row.copy()
            continue
        # A repository can ship several packages with different release cycles.
        # Update only reviewed subtrees. Mixed or ambiguous changes still require review.
        prefixes = {
            prefix: card["id"]
            for card in public
            for prefix in card.get("source_prefixes", [])
        }
        if paths is not None and prefixes:
            routed = mapped_changes(
                {"routing": {name: prefixes}}, name, registry, paths, public, head
            )
            updated += routed
            if routed and all(
                p.startswith(tuple(prefixes))
                and not p.endswith(
                    ("mod-catalog.json", "pyproject.toml", "registry.json")
                )
                for p in paths
                if source(p)
            ):
                old[name] = row.copy()
                pending.pop(name, None)
                continue
        if paths is not None and (name == ENGINE or name in state.get("routing", {})):
            routed = mapped_changes(state, name, registry, paths, cards, head)
            updated += routed
            if name == ENGINE and pending.get(ENGINE) == "engine-registry":
                continue
            if routed and not any(
                p.endswith(("mod-catalog.json", "pyproject.toml", "registry.json"))
                for p in paths
            ):
                old[name] = row.copy()
                pending.pop(name, None)
                continue
        files = project_files(name, head)
        declarations = sorted(
            f
            for f in files
            if f == ".github/mod-catalog.json"
            or f.endswith("/.github/mod-catalog.json")
        )
        if matches and not public:
            pending[name] = "hidden"
            continue
        if not public and not declarations:
            pending[name] = (
                "unclassified-implementation"
                if any(source(p) for p in files)
                else "no-implementation"
            )
            continue
        unresolved = False
        declared = set()
        for path in declarations:
            try:
                m = json.loads(content(name, head, path))
                if m.get("publish") is not True or not implemented(
                    name, head, m, files
                ):
                    unresolved = True
                    continue
                known = next((item for item in public if item["id"] == m["id"]), None)
                if not known:
                    known = register(catalog, name, row, m, files)
                    public.append(known)
                    added += 1
                if (
                    paths is None
                    or path in paths
                    or any(
                        p.startswith(str(Path(m["implementation"]).parent) + "/")
                        or p == m["implementation"]
                        for p in paths
                    )
                ):
                    known["source_observation"] = {
                        "revision": head,
                        "version": public_text(m["version"]),
                    }
                declared.add(m["id"])
            except (ValueError, KeyError, TypeError, SyntaxError, AttributeError):
                unresolved = True
        undeclared = [c for c in public if c["id"] not in declared]
        if (
            len(public) == 1
            and len(undeclared) == 1
            and name != ENGINE
            and not declarations
        ):
            card = undeclared[0]
            obs = {"revision": head}
            if "pyproject.toml" in files:
                import tomllib

                pkg = tomllib.loads(
                    content(name, head, "pyproject.toml").decode("utf-8-sig")
                ).get("project", {})
                version = pkg.get("version", "")
                if isinstance(version, str) and re.fullmatch(
                    r"[0-9][a-zA-Z0-9.+-]{0,35}", version
                ):
                    obs["version"] = version
            if card.get("source_observation") != obs:
                card["source_observation"] = obs
                updated += 1
            if paths is None or any(
                p.endswith(("pyproject.toml", "registry.json")) or "/manifest" in p
                for p in paths
            ):
                unresolved = True
        elif undeclared:
            unresolved = True
        if unresolved:
            pending[name] = "check-interfaces"
        else:
            pending.pop(name, None)
            old[name] = row.copy()
    print(
        f"Review: {changed} changed or pending, {updated} source records, {added} new cards, {len(pending)} need review."
    )
    print(f"Additional task MODs: {check_tasks(catalog)}.")
    return len(pending)


def crypt(payload, key, mode):
    # Node's authenticated encryption keeps even metadata out of public artifact contents.
    result = subprocess.run(
        ["node", str(Path(__file__).with_name("mod_audit_state.cjs")), mode],
        input=payload,
        check=True,
        capture_output=True,
        env={
            "PATH": os.environ["PATH"],
            "AUDIT_KEY": key,
            "SystemRoot": os.getenv("SystemRoot", ""),
        },
    )
    return result.stdout


def restore():
    seed = json.loads(
        zlib.decompress(base64.b64decode(os.environ.pop("MOD_AUDIT_BOOTSTRAP")))
    )
    key = seed.pop("key")
    base = f"repos/{ORG}/{SOURCE}/actions"
    history = gh(
        base
        + "/workflows/mod-catalog-audit.yml/runs?branch=main&status=success&per_page=10"
    )
    for run in history["workflow_runs"]:
        if run["event"] not in ("schedule", "workflow_dispatch"):
            continue
        records = gh(base + f"/runs/{run['id']}/artifacts")["artifacts"]
        for item in records:
            if item["name"] == "mod-inventory-sealed" and not item["expired"]:
                if item["size_in_bytes"] > 1000000:
                    raise ValueError("Unexpected snapshot size")
                bundle = gh(base + f"/artifacts/{item['id']}/zip", binary=True)
                with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
                    if archive.getinfo("inventory.sealed").file_size > 1000000:
                        raise ValueError("Unexpected state size")
                    state = json.loads(
                        crypt(archive.read("inventory.sealed"), key, "open")
                    )
                print("Resumed last successful Actions snapshot.")
                return key, state
    print("Using the reviewed seed inventory.")
    return key, seed


def main():
    key, state = restore()
    catalog = load_catalog()
    original = {name: json.dumps(obj) for name, obj in catalog.items()}
    pending = process(state, inventory(), catalog)
    for name, obj in catalog.items():
        if json.dumps(obj) != original[name]:
            (DATA / (name + ".json")).write_text(
                json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )
    sealed = crypt(json.dumps(state).encode(), key, "seal")
    Path(os.environ["RUNNER_TEMP"], "inventory.sealed").write_bytes(sealed)
    if pending:
        print(
            "::warning::Unclassified or ambiguous changes remain pending. No automatic deletions or access changes."
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as err:  # noqa: BLE001 - never echo private API payloads
        lines = [
            str(f.lineno)
            for f in traceback.extract_tb(err.__traceback__)
            if f.filename == __file__
        ]
        print("Audit source lines: " + ", ".join(lines))
        print(
            "::error::Catalog scan incomplete; previous snapshot retained. Category: "
            + type(err).__name__
        )
        sys.exit(1)
