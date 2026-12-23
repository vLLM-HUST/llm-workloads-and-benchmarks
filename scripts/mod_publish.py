"""Submit only allowlisted website data. Verify both merge and the deployed public view."""

import json
import os
import subprocess
import sys
import time
import urllib.request

from mod_audit import DATA, ORG, SITE, SOURCE, gh, load_catalog

REPO = f"{ORG}/{SOURCE}"
WEB = f"{ORG}/{SITE}"
ROOT = "https://vllm-hust.sage.org.ai/"
ALLOWED = {
    "website-publication/data/" + name + ".json"
    for name in (
        "ecosystem",
        "mod-taxonomy",
        "plugin-workload-navigation",
        "plugin-workshop-metadata",
        "bonus/catalog",
    )
} | {
    "docs/data-entrypoints.json",
    "docs/data-index.json",
    "website-publication/data/benchmark-evidence-links.json",
}


def run(*args):
    return subprocess.run(
        args, capture_output=True, check=True, timeout=150, text=True
    ).stdout.strip()


def ready(checks):
    latest = {}
    for x in checks["check_runs"]:
        if x["app"]["slug"] == "github-actions" and x["id"] > latest.get(
            x["name"], {}
        ).get("id", -1):
            latest[x["name"]] = x
    if checks["total_count"] > 100 or any(
        x["conclusion"] not in (None, "success", "skipped") for x in latest.values()
    ):
        raise ValueError("Checks failed")
    return {"tests", "lint"} <= set(latest) and all(
        x["conclusion"] == "success"
        or (x["conclusion"] == "skipped" and k not in ("tests", "lint"))
        for k, x in latest.items()
    )


def wait_ci(head):
    for _ in range(55):
        if ready(gh(f"repos/{REPO}/commits/{head}/check-runs?per_page=100")):
            return
        time.sleep(25)
    raise TimeoutError("Source checks")


def public(path):
    with urllib.request.urlopen(ROOT + path, timeout=30) as response:
        return json.load(response)


def verify_live(expected):
    if not expected:
        return True
    cards = {x["id"]: x for x in public("data/ecosystem.json")["components"]}
    return all(
        cards.get(k, {}).get("source_observation") == v for k, v in expected.items()
    )


def publish():
    current = load_catalog()["ecosystem"]["components"]
    prior = json.loads(
        run("git", "show", "HEAD:" + (DATA / "ecosystem.json").as_posix())
    )["components"]
    baseline = {r["id"]: r.get("source_observation") for r in prior}
    expected = {
        x["id"]: x["source_observation"]
        for x in current
        if x.get("source_observation")
        and x["source_observation"] != baseline.get(x["id"])
    }
    # Retry website handoff even if the previous run merged data before a deployment error.
    previous = {
        x["id"]: x["source_observation"]
        for x in current
        if x.get("public_surface") and x.get("source_observation")
    }
    staged = set(run("git", "diff", "--cached", "--name-only").splitlines())
    if staged and (not staged <= ALLOWED or not expected):
        raise ValueError("Unreviewed output")
    if run("git", "diff", "--name-only"):
        raise ValueError("Unexpected unstaged output")
    head = run("git", "rev-parse", "HEAD")
    if staged:
        if gh(f"repos/{REPO}/commits/main")["sha"] != head:
            raise ValueError("Concurrent upstream update")
        branch = (
            "automation/mod-catalog-"
            + os.environ["GITHUB_RUN_ID"]
            + "-"
            + os.environ["GITHUB_RUN_ATTEMPT"]
        )
        run("git", "switch", "-c", branch)
        run(
            "git",
            "-c",
            "user.name=github-actions[bot]",
            "-c",
            "user.email=41898282+github-actions[bot]@users.noreply.github.com",
            "commit",
            "-m",
            "data: sync reviewed MOD entry points and observed source revisions",
        )
        candidate = run("git", "rev-parse", "HEAD")
        run("gh", "auth", "setup-git", "--hostname", "github.com")
        run("git", "push", "origin", "HEAD:refs/heads/" + branch)
        pr = run(
            "gh",
            "pr",
            "create",
            "--repo",
            REPO,
            "--base",
            "main",
            "--head",
            branch,
            "--title",
            "data: synchronize MOD catalog observations",
            "--body",
            "Daily inventory. Existing results remain scoped to the measured revision. New catalog entries are experimental.",
        )
        print("Catalog PR", pr.split("/")[-1])
        time.sleep(20)
        wait_ci(candidate)
        details = json.loads(
            run(
                "gh",
                "pr",
                "view",
                pr,
                "--json",
                "headRefOid,mergeStateStatus,baseRefName",
            )
        )
        if (
            details["headRefOid"] != candidate
            or details["baseRefName"] != "main"
            or details["mergeStateStatus"] != "CLEAN"
            or gh(f"repos/{REPO}/commits/main")["sha"] != head
        ):
            raise ValueError("Merge is not clean")
        run("gh", "pr", "merge", pr, "--squash", "--match-head-commit", candidate)
        head = json.loads(run("gh", "pr", "view", pr, "--json", "mergeCommit"))[
            "mergeCommit"
        ]["oid"]
    if not staged and verify_live(previous):
        print("No publication required.")
        return
    if staged:
        wait_ci(head)
    print("Requesting existing website publication workflow.")
    run(
        "gh",
        "workflow",
        "run",
        "sync-benchmark-publication.yml",
        "--repo",
        WEB,
        "--ref",
        "main",
    )
    for _ in range(85):
        time.sleep(30)
        try:
            if verify_live(previous):
                print("Website observations verified.")
                return
        except (OSError, ValueError):
            continue
    raise TimeoutError("Publication was not confirmed")


if __name__ == "__main__":
    try:
        publish()
    except Exception as error:  # noqa: BLE001
        print(
            "::error::Publication not confirmed; retaining previous scan. Category: "
            + type(error).__name__
        )
        sys.exit(1)
