"""Preview or prune inactive topic branches fully reachable from dev."""

import argparse
import html
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

REPO = "weicj/vLLM-2080Ti-Definitive"
TOPICS = (
    "feat/", "feature/", "fix/", "perf/", "profiles/", "chore/",
    "docs/", "test/", "ci/", "refactor/", "hotfix/",
)
BUFFER = timedelta(days=1)


def api(path, *args):
    return subprocess.check_output(
        ["gh", "api", f"repos/{REPO}/{path}".rstrip("/"), *args], text=True
    )


def pages(path):
    rows = api(path, "--paginate", "--jq", ".[] | @json")
    return [json.loads(line) for line in rows.splitlines() if line.strip()]


def open_branches():
    names = set()
    for pr in pages("pulls?state=open&per_page=100"):
        names.add(pr["base"]["ref"])
        head = pr["head"]
        if not head["repo"] or head["repo"]["full_name"] == REPO:
            names.add(head["ref"])
    return names


def branch(name):
    return json.loads(api("branches/" + quote(name, safe="")))


def activity_reason(name, sha, now):
    # Commit dates can predate branch creation or a force push by months.
    ref = "refs/heads/" + name
    rows = json.loads(api(
        f"activity?ref={quote(ref, safe='')}&direction=desc&per_page=1"
    ))
    if not rows or rows[0]["ref"] != ref or rows[0]["after"] != sha:
        return "unverified activity"
    last = datetime.fromisoformat(rows[0]["timestamp"].replace("Z", "+00:00"))
    if now - last < BUFFER:
        return "activity within 24h"
    return None


def keep_reason(item, dev, reserved, active, now):
    name = item["name"]
    sha = item["commit"]["sha"]
    if item["protected"] or name in reserved or not name.startswith(TOPICS):
        return "reserved"
    if name in active:
        return "open PR"
    recent = activity_reason(name, sha, now)
    if recent:
        return recent
    if sha != dev:
        diff = json.loads(api(f"compare/{dev}...{sha}?per_page=1"))
        if diff["ahead_by"] != 0 or diff["merge_base_commit"]["sha"] != sha:
            return "unique commits"
    return None


def remove_if_unchanged(name, sha, dev):
    # An immutable pair of SHAs keeps the preceding ancestry check valid.
    current = branch(name)
    if (
        current["name"] != name
        or current["protected"]
        or current["commit"]["sha"] != sha
    ):
        return "changed or protected"
    if activity_reason(name, sha, datetime.now(timezone.utc)):
        return "new or unverified activity"
    if name in open_branches():
        return "open PR"
    if branch("dev")["commit"]["sha"] != dev:
        return "dev moved"
    ref = "refs/heads/" + name
    # Git atomically rejects deletion if the tip moved since inspection.
    subprocess.run(
        ["git", "push", f"--force-with-lease={ref}:{sha}", "origin", f":{ref}"],
        check=True,
    )
    return "deleted"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    apply = parser.parse_args().apply
    if apply and (
        os.getenv("GITHUB_REPOSITORY") != REPO
        or os.getenv("GITHUB_REF") != "refs/heads/main"
    ):
        raise SystemExit("Deletion is restricted to the main workflow.")

    if apply and subprocess.check_output(
        ["git", "remote", "get-url", "--push", "origin"], text=True
    ).strip().removesuffix(".git") != f"https://github.com/{REPO}":
        raise SystemExit("Unexpected push destination.")

    default = json.loads(api(""))["default_branch"]
    reserved = {"main", "dev", default, *os.getenv("BRANCH_CLEANUP_KEEP", "").split()}
    dev = branch("dev")["commit"]["sha"]
    active = open_branches()
    now = datetime.now(timezone.utc)
    results = []
    for item in pages("branches?per_page=100"):
        reason = keep_reason(item, dev, reserved, active, now)
        results.append((item["name"], item["commit"]["sha"], reason))

    # Complete the whole scan before attempting any deletion.
    report = [f"Compared {len(results)} branches against dev {dev}"]
    for name, sha, reason in results:
        if not reason and apply:
            print(f"Rechecking {name} {sha}", flush=True)
            reason = remove_if_unchanged(name, sha, dev)
        line = f"{reason or 'would delete':24} {name} {sha}"
        report.append(line)
        print(line, flush=True)
    print(report[0])
    if os.getenv("GITHUB_STEP_SUMMARY"):
        Path(os.environ["GITHUB_STEP_SUMMARY"]).write_text(
            "<pre>" + html.escape("\n".join(report)) + "</pre>\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
