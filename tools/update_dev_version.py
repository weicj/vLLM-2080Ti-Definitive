"""Derive the development version from the stable line and Git history."""

import argparse
import os
import re
import subprocess
from pathlib import Path

RELEASE = r"([0-9]+\.[0-9]+)\.([0-9]+)(?:-post[0-9]+)?"
DEV_LINK = re.compile(
    r"(?:Dev: |开发版：)?\[(?:Dev|开发版|v[0-9]+\.[0-9]+\.[0-9]+-dev[0-9]+)\]"
    r"(?=\(https://github\.com/weicj/vLLM-2080Ti-Definitive/tree/dev\))"
)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def expected_version(main_ref: str, dev_ref: str) -> tuple[str, int]:
    stable = git("show", f"{main_ref}:VERSION")
    match = re.fullmatch(RELEASE, stable)
    if not match:
        raise SystemExit(f"Invalid stable VERSION on {main_ref}: {stable!r}")
    distance = int(git("rev-list", "--count", f"{main_ref}..{dev_ref}"))
    return f"{match[1]}.{int(match[2]) + 1}-dev", distance


def prepare() -> None:
    if git("rev-parse", "--is-shallow-repository") != "false":
        raise SystemExit("Version calculation needs full history.")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("Use a clean checkout of dev.")

    prefix, distance = expected_version("origin/main", "HEAD")
    version_file = Path("VERSION")
    if version_file.is_symlink():
        raise SystemExit("Unexpected symlink at VERSION")
    current = version_file.read_text(encoding="utf-8").strip()
    pages = {}
    aligned = current == f"{prefix}{distance}"
    for name, label in (("README.md", "Dev: "), ("README.zh-CN.md", "开发版：")):
        path = Path(name)
        if path.is_symlink():
            raise SystemExit(f"Unexpected symlink at {name}")
        text = path.read_text(encoding="utf-8")
        labels = DEV_LINK.findall(text)
        if len(labels) != 1:
            raise SystemExit(f"Expected exactly one dev branch link in {name}")
        pages[path] = (text, label)
        aligned = aligned and labels[0] == f"{label}[v{current}]"

    if aligned:
        print(f"Already current at {current}")
        return

    # The new commit itself will be reachable from dev only.
    target = f"{prefix}{distance + 1}"
    version_file.write_text(target + "\n", encoding="utf-8")
    for path, (text, label) in pages.items():
        path.write_text(DEV_LINK.sub(f"{label}[v{target}]", text), encoding="utf-8")
    print(f"Prepared {target} from {distance} commits ahead of main")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only verify VERSION")
    args = parser.parse_args()
    if args.check:
        prefix, distance = expected_version(
            os.environ.get("MAIN_REF") or "origin/main",
            os.environ.get("DEV_REF") or "HEAD",
        )
        current = Path(os.environ.get("VERSION_FILE") or "VERSION").read_text().strip()
        expected = f"{prefix}{distance}"
        if current != expected:
            raise SystemExit(f"Development VERSION is {current}, expected {expected}")
        print(f"Verified {current} ({distance} commits ahead of main)")
    else:
        prepare()


if __name__ == "__main__":
    main()
