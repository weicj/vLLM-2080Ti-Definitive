#!/usr/bin/env python3
"""Runtime image fingerprinting and compatible local image discovery.

The Docker runtime image only depends on the build context under
``docker/sm75`` and ``tools/flashqla_sm75_patches`` (plus the base image and
upstream version).  Repository/launcher/console/docs changes bump ``VERSION``
without changing the runtime, so an exact image-tag check would force
unnecessary rebuilds.  Images built by ``build.sh`` carry a
``io.github.weicj.vllm.runtime-fingerprint`` label; when the current tag is
missing, Launcher and the Console can reuse an existing local image with the
same runtime fingerprint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Mapping

RUNTIME_FINGERPRINT_LABEL = "io.github.weicj.vllm.runtime-fingerprint"
UPSTREAM_VERSION_LABEL = "io.github.weicj.vllm.upstream-version"
IMAGE_VERSION_LABEL = "org.opencontainers.image.version"
IMAGE_TITLE_LABEL = "org.opencontainers.image.title"
LEGACY_MAP_RELATIVE = Path("tools/runtime_image_legacy.json")
RUNTIME_DIRS = ("docker/sm75", "tools/flashqla_sm75_patches")
IGNORED_SUFFIXES = (".pyc",)
IGNORED_NAMES = {"README.md", "README.zh-CN.md"}


def _read_project_meta(root: Path) -> dict[str, str]:
    meta: dict[str, str] = {}
    release_file = root / "PROJECT_RELEASE.env"
    if not release_file.is_file():
        return meta
    try:
        text = release_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return meta
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        meta[key] = value
    return meta


def _normalize_family(family: str) -> str:
    name = (family or "default").strip().lower()
    return "nemochonk" if name in {"nemochonk", "nemo"} else "default"


def _build_identity(
    root: Path,
    family: str,
    *,
    docker_base: str | None = None,
    upstream_version: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    environment = os.environ if env is None else env
    meta = _read_project_meta(root)
    if _normalize_family(family) == "nemochonk":
        base = (
            docker_base
            or environment.get("VLLM_NEMO_DOCKER_BASE_IMAGE", "").strip()
            or meta.get("NEMO_DOCKER_BASE_IMAGE", "").strip()
        )
        upstream = (
            upstream_version
            or environment.get("VLLM_NEMO_DOCKER_VLLM_VERSION", "").strip()
            or meta.get("NEMO_DOCKER_VLLM_VERSION", "").strip()
        )
    else:
        base = (
            docker_base
            or environment.get("VLLM_DOCKER_BASE_IMAGE", "").strip()
            or meta.get("DOCKER_BASE_IMAGE", "").strip()
        )
        upstream = (
            upstream_version
            or environment.get("VLLM_DOCKER_VLLM_VERSION", "").strip()
            or meta.get("DOCKER_VLLM_VERSION", "").strip()
        )
    # A registry mirror only rewrites the repository part of the base
    # reference; keep the immutable digest so mirror and direct builds agree.
    if "@" in base:
        base = base.split("@", 1)[1]
    return base, upstream


def _runtime_files(root: Path, family: str) -> list[tuple[str, Path]]:
    normalized = _normalize_family(family)
    excluded_dockerfiles = (
        {"docker/sm75/Dockerfile.nemo"}
        if normalized == "default"
        else {"docker/sm75/Dockerfile"}
    )
    files: list[tuple[str, Path]] = []
    for directory in RUNTIME_DIRS:
        base = root / directory
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if rel in excluded_dockerfiles:
                continue
            if "__pycache__" in path.parts:
                continue
            if path.name in IGNORED_NAMES or path.name.endswith(IGNORED_SUFFIXES):
                continue
            files.append((rel, path))
    license_path = root / "LICENSE"
    if license_path.is_file():
        files.append(("LICENSE", license_path))
    files.sort(key=lambda item: item[0])
    return files


def runtime_fingerprint(
    root: Path | str,
    *,
    family: str = "default",
    docker_base: str | None = None,
    upstream_version: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    root_path = Path(root).resolve()
    normalized = _normalize_family(family)
    base, upstream = _build_identity(
        root_path,
        normalized,
        docker_base=docker_base,
        upstream_version=upstream_version,
        env=env,
    )
    digest = hashlib.sha256()
    digest.update(f"family={normalized}\nbase={base}\nupstream={upstream}\n".encode())
    for rel, path in _runtime_files(root_path, normalized):
        try:
            if rel in {"docker/sm75/Dockerfile", "docker/sm75/Dockerfile.nemo"}:
                # The label that records this fingerprint is metadata only;
                # normalize it out so legacy images built before the label
                # existed match the same normalized build recipe.
                text = path.read_text(encoding="utf-8", errors="replace")
                text = re.sub(
                    r"\\\n\s*io\.github\.weicj\.vllm\.runtime-fingerprint="
                    r"\"\$\{RUNTIME_FINGERPRINT\}\"",
                    "",
                    text,
                )
                text = re.sub(
                    r"^ARG RUNTIME_FINGERPRINT=.*\n", "", text, flags=re.MULTILINE
                )
                text = "\n".join(
                    line.rstrip() for line in text.splitlines()
                ) + ("\n" if text.endswith("\n") else "")
                data = text.encode("utf-8")
            else:
                data = path.read_bytes()
        except OSError:
            continue
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def _load_legacy_map(root: Path) -> dict[str, str]:
    path = root / LEGACY_MAP_RELATIVE
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): str(v) for k, v in data.items() if isinstance(v, str)}


def _tag_version_key(tag: str) -> tuple[tuple[int, object], ...]:
    parts: list[tuple[int, object]] = []
    for piece in re.split(r"(\d+)", tag):
        if piece.isdigit():
            parts.append((1, int(piece)))
        elif piece:
            parts.append((0, piece))
    return tuple(parts)


def _list_candidate_tags(docker: str, family: str, timeout: float = 5.0) -> list[str]:
    try:
        result = subprocess.run(
            [docker, "image", "ls", "--format", "{{.Repository}}\t{{.Tag}}"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    tags: list[str] = []
    for line in (result.stdout or "").splitlines():
        if "\t" not in line:
            continue
        repo, tag = line.split("\t", 1)
        repo = repo.strip()
        tag = tag.strip()
        if repo != "vllm-2080ti" or not tag or tag == "<none>":
            continue
        is_nemo = "-nemo-" in tag
        if _normalize_family(family) == "nemochonk":
            if not is_nemo:
                continue
        elif is_nemo:
            continue
        tags.append(f"{repo}:{tag}")
    return sorted(set(tags), key=_tag_version_key, reverse=True)


def _inspect_labels(docker: str, image: str, timeout: float = 5.0) -> dict[str, str]:
    try:
        result = subprocess.run(
            [docker, "image", "inspect", "--format", "{{json .Config.Labels}}", image],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if result.returncode != 0:
        return {}
    try:
        labels = json.loads((result.stdout or "").strip())
    except ValueError:
        return {}
    if not isinstance(labels, dict):
        return {}
    return {str(k): str(v) for k, v in labels.items() if v is not None}


def find_compatible_image(
    root: Path | str,
    *,
    family: str = "default",
    docker: str = "docker",
    env: Mapping[str, str] | None = None,
    expected_tag: str | None = None,
) -> str | None:
    root_path = Path(root).resolve()
    normalized = _normalize_family(family)
    fingerprint = runtime_fingerprint(root_path, family=normalized, env=env)
    legacy = _load_legacy_map(root_path)
    matches: list[str] = []
    for image in _list_candidate_tags(docker, normalized):
        if expected_tag and image == expected_tag:
            continue
        labels = _inspect_labels(docker, image)
        if labels.get(RUNTIME_FINGERPRINT_LABEL) == fingerprint:
            matches.append(image)
            continue
        if labels.get(RUNTIME_FINGERPRINT_LABEL):
            continue
        version = labels.get(IMAGE_VERSION_LABEL, "").strip()
        if version and legacy.get(f"{normalized}:{version}") == fingerprint:
            matches.append(image)
    if not matches:
        return None
    matches.sort(key=_tag_version_key, reverse=True)
    return matches[0]


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fp = sub.add_parser("fingerprint")
    fp.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    fp.add_argument("--family", default="default")
    fp.add_argument("--docker-base", default="")
    fp.add_argument("--upstream-version", default="")
    resolve = sub.add_parser("resolve")
    resolve.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    resolve.add_argument("--family", default="default")
    resolve.add_argument("--docker", default=os.environ.get("VLLM_DOCKER_COMMAND", "docker"))
    resolve.add_argument("--image", default="")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    if args.command == "fingerprint":
        print(
            runtime_fingerprint(
                root,
                family=args.family,
                docker_base=args.docker_base or None,
                upstream_version=args.upstream_version or None,
            )
        )
        return 0
    image = find_compatible_image(
        root,
        family=args.family,
        docker=args.docker,
        expected_tag=args.image or None,
    )
    if image:
        print(image)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
