#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Content fingerprint for checkpoints used with persistent KV caches.

The full digest hashes every checkpoint byte.  For large model directories that
can dominate a restart, an optional metadata cache stores the digest together
with the stat identity of every checkpoint file.  A cached digest is reused
only when the resolved roots, the complete file list, and every file's
(device, inode, size, mtime, ctime) identity still match exactly.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path


_CACHE_VERSION = 1
_CACHE_ALGORITHM = "sha256-v1"
_HEX_DIGEST = re.compile(r"^[0-9a-f]{64}$")


def _stat_identity(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def _checkpoint_files(root: Path, role: str) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if path.is_symlink() and path.is_dir():
            raise ValueError(f"directory symlink in {role} checkpoint: {path}")
        if path.is_symlink() and not path.exists():
            raise ValueError(f"broken symlink in {role} checkpoint: {path}")
        if path.is_file():
            files.append(path)
    if not files:
        raise ValueError(f"{role} checkpoint has no files: {root}")
    return sorted(files)


def _resolve_checkpoint_roots(
    model_dir: str, draft_dir: str = ""
) -> list[tuple[str, Path]]:
    roots = []
    for role, directory in (("target", model_dir), ("draft", draft_dir)):
        if not directory:
            continue
        root = Path(directory).resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f"{role} checkpoint is not a directory: {directory}")
        roots.append((role, root))
    return roots


def _cache_key(roots: list[tuple[str, Path]]) -> str:
    key = hashlib.sha256()
    key.update(f"checkpoint-fingerprint-cache-v{_CACHE_VERSION}\0".encode())
    for role, root in roots:
        key.update(role.encode() + b"\0")
        key.update(str(root).encode("utf-8", "surrogateescape"))
        key.update(b"\0")
    return key.hexdigest()


def _cache_entry_digest(payload: dict) -> str:
    body = {key: value for key, value in payload.items() if key != "entry_digest"}
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cached_fingerprint(cache_dir: Path, roots: list[tuple[str, Path]]) -> str | None:
    key = _cache_key(roots)
    cache_path = cache_dir / f"{key}.json"
    try:
        if cache_path.is_symlink() or not cache_path.is_file():
            return None
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("version") != _CACHE_VERSION
        or payload.get("algorithm") != _CACHE_ALGORITHM
        or payload.get("cache_key") != key
        or payload.get("entry_digest") != _cache_entry_digest(payload)
    ):
        return None
    fingerprint = payload.get("fingerprint")
    if not isinstance(fingerprint, str) or not _HEX_DIGEST.fullmatch(fingerprint):
        return None
    role_entries = payload.get("roles")
    if not isinstance(role_entries, list) or len(role_entries) != len(roots):
        return None

    live_snapshots = []
    try:
        for (role, root), entry in zip(roots, role_entries):
            if (
                not isinstance(entry, dict)
                or entry.get("role") != role
                or entry.get("root") != str(root)
            ):
                return None
            cached_files = entry.get("files")
            if not isinstance(cached_files, list):
                return None
            files = _checkpoint_files(root, role)
            if len(files) != len(cached_files):
                return None
            live_stats = {}
            for path, cached in zip(files, cached_files):
                if not isinstance(cached, dict):
                    return None
                if cached.get("relative") != path.relative_to(root).as_posix():
                    return None
                identity = cached.get("identity")
                if (
                    not isinstance(identity, list)
                    or len(identity) != 5
                    or any(
                        not isinstance(value, int) or isinstance(value, bool)
                        for value in identity
                    )
                ):
                    return None
                current = _stat_identity(path.stat())
                if current != tuple(identity):
                    return None
                live_stats[path] = current
            live_snapshots.append((root, role, files, live_stats))

        # Re-scan and re-stat after validation so a concurrent replacement can
        # never produce a cache hit for a half-changed checkpoint.
        for root, role, files, live_stats in live_snapshots:
            if _checkpoint_files(root, role) != files:
                return None
            for path, identity in live_stats.items():
                if _stat_identity(path.stat()) != identity:
                    return None
    except (OSError, ValueError):
        return None
    return fingerprint


def _write_cache(
    cache_dir: Path,
    roots: list[tuple[str, Path]],
    fingerprint: str,
    snapshots: list[tuple[Path, str, list[Path], dict[Path, tuple[int, int, int, int, int]]]],
) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        key = _cache_key(roots)
        payload = {
            "version": _CACHE_VERSION,
            "algorithm": _CACHE_ALGORITHM,
            "cache_key": key,
            "fingerprint": fingerprint,
            "roles": [
                {
                    "role": role,
                    "root": str(root),
                    "files": [
                        {
                            "relative": path.relative_to(root).as_posix(),
                            "identity": list(file_stats[path]),
                        }
                        for path in files
                    ],
                }
                for root, role, files, file_stats in snapshots
            ],
        }
        payload["entry_digest"] = _cache_entry_digest(payload)
        encoded = (
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        fd, temporary = tempfile.mkstemp(
            prefix=f".{key}.", suffix=".tmp", dir=str(cache_dir)
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, cache_dir / f"{key}.json")
            try:
                directory_fd = os.open(cache_dir, os.O_RDONLY)
            except OSError:
                directory_fd = -1
            if directory_fd >= 0:
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
    except OSError:
        # The cache is an optimization; a read-only or full cache directory
        # must never prevent a launch.
        return


def _hash_checkpoints(roots: list[tuple[str, Path]]) -> tuple[
    str,
    list[tuple[Path, str, list[Path], dict[Path, tuple[int, int, int, int, int]]]],
]:
    digest = hashlib.sha256()
    snapshots = []
    for role, root in roots:
        files = _checkpoint_files(root, role)
        snapshots.append((root, role, files, {}))
        file_stats = snapshots[-1][3]

        digest.update(role.encode() + b"\0")
        for path in files:
            relative = path.relative_to(root).as_posix().encode()
            digest.update(len(relative).to_bytes(8, "big"))
            digest.update(relative)
            before = path.stat()
            file_stats[path] = _stat_identity(before)
            digest.update(before.st_size.to_bytes(16, "big"))
            with path.open("rb") as source:
                while chunk := source.read(8 * 1024 * 1024):
                    digest.update(chunk)
            after = path.stat()
            if _stat_identity(before) != _stat_identity(after):
                raise ValueError(f"checkpoint file changed while hashing: {path}")
    for root, role, files, file_stats in snapshots:
        if _checkpoint_files(root, role) != files:
            raise ValueError(f"{role} checkpoint file set changed while hashing: {root}")
        for path in files:
            if _stat_identity(path.stat()) != file_stats[path]:
                raise ValueError(f"checkpoint file changed while hashing: {path}")
    return digest.hexdigest(), snapshots


def fingerprint_checkpoints(
    model_dir: str, draft_dir: str = "", cache_dir: str | None = None
) -> str:
    roots = _resolve_checkpoint_roots(model_dir, draft_dir)
    cache_path = Path(cache_dir) if cache_dir else None
    if cache_path is not None:
        cached = _cached_fingerprint(cache_path, roots)
        if cached is not None:
            return cached
    fingerprint, snapshots = _hash_checkpoints(roots)
    if cache_path is not None:
        _write_cache(cache_path, roots, fingerprint, snapshots)
    return fingerprint


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute or reuse a content fingerprint for checkpoint directories."
    )
    parser.add_argument("model_dir")
    parser.add_argument("draft_dir", nargs="?", default="")
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("CHECKPOINT_FINGERPRINT_CACHE_DIR", ""),
    )
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)
    try:
        cache_dir = None if args.no_cache or not args.cache_dir else args.cache_dir
        print(fingerprint_checkpoints(args.model_dir, args.draft_dir, cache_dir=cache_dir))
    except (OSError, ValueError) as exc:
        print(f"ERROR: Cannot fingerprint checkpoint: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
