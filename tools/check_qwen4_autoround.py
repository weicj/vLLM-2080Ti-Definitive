#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify or restore the shared shards of the Qwen4 AutoRound checkpoint."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = "ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound"
REVISION = "4ffea364993cef666baef2e9255edf9dbc5bb695"
PROFILE = Path(__file__).resolve().parents[1] / "profiles/2xT10/qwen4-35b-a3b/int4"
INDEX = "model.safetensors.index.json"
PUBLISHED_INDEXES = {
    # 996e6ed (Tech2wild MTP) and 4ffea36 (updated Qwen MTP).
    "3f837f4e35532f1b86d5ed3ace22c8cf6dd27f768a59b896fa8871ae64fa28be",
    "68b4d45a61075b1211e207b9710f36f2225f886e2bcb248885b69b66feefb57c",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def repair_shards(model_dir: Path, failed: dict[str, str]) -> None:
    if sha256(model_dir / INDEX) not in PUBLISHED_INDEXES:
        raise ValueError("Unrecognized checkpoint index. Download a published snapshot.")

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    with TemporaryDirectory(prefix=".autoround-repair-", dir=model_dir) as temp:
        staging = Path(temp)
        for name, expected in failed.items():
            target = staging / name
            url = f"{endpoint}/{REPO}/resolve/{REVISION}/{name}"
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--connect-timeout",
                    "15",
                    "--retry",
                    "3",
                    "--output",
                    str(target),
                    url,
                ],
                check=True,
            )
            if sha256(target) != expected:
                raise ValueError(f"{name} failed SHA-256 verification after download")

        for name in failed:
            (staging / name).replace(model_dir / name)
            print(f"{name}: restored", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--repair", action="store_true", help="re-download failed shards")
    args = parser.parse_args()
    if not args.model_dir.is_dir():
        parser.error(f"checkpoint directory does not exist: {args.model_dir}")

    failed: dict[str, str] = {}
    for line in (PROFILE / "autoround-shards.sha256").read_text().splitlines():
        expected, name = line.split()
        try:
            actual = sha256(args.model_dir / name)
            status = "OK" if actual == expected else "SHA-256 mismatch"
        except FileNotFoundError:
            status = "missing"
        print(f"{name}: {status}", flush=True)
        if status != "OK":
            failed[name] = expected

    if failed and args.repair:
        repair_shards(args.model_dir, failed)
        return 0
    return int(bool(failed))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"ERROR: {exc}")
