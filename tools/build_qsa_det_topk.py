#!/usr/bin/env python3
"""Build the deterministic QSA top-k custom CUDA extension.

Usage:
  python3 tools/build_qsa_det_topk.py [--out-dir DIR] [--src FILE]

Environment:
  QSA_DET_TOPK_DIR  optional loader override when the output directory is not
                    the default package directory
  TORCH_CUDA_ARCH_LIST default 7.5 (SM75)
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def resolve_source(root: Path, explicit: str | None = None) -> Path:
    """Resolve the QSA top-k CUDA source without relying on a stale csrc path."""
    if explicit:
        candidates = [Path(explicit)]
    else:
        candidates = [
            root / "docker" / "sm75" / "runtime" / "qwen4" / "qsa_det_topk.cu",
        ]
    for candidate in candidates:
        path = candidate if candidate.is_absolute() else root / candidate
        if path.is_file():
            return path.resolve()
    checked = ", ".join(str(path) for path in candidates)
    raise SystemExit(f"missing source: checked {checked}")


def _find_nvcc() -> str | None:
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidate = Path(cuda_home) / "bin" / "nvcc"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which("nvcc")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        default=os.environ.get(
            "QSA_DET_TOPK_DIR",
            str(
                Path(__file__).resolve().parents[1]
                / "vllm"
                / "models"
                / "qwen4_exp"
                / "nvidia"
                / "ops"
            ),
        ),
    )
    parser.add_argument(
        "--src",
        default=None,
        help="optional explicit qsa_det_topk.cu path",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    src = resolve_source(root, args.src)

    nvcc = _find_nvcc()
    if nvcc is None:
        raise SystemExit(
            "nvcc/CUDA toolkit not found; cannot build qsa_det_topk "
            f"(source resolved OK: {src}). Install the CUDA toolkit or set "
            "CUDA_HOME/PATH so nvcc is available."
        )

    try:
        from torch.utils.cpp_extension import load
    except ImportError as exc:
        raise SystemExit(
            "PyTorch with torch.utils.cpp_extension is required to build "
            f"qsa_det_topk (source resolved OK: {src}, nvcc: {nvcc})"
        ) from exc

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")

    print(f"source: {src}")
    print(f"out_dir: {out_dir}")
    load(
        name="qsa_det_topk",
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(out_dir),
        verbose=True,
    )
    built = out_dir / "qsa_det_topk.so"
    if not built.is_file():
        raise SystemExit(f"build finished but expected output is missing: {built}")
    print("built:", built)
    print("installed module dir:", out_dir)


if __name__ == "__main__":
    main()
