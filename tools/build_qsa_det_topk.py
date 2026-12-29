#!/usr/bin/env python3
"""Build the deterministic QSA top-k custom CUDA extension.

Usage:
  python3 tools/build_qsa_det_topk.py [--out-dir DIR]

Environment:
  QSA_DET_TOPK_DIR  optional loader override when the output directory is not
                    the default package directory
  TORCH_CUDA_ARCH_LIST default 7.5 (SM75)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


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
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    src = root / "csrc" / "qsa_det_topk.cu"
    if not src.is_file():
        raise SystemExit(f"missing source: {src}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")

    from torch.utils.cpp_extension import load

    mod = load(
        name="qsa_det_topk",
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "-std=c++20", "-arch=sm_75"],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(out_dir),
        verbose=True,
    )
    print("built:", mod.__file__)
    print("installed module dir:", out_dir)


if __name__ == "__main__":
    main()
