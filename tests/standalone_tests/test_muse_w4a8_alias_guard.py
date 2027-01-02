#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compiled W4A8 guard checks through the exported C entry points.

The fused kernels check for aliased tensor pointers and invalid widths before
launching any CUDA kernel.  These checks therefore return
``cudaErrorInvalidValue`` (1) without requiring a GPU: this test loads the
built ``libw4a8.so`` and passes dummy pointers through the real exported
``extern "C"`` entry points, verifying the error code reaches Python instead
of the process aborting.

Set ``MUSE_W4A8_LIB`` to override the library path.  If no built library is
available the script reports a skip (CPU-only source check still exists in
``test_muse_w4a8_scratch.py``).
"""

from __future__ import annotations

import ctypes as ct
import importlib.metadata as metadata
import os
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CUDA_ERROR_INVALID_VALUE = 1


def _find_library() -> Path | None:
    override = os.environ.get("MUSE_W4A8_LIB")
    candidates = []
    if override:
        candidates.append(Path(override))
    try:
        dist = metadata.distribution("vllm")
        candidates.append(Path(dist.locate_file("vllm_sm75_muse/libw4a8.so")))
    except Exception:
        pass
    for key in ("platlib", "purelib"):
        libdir = sysconfig.get_path(key)
        if libdir:
            candidates.append(Path(libdir) / "vllm_sm75_muse/libw4a8.so")
    candidates.append(
        ROOT
        / "docker/sm75/runtime/muse/vllm_sm75_muse/libw4a8.so"
    )
    for site_dir in (
        Path("/usr/local/lib/python3.12/dist-packages"),
        Path("/usr/lib/python3/dist-packages"),
    ):
        candidates.append(site_dir / "vllm_sm75_muse/libw4a8.so")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _load(lib_path: Path):
    lib = ct.CDLL(str(lib_path))
    lib.muse_w4a8_quantize.argtypes = [ct.c_void_p] * 4 + [
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
    ]
    lib.muse_w4a8_quantize.restype = ct.c_int
    lib.muse_w4a8_repack.argtypes = [ct.c_void_p] * 5 + [
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
    ]
    lib.muse_w4a8_repack.restype = ct.c_int
    lib.muse_w4a8_gemm.argtypes = [ct.c_void_p] * 6 + [
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
    ]
    lib.muse_w4a8_gemm.restype = ct.c_int
    pipeline_argtypes = (
        [ct.c_void_p] * 6
        + [ct.c_int] * 4
        + [ct.c_void_p] * 4
        + [ct.c_int] * 5
        + [ct.c_void_p] * 2
    )
    lib.muse_w4a8_gemm_pipeline.argtypes = pipeline_argtypes
    lib.muse_w4a8_gemm_pipeline.restype = ct.c_int
    lib.muse_w4a8_gemm_pipeline_copy.argtypes = list(pipeline_argtypes)
    lib.muse_w4a8_gemm_pipeline_copy.restype = ct.c_int
    lib.muse_w4a8_fused_post_attn_norm_quant.argtypes = (
        [ct.c_void_p] * 5
        + [ct.c_void_p, ct.c_int, ct.c_int]
        + [ct.c_void_p] * 4
        + [ct.c_int, ct.c_float, ct.c_float, ct.c_void_p]
    )
    lib.muse_w4a8_fused_post_attn_norm_quant.restype = ct.c_int
    lib.muse_w4a8_fused_norm_residual.argtypes = (
        [ct.c_void_p] * 4
        + [ct.c_void_p, ct.c_int, ct.c_int]
        + [ct.c_void_p, ct.c_int, ct.c_float, ct.c_void_p]
    )
    lib.muse_w4a8_fused_norm_residual.restype = ct.c_int
    return lib


def _assert_invalid(rc: int, label: str) -> None:
    assert rc == CUDA_ERROR_INVALID_VALUE, (
        f"{label}: expected cudaErrorInvalidValue={CUDA_ERROR_INVALID_VALUE}, "
        f"got {rc}"
    )


def main() -> int:
    lib_path = _find_library()
    if lib_path is None:
        print("SKIP: libw4a8.so not built; set MUSE_W4A8_LIB to test it")
        return 0
    lib = _load(lib_path)
    ptr = 0x100000
    other = 0x200000
    stream = None

    # Fused post-attention entry point: alias x_local == x_peer and also
    # alias weights/residual to exercise the guard before any kernel launch.
    _assert_invalid(
        lib.muse_w4a8_fused_post_attn_norm_quant(
            ptr, ptr, other, ptr, other, other,
            0, 1, ptr, other, other, other,
            1, 1.0, 1.0, stream,
        ),
        "fused_post_attn_norm_quant alias guard",
    )
    # Fused norm/residual entry point: alias x_local == x_peer.
    _assert_invalid(
        lib.muse_w4a8_fused_norm_residual(
            ptr, ptr, other, other, other, 0, 1, other, 1, 1.0, stream,
        ),
        "fused_norm_residual alias guard",
    )

    # Width guards return an error through the same wrappers.
    _assert_invalid(
        lib.muse_w4a8_repack(0, 0, 0, 0, 0, 1, 128, 1, stream),
        "repack K % 256 guard",
    )
    _assert_invalid(
        lib.muse_w4a8_quantize(0, 0, 0, 0, 1, 1, stream),
        "quantize K % 256 guard",
    )
    _assert_invalid(
        lib.muse_w4a8_gemm(0, 0, 0, 0, 0, 0, 1, 1, 1, 128, stream),
        "gemm K % 256 guard",
    )
    _assert_invalid(
        lib.muse_w4a8_gemm(0, 0, 0, 0, 0, 0, 0, 1, 256, 128, stream),
        "gemm m positive guard",
    )
    _assert_invalid(
        lib.muse_w4a8_gemm(0, 0, 0, 0, 0, 0, 1, 0, 256, 128, stream),
        "gemm n positive guard",
    )
    _assert_invalid(
        lib.muse_w4a8_gemm(0, 0, 0, 0, 0, 0, 1, 1, 256, 129, stream),
        "gemm npad alignment guard",
    )
    _assert_invalid(
        lib.muse_w4a8_gemm(0, 0, 0, 0, 0, 0, 1, 128, 256, 64, stream),
        "gemm npad >= n guard",
    )
    pipeline_args = (
        ptr, ptr, ptr, ptr, ptr, ptr,
        1, 1, 1, 128,
        ptr, ptr, ptr, ptr,
        0, 1, 0, 0, 1,
        stream, stream,
    )
    _assert_invalid(
        lib.muse_w4a8_gemm_pipeline(*pipeline_args),
        "gemm_pipeline K % 256 guard",
    )
    _assert_invalid(
        lib.muse_w4a8_gemm_pipeline_copy(*pipeline_args),
        "gemm_pipeline_copy K % 256 guard",
    )
    _assert_invalid(
        lib.muse_w4a8_repack(0, 0, 0, 0, 0, 0, 0, 256, stream),
        "repack zero rows guard",
    )
    zero_m_args = (
        ptr, ptr, ptr, ptr, ptr, ptr,
        0, 1, 256, 128,
        ptr, ptr, ptr, ptr,
        0, 128, 0, 0, 1,
        stream, stream,
    )
    _assert_invalid(
        lib.muse_w4a8_gemm_pipeline(*zero_m_args),
        "gemm_pipeline zero m guard",
    )
    too_many_chunks_args = (
        ptr, ptr, ptr, ptr, ptr, ptr,
        2049, 1, 256, 128,
        ptr, ptr, ptr, ptr,
        0, 128, 0, 0, 1,
        stream, stream,
    )
    _assert_invalid(
        lib.muse_w4a8_gemm_pipeline(*too_many_chunks_args),
        "gemm_pipeline chunk limit guard",
    )
    unaligned_npad_args = (
        ptr, ptr, ptr, ptr, ptr, ptr,
        1, 1, 256, 129,
        ptr, ptr, ptr, ptr,
        0, 128, 0, 0, 1,
        stream, stream,
    )
    _assert_invalid(
        lib.muse_w4a8_gemm_pipeline(*unaligned_npad_args),
        "gemm_pipeline npad alignment guard",
    )
    overflow_chunks_args = (
        ptr, ptr, ptr, ptr, ptr, ptr,
        2147483647, 1, 256, 128,
        ptr, ptr, ptr, ptr,
        0, 128, 0, 0, 1,
        stream, stream,
    )
    _assert_invalid(
        lib.muse_w4a8_gemm_pipeline(*overflow_chunks_args),
        "gemm_pipeline chunk overflow guard",
    )
    zero_chunk_args = (
        ptr, ptr, ptr, ptr, ptr, ptr,
        1, 1, 256, 128,
        ptr, ptr, ptr, ptr,
        0, 0, 0, 0, 1,
        stream, stream,
    )
    _assert_invalid(
        lib.muse_w4a8_gemm_pipeline(*zero_chunk_args),
        "gemm_pipeline chunk_rows positive guard",
    )

    # Fused kernels reject chunk_rows <= 0 before the kernel divides by it.
    _assert_invalid(
        lib.muse_w4a8_fused_post_attn_norm_quant(
            ptr, other, ptr, other, ptr, other,
            0, 0, ptr, other, ptr, other,
            1, 1.0, 1.0, stream,
        ),
        "fused_post_attn_norm_quant chunk_rows guard",
    )
    _assert_invalid(
        lib.muse_w4a8_fused_norm_residual(
            ptr, other, ptr, other, ptr, 0, 0, other, 1, 1.0, stream,
        ),
        "fused_norm_residual chunk_rows guard",
    )

    # Differing base pointers whose byte ranges overlap must still fail.
    overlap = ptr + 128
    _assert_invalid(
        lib.muse_w4a8_fused_post_attn_norm_quant(
            ptr, overlap, 0x300000, 0x400000, 0x500000, 0x600000,
            0, 1, 0x700000, 0x800000, 0x900000, 0xA00000,
            1, 1.0, 1.0, stream,
        ),
        "fused_post_attn_norm_quant overlapping range guard",
    )
    _assert_invalid(
        lib.muse_w4a8_fused_norm_residual(
            ptr, overlap, 0x300000, 0x400000, 0x500000,
            0, 1, 0x600000, 1, 1.0, stream,
        ),
        "fused_norm_residual overlapping range guard",
    )
    _assert_invalid(
        lib.muse_w4a8_fused_post_attn_norm_quant(
            0x100000, 0x200000, 0x300000, 0x400000, 0x500000, 0,
            0, 1, 0x600000, 0x700000, 0x800000, 0x900000,
            1, 1.0, 1.0, stream,
        ),
        "fused_post_attn_norm_quant null flag guard",
    )
    _assert_invalid(
        lib.muse_w4a8_fused_norm_residual(
            0x100000, 0x200000, 0x300000, 0x400000, 0,
            0, 1, 0x600000, 1, 1.0, stream,
        ),
        "fused_norm_residual null flag guard",
    )
    print(
        f"W4A8 compiled guard checks passed using {lib_path} "
        "(aliases return cudaErrorInvalidValue; process stays alive)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
