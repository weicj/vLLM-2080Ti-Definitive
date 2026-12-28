#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regression check for FP32 rejection-sampling residual underflow.

Backport of vllm-project/vllm#65176. When the draft puts nearly all its mass
on the only token the target allows, fp32 can round the residual
max(p(x) - q(x), 0) to zero for every token, making the resampler emit token 0
outside the target support. This check requires a CUDA device:

    python3 tests/standalone_tests/test_dflash_rejection_residual_fp32.py
"""

from __future__ import annotations

import sys

import torch


def _draft_logits(values: torch.Tensor, dtype: torch.dtype, device: str):
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    cache = DraftLogitsCache(1, 1, 1, dtype=dtype, fill=0.0, device=device)
    cache.values = values
    cache.row_mapping = None
    return cache


def _case(
    draft_gap: float, use_block_verification: bool, *, dtype: torch.dtype = torch.float32
):
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        rejection_sample,
    )

    device = "cuda"
    K = 3
    num_rows = K + 1
    vocab_size = 64
    allowed_token, rejected_draft = 3, 5

    target_logits = torch.full((num_rows, vocab_size), float("-inf"), device=device)
    target_logits[0, 1] = 0.0
    target_logits[1, 2] = 0.0
    target_logits[2, allowed_token] = 0.0
    target_logits[3, 7] = 0.0
    draft_logits = torch.full((1, K, vocab_size), -20.0, device=device, dtype=dtype)
    draft_logits[0, 0, 1] = 25.0
    draft_logits[0, 1, 2] = 25.0
    draft_logits[0, 2, allowed_token] = 25.0
    draft_logits[0, 2, rejected_draft] = 25.0 - draft_gap

    sampled, num_sampled = rejection_sample(
        target_logits=target_logits,
        draft_logits_cache=_draft_logits(draft_logits, dtype, device),
        draft_sampled=torch.tensor([9, 1, 2, rejected_draft], device=device),
        cu_num_logits=torch.tensor([0, num_rows], dtype=torch.int32, device=device),
        pos=torch.arange(num_rows, dtype=torch.int32, device=device),
        idx_mapping=torch.zeros(1, dtype=torch.int32, device=device),
        expanded_idx_mapping=torch.zeros(num_rows, dtype=torch.int32, device=device),
        expanded_local_pos=torch.arange(num_rows, dtype=torch.int32, device=device),
        temperature=torch.ones(1, dtype=torch.float32, device=device),
        seed=torch.zeros(1, dtype=torch.int64, device=device),
        num_speculative_steps=K,
        use_block_verification=use_block_verification,
    )
    return sampled[0, : int(num_sampled[0])].tolist()


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA required for rejection sampler regression check", file=sys.stderr)
        raise SystemExit(2)

    failures = []
    for use_block_verification in (False, True):
        for draft_gap in (10.0, 14.0, 25.0):
            try:
                got = _case(draft_gap, use_block_verification)
            except Exception as exc:  # pragma: no cover - old kernel mismatch
                got = f"error: {type(exc).__name__}: {exc}"
            print(
                "use_block_verification=",
                use_block_verification,
                "draft_gap=",
                draft_gap,
                "sampled=",
                got,
            )
            if not isinstance(got, list) or tuple(got) != (1, 2, 3):
                failures.append((draft_gap, use_block_verification, got))

    if failures:
        print("FAIL: residual escaped target support:", failures, file=sys.stderr)
        raise SystemExit(1)
    print("DFlash rejection residual FP32 checks passed")


if __name__ == "__main__":
    main()
