#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regression checks for FP32 rejection-sampling residual underflow.

Backport of vllm-project/vllm#65176 (commit
4826cce2b7cca9937c9b4f89adf925b6545d2036). When the draft puts nearly all
its mass on the only token the target allows, fp32 can round the residual
max(p(x) - q(x), 0) to zero for every token, making the resampler emit token 0
outside the target support.

The CPU reference tests run without a GPU and verify the numerical formulas
for tied maxima, all -inf, delta == 0, tiny negative delta, and multi-block
tail padding against FP64 references. The CUDA tests exercise the actual
patched Triton helpers and ``rejection_sample`` when a CUDA device is
available:

    python3 tests/standalone_tests/test_dflash_rejection_residual_fp32.py -v
"""

from __future__ import annotations

import math
import unittest

import torch

try:
    from vllm.triton_utils import tl, tldevice, triton
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as rsu
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

    HAS_PATCHED_VLLM = hasattr(rsu, "_compute_max_and_sumexp_excluding_max")
except Exception:  # pragma: no cover - optional outside the vLLM image
    tl = tldevice = triton = None
    rsu = None
    DraftLogitsCache = None
    HAS_PATCHED_VLLM = False


def _block_stats_ref(logits: torch.Tensor, block_size: int):
    """Reference implementation of the excluding-max local statistics."""
    rows, vocab = logits.shape
    num_blocks = (vocab + block_size - 1) // block_size
    padded = torch.full(
        (rows, num_blocks * block_size),
        float("-inf"),
        dtype=logits.dtype,
    )
    padded[:, :vocab] = logits
    blocks = padded.view(rows, num_blocks, block_size)
    maxes = blocks.max(dim=-1).values
    valid = blocks > float("-inf")
    shifted = torch.where(
        valid,
        blocks - maxes.unsqueeze(-1),
        torch.full_like(blocks, float("-inf")),
    )
    exp_values = torch.where(
        valid,
        torch.exp(shifted),
        torch.zeros_like(blocks),
    )
    max_indices = blocks.argmax(dim=-1)
    positions = torch.arange(block_size)
    sumexps = torch.where(
        positions.unsqueeze(0) != max_indices.unsqueeze(-1),
        exp_values,
        torch.zeros_like(exp_values),
    ).sum(dim=-1)
    return maxes, sumexps, num_blocks


def _global_lse_ref(maxes: torch.Tensor, sumexps: torch.Tensor):
    """Reference implementation of the (max, correction) global reduction."""
    global_max = maxes.max(dim=-1).values
    max_block = maxes.argmax(dim=-1)
    blocks = torch.arange(maxes.shape[-1])
    scaled = torch.where(
        blocks.unsqueeze(0) == max_block.unsqueeze(-1),
        sumexps,
        (1.0 + sumexps) * torch.exp(maxes - global_max.unsqueeze(-1)),
    )
    correction = torch.where(
        global_max > float("-inf"),
        torch.log1p(scaled.sum(dim=-1)),
        torch.zeros_like(global_max),
    )
    return global_max, correction


def _log_softmax_ref(logits: torch.Tensor, global_max, correction):
    shifted = torch.where(
        logits > float("-inf"),
        logits - global_max.unsqueeze(-1),
        torch.full_like(logits, float("-inf")),
    )
    return shifted - correction.unsqueeze(-1)


def _residual_formula_ref(target_log_probs, draft_log_probs):
    delta = draft_log_probs - target_log_probs
    return torch.where(
        delta < 0.0,
        target_log_probs + torch.log(-torch.expm1(delta)),
        torch.full_like(target_log_probs, float("-inf")),
    )


class CpuReferenceTests(unittest.TestCase):
    def test_excluding_max_handles_ties_padding_and_all_inf(self):
        block_size = 8
        # [row, token]: row 0 has a tied maximum inside one block; row 1 has
        # a single maximum; row 2 is all -inf; row 3 is all -inf except one.
        logits = torch.full((4, 13), float("-inf"), dtype=torch.float32)
        logits[0, 0] = 1.0
        logits[0, 1] = 1.0
        logits[0, 3] = 0.0
        logits[1, 8] = 2.0
        logits[1, 12] = -3.0
        logits[3, 11] = -0.5
        maxes, sumexps, num_blocks = _block_stats_ref(logits, block_size)
        self.assertEqual(num_blocks, 2)
        # Row 0 block 0: total sumexp excluding one max is
        # exp(0) + exp(-1) = 1 + exp(-1) (the tied max remains as exp(0)).
        self.assertAlmostEqual(
            sumexps[0, 0].item(), (1.0 + math.exp(-1.0)), places=6
        )
        self.assertEqual(maxes[0, 1].item(), float("-inf"))
        self.assertEqual(sumexps[0, 1].item(), 0.0)
        # Row 1 block 1: single max is excluded, so only exp(2 - 2 - ...)
        self.assertAlmostEqual(
            sumexps[1, 1].item(), math.exp(-5.0), places=6
        )
        # All -inf row: max=-inf and no exponentials.
        self.assertEqual(maxes[2, 0].item(), float("-inf"))
        self.assertEqual(sumexps[2, 0].item(), 0.0)
        self.assertEqual(sumexps[2, 1].item(), 0.0)
        self.assertAlmostEqual(
            sumexps[3, 1].item(), math.exp(-0.5 - (-0.5)) - 1.0, places=6
        )

        # Compare against FP64 direct sumexp excluding one maximum.
        logits64 = logits.to(torch.float64)
        for row in range(logits.shape[0]):
            for block in (0, 1):
                chunk = logits64[row, block * block_size : (block + 1) * block_size]
                finite = chunk[torch.isfinite(chunk)]
                if finite.numel() == 0:
                    self.assertEqual(maxes[row, block].item(), float("-inf"))
                    self.assertEqual(sumexps[row, block].item(), 0.0)
                    continue
                block_max = finite.max()
                self.assertAlmostEqual(
                    maxes[row, block].item(), block_max.item(), places=6
                )
                total = torch.exp(finite - block_max).sum().item() - 1.0
                self.assertAlmostEqual(sumexps[row, block].item(), total, places=6)

    def test_global_lse_tied_max_multi_block_and_all_inf(self):
        vocab = 13
        block_size = 8
        logits = torch.full((4, vocab), float("-inf"), dtype=torch.float32)
        # Row 0: tie across two blocks (token 0 and token 12 both max).
        logits[0, 0] = 5.0
        logits[0, 7] = 3.0
        logits[0, 12] = 5.0
        # Row 1: maximum only in the tail block.
        logits[1, 12] = 2.0
        logits[1, 3] = 1.0
        # Row 2: all -inf.
        # Row 3: one token in the first block.
        logits[3, 1] = -1.0
        maxes, sumexps, _ = _block_stats_ref(logits, block_size)
        global_max, correction = _global_lse_ref(maxes, sumexps)
        log_probs = _log_softmax_ref(logits, global_max, correction)

        logits64 = logits.to(torch.float64)
        lse64 = torch.logsumexp(logits64, dim=-1)
        log_probs64 = logits64 - lse64.unsqueeze(-1)
        for row in (0, 1, 3):
            lse_got = (global_max[row] + correction[row]).item()
            self.assertTrue(
                math.isclose(lse_got, lse64[row].item(), abs_tol=1e-5),
                (row, lse_got, lse64[row].item()),
            )
            finite = torch.isfinite(log_probs64[row])
            self.assertTrue(finite.any())
            self.assertTrue(
                torch.allclose(
                    log_probs[row][finite],
                    log_probs64[row][finite].to(torch.float32),
                    atol=1e-5,
                    rtol=1e-5,
                )
            )
        self.assertEqual(global_max[2].item(), float("-inf"))
        self.assertEqual(correction[2].item(), 0.0)
        self.assertTrue(torch.isneginf(log_probs[2]).all())

    def test_residual_formula_zero_delta_tiny_negative_and_no_support(self):
        target = torch.tensor(
            [[0.0, 0.0, 0.0, 0.0, float("-inf")]], dtype=torch.float32
        )
        draft = torch.tensor(
            [[0.0, -1e-7, -20.0, float("-inf"), float("-inf")]],
            dtype=torch.float32,
        )
        got = _residual_formula_ref(target, draft)
        # delta == 0 and NaN (-inf - -inf) must stay outside the residual.
        self.assertTrue(torch.isneginf(got[0, 0]))
        self.assertTrue(torch.isfinite(got[0, 3]))
        self.assertAlmostEqual(got[0, 3].item(), 0.0, places=6)
        self.assertTrue(torch.isneginf(got[0, 4]))
        # A tiny negative delta must remain finite (the exp/ratio form rounds
        # exp(-1e-7) to 1.0 in fp32 and would return -inf here).
        self.assertTrue(torch.isfinite(got[0, 1]))
        self.assertAlmostEqual(got[0, 1].item(), math.log(-math.expm1(-1e-7)), places=3)
        # b = -inf gives a = target log-probability.
        self.assertAlmostEqual(got[0, 2].item(), 0.0, places=6)
        ref64 = _residual_formula_ref(
            target.to(torch.float64), draft.to(torch.float64)
        )
        finite = torch.isfinite(ref64[0])
        self.assertTrue(
            torch.allclose(
                got[0][finite], ref64[0][finite].to(torch.float32), atol=1e-6
            )
        )
        self.assertTrue(torch.isneginf(ref64[0, 0]))
        self.assertAlmostEqual(ref64[0, 3].item(), 0.0, places=12)
        self.assertTrue(torch.isneginf(ref64[0, 4]))

        # Draft almost entirely on the allowed token; the rejected token is
        # outside target support. The residual must remain on the allowed one.
        target_logits = torch.tensor(
            [[0.0, float("-inf"), float("-inf")]], dtype=torch.float64
        )
        draft_logits = torch.tensor(
            [[25.0, 0.0, float("-inf")]], dtype=torch.float64
        )
        target_lp = torch.log_softmax(target_logits, dim=-1)
        draft_lp = torch.log_softmax(draft_logits, dim=-1)
        ref_logits = _residual_formula_ref(target_lp, draft_lp)
        self.assertTrue(torch.isneginf(ref_logits[0, 1]))
        self.assertTrue(torch.isneginf(ref_logits[0, 2]))
        self.assertTrue(torch.isfinite(ref_logits[0, 0]))
        self.assertAlmostEqual(
            ref_logits[0, 0].item(),
            math.log(-math.expm1(draft_lp[0, 0].item())),
            places=9,
        )


@unittest.skipUnless(
    HAS_PATCHED_VLLM and torch.cuda.is_available(),
    "patched vLLM and CUDA are required for Triton helper checks",
)
class CudaKernelTests(unittest.TestCase):
    def test_local_global_and_residual_kernels_match_fp64(self):
        block_size = 16
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
            _compute_global_logsumexp,
            _compute_max_and_sumexp_excluding_max,
            _log_softmax,
        )

        @triton.jit
        def local_kernel(logits_ptr, max_ptr, sum_ptr, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            offs = tl.arange(0, BLOCK)
            values = tl.load(logits_ptr + row * BLOCK + offs).to(tl.float32)
            block_max, block_sum = _compute_max_and_sumexp_excluding_max(
                values, BLOCK
            )
            tl.store(max_ptr + row, block_max)
            tl.store(sum_ptr + row, block_sum)

        @triton.jit
        def global_kernel(
            max_ptr,
            sum_ptr,
            global_max_ptr,
            correction_ptr,
            num_blocks,
            PADDED_NUM_BLOCKS: tl.constexpr,
        ):
            row = tl.program_id(0)
            global_max, correction = _compute_global_logsumexp(
                max_ptr,
                num_blocks,
                sum_ptr,
                num_blocks,
                row,
                num_blocks,
                PADDED_NUM_BLOCKS,
            )
            tl.store(global_max_ptr + row, global_max)
            tl.store(correction_ptr + row, correction)

        @triton.jit
        def log_softmax_kernel(
            logits_ptr,
            global_max_ptr,
            correction_ptr,
            out_ptr,
            BLOCK: tl.constexpr,
        ):
            row = tl.program_id(0)
            offs = tl.arange(0, BLOCK)
            values = tl.load(logits_ptr + row * BLOCK + offs).to(tl.float32)
            out = _log_softmax(
                values,
                tl.load(global_max_ptr + row),
                tl.load(correction_ptr + row),
            )
            tl.store(out_ptr + row * BLOCK + offs, out)

        @triton.jit
        def residual_kernel(tp_ptr, dp_ptr, out_ptr, BLOCK: tl.constexpr):
            row = tl.program_id(0)
            offs = tl.arange(0, BLOCK)
            tp = tl.load(tp_ptr + row * BLOCK + offs).to(tl.float32)
            dp = tl.load(dp_ptr + row * BLOCK + offs).to(tl.float32)
            delta = dp - tp
            out = tl.where(
                delta < 0.0,
                tp + tl.log(-tldevice.expm1(delta)),
                float("-inf"),
            )
            tl.store(out_ptr + row * BLOCK + offs, out)

        device = "cuda"
        # Local block stats: tied maxima, single max, all -inf, tail values.
        local = torch.full((4, block_size), float("-inf"), device=device)
        local[0, 0] = 1.0
        local[0, 1] = 1.0
        local[0, 3] = 0.0
        local[1, 15] = 2.0
        local[2].fill_(float("-inf"))
        local[3, 7] = -0.5
        local_max = torch.empty(4, device=device)
        local_sum = torch.empty(4, device=device)
        local_kernel[(4,)](local, local_max, local_sum, BLOCK=block_size)
        ref_max, ref_sum, _ = _block_stats_ref(local.cpu(), block_size)
        self.assertTrue(
            torch.allclose(local_max.cpu(), ref_max[:, 0], atol=1e-6, equal_nan=False)
        )
        self.assertTrue(
            torch.allclose(local_sum.cpu(), ref_sum[:, 0], atol=1e-6)
        )

        # Multi-block global LSE and log-softmax with tail padding and ties.
        logits = torch.full((4, 13), float("-inf"), device=device)
        logits[0, 0] = 5.0
        logits[0, 7] = 3.0
        logits[0, 12] = 5.0
        logits[1, 12] = 2.0
        logits[1, 3] = 1.0
        logits[3, 1] = -1.0
        maxes, sumexps, num_blocks = _block_stats_ref(logits.cpu(), 8)
        maxes_d = maxes.to(device)
        sumexps_d = sumexps.to(device)
        global_max = torch.empty(4, device=device)
        correction = torch.empty(4, device=device)
        global_kernel[(4,)](
            maxes_d,
            sumexps_d,
            global_max,
            correction,
            num_blocks,
            PADDED_NUM_BLOCKS=2,
        )
        ref_gmax, ref_corr = _global_lse_ref(maxes, sumexps)
        for row in (0, 1, 3):
            self.assertTrue(
                math.isclose(
                    (global_max[row] + correction[row]).item(),
                    (ref_gmax[row] + ref_corr[row]).item(),
                    abs_tol=1e-5,
                )
            )
        self.assertEqual(global_max[2].item(), float("-inf"))
        self.assertEqual(correction[2].item(), 0.0)

        logits_padded = torch.full(
            (4, block_size), float("-inf"), device=device
        )
        logits_padded[:, :13] = logits
        out_log_probs = torch.empty_like(logits_padded)
        log_softmax_kernel[(4,)](
            logits_padded, global_max, correction, out_log_probs, BLOCK=block_size
        )
        ref_lp = _log_softmax_ref(logits.cpu(), ref_gmax, ref_corr)
        finite = torch.isfinite(ref_lp)
        self.assertTrue(
            torch.allclose(
                out_log_probs.cpu()[:, :13][finite],
                ref_lp[finite],
                atol=1e-5,
                rtol=1e-5,
            )
        )
        self.assertTrue(torch.isneginf(out_log_probs.cpu()[2]).all())

        # Residual kernel: delta == 0, tiny negative delta, b = -inf, NaN.
        tp = torch.tensor(
            [[0.0, 0.0, 0.0, 0.0, float("-inf"), -1.0] + [-2.0] * 10],
            device=device,
        )
        dp = torch.tensor(
            [
                [
                    0.0,
                    -1e-7,
                    -20.0,
                    float("-inf"),
                    float("-inf"),
                    -1.0,
                ]
                + [-2.0] * 10
            ],
            device=device,
        )
        residual = torch.empty_like(tp)
        residual_kernel[(1,)](tp, dp, residual, BLOCK=block_size)
        self.assertTrue(torch.isneginf(residual[0, 0]))
        self.assertTrue(torch.isfinite(residual[0, 1]))
        self.assertAlmostEqual(residual[0, 1].item(), math.log(-math.expm1(-1e-7)), places=3)
        self.assertAlmostEqual(residual[0, 2].item(), 0.0, places=6)
        self.assertAlmostEqual(residual[0, 3].item(), 0.0, places=6)
        self.assertTrue(torch.isneginf(residual[0, 4]))
        # Identical target/draft has delta == 0 everywhere -> all -inf.
        self.assertTrue(torch.isneginf(residual[0, 5:]).all())


def _draft_logits(values: torch.Tensor, dtype: torch.dtype, device: str):
    cache = DraftLogitsCache(1, 1, 1, dtype=dtype, fill=0.0, device=device)
    cache.values = values
    cache.row_mapping = None
    return cache


def _case(
    draft_gap: float,
    use_block_verification: bool,
    *,
    dtype: torch.dtype = torch.float32,
    use_fp64: bool = False,
    vocab_size: int = 64,
    draft_cache: bool = True,
):
    if not HAS_PATCHED_VLLM:
        raise AssertionError("patched vLLM is required")
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        rejection_sample,
    )

    device = "cuda"
    K = 3
    num_rows = K + 1
    allowed_token, rejected_draft = 3, 5
    if vocab_size > 64:
        allowed_token = vocab_size - 1
        rejected_draft = vocab_size - 2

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

    cache = _draft_logits(draft_logits, dtype, device) if draft_cache else None
    sampled, num_sampled = rejection_sample(
        target_logits=target_logits,
        draft_logits_cache=cache,
        draft_sampled=torch.tensor([9, 1, 2, rejected_draft], device=device),
        cu_num_logits=torch.tensor([0, num_rows], dtype=torch.int32, device=device),
        pos=torch.arange(num_rows, dtype=torch.int32, device=device),
        idx_mapping=torch.zeros(1, dtype=torch.int32, device=device),
        expanded_idx_mapping=torch.zeros(num_rows, dtype=torch.int32, device=device),
        expanded_local_pos=torch.arange(num_rows, dtype=torch.int32, device=device),
        temperature=torch.ones(1, dtype=torch.float32, device=device),
        seed=torch.zeros(1, dtype=torch.int64, device=device),
        num_speculative_steps=K,
        use_fp64=use_fp64,
        use_block_verification=use_block_verification,
    )
    return sampled[0, : int(num_sampled[0])].tolist()


@unittest.skipUnless(
    HAS_PATCHED_VLLM and torch.cuda.is_available(),
    "patched vLLM and CUDA are required for rejection_sample checks",
)
class CudaRejectionSampleTests(unittest.TestCase):
    def test_residual_stays_in_target_support(self):
        for use_block_verification in (False, True):
            for draft_gap in (10.0, 14.0, 25.0):
                with self.subTest(
                    use_block_verification=use_block_verification,
                    draft_gap=draft_gap,
                ):
                    got = _case(draft_gap, use_block_verification)
                    self.assertEqual(got, [1, 2, 3])

    def test_fp64_reference_and_no_draft_logits(self):
        for use_block_verification in (False, True):
            with self.subTest(
                use_block_verification=use_block_verification,
                mode="fp64",
            ):
                self.assertEqual(
                    _case(25.0, use_block_verification, use_fp64=True),
                    [1, 2, 3],
                )
            with self.subTest(
                use_block_verification=use_block_verification,
                mode="one_hot_draft",
            ):
                got = _case(
                    25.0,
                    use_block_verification,
                    dtype=torch.float32,
                    draft_cache=False,
                )
                self.assertIn(got, ([1, 2, 3], [1, 2]), got)

    def test_tail_vocab_and_multiple_requests(self):
        for use_block_verification in (False, True):
            with self.subTest(
                use_block_verification=use_block_verification,
                mode="tail_vocab",
            ):
                got = _case(
                    25.0,
                    use_block_verification,
                    vocab_size=8192 + 17,
                )
                self.assertEqual(got, [1, 2, 8192 + 16])

        if not HAS_PATCHED_VLLM:
            return
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
            rejection_sample,
        )

        device = "cuda"
        K = 2
        num_reqs = 2
        num_rows = num_reqs * (K + 1)
        vocab_size = 32
        target_logits = torch.full(
            (num_rows, vocab_size), float("-inf"), device=device
        )
        # Request 0: allowed tokens 1,2,3; request 1: allowed tokens 4,5,6.
        for row in range(K + 1):
            target_logits[row, 1 + row] = 0.0
            target_logits[K + 1 + row, 4 + row] = 0.0
        draft_logits = torch.full(
            (num_reqs, K, vocab_size), -20.0, device=device
        )
        for req in range(num_reqs):
            base = 1 if req == 0 else 4
            for step in range(K):
                draft_logits[req, step, base + step] = 25.0
        # Slot 0 of each request is ignored; the following K slots are the
        # draft tokens checked by the rejection kernel.
        draft_sampled = torch.tensor(
            [7, 1, 2, 8, 4, 5], dtype=torch.int64, device=device
        )
        sampled, num_sampled = rejection_sample(
            target_logits=target_logits,
            draft_logits_cache=_draft_logits(
                draft_logits, torch.float32, device
            ),
            draft_sampled=draft_sampled,
            cu_num_logits=torch.tensor(
                [0, K + 1, num_rows], dtype=torch.int32, device=device
            ),
            pos=torch.arange(num_rows, dtype=torch.int32, device=device),
            idx_mapping=torch.arange(
                num_reqs, dtype=torch.int32, device=device
            ),
            expanded_idx_mapping=torch.tensor(
                [0] * (K + 1) + [1] * (K + 1),
                dtype=torch.int32,
                device=device,
            ),
            expanded_local_pos=torch.tensor(
                [0, 1, 2, 0, 1, 2], dtype=torch.int32, device=device
            ),
            temperature=torch.ones(num_reqs, dtype=torch.float32, device=device),
            seed=torch.zeros(num_reqs, dtype=torch.int64, device=device),
            num_speculative_steps=K,
        )
        for req in range(num_reqs):
            got = sampled[req, : int(num_sampled[req])].tolist()
            expected = [1, 2, 3] if req == 0 else [4, 5, 6]
            self.assertEqual(got, expected, (req, got))
            self.assertEqual(int(num_sampled[req]), 3)


if __name__ == "__main__":
    unittest.main()
