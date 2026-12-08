#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Public NVFP4 Marlin GEMM2 overflow reproduction, without a model checkpoint."""

import argparse
import json
import math
import struct

K, N, GROUP, BLOCK = 256, 2048, 16, 8
INPUT = (64.0, -64.0, 8.0, -8.0)
ROUTER = (0.75, 0.5, 0.625, 0.375)
FP4_VALUE, BLOCK_SCALE, WEIGHT_SCALE = 6.0, 128.0, 2.0 ** -13
MULTI_INPUT = (8.0, -8.0, 4.0)
MULTI_IDS = ((2, 0), (1, 2), (0, 1))
MULTI_ROUTER = ((0.25, 0.75), (0.375, 0.625), (0.5, 0.5))
MULTI_WEIGHT = (1.0, -0.5, 2.0)
MULTI_EXPECTED = [96.0, 144.0, 36.0, -240.0, 48.0, -24.0]


def fp16(value):
    try:
        return struct.unpack("<e", struct.pack("<e", value))[0]
    except (OverflowError, struct.error):
        return math.copysign(math.inf, value)


def arithmetic():
    # The Marlin FP16 exponent compensation is 2**7 with these block scales.
    scale = WEIGHT_SCALE * 128
    reference = [K * x * FP4_VALUE * BLOCK_SCALE * WEIGHT_SCALE * r
                 for x, r in zip(INPUT, ROUTER)]
    accumulator = [K * x * FP4_VALUE * BLOCK_SCALE / 128 for x in INPUT]
    original = [fp16(fp16(a) * fp16(scale * r)) for a, r in zip(accumulator, ROUTER)]
    corrected = [fp16(fp16(a * scale) * r) for a, r in zip(accumulator, ROUTER)]
    assert all(map(math.isfinite, INPUT))
    assert accumulator[0] > 65504 and accumulator[1] < -65504
    assert original[:2] == [math.inf, -math.inf] and original[2:] == reference[2:]
    assert corrected == reference
    multi = [
        fp16(fp16(K * x * FP4_VALUE * BLOCK_SCALE * WEIGHT_SCALE
                  * MULTI_WEIGHT[expert]) * weight)
        for x, ids, weights in zip(MULTI_INPUT, MULTI_IDS, MULTI_ROUTER)
        for expert, weight in zip(ids, weights)
    ]
    assert multi == MULTI_EXPECTED
    # A scale of 1 leaves the intermediate out of range. A router weight of
    # 1/8 would bring a single-narrowing FP32 epilogue back into range.
    limitation = [fp16(fp16(a) * 0.125) for a in accumulator[:2]]
    assert limitation == [math.inf, -math.inf]
    return dict(mode="arithmetic", unscaled_accumulator=accumulator,
                original=[v if math.isfinite(v) else str(v) for v in original],
                corrected=corrected, fp32_reference=reference,
                multi_expert=multi, scaled_intermediate_limitation=["inf", "-inf"])


def cuda():
    import torch

    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_make_workspace_new,
        marlin_permute_scales,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        nvfp4_marlin_process_global_scale,
        nvfp4_marlin_process_scales,
    )
    from vllm.scalar_type import scalar_types

    device = torch.device("cuda")
    half = torch.float16
    workspace = marlin_make_workspace_new(device, 4)

    def fixture(inputs, ids, routes, expert_weights, weight_scale):
        expert_count = len(expert_weights)
        ids = torch.tensor(ids, device=device, dtype=torch.int32)
        routes = torch.tensor(routes, device=device, dtype=torch.float32)
        # Match the wrapper: GEMM1/activation emits one row per route and
        # GEMM2 receives those token-major rows with top_k=1.
        a = torch.tensor(inputs, device=device, dtype=half).view(-1, 1)
        a = a.expand(-1, K).repeat_interleave(ids.shape[1], dim=0).contiguous()
        router = routes.reshape(-1, 1)
        # E2M1 codes 7 and 15 encode +6 and -6. Pack eight per word.
        packed = [
            torch.full((K // 8, N), 0x77777777 if w > 0 else -1,
                       device=device, dtype=torch.int32)
            for w in expert_weights
        ]
        weights = torch.stack([
            ops.gptq_marlin_repack(b_q_weight=q, size_k=K, size_n=N, num_bits=4)
            for q in packed
        ])
        scales = torch.full((K // GROUP, N), BLOCK_SCALE, device=device, dtype=half)
        scales = marlin_permute_scales(scales, size_k=K, size_n=N, group_size=GROUP)
        scales, factor = nvfp4_marlin_process_scales(scales, a_dtype=half)
        scales = scales.unsqueeze(0).repeat(expert_count, 1, 1)
        expert_scale = torch.tensor([abs(w) * weight_scale for w in expert_weights],
                                    device=device, dtype=torch.float32)
        global_scale = nvfp4_marlin_process_global_scale(expert_scale, half) / factor
        sorted_ids, experts, padded = moe_align_block_size(
            ids, BLOCK, expert_count, None, ignore_invalid_experts=True
        )

        def gemm(weighted):
            return ops.moe_wna16_marlin_gemm(
                a, torch.empty((a.shape[0], N), device=device, dtype=half),
                weights, None, scales, global_scale, None, workspace,
                sorted_ids, experts, padded, routes,
                moe_block_size=BLOCK, top_k=1, mul_topk_weights=weighted,
                b_q_type=scalar_types.float4_e2m1f, size_m=a.shape[0],
                size_n=N, size_k=K, use_atomic_add=False,
                use_fp32_reduce=True, is_zp_float=False,
            )

        # Independently dequantize uniform E2M1/E4M3 weights and build the
        # reference in token and route-slot order, without the Marlin layout.
        raw = torch.tensor(expert_weights, device=device, dtype=torch.float32)
        raw = raw.view(-1, 1, 1).expand(-1, K, N)
        raw = raw * (FP4_VALUE * BLOCK_SCALE * weight_scale)
        selected = raw.index_select(0, ids.reshape(-1).long())
        ref = torch.bmm(a.float().unsqueeze(1), selected).squeeze(1) * router
        assert torch.isfinite(a).all() and torch.isfinite(ref).all()
        return gemm, router, ref, global_scale

    gemm, router, reference, global_scale = fixture(
        INPUT, ((0,),) * len(INPUT), tuple((r,) for r in ROUTER),
        (1.0,), WEIGHT_SCALE,
    )
    stock = gemm(True)
    corrected = gemm(False).mul_(router)
    assert torch.isposinf(stock[0]).all() and torch.isneginf(stock[1]).all()
    torch.testing.assert_close(stock[2:].float(), reference[2:], rtol=0, atol=0)
    torch.testing.assert_close(corrected.float(), reference, rtol=0, atol=0)

    multi_gemm, multi_router, multi_reference, _ = fixture(
        MULTI_INPUT, MULTI_IDS, MULTI_ROUTER, MULTI_WEIGHT, WEIGHT_SCALE,
    )
    multi_corrected = multi_gemm(False).mul_(multi_router)
    assert multi_reference[:, 0].tolist() == MULTI_EXPECTED
    torch.testing.assert_close(multi_corrected.float(), multi_reference, rtol=0, atol=0)

    limit_gemm, limit_router, limit_reference, _ = fixture(
        INPUT[:2], ((0,), (0,)), ((0.125,), (0.125,)), (1.0,), 2.0 ** -7,
    )
    limited = limit_gemm(False).mul_(limit_router)
    assert limit_reference[:, 0].tolist() == [12288.0, -12288.0]
    assert torch.isposinf(limited[0]).all() and torch.isneginf(limited[1]).all()

    def elapsed_us(op, count=200):
        for _ in range(10):
            op()
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(count):
            op()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / count

    return dict(mode="compiled_cuda", gpu=torch.cuda.get_device_name(),
                capability=torch.cuda.get_device_capability(),
                scale=global_scale.item(), nonfinite_by_row=(~stock.isfinite()).sum(1).tolist(),
                unscaled_accumulator=(reference[:, 0] / (global_scale * router[:, 0])).tolist(),
                corrected=corrected[:, 0].tolist(), fp32_reference=reference[:, 0].tolist(),
                max_abs_error=(corrected.float() - reference).abs().max().item(),
                stock_gemm_event_us=elapsed_us(lambda: gemm(True)),
                corrected_gemm_event_us=elapsed_us(lambda: gemm(False).mul_(router)),
                multi_expert=multi_corrected[:, 0].tolist(),
                multi_expert_max_abs_error=(multi_corrected.float() - multi_reference).abs().max().item(),
                scaled_intermediate_limitation=["inf", "-inf"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arithmetic-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(arithmetic() if args.arithmetic_only else cuda(), allow_nan=False))
