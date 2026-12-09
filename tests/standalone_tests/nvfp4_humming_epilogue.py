# SPDX-License-Identifier: Apache-2.0
"""Check SM75 Humming GEMM2 using inputs based on jemitoburt's #285 reproducer."""

from dataclasses import replace

import torch
from humming.layer import HummingLayer
from humming.tune import get_heuristics_config
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum

DEVICE = "cuda"
INNER_SIZE = 256
HIDDEN_SIZE = 2048


def check_gemm2(scale, routes, values, router):
    ids = torch.tensor(routes, device=DEVICE, dtype=torch.int32)
    weights = torch.tensor(router, device=DEVICE, dtype=torch.float32)
    activations = torch.tensor(values, device=DEVICE, dtype=torch.float16)
    inputs = activations[:, None].expand(-1, INNER_SIZE).contiguous()
    layer = HummingLayer(
        shape_n=HIDDEN_SIZE,
        shape_k=INNER_SIZE,
        num_experts=2,
        torch_dtype=torch.float16,
        weight_config={"quant_method": "modelopt", "quant_algo": "nvfp4"},
    ).cuda()
    # NVFP4 E2M1 encodes +6 as 7 and -6 as 15.
    layer.weight[0].fill_(0x77)
    layer.weight[1].fill_(0xFF)
    layer.weight_scale.copy_(torch.full_like(layer.weight_scale, 128, dtype=torch.float32))
    layer.weight_scale_2.fill_(scale)
    layer.transform()
    layer.humming_config = replace(layer.humming_config, use_routed_output_scale=True)

    tuning = get_heuristics_config(layer.humming_config, gemm_type="indexed")
    tuning = [(lo, hi, {**config, "use_stream_k": False}) for lo, hi, config in tuning]
    block_size = next(cfg["block_shape"][0] for lo, hi, cfg in tuning if lo < ids.numel() <= hi)
    sorted_ids, expert_ids, padded = moe_align_block_size(ids, block_size, 2)
    gemm_output = torch.empty((ids.numel(), HIDDEN_SIZE), device=DEVICE, dtype=torch.float16)

    def run():
        layer(
            inputs,
            outputs=gemm_output,
            input_scale_2=weights.view(-1, 1),
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=padded,
            valid_shape_m=ids.numel(),
            top_k=1,
            tuning_config=tuning,
            compute_config={"gemm_type": "indexed", "use_f16_accum": False},
        )
        return moe_fused_mul_sum(
            gemm_output.view(*ids.shape, HIDDEN_SIZE),
            weights,
            topk_ids=ids,
            already_weighted=True,
        )

    def check(result):
        signs = torch.where(ids == 1, -1.0, 1.0)
        expected = activations.float().view_as(ids) * signs * (6 * 128 * scale * INNER_SIZE)
        expected = (expected * weights).masked_fill(ids < 0, 0).sum(-1)
        torch.testing.assert_close(result.float(), expected[:, None].expand_as(result), rtol=0, atol=0)
        print(f"scale={scale:g} topk={ids.size(1)} result={result[:, 0].tolist()}", flush=True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        check(run())
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    check(captured)
    weights.mul_(0.5)
    graph.replay()
    check(captured)


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    # The globally scaled GEMM2 outputs are +/-98,304. The routed outputs
    # +/-12,288 are representable in FP16.
    check_gemm2(2.0**-7, [[0], [0]], [64, -64], [[0.125], [0.125]])
    for scale in (2.0**-13, 2.0**-7):
        check_gemm2(
            scale,
            [[1, 0], [0, 1], [1, -1]],
            [64, -64, 64, -64, 32, 4],
            [[0.125, 0.25], [0.0625, 0.5], [0.75, 0.0]],
        )
