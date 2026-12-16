# SPDX-License-Identifier: Apache-2.0
"""Check SM75 indexed NVFP4 gate/up scaling before FP16 conversion."""

import torch
from humming import dtypes
from humming.layer import HummingLayer
from humming.schema.humming import HummingWeightSchema
from humming.tune import get_heuristics_config
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)


def check_gemm1():
    device = "cuda"
    shape_k = 2048
    shape_n = 512
    num_experts = 2
    layer = HummingLayer(
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        torch_dtype=torch.float16,
        weight_config=HummingWeightSchema(
            b_dtype=dtypes.float4e2m1,
            bs_dtype=dtypes.float8e4m3,
            weight_scale_group_size=16,
            weight_scale_type="group",
            weight_scale_2_type="channel",
        ),
    ).cuda()
    layer.weight[0].fill_(0x77777777)  # +6 in E2M1.
    layer.weight[1].fill_(-1)  # -6 in each E2M1 nibble.
    layer.weight_scale.copy_(torch.full_like(layer.weight_scale, 128, dtype=torch.float32))
    scales = (2.0**-12, 2.0**-13)
    layer.weight_scale_2[:, : shape_n // 2].fill_(scales[0])
    layer.weight_scale_2[:, shape_n // 2 :].fill_(scales[1])
    layer.transform()

    ids = torch.tensor([[0, 1], [1, 0], [0, 1]], device=device, dtype=torch.int32)
    values = torch.tensor([64, -64, 2.0**-7], device=device, dtype=torch.float16)
    inputs = values[:, None].expand(-1, shape_k).contiguous()
    output = torch.empty((ids.numel(), shape_n), device=device, dtype=torch.float16)
    tuning = get_heuristics_config(layer.humming_config, gemm_type="indexed")
    tuning = [(lo, hi, {**config, "use_stream_k": False}) for lo, hi, config in tuning]
    block_size = next(
        config["block_shape"][0] for lo, hi, config in tuning if lo < ids.numel() <= hi
    )
    sorted_ids, expert_ids, padded = moe_align_block_size(ids, block_size, num_experts)

    def run():
        layer(
            inputs,
            outputs=output,
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=padded,
            valid_shape_m=ids.numel(),
            top_k=ids.size(1),
            tuning_config=tuning,
            compute_config={"gemm_type": "indexed", "use_f16_accum": False},
        )

    def verify():
        signs = torch.where(ids == 0, 1.0, -1.0)
        channel_scales = torch.tensor(scales, device=device).repeat_interleave(shape_n // 2)
        expected = (values.float()[:, None] * signs).reshape(-1, 1)
        expected = expected * (6 * 128 * shape_k) * channel_scales
        print("Gate/up samples:", output[:, [0, shape_n // 2]].tolist(), flush=True)
        torch.testing.assert_close(output.float(), expected, rtol=0, atol=0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        verify()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    output.zero_()
    graph.replay()
    verify()


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    check_gemm1()
