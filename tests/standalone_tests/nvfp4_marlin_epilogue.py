# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed NVFP4 Marlin wrapper on a single SM75 GPU.

The #285 overflow inputs are based on jemitoburt's reproducer.
"""

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    _fused_marlin_moe,
)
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

DEVICE = torch.device("cuda")
DTYPE = torch.float16
HIDDEN_SIZE = 2048


def check_epilogue(block, inner, inputs, expert_signs, routes, router, scale):
    expert_count = len(expert_signs)
    ids = torch.tensor(routes, device=DEVICE, dtype=torch.int32)
    router = torch.tensor(router, device=DEVICE, dtype=torch.float32)
    values = torch.tensor(inputs, device=DEVICE, dtype=DTYPE)
    tokens, topk = ids.shape
    activations = values.repeat_interleave(topk).view(-1, 1)
    hidden_states = torch.zeros((tokens, HIDDEN_SIZE), device=DEVICE, dtype=DTYPE)

    def prepare(k, n):
        # E2M1 codes 7 and 15 encode +6 and -6, eight nibbles per word.
        weights = torch.stack([
            ops.gptq_marlin_repack(
                torch.full((k // 8, n), 0x77777777 if sign > 0 else -1,
                           device=DEVICE, dtype=torch.int32),
                k, n, 4,
            )
            for sign in expert_signs
        ])
        scales = torch.full((k // 16, n), 128, device=DEVICE, dtype=DTYPE)
        scales = marlin_permute_scales(scales, k, n, 16)
        scales, factor = nvfp4_marlin_process_scales(scales, a_dtype=DTYPE)
        scales = scales.unsqueeze(0).repeat(expert_count, 1, 1)
        global_scale = torch.full((expert_count,), scale, device=DEVICE,
                                  dtype=torch.float32)
        global_scale = nvfp4_marlin_process_global_scale(global_scale, DTYPE)
        return weights, scales, global_scale / factor

    w1, s1, g1 = prepare(HIDDEN_SIZE, inner * 2)
    w2, s2, g2 = prepare(inner, HIDDEN_SIZE)
    sorted_ids, experts, padded = moe_align_block_size(
        ids, block, expert_count, None, ignore_invalid_experts=True,
    )
    workspace = marlin_make_workspace_new(DEVICE, 8)

    def fixed_activations(_activation, output, _input, **_kwargs):
        output.copy_(activations.expand(-1, inner))

    def gemm():
        return _fused_marlin_moe(
            hidden_states, w1, w2, None, None, s1, s2, router, topk,
            scalar_types.float4_e2m1f, False, None, block, sorted_ids, experts,
            padded, activation_func=fixed_activations, topk_ids=ids,
            global_scale1=g1, global_scale2=g2, workspace=workspace,
        )

    # Compute directly from dequantized weights and the prepared activations.
    signs = torch.tensor(expert_signs, device=DEVICE, dtype=torch.float32)
    dequantized = signs[ids] * (6 * 128 * scale)
    reference = values.float()[:, None] * (dequantized * inner) * router
    reference = reference.reshape(-1, 1).expand(-1, HIDDEN_SIZE)
    torch.testing.assert_close(gemm().float(), reference, atol=0, rtol=0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gemm()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = gemm()
    graph.replay()
    torch.testing.assert_close(captured.float(), reference, atol=0, rtol=0)
    print(f"Passed block={block}, K={inner}, topk={topk}, scale={scale:g}")


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    for block in (8, 16, 32, 48, 64):
        # #285 and finite controls. The unscaled accumulators of the first
        # two rows are +/-98,304 and their final values fit in FP16.
        check_epilogue(block, 256, [64, -64, 8, -8], [1], [[0]] * 4,
                       [[0.75], [0.5], [0.625], [0.375]], 2.0 ** -13)
        # Non-uniform route order, signs, and router weights across tiles.
        check_epilogue(block, 512, [8, -8, 4] * 13, [1, -1, 1],
                       [[2, 0], [1, 2], [0, 1]] * 13,
                       [[0.25, 0.75], [0.375, 0.625], [0.5, 0.5]] * 13,
                       2.0 ** -13)
        # The global scale yields +/-98,304, outside the finite FP16 range.
        # Applying the router weight of 1/8 in FP32 gives +/-12,288
        # before conversion to FP16.
        check_epilogue(block, 256, [64, -64], [1], [[0], [0]],
                       [[0.125], [0.125]], 2.0 ** -7)
