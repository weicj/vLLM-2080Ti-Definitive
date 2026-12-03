# SPDX-License-Identifier: Apache-2.0
"""FP16 grouped GGUF projections with device-side route scheduling."""

import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)

from .. import ops
from .gguf_grouped_prefill import _dequantize, _scatter_routes


@triton.jit
def _routed_gemm(
    inputs,
    weights,
    routes,
    counts,
    offsets,
    scales,
    output,
    first_expert,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TOP_K: tl.constexpr,
    GATE_UP: tl.constexpr,
    SKIP_ROWS: tl.constexpr,
):
    local_expert = tl.program_id(1)
    expert = first_expert + local_expert
    count = tl.load(counts + expert)
    start = tl.load(offsets + expert)
    column = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
    reduction = tl.arange(0, BLOCK_K)
    weight_rows = local_expert * (2 * N if GATE_UP else N) + column
    row = tl.arange(0, M)

    for tile in range(
        SKIP_ROWS // M + tl.program_id(0), tl.cdiv(count, M), tl.num_programs(0)
    ):
        within_expert = tile * M + row
        valid = within_expert < count
        route = tl.load(routes + start + within_expert, valid, other=0)
        input_row = route // TOP_K if GATE_UP else route
        acc = tl.full((M, BLOCK_N), 0, tl.float32)
        if GATE_UP:
            up = tl.full((M, BLOCK_N), 0, tl.float32)
        for k_tile in range(tl.cdiv(K, BLOCK_K)):
            k = k_tile * BLOCK_K + reduction
            a = tl.load(
                inputs + input_row[:, None] * K + k[None, :],
                valid[:, None] & (k[None, :] < K),
                other=0,
            )
            weight_ptr = weights + weight_rows[None, :] * K + k[:, None]
            weight_mask = (k[:, None] < K) & (column[None, :] < N)
            b = tl.load(weight_ptr, weight_mask, other=0)
            acc = tl.dot(a, b, acc)
            if GATE_UP:
                b_up = tl.load(weight_ptr + N * K, weight_mask, other=0)
                up = tl.dot(a, b_up, up)
        values = acc.to(tl.float16).to(tl.float32)
        if GATE_UP:
            values = values * tl.sigmoid(values) * up.to(tl.float16).to(tl.float32)
        else:
            values *= tl.load(scales + route, valid, other=0).to(tl.float32)[:, None]
        tl.store(
            output + route[:, None] * N + column[None, :],
            values,
            valid[:, None] & (column[None, :] < N),
        )


def device_prefill(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gate_type: int,
    down_type: int,
    activation: MoEActivation,
    *,
    experts_per_batch: int = 32,
    padded_rows: int = 0,
) -> torch.Tensor:
    """Group routed matmuls on SM75 without copying the histogram to CPU."""
    if activation != MoEActivation.SILU:
        raise ValueError("Device-side GGUF prefill requires SiLU")
    tokens, width = x.shape
    num_experts, gate_rows, _ = w13.shape
    intermediate = gate_rows // 2
    top_k = topk_ids.shape[1]
    routes_count = tokens * top_k
    if padded_rows < 0 or padded_rows % 16:
        raise ValueError("Padded row count must be a multiple of the GEMM row tile")

    ids = topk_ids.flatten().to(torch.int32)
    ids = ids.masked_fill((ids < 0) | (ids >= num_experts), num_experts)
    routes = ids.argsort(stable=True).to(torch.int32)
    counts = torch.zeros(num_experts + 1, device=x.device, dtype=torch.int32)
    counts.scatter_add_(0, ids.long(), torch.ones_like(ids))
    offsets = counts.cumsum(0, dtype=torch.int32) - counts

    hidden = x.new_empty((routes_count, intermediate))
    weighted = x.new_zeros((routes_count, width))
    scales = topk_weights.flatten().contiguous()
    block_m, block_n, block_k = 16, 64, 32
    row_splits = max(1, min(8, triton.cdiv(routes_count, num_experts * block_m)))
    row_range = torch.arange(padded_rows, device=x.device, dtype=torch.int32)

    # The fixed batch size bounds temporary dense weights at TP4. The device
    # loops over all row tiles for each expert, including skewed assignments.
    experts = torch.arange(num_experts, device=x.device)
    for first in range(0, num_experts, experts_per_batch):
        batch = experts[first : first + experts_per_batch]
        gate_up = _dequantize(w13, batch, gate_type, width)
        if padded_rows:
            lengths = counts[first : first + len(batch)].clamp(max=padded_rows)
            starts = offsets[first : first + len(batch)]
            positions = starts[:, None] + row_range
            positions = torch.where(row_range < lengths[:, None], positions, 0)
            batch_routes = routes[positions]
            gathered = x[batch_routes // top_k]
            projected = torch.bmm(gathered, gate_up.transpose(1, 2))
            activated = x.new_empty((len(batch), padded_rows, intermediate))
            apply_moe_activation(
                activation, activated.flatten(0, 1), projected.flatten(0, 1)
            )
        _routed_gemm[(row_splits, len(batch), triton.cdiv(intermediate, block_n))](
            x, gate_up, routes, counts, offsets, scales, hidden, first,
            block_m, intermediate, width, block_n, block_k, top_k, True, padded_rows,
        )
        del gate_up
        down = _dequantize(w2, batch, down_type, intermediate)
        if padded_rows:
            projected = torch.bmm(activated, down.transpose(1, 2))
            _scatter_routes[(padded_rows, len(batch), triton.cdiv(width, 256))](
                projected, batch_routes, lengths, scales, weighted,
                rows=padded_rows, width=width, block=256,
            )
        _routed_gemm[(row_splits, len(batch), triton.cdiv(width, block_n))](
            hidden, down, routes, counts, offsets, scales, weighted, first,
            block_m, width, intermediate, block_n, block_k, top_k, False, padded_rows,
        )
        del down

    output = torch.empty_like(x)
    ops.moe_sum(weighted.view(tokens, top_k, width), output)
    return output
