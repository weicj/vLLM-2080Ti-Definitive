# SPDX-License-Identifier: Apache-2.0
"""Group SM75 IQ expert prefill into FP16 batched GEMMs."""

import os

import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)

from .. import ops
from .gguf_q2_compact import Q2_COMPACT, unpack_q2


@triton.jit(do_not_specialize=["rows"])
def _scatter_routes(
    down,
    routes,
    lengths,
    weights,
    output,
    rows,
    width: tl.constexpr,
    block: tl.constexpr,
):
    route_in_expert = tl.program_id(0)
    expert = tl.program_id(1)
    row = expert * rows + route_in_expert
    column = tl.program_id(2) * block + tl.arange(0, block)
    if route_in_expert < tl.load(lengths + expert):
        route = tl.load(routes + row)
        scale = tl.load(weights + route).to(tl.float32)
        values = tl.load(down + row * width + column, column < width, other=0)
        tl.store(
            output + route * width + column,
            values.to(tl.float32) * scale,
            column < width,
        )


def _dequantize(
    bank: torch.Tensor, experts: torch.Tensor, kind: int, columns: int
) -> torch.Tensor:
    batch = bank.index_select(0, experts)
    if kind == Q2_COMPACT:
        return unpack_q2(batch, columns)
    count, rows, packed_columns = batch.shape
    return ops.ggml_dequantize(
        batch.view(count * rows, packed_columns),
        kind,
        count * rows,
        columns,
        torch.float16,
    ).view(count, rows, columns)


@triton.jit
def _clamped_swiglu(gate_up, output, rows, wide: tl.constexpr,
                   limit: tl.constexpr, tile: tl.constexpr):
    element = tl.program_id(0) * tile + tl.arange(0, tile)
    row = element // wide
    column = element % wide
    offset = row * (2 * wide) + column
    gate = tl.load(gate_up + offset, row < rows, 0).to(tl.float32)
    up = tl.load(gate_up + offset + wide, row < rows, 0).to(tl.float32)
    gate = tl.minimum(gate, limit).to(tl.float16).to(tl.float32)
    up = tl.minimum(tl.maximum(up, -limit), limit).to(tl.float16).to(tl.float32)
    sigmoid = tl.div_rn(gate, 1.0 + tl.extra.cuda.libdevice.exp(-gate))
    activated = sigmoid.to(tl.float16).to(tl.float32)
    tl.store(output + element, activated * up, row < rows)


def clamped_swiglu(gate_up, limit):
    hidden = gate_up.new_empty((*gate_up.shape[:-1], gate_up.shape[-1] // 2))
    width = hidden.shape[-1]
    tile = 256
    _clamped_swiglu[(triton.cdiv(hidden.numel(), tile),)](
        gate_up, hidden, hidden.numel() // width, width, limit, tile,
        enable_fp_fusion=False,
    )
    return hidden


def grouped_prefill(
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
    swiglu_limit: float | None = None,
) -> torch.Tensor:
    if (
        swiglu_limit is None
        and os.environ.get("VLLM_QWEN_GGUF_TURBOMIND_LIBRARY")
        and activation == MoEActivation.SILU
        and x.shape == (4096, 2560)
        and w13.shape[:2] == (512, 320)
        and x.is_contiguous()
        and w13.is_contiguous()
        and w2.is_contiguous()
        and x.dtype == torch.float16
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device) == (7, 5)
        and not torch.cuda.is_current_stream_capturing()
        and gate_type in (16, 17, 18, 21, 22)
        and down_type in (20, Q2_COMPACT)
    ):
        from .gguf_turbomind_prefill import turbomind_prefill

        return turbomind_prefill(
            x, w13, w2, topk_weights, topk_ids, gate_type, down_type
        )

    if (
        swiglu_limit is None
        and os.environ.get("VLLM_QWEN_AUDIT_DEVICE_PREFILL") == "1"
        and activation == MoEActivation.SILU
        and x.is_contiguous()
        and x.shape[0] == 4096
        and w13.shape[:2] == (512, 320)
        and x.shape[1] == 2560
        and x.dtype == torch.float16
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device) == (7, 5)
        and not torch.cuda.is_current_stream_capturing()
    ):
        from .gguf_device_prefill import device_prefill

        return device_prefill(
            x, w13, w2, topk_weights, topk_ids, gate_type, down_type, activation,
            experts_per_batch=experts_per_batch, padded_rows=128,
        )

    num_tokens, width = x.shape
    num_experts, gate_rows, _ = w13.shape
    intermediate = gate_rows // 2
    top_k = topk_ids.shape[1]
    if gate_type in (16, 17):
        # IQ2 checkpoints can leave little headroom for the FP16 down projection.
        experts_per_batch = min(experts_per_batch, 16)

    # Sort once, and transfer only one histogram. Prefill runs outside the
    # single-token decode graph. The last bucket collects inactive routes.
    ids = topk_ids.to(torch.int64).flatten()
    inactive = (ids < 0) | (ids >= num_experts)
    ids.masked_fill_(inactive, num_experts)
    sorted_routes = ids.argsort(stable=True)
    counts = torch.zeros(num_experts + 1, device=x.device, dtype=torch.int32)
    counts.scatter_add_(0, ids, torch.ones_like(ids, dtype=counts.dtype))
    spans = []
    offset = 0
    for expert, count in enumerate(counts.cpu().tolist()[:-1]):
        if count:
            spans.append((count, expert, offset))
        offset += count
    spans.sort()
    # Transfer the small routing plan once. A blocking H2D copy in every
    # expert batch drains the stream between the batched matrix products.
    if spans:
        routing_plan = torch.tensor(spans, dtype=torch.int64).pin_memory()
        routing_plan = routing_plan.to(x.device, non_blocking=True)

    output = x.new_zeros((num_tokens * top_k, width))
    scales = topk_weights.flatten()
    # Dequantize the two projections in sequence. At this checkpoint's TP4
    # shape, 32 experts require at most 50 MiB for either projection.
    start = 0
    while start < len(spans):
        end = min(start + experts_per_batch, len(spans))
        # Do not pad a whole expert batch to one disproportionately long span.
        while end > start + 1 and (end - start) * spans[end - 1][0] > 4096:
            end = start + (end - start) // 2
        lengths, expert_ids, offsets = routing_plan[start:end].unbind(1)
        start = end
        columns = torch.arange(spans[end - 1][0], device=x.device)
        valid = columns < lengths[:, None]
        positions = offsets[:, None] + columns
        positions = torch.where(valid, positions, offsets[:, None])
        routes = sorted_routes[positions]
        inputs = x[routes // top_k]
        gate_up = torch.bmm(
            inputs, _dequantize(w13, expert_ids, gate_type, width).transpose(1, 2)
        )
        del inputs
        if swiglu_limit is None:
            hidden = x.new_empty((*gate_up.shape[:-1], intermediate))
            apply_moe_activation(activation, hidden.flatten(0, 1), gate_up.flatten(0, 1))
        else:
            hidden = clamped_swiglu(gate_up, swiglu_limit)
        del gate_up
        down = torch.bmm(
            hidden, _dequantize(w2, expert_ids, down_type, intermediate).transpose(1, 2)
        )
        del hidden
        _scatter_routes[(routes.shape[1], routes.shape[0], triton.cdiv(width, 256))](
            down,
            routes,
            lengths.contiguous(),
            scales,
            output,
            rows=routes.shape[1],
            width=width,
            block=256,
        )
        del down

    reduced = torch.empty_like(x)
    ops.moe_sum(output.view(num_tokens, top_k, width), reduced)
    return reduced
