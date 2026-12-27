# SPDX-License-Identifier: Apache-2.0
"""Keep the Q2_0 codes packed at a TP boundary aligned to 32 values."""

import numpy as np
import torch
import triton
import triton.language as tl

Q2_COMPACT = 42


def repack_q2_0_for_tp(data: np.ndarray) -> np.ndarray:
    # The scale is repeated because a rank boundary can split a 64-value block.
    blocks = data.reshape(-1, 18)
    packed = np.empty((len(blocks), 2, 10), dtype=np.uint8)
    packed[:, :, :2] = blocks[:, None, :2]
    packed[:, 0, 2:] = blocks[:, 2:10]
    packed[:, 1, 2:] = blocks[:, 10:]
    return packed.reshape(*data.shape[:-1], data.shape[-1] // 18 * 20)


@triton.jit
def _read_q2(weight, columns, valid):
    block = weight + (columns // 32) * 10
    low = tl.load(block, valid, other=0).to(tl.uint16)
    high = tl.load(block + 1, valid, other=0).to(tl.uint16)
    scale = (low | (high << 8)).to(tl.uint16).to(tl.float16, bitcast=True)
    packed = tl.load(block + 2 + columns % 32 // 4, valid, other=0)
    code = ((packed >> (2 * (columns % 4))) & 3).to(tl.int32) - 1
    return (scale.to(tl.float32) * code).to(tl.float16)


@triton.jit
def _unpack(source, output, size, columns: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    row, column = offsets // columns, offsets % columns
    weights = _read_q2(source + row * (columns // 32 * 10), column, offsets < size)
    tl.store(output + offsets, weights, offsets < size)


def unpack_q2(batch: torch.Tensor, columns: int) -> torch.Tensor:
    assert columns % 32 == 0 and batch.shape[-1] == columns // 32 * 10
    output = torch.empty((*batch.shape[:-1], columns), dtype=torch.float16, device=batch.device)
    _unpack[(triton.cdiv(output.numel(), 1024),)](batch, output, output.numel(), columns, 1024)
    return output


@triton.jit
def _down(input, bank, expert_ids, output, width: tl.constexpr, columns: tl.constexpr,
          block_rows: tl.constexpr, block_columns: tl.constexpr):
    route = tl.program_id(1)
    expert = tl.load(expert_ids + route)
    rows = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    local = tl.arange(0, block_columns)
    weight_rows = (expert * width + rows) * (columns // 32 * 10)
    weights = _read_q2(bank + weight_rows[:, None], local[None, :],
                       (rows[:, None] < width) & (local[None, :] < columns))
    activations = tl.load(input + route * columns + local, local < columns, other=0)
    result = tl.sum(weights.to(tl.float32) * activations[None, :].to(tl.float32), axis=1)
    tl.store(output + route * width + rows, result, rows < width)


def compact_down(hidden: torch.Tensor, bank: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
    routes, columns = hidden.shape
    width = bank.shape[1]
    assert hidden.dtype == torch.float16 and columns % 32 == 0
    assert bank.shape[-1] == columns // 32 * 10
    output = hidden.new_empty((routes, width))
    _down[(triton.cdiv(width, 8), routes)](
        hidden, bank, expert_ids, output, width, columns, 8, triton.next_power_of_2(columns)
    )
    return output
