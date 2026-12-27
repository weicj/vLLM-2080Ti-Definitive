# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read Flash Next GGUF checkpoints and their packed PLE tables."""

from math import prod
from pathlib import Path
from typing import cast

import gguf
import numpy as np

# Q2_0 reader and lossless Q4_1 conversion adapted from 1Cat-vLLM v1.5.4.
# The encoding follows ggml-org/llama.cpp at 002a12ad (MIT).
Q2_0 = 42
TQ2_T = 144
EXTRA_BLOCKS = {Q2_0: (64, 18), TQ2_T: (128, 34)}
PLE_TENSOR = "per_layer_token_embd.weight"
PLE_FIELDS = {
    "layer_multipliers": "layer_multipliers",
    "ngram_heads_offsets": "head_offsets",
    "ngram_heads_vocab_sizes": "head_vocab_sizes",
}


class FlashNextGGUFReader(gguf.GGUFReader):
    """Read extra quantization types without changing gguf globals."""

    def _build_tensors(self, start_offs, fields):
        packed_fields = []
        regular_fields = []
        for field in fields:
            selected = packed_fields if int(field.parts[4][0]) in EXTRA_BLOCKS else regular_fields
            selected.append(field)
        super()._build_tensors(start_offs, regular_fields)
        if packed_fields and self.byte_order == "S":
            raise ValueError("Packed Flash Next weights require a little-endian checkpoint")
        names = {tensor.name for tensor in self.tensors}
        for field in packed_fields:
            _, raw_name, _, dims, raw_kind, offset = field.parts
            kind = int(raw_kind[0])
            block_size, block_bytes = EXTRA_BLOCKS[kind]
            name = bytes(raw_name).decode("utf-8")
            shape = tuple(reversed(dims.tolist()))
            if name in names or not shape or any(dim <= 0 for dim in shape):
                raise ValueError(f"Invalid packed tensor {name}")
            names.add(name)
            if shape[-1] % block_size:
                raise ValueError(f"Packed tensor {name} has incomplete {block_size}-element blocks")
            count = prod(shape)
            nbytes = count // block_size * block_bytes
            data_offset = start_offs + int(offset[0])
            if data_offset + nbytes > self.data.nbytes:
                raise ValueError(f"Truncated packed tensor {name}")
            packed_shape = (*shape[:-1], shape[-1] // block_size * block_bytes)
            self.tensors.append(
                gguf.ReaderTensor(
                    name,
                    cast(gguf.GGMLQuantizationType, kind),
                    dims,
                    count,
                    nbytes,
                    data_offset,
                    self.data[data_offset : data_offset + nbytes].reshape(packed_shape),
                    field,
                )
            )


def read_gyro_signs(reader: FlashNextGGUFReader) -> dict[int, list[int]]:
    """Validate the Gyro-M format before passing its rotations to the MoE."""
    trellis = [tensor for tensor in reader.tensors if tensor.tensor_type == TQ2_T]
    if not trellis:
        return {}

    def field(name):
        value = reader.fields.get(name)
        if value is None:
            raise ValueError(f"Missing Gyro metadata {name}")
        return value.contents()

    expected = {
        "agention.trellis.state_bits": 15,
        "prism.hadamard.version": 1,
        "prism.hadamard.block_size": 128,
        "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
        "prism.hadamard.axis": "input-last-dimension",
        "prism.hadamard.sign_mode": "explicit",
    }
    if any(field(key) != value for key, value in expected.items()):
        raise ValueError("Unsupported Gyro trellis or Hadamard encoding")
    rotations = field("prism.hadamard.weight_names")
    if len(rotations) != len(trellis) or set(rotations) != {t.name for t in trellis}:
        raise ValueError("Gyro requires exactly one rotation per trellis tensor")
    for tensor in trellis:
        leaf = tensor.name.split(".")[2:]
        if leaf not in (
            ["ffn_gate_exps", "weight"], ["ffn_up_exps", "weight"],
            ["ffn_down_exps", "weight"],
        ):
            raise ValueError(f"Unsupported Gyro tensor {tensor.name}")
    for key in ("inverse_weight_names", "weight_block_sizes", "gdn_v_grouped"):
        optional = reader.fields.get(f"prism.hadamard.{key}")
        if optional is not None and optional.contents():
            raise ValueError(f"Unsupported Gyro Hadamard metadata {key}")
    widths = field("prism.hadamard.sign_widths")
    values = field("prism.hadamard.sign_values")
    if (len(set(widths)) != len(widths)
            or set(widths) != {int(tensor.shape[0]) for tensor in trellis}
            or len(values) != sum(widths) or any(value not in (-1, 1) for value in values)):
        raise ValueError("Invalid Gyro Hadamard sign vectors")
    signs = {}
    start = 0
    for width in widths:
        signs[width] = values[start : start + width]
        start += width
    return signs


def repack_q2_0_to_q4_1(data: np.ndarray) -> np.ndarray:
    """Keep the FP16 scale and every code while halving the block width."""
    if data.dtype != np.uint8 or data.shape[-1] % 18:
        raise ValueError("Q2_0 repack requires complete 18-byte blocks")
    blocks = data.reshape(-1, 18)
    shifts = np.arange(0, 8, 2, dtype=np.uint8)
    codes = ((blocks[:, 2:, None] >> shifts) & 3).reshape(-1, 2, 32)
    result = np.empty((len(blocks), 2, 20), dtype=np.uint8)
    result[:, :, :2] = blocks[:, None, :2]
    result[:, :, 2:4] = blocks[:, None, :2]
    result[:, :, 3] ^= 0x80
    result[:, :, 4:] = codes[:, :, :16] | (codes[:, :, 16:] << 4)
    return result.reshape(*data.shape[:-1], data.shape[-1] // 18 * 40)


def read_ple_config(metadata_shard: Path, table_shard: Path) -> dict:
    """Describe the mmap-backed table and its checkpoint hash constants."""
    reader = FlashNextGGUFReader(metadata_shard)
    table_reader = gguf.GGUFReader(table_shard)
    (table,) = [tensor for tensor in table_reader.tensors if tensor.name == PLE_TENSOR]
    if table.tensor_type not in (
        gguf.GGMLQuantizationType.IQ4_NL, gguf.GGMLQuantizationType.Q8_0,
    ):
        raise ValueError("Flash Next PLE expects an IQ4_NL or Q8_0 table")
    if table_reader.byte_order == "S" or table.data.ndim != 2:
        raise ValueError("Flash Next PLE expects a little-endian matrix")
    fields = {
        name: reader.fields[f"qwen4exp.ple.{raw}"].contents()
        for name, raw in PLE_FIELDS.items()
    }
    return {
        "file": str(table_shard.resolve()),
        "offset": table.data_offset,
        "rows": int(table.shape[1]),
        "dim": int(table.shape[0]),
        "q8_0": table.tensor_type == gguf.GGMLQuantizationType.Q8_0,
        "layer_ids": [
            index + 1 for index in reader.fields["qwen4exp.ple.layers"].contents()
        ],
        "eos_token_id": reader.fields["qwen4exp.ple.eos_token_id"].contents(),
        **fields,
    }
