# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read the ISTA DeepSeek V4.1 Flash Coder backbone and its Engram table."""

from dataclasses import dataclass
from pathlib import Path

import gguf
import numpy as np


_FIRST_SHARD_SUFFIX = "-00001-of-00006.gguf"
_ENGRAM_TENSOR = "per_layer_token_embd.weight"
_EXPERT_TENSORS = (
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
)


@dataclass(frozen=True)
class EngramMetadata:
    layers: tuple[int, ...]
    multipliers: np.ndarray
    offsets: np.ndarray
    vocab_sizes: np.ndarray
    token_map: np.ndarray
    pad_token: int


class DeepseekV41Checkpoint:
    """Memory-map all six shards, keeping packed tensors in the mapped files."""

    def __init__(self, first_shard: str | Path):
        first_shard = Path(first_shard)
        if not first_shard.name.endswith(_FIRST_SHARD_SUFFIX):
            raise ValueError("Select the first shard of the six-part Coder GGUF")
        stem = first_shard.name.removesuffix(_FIRST_SHARD_SUFFIX)
        self._readers = tuple(
            gguf.GGUFReader(first_shard.with_name(f"{stem}-{index:05d}-of-00006.gguf"))
            for index in range(1, 7)
        )
        if self._readers[0].fields["general.architecture"].contents() != "deepseek41":
            raise ValueError("Expected DeepSeek V4.1 GGUF metadata")

        tensors = {}
        for index, reader in enumerate(self._readers):
            if (
                reader.fields["split.no"].contents() != index
                or reader.fields["split.count"].contents() != len(self._readers)
            ):
                raise ValueError(f"Unexpected metadata in GGUF shard {index + 1}")
            for tensor in reader.tensors:
                if tensor.name in tensors:
                    raise ValueError(f"Duplicate GGUF tensor {tensor.name}")
                tensors[tensor.name] = tensor
        if len(tensors) != self._readers[0].fields["split.tensors.count"].contents():
            raise ValueError("Incomplete DeepSeek V4.1 GGUF checkpoint")

        if [tensor.name for tensor in self._readers[-1].tensors] != [_ENGRAM_TENSOR]:
            raise ValueError("Expected a dedicated Engram table in the final shard")
        self._engram = tensors.pop(_ENGRAM_TENSOR)
        if self._engram.tensor_type != gguf.GGMLQuantizationType.IQ4_NL:
            raise ValueError("Expected an IQ4_NL Engram table")
        self.backbone = tensors
        self.num_experts = self._field("expert_count")
        self.num_layers = self._field("block_count")
        self.hidden_size = self._field("embedding_length")
        self.expert_size = self._field("expert_feed_forward_length")
        self.max_model_len = self._field("context_length")
        self.engram_metadata = self._read_engram_metadata()

    def _field(self, name: str):
        return self._readers[0].fields[f"deepseek41.{name}"].contents()

    def _read_engram_metadata(self) -> EngramMetadata:
        layers = tuple(self._field("ple.layers"))
        ngram_size = self._field("ple.ngram_size")
        heads = self._field("ple.heads_per_ngram")
        shape = (len(layers), (ngram_size - 1) * heads)
        multipliers = np.asarray(self._field("ple.layer_multipliers"), dtype=np.int64)
        offsets = np.asarray(self._field("ple.head_offsets"), dtype=np.int64)
        sizes = np.asarray(self._field("ple.head_vocab_sizes"), dtype=np.int64)
        token_map = np.asarray(self._field("engram.token_map"), dtype=np.int32)
        pad_token = self._field("engram.pad_token_id")
        row_width, num_rows = map(int, self._engram.shape)
        if (
            not layers
            or sorted(set(layers)) != list(layers)
            or layers[0] < 0
            or layers[-1] >= self.num_layers
            or row_width != self._field("embedding_length_per_layer_input")
            or not len(sizes)
            or np.any(sizes <= 0)
            or sizes.sum() != num_rows
            or not np.array_equal(offsets, np.cumsum(sizes) - sizes)
            or len(token_map) != self.backbone["token_embd.weight"].shape[1]
            or np.any(token_map < 0)
            or not 0 <= pad_token < len(token_map)
        ):
            raise ValueError("Inconsistent DeepSeek V4.1 Engram metadata")
        return EngramMetadata(
            layers,
            multipliers.reshape(len(layers), ngram_size),
            offsets.reshape(shape),
            sizes.reshape(shape),
            token_map,
            pad_token,
        )

    def expert_weights(self, layer: int, expert_begin: int, expert_end: int):
        """Yield packed gate, up and down tensors for a contiguous expert shard."""
        if not 0 <= layer < self.num_layers:
            raise ValueError(f"Invalid layer {layer}")
        if not 0 <= expert_begin < expert_end <= self.num_experts:
            raise ValueError("Invalid expert range")
        for name in _EXPERT_TENSORS:
            tensor = self.backbone[f"blk.{layer}.{name}"]
            columns, rows = (self.hidden_size, self.expert_size)
            if name == "ffn_down_exps.weight":
                columns, rows = rows, columns
            if tuple(tensor.shape) != (columns, rows, self.num_experts):
                raise ValueError(f"Wrong shape for {tensor.name}")
            yield name, tensor.tensor_type, tensor.data[expert_begin:expert_end]

    def read_engram_packed_rows(self, row_ids: np.ndarray) -> np.ndarray:
        """Read the IQ4_NL bytes for selected global row IDs."""
        row_ids = np.asarray(row_ids)
        if row_ids.dtype.kind not in "iu":
            raise TypeError("Engram row IDs must be integers")
        if np.any(row_ids < 0) or np.any(row_ids >= self._engram.data.shape[0]):
            raise IndexError("Engram row outside checkpoint")
        return self._engram.data[row_ids.reshape(-1)]

    def read_engram_rows(self, row_ids: np.ndarray) -> np.ndarray:
        """Look up global row IDs and decode just those rows to FP32."""
        packed = self.read_engram_packed_rows(row_ids)
        row_width = int(self._engram.shape[0])
        if not len(packed):
            return np.empty((*row_ids.shape, row_width), dtype=np.float32)
        return gguf.dequantize(packed, self._engram.tensor_type).reshape(
            *row_ids.shape, row_width
        )
