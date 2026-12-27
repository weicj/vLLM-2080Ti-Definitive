# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read Coder GGUF Engram rows on demand and reuse vLLM's gated update."""

from collections import OrderedDict

import gguf
import numpy as np
import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.models.deepseek_v41.common.engram import DEAD_ID, Engram
from vllm_gguf_plugin import ops


class _EngramTable(torch.nn.Module):
    dp_size = tp_size = 1
    cpu_offload = False

    def __init__(self, checkpoint, layout, layer_hash_index):
        super().__init__()
        self.checkpoint = checkpoint
        self.part_n_hash_cols = self.n_hash_cols = layout.n_hash_cols
        self.dim = layout.head_dim
        self.start_row = int(checkpoint.engram_metadata.offsets[layer_hash_index, 0])
        self.decode_rows = OrderedDict()

    def lookup(self, indices, output):
        hashes = indices.cpu().numpy()
        valid = hashes != DEAD_ID
        if hashes.shape[0] >= 128:
            self._lookup_prefill(hashes, valid, output)
            return
        rows = torch.zeros((*hashes.shape, self.dim), dtype=torch.float16)
        rows[torch.from_numpy(valid)] = torch.from_numpy(
            self.checkpoint.read_engram_rows(hashes[valid] + self.start_row)
        ).to(rows.dtype)
        output.copy_(rows)

    def _lookup_prefill(self, hashes, valid, output):
        unique, inverse = np.unique(hashes[valid], return_inverse=True)
        if not unique.size:
            output.zero_()
            return
        packed = self.checkpoint.read_engram_packed_rows(unique + self.start_row)
        # Index zero refers to an all-zero IQ4_NL row for invalid routes.
        pinned = torch.zeros(
            (len(unique) + 1, packed.shape[1]), dtype=torch.uint8, pin_memory=True
        )
        pinned[1:].copy_(torch.from_numpy(packed))
        gather = torch.zeros(hashes.shape, dtype=torch.int64, pin_memory=True)
        gather.numpy()[valid] = inverse + 1
        decoded = ops.ggml_dequantize(
            pinned.to(output.device, non_blocking=True),
            int(gguf.GGMLQuantizationType.IQ4_NL),
            pinned.shape[0],
            self.dim,
            output.dtype,
        )
        torch.index_select(
            decoded, 0, gather.flatten().to(output.device, non_blocking=True),
            out=output.view(-1, self.dim),
        )


class DeepseekV41SM75Engram(Engram):
    def __init__(self, config, *args, **kwargs):
        checkpoint = config._sm75_engram_checkpoint
        object.__setattr__(self, "_checkpoint", checkpoint)
        super().__init__(config, *args, **kwargs)
        self.q_weight = torch.nn.Parameter(self.q_weight.float(), requires_grad=False)
        self.k_weight = torch.nn.Parameter(torch.ones_like(self.k_weight), requires_grad=False)
        self.staged_rows = self.staged_rows.to(torch.float16)

    def _create_embedding(self, layout, layer_hash_index):
        return _EngramTable(self._checkpoint, layout, layer_hash_index)

    @eager_break_during_capture
    def prepare_embeddings(self, hash_ids):
        super().prepare_embeddings(hash_ids)


@eager_break_during_capture
def prepare_sm75_engram_decode(hash_ids, engrams):
    """Stage all layers from one host transfer on each tiny-batch replay."""
    hashes = hash_ids.cpu().numpy()
    for engram in engrams:
        table = engram.embed_tokens
        layer_hashes = hashes[:, engram.layer_hash_index]
        key = (hashes.shape[0], layer_hashes.tobytes())
        rows = table.decode_rows.get(key)
        if rows is None:
            valid = layer_hashes != DEAD_ID
            rows = torch.zeros(
                (*layer_hashes.shape, table.dim), dtype=torch.float16,
                pin_memory=True, device="cpu",
            )
            rows[torch.from_numpy(valid)] = torch.from_numpy(
                table.checkpoint.read_engram_rows(layer_hashes[valid] + table.start_row)
            ).to(rows.dtype)
            table.decode_rows[key] = rows
            if len(table.decode_rows) > 128:
                table.decode_rows.popitem(last=False)
        else:
            table.decode_rows.move_to_end(key)
        engram.staged_rows[: hashes.shape[0]].copy_(rows, non_blocking=True)
