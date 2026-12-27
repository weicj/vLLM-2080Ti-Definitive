# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP32 QSA specialization of the vLLM direct DCP workspace."""
from functools import cache
from pathlib import Path

import torch

from vllm.v1.attention.ops.cp_common import DirectCPWorkspace

_LIBRARY = "qwen4_sm75_dcp_direct_fp32.so"


@cache
def get_fp32_workspace(group, device, max_tokens, heads_per_rank, head_dim):
    library = Path(__file__).with_name(_LIBRARY)
    torch.ops.load_library(str(library))
    return FP32Workspace(group, device, max_tokens, heads_per_rank, head_dim)


class FP32Workspace(DirectCPWorkspace):
    def __init__(self, group, device, max_tokens, heads_per_rank, head_dim):
        super().__init__(group, device, num_ubatches=1)
        self.max_tokens = max_tokens
        self.heads_per_rank = heads_per_rank
        self.head_dim = head_dim
        staged = (1, 2, self.world_size, max_tokens, heads_per_rank)
        self.received_output, self.output_pointers = self._allocate(
            (*staged, head_dim), torch.float32
        )
        self.received_lse, self.lse_pointers = self._allocate(staged, torch.float32)
        self.received_signal, self.signal_pointers = self._allocate(
            (1, 2, self.world_size), torch.int32
        )

    def lse_reduce(self, partial_out, partial_lse, lse_base_e):
        output = partial_out.new_empty(
            (partial_out.shape[0], self.heads_per_rank, self.head_dim)
        )
        torch.ops.qwen4_sm75.direct_dcp_a2a_lse_reduce(
            partial_out, partial_lse, None, None,
            self.output_pointers[0], self.lse_pointers[0], self.signal_pointers[0],
            self.received_output[0], self.received_lse[0], self.received_signal[0],
            self.epoch, output, self.world_size, self.rank, self.max_tokens, lse_base_e,
        )
        return output
