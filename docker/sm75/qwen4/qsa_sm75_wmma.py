# SPDX-License-Identifier: Apache-2.0
"""SM75 single-request paged QSA prefill."""
from pathlib import Path

import torch


_LIBRARY = Path(__file__).with_name("qwen4_sm75_qsa_wmma.so")
torch.ops.load_library(str(_LIBRARY))


def grouped_qsa_prefill(query, key_cache, value_cache, selected,
                        block_table, context, k_scale, v_scale):
    if query.shape[0] < 512 or selected.shape[1] != 2052:
        return None
    if key_cache.stride() != value_cache.stride():
        return None
    if any(t.stride(-1) != 1 for t in (query, key_cache, value_cache, selected, block_table)):
        return None
    if any(s % 4 for s in key_cache.stride()[:2]):
        return None
    if key_cache.data_ptr() % 4 or value_cache.data_ptr() % 4:
        return None
    out, lse = torch.ops.qwen4_sm75.qsa_wmma(
        query, key_cache, value_cache, selected, block_table, k_scale, v_scale,
    )
    return out, lse, 32
