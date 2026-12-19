# SPDX-License-Identifier: Apache-2.0
# Run this inside the Muse runtime, without allocating a model or GPU memory.
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import vllm_sm75_muse as muse
from vllm.v1.core.kv_cache_planning import (
    _check_exact_partition,
    _get_packed_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    KVCacheLayout,
    ManagerConfig,
)

cfg = NS(
    cache_config=NS(get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC),
    parallel_config=NS(decode_context_parallel_size=1),
)
full = ManagerConfig(FullAttentionManager, FullAttentionManager.Params())
swa = ManagerConfig(
    SlidingWindowManager, SlidingWindowManager.Params(sliding_window=2048)
)


def layer(manager, heads, draft=False):
    spec = AttentionSpec(
        block_size=64, head_size=128, num_kv_heads=heads, dtype=torch.float16
    )
    return KVCacheLayerConfig(manager, spec, is_draft=draft)


target = {str(i): layer(full if i % 4 == 3 else swa, 1) for i in range(52)}
draft = {f"draft{i}": layer(swa, 4, True) for i in range(5)}
for enabled, expected in [(False, [13, 44]), (True, [2, 3, 13, 13, 13, 13])]:
    for specs in (target | draft, draft | target):
        with patch.object(muse, "ENABLED", enabled):
            groups = _get_packed_kv_cache_groups(cfg, specs)
            _check_exact_partition(groups, specs)
            assert sorted(len(g.layer_names) for g in groups) == expected
            assert all(
                g.kv_cache_specs[n] == specs[n].spec
                for g in groups
                for n in g.layer_names
            )
for tail in [0, 8]:
    with patch.object(muse, "TAIL_BLOCKS", tail):
        mask = SlidingWindowManager.reachable_block_mask(
            0, 160, 64, 64, swa, retention_interval=0, reachable_boundaries=(10239,)
        )
        assert sum(mask) == 32 + tail, (tail, sum(mask))
        assert not mask[159] and mask[158]
print("PASS: 57 layers, both insertion orders, mixed and split pages, SWA tails")
