# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check recurrent prefill boundaries in the patched vLLM runtime.

The cache geometries come from upstream vLLM PR #72450.
"""

from types import SimpleNamespace

from vllm.v1.core.sched.scheduler import Scheduler


def test_mamba_prefill_uses_recurrent_block_size():
    # A smaller drafter page must not set the recurrent state boundaries.
    for mamba_block, scheduler_block, budget, prompt_len, expected in (
        (1600, 1600, 8192, 23000, [8000, 16000, 22400, 23000]),
        (4544, 4544, 8192, 20000, [4544, 9088, 13632, 18176, 20000]),
        # DCP scales the attention scheduler's block, while Mamba stays local.
        (512, 2048, 1500, 3000, [1024, 2048, 2560, 3000]),
    ):
        scheduler = SimpleNamespace(
            block_size=scheduler_block,
            mamba_block_size=mamba_block,
            cache_config=SimpleNamespace(block_size=64),
            hash_block_size=64,
            max_num_scheduled_tokens=budget,
            scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
            use_eagle_block_drop=False,
            num_hash_lookahead_tokens=0,
            mamba_partial_cache_hit=False,
            mamba_has_prefill_checkpoint_blocks=False,
            mamba_shared_prefix_checkpoint=False,
        )
        request = SimpleNamespace(
            num_prompt_tokens=prompt_len,
            num_tokens=prompt_len,
            num_computed_tokens=0,
            shared_prefix_boundary=0,
        )
        chunk_ends = []
        while request.num_computed_tokens < prompt_len:
            remaining = prompt_len - request.num_computed_tokens
            step = Scheduler._mamba_block_aligned_split(
                scheduler, request, min(remaining, budget)
            )
            assert step > 0, (mamba_block, chunk_ends)
            request.num_computed_tokens += step
            chunk_ends.append(request.num_computed_tokens)
        assert chunk_ends == expected, (mamba_block, chunk_ends)


if __name__ == "__main__":
    test_mamba_prefill_uses_recurrent_block_size()
