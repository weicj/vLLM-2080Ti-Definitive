# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import torch

torch.ops.load_library(str(Path(__file__).with_name("_vllm_sm75_nvfp4_marlin.so")))


@torch.library.register_fake("_sm75_marlin::moe_wna16_marlin_gemm")
def _fake(a, c_or_none, b_q_weight, b_bias_or_none, b_scales, global_scale,
          b_zeros_or_none, workspace, sorted_token_ids, expert_ids,
          num_tokens_past_padded, topk_weights, moe_block_size, top_k,
          mul_topk_weights, b_type_id, size_m, size_n, size_k, use_atomic_add,
          use_fp32_reduce, is_zp_float, thread_k, thread_n, blocks_per_sm):
    return a.new_empty((size_m * top_k, size_n))


nvfp4_moe_gemm = torch.ops._sm75_marlin.moe_wna16_marlin_gemm
