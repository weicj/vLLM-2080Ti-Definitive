# SPDX-License-Identifier: Apache-2.0
# SM75 fast runtime for Muse Glimmer 1.5 NVFP4 on two GPUs.
import os

ENABLED = os.getenv("SM75_MUSE_TP2") == "1"


def use_fast_kernels(quant_config):
    return ENABLED and quant_config is not None and quant_config.get_name() == "modelopt_mixed"


def check_target(config):
    import torch
    from vllm.distributed import get_tp_group
    from vllm.platforms import current_platform

    tp = get_tp_group()
    if (
        tp.world_size != 2
        or not current_platform.is_device_capability(75)
        or torch.get_default_dtype() != torch.float16
        or (
            config.hidden_size,
            config.intermediate_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
            config.vocab_size,
        )
        != (6656, 19968, 32, 2, 128, 202048)
    ):
        raise ValueError(
            "SM75 Muse fast path requires Muse Glimmer 1.5 NVFP4, FP16, TP2 and SM75"
        )
