# SPDX-License-Identifier: Apache-2.0
# SM75 fast runtime for Muse Glimmer 1.5 on two GPUs.
import os

ENABLED = os.getenv("SM75_MUSE_TP2") == "1"


def use_fast_kernels(quant_config):
    return ENABLED and quant_config is not None and quant_config.get_name() == "modelopt_mixed"


def use_fused_norm(config, quant_config):
    if use_fast_kernels(quant_config):
        return True
    if (
        quant_config is None
        or quant_config.get_name() != "fractional_q4"
        or config.hidden_size != 6656
    ):
        return False

    import torch
    from vllm.distributed import get_pp_group, get_tp_group
    from vllm.logger import init_logger
    from vllm.platforms import current_platform

    use_norm = (
        current_platform.is_cuda()
        and current_platform.is_device_capability(75)
        and torch.get_default_dtype() == torch.float16
        and get_tp_group().world_size == 2
        and get_pp_group().world_size == 1
    )
    if use_norm:
        init_logger("vllm.sm75_muse").info_once("Muse INT4 uses SM75 fused RMSNorm.")
    return use_norm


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
