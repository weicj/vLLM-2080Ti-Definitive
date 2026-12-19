# SPDX-License-Identifier: Apache-2.0
# Opt-in runtime for Muse Glimmer 1.5 NVFP4 on two peer-connected SM75 GPUs.
import os

ENABLED = os.getenv("SM75_MUSE_TP2") == "1"
LONG_QK = os.getenv("SM75_MUSE_LONG_QK", "off") if ENABLED else "off"
TAIL_BLOCKS = 8 if ENABLED and os.getenv("SM75_MUSE_SWA_TAIL") == "1" else 0
if LONG_QK not in {"off", "fp16", "fp32"}:
    raise ValueError("SM75_MUSE_LONG_QK must be off, fp32 or fp16")


def check_target(config, quant):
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
        or quant is None
        or quant.get_name() != "modelopt_mixed"
    ):
        raise ValueError(
            "SM75_MUSE_TP2 requires Muse Glimmer 1.5 NVFP4, FP16, TP2 and SM75"
        )
    if not torch.cuda.can_device_access_peer(
        0, 1
    ) or not torch.cuda.can_device_access_peer(1, 0):
        raise ValueError("Muse TP2 requires bidirectional CUDA peer access")
