#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regression check for Humming's unquantized-layer fallback.

When a checkpoint marks a layer as quantized but its loaded weight is a plain
floating-point tensor, HummingLinearMethod swaps its own class to
UnquantizedLinearMethod. Swapping __class__ bypasses __init__, so without
re-initializing the base class, process_weights_after_loading() fails on
self._gemm_impl. This check requires a CUDA device:

    python3 tests/standalone_tests/test_humming_unquantized_fallback.py
"""

from __future__ import annotations

import os
import socket
import sys

import torch


def main() -> None:
    if not torch.cuda.is_available():
        print("CUDA required for Humming fallback regression check", file=sys.stderr)
        raise SystemExit(2)

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.humming import (
        HummingLayerQuantizationConfig,
        HummingLinearMethod,
    )
    import vllm.utils.humming as hm

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    init_distributed_environment(
        world_size=1,
        rank=0,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        local_rank=0,
        backend="nccl",
    )
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=1)

    weight_schema = hm.BaseWeightSchema.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "type": "int",
            "num_bits": 4,
            "strategy": "group",
            "group_size": 128,
            "symmetric": True,
        }
    )
    quant_config = HummingLayerQuantizationConfig(
        weight_schema=weight_schema,
        input_schema=hm.HummingInputSchema(),
    )
    method = HummingLinearMethod(quant_config)

    class DummyLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tp_size = 1
            self.tp_rank = 0

    layer = DummyLinear().cuda()
    method.create_weights(
        layer,
        128,
        [64],
        128,
        64,
        torch.float16,
        weight_loader=lambda param, weight, *args, **kwargs: param.data.copy_(weight),
    )
    assert "weight_packed" in layer._parameters

    # Simulate an ignored/plain BF16 checkpoint weight loaded into the layer.
    loaded = torch.randn(64, 128, dtype=torch.bfloat16, device="cuda")
    layer.weight.weight_loader(layer.weight, loaded)
    assert layer.is_fallback
    assert type(method) is UnquantizedLinearMethod

    # This used to raise AttributeError: no attribute _gemm_impl.
    method.process_weights_after_loading(layer)
    assert hasattr(method, "_gemm_impl")
    assert tuple(layer.weight.shape) == (64, 128)
    print("Humming unquantized fallback checks passed")


if __name__ == "__main__":
    main()
