# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check Qwen4 checkpoint shard tracking for a padded projection."""

import pytest
import torch
from torch import nn

from vllm.config import LoadConfig
from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.models.qwen4_exp.nvidia.hyperconnection import (
    GatedResidual,
    HyperConnectionConfig,
    load_hyperconnection_padding,
)


def test_qwen4_hyperconnection_padding_preserves_strict_shard_tracking(monkeypatch):
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: 1)
    residual = GatedResidual(
        HyperConnectionConfig(hidden_size=16, hc_count=4, hc_lowrank=16)
    )
    model = nn.Sequential(residual)
    projection = residual.input_mix_weight_down_block_inject
    weight = projection.weight
    loader = DefaultModelLoader(LoadConfig())
    loaded = {name for name, _ in model.named_parameters()}

    down = weight.new_ones((16, 64))
    injection = weight.new_full((4, 64), 2)
    weight.data.fill_(float("nan"))
    projection.weight_loader(weight, down, 0)
    projection.weight_loader(weight, injection, 1)
    load_hyperconnection_padding(model)
    torch.testing.assert_close(weight[:16], down)
    torch.testing.assert_close(weight[16:20], injection)
    torch.testing.assert_close(weight[20:], torch.zeros_like(weight[20:]))
    loader.track_weights_loading(model, loaded.copy())

    for shard, data in ((0, down), (1, injection)):
        projection.weight_loader(weight, data, shard)
        load_hyperconnection_padding(model)
        missing = rf"input_mix_weight_down_block_inject\.weight\.{1 - shard}"
        with pytest.raises(ValueError, match=missing):
            loader.track_weights_loading(model, loaded.copy())
