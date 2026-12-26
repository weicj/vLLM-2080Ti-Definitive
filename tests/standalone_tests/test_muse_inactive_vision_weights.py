# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run against the patched Muse runtime with CPU tensors."""

from types import SimpleNamespace
from unittest import TestCase, main

import torch
from torch import nn

from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM
from vllm.model_executor.models.utils import StageMissingLayer, WeightsMapper


class _MuseLoadTarget(nn.Module):
    hf_to_vllm_mapper = MuseGlimmerForCausalLM.hf_to_vllm_mapper
    load_weights = MuseGlimmerForCausalLM.load_weights

    def __init__(self, quantization: str, *, vision_enabled: bool):
        super().__init__()
        self.vision_encoder = (
            nn.Module() if vision_enabled else StageMissingLayer("vision_tower")
        )
        self.model = nn.Linear(4, 2, bias=False)
        self.quant_config = SimpleNamespace(
            get_name=lambda: quantization,
            get_cache_scale_mapper=WeightsMapper,
            get_checkpoint_weight_mapper=WeightsMapper,
            _ignore_unexpected_suffixes=[],
        )


class TestMuseInactiveVisionWeights(TestCase):
    def test_incomplete_vision_weights(self):
        prefix = "model.vision_tower.layers.0.mlp.fc1."
        text_weight = torch.ones(2, 4)
        for quantization, weight_name, dtype in (
            ("fractional_q4", "weight_packed", torch.uint8),
            ("compressed-tensors", "weight", torch.int8),
            ("modelopt_mixed", "weight", torch.uint8),
            ("modelopt_mixed", "weight", torch.float8_e4m3fn),
        ):
            with self.subTest(quantization=quantization, dtype=dtype):
                # The packed vision tensor is missing its scales.
                weights = [
                    (prefix + weight_name, torch.ones(2, 2).to(dtype)),
                    ("model.language_model.weight", text_weight),
                ]
                inactive = _MuseLoadTarget(quantization, vision_enabled=False)
                self.assertEqual(inactive.load_weights(iter(weights)), {"model.weight"})
                torch.testing.assert_close(inactive.model.weight, text_weight)

                active = _MuseLoadTarget(quantization, vision_enabled=True)
                with self.assertRaisesRegex(ValueError, "[Ii]ncomplete Muse"):
                    active.load_weights(iter(weights))


if __name__ == "__main__":
    main()
