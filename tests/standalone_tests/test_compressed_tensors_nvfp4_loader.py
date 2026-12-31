# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression checks for compressed-tensors NVFP4A16 fused MoE loading.

Compressed-tensors checkpoints commonly store routed experts as fused 3-D
packed tensors with 1-D/2-D per-tensor global scales and target the config
group at ``FusedMoE``. These tests exercise the real compressed-tensors scheme
lookup and the real ``RoutedExperts.load_weights``/``weight_loader`` path with
synthetic tensors.
"""

import copy
import functools
import types
import unittest

import torch
from torch import nn

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.routed_experts import (
    _is_fused_checkpoint_weight,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)

COMPRESSED_TENSORS_NVFP4_CONFIG = {
    "config_groups": {
        "group_0": {
            "format": "nvfp4-pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": ["FusedMoE"],
            "weights": {
                "actorder": "static",
                "dynamic": False,
                "group_size": 16,
                "num_bits": 4,
                "observer": "minmax",
                "scale_dtype": "torch.float8_e4m3fn",
                "strategy": "tensor_group",
                "symmetric": True,
                "type": "float",
            },
        }
    },
    "format": "nvfp4-pack-quantized",
    "ignore": ["re:^(?!.*experts).*$", "lm_head"],
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
}


class _DummyQuantMethod:
    use_global_sf = False


def _make_layer(rank: int, num_experts: int = 4, hidden: int = 32, inter: int = 16):
    tp_size = 2
    layer = RoutedExperts.__new__(RoutedExperts)
    nn.Module.__init__(layer)
    layer.layer_name = "model.layers.0.mlp.experts"
    layer.global_num_experts = num_experts
    layer.is_fused_checkpoint_transposed = False
    layer.shared_expert_online_loader = None
    layer._loaded_expert_biases = set()
    layer._qwen_nvfp4_channel_shard = None
    layer.quant_config = None
    layer.quant_method = _DummyQuantMethod()
    layer.expert_map_manager = types.SimpleNamespace(
        num_fused_shared_experts=0,
        map_global_to_local=lambda expert_id: expert_id,
    )
    layer.moe_config = types.SimpleNamespace(
        num_experts=num_experts,
        num_logical_experts=num_experts,
        tp_size=tp_size,
        tp_rank=rank,
        is_act_and_mul=True,
        tp_shard_with_padding=False,
        intermediate_size=inter,
        intermediate_size_per_partition=inter // tp_size,
        moe_parallel_config=types.SimpleNamespace(tp_size=tp_size),
        hidden_dim=hidden,
    )
    mapping = [
        ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
        ("experts.w13_weight", "experts.gate_up_proj", 1, "w3"),
        ("experts.w2_weight", "experts.down_proj", 0, "w2"),
    ]
    for expert_id in range(num_experts):
        mapping.extend(
            [
                ("experts.w13_", f"experts.{expert_id}.gate_proj.", expert_id, "w1"),
                ("experts.w13_", f"experts.{expert_id}.up_proj.", expert_id, "w3"),
                ("experts.w2_", f"experts.{expert_id}.down_proj.", expert_id, "w2"),
            ]
        )
    layer.get_expert_mapping = lambda include_fused=False: mapping

    specs = {
        "w13_weight_packed": ((num_experts, 2 * (inter // tp_size), hidden // 2), torch.uint8, None),
        "w13_weight_scale": (
            (num_experts, 2 * (inter // tp_size), hidden // 16),
            torch.float8_e4m3fn,
            "group",
        ),
        "w13_weight_global_scale": ((num_experts, 2), torch.float32, "tensor"),
        "w2_weight_packed": (
            (num_experts, hidden, (inter // tp_size) // 2),
            torch.uint8,
            None,
        ),
        "w2_weight_scale": (
            (num_experts, hidden, (inter // tp_size) // 16),
            torch.float8_e4m3fn,
            "group",
        ),
        "w2_weight_global_scale": ((num_experts,), torch.float32, "tensor"),
    }
    for name, (shape, dtype, quant_method) in specs.items():
        param = nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
        if quant_method is not None:
            param.quant_method = quant_method
        param.weight_loader = functools.partial(RoutedExperts.weight_loader, layer)
        layer.register_parameter(name, param)
    return layer


def _fused_tensors(num_experts: int = 4, hidden: int = 32, inter: int = 16):
    return {
        "gate_up_proj.weight_packed": (
            torch.arange(num_experts * 2 * inter * (hidden // 2), dtype=torch.int64)
            .remainder(251)
            .to(torch.uint8)
            .reshape(num_experts, 2 * inter, hidden // 2)
        ),
        "gate_up_proj.weight_scale": torch.ones(
            num_experts, 2 * inter, hidden // 16, dtype=torch.float8_e4m3fn
        ),
        "gate_up_proj.weight_global_scale": torch.arange(
            1, num_experts * 2 + 1, dtype=torch.float32
        ).reshape(num_experts, 2),
        "down_proj.weight_packed": (
            torch.arange(num_experts * hidden * (inter // 2), dtype=torch.int64)
            .remainder(251)
            .to(torch.uint8)
            .reshape(num_experts, hidden, inter // 2)
        ),
        "down_proj.weight_scale": torch.ones(
            num_experts, hidden, inter // 16, dtype=torch.float8_e4m3fn
        ),
        "down_proj.weight_global_scale": torch.arange(
            1, num_experts + 1, dtype=torch.float32
        ),
    }


class CompressedTensorsNvfp4LoaderTest(unittest.TestCase):
    def test_fused_moe_target_selects_nvfp4_scheme(self):
        quant_config = CompressedTensorsConfig.from_config(
            copy.deepcopy(COMPRESSED_TENSORS_NVFP4_CONFIG)
        )
        layer = object.__new__(RoutedExperts)
        expert_layer_name = "model.layers.0.mlp.experts.0.gate_proj"

        self.assertIsNone(quant_config.get_scheme_dict(layer, expert_layer_name))
        quant_config._add_fused_moe_to_target_scheme_map()
        scheme = quant_config.get_scheme_dict(layer, expert_layer_name)

        self.assertIsNotNone(scheme)
        self.assertEqual(scheme["format"], "nvfp4-pack-quantized")
        self.assertIsNone(scheme["input_activations"])
        self.assertEqual(scheme["weights"].num_bits, 4)
        self.assertEqual(scheme["weights"].group_size, 16)
        self.assertIsNone(
            quant_config.get_scheme_dict(
                layer, "model.layers.0.mlp.shared_expert.gate_proj"
            )
        )
        self.assertIsNone(
            quant_config.get_scheme_dict(layer, "model.layers.0.self_attn.q_proj")
        )

    def test_fused_moe_target_prefers_explicit_group_over_linear(self):
        config = copy.deepcopy(COMPRESSED_TENSORS_NVFP4_CONFIG)
        config["config_groups"]["group_linear"] = {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "actorder": "static",
                "dynamic": False,
                "group_size": 128,
                "num_bits": 8,
                "observer": "minmax",
                "strategy": "group",
                "symmetric": True,
                "type": "int",
            },
        }
        quant_config = CompressedTensorsConfig.from_config(config)
        quant_config._add_fused_moe_to_target_scheme_map()
        scheme = quant_config.target_scheme_map["RoutedExperts"]
        self.assertEqual(scheme["format"], "nvfp4-pack-quantized")
        self.assertEqual(scheme["weights"].num_bits, 4)
        self.assertEqual(scheme["weights"].group_size, 16)

    def test_linear_only_target_preserves_fallback(self):
        config = copy.deepcopy(COMPRESSED_TENSORS_NVFP4_CONFIG)
        config["config_groups"]["group_0"]["targets"] = ["Linear"]
        quant_config = CompressedTensorsConfig.from_config(config)
        quant_config._add_fused_moe_to_target_scheme_map()
        scheme = quant_config.target_scheme_map["RoutedExperts"]
        self.assertEqual(scheme["format"], "nvfp4-pack-quantized")

    def test_fused_weight_classification_rejects_unfused_2d_tensor(self):
        num_experts = 8
        fused_names = {"blk.gate_up_proj", "blk.down_proj"}
        unfused_2d = torch.zeros(num_experts, 32)
        self.assertFalse(
            _is_fused_checkpoint_weight(
                "model.layers.0.mlp.blk.0.gate_proj.weight",
                unfused_2d,
                None,
                num_experts,
                fused_names,
            )
        )
        self.assertTrue(
            _is_fused_checkpoint_weight(
                "model.layers.0.mlp.blk.gate_up_proj.weight",
                torch.zeros(num_experts, 1),
                None,
                num_experts,
                fused_names,
            )
        )
        self.assertFalse(
            _is_fused_checkpoint_weight(
                "model.layers.0.mlp.blk.gate_up_proj.weight",
                torch.zeros(num_experts, 1),
                [("experts.w13_weight", "blk.gate_up_proj", 0, "w1")],
                num_experts,
                fused_names,
            )
        )

    def test_gate_up_global_scale_per_expert_shapes(self):
        num_experts, hidden, inter = 4, 32, 16
        base = _fused_tensors(num_experts, hidden, inter)
        split = base["gate_up_proj.weight_global_scale"]
        cases = {
            "1d": torch.arange(1, num_experts + 1, dtype=torch.float32),
            "2d_single": torch.arange(
                1, num_experts + 1, dtype=torch.float32
            ).reshape(num_experts, 1),
            "2d_split": split,
        }
        for kind, scale in cases.items():
            with self.subTest(kind=kind):
                layer = _make_layer(0, num_experts, hidden, inter)
                loaded = list(
                    layer.load_weights([("gate_up_proj.weight_global_scale", scale)])
                )
                self.assertTrue(loaded)
                self.assertEqual(
                    layer.w13_weight_global_scale.shape, (num_experts, 2)
                )
                if kind == "2d_split":
                    expected = scale
                else:
                    expected = scale.reshape(num_experts, 1).expand(-1, 2)
                torch.testing.assert_close(layer.w13_weight_global_scale, expected)

        layer = _make_layer(0, num_experts, hidden, inter)
        with self.assertRaisesRegex(ValueError, "fused gate_up scale must have shape"):
            list(
                layer.load_weights(
                    [
                        (
                            "gate_up_proj.weight_global_scale",
                            torch.ones(num_experts, 3),
                        )
                    ]
                )
            )

    def test_fused_packed_weights_and_global_scales_load_with_tp(self):
        num_experts, hidden, inter = 4, 32, 16
        # Exercise both a power-of-two and an odd expert count so a mistaken
        # expert/projection reshape cannot hide behind symmetric dimensions.
        for expert_count in (4, 3, 5):
            for rank in (0, 1):
                with self.subTest(expert_count=expert_count, rank=rank):
                    layer = _make_layer(rank, expert_count, hidden, inter)
                    tensors = _fused_tensors(expert_count, hidden, inter)
                    for name, tensor in tensors.items():
                        loaded = list(layer.load_weights([(name, tensor)]))
                        self.assertTrue(loaded, name)

                    self.assertEqual(
                        layer.w13_weight_packed.shape,
                        (expert_count, 2 * (inter // 2), hidden // 2),
                    )
                    self.assertEqual(
                        layer.w2_weight_packed.shape,
                        (expert_count, hidden, (inter // 2) // 2),
                    )
                    torch.testing.assert_close(
                        layer.w13_weight_global_scale,
                        tensors["gate_up_proj.weight_global_scale"],
                    )
                    torch.testing.assert_close(
                        layer.w2_weight_global_scale,
                        tensors["down_proj.weight_global_scale"],
                    )
                    gate_up = tensors["gate_up_proj.weight_global_scale"]
                    self.assertEqual(
                        layer.w13_weight_global_scale.shape, gate_up.shape
                    )

                    expected_w13 = torch.cat(
                        [
                            tensors["gate_up_proj.weight_packed"][
                                :, :inter, :
                            ].narrow(1, rank * (inter // 2), inter // 2),
                            tensors["gate_up_proj.weight_packed"][
                                :, inter:, :
                            ].narrow(1, rank * (inter // 2), inter // 2),
                        ],
                        dim=1,
                    )
                    torch.testing.assert_close(
                        layer.w13_weight_packed, expected_w13
                    )
                    expected_w2 = tensors["down_proj.weight_packed"].narrow(
                        2, rank * (inter // 4), inter // 4
                    )
                    torch.testing.assert_close(
                        layer.w2_weight_packed, expected_w2
                    )


if __name__ == "__main__":
    unittest.main()
