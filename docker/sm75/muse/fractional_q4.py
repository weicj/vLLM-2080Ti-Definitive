# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM75 loader for Muse-Glimmer's fractional Q4 checkpoint format.

The Muse-Glimmer 1.5 INT4 export stores uint4 codes in a byte-oriented
low-nibble-even layout, with fp16 scales and fractional offsets for each
256-element group.  Humming uses the same affine formulation, but expects
int32-packed codes.  This module performs only that storage conversion and
leaves the dequantization and GEMM to the Humming SM75 kernels.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.humming import (
    HummingConfig,
    HummingLayerQuantizationConfig,
    HummingLinearMethod,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.parameter import ModelWeightParameter

import vllm.utils.humming as _hm


class MuseFractionalEmbeddingMethod(QuantizeMethodBase):
    """Packed embedding lookup for model.language_model.embed_tokens."""

    requires_device_loading = False

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        rows = output_partition_sizes[0]
        loader = extra_weight_attrs["weight_loader"]

        def make_parameter(
            name: str,
            shape: tuple[int, ...],
            dtype: torch.dtype,
        ) -> ModelWeightParameter:
            parameter = ModelWeightParameter(
                data=torch.empty(shape, dtype=dtype),
                output_dim=0,
                input_dim=1,
                weight_loader=loader,
            )
            parameter.param_name = name
            return parameter

        layer.weight = make_parameter(
            "weight",
            (rows, input_size_per_partition // 2),
            torch.uint8,
        )
        layer.weight_scale = make_parameter(
            "weight_scale",
            (rows, input_size_per_partition // 256),
            params_dtype,
        )
        layer.zero_point = make_parameter(
            "zero_point",
            (rows, input_size_per_partition // 256),
            params_dtype,
        )

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        indices = input_.reshape(-1)
        packed = layer.weight.index_select(0, indices)
        even = packed & 0x0F
        odd = packed >> 4
        hidden_size = packed.shape[-1] * 2
        codes = torch.stack((even, odd), dim=-1)
        scales = layer.weight_scale.index_select(0, indices).float()
        offsets = layer.zero_point.index_select(0, indices).float()
        groups = scales.shape[-1]
        group_size = hidden_size // groups
        output = (codes.reshape(indices.numel(), groups, group_size).float()
                  + offsets.unsqueeze(-1)) * scales.unsqueeze(-1)
        return output.reshape(*input_.shape, hidden_size).to(layer.params_dtype)

    def apply(self, layer: torch.nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("MuseFractionalEmbeddingMethod.apply is not used")


class MuseGlimmerFractionalQ4Config(HummingConfig):
    """Quantization config for Muse-Glimmer-1.5-30B-INT4."""

    @classmethod
    def get_name(cls):
        return "fractional_q4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        # Fractional zero points are not accepted by Humming's INT8 input
        # path on SM75.  FP16 is the exact supported activation path.
        return [torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MuseGlimmerFractionalQ4Config":
        return cls(full_config=config)

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg: dict[str, Any], user_quant, hf_config=None
    ):
        # The checkpoint declares fractional_q4 directly. It does not need
        # an override of another quantization method.
        return None

    @staticmethod
    def _input_schema():
        # The checkpoint QAT recipe records dynamic INT8 activations.  Humming
        # rejects fractional zero points with that operand type on SM75, so use
        # the exact FP16-weight path until an SM75-compatible INT8 kernel exists.
        return _hm.HummingInputSchema(a_dtype=_hm.dtypes.float16)

    @staticmethod
    def _language_schema(group_size: int):
        # Keep the optional Humming package lazy during quantization detection
        # for unrelated model families.
        class MuseFractionalWeightSchema(_hm.HummingWeightSchema):
            def process_loaded_weight(
                self, tensor: torch.Tensor, name: str
            ) -> torch.Tensor:
                if name == "weight":
                    if tensor.dtype != torch.uint8:
                        raise TypeError(
                            f"Muse fractional_q4 weights must be uint8, got {tensor.dtype}"
                        )
                    return tensor.contiguous().view(torch.int32)
                if name == "zero_point":
                    # Muse adds offsets, while Humming subtracts zero points.
                    tensor = -tensor
                if name in ("weight_scale", "zero_point"):
                    # TP4 shards the 19,968-wide MLP into 4,992-wide pieces.
                    # Replicate the group parameters at the TP boundaries.
                    return tensor.repeat_interleave(
                        256 // self.weight_scale_group_size, -1
                    )
                return tensor

        return MuseFractionalWeightSchema(
            b_dtype=_hm.dtypes.uint4,
            bs_dtype=_hm.dtypes.float16,
            weight_scale_group_size=group_size,
            has_zero_point=True,
            is_fp_zero_point=True,
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, VocabParallelEmbedding) and not isinstance(
            layer, ParallelLMHead
        ):
            if prefix.endswith("embed_tokens"):
                return MuseFractionalEmbeddingMethod()
            return None
        if isinstance(layer, LinearBase) and prefix.endswith(".kernel_projection"):
            # DFlash2 convolution projections are stored in BF16.
            return UnquantizedLinearMethod()
        if isinstance(layer, (LinearBase, ParallelLMHead)):
            partition_size = getattr(layer, "input_size_per_partition", layer.input_size)
            group_size = 256 if partition_size % 256 == 0 else 128
            return HummingLinearMethod(
                HummingLayerQuantizationConfig(
                    weight_schema=self._language_schema(group_size),
                    input_schema=self._input_schema(),
                )
            )
        return None
