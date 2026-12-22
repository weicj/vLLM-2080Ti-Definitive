# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM75 loader for Muse-Glimmer's fractional Q4 checkpoint format.

The Muse-Glimmer 1.5 INT4 export stores uint4 codes in a byte-oriented
low-nibble-even layout, with fp16 scales and fractional offsets for each
256-element group.  Humming uses the same affine formulation, but expects
int32-packed codes.  This module performs only that storage conversion and
uses Humming SM75 for W4A8 linear layers. A separate group correction
preserves the checkpoint's fractional offsets.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.humming import (
    HummingConfig,
    HummingLayerQuantizationConfig,
    HummingLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.humming.linear import get_live_param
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


@triton.jit
def _quantize_and_sum(
    inputs,
    codes,
    scales,
    group_sums,
    WIDTH: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    PADDED_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    groups = tl.arange(0, PADDED_GROUPS)
    columns = groups[:, None] * GROUP_SIZE + tl.arange(0, GROUP_SIZE)[None, :]
    mask = groups[:, None] < NUM_GROUPS
    values = tl.load(inputs + row * WIDTH + columns, mask, other=0).to(tl.float32)
    amax = tl.max(tl.max(tl.abs(values), 1), 0)
    # Match the recipe's FP16 token scale before rounding the INT8 codes.
    scale = tl.maximum(amax / 127.0, 2.0**-24).to(tl.float16).to(tl.float32)
    integers = tl.extra.cuda.libdevice.rint(values / scale).to(tl.int32)
    integers = tl.minimum(tl.maximum(integers, -127), 127)
    tl.store(codes + row * WIDTH + columns, integers.to(tl.int8), mask)
    tl.store(scales + row, scale)
    sums = tl.sum(integers, 1).to(tl.float32) * scale
    tl.store(group_sums + row * NUM_GROUPS + groups, sums, groups < NUM_GROUPS)


class MuseW4A8LinearMethod(HummingLinearMethod):
    """Dynamic INT8 activation with the original fractional Q4 weight grid."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.is_fallback:
            raise RuntimeError("Muse W4A8 selected an unquantized linear fallback")

        # The loader negates the checkpoint offset for Humming's subtraction.
        # Decompose (q - zp) * scale into (q - 8) * scale and (8 - zp) * scale.
        correction = (8 - layer.zero_point.float()) * layer.weight_scale.float()
        layer.register_buffer("fractional_correction", correction.to(layer.param_dtype))
        output_size, num_groups = correction.shape
        # Eight uint4 zero points of 8 packed into a signed int32.
        packed_zero_point = 0x88888888 - (1 << 32)
        layer.zero_point.data = torch.full(
            (output_size // 8, num_groups),
            packed_zero_point,
            dtype=torch.int32,
            device=correction.device,
        )
        self.weight_schema = replace(self.weight_schema, is_fp_zero_point=False)
        super().process_weights_after_loading(layer)
        if self.layer_config.a_dtype != _hm.dtypes.int8:
            raise RuntimeError(f"Expected Humming INT8, got {self.layer_config.a_dtype}")
        # INT8 MMA accumulates in INT32 even when FP16 accumulation is
        # requested for other Humming linear layers.
        compute_config = json.loads(self.compute_config)
        compute_config["use_f16_accum"] = False
        self.compute_config = json.dumps(compute_config)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs = x.reshape(-1, x.size(-1)).contiguous()
        rows, width = inputs.shape
        if rows == 0:
            return x.new_empty((*x.shape[:-1], layer.output_partition_sizes_sum))

        group_size = self.weight_schema.weight_scale_group_size
        num_groups = width // group_size
        codes = torch.empty_like(inputs, dtype=torch.int8)
        scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
        group_sums = torch.empty((rows, num_groups), dtype=x.dtype, device=x.device)
        _quantize_and_sum[(rows,)](
            inputs,
            codes,
            scales,
            group_sums,
            width,
            num_groups,
            triton.next_power_of_2(num_groups),
            group_size,
            num_warps=4,
            enable_fp_fusion=False,
        )
        result = _hm.humming_forward(
            self.layer_config,
            inputs=codes,
            input_scale=scales,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            zero_point=layer.zero_point,
            bias=get_live_param(layer, "bias" if bias is not None else "zero_bias"),
            locks=self.locks,
            compute_config=self.compute_config,
        )
        result = torch.addmm(result, group_sums, layer.fractional_correction.T)
        return result.view(*x.shape[:-1], result.size(-1))


class MuseGlimmerFractionalQ4Config(HummingConfig):
    """Quantization config for Muse-Glimmer-1.5-30B-INT4."""

    @classmethod
    def get_name(cls):
        return "fractional_q4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        # The surrounding model runs in FP16. Quantized linear inputs use INT8.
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
        return _hm.HummingInputSchema(
            a_dtype=_hm.dtypes.int8,
            input_quant_mode=_hm.InputQuantizationMode.DynamicToken,
        )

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
            return MuseW4A8LinearMethod(
                HummingLayerQuantizationConfig(
                    weight_schema=self._language_schema(group_size),
                    input_schema=self._input_schema(),
                    allow_input_schema_fallback=False,
                )
            )
        return None
