# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt Muse Glimmer embeddings and vision weights on SM75.

The packed embedding layout follows finty1k0's TP2 implementation in
weicj/vLLM-2080Ti-Definitive#318. Decode only the requested vocabulary rows.
"""

from collections.abc import Iterable, Iterator

import torch

from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.triton_utils import tl, triton


@triton.jit
def _lookup(ids, weights, scales, global_scale, out,
            WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    token = tl.load(ids + row).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < WIDTH
    packed = tl.load(weights + token * (WIDTH // 2) + cols // 2, mask, 0)
    code = ((packed >> (4 * (cols % 2))) & 15).to(tl.uint16)
    # Map E2M1 to the sign and low exponent bits of FP16.
    bits = ((code & 8) << 12) | ((code & 7) << 9)
    values = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    raw = tl.load(scales + token * (WIDTH // 16) + cols // 16, mask, 0)
    # E4M3 block scales are non-negative. SM75 lacks a native FP8 cast.
    scale = ((raw.to(tl.uint16) + 64) << 7).to(tl.uint16).to(tl.float16, bitcast=True)
    factors = tl.where(raw < 8, raw.to(tl.float32) / 512, scale.to(tl.float32))
    values = values * 16384.0 * factors * tl.load(global_scale)
    tl.store(out + row * WIDTH + cols, values, mask)


class PackedMuseEmbedding(QuantizeMethodBase):
    def create_weights(
        self, layer, input_size_per_partition, output_partition_sizes,
        input_size, output_size, params_dtype, weight_loader,
    ):
        rows = sum(output_partition_sizes)
        width = input_size_per_partition
        if width % 16:
            raise ValueError("Muse NVFP4 embeddings require 16-element groups")
        for name, dtype, shape in (
            ("weight", torch.uint8, (rows, width // 2)),
            ("weight_scale", torch.float8_e4m3fn, (rows, width // 16)),
            ("weight_scale_2", torch.float32, (1,)),
        ):
            param = torch.nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            attrs = {"weight_loader": weight_loader}
            if len(shape) == 2:
                attrs.update(output_dim=0, input_dim=1)
            set_weight_attrs(param, attrs)
            layer.register_parameter(name, param)

    def embedding(self, layer, input_):
        width = layer.weight.shape[1] * 2
        out = torch.empty((*input_.shape, width), dtype=layer.params_dtype, device=input_.device)
        if input_.numel():
            _lookup[(input_.numel(), triton.cdiv(width, 512))](
                input_.contiguous(), layer.weight, layer.weight_scale.view(torch.uint8),
                layer.weight_scale_2, out, width, 512,
            )
        return out

    def apply(self, layer, x, bias=None):
        raise NotImplementedError("PackedMuseEmbedding only supports embedding lookup")


def unpack_vision_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Feed the FP16 vision tower one dequantized MXFP8 or NVFP4 matrix at a time."""
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        base, _, field = name.rpartition(".")
        if not name.startswith("model.vision_tower.layers.") or field not in (
            "weight", "weight_scale_inv", "weight_scale", "weight_scale_2"
        ) or (field == "weight" and tensor.dtype not in (torch.uint8, torch.float8_e4m3fn)):
            yield name, tensor
            continue
        parts = pending.setdefault(base, {})
        parts[field] = tensor
        if "weight" not in parts:
            continue
        weight = parts["weight"]
        if "weight_scale_inv" in parts:
            result = dequant_mxfp8_to_bf16(weight, parts["weight_scale_inv"])
        elif "weight_scale" in parts and "weight_scale_2" in parts:
            from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
                dequantize_to_dtype,
            )

            result = dequantize_to_dtype(
                weight.cpu(), parts["weight_scale"].cpu(), parts["weight_scale_2"].cpu(),
                torch.bfloat16, swizzle=False,
            )
        else:
            continue
        del pending[base]
        yield f"{base}.weight", result
    if pending:
        raise ValueError(f"Incomplete Muse NVFP4 vision tensors for {next(iter(pending))}")
