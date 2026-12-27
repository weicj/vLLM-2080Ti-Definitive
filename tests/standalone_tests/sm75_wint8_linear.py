# SPDX-License-Identifier: Apache-2.0
"""vLLM Humming W8A8 integration checks for the generic SM75 INT8 backend."""

from __future__ import annotations

import os

import torch
from humming.schema.compressed_tensors import (
    CompressedTensorsInputSchema,
    CompressedTensorsWeightSchema,
)
from humming.schema.humming import HummingInputSchema
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.humming import (
    HummingConfig,
    HummingLayerQuantizationConfig,
    HummingLinearMethod,
)
from vllm.model_executor.layers.quantization.sm75_wint8 import (
    Sm75Wint8Config,
    Sm75Wint8LinearMethod,
    _schemas_supported,
)
from vllm_sm75_wint8 import ops as wint8_ops


def _qcfg(
    strategy: str,
    group_size: int | None,
    *,
    fmt: str = "int-quantized",
    num_bits: int = 8,
):
    ws = CompressedTensorsWeightSchema(
        quant_method="compressed-tensors",
        format=fmt,
        type="int",
        num_bits=num_bits,
        strategy=strategy,
        symmetric=True,
        group_size=group_size,
    )
    ins = CompressedTensorsInputSchema(
        quant_method="compressed-tensors",
        format="int-quantized",
        type="int",
        num_bits=8,
        dynamic=True,
        group_size=0,
        symmetric=True,
    )
    return HummingLayerQuantizationConfig(
        weight_schema=ws,
        input_schema=ins,
        allow_input_schema_fallback=False,
    )


def _make_layer(n, k, strategy, gs, *, bias=False, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    layer = torch.nn.Module()
    layer.is_fallback = False
    layer.param_dtype = torch.float16
    layer.input_size_per_partition = k
    layer.input_size = k
    layer.output_size = n
    layer.output_partition_sizes_sum = n
    layer.output_partition_sizes = [n]
    layer.has_bias = bias
    codes = torch.randint(
        -128, 128, (n, k), dtype=torch.int8, device="cuda", generator=gen
    )
    if strategy == "group":
        groups = (k + gs - 1) // gs
        scales = (
            torch.rand((n, groups), device="cuda", generator=gen) * 0.02 + 0.001
        ).to(torch.float16)
    elif strategy == "tensor":
        scales = (torch.rand((1,), device="cuda", generator=gen) * 0.02 + 0.001).to(
            torch.float16
        )
    else:
        scales = (
            torch.rand((n, 1), device="cuda", generator=gen) * 0.02 + 0.001
        ).to(torch.float16)
    layer.weight = torch.nn.Parameter(codes, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
    if bias:
        layer.bias = torch.nn.Parameter(
            torch.randn(n, device="cuda", generator=gen).to(torch.float16) * 0.1,
            requires_grad=False,
        )
    return layer, codes, scales


def _reference(codes, scales, x, strategy, gs, bias, *, act_scales=None):
    n, k = codes.shape
    groups = 1 if strategy != "group" else (k + gs - 1) // gs
    sc = scales.double()
    if strategy == "tensor":
        sc = sc.reshape(1, 1).expand(n, 1)
    elif strategy == "channel":
        sc = sc.reshape(n, 1)
    elif sc.shape[1] == 1 and groups > 1:
        sc = sc.expand(n, groups)
    if groups == 1:
        w = codes.double() * sc
    else:
        padded = torch.zeros(
            (n, groups * gs), dtype=torch.float64, device=codes.device
        )
        padded[:, :k] = codes.double()
        w = (padded.view(n, groups, gs) * sc.unsqueeze(-1)).reshape(n, groups * gs)
        w = w[:, :k]
    xf = x.float()
    torch_scale = (xf.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-30)
    if act_scales is None:
        scale = torch_scale
    else:
        scale = act_scales.reshape(-1, 1)
        # The CUDA division can differ from PyTorch by one FP32 ULP; tie cases
        # then flip one activation code, so use the operator's exact scale.
        torch.testing.assert_close(scale, torch_scale, rtol=2e-5, atol=1e-7)
    q = torch.round(xf * (1.0 / scale)).clamp(-127, 127).to(torch.int8)
    act = q.double() * scale.double()
    out = act @ w.T
    if bias is not None:
        out = out + bias.double().unsqueeze(0)
    return out.to(torch.float16)


def check_linear(n, k, strategy, gs, *, m, bias, seed):
    layer, codes, scales = _make_layer(n, k, strategy, gs, bias=bias, seed=seed)
    method = Sm75Wint8LinearMethod(_qcfg(strategy, gs if strategy == "group" else None))
    method.process_weights_after_loading(layer)
    assert method.uses_sm75_wint8, (strategy, gs)
    assert layer.weight.numel() == 0
    assert layer._sm75_wint8_codes.dtype == torch.uint8
    assert layer._sm75_wint8_params.dtype == torch.float32
    x = torch.randn((m, k), dtype=torch.float16, device="cuda")
    bias_arg = layer.bias if bias else None
    out = method.apply(layer, x, bias_arg)
    act_scales = (
        wint8_ops.quantize_activations(x, gs if strategy == "group" else 0).scales
        if m > 0
        else None
    )
    expected = _reference(
        codes, scales, x, strategy, gs, bias_arg, act_scales=act_scales
    )
    torch.testing.assert_close(
        out, expected, rtol=2e-3, atol=2e-2,
        msg=lambda msg: f"{strategy} gs={gs} m={m} bias={bias}: {msg}",
    )
    return out


class _FakeLinear(LinearBase):
    def __init__(self, k, n):
        torch.nn.Module.__init__(self)
        self.input_size = k
        self.input_size_per_partition = k
        self.output_size = n
        self.output_partition_sizes = [n]


def check_dispatch():
    full_config = {
        "quant_method": "compressed-tensors",
        "format": "int-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 8,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "channel",
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "token",
                    "dynamic": True,
                },
            }
        },
        "ignore": ["lm_head"],
    }
    layer = _FakeLinear(256, 128)
    os.environ.pop("VLLM_SM75_WINT8_LINEAR", None)
    cfg = HummingConfig.from_config(full_config)
    # Default auto keeps existing W8A8 Humming routes unchanged.
    method = cfg.get_quant_method(layer, "model.layers.0.mlp.down_proj")
    assert type(method) is HummingLinearMethod
    os.environ["VLLM_SM75_WINT8_LINEAR"] = "force"
    try:
        method = cfg.get_quant_method(layer, "model.layers.0.mlp.down_proj")
        assert isinstance(method, Sm75Wint8LinearMethod)
    finally:
        os.environ.pop("VLLM_SM75_WINT8_LINEAR", None)
    os.environ["VLLM_SM75_WINT8_LINEAR"] = "off"
    try:
        method = cfg.get_quant_method(layer, "model.layers.0.mlp.down_proj")
        assert type(method) is HummingLinearMethod
        assert isinstance(
            cfg.get_quant_method(layer, "lm_head"), UnquantizedLinearMethod
        )
        assert isinstance(
            Sm75Wint8Config.from_config(full_config).get_quant_method(
                layer, "model.layers.0.mlp.down_proj"
            ),
            Sm75Wint8LinearMethod,
        )
    finally:
        os.environ.pop("VLLM_SM75_WINT8_LINEAR", None)

    # Default auto promotes W4 pack-quantized layers; off and explicit opt-in
    # routes still behave as before.
    w4_config = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "channel",
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "token",
                    "dynamic": True,
                },
            }
        },
        "ignore": ["lm_head"],
    }
    w4cfg = HummingConfig.from_config(w4_config)
    method = w4cfg.get_quant_method(layer, "model.layers.0.mlp.down_proj")
    assert isinstance(method, Sm75Wint8LinearMethod)
    os.environ["VLLM_SM75_WINT8_LINEAR"] = "off"
    try:
        method = w4cfg.get_quant_method(layer, "model.layers.0.mlp.down_proj")
        assert type(method) is HummingLinearMethod
        assert isinstance(
            Sm75Wint8Config.from_config(w4_config).get_quant_method(
                layer, "model.layers.0.mlp.down_proj"
            ),
            Sm75Wint8LinearMethod,
        )
    finally:
        os.environ.pop("VLLM_SM75_WINT8_LINEAR", None)


def _make_w4_layer(n, k, strategy, gs, *, bias=False, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    layer = torch.nn.Module()
    layer.is_fallback = False
    layer.param_dtype = torch.float16
    layer.input_size_per_partition = k
    layer.input_size = k
    layer.output_size = n
    layer.output_partition_sizes_sum = n
    layer.output_partition_sizes = [n]
    layer.has_bias = bias
    signed = torch.randint(
        -8, 8, (n, k), dtype=torch.int8, device="cuda", generator=gen
    )
    unsigned = (signed.to(torch.int32) + 8).reshape(n, k // 8, 8)
    shifts = torch.arange(8, dtype=torch.int32, device="cuda") * 4
    packed = (unsigned << shifts).sum(dim=-1, dtype=torch.int32).contiguous()
    if strategy == "group":
        groups = (k + gs - 1) // gs
        scales = (
            torch.rand((n, groups), device="cuda", generator=gen) * 0.02 + 0.001
        ).to(torch.float16)
    elif strategy == "tensor":
        scales = (torch.rand((1,), device="cuda", generator=gen) * 0.02 + 0.001).to(
            torch.float16
        )
    else:
        scales = (
            torch.rand((n, 1), device="cuda", generator=gen) * 0.02 + 0.001
        ).to(torch.float16)
    layer.weight_packed = torch.nn.Parameter(packed, requires_grad=False)
    layer.weight_shape = torch.nn.Parameter(
        torch.tensor([n, k], dtype=torch.int64, device="cuda"), requires_grad=False
    )
    layer.weight = torch.nn.Parameter(
        torch.tensor(0, dtype=torch.int64, device="cuda"), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
    if bias:
        layer.bias = torch.nn.Parameter(
            torch.randn(n, device="cuda", generator=gen).to(torch.float16) * 0.1,
            requires_grad=False,
        )
    return layer, signed, scales


def _reference_w4(signed, scales, x, strategy, gs, bias):
    n, k = signed.shape
    groups = 1 if strategy != "group" else (k + gs - 1) // gs
    sc = scales.double()
    if strategy == "tensor":
        sc = sc.reshape(1, 1).expand(n, 1)
    elif strategy == "channel":
        sc = sc.reshape(n, 1)
    elif sc.shape[1] == 1 and groups > 1:
        sc = sc.expand(n, groups)
    if groups == 1:
        w = signed.double() * sc
    else:
        padded = torch.zeros(
            (n, groups * gs), dtype=torch.float64, device=signed.device
        )
        padded[:, :k] = signed.double()
        w = (padded.view(n, groups, gs) * sc.unsqueeze(-1)).reshape(n, groups * gs)
        w = w[:, :k]
    xf = x.float()
    scale = (xf.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-30)
    q = torch.round(xf * (1.0 / scale)).clamp(-127, 127).to(torch.int8)
    out = (q.double() * scale.double()) @ w.T
    if bias is not None:
        out = out + bias.double().unsqueeze(0)
    return out.to(torch.float16)


def check_w4_linear(n, k, strategy, gs, *, m, bias, seed):
    layer, signed, scales = _make_w4_layer(n, k, strategy, gs, bias=bias, seed=seed)
    method = Sm75Wint8LinearMethod(
        _qcfg(strategy, gs if strategy == "group" else None, fmt="pack-quantized", num_bits=4)
    )
    method.process_weights_after_loading(layer)
    assert method.uses_sm75_wint8, (strategy, gs)
    assert layer._sm75_wint8_codes.dtype == torch.uint8
    assert not layer._sm75_wint8_is_w8
    assert layer.weight_packed.numel() == 0
    x = torch.randn((m, k), dtype=torch.float16, device="cuda")
    bias_arg = layer.bias if bias else None
    out = method.apply(layer, x, bias_arg)
    expected = _reference_w4(signed, scales, x, strategy, gs, bias_arg)
    torch.testing.assert_close(
        out, expected, rtol=2e-3, atol=2e-2,
        msg=lambda msg: f"W4 {strategy} gs={gs} m={m} bias={bias}: {msg}",
    )


def check_humming_parity():
    n, k, m = 192, 512, 33
    layer, codes, scales = _make_layer(n, k, "channel", 0, bias=True, seed=7)
    sm75 = Sm75Wint8LinearMethod(_qcfg("channel", None))
    sm75.process_weights_after_loading(layer)
    x = torch.randn((m, k), dtype=torch.float16, device="cuda")
    out = sm75.apply(layer, x, layer.bias)
    ref = _reference(codes, scales, x, "channel", 0, layer.bias)
    torch.testing.assert_close(out, ref, rtol=2e-3, atol=2e-2)
    # Compare against upstream Humming on the same tensors.
    layer_h, _, _ = _make_layer(n, k, "channel", 0, bias=True, seed=7)
    humming = HummingLinearMethod(_qcfg("channel", None))
    humming.process_weights_after_loading(layer_h)
    out_h = humming.apply(layer_h, x, layer_h.bias)
    torch.testing.assert_close(out, out_h, rtol=5e-3, atol=5e-2)
    print(
        "Humming parity max abs diff:",
        (out.float() - out_h.float()).abs().max().item(),
    )
    # Inference tensors have no version counter; the activation-quant cache
    # must still work and be reusable for consecutive layers with the same x.
    with torch.inference_mode():
        x_inf = torch.randn((m, k), dtype=torch.float16, device="cuda")
        out_a = sm75.apply(layer, x_inf, layer.bias)
        out_b = sm75.apply(layer, x_inf, layer.bias)
        ref_inf = _reference(codes, scales, x_inf, "channel", 0, layer.bias)
        torch.testing.assert_close(out_a, ref_inf, rtol=2e-3, atol=2e-2)
        torch.testing.assert_close(out_b, ref_inf, rtol=2e-3, atol=2e-2)


def check_schema_gate():
    assert _schemas_supported(_qcfg("channel", None))
    assert _schemas_supported(_qcfg("group", 64))
    assert _schemas_supported(_qcfg("group", 64, fmt="pack-quantized", num_bits=4))
    assert _schemas_supported(_qcfg("channel", None, fmt="pack-quantized", num_bits=4))
    # A16 input schema must not be promoted to INT8.
    a16 = HummingLayerQuantizationConfig(
        weight_schema=_qcfg("channel", None).weight_schema,
        input_schema=HummingInputSchema(),
        allow_input_schema_fallback=False,
    )
    assert not _schemas_supported(a16)
    # Groupwise INT8 activation scaling is outside this pass.
    group_act = CompressedTensorsInputSchema(
        quant_method="compressed-tensors",
        format="int-quantized",
        type="int",
        num_bits=8,
        dynamic=True,
        group_size=128,
        symmetric=True,
    )
    gcfg = HummingLayerQuantizationConfig(
        weight_schema=_qcfg("channel", None).weight_schema,
        input_schema=group_act,
        allow_input_schema_fallback=False,
    )
    assert not _schemas_supported(gcfg)
    assert Sm75Wint8Config.get_name() == "sm75_wint8"


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    torch.manual_seed(4242)
    check_schema_gate()
    check_dispatch()
    for strategy, gs in (("channel", 0), ("group", 32), ("group", 64), ("group", 128), ("group", 256), ("tensor", 0)):
        for m in (0, 1, 7, 33, 129):
            for bias in (False, True):
                check_linear(97, 320, strategy, gs, m=m, bias=bias, seed=m + gs)
    for strategy, gs in (("channel", 0), ("group", 64), ("group", 256), ("tensor", 0)):
        for m in (0, 1, 9, 65):
            for bias in (False, True):
                check_w4_linear(96, 320, strategy, gs, m=m, bias=bias, seed=m + gs + 100)
    check_humming_parity()
    print("SM75 W8A8/W4A8 vLLM integration checks passed")
