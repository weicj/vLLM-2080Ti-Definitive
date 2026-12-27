# SPDX-License-Identifier: Apache-2.0
"""Check Muse fractional Q4 on the SM75 Humming INT8 path."""

import torch
from humming import dtypes
from vllm.model_executor.layers.quantization.fractional_q4 import (
    MuseGlimmerFractionalQ4Config,
    MuseW4A8LinearMethod,
)
from vllm.model_executor.layers.quantization.humming import (
    HummingLayerQuantizationConfig,
)


@torch.inference_mode()
def check_projection(group_size: int) -> None:
    device = torch.device("cuda")
    dtype = torch.float16
    outputs, groups = 256, 3
    width = groups * group_size
    layer = torch.nn.Module()
    layer.is_fallback = False
    layer.param_dtype = dtype
    layer.input_size_per_partition = width
    layer.output_partition_sizes_sum = outputs
    layer.has_bias = False
    quant_config = MuseGlimmerFractionalQ4Config
    method = MuseW4A8LinearMethod(
        HummingLayerQuantizationConfig(
            weight_schema=quant_config._language_schema(group_size),
            input_schema=quant_config._input_schema(),
            allow_input_schema_fallback=False,
        )
    )

    # Offset the weight rows differently so an omitted correction, a sign
    # error, or an incorrect group mapping changes the projection.
    codes = torch.randint(0, 16, (outputs, width), dtype=torch.uint8, device=device)
    offsets = torch.linspace(-9.5, -6.25, outputs * groups, device=device)
    offsets = offsets.reshape(outputs, groups).to(dtype)
    scales = torch.tensor([0.013, 0.037, 0.079], dtype=dtype, device=device)
    scales = scales.expand(outputs, groups).contiguous()
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    layer.weight = torch.nn.Parameter(packed.view(torch.int32), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scales.clone(), requires_grad=False)
    layer.zero_point = torch.nn.Parameter(-offsets, requires_grad=False)
    method.process_weights_after_loading(layer)
    if getattr(method, "uses_custom_w4a8", False):
        assert layer._w4a8_npad >= outputs
        assert layer._w4a8_codes.dtype == torch.uint8
        assert layer._w4a8_params.dtype == torch.int32
        assert layer.weight.numel() == 0
    else:
        assert method.layer_config.a_dtype == dtypes.int8
        assert method.layer_config.b_dtype == dtypes.uint4

    inputs = torch.randn(8, width, dtype=dtype, device=device)
    inputs[:, :group_size] += 0.5
    inputs[0].zero_()
    scale = (inputs.float().abs().amax(dim=1, keepdim=True) / 127).clamp_min(2.0**-24)
    scale = scale.to(dtype).float()
    activations = (inputs.float() / scale).round().clamp(-127, 127) * scale
    weights = (codes.reshape(outputs, groups, group_size).float() + offsets.float().unsqueeze(-1))
    weights = (weights * scales.float().unsqueeze(-1)).reshape(outputs, width)
    expected = (activations @ weights.T).to(dtype)

    test_stream = torch.cuda.Stream()
    test_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(test_stream):
        output = method.apply(layer, inputs)
    torch.cuda.current_stream().wait_stream(test_stream)
    torch.testing.assert_close(output, expected, rtol=2e-3, atol=2e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = method.apply(layer, inputs)
    graph.replay()
    torch.testing.assert_close(captured, expected, rtol=2e-3, atol=2e-2)


if __name__ == "__main__":
    assert torch.cuda.get_device_capability() == (7, 5)
    torch.manual_seed(602)
    for size in (128, 256):
        check_projection(size)
    print("Muse INT4 W4A8 projection and CUDA Graph checks passed")
