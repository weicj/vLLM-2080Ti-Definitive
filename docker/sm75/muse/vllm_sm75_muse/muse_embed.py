# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
from pathlib import Path

import torch
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.utils import set_weight_attrs

gather = ct.CDLL(str(Path(__file__).with_name("embed.so"))).gather_fp4
gather.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int, ct.c_void_p]


class PackedMuseEmbedding(QuantizeMethodBase):
    def create_weights(
        self,
        layer,
        input_size_per_partition,
        output_partition_sizes,
        input_size,
        output_size,
        params_dtype,
        weight_loader,
    ):
        n = sum(output_partition_sizes)
        if input_size_per_partition != 6656 or params_dtype != torch.half:
            raise ValueError("Expected Muse 6656 FP16 activations")
        for name, dtype, shape in [
            ("weight", torch.uint8, (n, 3328)),
            ("weight_scale", torch.float8_e4m3fn, (n, 416)),
            ("weight_scale_2", torch.float32, (1,)),
        ]:
            param = torch.nn.Parameter(
                torch.empty(shape, dtype=dtype), requires_grad=False
            )
            attrs = {"weight_loader": weight_loader}
            if len(shape) == 2:
                attrs.update(output_dim=0, input_dim=1)
            set_weight_attrs(param, attrs)
            layer.register_parameter(name, param)

    def embedding(self, layer, input_):
        ids = input_.long().contiguous()
        out = torch.empty((*ids.shape, 6656), device=ids.device, dtype=torch.float16)
        rc = gather(
            ids.data_ptr(),
            layer.weight.data_ptr(),
            layer.weight_scale.data_ptr(),
            layer.weight_scale_2.data_ptr(),
            out.data_ptr(),
            ids.numel(),
            layer.weight.size(0),
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"NVFP4 embedding gather failed: {rc}")
        return out

    def apply(self, layer, x, bias=None):
        raise NotImplementedError("PackedMuseEmbedding only supports token lookup")
