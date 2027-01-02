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
import os
import weakref
from dataclasses import replace
from typing import Any

import torch
import triton
import triton.language as tl
from vllm.distributed import tensor_model_parallel_all_reduce
try:
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )
except ImportError:  # CPU/stub test harness without vllm.forward_context.
    def is_forward_context_available() -> bool:
        return False

    def get_forward_context():
        raise RuntimeError("vLLM forward context is unavailable")
from vllm.model_executor.layers.linear import (
    LinearBase,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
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
from vllm.logger import init_logger

_MUSE_LOGGER = init_logger(__name__)

try:
    from vllm_sm75_muse import w4a8 as _muse_w4a8
except Exception:  # Keep the Humming fallback when the experimental .so is absent.
    _muse_w4a8 = None

# Reuse the quantized activation workspace when two projections consume the
# exact same tensor in the same forward (Muse computes qkv_proj and
# output_gate_proj from the same hidden_states).  The weakref + version +
# workspace pointer checks keep this safe across allocation reuse, in-place
# mutation and CUDA graph capture.  Inference tensors do not expose a version
# counter; they are reused only within the current vLLM forward context and
# only for the explicit qkv_proj/output_gate_proj sibling pair, without
# raising version-counter exceptions.
_LAST_QUANT = None
_QUANT_GEN = 0
_LAST_FORWARD_CONTEXT_REF = None
_FORWARD_GEN = 0


def _is_inference_tensor(tensor) -> bool:
    """Return whether ``tensor`` is an inference tensor.

    Inference tensors do not have a version counter.  Check this without
    touching ``_version`` so inference-mode forwards do not raise and catch a
    Python exception on every projection.
    """
    checker = getattr(tensor, "is_inference", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:
            return False
    torch_module = globals().get("torch")
    checker = getattr(torch_module, "is_inference", None)
    if callable(checker):
        try:
            return bool(checker(tensor))
        except Exception:
            return False
    return False


def _inference_reuse_pair(cached_layer, layer) -> bool:
    """Allow inference-tensor reuse only for the immutable qkv/gate pair."""
    if cached_layer is None or layer is None or cached_layer is layer:
        return False
    p1 = getattr(cached_layer, "prefix", "")
    p2 = getattr(layer, "prefix", "")
    if not isinstance(p1, str) or not isinstance(p2, str):
        return False
    parent1, _, leaf1 = p1.rpartition(".")
    parent2, _, leaf2 = p2.rpartition(".")
    return bool(parent1) and parent1 == parent2 and {
        leaf1, leaf2
    } == {"qkv_proj", "output_gate_proj"}


def _tensor_version(tensor) -> int | None:
    """Return the autograd version counter, or None when unavailable."""
    if _is_inference_tensor(tensor):
        return None
    try:
        return int(tensor._version)
    except Exception:
        return None


def _forward_generation() -> int | None:
    """Return a token scoped to the active vLLM forward context.

    ``set_forward_context`` creates a fresh ``ForwardContext`` for every model
    forward (including target and speculator forwards).  Inference tensors
    have no version counter, so their cache reuse is additionally keyed by
    this per-forward token: an in-place update of the same tensor object after
    the forward completes cannot reuse a stale quantized activation.  Outside
    a vLLM forward context, inference tensors are treated as uncacheable.
    """
    global _LAST_FORWARD_CONTEXT_REF, _FORWARD_GEN
    if not is_forward_context_available():
        return None
    context = get_forward_context()
    last_ref = _LAST_FORWARD_CONTEXT_REF
    if last_ref is None or last_ref() is not context:
        _LAST_FORWARD_CONTEXT_REF = weakref.ref(context)
        _FORWARD_GEN += 1
    return _FORWARD_GEN


def _tensor_version_key(tensor) -> tuple[str, int | None]:
    """Build a cache key for in-place-change detection.

    Inference-mode tensors are intentionally reusable only within the active
    vLLM forward context and only when the cached/current layers are the
    explicit Muse qkv_proj/output_gate_proj sibling pair.  A new forward gets a
    fresh token, and missing forward context makes inference keys
    uncacheable.  Other tensors without a readable version counter remain
    conservative misses.
    """
    if _is_inference_tensor(tensor):
        token = _forward_generation()
        if token is None:
            return ("unknown", None)
        return ("inference", token)
    try:
        return ("version", int(tensor._version))
    except Exception:
        return ("unknown", None)


def _invalidate_quant_cache() -> None:
    global _LAST_QUANT, _QUANT_GEN
    _LAST_QUANT = None
    _QUANT_GEN += 1


def _w4a8_fused_peer_allowed() -> bool:
    value = os.getenv("VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED", "")
    return value.strip().lower() in {"1", "true", "yes"}


def _cache_environment(x) -> tuple[int, bool]:
    cuda = getattr(globals().get("torch"), "cuda", None)
    if cuda is None:
        return 0, False
    capturing = bool(cuda.is_current_stream_capturing())
    stream = int(cuda.current_stream(x.device).cuda_stream)
    return stream, capturing


def _workspace_generation() -> int:
    ops = globals().get("_muse_w4a8")
    getter = getattr(ops, "workspace_generation", None)
    return int(getter()) if callable(getter) else 0


def _quant_cache_matches(x, inputs, rows, width, layer=None):
    cache = _LAST_QUANT
    if cache is None or cache["gen"] != _QUANT_GEN:
        return None
    if cache.get("device") != x.device:
        return None
    # Any in-place change to a versioned tensor must not hit the cache.
    # Inference tensors have no version counter; for them the identity,
    # pointer, forward-token, explicit qkv/gate pair and workspace-generation
    # checks guard the same-forward reuse.
    x_version = _tensor_version_key(x)
    if x_version[0] == "unknown" or cache.get("x_version") != x_version:
        return None
    inputs_version = _tensor_version_key(inputs)
    if inputs_version[0] == "unknown" or cache.get("inputs_version") != inputs_version:
        return None
    if cache["x"]() is not x:
        return None
    if inputs.data_ptr() != cache["ptr"] or x.data_ptr() != cache["ptr"]:
        return None
    if x.shape != cache["x_shape"] or x.stride() != cache["x_stride"]:
        return None
    if x.dtype != cache["dtype"]:
        return None
    if (rows, width) != cache["shape"]:
        return None
    stream, capturing = _cache_environment(x)
    if cache.get("stream") != stream or cache.get("capturing") != capturing:
        return None
    if cache.get("ws_gen") != _workspace_generation():
        return None
    if x_version[0] == "inference":
        cached_layer_ref = cache.get("layer")
        cached_layer = (
            cached_layer_ref() if cached_layer_ref is not None else None
        )
        if not _inference_reuse_pair(cached_layer, layer):
            return None
    elif layer is not None:
        layer_ref = cache.get("layer")
        if layer_ref is None or layer_ref() is None or layer_ref() is layer:
            return None
    return cache


def _workspace_matches(cache, x, codes, sums, scales) -> bool:
    return not (
        codes.shape != cache.get("codes_shape")
        or sums.shape != cache.get("sums_shape")
        or scales.shape != cache.get("scales_shape")
        or codes.dtype != cache.get("codes_dtype")
        or sums.dtype != cache.get("sums_dtype")
        or scales.dtype != cache.get("scales_dtype")
        or codes.device != x.device
        or sums.device != x.device
        or scales.device != x.device
        or codes.data_ptr() != cache["codes_ptr"]
        or sums.data_ptr() != cache["sums_ptr"]
        or scales.data_ptr() != cache["scales_ptr"]
    )


def _try_reuse_quant(x, inputs, rows, width, codes, sums, scales, *, layer=None) -> bool:
    cache = _quant_cache_matches(x, inputs, rows, width, layer=layer)
    if cache is None:
        return False
    return _workspace_matches(cache, x, codes, sums, scales)


def _reuse_quant_workspace(x, inputs, rows, width, layer=None):
    cache = _quant_cache_matches(x, inputs, rows, width, layer=layer)
    if cache is None:
        return None
    codes = cache.get("codes")
    sums = cache.get("sums")
    scales = cache.get("scales")
    if codes is None or sums is None or scales is None:
        return None
    if not _workspace_matches(cache, x, codes, sums, scales):
        return None
    return codes, sums, scales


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

    def __init__(self, quant_config: HummingLayerQuantizationConfig) -> None:
        super().__init__(quant_config)
        self.uses_custom_w4a8 = False
        self._row_parallel = False
        self.handles_tp_allreduce = False
        self._peer_comm = None
        self._peer_tried = False

    def _try_repack_custom(self, layer: torch.nn.Module) -> bool:
        if _muse_w4a8 is None:
            return False
        k = layer.input_size_per_partition
        n = layer.output_partition_sizes_sum
        group_size = self.weight_schema.weight_scale_group_size
        if (
            k < 256
            or k % 256 != 0
            or group_size != 256
            or layer.param_dtype != torch.float16
        ):
            return False
        if getattr(layer, "has_bias", False) or getattr(layer, "is_fallback", False):
            return False
        for name in ("bias", "zero_bias"):
            live = get_live_param(layer, name)
            if live is not None and live.numel() > 0:
                return False
        weight = layer.weight
        scale = layer.weight_scale
        zp = layer.zero_point
        if weight is None or scale is None or zp is None:
            return False
        if not weight.is_cuda:
            return False
        if scale.shape != (n, k // 256) or zp.shape != (n, k // 256):
            raise RuntimeError(
                f"Unexpected Muse W4A8 param shapes: scale={tuple(scale.shape)} "
                f"zero_point={tuple(zp.shape)} expected {(n, k // 256)}"
            )
        if weight.numel() * weight.element_size() != n * (k // 2):
            raise RuntimeError(
                f"Unexpected Muse W4A8 packed weight bytes: "
                f"{weight.numel() * weight.element_size()} expected {n * (k // 2)}"
            )
        device = weight.device
        with torch.cuda.device(device):
            packed = weight.contiguous()
            scales = scale.contiguous()
            offsets = (-zp).contiguous()
            npad = _muse_w4a8.padded_n(n)
            codes = torch.empty(
                (k // 64) * npad * 32, dtype=torch.uint8, device=device
            )
            params = torch.empty(
                (k // 256) * npad, dtype=torch.int32, device=device
            )
            stream = torch.cuda.current_stream(device).cuda_stream
            _muse_w4a8.repack_weights(
                packed, scales, offsets, codes, params, n, npad, k, stream
            )
            torch.cuda.current_stream(device).synchronize()
        _invalidate_quant_cache()
        layer.register_buffer("_w4a8_codes", codes)
        layer.register_buffer("_w4a8_params", params)
        layer._w4a8_npad = npad
        layer._w4a8_n = n
        layer._w4a8_k = k
        layer.weight = torch.nn.Parameter(
            torch.empty(0, dtype=torch.uint8, device=device), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.empty(0, dtype=torch.float16, device=device), requires_grad=False
        )
        layer.zero_point = torch.nn.Parameter(
            torch.empty(0, dtype=torch.float16, device=device), requires_grad=False
        )
        return True

    def _try_peer_pipeline(
        self,
        layer: torch.nn.Module,
        codes: torch.Tensor,
        sums: torch.Tensor,
        scales: torch.Tensor,
        out: torch.Tensor,
        rows: int,
        n: int,
        width: int,
        stream: int,
    ) -> bool:
        # Cheap row/shape rejection first: eager decode layers should not read
        # environment switches or query CUDA capture state only to bail out.
        if rows < 128 or rows > 2048 or n > 8192:
            return False
        if _muse_w4a8 is None:
            return False
        if not _muse_w4a8._peer_pipeline_allowed():
            return False
        fuse_reduce = bool(getattr(layer, "_muse_fuse_reduce", False))
        if fuse_reduce and not _w4a8_fused_peer_allowed():
            # The fused consumer waits on peer flags without a paired
            # non-fused wait and there is no GPU-validated watchdog yet; only
            # use it when explicitly trusted.
            fuse_reduce = False
        min_rows = 128 if fuse_reduce else 512
        if rows < min_rows:
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        if self._peer_comm is None and not self._peer_tried:
            self._peer_tried = True
            try:
                from vllm.distributed.parallel_state import get_tp_group

                tp_group = get_tp_group()
                if (
                    tp_group is not None
                    and int(tp_group.world_size) == 2
                ):
                    local_error = None
                    cu = 0
                    device_idx = 0
                    try:
                        cu = int(torch.cuda.current_device())
                        device_idx = int(
                            out.device.index
                            if out.device.index is not None
                            else cu
                        )
                    except Exception as exc:
                        local_error = exc
                    # exchange_tp_peer_device coordinates device eligibility,
                    # the ordinal exchange, and post-exchange validation over
                    # the TP CPU subgroup.  Do not locally skip because one
                    # rank sees a different number of CUDA devices.
                    peer_dev = _muse_w4a8.exchange_tp_peer_device(
                        cu,
                        device=device_idx,
                        tp_group=tp_group,
                        local_error=local_error,
                    )
                    self._peer_comm = _muse_w4a8.get_peer_comm(
                        device_idx,
                        cu,
                        peer_dev,
                        tp_group=tp_group,
                    )
            except Exception:
                self._peer_comm = None
        comm = self._peer_comm
        if comm is None or not comm.fits(rows, n):
            return False
        if fuse_reduce and getattr(comm, "fused_supported", False):
            layer._w4a8_pending = comm.run_fused(
                layer,
                codes,
                sums,
                scales,
                out,
                rows,
                n,
                width,
                layer._w4a8_npad,
                stream,
            )
        else:
            layer._w4a8_pending = None
            comm.run(
                layer,
                codes,
                sums,
                scales,
                out,
                rows,
                n,
                width,
                layer._w4a8_npad,
                stream,
            )
        return True

    def _apply_custom(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        inputs = x.reshape(-1, x.size(-1))
        if not inputs.is_contiguous():
            inputs = inputs.contiguous()
        rows, width = inputs.shape
        n = layer._w4a8_n
        if rows == 0:
            return x.new_empty((*x.shape[:-1], n))
        if inputs.dtype != torch.float16:
            raise ValueError(f"Muse W4A8 requires FP16 input, got {inputs.dtype}")
        if width != layer._w4a8_k:
            raise ValueError(f"Muse W4A8 width mismatch: {width} != {layer._w4a8_k}")
        global _LAST_QUANT, _QUANT_GEN
        cacheable = inputs.data_ptr() == x.data_ptr()
        reused_ws = (
            _reuse_quant_workspace(x, inputs, rows, width, layer=layer)
            if cacheable
            else None
        )
        if reused_ws is not None:
            codes, sums, scales = reused_ws
            reused = True
            stream, capturing = _cache_environment(x)
        else:
            codes, sums, scales, stream = _muse_w4a8.get_workspace(
                inputs, rows, width, return_stream=True
            )
            reused = False
            capturing = bool(torch.cuda.is_current_stream_capturing())
        out = torch.empty((rows, n), dtype=torch.float16, device=inputs.device)
        reduce_row = bool(
            self._row_parallel
            and getattr(layer, "reduce_results", False)
            and getattr(layer, "tp_size", 1) > 1
        )
        if reduce_row:
            layer._w4a8_pending = None
        with torch.cuda.device(inputs.device):
            if not reused:
                _muse_w4a8.quantize_activations(
                    inputs, codes, sums, scales, rows, width, stream
                )
                _QUANT_GEN += 1
                x_version = _tensor_version_key(x)
                inputs_version = _tensor_version_key(inputs)
                if (
                    cacheable
                    and x_version[0] != "unknown"
                    and inputs_version[0] != "unknown"
                ):
                    _LAST_QUANT = {
                        "x": weakref.ref(x),
                        "ptr": inputs.data_ptr(),
                        "device": x.device,
                        "x_shape": x.shape,
                        "x_stride": x.stride(),
                        "dtype": x.dtype,
                        "x_version": x_version,
                        "inputs_version": inputs_version,
                        "shape": (rows, width),
                        "codes_ptr": codes.data_ptr(),
                        "sums_ptr": sums.data_ptr(),
                        "scales_ptr": scales.data_ptr(),
                        "codes": codes,
                        "sums": sums,
                        "scales": scales,
                        "codes_shape": codes.shape,
                        "sums_shape": sums.shape,
                        "scales_shape": scales.shape,
                        "codes_dtype": codes.dtype,
                        "sums_dtype": sums.dtype,
                        "scales_dtype": scales.dtype,
                        "stream": stream,
                        "capturing": capturing,
                        "ws_gen": _workspace_generation(),
                        "layer": weakref.ref(layer),
                        "gen": _QUANT_GEN,
                    }
                else:
                    _LAST_QUANT = None
            pipelined = False
            if reduce_row:
                pipelined = self._try_peer_pipeline(
                    layer, codes, sums, scales, out, rows, n, width, stream
                )
            if not pipelined:
                _muse_w4a8.gemm(
                    layer._w4a8_codes,
                    layer._w4a8_params,
                    codes,
                    sums,
                    scales,
                    out,
                    rows,
                    n,
                    width,
                    layer._w4a8_npad,
                    stream,
                )
                if reduce_row:
                    out = tensor_model_parallel_all_reduce(out)
        live_bias = get_live_param(layer, "bias" if bias is not None else "zero_bias")
        if live_bias is not None and live_bias.numel() > 0:
            out = out + live_bias
        return out.view(*x.shape[:-1], n)

    def apply_prequant(
        self, layer: torch.nn.Module, prequant: tuple
    ) -> torch.Tensor:
        """Consume activation codes produced by a fused norm+quantize kernel."""
        _invalidate_quant_cache()
        if not self.uses_custom_w4a8 or _muse_w4a8 is None:
            raise RuntimeError("Muse W4A8 prequant requires custom weights")
        x_shape, rows, width, codes, sums, scales = prequant
        n = layer._w4a8_n
        if width != layer._w4a8_k:
            raise ValueError(
                f"Muse W4A8 prequant width mismatch: {width} != {layer._w4a8_k}"
            )
        out = torch.empty((rows, n), dtype=torch.float16, device=codes.device)
        reduce_row = bool(
            self._row_parallel
            and getattr(layer, "reduce_results", False)
            and getattr(layer, "tp_size", 1) > 1
        )
        if reduce_row:
            layer._w4a8_pending = None
        with torch.cuda.device(codes.device):
            stream = torch.cuda.current_stream(codes.device).cuda_stream
            pipelined = False
            if reduce_row:
                pipelined = self._try_peer_pipeline(
                    layer, codes, sums, scales, out, rows, n, width, stream
                )
            if not pipelined:
                _muse_w4a8.gemm(
                    layer._w4a8_codes,
                    layer._w4a8_params,
                    codes,
                    sums,
                    scales,
                    out,
                    rows,
                    n,
                    width,
                    layer._w4a8_npad,
                    stream,
                )
                if reduce_row:
                    out = tensor_model_parallel_all_reduce(out)
        return out.view(*x_shape[:-1], n)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.is_fallback:
            raise RuntimeError("Muse W4A8 selected an unquantized linear fallback")
        self.uses_custom_w4a8 = False
        if self._try_repack_custom(layer):
            _invalidate_quant_cache()
            self.uses_custom_w4a8 = True
            self._row_parallel = isinstance(layer, RowParallelLinear)
            self.handles_tp_allreduce = bool(
                self._row_parallel and getattr(layer, "tp_size", 1) > 1
            )
            self.layer_config = None
            self.locks = None
            return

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
        _invalidate_quant_cache()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.uses_custom_w4a8:
            return self._apply_custom(layer, x, bias)
        # The non-custom Humming path bypasses the activation cache; clear it
        # so a later layer cannot reuse an activation from before this layer.
        _invalidate_quant_cache()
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
