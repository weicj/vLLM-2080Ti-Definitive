# SPDX-License-Identifier: Apache-2.0
"""Generic SM75 W4/W8 x INT8 dynamic-activation linear backend.

This module plugs the model-agnostic ``vllm_sm75_wint8`` operator into vLLM's
Humming quantization layer.  It is intentionally schema driven and does not
special-case a model:

* Eligible layers are FP16 linear layers on SM75 whose activation schema is
  explicitly INT8 dynamic per-token and whose weight schema is affine W8
  (compressed-tensors ``int-quantized`` signed INT8) or affine W4
  (compressed-tensors ``pack-quantized`` unsigned offset-binary INT4 with
  implicit -8 midpoint), with per-channel / per-group / per-tensor scales and
  symmetric weights in this integration pass.  W4 integration requires
  ``K % 8 == 0`` and reads the pre-transform ``weight_packed`` INT32 tensor
  (little-endian nibble order matches the operator's low-nibble-even packing).
* The weight repack happens on the pre-Humming-transform parameters (before
  Humming's opaque kernel layout), then the raw weight/scale parameters are
  replaced by compact packed buffers.
* ``VLLM_SM75_WINT8_LINEAR=auto|force|off`` gates automatic Humming dispatch.
  The default ``auto`` policy promotes eligible W4 (``pack-quantized``) layers
  to the generic operator and leaves W8 (``int-quantized``) layers on upstream
  Humming, because the generic W8 large-M GEMM is still behind Humming on the
  shipped Muse INT8 TP4 route.  ``force`` (or explicit
  ``--quantization sm75_wint8``) opts W8 layers into the generic path too.
* Any unsupported schema (BF16/A16, FP8/NVFP4/MXFP4, asymmetric packed W8 zero
  points, groupwise activation scales, 2D block scales, Hadamard, MoE, ...)
  falls back to upstream Humming unchanged.
"""

from __future__ import annotations

import os
import weakref
from typing import Any, Optional

import torch

from vllm.logger import init_logger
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
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import (
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.humming import (
    HummingConfig,
    HummingLayerQuantizationConfig,
    HummingLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.humming.linear import (
    get_live_param,
)

try:
    from vllm_sm75_wint8 import ops as _wint8_ops
except Exception:  # Keep Humming fallback when the native package is absent.
    _wint8_ops = None

_LOGGER = init_logger("vllm.sm75_wint8")
_SUPPORTED_GROUP_SIZES = (32, 64, 128, 256)

# Reuse the quantized activation workspace when consecutive linear layers read
# the exact same immutable tensor (for example Muse qkv_proj and
# output_gate_proj).  The weakref and version-key checks keep the cache safe
# across allocation reuse and in-place mutation.  Inference tensors have no
# version counter, so they are reused only within the current vLLM forward
# context and only for the explicit qkv_proj/output_gate_proj sibling pair;
# every other inference-tensor path misses without touching tensor._version.
_LAST_ACT_QUANT: Any = None
_LAST_FORWARD_CONTEXT_REF = None
_FORWARD_GEN = 0


def _is_inference_tensor(x: torch.Tensor) -> bool:
    checker = getattr(x, "is_inference", None)
    if callable(checker):
        try:
            return bool(checker())
        except Exception:
            return False
    torch_module = globals().get("torch")
    checker = getattr(torch_module, "is_inference", None)
    if callable(checker):
        try:
            return bool(checker(x))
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


def _tensor_version(x: torch.Tensor):
    """Return the autograd version counter, or None for inference tensors."""
    if _is_inference_tensor(x):
        return None
    try:
        return int(x._version)
    except Exception:
        return None


def _forward_generation() -> int | None:
    """Return a token scoped to the active vLLM forward context."""
    global _LAST_FORWARD_CONTEXT_REF, _FORWARD_GEN
    if not is_forward_context_available():
        return None
    context = get_forward_context()
    last_ref = _LAST_FORWARD_CONTEXT_REF
    if last_ref is None or last_ref() is not context:
        _LAST_FORWARD_CONTEXT_REF = weakref.ref(context)
        _FORWARD_GEN += 1
    return _FORWARD_GEN


def _tensor_version_key(x: torch.Tensor) -> tuple[str, int | None]:
    """Cache key that avoids version-counter exceptions in inference mode.

    Inference tensors are keyed by the active vLLM forward context token so
    reuse cannot outlive one forward; actual reuse additionally requires the
    explicit qkv_proj/output_gate_proj pair.  Outside a forward context they
    are conservatively uncacheable.
    """
    if _is_inference_tensor(x):
        token = _forward_generation()
        if token is None:
            return ("unknown", None)
        return ("inference", token)
    try:
        return ("version", int(x._version))
    except Exception:
        return ("unknown", None)


def _cache_environment(x: torch.Tensor) -> tuple[Any, int, bool]:
    """Return ``(device, stream, capturing)`` for the current invocation."""
    cuda = getattr(globals().get("torch"), "cuda", None)
    if cuda is None:
        return (x.device, 0, False)
    capturing = bool(cuda.is_current_stream_capturing())
    stream = int(cuda.current_stream(x.device).cuda_stream)
    return (x.device, stream, capturing)


def _workspace_generation(act) -> int:
    getter = getattr(_wint8_ops, "workspace_generation", None)
    return int(getter(act)) if callable(getter) else 0


def _invalidate_activation_quant_cache() -> None:
    global _LAST_ACT_QUANT
    _LAST_ACT_QUANT = None


def _quantize_activations_cached(
    x: torch.Tensor,
    inputs: torch.Tensor,
    group_size: int,
    *,
    layer: torch.nn.Module | None = None,
):
    global _LAST_ACT_QUANT
    cache = _LAST_ACT_QUANT
    version = _tensor_version_key(x)
    shape = (int(inputs.shape[0]), int(inputs.shape[1]))
    device, stream, capturing = _cache_environment(x)
    ws_gen = (
        _workspace_generation(cache["act"]) if cache is not None else 0
    )
    cached_layer = (
        cache["layer"]()
        if cache is not None and cache.get("layer") is not None
        else None
    )
    if version[0] == "inference":
        layer_ok = _inference_reuse_pair(cached_layer, layer)
    else:
        layer_ok = layer is None or (
            cached_layer is not None and cached_layer is not layer
        )
    if (
        cache is not None
        and cache["x"]() is x
        and version[0] != "unknown"
        and cache["version"] == version
        and cache["x_ptr"] == x.data_ptr()
        and cache["inputs_ptr"] == inputs.data_ptr()
        and cache["x_shape"] == tuple(x.shape)
        and cache["x_stride"] == tuple(x.stride())
        and cache["x_dtype"] == x.dtype
        and cache["device"] == device
        and cache["stream"] == stream
        and cache["capturing"] == capturing
        and cache["ws_gen"] == ws_gen
        and cache["shape"] == shape
        and cache["group_size"] == group_size
        and layer_ok
    ):
        return cache["act"]
    act = _wint8_ops.quantize_activations(
        inputs, group_size, round_scale_fp16=False
    )
    try:
        ref = weakref.ref(x)
    except TypeError:
        ref = lambda: None
    if version[0] == "unknown":
        _LAST_ACT_QUANT = None
    else:
        _LAST_ACT_QUANT = {
            "x": ref,
            "version": version,
            "x_ptr": x.data_ptr(),
            "inputs_ptr": inputs.data_ptr(),
            "x_shape": tuple(x.shape),
            "x_stride": tuple(x.stride()),
            "x_dtype": x.dtype,
            "device": device,
            "stream": stream,
            "capturing": capturing,
            "ws_gen": _workspace_generation(act),
            "layer": weakref.ref(layer) if layer is not None else None,
            "shape": shape,
            "group_size": group_size,
            "act": act,
        }
    return act


def _linear_gate() -> str:
    value = os.getenv("VLLM_SM75_WINT8_LINEAR", "auto").strip().lower()
    if value in ("0", "off", "false", "disabled", "none"):
        return "off"
    if value in ("1", "force", "on", "true"):
        return "force"
    return "auto"


def _is_sm75_cuda() -> bool:
    try:
        from vllm.platforms import current_platform

        return (
            current_platform.is_cuda()
            and current_platform.is_device_capability(75)
        )
    except Exception:
        return False


def _weight_kind(weight_schema: Any) -> Optional[str]:
    """Classify a supported compressed-tensors weight schema."""
    if weight_schema is None:
        return None
    fmt = getattr(weight_schema, "format", None)
    wtype = getattr(weight_schema, "type", None)
    bits = getattr(weight_schema, "num_bits", None)
    if fmt == "int-quantized" and wtype == "int" and bits == 8:
        return "w8"
    if fmt == "pack-quantized" and wtype == "int" and bits == 4:
        return "w4"
    return None


def _schema_pair_supported(weight_schema: Any, input_schema: Any) -> bool:
    """Check whether one Humming weight/input schema pair is supported."""
    if _wint8_ops is None or weight_schema is None or input_schema is None:
        return False
    try:
        import vllm.utils.humming as _hm
        from humming.config.enum import InputQuantizationMode

        input_h = input_schema.to_humming_schema(torch.float16)
        if input_h.a_dtype != _hm.dtypes.int8:
            return False
        mode = input_h.input_quant_mode
        if isinstance(mode, str):
            mode = InputQuantizationMode(mode)
        if mode != InputQuantizationMode.DynamicToken:
            return False
        if input_h.input_scale_group_size not in (0, None):
            return False
        if input_h.input_scale_dtype is not None:
            if input_h.input_scale_dtype != _hm.dtypes.float32:
                return False
    except Exception:
        return False
    # This integration pass reads Humming's pre-transform compressed-tensors
    # parameters: signed int8 [N, K] for W8 or int32-packed uint4 [N, K/8] for
    # W4; other schemas keep Humming.
    if _weight_kind(weight_schema) is None:
        return False
    if getattr(weight_schema, "actorder", None) is not None:
        return False
    if not getattr(weight_schema, "symmetric", False):
        return False
    strategy = getattr(weight_schema, "strategy", None)
    if strategy not in ("channel", "group", "tensor"):
        return False
    if strategy == "group":
        if getattr(weight_schema, "group_size", None) not in _SUPPORTED_GROUP_SIZES:
            return False
    if getattr(weight_schema, "block_structure", None) is not None:
        return False
    return True


def _schemas_supported(quant_config: Any) -> bool:
    """Pre-check config eligibility without touching layer tensors."""
    if _wint8_ops is None:
        return False
    if not isinstance(quant_config, HummingLayerQuantizationConfig):
        return False
    if getattr(quant_config, "is_online_quant", False):
        return False
    if getattr(quant_config, "force_weight_schema", None) is not None:
        return False
    if getattr(quant_config, "force_input_schema", None) is not None:
        return False
    return _schema_pair_supported(
        getattr(quant_config, "weight_schema", None),
        getattr(quant_config, "input_schema", None),
    )


def maybe_take_sm75_wint8(
    layer: torch.nn.Module,
    quant_config: HummingLayerQuantizationConfig,
    *,
    force: bool = False,
) -> Optional["Sm75Wint8LinearMethod"]:
    """Return the generic SM75 method when eligible, else ``None``."""
    if not isinstance(layer, LinearBase):
        return None
    if _wint8_ops is None:
        return None
    gate = _linear_gate()
    if gate == "off" and not force:
        return None
    if not _is_sm75_cuda():
        return None
    if not _schemas_supported(quant_config):
        return None
    if not force and gate == "auto":
        weight_schema = getattr(quant_config, "weight_schema", None)
        if _weight_kind(weight_schema) != "w4":
            return None
    return Sm75Wint8LinearMethod(quant_config)


class Sm75Wint8LinearMethod(HummingLinearMethod):
    """Humming-compatible linear method backed by the generic SM75 GEMM."""

    def __init__(self, quant_config: HummingLayerQuantizationConfig) -> None:
        super().__init__(quant_config)
        self.uses_sm75_wint8 = False
        self.handles_tp_allreduce = False

    def _try_prepare(self, layer: torch.nn.Module) -> bool:
        if _wint8_ops is None:
            return False
        if getattr(layer, "is_fallback", False):
            return False
        if getattr(layer, "param_dtype", None) != torch.float16:
            return False
        if not self._check_schemas():
            return False
        kind = _weight_kind(self.weight_schema)
        if kind is None:
            return False
        weight = getattr(layer, "weight_packed", None) if kind == "w4" else getattr(layer, "weight", None)
        if weight is None or not weight.is_cuda:
            return False
        try:
            if torch.cuda.get_device_capability(weight.device) != (7, 5):
                return False
        except Exception:
            return False
        if any(
            get_live_param(layer, name) is not None
            and get_live_param(layer, name).numel() > 0
            for name in ("zero_point", "weight_zero_point", "weight_scale_2")
        ):
            return False
        n = int(layer.output_partition_sizes_sum)
        k = int(layer.input_size_per_partition)
        if n <= 0 or k <= 0:
            return False
        if kind == "w8":
            if weight.dtype != torch.int8 or weight.numel() != n * k:
                return False
            if not weight.is_contiguous():
                weight = weight.contiguous()
            weight2d = weight.reshape(n, k)
        else:
            # compressed-tensors pack-quantized stores 8 nibbles per int32,
            # low nibble first; each row is padded to whole int32 words.
            if k % 8 != 0 or weight.dtype != torch.int32:
                return False
            if weight.numel() * weight.element_size() != n * (k // 2):
                return False
            if not weight.is_contiguous():
                weight = weight.contiguous()
            weight2d = weight.reshape(n, k // 8)
        scale = get_live_param(layer, "weight_scale")
        if scale is None or scale.numel() == 0:
            return False
        scale_f = scale.to(dtype=torch.float32)
        strategy = self.weight_schema.strategy
        if strategy == "group":
            group_size = int(self.weight_schema.group_size)
            groups = (k + group_size - 1) // group_size
        else:
            group_size = 0
            groups = 1
        if scale_f.ndim == 0:
            scale_f = scale_f.reshape(1, 1).expand(n, groups)
        elif scale_f.ndim == 1:
            if scale_f.numel() == 1:
                scale_f = scale_f.reshape(1, 1).expand(n, groups)
            elif scale_f.numel() == n and groups == 1:
                scale_f = scale_f.reshape(n, 1)
            else:
                return False
        elif scale_f.ndim == 2:
            if scale_f.shape == (n, groups):
                pass
            elif scale_f.shape == (n, 1) and groups == 1:
                pass
            elif scale_f.shape == (1, 1):
                scale_f = scale_f.expand(n, groups)
            else:
                return False
        else:
            return False
        scale_f = scale_f.contiguous()
        if kind == "w8":
            packed = _wint8_ops.pack_w8_weights(
                weight2d,
                scale_f,
                None,
                n=n,
                k=k,
                group_size=group_size,
            )
        else:
            # pack-quantized symmetric W4 stores unsigned offset-binary codes
            # in [0, 15]; the signed midpoint is 8.
            offset = torch.tensor(-8.0, dtype=torch.float32, device=weight.device)
            packed = _wint8_ops.pack_w4_weights(
                weight2d,
                scale_f,
                offset,
                n=n,
                k=k,
                group_size=group_size,
            )
        stream = torch.cuda.current_stream(weight.device)
        stream.synchronize()
        layer.register_buffer("_sm75_wint8_codes", packed.codes)
        layer.register_buffer("_sm75_wint8_params", packed.params)
        layer._sm75_wint8_n = n
        layer._sm75_wint8_npad = packed.npad
        layer._sm75_wint8_k = k
        layer._sm75_wint8_kpad = packed.kpad
        layer._sm75_wint8_groups = packed.groups
        layer._sm75_wint8_group_size = packed.group_size
        layer._sm75_wint8_is_w8 = kind == "w8"
        # Release the pre-transform parameters; only packed buffers remain.
        for name in (
            "weight",
            "weight_packed",
            "weight_shape",
            "weight_scale",
            "zero_point",
            "weight_zero_point",
            "weight_scale_2",
        ):
            param = getattr(layer, name, None)
            if isinstance(param, torch.nn.Parameter):
                setattr(
                    layer,
                    name,
                    torch.nn.Parameter(
                        torch.empty(0, dtype=param.dtype, device=param.device),
                        requires_grad=False,
                    ),
                )
        del weight2d, weight, scale_f
        self.uses_sm75_wint8 = True
        self.handles_tp_allreduce = False
        self.layer_config = None
        self.locks = None
        self.compute_config = None
        _LOGGER.info_once(
            "SM75 generic %s INT8-activation linear path enabled "
            "(VLLM_SM75_WINT8_LINEAR=%s).",
            "W8A8" if kind == "w8" else "W4A8",
            _linear_gate(),
        )
        return True

    def _check_schemas(self) -> bool:
        return _schemas_supported(self.quant_config)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.uses_sm75_wint8 = False
        _invalidate_activation_quant_cache()
        if getattr(layer, "is_fallback", False):
            return super().process_weights_after_loading(layer)
        if self._try_prepare(layer):
            return
        super().process_weights_after_loading(layer)

    def _apply_sm75(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        inputs = x.reshape(-1, x.size(-1))
        if not inputs.is_contiguous():
            inputs = inputs.contiguous()
        n = int(layer._sm75_wint8_n)
        if inputs.size(0) == 0:
            return x.new_empty((*x.shape[:-1], n))
        if inputs.dtype != torch.float16:
            raise ValueError(
                f"SM75 generic W8A8/W4A8 requires FP16 input, got {inputs.dtype}"
            )
        weight = _wint8_ops.PackedWeight(
            codes=layer._sm75_wint8_codes,
            params=layer._sm75_wint8_params,
            n=n,
            npad=int(layer._sm75_wint8_npad),
            k=int(layer._sm75_wint8_k),
            kpad=int(layer._sm75_wint8_kpad),
            groups=int(layer._sm75_wint8_groups),
            group_size=int(layer._sm75_wint8_group_size),
            is_w8=bool(layer._sm75_wint8_is_w8),
        )
        if inputs.data_ptr() == x.data_ptr():
            act = _quantize_activations_cached(
                x, inputs, weight.group_size, layer=layer
            )
        else:
            act = _wint8_ops.quantize_activations(
                inputs, weight.group_size, round_scale_fp16=False
            )
            # The uncached call overwrote the shared activation workspace.
            global _LAST_ACT_QUANT
            _LAST_ACT_QUANT = None
        if bias is not None and bias.numel() > 0:
            bias_arg = bias
        else:
            bias_arg = None
        out = _wint8_ops.gemm(weight, act, bias=bias_arg)
        return out.view(*x.shape[:-1], n)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.uses_sm75_wint8:
            return self._apply_sm75(layer, x, bias)
        # A fallback/unquantized linear is not part of the cached activation
        # pair; a later layer must not reuse an earlier quantized tensor.
        _invalidate_activation_quant_cache()
        return super().apply(layer, x, bias)


class Sm75Wint8Config(HummingConfig):
    """Explicit ``--quantization sm75_wint8`` config using Humming parsing."""

    @classmethod
    def get_name(cls) -> str:
        return "sm75_wint8"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 75

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg, user_quant, hf_config=None
    ):
        return "sm75_wint8" if user_quant == "sm75_wint8" else None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase):
            quant_config = self.get_quant_config_for_layer(prefix, "linear")
            if quant_config is None:
                return UnquantizedLinearMethod()
            method = maybe_take_sm75_wint8(layer, quant_config, force=True)
            if method is not None:
                return method
            return HummingLinearMethod(quant_config)
        return super().get_quant_method(layer, prefix)
