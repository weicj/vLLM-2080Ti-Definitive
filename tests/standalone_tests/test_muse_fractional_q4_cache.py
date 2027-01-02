# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the Muse fractional_q4 activation-quant cache guard.

The guard lives in ``docker/sm75/runtime/muse/fractional_q4.py``.  Importing
that module pulls in Triton, vLLM and the CUDA extension, so this test loads
only the pure-Python cache helpers (``_tensor_version``,
``_tensor_version_key``, ``_invalidate_quant_cache``, ``_try_reuse_quant``)
from the real source file.  The helpers are exercised with lightweight tensor
doubles, so the test runs on a CPU-only host without torch installed.

Usage::

    python3 tests/standalone_tests/test_muse_fractional_q4_cache.py
    pytest -q tests/standalone_tests/test_muse_fractional_q4_cache.py
"""

from __future__ import annotations

import ast
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRACTIONAL_Q4 = ROOT / "docker/sm75/runtime/muse/fractional_q4.py"
CACHE_HELPERS = {
    "_is_inference_tensor",
    "_inference_reuse_pair",
    "_tensor_version",
    "_forward_generation",
    "_cache_environment",
    "_workspace_generation",
    "_tensor_version_key",
    "_invalidate_quant_cache",
    "_quant_cache_matches",
    "_workspace_matches",
    "_try_reuse_quant",
    "_reuse_quant_workspace",
}
CACHE_GLOBALS = {
    "_LAST_QUANT",
    "_QUANT_GEN",
    "_LAST_FORWARD_CONTEXT_REF",
    "_FORWARD_GEN",
}


class FakeForwardContext:
    """Identity-scoped stand-in for vllm.forward_context.ForwardContext."""


class FakeLayer:
    def __init__(self, prefix):
        self.prefix = prefix


def _layer_pair(layer_idx=0):
    return (
        FakeLayer(f"model.layers.{layer_idx}.self_attn.qkv_proj"),
        FakeLayer(f"model.layers.{layer_idx}.self_attn.output_gate_proj"),
    )


class FakeStream:
    def __init__(self, cuda_stream):
        self.cuda_stream = cuda_stream


class FakeCuda:
    def __init__(self):
        self.capturing = False
        self.stream_id = 123

    def is_current_stream_capturing(self):
        return self.capturing

    def current_stream(self, device):
        return FakeStream(self.stream_id)


class FakeTorch:
    def __init__(self):
        self.cuda = FakeCuda()


class FakeMuseOps:
    def __init__(self):
        self.gen = 0

    def workspace_generation(self):
        return self.gen


def _load_cache_helpers():
    source = FRACTIONAL_Q4.read_text(encoding="utf-8")
    tree = ast.parse(source, str(FRACTIONAL_Q4))
    selected = [
        node
        for node in tree.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name in CACHE_HELPERS
        )
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id in CACHE_GLOBALS
                for target in node.targets
            )
        )
    ]
    missing = CACHE_HELPERS - {
        node.name for node in selected if isinstance(node, ast.FunctionDef)
    }
    if missing:
        raise AssertionError(f"fractional_q4 cache helpers missing: {sorted(missing)}")
    module = ast.Module(body=selected, type_ignores=[])
    context_state = {"current": FakeForwardContext()}
    torch_fake = FakeTorch()
    muse_fake = FakeMuseOps()
    namespace = {
        "weakref": weakref,
        "torch": torch_fake,
        "_muse_w4a8": muse_fake,
        "is_forward_context_available": lambda: context_state["current"] is not None,
        "get_forward_context": lambda: context_state["current"],
        "_context_state": context_state,
        "_torch": torch_fake,
    }
    exec(compile(module, str(FRACTIONAL_Q4), "exec"), namespace)
    return namespace


class FakeTensor:
    """Minimal tensor double with a torch-compatible ``_version`` counter."""

    shape = (2, 32)
    stride = (32, 1)
    data_ptr_value = 10

    def __init__(
        self,
        *,
        shape=(2, 32),
        stride=(32, 1),
        dtype="f16",
        device="cuda:0",
        ptr=10,
        version=1,
        inference=False,
        _shape_override=None,
        _stride_override=None,
        _dtype_override=None,
        _device_override=None,
    ):
        self._shape = tuple(shape)
        self._stride = tuple(stride)
        self._dtype = dtype
        self._device = device
        self._ptr = ptr
        self._version_value = version
        self._inference = inference
        self.version_attempts = 0
        # Default attributes match the constructor arguments; tests can pass a
        # different override to emulate a tensor whose reported property
        # changed after the cache entry was recorded.
        self.shape = _shape_override if _shape_override is not None else self._shape
        self._stride_attr = (
            _stride_override if _stride_override is not None else self._stride
        )
        self.dtype = _dtype_override if _dtype_override is not None else self._dtype
        self.device = (
            _device_override if _device_override is not None else self._device
        )

    @property
    def _version(self):
        self.version_attempts += 1
        if self._inference or self._version_value != self._version_value:
            raise RuntimeError("no version counter (inference tensor)")
        return self._version_value

    def is_inference(self):
        return self._inference

    def bump(self):
        self._version_value += 1

    def set_version(self, value):
        self._version_value = value

    def data_ptr(self):
        return self._ptr

    def stride(self):
        return self._stride_attr

    def numel(self):
        total = 1
        for dim in self._shape:
            total *= dim
        return total


def _fresh():
    ns = _load_cache_helpers()
    return ns


def _cache(
    ns,
    x,
    inputs=None,
    rows=2,
    width=32,
    codes=None,
    sums=None,
    scales=None,
    layer=None,
):
    """Populate the cache the same way ``_apply_custom`` does."""
    inputs = inputs if inputs is not None else x
    codes = (
        codes
        if codes is not None
        else FakeTensor(shape=(rows * width,), dtype="u8", ptr=100)
    )
    sums = sums if sums is not None else FakeTensor(shape=(rows,), dtype="i32", ptr=200)
    scales = (
        scales if scales is not None else FakeTensor(shape=(rows,), dtype="f32", ptr=300)
    )
    ns["_QUANT_GEN"] += 1
    ns["_LAST_QUANT"] = {
        "x": weakref.ref(x),
        "ptr": inputs.data_ptr(),
        "device": x.device,
        "x_shape": x.shape,
        "x_stride": x.stride(),
        "dtype": x.dtype,
        "x_version": ns["_tensor_version_key"](x),
        "inputs_version": ns["_tensor_version_key"](inputs),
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
        "stream": 123,
        "capturing": False,
        "ws_gen": ns["_muse_w4a8"].workspace_generation(),
        "layer": weakref.ref(layer) if layer is not None else None,
        "gen": ns["_QUANT_GEN"],
    }
    return codes, sums, scales


def _hit(ns, x, inputs, rows, width, codes, sums, scales, layer=None):
    return ns["_try_reuse_quant"](
        x, inputs, rows, width, codes, sums, scales, layer=layer
    )


def test_same_tensor_same_forward_hits():
    ns = _fresh()
    x = FakeTensor()
    codes, sums, scales = _cache(ns, x)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is True


def test_inplace_mutation_misses():
    ns = _fresh()
    x = FakeTensor()
    codes, sums, scales = _cache(ns, x)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is True
    x.bump()  # unknown in-place write to the same storage
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is False


def test_version_change_misses_even_with_same_ptr():
    ns = _fresh()
    x = FakeTensor()
    codes, sums, scales = _cache(ns, x)
    x.set_version(7)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is False


def test_inputs_version_change_misses():
    ns = _fresh()
    x = FakeTensor(ptr=10)
    inputs = x
    codes, sums, scales = _cache(ns, x, inputs)
    assert _hit(ns, x, inputs, 2, 32, codes, sums, scales) is True
    # Simulate a view/alias whose version moved without touching x.
    inputs = FakeTensor(ptr=10, version=2)
    assert _hit(ns, x, inputs, 2, 32, codes, sums, scales) is False


def test_missing_version_counter_is_never_a_hit():
    ns = _fresh()
    x = FakeTensor(version=float("nan"))
    codes, sums, scales = _cache(ns, x)
    # A non-inference tensor without a readable version counter is unknown
    # and must never hit the cache.
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is False
    assert x.version_attempts >= 2


def test_inference_tensor_cache_hits_without_version_exception():
    ns = _fresh()
    x = FakeTensor(inference=True)
    qkv, gate = _layer_pair()
    assert ns["_tensor_version"](x) is None
    assert ns["_tensor_version_key"](x) == ("inference", 1)
    codes, sums, scales = _cache(ns, x, layer=qkv)
    assert x.version_attempts == 0
    # Same-forward inference tensors have no version counter but are safe to
    # reuse; the check must not attempt tensor._version and raise.
    assert _hit(ns, x, x, 2, 32, codes, sums, scales, layer=gate) is True
    assert x.version_attempts == 0


def test_inference_tensor_misses_in_new_forward_context():
    ns = _fresh()
    x = FakeTensor(inference=True)
    qkv, gate = _layer_pair()
    codes, sums, scales = _cache(ns, x, layer=qkv)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales, layer=gate) is True
    # A new forward creates a new ForwardContext token; the same inference
    # tensor object must not reuse the previous forward's cached activation.
    ns["_context_state"]["current"] = FakeForwardContext()
    assert _hit(ns, x, x, 2, 32, codes, sums, scales, layer=gate) is False


def test_inference_tensor_uncacheable_without_forward_context():
    ns = _fresh()
    ns["_context_state"]["current"] = None
    x = FakeTensor(inference=True)
    assert ns["_tensor_version_key"](x) == ("unknown", None)
    codes, sums, scales = _cache(ns, x)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is False


def test_reuse_workspace_matches_current_forward_and_capture_mode():
    ns = _fresh()
    x = FakeTensor(inference=True)
    qkv, gate = _layer_pair()
    codes, sums, scales = _cache(ns, x, layer=qkv)
    assert ns["_reuse_quant_workspace"](
        x, x, 2, 32, layer=gate
    ) == (codes, sums, scales)
    ns["_torch"].cuda.capturing = True
    assert ns["_reuse_quant_workspace"](x, x, 2, 32, layer=gate) is None


def test_same_layer_misses_but_paired_layers_reuse():
    ns = _fresh()
    x = FakeTensor(inference=True)
    layer_a, layer_b = _layer_pair()
    codes, sums, scales = _cache(ns, x, layer=layer_a)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales, layer=layer_b) is True
    assert ns["_reuse_quant_workspace"](
        x, x, 2, 32, layer=layer_b
    ) == (codes, sums, scales)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales, layer=layer_a) is False
    unpaired = FakeLayer("model.layers.1.self_attn.output_gate_proj")
    assert _hit(ns, x, x, 2, 32, codes, sums, scales, layer=unpaired) is False


def test_inference_tensor_stale_reuse_requires_explicit_pair():
    ns = _fresh()
    x = FakeTensor(inference=True)
    qkv, gate = _layer_pair(0)
    mlp = FakeLayer("model.layers.0.mlp.gate_up_proj")
    codes, sums, scales = _cache(ns, x, layer=qkv)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales, layer=gate) is True
    x.bump()
    # Same forward, same tensor object mutated in place, unpaired layer: miss.
    assert _hit(ns, x, x, 2, 32, codes, sums, scales, layer=mlp) is False
    # Explicit fallback invalidation clears the entry.
    ns["_invalidate_quant_cache"]()
    assert ns["_LAST_QUANT"] is None


def test_non_custom_fallback_calls_invalidation():
    tree = ast.parse(FRACTIONAL_Q4.read_text(encoding="utf-8"), str(FRACTIONAL_Q4))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "MuseW4A8LinearMethod"
    )
    apply_node = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "apply"
    )
    calls = [
        node
        for node in ast.walk(apply_node)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_invalidate_quant_cache"
    ]
    assert calls, "MuseW4A8LinearMethod.apply must invalidate on fallback"


def test_workspace_write_and_stream_change_invalidate_cache():
    ns = _fresh()
    x = FakeTensor()
    codes, sums, scales = _cache(ns, x)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is True
    ns["_muse_w4a8"].gen += 1
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is False
    ns["_muse_w4a8"].gen -= 1
    ns["_torch"].cuda.stream_id = 456
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is False


def test_inference_tensor_mismatches_still_miss():
    ns = _fresh()
    x = FakeTensor(inference=True)
    qkv, gate = _layer_pair()
    codes, sums, scales = _cache(ns, x, layer=qkv)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales, layer=gate) is True
    other = FakeTensor(inference=True, ptr=11)
    # Different Python identity and pointer must miss even without versions.
    assert _hit(ns, other, other, 2, 32, codes, sums, scales, layer=gate) is False
    bad_codes = FakeTensor(
        inference=True,
        shape=codes.shape,
        ptr=codes.data_ptr(),
        _shape_override=(999,),
    )
    assert _hit(ns, x, x, 2, 32, bad_codes, sums, scales, layer=gate) is False


def test_different_device_misses():
    ns = _fresh()
    x = FakeTensor(device="cuda:0")
    codes, sums, scales = _cache(ns, x)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is True
    # Same Python identity would be impossible cross-device; emulate a device
    # report change to prove the key includes the device.
    x.device = "cuda:1"
    x._device = "cuda:1"
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is False


def test_different_dtype_misses():
    ns = _fresh()
    x = FakeTensor(dtype="f16")
    codes, sums, scales = _cache(ns, x)
    x.dtype = "f32"
    x._dtype = "f32"
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is False


def test_same_shape_different_content_misses():
    ns = _fresh()
    x = FakeTensor(version=1)
    codes, sums, scales = _cache(ns, x)
    # Same shape/stride/ptr but a new (or re-versioned) tensor with different
    # content must miss: version and weakref identity both fail.
    other = FakeTensor(version=2)
    assert _hit(ns, other, other, 2, 32, codes, sums, scales) is False


def test_workspace_shape_dtype_change_misses():
    ns = _fresh()
    x = FakeTensor()
    codes, sums, scales = _cache(ns, x)
    bad_codes = FakeTensor(
        shape=codes.shape, ptr=codes.data_ptr(), _shape_override=(999,)
    )
    assert _hit(ns, x, x, 2, 32, bad_codes, sums, scales) is False
    bad_scales = FakeTensor(
        shape=scales.shape,
        dtype="f32",
        ptr=scales.data_ptr(),
        _dtype_override="f16",
    )
    assert _hit(ns, x, x, 2, 32, codes, sums, bad_scales) is False


def test_invalidate_helper_forces_rebuild():
    ns = _fresh()
    x = FakeTensor()
    codes, sums, scales = _cache(ns, x)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is True
    gen = ns["_QUANT_GEN"]
    ns["_invalidate_quant_cache"]()
    assert ns["_LAST_QUANT"] is None
    assert ns["_QUANT_GEN"] == gen + 1
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is False


def test_stale_generation_misses():
    ns = _fresh()
    x = FakeTensor()
    codes, sums, scales = _cache(ns, x)
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is True
    ns["_QUANT_GEN"] += 1
    assert _hit(ns, x, x, 2, 32, codes, sums, scales) is False


def test_cache_metadata_field_set_is_guarded():
    source = FRACTIONAL_Q4.read_text(encoding="utf-8")
    for field in (
        '"x_version"',
        '"inputs_version"',
        '"device"',
        '"codes_shape"',
        '"scales_dtype"',
    ):
        assert field in source, f"cache metadata field {field} missing from source"
    assert "_tensor_version_key" in source
    assert "is_inference" in source


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"Muse fractional_q4 cache CPU checks passed ({len(tests)} tests)")
