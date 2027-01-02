# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the SM75 WINT8 activation-quant cache guard.

The guard lives in ``docker/sm75/runtime/w_int8/sm75_wint8.py``.  Importing
that module pulls in Triton, vLLM and the CUDA extension, so this test loads
only the pure-Python cache helpers from the real source file.  The helpers are
exercised with lightweight tensor doubles, so the test runs on a CPU-only host
without torch installed.

Usage::

    python3 tests/standalone_tests/test_sm75_wint8_cache.py
    pytest -q tests/standalone_tests/test_sm75_wint8_cache.py
"""

from __future__ import annotations

import ast
import weakref
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
WINT8_SOURCE = ROOT / "docker/sm75/runtime/w_int8/sm75_wint8.py"
OPS_SOURCE = (
    ROOT
    / "docker/sm75/runtime/w_int8/vllm_sm75_wint8/ops.py"
)
CACHE_HELPERS = {
    "_is_inference_tensor",
    "_inference_reuse_pair",
    "_tensor_version",
    "_forward_generation",
    "_cache_environment",
    "_workspace_generation",
    "_tensor_version_key",
    "_quantize_activations_cached",
    "_invalidate_activation_quant_cache",
}
CACHE_GLOBALS = {
    "_LAST_ACT_QUANT",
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


class FakeTensor:
    """Minimal tensor double with a torch-compatible version counter."""

    def __init__(
        self,
        *,
        shape=(2, 32),
        dtype="f16",
        ptr=10,
        version=1,
        inference=False,
        device="cuda:0",
        stride=None,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self._stride = (
            tuple(stride)
            if stride is not None
            else ((shape[1], 1) if len(shape) == 2 else (1,))
        )
        self._ptr = ptr
        self._version_value = version
        self._inference = inference
        self.version_attempts = 0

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

    def data_ptr(self):
        return self._ptr

    def stride(self):
        return self._stride


class FakeOps:
    def __init__(self):
        self.calls = 0
        self.gen = 0
        self.workspaces = {}

    def quantize_activations(self, inputs, group_size, *, round_scale_fp16=False):
        self.calls += 1
        self.gen += 1
        workspace = self.workspaces.setdefault("default", {"gen": 0})
        workspace["gen"] += 1
        return (
            "act",
            self.calls,
            inputs.data_ptr(),
            int(group_size),
            workspace,
        )

    def workspace_generation(self, act):
        workspace = act[4] if isinstance(act, tuple) and len(act) > 4 else None
        return workspace["gen"] if workspace is not None else 0

    def write_unrelated_workspace(self):
        workspace = self.workspaces.setdefault("other", {"gen": 0})
        workspace["gen"] += 1


def _load_cache_helpers():
    source = WINT8_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source, str(WINT8_SOURCE))
    selected = [
        ast.ImportFrom(
            module="__future__",
            names=[ast.alias(name="annotations")],
            level=0,
        )
    ]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in CACHE_HELPERS:
            selected.append(node)
        elif (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id in CACHE_GLOBALS
                for target in node.targets
            )
        ) or (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id in CACHE_GLOBALS
        ):
            selected.append(node)
    found = {
        node.name
        for node in selected
        if isinstance(node, ast.FunctionDef)
    }
    missing = CACHE_HELPERS - found
    if missing:
        raise AssertionError(f"sm75_wint8 cache helpers missing: {sorted(missing)}")
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    context_state = {"current": FakeForwardContext()}
    torch_fake = FakeTorch()
    namespace = {
        "weakref": weakref,
        "torch": torch_fake,
        "_wint8_ops": FakeOps(),
        "is_forward_context_available": lambda: context_state["current"] is not None,
        "get_forward_context": lambda: context_state["current"],
        "_context_state": context_state,
        "_torch": torch_fake,
    }
    exec(compile(module, str(WINT8_SOURCE), "exec"), namespace)
    return namespace


def _fresh():
    return _load_cache_helpers()


def test_same_tensor_reuses_cache():
    ns = _fresh()
    x = FakeTensor()
    first = ns["_quantize_activations_cached"](x, x, 32)
    second = ns["_quantize_activations_cached"](x, x, 32)
    assert second is first
    assert ns["_wint8_ops"].calls == 1


def test_inplace_mutation_misses():
    ns = _fresh()
    x = FakeTensor()
    first = ns["_quantize_activations_cached"](x, x, 32)
    assert ns["_quantize_activations_cached"](x, x, 32) is first
    x.bump()
    second = ns["_quantize_activations_cached"](x, x, 32)
    assert second is not first
    assert ns["_wint8_ops"].calls == 2


def test_inference_tensor_reuses_without_version_attempt():
    ns = _fresh()
    x = FakeTensor(inference=True)
    qkv, gate = _layer_pair()
    assert ns["_tensor_version"](x) is None
    assert ns["_tensor_version_key"](x) == ("inference", 1)
    first = ns["_quantize_activations_cached"](x, x, 32, layer=qkv)
    second = ns["_quantize_activations_cached"](x, x, 32, layer=gate)
    assert x.version_attempts == 0
    assert second is first
    assert ns["_wint8_ops"].calls == 1


def test_inference_tensor_misses_in_new_forward_context():
    ns = _fresh()
    x = FakeTensor(inference=True)
    qkv, gate = _layer_pair()
    first = ns["_quantize_activations_cached"](x, x, 32, layer=qkv)
    second = ns["_quantize_activations_cached"](x, x, 32, layer=gate)
    assert second is first
    # A new model forward gets a fresh ForwardContext.  Even though the
    # inference tensor object/pointer is unchanged (and may have been
    # mutated in place), its cached activation must not be reused.
    ns["_context_state"]["current"] = FakeForwardContext()
    third = ns["_quantize_activations_cached"](x, x, 32, layer=gate)
    assert third is not first
    assert ns["_wint8_ops"].calls == 2
    assert x.version_attempts == 0


def test_inference_tensor_uncacheable_without_forward_context():
    ns = _fresh()
    ns["_context_state"]["current"] = None
    x = FakeTensor(inference=True)
    first = ns["_quantize_activations_cached"](x, x, 32)
    second = ns["_quantize_activations_cached"](x, x, 32)
    assert second is not first
    assert ns["_wint8_ops"].calls == 2
    assert ns["_LAST_ACT_QUANT"] is None


def test_inference_tensor_different_identity_misses():
    ns = _fresh()
    x = FakeTensor(inference=True)
    first = ns["_quantize_activations_cached"](x, x, 32)
    other = FakeTensor(inference=True, ptr=x.data_ptr())
    second = ns["_quantize_activations_cached"](other, other, 32)
    assert second is not first
    assert ns["_wint8_ops"].calls == 2


def test_same_layer_misses_but_paired_layers_reuse():
    ns = _fresh()
    x = FakeTensor(inference=True)
    layer_a, layer_b = _layer_pair()
    unpaired = FakeLayer("model.layers.0.mlp.gate_up_proj")
    first = ns["_quantize_activations_cached"](x, x, 32, layer=layer_a)
    second = ns["_quantize_activations_cached"](x, x, 32, layer=layer_b)
    assert second is first
    assert ns["_wint8_ops"].calls == 1
    # Calling the same cached layer again must not reuse a potentially mutated
    # input buffer; only distinct paired projections may share the cache.
    third = ns["_quantize_activations_cached"](x, x, 32, layer=layer_a)
    assert third is not first
    assert ns["_wint8_ops"].calls == 2
    # A mutation between different cached layers must not reuse the old
    # activation when the layer pair is not the explicit qkv/gate pair.
    x.bump()
    fourth = ns["_quantize_activations_cached"](x, x, 32, layer=unpaired)
    assert fourth is not third
    assert ns["_wint8_ops"].calls == 3


def test_inference_tensor_rejects_unpaired_layers_and_fallback_clears():
    ns = _fresh()
    x = FakeTensor(inference=True)
    qkv, gate = _layer_pair(0)
    other_gate = FakeLayer("model.layers.1.self_attn.output_gate_proj")
    first = ns["_quantize_activations_cached"](x, x, 32, layer=qkv)
    # Different parent layer: not the explicit pair.
    assert ns["_quantize_activations_cached"](x, x, 32, layer=other_gate) is not first
    # Exercise the real fallback method rather than only the invalidation
    # helper: a regression dropping the caller must fail this test.
    fallback_ns = _load_fallback_apply()
    fx = FakeTensor(inference=True)
    fqkv, fgate = _layer_pair()
    cached = fallback_ns["_quantize_activations_cached"](fx, fx, 32, layer=fqkv)
    assert fallback_ns["_LAST_ACT_QUANT"] is not None
    method = fallback_ns["FakeMethod"]()
    method.uses_sm75_wint8 = False
    assert method.apply(None, fx) == "fallback"
    assert fallback_ns["_LAST_ACT_QUANT"] is None
    assert fallback_ns["_quantize_activations_cached"](
        fx, fx, 32, layer=fgate
    ) is not cached
    assert x.version_attempts == 0


def _load_fallback_apply():
    """Compile the real Sm75Wint8LinearMethod.apply against a fake base."""
    tree = ast.parse(WINT8_SOURCE.read_text(encoding="utf-8"), str(WINT8_SOURCE))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Sm75Wint8LinearMethod"
    )
    apply_node = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "apply"
    )
    wrapper = ast.ClassDef(
        name="FakeMethod",
        bases=[ast.Name(id="FakeBase", ctx=ast.Load())],
        keywords=[],
        body=[apply_node],
        decorator_list=[],
    )
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                wrapper,
            ],
            type_ignores=[],
        )
    )
    ns = _fresh()

    class FakeBase:
        def apply(self, layer, x, bias=None):
            return "fallback"

    ns["FakeBase"] = FakeBase
    exec(compile(module, str(WINT8_SOURCE), "exec"), ns)
    return ns


def test_capture_transition_and_capture_reuse():
    ns = _fresh()
    x = FakeTensor(inference=True)
    qkv, gate = _layer_pair()
    first = ns["_quantize_activations_cached"](x, x, 32, layer=qkv)
    assert ns["_quantize_activations_cached"](x, x, 32, layer=gate) is first
    assert ns["_wint8_ops"].calls == 1
    # An eager cache entry must never suppress quantization in a captured graph.
    ns["_torch"].cuda.capturing = True
    captured = ns["_quantize_activations_cached"](x, x, 32, layer=qkv)
    assert captured is not first
    assert ns["_wint8_ops"].calls == 2
    # Paired projections inside the same capture and forward may reuse it.
    assert ns["_quantize_activations_cached"](x, x, 32, layer=gate) is captured
    assert ns["_wint8_ops"].calls == 2


def test_workspace_write_and_stream_change_invalidate_cache():
    ns = _fresh()
    x = FakeTensor(inference=True)
    qkv, gate = _layer_pair()
    first = ns["_quantize_activations_cached"](x, x, 32, layer=qkv)
    assert ns["_quantize_activations_cached"](x, x, 32, layer=gate) is first
    # A write to the cached activation's own workspace invalidates it.
    workspace = next(iter(ns["_wint8_ops"].workspaces.values()))
    workspace["gen"] += 1
    second = ns["_quantize_activations_cached"](x, x, 32, layer=gate)
    assert second is not first
    assert ns["_wint8_ops"].calls == 2
    assert ns["_quantize_activations_cached"](x, x, 32, layer=qkv) is second
    # Quantizing into an unrelated workspace must not invalidate the paired
    # projection's cached activation.
    ns["_wint8_ops"].write_unrelated_workspace()
    assert ns["_quantize_activations_cached"](x, x, 32, layer=qkv) is second
    assert ns["_wint8_ops"].calls == 2
    ns["_torch"].cuda.stream_id = 456
    third = ns["_quantize_activations_cached"](x, x, 32, layer=qkv)
    assert third is not second
    assert ns["_wint8_ops"].calls == 3


def _load_ops_workspace_helpers():
    tree = ast.parse(OPS_SOURCE.read_text(encoding="utf-8"), str(OPS_SOURCE))
    selected = [
        ast.ImportFrom(
            module="__future__",
            names=[ast.alias(name="annotations")],
            level=0,
        )
    ]
    globals_wanted = {"_WORKSPACE_EPOCH", "_WORKSPACES"}
    funcs_wanted = {"workspace_generation", "clear_workspace"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in funcs_wanted:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            if any(
                isinstance(target, ast.Name) and target.id in globals_wanted
                for target in node.targets
            ):
                selected.append(node)
        elif isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and node.target.id in globals_wanted
            ):
                selected.append(node)
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    namespace = {}
    exec(compile(module, str(OPS_SOURCE), "exec"), namespace)
    namespace["_WORKSPACES"] = {}
    return namespace


def test_workspace_generation_is_per_workspace_and_epoch_scoped():
    ns = _load_ops_workspace_helpers()
    a_ws = SimpleNamespace(gen=1)
    b_ws = SimpleNamespace(gen=2)
    act_a = SimpleNamespace(_workspace=a_ws)
    act_b = SimpleNamespace(_workspace=b_ws)
    explicit = SimpleNamespace(_workspace=None)
    assert ns["workspace_generation"](explicit) == 0
    token_a = ns["workspace_generation"](act_a)
    token_b = ns["workspace_generation"](act_b)
    assert token_a != token_b
    a_ws.gen += 1
    assert ns["workspace_generation"](act_a) != token_a
    assert ns["workspace_generation"](act_b) == token_b
    ns["clear_workspace"]()
    cleared_a = ns["workspace_generation"](act_a)
    assert cleared_a != token_a + 1
    assert ns["workspace_generation"](act_b) != token_b


def test_ops_dataclasses_keep_valid_field_order():
    """Catch defaulted fields accidentally placed on PackedWeight."""
    import dataclasses

    source = OPS_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source, str(OPS_SOURCE))
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name in {"PackedWeight", "ActQuant"}
    ]
    assert {c.name for c in classes} == {"PackedWeight", "ActQuant"}
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            ),
            ast.ImportFrom(
                module="dataclasses",
                names=[
                    ast.alias(name="dataclass"),
                    ast.alias(name="field"),
                ],
                level=0,
            ),
            *classes,
        ],
        type_ignores=[],
    )
    ns = {"dataclass": dataclasses.dataclass, "field": dataclasses.field}
    ast.fix_missing_locations(module)
    exec(compile(module, str(OPS_SOURCE), "exec"), ns)
    packed = ns["PackedWeight"].__dataclass_fields__
    act = ns["ActQuant"].__dataclass_fields__
    assert "_workspace" not in packed
    assert "_workspace" in act
    assert act["_workspace"].default is None


def test_unknown_version_never_reuses():
    ns = _fresh()
    x = FakeTensor(version=float("nan"))
    first = ns["_quantize_activations_cached"](x, x, 32)
    second = ns["_quantize_activations_cached"](x, x, 32)
    assert second is not first
    assert ns["_wint8_ops"].calls == 2
    assert ns["_LAST_ACT_QUANT"] is None
    # The unknown-version path must actually reach tensor._version and fail,
    # rather than silently comparing against a fresh NaN object.
    assert x.version_attempts == 2


def test_cache_uses_inference_aware_version_key():
    source = WINT8_SOURCE.read_text(encoding="utf-8")
    assert "_tensor_version_key" in source
    assert "is_inference" in source


if __name__ == "__main__":
    tests = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_")
    ]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"SM75 WINT8 cache CPU checks passed ({len(tests)} tests)")
