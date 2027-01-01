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

ROOT = Path(__file__).resolve().parents[2]
WINT8_SOURCE = ROOT / "docker/sm75/runtime/w_int8/sm75_wint8.py"
CACHE_HELPERS = {
    "_is_inference_tensor",
    "_tensor_version",
    "_tensor_version_key",
    "_quantize_activations_cached",
}
CACHE_GLOBALS = {"_LAST_ACT_QUANT"}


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
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self._ptr = ptr
        self._version_value = version
        self._inference = inference
        self.version_attempts = 0

    @property
    def _version(self):
        self.version_attempts += 1
        if self._inference or self._version_value is float("nan"):
            raise RuntimeError("no version counter (inference tensor)")
        return self._version_value

    def is_inference(self):
        return self._inference

    def bump(self):
        self._version_value += 1

    def data_ptr(self):
        return self._ptr


class FakeOps:
    def __init__(self):
        self.calls = 0

    def quantize_activations(self, inputs, group_size, *, round_scale_fp16=False):
        self.calls += 1
        return ("act", self.calls, inputs.data_ptr(), int(group_size))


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
    namespace = {"weakref": weakref, "_wint8_ops": FakeOps()}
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
    assert ns["_tensor_version"](x) is None
    assert ns["_tensor_version_key"](x) == ("inference", None)
    first = ns["_quantize_activations_cached"](x, x, 32)
    second = ns["_quantize_activations_cached"](x, x, 32)
    assert x.version_attempts == 0
    assert second is first
    assert ns["_wint8_ops"].calls == 1


def test_inference_tensor_different_identity_misses():
    ns = _fresh()
    x = FakeTensor(inference=True)
    first = ns["_quantize_activations_cached"](x, x, 32)
    other = FakeTensor(inference=True, ptr=x.data_ptr())
    second = ns["_quantize_activations_cached"](other, other, 32)
    assert second is not first
    assert ns["_wint8_ops"].calls == 2


def test_unknown_version_never_reuses():
    ns = _fresh()
    x = FakeTensor(version=float("nan"))
    first = ns["_quantize_activations_cached"](x, x, 32)
    second = ns["_quantize_activations_cached"](x, x, 32)
    assert second is not first
    assert ns["_wint8_ops"].calls == 2
    assert ns["_LAST_ACT_QUANT"] is None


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
