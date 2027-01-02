# SPDX-License-Identifier: Apache-2.0
"""CPU checks for QSA indexer hot-path guard caching.

The real modules import torch/triton/vLLM, so this test loads only the
pure-Python helper functions from the repository sources.  It verifies that:

* SM75 platform capability and env gates are cached rather than re-queried on
  every QSA decode/prefill layer;
* a failed deterministic top-k load is cached when the explicit debug fallback
  is enabled (no repeated filesystem scans per call);
* the WMMA decode launch logs its route only once instead of calling
  ``torch.cuda.is_current_stream_capturing()`` on every launch.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
DET_TOPK_SOURCE = ROOT / "docker/sm75/runtime/qwen4/qsa_indexer_det_topk.py"
SM75_INDEXER_SOURCE = (
    ROOT / "docker/sm75/runtime/qwen4/qsa_sm75_indexer.py"
)
DET_TOPK_FUNCS = {
    "_is_sm75_platform",
    "_sm75_wmma_decode_enabled",
    "_sm75_qsa_cublas_enabled",
    "_allow_uncanonicalized_fallback",
    "_warn_fallback_once",
    "_require_canonicalizer",
}
DET_TOPK_GLOBALS = {
    "_QSA_DET_TOPK_FALLBACK_ENV",
    "_fallback_warning_emitted",
    "_CANONICALIZER_UNSET",
    "_canonicalizer_cache",
    "_QSA_DET_TOPK_API_VERSION",
    "_QSA_DET_TOPK_API_CONTRACT",
    "_QSA_DET_TOPK_FAILURE_SENTINEL",
}


class _FakeLogger:
    def __init__(self):
        self.warnings = []
        self.infos = []

    def warning(self, message, *args):
        self.warnings.append(message % args if args else message)

    def info_once(self, message, *args):
        self.infos.append(message % args if args else message)


def _load_det_topk_helpers():
    source = DET_TOPK_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source, str(DET_TOPK_SOURCE))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in DET_TOPK_FUNCS:
            selected.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(target, ast.Name) and target.id in DET_TOPK_GLOBALS
                for target in targets
            ):
                selected.append(node)
    found = {
        node.name for node in selected if isinstance(node, ast.FunctionDef)
    }
    missing = DET_TOPK_FUNCS - found
    if missing:
        raise AssertionError(f"QSA indexer helpers missing: {sorted(missing)}")
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    state = {"cap_calls": 0, "load_calls": 0, "loader": None}
    logger = _FakeLogger()

    def get_topk():
        state["load_calls"] += 1
        loader = state["loader"]
        if isinstance(loader, Exception):
            raise loader
        return loader

    platform = SimpleNamespace(
        get_device_capability=lambda: (
            state.__setitem__("cap_calls", state["cap_calls"] + 1)
            or (7, 5)
        )
    )
    namespace = {
        "lru_cache": __import__("functools").lru_cache,
        "os": os,
        "logger": logger,
        "current_platform": platform,
        "_get_qsa_det_topk": get_topk,
        "__name__": "qsa_indexer_hot_path_test",
    }
    exec(compile(module, str(DET_TOPK_SOURCE), "exec"), namespace)
    return namespace, state, logger


def test_platform_and_env_gates_are_cached():
    ns, state, _ = _load_det_topk_helpers()
    old_wmma = os.environ.get("VLLM_SM75_QSA_INDEXER_DECODE_WMMA")
    old_cublas = os.environ.get("VLLM_SM75_QSA_INDEXER_CUBLAS")
    try:
        os.environ["VLLM_SM75_QSA_INDEXER_DECODE_WMMA"] = "1"
        os.environ["VLLM_SM75_QSA_INDEXER_CUBLAS"] = "1"
        assert ns["_is_sm75_platform"]() is True
        assert ns["_is_sm75_platform"]() is True
        assert state["cap_calls"] == 1
        assert ns["_sm75_wmma_decode_enabled"]() is True
        assert ns["_sm75_wmma_decode_enabled"]() is True
        assert ns["_sm75_qsa_cublas_enabled"]() is True
        assert state["cap_calls"] == 1

        # Changing the env vars must not affect cached gate results.
        os.environ["VLLM_SM75_QSA_INDEXER_DECODE_WMMA"] = "0"
        os.environ["VLLM_SM75_QSA_INDEXER_CUBLAS"] = "0"
        assert ns["_sm75_wmma_decode_enabled"]() is True
        assert ns["_sm75_qsa_cublas_enabled"]() is True
        assert state["cap_calls"] == 1

        # Clearing one gate's cache reads the new env value while reusing the
        # cached platform query.
        ns["_sm75_wmma_decode_enabled"].cache_clear()
        assert ns["_sm75_wmma_decode_enabled"]() is False
        ns["_sm75_qsa_cublas_enabled"].cache_clear()
        assert ns["_sm75_qsa_cublas_enabled"]() is False
        assert state["cap_calls"] == 1
    finally:
        if old_wmma is None:
            os.environ.pop("VLLM_SM75_QSA_INDEXER_DECODE_WMMA", None)
        else:
            os.environ["VLLM_SM75_QSA_INDEXER_DECODE_WMMA"] = old_wmma
        if old_cublas is None:
            os.environ.pop("VLLM_SM75_QSA_INDEXER_CUBLAS", None)
        else:
            os.environ["VLLM_SM75_QSA_INDEXER_CUBLAS"] = old_cublas


def test_fallback_canonicalizer_failure_is_cached():
    ns, state, logger = _load_det_topk_helpers()
    state["loader"] = ImportError("missing extension")
    old = os.environ.get("QSA_DET_TOPK_ALLOW_UNCANONICALIZED_FALLBACK")
    try:
        os.environ.pop("QSA_DET_TOPK_ALLOW_UNCANONICALIZED_FALLBACK", None)
        try:
            ns["_require_canonicalizer"]()
        except ImportError:
            pass
        else:
            raise AssertionError("missing extension must fail closed by default")
        assert state["load_calls"] == 1

        os.environ["QSA_DET_TOPK_ALLOW_UNCANONICALIZED_FALLBACK"] = "1"
        assert ns["_require_canonicalizer"]() is None
        assert ns["_require_canonicalizer"]() is None
        assert state["load_calls"] == 2
        assert len(logger.warnings) == 1
    finally:
        if old is None:
            os.environ.pop("QSA_DET_TOPK_ALLOW_UNCANONICALIZED_FALLBACK", None)
        else:
            os.environ["QSA_DET_TOPK_ALLOW_UNCANONICALIZED_FALLBACK"] = old


def test_successful_canonicalizer_is_cached():
    ns, state, _ = _load_det_topk_helpers()
    canonicalizer = lambda *args: None
    state["loader"] = SimpleNamespace(canonicalize_topk=canonicalizer)
    assert ns["_require_canonicalizer"]() is canonicalizer
    assert ns["_require_canonicalizer"]() is canonicalizer
    assert state["load_calls"] == 1


class _FakeCuda:
    def __init__(self):
        self.capture_calls = 0
        self.capturing = False

    def current_device(self):
        return 0

    def is_current_stream_capturing(self):
        self.capture_calls += 1
        return self.capturing


class _FakeTorch:
    def __init__(self):
        self.cuda = _FakeCuda()
        self.float16 = "float16"
        self.int32 = "int32"
        self.float32 = "float32"


class _FakeDevice:
    def __init__(self, index=0, kind="cuda"):
        self.index = index
        self.type = kind


class _FakeTensor:
    def __init__(
        self,
        shape,
        dtype,
        *,
        device=None,
        strides=None,
        ptr=0,
        contiguous=True,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device or _FakeDevice()
        self._strides = (
            tuple(strides)
            if strides is not None
            else tuple(
                int(
                    __import__("math").prod(self.shape[i + 1 :])
                )
                for i in range(len(shape))
            )
        )
        self._ptr = ptr
        self._contiguous = contiguous
        self._numel = int(__import__("math").prod(shape)) if shape else 1

    @property
    def is_cuda(self):
        return self.device.type == "cuda"

    def dim(self):
        return len(self.shape)

    def size(self, dim):
        return self.shape[dim]

    def stride(self, dim):
        return self._strides[dim]

    def data_ptr(self):
        return self._ptr

    def numel(self):
        return self._numel

    def is_contiguous(self):
        return self._contiguous


def _load_launch_helper():
    source = SM75_INDEXER_SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source, str(SM75_INDEXER_SOURCE))
    selected = []
    wanted_globals = {
        "_INT32_MAX",
        "_MAX_COLUMNS",
        "_LOGGED_DECODE_CAPTURE",
        "_LOGGED_DECODE_EAGER",
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "launch_qsa_indexer_decode":
            selected.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(
                isinstance(target, ast.Name) and target.id in wanted_globals
                for target in targets
            ):
                selected.append(node)
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    torch_fake = _FakeTorch()
    logger = _FakeLogger()

    def load_extension():
        return SimpleNamespace(qsa_indexer_wmma_launch=lambda *args: None)

    load_extension.cache_info = lambda: SimpleNamespace(currsize=1)
    namespace = {
        "torch": torch_fake,
        "logger": logger,
        "_load_extension": load_extension,
        "_ensure_carveout": lambda extension, device: None,
        "_get_sm_count": lambda device: 80,
        "_CARVEOUT_DONE": {0},
        "_SM_COUNT_CACHE": {0: 80},
    }
    exec(compile(module, str(SM75_INDEXER_SOURCE), "exec"), namespace)
    return namespace, torch_fake, logger


def test_wmma_decode_route_logs_once_per_mode_then_stops_querying():
    ns, torch_fake, logger = _load_launch_helper()
    device = _FakeDevice()
    q = _FakeTensor((1, 4, 128), "float16", device=device, ptr=0)
    k_cache = _FakeTensor((64, 64, 1, 128), "float16", device=device, ptr=0)
    page_table = _FakeTensor((1, 64), "int32", device=device, ptr=0)
    visible = _FakeTensor((1,), "int32", device=device, ptr=0)
    logits = _FakeTensor((1, 4096), "float32", device=device, ptr=0)
    assert ns["launch_qsa_indexer_decode"](
        q, k_cache, page_table, visible, logits, 1
    )
    assert len(logger.infos) == 1
    assert "eager" in logger.infos[0]
    torch_fake.cuda.capturing = True
    assert ns["launch_qsa_indexer_decode"](
        q, k_cache, page_table, visible, logits, 1
    )
    assert len(logger.infos) == 2
    assert "capture" in logger.infos[1]
    capture_calls = torch_fake.cuda.capture_calls
    for _ in range(3):
        assert ns["launch_qsa_indexer_decode"](
            q, k_cache, page_table, visible, logits, 1
        )
    assert torch_fake.cuda.capture_calls == capture_calls
    assert len(logger.infos) == 2


def test_all_capability_queries_use_cached_helper():
    source = DET_TOPK_SOURCE.read_text(encoding="utf-8")
    assert source.count("current_platform.get_device_capability()") == 1


if __name__ == "__main__":
    tests = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_")
    ]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"QSA indexer hot-path CPU checks passed ({len(tests)} tests)")
