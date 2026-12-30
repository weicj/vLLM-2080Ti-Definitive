# SPDX-License-Identifier: Apache-2.0
"""CPU/mock checks for the Muse W4A8 private peer gate and fused fail-closed.

Usage (CPU-only host or inside the vLLM runtime image):

    python3 tests/standalone_tests/test_muse_w4a8_peer_gate.py

The gate lives in ``w4a8.py`` (``_peer_pipeline_allowed``,
``PeerAllReduce.fused_supported`` / ``run_fused``) and ``fractional_q4.py``
(``_w4a8_fused_peer_allowed`` / ``_try_peer_pipeline``).  This file keeps the
gate checks runnable on a branch where the TP2-coordinated peer init is not
present yet; it does not exercise CUDA IPC or the peer kernels.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import os
import sys
import types
from pathlib import Path
from unittest.mock import patch

try:
    import torch as _real_torch
except ModuleNotFoundError:  # CPU-only host without torch installed
    _real_torch = None


def _install_torch_stub():
    """Minimal torch stand-in so the gate logic runs without a GPU stack."""

    class _Device:
        def __init__(self, type="cuda", index=None):
            self.type = type
            self.index = index

        def __repr__(self):
            return f"{self.type}:{self.index}"

    class _Tensor:
        def __init__(self, data=None, dtype=None, device=None):
            self._data = list(data or [])
            self.dtype = dtype
            self.device = device
            self.shape = (len(self._data),)

        def numel(self):
            return len(self._data)

        def tolist(self):
            return list(self._data)

        def item(self):
            return self._data[0]

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _Tensor
    torch_mod.device = _Device
    torch_mod.uint8 = "uint8"
    torch_mod.float32 = "float32"
    torch_mod.float16 = "float16"
    torch_mod.int32 = "int32"
    torch_mod.int64 = "int64"
    torch_mod.nn = types.SimpleNamespace(Module=object, Parameter=object)
    torch_mod.no_grad = lambda: contextlib.nullcontext()
    torch_mod.cuda = types.SimpleNamespace(
        device_count=lambda: 0,
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: False,
        device=lambda device: contextlib.nullcontext(),
        Stream=lambda device=None: types.SimpleNamespace(cuda_stream=0),
        stream=lambda s: contextlib.nullcontext(),
        current_stream=lambda device=None: types.SimpleNamespace(cuda_stream=0),
    )
    torch_mod.distributed = types.SimpleNamespace(
        is_initialized=lambda: False,
        get_world_size=lambda: 1,
        get_rank=lambda: 0,
    )
    sys.modules["torch"] = torch_mod
    sys.modules["torch.distributed"] = torch_mod.distributed
    return torch_mod


if _real_torch is None:
    torch = _install_torch_stub()
else:
    torch = _real_torch

ROOT = Path(__file__).resolve().parents[2]
W4A8_PATH = ROOT / "docker/sm75/runtime/muse/vllm_sm75_muse/w4a8.py"
FQ_PATH = ROOT / "docker/sm75/runtime/muse/fractional_q4.py"


class _FakeFunc:
    pass


class _FakeLib:
    def __getattr__(self, name: str):
        fn = _FakeFunc()
        fn.argtypes = None
        fn.restype = None
        setattr(self, name, fn)
        return fn


def _load_w4a8():
    spec = importlib.util.spec_from_file_location("muse_w4a8_gate_test", W4A8_PATH)
    module = importlib.util.module_from_spec(spec)
    with patch.object(ctypes, "CDLL", return_value=_FakeLib()):
        spec.loader.exec_module(module)
    return module


def _load_fractional_q4(w4a8):
    pkg = types.ModuleType("vllm_sm75_muse")
    pkg.__path__ = []
    pkg.w4a8 = w4a8
    sys.modules["vllm_sm75_muse"] = pkg
    sys.modules["vllm_sm75_muse.w4a8"] = w4a8
    spec = importlib.util.spec_from_file_location(
        "muse_fractional_q4_gate_test", FQ_PATH
    )
    module = importlib.util.module_from_spec(spec)
    if _real_torch is None:
        triton_mod = types.ModuleType("triton")
        tl_mod = types.ModuleType("triton.language")
        triton_mod.jit = lambda fn: fn
        tl_mod.constexpr = int
        triton_mod.language = tl_mod
        sys.modules.setdefault("triton", triton_mod)
        sys.modules.setdefault("triton.language", tl_mod)

        def _module(name, **attrs):
            mod = types.ModuleType(name)
            mod.__path__ = []
            for key, value in attrs.items():
                setattr(mod, key, value)
            sys.modules[name] = mod
            return mod

        _module("triton.language.extra")
        _module(
            "vllm.logger",
            init_logger=lambda name: types.SimpleNamespace(
                warning=lambda *a, **k: None,
                info=lambda *a, **k: None,
            ),
        )
        _module("vllm", __path__=[])
        _module(
            "vllm.distributed",
            tensor_model_parallel_all_reduce=lambda x: x,
        )
        _module(
            "vllm.distributed.parallel_state",
            get_tp_group=lambda: None,
        )
        _module("vllm.model_executor")
        _module("vllm.model_executor.layers")
        _module(
            "vllm.model_executor.layers.linear",
            ColumnParallelLinear=object,
            RowParallelLinear=object,
            LinearBase=object,
            UnquantizedLinearMethod=object,
        )
        _module("vllm.model_executor.layers.quantization")
        _module(
            "vllm.model_executor.layers.quantization.base_config",
            QuantizeMethodBase=object,
        )
        _module(
            "vllm.model_executor.layers.quantization.humming",
            HummingConfig=object,
            HummingLayerQuantizationConfig=object,
            HummingLinearMethod=type("HummingLinearMethod", (), {}),
        )
        _module(
            "vllm.model_executor.layers.quantization.utils",
        )
        _module(
            "vllm.model_executor.layers.quantization.utils.humming",
        )
        _module(
            "vllm.model_executor.layers.quantization.utils.humming.linear",
            get_live_param=lambda layer, name: getattr(layer, name),
        )
        _module(
            "vllm.model_executor.layers.quantization.utils.quant_utils",
        )
        _module(
            "vllm.model_executor.layers.quantization.utils.group_utils",
        )
        _module(
            "vllm.model_executor.layers.vocab_parallel_embedding",
            ParallelLMHead=object,
            VocabParallelEmbedding=object,
        )
        _module("vllm.model_executor.parameter", ModelWeightParameter=object)
        _module("vllm.utils")
        _module("vllm.utils.humming")
    spec.loader.exec_module(module)
    return module


def _patch_tp_group(tp):
    """Patch get_tp_group on the real or stubbed parallel_state module."""
    import vllm.distributed.parallel_state as parallel_state

    return patch.object(parallel_state, "get_tp_group", return_value=tp)


class FakeTPGroup:
    def __init__(self, ranks, global_rank):
        self.ranks = list(ranks)
        self.rank = int(global_rank)
        self.rank_in_group = self.ranks.index(global_rank)
        self.world_size = len(self.ranks)
        self.cpu_group = object()
        self.unique_name = "tp"


class FakePeerComm:
    def __init__(self, *, fused_supported: bool = False) -> None:
        self.calls = []
        self.fused_supported = fused_supported

    def fits(self, rows: int, n: int) -> bool:
        return True

    def run(self, *args) -> None:
        self.calls.append(("run", args))

    def run_fused(self, *args):
        self.calls.append(("run_fused", args))
        return {}


def _make_method(fq):
    method = fq.MuseW4A8LinearMethod.__new__(fq.MuseW4A8LinearMethod)
    method._peer_comm = None
    method._peer_tried = False
    return method


@contextlib.contextmanager
def _clean_peer_env():
    names = (
        "VLLM_DISABLE_CUSTOM_ALL_REDUCE",
        "VLLM_DISABLE_P2P",
        "NCCL_P2P_DISABLE",
        "VLLM_MUSE_W4A8_PEER",
        "VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED",
    )
    saved = {name: os.environ.get(name) for name in names}
    for name in names:
        os.environ.pop(name, None)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def check_peer_launcher_disable_gate(w4a8) -> None:
    # Static contract of the gated peer pipeline (see w4a8.cu for the
    # gemm_pipeline_copy C entry and the per-slot peer_recv/copy_stream
    # buffers).  This test only checks the Python entry gate.
    assert hasattr(w4a8, "PeerAllReduce")
    assert hasattr(w4a8.PeerAllReduce, "run_fused")
    with _clean_peer_env():
        for name in (
            "VLLM_DISABLE_CUSTOM_ALL_REDUCE",
            "VLLM_DISABLE_P2P",
            "NCCL_P2P_DISABLE",
        ):
            os.environ[name] = "1"
            assert w4a8._peer_pipeline_allowed() is False
            assert w4a8.get_peer_comm(12, 12, 13) is None
            os.environ.pop(name)
        assert w4a8._peer_pipeline_allowed() is True
        os.environ["VLLM_MUSE_W4A8_PEER"] = "0"
        assert w4a8._peer_pipeline_allowed() is False
        assert w4a8.get_peer_comm(12, 12, 13) is None
    print("PASS peer pipeline disabled by launcher P2P/custom-AR switches")


def check_fused_peer_guard(w4a8, fq) -> None:
    with _clean_peer_env():
        tp = FakeTPGroup([12, 13], 12)
        method = _make_method(fq)
        layer = types.SimpleNamespace(
            _w4a8_npad=256, _muse_fuse_reduce=True, _w4a8_pending=None
        )
        out = types.SimpleNamespace(device=torch.device("cuda", 12))
        fake_comm = FakePeerComm(fused_supported=False)
        method._peer_comm = fake_comm
        with (
            _patch_tp_group(tp),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            # 256 rows is below the non-fused 512-row gate, so with fused
            # disabled the pipeline declines and leaves NCCL fallback.
            result = method._try_peer_pipeline(
                layer, None, None, None, out, 256, 256, 256, 0
            )
        assert result is False
        assert fake_comm.calls == []

        real_comm = w4a8.PeerAllReduce.__new__(w4a8.PeerAllReduce)
        try:
            real_comm.run_fused(layer, None, None, None, out, 256, 128, 256, 0, 111)
        except RuntimeError as exc:
            assert "fused peer reduce disabled" in str(exc)
        else:
            raise AssertionError("run_fused must fail closed by default")

        with (
            _patch_tp_group(tp),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            result = method._try_peer_pipeline(
                layer, None, None, None, out, 512, 256, 256, 0
            )
        assert result is True
        assert [name for name, _ in fake_comm.calls] == ["run"]
        assert layer._w4a8_pending is None

        os.environ["VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED"] = "1"
        fake_comm.fused_supported = True
        fake_comm.calls.clear()
        with (
            _patch_tp_group(tp),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            result = method._try_peer_pipeline(
                layer, None, None, None, out, 128, 256, 256, 0
            )
        assert result is True
        assert [name for name, _ in fake_comm.calls] == ["run_fused"]
    print("PASS fused peer reduce fails closed unless explicitly trusted")


def main() -> None:
    w4a8 = _load_w4a8()
    fq = _load_fractional_q4(w4a8)
    with _clean_peer_env():
        check_peer_launcher_disable_gate(w4a8)
        check_fused_peer_guard(w4a8, fq)
    print("MUSE W4A8 PEER GATE TESTS PASSED")


if __name__ == "__main__":
    main()
