# SPDX-License-Identifier: Apache-2.0
"""CPU/stub checks for Muse W4A8 (and wint8 ops) scratch-workspace guards.

These tests load the repository ``w4a8.py`` / ``ops.py`` with a stub ``torch``
module, so they run on a CPU-only host without the CUDA extension or a
compiled ``libw4a8.so``.  They cover:

* scratch-key isolation by CUDA device and current stream;
* capture-safe private allocation and non-cached growth;
* explicit rejection of wrong dtype / numel / non-contiguous / expanded /
  wrong-device scratch inputs before any native call;
* wint8 ``ops.py`` explicit-buffer validation.

Usage::

    python3 tests/standalone_tests/test_muse_w4a8_scratch.py
    pytest -q tests/standalone_tests/test_muse_w4a8_scratch.py
"""

from __future__ import annotations

import ctypes
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
W4A8_PATH = ROOT / "docker/sm75/runtime/muse/vllm_sm75_muse/w4a8.py"
W4A8_CU_PATH = ROOT / "docker/sm75/runtime/muse/vllm_sm75_muse/w4a8.cu"
WINT8_OPS_PATH = ROOT / "docker/sm75/runtime/w_int8/vllm_sm75_wint8/ops.py"
MUSE_FAST_PATH = ROOT / "docker/sm75/runtime/muse/vllm_sm75_muse/muse_fast.py"


class _FakeFunc:
    def __init__(self, name):
        self.name = name
        self.argtypes = None
        self.restype = None
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return 0


class _FakeLib:
    def __init__(self):
        self.funcs = {}

    def __getattr__(self, name):
        fn = _FakeFunc(name)
        self.funcs[name] = fn
        setattr(self, name, fn)
        return fn


class FakeDType:
    def __init__(self, name):
        self.name = name
        self.is_floating_point = name in ("float16", "float32", "bfloat16")

    def __repr__(self):
        return self.name

    def __eq__(self, other):
        return isinstance(other, FakeDType) and other.name == self.name

    def __hash__(self):
        return hash(self.name)


F16 = FakeDType("float16")
F32 = FakeDType("float32")
U8 = FakeDType("uint8")
I32 = FakeDType("int32")


class FakeDevice:
    def __init__(self, type="cuda", index=0):
        self.type = type
        self.index = index

    def __eq__(self, other):
        return (
            isinstance(other, FakeDevice)
            and other.type == self.type
            and other.index == self.index
        )

    def __hash__(self):
        return hash((self.type, self.index))

    def __repr__(self):
        return f"{self.type}:{self.index}"


class FakeTensor:
    def __init__(
        self,
        shape,
        *,
        dtype=F16,
        device=None,
        stride=None,
        ptr=None,
        version=1,
        contiguous=None,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device if device is not None else FakeDevice()
        self._stride = tuple(stride) if stride is not None else _contig_stride(shape)
        self._contiguous = (
            contiguous
            if contiguous is not None
            else (self._stride == _contig_stride(shape))
        )
        self._ptr = ptr if ptr is not None else id(self)
        self._version = version
        self._slices = []

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def is_cuda(self):
        return self.device.type == "cuda"

    def stride(self):
        return self._stride

    def is_contiguous(self):
        return self._contiguous

    def data_ptr(self):
        return self._ptr

    def numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def element_size(self):
        return 1 if self.dtype in (U8,) else 2

    def __getitem__(self, item):
        if not isinstance(item, slice):
            raise TypeError(item)
        # Return a view over the first ``stop`` elements with the same storage
        # and metadata (matching how a real tensor slice keeps its base ptr).
        n = item.indices(self.numel())[1] if self.ndim == 1 else 0
        if self.ndim == 1:
            assert self.shape[0] >= 1
            n = item.stop if item.stop is not None else self.shape[0]
            view = FakeTensor(
                (n,),
                dtype=self.dtype,
                device=self.device,
                stride=(1,),
                ptr=self._ptr,
                contiguous=True,
            )
            self._slices.append(view)
            return view
        view = FakeTensor(
            (0,),
            dtype=self.dtype,
            device=self.device,
            stride=(1,),
            ptr=self._ptr,
            contiguous=True,
        )
        self._slices.append(view)
        return view


def _contig_stride(shape):
    stride = []
    acc = 1
    for dim in reversed(shape):
        stride.append(acc)
        acc *= max(dim, 1)
    return tuple(reversed(stride))


def _make_torch_stub():
    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = FakeTensor
    torch_mod.device = FakeDevice
    torch_mod.dtype = FakeDType
    torch_mod.float16 = F16
    torch_mod.float32 = F32
    torch_mod.uint8 = U8
    torch_mod.int32 = I32
    torch_mod.zeros = lambda *a, **k: FakeTensor((0,), dtype=U8)
    torch_mod.uint8 = U8
    torch_mod.int32 = I32
    torch_mod.float32 = F32
    torch_mod.float16 = F16
    torch_mod.empty = lambda shape, dtype=F32, device=None: FakeTensor(
        shape if isinstance(shape, tuple) else (shape,),
        dtype=dtype,
        device=device,
    )
    cuda = types.SimpleNamespace(
        current_stream=lambda device=None: types.SimpleNamespace(
            cuda_stream=111
        ),
        is_current_stream_capturing=lambda: False,
    )
    torch_mod.cuda = cuda
    torch_mod.distributed = types.SimpleNamespace()
    return torch_mod


def _load_w4a8():
    torch_mod = _make_torch_stub()
    lib = _FakeLib()
    spec = importlib.util.spec_from_file_location(
        "muse_w4a8_scratch_test", W4A8_PATH
    )
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "modules", {**sys.modules, "torch": torch_mod}), patch.object(
        ctypes, "CDLL", return_value=lib
    ):
        spec.loader.exec_module(module)
    module._test_torch = torch_mod
    module._test_lib = lib
    return module


def _set_stream(torch_mod, stream_id):
    torch_mod.cuda.current_stream = lambda device=None: types.SimpleNamespace(
        cuda_stream=stream_id
    )


def _set_capturing(torch_mod, value):
    torch_mod.cuda.is_current_stream_capturing = lambda: value


def test_w4a8_key_is_isolated_per_stream_and_device():
    w4a8 = _load_w4a8()
    torch_mod = w4a8._test_torch
    w4a8.clear_workspaces()
    x = FakeTensor((4, 512))
    _set_stream(torch_mod, 111)
    a = w4a8.get_workspace(x, 4, 512)
    a2 = w4a8.get_workspace(x, 4, 512)
    assert [t.data_ptr() for t in a] == [t.data_ptr() for t in a2]
    _set_stream(torch_mod, 222)
    b = w4a8.get_workspace(x, 4, 512)
    assert [t.data_ptr() for t in a] != [t.data_ptr() for t in b]
    _set_stream(torch_mod, 111)
    x_dev1 = FakeTensor((4, 512), device=FakeDevice(index=1))
    c = w4a8.get_workspace(x_dev1, 4, 512)
    assert [t.data_ptr() for t in a] != [t.data_ptr() for t in c]
    assert len(w4a8._WORKSPACES) == 3


def test_w4a8_capture_uses_private_allocations():
    w4a8 = _load_w4a8()
    torch_mod = w4a8._test_torch
    w4a8.clear_workspaces()
    x = FakeTensor((4, 512))
    _set_stream(torch_mod, 111)
    _set_capturing(torch_mod, True)
    first = w4a8.get_workspace(x, 4, 512)
    second = w4a8.get_workspace(x, 4, 512)
    assert w4a8._WORKSPACES == {}
    assert [t.data_ptr() for t in first] != [t.data_ptr() for t in second]
    # Capturing must never consult or grow a previously cached workspace.
    _set_capturing(torch_mod, False)
    cached = w4a8.get_workspace(x, 4, 512)
    _set_capturing(torch_mod, True)
    captured = w4a8.get_workspace(x, 4, 512)
    assert [t.data_ptr() for t in captured] != [t.data_ptr() for t in cached]
    assert len(w4a8._WORKSPACES) == 1


def test_w4a8_growth_is_stream_scoped():
    w4a8 = _load_w4a8()
    torch_mod = w4a8._test_torch
    w4a8.clear_workspaces()
    _set_stream(torch_mod, 111)
    x_small = FakeTensor((4, 512))
    small = w4a8.get_workspace(x_small, 4, 512)
    x_big = FakeTensor((4096, 512))
    big = w4a8.get_workspace(x_big, 4096, 512)
    assert [t.data_ptr() for t in big] != [t.data_ptr() for t in small]


def test_w4a8_fused_allowance_and_strict_default():
    w4a8 = _load_w4a8()
    torch_mod = w4a8._test_torch
    w4a8.clear_workspaces()
    _set_stream(torch_mod, 111)
    # The fused SwiGLU consumer reads [rows, 2*k] and writes [rows, k].
    fused_in = FakeTensor((1024, 19968))
    codes, sums, scales = w4a8.get_workspace(
        fused_in, 1024, 9984, input_width=19968
    )
    mpad = (1024 + 63) // 64 * 64
    groups = 9984 // 256
    sum_stride = (1024 + 7) // 8 * 8
    assert codes.numel() == mpad * 9984
    assert sums.numel() == groups * sum_stride
    assert scales.numel() == 1024
    # Ordinary callers stay strict: neither the fused input nor a wrong
    # explicit input_width is accepted without opting in.
    _expect_value_error(
        lambda: w4a8.get_workspace(fused_in, 1024, 9984), "shape"
    )
    _expect_value_error(
        lambda: w4a8.get_workspace(FakeTensor((8, 768)), 8, 512, input_width=768),
        "multiple of k",
    )
    _expect_value_error(
        lambda: w4a8.get_workspace(FakeTensor((8, 512)), 8, 512, input_width=1024),
        "shape",
    )
    _expect_value_error(
        lambda: w4a8.get_workspace(
            FakeTensor((8, 512), dtype=F32), 8, 512, input_width=512
        ),
        "FP16",
    )
    _expect_value_error(
        lambda: w4a8.get_workspace(
            FakeTensor((8, 512), stride=(0, 1), contiguous=False),
            8,
            512,
            input_width=512,
        ),
        "contiguous",
    )


def test_silu_quant_fused_input_regression():
    """Muse INT4 TP2 startup: silu_quant reads [rows, 2*k] for a [rows, k] scratch."""
    w4a8 = _load_w4a8()
    torch_mod = w4a8._test_torch
    w4a8.clear_workspaces()
    _set_stream(torch_mod, 111)
    muse_fast = _load_muse_fast(w4a8)
    gate_up = FakeTensor((1024, 19968))
    result = muse_fast.silu_quant(gate_up)
    assert result is not None, "fused silu_quant must accept contiguous FP16 gate/up"
    shape, rows, k, codes, sums, scales = result
    assert shape == (1024, 9984)
    assert rows == 1024
    assert k == 9984
    mpad = (1024 + 63) // 64 * 64
    groups = 9984 // 256
    sum_stride = (1024 + 7) // 8 * 8
    assert codes.numel() == mpad * 9984
    assert sums.numel() == groups * sum_stride
    assert scales.numel() == 1024
    calls = w4a8._test_lib.funcs["muse_w4a8_silu_quantize"].calls
    assert len(calls) == 1
    assert calls[0][4] == 1024 and calls[0][5] == 111
    # Rejected inputs still fall back to the non-fused path (None).
    try:
        assert muse_fast.silu_quant(FakeTensor((1024, 9984))) is None
        assert muse_fast.silu_quant(FakeTensor((1024, 19968), dtype=F32)) is None
        assert (
            muse_fast.silu_quant(
                FakeTensor((1024, 19968), stride=(0, 1), contiguous=False)
            )
            is None
        )
    finally:
        muse_fast._restore_stub_modules()


def _expect_value_error(fn, needle):
    try:
        fn()
    except ValueError as exc:
        assert needle in str(exc), (needle, str(exc))
        return
    raise AssertionError(f"expected ValueError containing {needle!r}")


def test_w4a8_input_validation():
    w4a8 = _load_w4a8()
    torch_mod = w4a8._test_torch
    w4a8.clear_workspaces()
    _set_stream(torch_mod, 111)
    _expect_value_error(
        lambda: w4a8.get_workspace(FakeTensor((4, 512), dtype=F32), 4, 512),
        "FP16",
    )
    _expect_value_error(
        lambda: w4a8.get_workspace(FakeTensor((4, 512)), 5, 512),
        "shape",
    )
    _expect_value_error(
        lambda: w4a8.get_workspace(FakeTensor((4, 512)), 4, 128),
        "multiple of 256",
    )
    _expect_value_error(
        lambda: w4a8.get_workspace(FakeTensor((4, 512)), -1, 512),
        "rows",
    )
    expanded = FakeTensor((4, 512), stride=(0, 1), contiguous=False)
    _expect_value_error(
        lambda: w4a8.get_workspace(expanded, 4, 512),
        "contiguous",
    )
    cpu = FakeTensor((4, 512), device=FakeDevice("cpu", None))
    _expect_value_error(
        lambda: w4a8.get_workspace(cpu, 4, 512),
        "CUDA",
    )
    no_ordinal = FakeTensor((4, 512), device=FakeDevice("cuda", None))
    _expect_value_error(
        lambda: w4a8.get_workspace(no_ordinal, 4, 512),
        "explicit CUDA ordinal",
    )


def test_w4a8_zero_rows_returns_empty_workspace():
    w4a8 = _load_w4a8()
    torch_mod = w4a8._test_torch
    w4a8.clear_workspaces()
    _set_stream(torch_mod, 111)
    codes, sums, scales = w4a8.get_workspace(FakeTensor((0, 512)), 0, 512)
    assert codes.numel() == 0
    assert sums.numel() == 0
    assert scales.numel() == 0
    assert w4a8._WORKSPACES == {}


def test_w4a8_return_stream_uses_single_current_stream_query():
    w4a8 = _load_w4a8()
    torch_mod = w4a8._test_torch
    w4a8.clear_workspaces()
    calls = []
    torch_mod.cuda.current_stream = lambda device=None: (
        calls.append(device) or types.SimpleNamespace(cuda_stream=111)
    )
    x = FakeTensor((4, 512))
    codes, sums, scales, stream = w4a8.get_workspace(
        x, 4, 512, return_stream=True
    )
    assert stream == 111
    assert len(calls) == 1
    default = w4a8.get_workspace(x, 4, 512)
    assert [t.data_ptr() for t in default] == [
        codes.data_ptr(),
        sums.data_ptr(),
        scales.data_ptr(),
    ]


def test_muse_fast_silu_quant_queries_stream_once():
    w4a8 = _load_w4a8()
    torch_mod = w4a8._test_torch
    w4a8.clear_workspaces()
    muse_fast = _load_muse_fast(w4a8)
    calls = []
    original = torch_mod.cuda.current_stream
    torch_mod.cuda.current_stream = lambda device=None: (
        calls.append(device) or types.SimpleNamespace(cuda_stream=111)
    )
    try:
        result = muse_fast.silu_quant(FakeTensor((1024, 19968)))
        assert result is not None
        assert len(calls) == 1
        call = w4a8._test_lib.funcs["muse_w4a8_silu_quantize"].calls[0]
        assert call[5] == 111
    finally:
        torch_mod.cuda.current_stream = original
        muse_fast._restore_stub_modules()


def test_w4a8_cuda_alias_guards_return_error_without_abort():
    source = W4A8_CU_PATH.read_text(encoding="utf-8")
    for name in ("fused_post_attn_norm_quant", "fused_norm_residual"):
        start = source.index(f"int {name}(")
        end = source.index("\n}\n", start) + 3
        body = source[start:end]
        assert "std::abort" not in body, name
        assert "cudaErrorInvalidValue" in body, name


class _FakeLibForOps(_FakeLib):
    pass


def _load_muse_fast(w4a8):
    """Load muse_fast.py as a package sibling of the stub w4a8 module."""
    torch_mod = w4a8._test_torch
    pkg = types.ModuleType("vllm_sm75_muse")
    pkg.__path__ = []
    pkg.w4a8 = w4a8
    lib = _FakeLib()
    spec = importlib.util.spec_from_file_location(
        "vllm_sm75_muse.muse_fast", MUSE_FAST_PATH
    )
    module = importlib.util.module_from_spec(spec)
    saved = {
        name: sys.modules.get(name)
        for name in (
            "torch",
            "vllm_sm75_muse",
            "vllm_sm75_muse.w4a8",
            "vllm_sm75_muse.muse_fast",
        )
    }
    sys.modules["torch"] = torch_mod
    sys.modules["vllm_sm75_muse"] = pkg
    sys.modules["vllm_sm75_muse.w4a8"] = w4a8
    sys.modules["vllm_sm75_muse.muse_fast"] = module

    def _restore():
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value

    module._restore_stub_modules = _restore
    try:
        with patch.object(ctypes, "CDLL", return_value=lib):
            spec.loader.exec_module(module)
    except BaseException:
        _restore()
        raise
    return module


def _load_wint8_ops():
    torch_mod = _make_torch_stub()
    torch_mod.Tensor = FakeTensor
    lib = _FakeLibForOps()
    spec = importlib.util.spec_from_file_location(
        "muse_wint8_ops_scratch_test", WINT8_OPS_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        with patch.object(
            sys, "modules", {**sys.modules, "torch": torch_mod}
        ), patch.object(ctypes, "CDLL", return_value=lib):
            spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    module._test_torch = torch_mod
    return module


def test_test_double_contract_for_ops():
    """The stub torch must satisfy ops.py's isinstance/attribute contract."""
    torch_mod = _make_torch_stub()
    t = torch_mod.empty((4,), dtype=torch_mod.float16, device=FakeDevice())
    assert isinstance(t, torch_mod.Tensor)
    assert t.dtype == torch_mod.float16
    assert t.device == FakeDevice()
    import ast
    tree = ast.parse(WINT8_OPS_PATH.read_text())
    fields = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "ActQuant":
            fields = [
                stmt.target.id
                for stmt in node.body
                if isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
            ]
    for field in ("rows", "k", "kpad", "groups", "group_size"):
        assert field in fields, (field, fields)


def test_wint8_ops_workspace_isolated_per_stream():
    ops = _load_wint8_ops()
    torch_mod = ops._test_torch
    ops.clear_workspace()
    _set_stream(torch_mod, 111)
    dev = FakeDevice()
    a = ops._workspace_for(dev, 4, 512, 2)
    a2 = ops._workspace_for(dev, 4, 512, 2)
    assert [t.data_ptr() for t in a] == [t.data_ptr() for t in a2]
    _set_stream(torch_mod, 222)
    b = ops._workspace_for(dev, 4, 512, 2)
    assert [t.data_ptr() for t in a] != [t.data_ptr() for t in b]
    assert len(ops._WORKSPACES) == 2


def test_wint8_ops_capture_private_and_zero_rows():
    ops = _load_wint8_ops()
    torch_mod = ops._test_torch
    ops.clear_workspace()
    _set_stream(torch_mod, 111)
    dev = FakeDevice()
    _set_capturing(torch_mod, True)
    a = ops._workspace_for(dev, 4, 512, 2)
    b = ops._workspace_for(dev, 4, 512, 2)
    assert [t.data_ptr() for t in a] != [t.data_ptr() for t in b]
    assert ops._WORKSPACES == {}
    _set_capturing(torch_mod, False)
    z = ops._workspace_for(dev, 0, 512, 2)
    assert all(t.numel() == 0 for t in z)
    assert ops._WORKSPACES == {}


def test_wint8_ops_explicit_buffer_validation():
    ops = _load_wint8_ops()
    torch_mod = ops._test_torch
    ops.clear_workspace()
    _set_stream(torch_mod, 111)
    x = FakeTensor((4, 512), dtype=F16, device=FakeDevice())
    rows, k = 4, 512
    kp = ops.padded_k(k)
    groups = ops.group_count(k, 0)
    code_mpad = 64
    sum_stride = 8
    good_codes = FakeTensor((code_mpad * kp,), dtype=U8, device=x.device)
    good_sums = FakeTensor((groups * sum_stride,), dtype=I32, device=x.device)
    good_scales = FakeTensor((rows,), dtype=F32, device=x.device)
    ops.quantize_activations(
        x, 0, codes=good_codes, sums=good_sums, scales=good_scales
    )
    bad_codes = FakeTensor((code_mpad * kp,), dtype=U8, device=x.device, contiguous=False)
    _expect_value_error(
        lambda: ops.quantize_activations(
            x, 0, codes=bad_codes, sums=good_sums, scales=good_scales
        ),
        "contiguous",
    )
    other_dev = FakeDevice(index=1)
    bad_sums = FakeTensor((groups * sum_stride,), dtype=I32, device=other_dev)
    _expect_value_error(
        lambda: ops.quantize_activations(
            x, 0, codes=good_codes, sums=bad_sums, scales=good_scales
        ),
        "must be on",
    )
    short_scales = FakeTensor((rows - 1,), dtype=F32, device=x.device)
    _expect_value_error(
        lambda: ops.quantize_activations(
            x, 0, codes=good_codes, sums=good_sums, scales=short_scales
        ),
        "scales needs",
    )
    expanded = FakeTensor((code_mpad * kp,), dtype=U8, device=x.device, stride=(0,))
    _expect_value_error(
        lambda: ops.quantize_activations(
            x, 0, codes=expanded, sums=good_sums, scales=good_scales
        ),
        "contiguous",
    )


def test_wint8_ops_quantize_queries_stream_once():
    ops = _load_wint8_ops()
    torch_mod = ops._test_torch
    ops.clear_workspace()
    calls = []
    torch_mod.cuda.current_stream = lambda device=None: (
        calls.append(device) or types.SimpleNamespace(cuda_stream=111)
    )
    dev = FakeDevice()
    a = ops._workspace_for(dev, 4, 512, 2)
    assert len(calls) == 1
    a2 = ops._workspace_for(dev, 4, 512, 2)
    assert len(calls) == 2
    assert [t.data_ptr() for t in a] == [t.data_ptr() for t in a2]
    codes, sums, scales, stream = ops._workspace_for(
        dev, 4, 512, 2, return_stream=True
    )
    assert stream == 111
    assert len(calls) == 3
    ops.clear_workspace()
    calls.clear()
    ops.padded_k = lambda width: int(width)
    ops.quantize_activations(FakeTensor((4, 512), dtype=F16), 0)
    assert len(calls) == 1


def test_peer_pipeline_rejects_out_of_bounds_shapes():
    w4a8 = _load_w4a8()
    comm = object.__new__(w4a8.PeerAllReduce)
    comm.chunk_rows = 128
    comm.max_rows = 2048
    comm.max_cols = 8192
    comm.fused_supported = True

    def expect_shape_error(fn):
        try:
            fn()
        except RuntimeError as error:
            assert "outside" in str(error)
        else:
            raise AssertionError("out-of-bounds peer shape was accepted")

    args = (None, None, None, None, None)
    expect_shape_error(
        lambda: comm.run(*args, 2049, 6656, 6656, 6656, 0)
    )
    expect_shape_error(
        lambda: comm.run(*args, 256, 8193, 8193, 8193, 0)
    )
    expect_shape_error(
        lambda: comm.run_fused(*args, 2049, 6656, 6656, 6656, 0)
    )


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"Muse W4A8 scratch CPU/stub checks passed ({len(tests)} tests)")
