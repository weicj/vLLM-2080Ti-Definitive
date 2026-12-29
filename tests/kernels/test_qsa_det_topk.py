# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Determinism tests for the graph-safe QSA deterministic top-k op."""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)

import vllm._C_stable_libtorch  # noqa: E402,F401  # registers torch.ops._C

# Resolve through the production loader so these tests cover the bundled
# package lookup path (with QSA_DET_TOPK_DIR as an explicit dev override).
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer  # noqa: E402

qsa_det_topk = qsa_indexer._qsa_det_topk

K = 512
W = 576


def _reference(logits, visible, k=K):
    rows = []
    for r in range(logits.shape[0]):
        width = int(visible[r])
        cols = list(range(width))
        cols.sort(key=lambda c: (-float(logits[r, c]), c))
        rows.append(sorted(cols[:k]))
    return rows


def _make_logits(kind, rows, width=W):
    torch.manual_seed(0)
    if kind == "random":
        return torch.randn(rows, width, device="cuda", dtype=torch.float32)
    if kind == "zeros":
        return torch.zeros(rows, width, device="cuda", dtype=torch.float32)
    x = torch.zeros(rows, width, device="cuda", dtype=torch.float32)
    x[:, :510] = torch.arange(510, 0, -1, device="cuda", dtype=torch.float32)
    x[:, 510:610] = 1.0
    x[:, 610:] = -1.0
    return x


def _run_kernel_and_op(logits, visible, workspace):
    rows = logits.shape[0]
    out = torch.full((rows, K), -1, device="cuda", dtype=torch.int32)
    torch.ops._C.persistent_topk(logits, visible, out, workspace, K, logits.shape[1])
    qsa_det_topk.canonicalize_topk(logits, visible, out, K)
    return out


@pytest.mark.parametrize("kind", ["random", "zeros", "ties"])
@pytest.mark.parametrize("rows", [8, 128])
def test_canonicalize_deterministic(kind: str, rows: int) -> None:
    workspace = torch.empty(1 << 20, device="cuda", dtype=torch.uint8)
    logits = _make_logits(kind, rows)
    visible = torch.full((rows,), W, device="cuda", dtype=torch.int32)
    expected = _reference(logits.cpu(), visible.cpu())
    prev = None
    for _ in range(5):
        out = _run_kernel_and_op(logits, visible, workspace)
        torch.cuda.synchronize()
        got = out.cpu().tolist()
        assert got == expected
        if prev is not None:
            assert got == prev
        prev = got


def test_no_eviction_rows_untouched() -> None:
    rows = 4
    logits = _make_logits("random", rows)
    visible = torch.tensor([100, 511, 512, 512], device="cuda", dtype=torch.int32)
    out = torch.arange(rows * K, device="cuda", dtype=torch.int32).reshape(rows, K)
    original = out.clone()
    qsa_det_topk.canonicalize_topk(logits, visible, out, K)
    torch.cuda.synchronize()
    assert torch.equal(out, original)


@pytest.mark.parametrize("kind", ["random", "zeros", "ties"])
def test_cuda_graph_capture_replay(kind: str) -> None:
    static_logits = _make_logits("random", 4)
    static_visible = torch.full((4,), W, device="cuda", dtype=torch.int32)
    static_out = torch.empty((4, K), device="cuda", dtype=torch.int32)
    static_ws = torch.empty(1 << 20, device="cuda", dtype=torch.uint8)

    def captured_call():
        torch.ops._C.persistent_topk(
            static_logits, static_visible, static_out, static_ws, K, W
        )
        qsa_det_topk.canonicalize_topk(static_logits, static_visible, static_out, K)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            captured_call()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_call()

    for rep in range(3):
        src = _make_logits(kind, 4)
        static_logits.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        expected = _reference(static_logits.cpu(), static_visible.cpu())
        assert static_out.cpu().tolist() == expected
