# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Determinism and shared-memory stress tests for the graph-safe QSA op."""

import random

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires CUDA", allow_module_level=True)

import vllm._C_stable_libtorch  # noqa: E402,F401  # registers torch.ops._C

# Resolve through the production loader so these tests cover the bundled
# package lookup path (with QSA_DET_TOPK_DIR as an explicit dev override).
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer  # noqa: E402

K = 512
W = 576


def _det_topk():
    # Lazy loader: importing qsa_indexer must not load the extension; the
    # Qwen4 execution path / tests resolve it explicitly here.
    return qsa_indexer._get_qsa_det_topk()


def _reference(logits, visible, k=K):
    rows = []
    width = int(logits.shape[1])
    for r in range(logits.shape[0]):
        eff = min(int(visible[r]), width)
        if eff <= k:
            rows.append(None)
            continue
        cols = list(range(eff))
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


def _make_tie_logits_cpu(rows, width, above_count, tie_start, tie_count, threshold=1.0):
    x = torch.full((rows, width), -1.0, dtype=torch.float32)
    if above_count:
        vals = torch.arange(above_count, 0, -1, dtype=torch.float32) + threshold
        x[:, :above_count] = vals
    end = tie_start + tie_count
    assert tie_start >= above_count and end <= width
    x[:, tie_start:end] = threshold
    return x


def _make_upstream_out(logits_cpu, visible, k, rng, perturb=True):
    """Build a valid upstream top-k result (with arbitrary tie subset/order)."""
    rows = []
    width = int(logits_cpu.shape[1])
    for r in range(int(logits_cpu.shape[0])):
        eff = min(int(visible[r]), width)
        if eff <= k:
            # No-eviction rows must be preserved byte-for-byte by the op.
            rows.append([(-1 if i % 3 == 0 else k - i) for i in range(k)])
            continue
        scores = [float(x) for x in logits_cpu[r, :eff].tolist()]
        threshold = sorted(scores, reverse=True)[k - 1]
        above = [i for i, s in enumerate(scores) if s > threshold]
        ties = [i for i, s in enumerate(scores) if s == threshold]
        remaining = k - len(above)
        assert 0 < remaining <= len(ties)
        chosen_ties = rng.sample(ties, remaining) if perturb else ties[:remaining]
        chosen = above + chosen_ties
        assert len(chosen) == k
        if perturb:
            rng.shuffle(chosen)
        rows.append(chosen)
    return torch.tensor(rows, dtype=torch.int32)


def _call_canonicalize(logits, visible, out, k=K):
    _det_topk().canonicalize_topk(logits, visible, out, k)
    torch.cuda.synchronize()


def _run_kernel_and_op(logits, visible, workspace, k=K):
    rows = logits.shape[0]
    out = torch.full((rows, k), -1, device="cuda", dtype=torch.int32)
    torch.ops._C.persistent_topk(logits, visible, out, workspace, k, logits.shape[1])
    _det_topk().canonicalize_topk(logits, visible, out, k)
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
    _det_topk().canonicalize_topk(logits, visible, out, K)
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
        _det_topk().canonicalize_topk(static_logits, static_visible, static_out, K)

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


@pytest.mark.parametrize("rows", [8, 64])
def test_all_equal_logits_eviction(rows: int) -> None:
    """All-equal eviction rows: canonical output is the lowest K indices."""
    width = 2049
    rng = random.Random(1234 + rows)
    logits_cpu = _make_tie_logits_cpu(rows, width, 0, 0, width, 0.0)
    visible_cpu = torch.full((rows,), width, dtype=torch.int32)
    upstream = _make_upstream_out(logits_cpu, visible_cpu, K, rng, perturb=True)
    # Ensure the upstream subset is not already trivially sorted/lowest.
    assert upstream[0].tolist() != list(range(K))
    logits = logits_cpu.cuda()
    visible = visible_cpu.cuda()
    out = upstream.cuda()
    _call_canonicalize(logits, visible, out)
    assert out.cpu().tolist() == [list(range(K)) for _ in range(rows)]


@pytest.mark.parametrize(
    "width,above,tie_start,tie_count",
    [
        (2049, 511, 511, 800),  # threshold starts at tile-1 end; above=K-1
        (2049, 255, 256, 900),  # threshold spans tile boundary at 256/512
        (4096, 100, 1024, 1500),  # ties span several late tiles
        (2049, 0, 700, 1300),  # all-equal threshold, starts after tile 2
        (8192, 300, 1500, 4000),  # wide multi-tile scan
    ],
)
def test_multi_tile_threshold_ties(
    width: int, above: int, tie_start: int, tie_count: int
) -> None:
    rows = 8
    rng = random.Random(width * 17 + above + tie_start)
    logits_cpu = _make_tie_logits_cpu(rows, width, above, tie_start, tie_count, 1.0)
    visible_cpu = torch.full((rows,), width, dtype=torch.int32)
    expected = _reference(logits_cpu, visible_cpu, K)
    upstream = _make_upstream_out(logits_cpu, visible_cpu, K, rng, perturb=True)
    out = upstream.cuda()
    _call_canonicalize(logits_cpu.cuda(), visible_cpu.cuda(), out)
    assert out.cpu().tolist() == expected


@pytest.mark.parametrize("block_topk", [16, 64, 512])
def test_block_topk_visible_boundaries(block_topk: int) -> None:
    width = 1536
    rng = random.Random(block_topk)
    logits_cpu = _make_tie_logits_cpu(1, width, 0, 0, width, 0.0)
    visible_values = [
        0,
        1,
        block_topk - 1,
        block_topk,
        block_topk + 1,
        min(width, block_topk + 255),
        width - 1,
        width,
        width + 1,
        width + 100,
    ]
    # Keep the above-threshold tail populated for every row too.
    logits_cpu = logits_cpu.repeat(len(visible_values), 1)
    for r in range(len(visible_values)):
        logits_cpu[r, : min(block_topk - 1, 7)] = torch.arange(
            min(block_topk - 1, 7), 0, -1, dtype=torch.float32
        ) + 10.0
    visible_cpu = torch.tensor(visible_values, dtype=torch.int32)
    expected = _reference(logits_cpu, visible_cpu, block_topk)
    upstream = _make_upstream_out(logits_cpu, visible_cpu, block_topk, rng, perturb=True)
    out = upstream.cuda()
    _call_canonicalize(
        logits_cpu.cuda(), visible_cpu.cuda(), out, k=block_topk
    )
    got = out.cpu().tolist()
    for r, exp in enumerate(expected):
        if exp is None:
            assert got[r] == upstream[r].tolist()
        else:
            assert got[r] == exp


@pytest.mark.parametrize(
    "width,above,tie_start,tie_count",
    [
        (576, 100, 100, 300),
        (2049, 100, 512, 1000),
        (4096, 0, 0, 4096),
    ],
)
def test_random_upstream_perturbation(
    width: int, above: int, tie_start: int, tie_count: int
) -> None:
    rows = 16
    logits_cpu = _make_tie_logits_cpu(rows, width, above, tie_start, tie_count, 2.0)
    visible_cpu = torch.full((rows,), width, dtype=torch.int32)
    expected = _reference(logits_cpu, visible_cpu, K)
    logits = logits_cpu.cuda()
    visible = visible_cpu.cuda()
    for seed in range(12):
        rng = random.Random(seed + width)
        upstream = _make_upstream_out(
            logits_cpu, visible_cpu, K, rng, perturb=True
        ).cuda()
        _call_canonicalize(logits, visible, upstream)
        assert upstream.cpu().tolist() == expected


def test_repeated_stress_multitile() -> None:
    """Repeated multi-tile canonicalization with many rows and tied ties."""
    rows = 64
    width = 2049
    rng = random.Random(20261229)
    logits_cpu = _make_tie_logits_cpu(rows, width, 37, 256, 1500, 3.0)
    visible_cpu = torch.full((rows,), width, dtype=torch.int32)
    expected = _reference(logits_cpu, visible_cpu, K)
    logits = logits_cpu.cuda()
    visible = visible_cpu.cuda()
    for it in range(40):
        upstream = _make_upstream_out(
            logits_cpu, visible_cpu, K, rng, perturb=True
        ).cuda()
        _call_canonicalize(logits, visible, upstream)
        assert upstream.cpu().tolist() == expected, f"iteration {it}"


@pytest.mark.parametrize("kind", ["ties", "zeros"])
def test_cuda_graph_multitile_canonicalize(kind: str) -> None:
    rows = 4
    width = 2049
    logits_cpu = (
        _make_tie_logits_cpu(rows, width, 123, 700, 1200, 1.0)
        if kind == "ties"
        else torch.zeros(rows, width, dtype=torch.float32)
    )
    visible_cpu = torch.full((rows,), width, dtype=torch.int32)
    expected = _reference(logits_cpu, visible_cpu, K)
    rng = random.Random(7)
    static_out = _make_upstream_out(logits_cpu, visible_cpu, K, rng, perturb=True).cuda()
    static_logits = logits_cpu.cuda()
    static_visible = visible_cpu.cuda()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            _det_topk().canonicalize_topk(
                static_logits, static_visible, static_out, K
            )
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _det_topk().canonicalize_topk(static_logits, static_visible, static_out, K)
    for rep in range(3):
        static_out.copy_(
            _make_upstream_out(logits_cpu, visible_cpu, K, rng, perturb=True).cuda()
        )
        graph.replay()
        torch.cuda.synchronize()
        assert static_out.cpu().tolist() == expected


def test_qsa_det_topk_abi_contract() -> None:
    op = _det_topk()
    assert callable(op.canonicalize_topk)
    assert op.API_VERSION == 2
    assert op.API_CONTRACT == "qsa_det_topk.v2"
    assert op.FAILURE_SENTINEL == -1
    assert op.SUPPORTS_FAILURE_SENTINEL is True


@pytest.mark.parametrize("block_topk", [16, 64, 512])
def test_visible_boundary_width_clamp(block_topk: int) -> None:
    """visible=0/1/K-1/K/K+1/width/width+1 around small, near-K and wider rows."""
    rng = random.Random(700 + block_topk)
    for width in (block_topk, block_topk + 1, block_topk + 257):
        visible_values = [
            0,
            1,
            block_topk - 1,
            block_topk,
            block_topk + 1,
            width,
            width + 1,
        ]
        rows = len(visible_values)
        logits_cpu = torch.zeros(rows, width, dtype=torch.float32)
        if width > 1:
            n = min(width, 5)
            logits_cpu[:, :n] = (
                torch.arange(n, 0, -1, dtype=torch.float32) + 1.0
            )
        visible_cpu = torch.tensor(visible_values, dtype=torch.int32)
        expected = _reference(logits_cpu, visible_cpu, block_topk)
        upstream = _make_upstream_out(
            logits_cpu, visible_cpu, block_topk, rng, perturb=True
        )
        out = upstream.cuda()
        _call_canonicalize(
            logits_cpu.cuda(), visible_cpu.cuda(), out, k=block_topk
        )
        got = out.cpu().tolist()
        for r, exp in enumerate(expected):
            if exp is None:
                assert got[r] == upstream[r].tolist()
            else:
                assert got[r] == exp


@pytest.mark.parametrize(
    "block_topk,width", [(16, 1536), (64, 2049), (512, 2049)]
)
def test_invalid_upstream_fills_sentinel(block_topk: int, width: int) -> None:
    rows = 6
    logits_cpu = _make_tie_logits_cpu(
        rows, width, block_topk - 1, block_topk - 1, 1, 1.0
    )
    visible_cpu = torch.full((rows,), width, dtype=torch.int32)
    base = torch.full((rows, block_topk), 12345, dtype=torch.int32)
    base[0].fill_(-1)
    base[1].fill_(width)
    base[2].fill_(width + block_topk)
    base[3, : block_topk // 2] = torch.arange(
        block_topk // 2, dtype=torch.int32
    )
    base[5].zero_()  # K valid but duplicated index 0 -> incomplete scan
    expected = [[-1] * block_topk for _ in range(rows)]
    logits = logits_cpu.cuda()
    visible = visible_cpu.cuda()
    for _ in range(3):
        out = base.clone().cuda()
        _call_canonicalize(logits, visible, out, k=block_topk)
        assert out.cpu().tolist() == expected


def test_nan_logits_rows_fill_sentinel() -> None:
    block_topk = 64
    width = 2049
    rows = 4
    logits_cpu = torch.zeros(rows, width, dtype=torch.float32)
    logits_cpu[0, :] = float("nan")
    logits_cpu[1, :] = float("nan")
    logits_cpu[2, 0] = float("nan")
    visible_cpu = torch.full((rows,), width, dtype=torch.int32)
    out_cpu = torch.arange(rows * block_topk, dtype=torch.int32).reshape(
        rows, block_topk
    ) % width
    out_cpu[1].fill_(-1)
    out_cpu[2, 0] = 0  # selected entry has a NaN score
    out = out_cpu.cuda()
    _call_canonicalize(
        logits_cpu.cuda(), visible_cpu.cuda(), out, k=block_topk
    )
    got = out.cpu().tolist()
    assert got[0] == [-1] * block_topk
    assert got[1] == [-1] * block_topk
    assert got[2] == [-1] * block_topk
    assert got[3] == list(range(block_topk))


@pytest.mark.parametrize("block_topk,width", [(512, 1536), (512, 2049)])
def test_pipeline_all_nan_rows_fill_sentinel(
    block_topk: int, width: int
) -> None:
    rows = 4
    logits = torch.full(
        (rows, width), float("nan"), device="cuda", dtype=torch.float32
    )
    visible = torch.full(
        (rows,), width, dtype=torch.int32, device="cuda"
    )
    workspace = torch.empty(1 << 20, device="cuda", dtype=torch.uint8)
    expected = [[-1] * block_topk for _ in range(rows)]
    for _ in range(3):
        out = _run_kernel_and_op(
            logits, visible, workspace, k=block_topk
        )
        torch.cuda.synchronize()
        assert out.cpu().tolist() == expected


@pytest.mark.parametrize("width", [576, 2049])
def test_inf_logits_canonical(width: int) -> None:
    rows = 5
    logits_cpu = torch.empty(rows, width, dtype=torch.float32)
    for r in range(rows):
        logits_cpu[r] = (
            torch.arange(width, 0, -1, dtype=torch.float32) * 0.01
        )
    logits_cpu[0, :] = float("inf")
    logits_cpu[1, :] = float("-inf")
    logits_cpu[2, :300] = float("inf")
    logits_cpu[3, :300] = float("-inf")
    logits_cpu[4, :100] = float("inf")
    logits_cpu[4, 100:200] = float("-inf")
    visible_cpu = torch.full((rows,), width, dtype=torch.int32)
    expected = _reference(logits_cpu, visible_cpu, K)
    rng = random.Random(width)
    logits = logits_cpu.cuda()
    visible = visible_cpu.cuda()
    for _ in range(2):
        upstream = _make_upstream_out(
            logits_cpu, visible_cpu, K, rng, perturb=True
        ).cuda()
        _call_canonicalize(logits, visible, upstream)
        assert upstream.cpu().tolist() == expected


def test_duplicate_upstream_output_fills_sentinel() -> None:
    block_topk = 64
    width = 1536
    rows = 2
    logits_cpu = _make_tie_logits_cpu(
        rows, width, block_topk - 1, block_topk - 1, 1, 1.0
    )
    visible_cpu = torch.full((rows,), width, dtype=torch.int32)
    out = torch.zeros((rows, block_topk), dtype=torch.int32).cuda()
    _call_canonicalize(
        logits_cpu.cuda(), visible_cpu.cuda(), out, k=block_topk
    )
    assert out.cpu().tolist() == [[-1] * block_topk, [-1] * block_topk]


def test_cuda_graph_failure_and_valid_rows() -> None:
    width = 2049
    rows = 4
    rng = random.Random(99)
    logits_cpu = _make_tie_logits_cpu(rows, width, 100, 500, 1000, 1.0)
    logits_cpu[1, :] = float("nan")
    logits_cpu[2, :] = float("-inf")
    logits_cpu[3, :] = torch.linspace(10.0, -10.0, width)
    visible_cpu = torch.full((rows,), width, dtype=torch.int32)
    expected = _reference(logits_cpu, visible_cpu, K)
    expected[1] = [-1] * K
    # Build a valid upstream input for row 1 (NaN row) using finite-lookalike
    # logits; canonicalize must reject it because selected scores are NaN.
    upstream_logits_cpu = logits_cpu.clone()
    upstream_logits_cpu[1, :] = 0.0
    input_cpu = _make_upstream_out(
        upstream_logits_cpu, visible_cpu, K, rng, perturb=True
    )
    static_logits = logits_cpu.cuda()
    static_visible = visible_cpu.cuda()
    static_out = input_cpu.cuda()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            _det_topk().canonicalize_topk(
                static_logits, static_visible, static_out, K
            )
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _det_topk().canonicalize_topk(
            static_logits, static_visible, static_out, K
        )
    for _ in range(3):
        static_out.copy_(input_cpu.cuda())
        graph.replay()
        torch.cuda.synchronize()
        assert static_out.cpu().tolist() == expected
