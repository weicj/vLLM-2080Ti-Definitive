# SPDX-License-Identifier: Apache-2.0
"""Parity and fallback-guard tests for the opt-in SM75 WMMA QSA indexer."""

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 5):
    pytest.skip("requires an SM75 CUDA device", allow_module_level=True)

pytest.importorskip("vllm._C_stable_libtorch")
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer  # noqa: E402
from vllm.models.qwen4_exp.nvidia.ops import qsa_sm75_indexer  # noqa: E402

if qsa_sm75_indexer._load_extension() is None:
    pytest.skip("SM75 WMMA QSA indexer extension is not built", allow_module_level=True)


def _make_case(
    num_reqs: int,
    dql: int,
    page_size: int = 64,
    width: int = 64,
    seed: int = 0,
) -> tuple[torch.Tensor, ...]:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    num_blocks = max(num_reqs * width, 1)
    q = (
        torch.randn(
            (num_reqs * dql, 4, 128),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        * 0.5
    ).half()
    k_cache = (
        torch.randn(
            (num_blocks, page_size, 1, 128),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        * 0.5
    ).half()
    page_table = (
        torch.randperm(num_blocks, generator=generator, device=device, dtype=torch.int32)
        .view(num_reqs, width)
        .contiguous()
    )
    columns = width * page_size
    visible = torch.empty((num_reqs * dql,), dtype=torch.int32, device=device)
    values = [columns, min(columns, 2048), columns - 1, 512]
    for row in range(num_reqs * dql):
        visible[row] = values[row % len(values)]
    return q, k_cache, page_table, visible


def _triton_logits(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible: torch.Tensor,
    dql: int,
) -> torch.Tensor:
    device = q.device
    num_reqs = q.shape[0] // dql
    columns = page_table.shape[1] * k_cache.shape[1]
    logits = torch.full(
        (q.shape[0], columns), -12345.0, dtype=torch.float32, device=device
    )
    tiles = qsa_indexer._decode_tiles_per_program(num_reqs, columns)
    block_n, num_warps = qsa_indexer._decode_kernel_launch(
        k_cache.dtype, q.shape[1], q.shape[2], dql, True
    )
    grid = (num_reqs, (columns + block_n * tiles - 1) // (block_n * tiles))
    qsa_indexer._qsa_mqa_paged_uniform_kernel[grid](
        q,
        k_cache,
        page_table,
        visible,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        DECODE_QUERY_LEN=dql,
        BLOCK_N=block_n,
        TILES_PER_PROG=tiles,
        STAGES=2,
        num_warps=num_warps,
    )
    return logits


@pytest.mark.parametrize(
    "num_reqs,dql,page_size,width",
    [
        (1, 1, 64, 64),
        (1, 4, 64, 64),
        (1, 8, 64, 64),
        (2, 4, 64, 64),
        (2, 8, 64, 64),
        (1, 8, 16, 257),
    ],
)
def test_triton_wmma_logits_and_topk_parity(
    num_reqs: int, dql: int, page_size: int, width: int
) -> None:
    q, k_cache, page_table, visible = _make_case(
        num_reqs, dql, page_size, width, seed=num_reqs * 1000 + dql
    )
    triton = _triton_logits(q, k_cache, page_table, visible, dql)
    wmma = torch.full_like(triton, -12345.0)
    assert qsa_sm75_indexer.launch_qsa_indexer_decode(
        q, k_cache, page_table, visible, wmma, dql
    )

    columns = triton.shape[1]
    valid = torch.zeros_like(triton, dtype=torch.bool)
    for row in range(triton.shape[0]):
        valid[row, : int(visible[row])] = True
    diff = (triton[valid] - wmma[valid]).abs()
    assert torch.isfinite(triton[valid]).all()
    assert torch.isfinite(wmma[valid]).all()
    assert diff.max().item() <= 1e-3
    assert diff.mean().item() <= 1e-4
    if (~valid).any():
        assert (wmma[~valid] == -12345.0).all()
    assert columns > 512

    token_topk = 512
    triton_topk = torch.empty(
        (q.shape[0], token_topk), dtype=torch.int32, device=q.device
    )
    wmma_topk = torch.empty_like(triton_topk)
    workspace = torch.empty(
        (qsa_indexer._TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device
    )
    qsa_indexer._topk(triton, visible, token_topk, 1, triton_topk, workspace)
    qsa_indexer._topk(wmma, visible, token_topk, 1, wmma_topk, workspace)
    assert torch.equal(triton_topk, wmma_topk)


def test_unsupported_inputs_fall_back_without_raising() -> None:
    q, k_cache, page_table, visible = _make_case(2, 1, width=4)
    columns = page_table.shape[1] * k_cache.shape[1]
    logits = torch.full((q.shape[0], columns), -1.0, device=q.device)
    assert qsa_sm75_indexer.launch_qsa_indexer_decode(
        q, k_cache, page_table, visible, logits, 1
    )

    q_bad_stride = torch.zeros(
        (q.shape[0], 4, 129), dtype=torch.float16, device=q.device
    )[..., :128]
    k_bad_stride = torch.zeros(
        (k_cache.shape[0], 64, 1, 129), dtype=torch.float16, device=q.device
    )[..., :128]
    noncontig_pages = torch.zeros(
        (table_rows := page_table.shape[0], page_table.shape[1] * 2),
        dtype=torch.int32,
        device=q.device,
    )[:, ::2]
    overlapping_logits = torch.zeros(
        q.shape[0] * columns, dtype=torch.float32, device=q.device
    ).as_strided((q.shape[0], columns), (columns - 1, 1))

    invalid_cases = [
        (q.cpu(), k_cache, page_table, visible, logits, 1),
        (q, k_cache.cpu(), page_table, visible, logits, 1),
        (q.float(), k_cache, page_table, visible, logits, 1),
        (q_bad_stride, k_cache, page_table, visible, logits, 1),
        (q, k_bad_stride, page_table, visible, logits, 1),
        (q, k_cache, page_table[0], visible, logits, 1),
        (q, k_cache, noncontig_pages, visible, logits, 1),
        (q, k_cache, page_table, visible.unsqueeze(1), logits, 1),
        (q, k_cache, page_table, visible.long(), logits, 1),
        (q, k_cache, page_table, visible, logits.half(), 1),
        (q, k_cache, page_table, visible, logits[:, :-1], 1),
        (q, k_cache, page_table, visible, overlapping_logits, 1),
        (q, k_cache, page_table, visible, logits, 0),
        (q, k_cache, page_table, visible, logits, 9),
        (q, k_cache, page_table[:1], visible, logits, 1),
    ]
    for args in invalid_cases:
        assert qsa_sm75_indexer.launch_qsa_indexer_decode(*args) is False

    assert qsa_sm75_indexer.prepare_qsa_indexer_decode(torch.device("cpu")) is False
    assert noncontig_pages.shape[0] == table_rows


def test_nan_inputs_match_triton_relu_masking() -> None:
    q, k_cache, page_table, visible = _make_case(1, 2, width=4)
    for name in ("q_nan", "k_nan"):
        q_input = q.clone()
        k_input = k_cache.clone()
        if name == "q_nan":
            q_input[0, 0, 0] = float("nan")
        else:
            k_input[0, 0, 0, 0] = float("nan")
        triton = _triton_logits(q_input, k_input, page_table, visible, 2)
        wmma = torch.full_like(triton, -12345.0)
        assert qsa_sm75_indexer.launch_qsa_indexer_decode(
            q_input, k_input, page_table, visible, wmma, 2
        )
        valid = torch.zeros_like(triton, dtype=torch.bool)
        for row in range(triton.shape[0]):
            valid[row, : int(visible[row])] = True
        assert not torch.isnan(triton[valid]).any()
        assert not torch.isnan(wmma[valid]).any()
        assert (triton[valid] - wmma[valid]).abs().max().item() <= 1e-3
