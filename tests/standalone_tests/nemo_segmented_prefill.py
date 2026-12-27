# SPDX-License-Identifier: Apache-2.0
"""Check NemoChonk SM75 segmented staged sparse-MQA prefill."""

import math
from types import SimpleNamespace

import torch

from vllm.models.mistral.mistral_large5.nvidia import sm75_prefill as prefill
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    write_fp8_rows,
)
from vllm.models.mistral.mistral_large5.nvidia.sm75_nvfp4 import store_nvfp4
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
    NVFP4_MQA_ROW_BYTES,
)
from vllm.triton_utils import triton
from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view


DIM = 256
WIDTH = 2 * DIM
HEADS = 16
PAGE_SIZE = 16
SCALE = DIM**-0.5


def check_merge_cpu():
    torch.manual_seed(1)
    rows, heads, dim = 5, 3, 4
    k1, k2 = 7, 11
    scores1 = torch.randn((rows, heads, k1))
    scores2 = torch.randn((rows, heads, k2))
    values1 = torch.randn((rows, heads, k1, dim))
    values2 = torch.randn((rows, heads, k2, dim))
    part1 = torch.einsum(
        "rhk,rhkd->rhd", torch.softmax(scores1, dim=-1), values1
    )
    part2 = torch.einsum(
        "rhk,rhkd->rhd", torch.softmax(scores2, dim=-1), values2
    )
    lse1 = torch.logsumexp(scores1, dim=-1)
    lse2 = torch.logsumexp(scores2, dim=-1)
    acc_out = torch.zeros((rows, heads, dim), dtype=torch.float32)
    acc_lse = torch.full((rows, heads), -float("inf"), dtype=torch.float32)
    all_rows = torch.arange(rows)
    prefill._merge_lse_output(acc_out, acc_lse, all_rows, part1, lse1)
    prefill._merge_lse_output(acc_out, acc_lse, all_rows, part2, lse2)
    expected_scores = torch.cat((scores1, scores2), dim=-1)
    expected_values = torch.cat((values1, values2), dim=2)
    expected = torch.einsum(
        "rhk,rhkd->rhd",
        torch.softmax(expected_scores, dim=-1),
        expected_values,
    )
    torch.testing.assert_close(acc_out, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        acc_lse, torch.logsumexp(expected_scores, dim=-1), atol=1e-5, rtol=1e-5
    )
    subset = torch.tensor([3, 1])
    sub_out = torch.zeros((rows, heads, dim), dtype=torch.float32)
    sub_lse = torch.full((rows, heads), -float("inf"), dtype=torch.float32)
    prefill._merge_lse_output(
        sub_out, sub_lse, subset, part1[subset], lse1[subset]
    )
    expected_sub = torch.einsum(
        "rhk,rhkd->rhd",
        torch.softmax(scores1[subset], dim=-1),
        values1[subset],
    )
    torch.testing.assert_close(sub_out[subset], expected_sub, atol=1e-5, rtol=1e-5)
    print("merge_lse_cpu=pass", flush=True)


def make_random_indices(context, lengths, topk, device, seed):
    torch.manual_seed(seed)
    positions = torch.full((len(lengths), topk), -1, dtype=torch.int32, device=device)
    for row, length in enumerate(lengths):
        count = min(int(length), topk)
        if count:
            positions[row, :count] = torch.randperm(
                int(length), device=device, dtype=torch.int32
            )[:count]
    return positions


def make_cache(kind, keys, values, page_size, device):
    """Populate a paged [blocks, 1, page, width] cache from dense K/V."""
    length = keys.shape[0]
    pages = math.ceil(length / page_size)
    slots = torch.arange(length, dtype=torch.int64, device=device)
    if kind == "float16":
        cache = torch.zeros(
            (pages, 1, page_size, WIDTH), dtype=torch.float16, device=device
        )
        rows, stride = flat_kv_row_view(cache[:, 0], page_size)
        rows[slots] = torch.cat((keys, values), dim=-1).view(-1, WIDTH)
        return cache, rows, stride
    if kind == "fp8_ds_mla":
        cache = torch.empty(
            (pages, 1, page_size, FP8_ROW_BYTES), dtype=torch.uint8, device=device
        )
        write_fp8_rows(keys, values, cache[:, 0], slots)
    else:
        assert kind == "nvfp4", kind
        cache = torch.empty(
            (pages, 1, page_size, NVFP4_MQA_ROW_BYTES),
            dtype=torch.uint8,
            device=device,
        )
        store_nvfp4(keys, values, cache, slots)
    rows, stride = flat_kv_row_view(cache[:, 0], page_size)
    return cache, rows, stride


def check_segmented_case(kind, context, rows, topk, staging_bytes, seed):
    device = "cuda"
    torch.manual_seed(seed)
    keys = torch.randn((context, 1, DIM), dtype=torch.float16, device=device) * 0.5
    values = torch.randn((context, 1, DIM), dtype=torch.float16, device=device) * 0.5
    cache, kv_rows, block_stride = make_cache(kind, keys, values, PAGE_SIZE, device)
    pages = cache.shape[0]
    table = torch.arange(pages, dtype=torch.int32, device=device)[None, :]
    query = torch.randn((rows, HEADS, DIM), dtype=torch.float16, device=device)
    lengths = range(context - rows + 1, context + 1)
    indices = make_random_indices(context, lengths, topk, device, seed + 1)
    reference = torch.empty_like(query)
    expected = torch.empty_like(query)
    prefill.flashinfer_staged_prefill(
        query,
        kv_rows,
        indices,
        lengths,
        table[0],
        PAGE_SIZE,
        block_stride,
        SCALE,
        reference,
        staging_bytes=None,
    )
    prefill.flashinfer_staged_prefill(
        query,
        kv_rows,
        indices,
        lengths,
        table[0],
        PAGE_SIZE,
        block_stride,
        SCALE,
        expected,
        staging_bytes=staging_bytes,
    )
    max_diff = (expected.float() - reference.float()).abs().max().item()
    torch.testing.assert_close(expected, reference, atol=3e-3, rtol=1e-2)
    print(
        f"segmented {kind} context={context} rows={rows} staging={staging_bytes}"
        f" max_diff={max_diff:.5f} pass",
        flush=True,
    )


def check_tail_and_empty_chunks(kind, staging_bytes, seed):
    device = "cuda"
    torch.manual_seed(seed)
    context = 4097
    keys = torch.randn((context, 1, DIM), dtype=torch.float16, device=device) * 0.5
    values = torch.randn((context, 1, DIM), dtype=torch.float16, device=device) * 0.5
    cache, kv_rows, block_stride = make_cache(kind, keys, values, PAGE_SIZE, device)
    table = torch.arange(
        cache.shape[0], dtype=torch.int32, device=device
    )[None, :]

    # One query whose only chunk-2 entry is the tail row at position 4096.
    query = torch.randn((1, HEADS, DIM), dtype=torch.float16, device=device)
    lengths = range(context, context + 1)
    indices = torch.randint(0, context - 1, (1, 64), dtype=torch.int32, device=device)
    indices[0, 0] = context - 1
    reference = torch.empty_like(query)
    expected = torch.empty_like(query)
    prefill.flashinfer_staged_prefill(
        query, kv_rows, indices, lengths, table[0], PAGE_SIZE,
        block_stride, SCALE, reference, staging_bytes=None,
    )
    prefill.flashinfer_staged_prefill(
        query, kv_rows, indices, lengths, table[0], PAGE_SIZE,
        block_stride, SCALE, expected, staging_bytes=staging_bytes,
    )
    torch.testing.assert_close(expected, reference, atol=3e-3, rtol=1e-2)

    # Half the queries select only chunk 0, half select only chunk 1.
    rows, topk = 16, 64
    base = context - 1
    query = torch.randn((rows, HEADS, DIM), dtype=torch.float16, device=device)
    lengths = [base] * rows
    indices = torch.empty((rows, topk), dtype=torch.int32, device=device)
    indices[: rows // 2] = torch.randint(
        0, 256, (rows // 2, topk), dtype=torch.int32, device=device
    )
    indices[rows // 2 :] = torch.randint(
        3000, 4000, (rows // 2, topk), dtype=torch.int32, device=device
    )
    reference = torch.empty_like(query)
    expected = torch.empty_like(query)
    prefill.flashinfer_staged_prefill(
        query, kv_rows, indices, lengths, table[0], PAGE_SIZE,
        block_stride, SCALE, reference, staging_bytes=None,
    )
    prefill.flashinfer_staged_prefill(
        query, kv_rows, indices, lengths, table[0], PAGE_SIZE,
        block_stride, SCALE, expected, staging_bytes=staging_bytes,
    )
    torch.testing.assert_close(expected, reference, atol=3e-3, rtol=1e-2)

    # Visible lengths below top-k truncate causal rows and pad the selector
    # with -1; a 64 KiB budget forces two tiny segments over 100 rows.
    short_rows, short_topk, short_context = 64, 128, 100
    query = torch.randn(
        (short_rows, HEADS, DIM), dtype=torch.float16, device=device
    )
    lengths = range(
        short_context - short_rows + 1, short_context + 1
    )
    indices = make_random_indices(
        short_context, lengths, short_topk, device, seed + 2
    )
    assert (indices < 0).any()
    reference = torch.empty_like(query)
    expected = torch.empty_like(query)
    prefill.flashinfer_staged_prefill(
        query, kv_rows, indices, lengths, table[0], PAGE_SIZE,
        block_stride, SCALE, reference, staging_bytes=None,
    )
    prefill.flashinfer_staged_prefill(
        query, kv_rows, indices, lengths, table[0], PAGE_SIZE,
        block_stride, SCALE, expected, staging_bytes=64 * 1024,
    )
    torch.testing.assert_close(expected, reference, atol=3e-3, rtol=1e-2)
    print(f"tail_and_empty_chunks {kind} pass", flush=True)


def check_multiple_requests(kind, staging_bytes, seed):
    device = "cuda"
    torch.manual_seed(seed)
    page_size = PAGE_SIZE
    context0, rows0 = 3000, 32
    context1, rows1 = 5000, 32
    pages0 = math.ceil(context0 / page_size)
    pages1 = math.ceil(context1 / page_size)
    total_pages = pages0 + pages1
    slot_offset1 = pages0 * page_size
    # Allocate the full paged cache first, then write each request's rows.
    if kind == "float16":
        cache = torch.zeros(
            (total_pages, 1, page_size, WIDTH), dtype=torch.float16, device=device
        )
    elif kind == "fp8_ds_mla":
        cache = torch.empty(
            (total_pages, 1, page_size, FP8_ROW_BYTES),
            dtype=torch.uint8,
            device=device,
        )
    else:
        cache = torch.empty(
            (total_pages, 1, page_size, NVFP4_MQA_ROW_BYTES),
            dtype=torch.uint8,
            device=device,
        )
    rows_view, block_stride = flat_kv_row_view(cache[:, 0], page_size)
    for context, offset in ((context0, 0), (context1, slot_offset1)):
        keys = torch.randn((context, 1, DIM), dtype=torch.float16, device=device) * 0.5
        values = torch.randn((context, 1, DIM), dtype=torch.float16, device=device) * 0.5
        slots = torch.arange(context, dtype=torch.int64, device=device) + offset
        if kind == "float16":
            rows_view[slots] = torch.cat((keys, values), dim=-1).view(-1, WIDTH)
        elif kind == "fp8_ds_mla":
            write_fp8_rows(keys, values, cache[:, 0], slots)
        else:
            store_nvfp4(keys, values, cache, slots)
    max_blocks = max(pages0, pages1)
    table = torch.zeros((2, max_blocks), dtype=torch.int32, device=device)
    table[0, :pages0] = torch.arange(pages0, dtype=torch.int32, device=device)
    table[1, :pages1] = torch.arange(
        pages0, pages0 + pages1, dtype=torch.int32, device=device
    )
    lengths0 = range(context0 - rows0 + 1, context0 + 1)
    lengths1 = range(context1 - rows1 + 1, context1 + 1)
    query = torch.randn(
        (rows0 + rows1, HEADS, DIM), dtype=torch.float16, device=device
    )
    indices = torch.cat(
        (
            make_random_indices(context0, lengths0, 96, device, seed + 2),
            make_random_indices(context1, lengths1, 96, device, seed + 3),
        ),
        dim=0,
    )
    expected = torch.empty_like(query)
    prefill.flashinfer_prefill_requests(
        query,
        rows_view,
        indices,
        (lengths0, lengths1),
        table,
        page_size,
        block_stride,
        SCALE,
        expected,
        staging_bytes,
    )
    reference = torch.empty_like(query)
    start = 0
    for request_index, (lengths, rows) in enumerate(
        ((lengths0, rows0), (lengths1, rows1))
    ):
        stop = start + rows
        prefill.flashinfer_staged_prefill(
            query[start:stop],
            rows_view,
            indices[start:stop],
            lengths,
            table[request_index],
            page_size,
            block_stride,
            SCALE,
            reference[start:stop],
            staging_bytes=None,
        )
        start = stop
    max_diff = (expected.float() - reference.float()).abs().max().item()
    torch.testing.assert_close(expected, reference, atol=3e-3, rtol=1e-2)
    print(
        f"multiple_requests {kind} staging={staging_bytes}"
        f" max_diff={max_diff:.5f} pass",
        flush=True,
    )


def check_impl_dispatch(kind):
    from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa as sparse

    device = "cuda"
    context, rows, topk = 5000, 16, 128
    torch.manual_seed(7)
    keys = torch.randn((context, 1, DIM), dtype=torch.float16, device=device) * 0.5
    values = torch.randn((context, 1, DIM), dtype=torch.float16, device=device) * 0.5
    pages = math.ceil(context / PAGE_SIZE)
    row_bytes = FP8_ROW_BYTES if kind == "fp8_ds_mla" else NVFP4_MQA_ROW_BYTES
    kv_cache = torch.empty(
        (pages, 1, PAGE_SIZE, row_bytes), dtype=torch.uint8, device=device
    )
    slots = torch.arange(context, dtype=torch.int64, device=device)
    sparse.get_current_vllm_config = lambda: SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=None)
    )
    impl = sparse.SparseMQAImpl(
        HEADS, DIM, SCALE, num_kv_heads=1, kv_cache_dtype=kind
    )
    impl.do_kv_cache_update(None, keys, values, kv_cache, slots)
    table = torch.arange(pages, dtype=torch.int32, device=device)[None, :]
    lengths = range(context - rows + 1, context + 1)
    indices = make_random_indices(context, lengths, topk, device, 11)
    query = torch.randn((rows, HEADS, DIM), dtype=torch.float16, device=device)
    metadata = sparse.SparseMQAMetadata(
        rows,
        table,
        slots[-rows:],
        torch.zeros((rows,), dtype=torch.int32, device=device),
        sm75_prefill_lens=(lengths,),
    )
    layer = SimpleNamespace(topk_indices_buffer=indices)
    expected = torch.empty_like(query)
    reference = torch.empty_like(query)
    impl.sm75_prefill_staging_bytes = 2 << 20
    impl.forward(layer, query, None, None, kv_cache, metadata, expected)
    impl.sm75_prefill_staging_bytes = context * WIDTH * 2
    impl.forward(layer, query, None, None, kv_cache, metadata, reference)
    max_diff = (expected.float() - reference.float()).abs().max().item()
    torch.testing.assert_close(expected, reference, atol=3e-3, rtol=1e-2)
    print(f"impl_dispatch {kind} max_diff={max_diff:.5f} pass", flush=True)


def check_indexer_long_context(context, rows, topk, seed):
    from vllm.models.mistral.mistral_large5.nvidia import sm75_indexer as indexer

    device = "cuda"
    page_size, heads, dim = 16, 4, 128
    torch.manual_seed(seed)
    keys = torch.randn((context, dim), dtype=torch.float16, device=device)
    pages = math.ceil(context / page_size)
    cache = torch.empty((pages, page_size, dim), dtype=torch.float16, device=device)
    cache.view(-1, dim)[:context] = keys
    q = torch.randn((rows, heads, dim), dtype=torch.float16, device=device)
    weights = torch.rand((rows, heads), dtype=torch.float32, device=device) + 0.25
    starts = torch.tensor([0, rows], dtype=torch.int32)
    seq_lens = torch.tensor([context], dtype=torch.int32, device=device)
    table = torch.arange(pages, dtype=torch.int32, device=device)[None, :]
    metadata = SimpleNamespace(
        num_actual_tokens=rows,
        slot_mapping=torch.arange(
            context - rows, context, dtype=torch.int64, device=device
        ),
        query_start_loc=starts.to(device),
        query_start_loc_cpu=starts,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens.cpu(),
        max_seq_len=context,
        max_query_len=rows,
        block_table_tensor=table,
    )
    output = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    indexer.sm75_indexer(
        q, keys[context - rows : context], weights, cache, metadata, output
    )
    # Compare with the single-row batching used before the grouped long-context
    # fallback so the optimization preserves exact selected indices.
    ends = (
        context - rows + torch.arange(rows, device=device, dtype=torch.int32) + 1
    )
    expected = torch.full_like(output, -1)
    for start in range(rows):
        scores = torch.empty((1, context), dtype=torch.float32, device=device)
        indexer._paged_prefill_scores[
            (triton.cdiv(1, 8), triton.cdiv(context, 64))
        ](
            q[start : start + 1],
            cache,
            weights[start : start + 1],
            ends[start : start + 1],
            table[0],
            scores,
            1,
            context,
            0,
            context,
            q.stride(0),
            q.stride(1),
            cache.stride(0),
            weights.stride(0),
            PAGE=page_size,
            HEADS=heads,
            DIM=dim,
            BLOCK_Q=8,
            BLOCK_K=64,
            STAGED=False,
            num_stages=1,
        )
        values, indices = scores.topk(topk, dim=-1)
        expected[start] = indices.masked_fill(values == -float("inf"), -1)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    print(
        f"indexer_long_context context={context} rows={rows} pass", flush=True
    )


def main():
    check_merge_cpu()
    if not torch.cuda.is_available():
        print("cuda unavailable: skipped GPU segmented prefill checks")
        return
    assert torch.cuda.get_device_capability() == (7, 5)
    staging = 2 << 20
    for kind in ("fp8_ds_mla", "nvfp4", "float16"):
        check_segmented_case(kind, 5000, 64, 128, staging, seed=3)
        check_segmented_case(kind, 4096, 8, 64, staging, seed=5)
        check_tail_and_empty_chunks(kind, staging, seed=7)
        check_multiple_requests(kind, 2 << 20, seed=9)
    check_impl_dispatch("fp8_ds_mla")
    check_impl_dispatch("nvfp4")
    check_indexer_long_context(32769, 32, 128, seed=13)
    check_indexer_long_context(132000, 8, 128, seed=15)
    print("all segmented prefill checks passed", flush=True)


if __name__ == "__main__":
    main()
