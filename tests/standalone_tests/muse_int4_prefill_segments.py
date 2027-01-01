# SPDX-License-Identifier: Apache-2.0
"""Check Muse INT4 staged-prefill segmentation and base-2 LSE merging."""

import os
from types import SimpleNamespace

import torch

from vllm.v1.attention.ops.int4_fi_prefill import (
    Int4FlashInferPrefill,
    merge_attention_state_,
)


def check_lse_merge() -> None:
    torch.manual_seed(7)
    queries, keys, dim = 5, 21, 16
    q = torch.randn(queries, dim)
    k = torch.randn(keys, dim)
    v = torch.randn(keys, dim)
    scale = dim**-0.5
    scores = (q @ k.T) * scale
    split = 9

    def chunk_state(s, v_chunk):
        lse = torch.log2(torch.exp(s).sum(dim=-1))
        weights = torch.exp(s - lse.unsqueeze(-1) * torch.log(torch.tensor(2.0)))
        return weights @ v_chunk, lse

    out_a, lse_a = chunk_state(scores[:, :split], v[:split])
    out_b, lse_b = chunk_state(scores[:, split:], v[split:])
    acc_o = out_a.unsqueeze(1).clone()
    acc_lse = lse_a.unsqueeze(1).clone()
    merge_attention_state_(
        acc_o, acc_lse, out_b.unsqueeze(1), lse_b.unsqueeze(1)
    )
    full_o, full_lse = chunk_state(scores, v)
    torch.testing.assert_close(acc_o.squeeze(1), full_o, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(acc_lse.squeeze(1), full_lse, rtol=1e-5, atol=1e-6)

    # An empty chunk must not poison the accumulator with NaN.
    empty_o = torch.zeros_like(acc_o)
    empty_lse = torch.full_like(acc_lse, float("-inf"))
    before_o, before_lse = acc_o.clone(), acc_lse.clone()
    merge_attention_state_(acc_o, acc_lse, empty_o, empty_lse)
    torch.testing.assert_close(acc_o, before_o, rtol=0, atol=0)
    torch.testing.assert_close(acc_lse, before_lse, rtol=0, atol=0)
    print("PASS base-2 LSE merge")


def make_metadata(seq_lens, q_lens, block_table, *, is_prefilling=None):
    qo = [0]
    for q_len in q_lens:
        qo.append(qo[-1] + q_len)
    if is_prefilling is None:
        is_prefilling = [True] * len(seq_lens)
    return SimpleNamespace(
        query_start_loc_cpu=torch.tensor(qo, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
        is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool),
        num_reqs=len(seq_lens),
        num_actual_tokens=sum(q_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=block_table,
    )


def make_staged_case(seq_lens, q_lens, *, num_heads=16, page_size=16):
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.manual_seed(101 + sum(seq_lens) + sum(q_lens))
    max_pages_per_req = (max(seq_lens) + page_size - 1) // page_size
    nb = len(seq_lens) * max_pages_per_req + 4

    # Random packed INT4 group-32 pages, with a non-contiguous page table.
    kv = torch.zeros((nb, 1, page_size, 160), dtype=torch.uint8, device=device)
    kv_g = kv.view(nb, 1, page_size, 8, 20)
    kv_g[:, :, :, :, :16] = torch.randint(
        0, 256, (nb, 1, page_size, 8, 16), dtype=torch.uint8, device=device
    )
    scales = torch.rand((nb, 1, page_size, 8), device=device) * 0.1
    mins = (torch.rand((nb, 1, page_size, 8), device=device) - 0.5) * 0.5
    kv_g[:, :, :, :, 16:18] = (
        scales.to(torch.float16).view(torch.uint8).view(nb, 1, page_size, 8, 2)
    )
    kv_g[:, :, :, :, 18:20] = (
        mins.to(torch.float16).view(torch.uint8).view(nb, 1, page_size, 8, 2)
    )
    perm = torch.randperm(nb, dtype=torch.int32, device=device)
    block_table = perm[: len(seq_lens) * max_pages_per_req].view(
        len(seq_lens), max_pages_per_req
    ).contiguous()

    total_q = sum(q_lens)
    q = torch.randn((total_q, num_heads, 128), dtype=torch.float16, device=device) * 0.5
    key_cache, value_cache = kv.transpose(1, 2).chunk(2, dim=-1)
    metadata = make_metadata(seq_lens, q_lens, block_table)
    return device, q, key_cache, value_cache, metadata


@torch.inference_mode()
def check_segmented_case(seq_lens, q_lens) -> None:
    device, q, key_cache, value_cache, metadata = make_staged_case(seq_lens, q_lens)
    previous = os.environ.get("VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB")
    try:
        os.environ["VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB"] = "32"
        reference = Int4FlashInferPrefill(
            device, 16, q.shape[1], 1, 128, 128**-0.5
        )
        assert reference.plan(metadata)
        assert not reference.segmented
        ref_out = torch.empty_like(q)
        reference.run(q, key_cache, value_cache, ref_out)

        os.environ["VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB"] = "1"
        segmented = Int4FlashInferPrefill(
            device, 16, q.shape[1], 1, 128, 128**-0.5
        )
        assert segmented.plan(metadata)
        assert segmented.segmented
        seg_out = torch.empty_like(q)
        segmented.run(q, key_cache, value_cache, seg_out)
        torch.cuda.synchronize()
    finally:
        if previous is None:
            os.environ.pop("VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB", None)
        else:
            os.environ["VLLM_MUSE_INT4_FLASHINFER_STAGING_MIB"] = previous

    assert torch.isfinite(seg_out).all()
    diff = (seg_out.float() - ref_out.float()).abs().max().item()
    rel = diff / (ref_out.float().abs().max().item() + 1e-8)
    assert diff < 5e-3, (
        f"segmented output differs: seq={seq_lens} q={q_lens} diff={diff} rel={rel}"
    )
    print(
        f"PASS seq={seq_lens} q={q_lens}: max_diff={diff:.3e} rel={rel:.3e}"
    )


def check_mixed_batch_fallback() -> None:
    block_table = torch.zeros((2, 2), dtype=torch.int32)
    metadata = make_metadata(
        [32, 32], [16, 1], block_table, is_prefilling=[True, False]
    )
    prefill = Int4FlashInferPrefill(
        torch.device("cpu"), 16, 16, 1, 128, 128**-0.5
    )
    assert not prefill.plan(metadata)
    print("PASS mixed prefill/decode batch falls back")


def check_metadata_fallbacks() -> None:
    prefill = Int4FlashInferPrefill(
        torch.device("cpu"), 16, 16, 1, 128, 128**-0.5
    )
    block_table = torch.zeros((2, 2), dtype=torch.int32)

    def check_false(metadata, label):
        assert not prefill.plan(metadata), label

    metadata = make_metadata([32], [16], block_table[:1])
    metadata.is_prefilling = None
    check_false(metadata, "missing is_prefilling")
    metadata = make_metadata([32, 32], [16, 16], block_table)
    metadata.seq_lens_cpu_upper_bound = None
    check_false(metadata, "missing lengths")
    metadata = make_metadata([32], [16], block_table[:1])
    metadata.query_start_loc_cpu = torch.tensor([0], dtype=torch.int32)
    check_false(metadata, "short query_start_loc")
    metadata = make_metadata([32], [16], block_table[:1])
    metadata.query_start_loc_cpu = torch.tensor([4, 20], dtype=torch.int32)
    check_false(metadata, "nonzero query start")
    metadata = make_metadata([32], [16], block_table[:1])
    metadata.query_start_loc_cpu = torch.tensor([0, 16], dtype=torch.int32)
    metadata.num_actual_tokens = 15
    check_false(metadata, "num_actual_tokens mismatch")
    metadata = make_metadata([32], [16], block_table[:1])
    metadata.query_start_loc_cpu = torch.tensor([0, 0], dtype=torch.int32)
    check_false(metadata, "zero query length")
    metadata = make_metadata([16], [32], block_table[:1])
    check_false(metadata, "query longer than sequence")
    metadata = make_metadata([0], [1], block_table[:1])
    check_false(metadata, "zero sequence length")
    metadata = make_metadata([32], [16], block_table[:1])
    metadata.block_table_tensor = torch.zeros((1, 1), dtype=torch.int32)
    check_false(metadata, "block table too narrow")
    metadata = make_metadata([32], [16], torch.zeros((0, 2), dtype=torch.int32))
    check_false(metadata, "block table missing request row")
    print("PASS staged metadata fallback checks")


def check_workspace_lifecycle() -> None:
    prefill = Int4FlashInferPrefill(
        torch.device("cpu"), 16, 16, 1, 128, 128**-0.5
    )

    class FakeWrapper:
        def __init__(self, int_bytes: int) -> None:
            self.int_bytes = int_bytes
            self.float_bytes = 0

        def reset_workspace_buffer(self, workspace, int_workspace) -> None:
            self.float_bytes = workspace.numel()
            self.int_bytes = int_workspace.numel()

    resets = []

    class TrackingWrapper(FakeWrapper):
        def reset_workspace_buffer(self, workspace, int_workspace) -> None:
            resets.append((workspace.numel(), int_workspace.numel()))
            super().reset_workspace_buffer(workspace, int_workspace)

    def new_wrapper(workspace, int_bytes):
        wrapper = TrackingWrapper(int_bytes)
        wrapper.float_bytes = workspace.numel()
        return wrapper

    prefill._new_wrapper = new_wrapper
    syncs = []
    prefill._synchronize_stream = lambda: syncs.append(1)
    steps = [
        (1, 512, 64),
        (5, 1024, 128),
        (2, 2048, 256),
        (8, 4096, 512),
        (1, 128, 32),
    ]
    peak_total_bytes = 0
    expected_lens = [1, 5, 5, 8, 8]
    for (count, float_bytes, int_bytes), expected_len in zip(steps, expected_lens):
        prefill._prepare_wrappers(count, float_bytes, int_bytes)
        assert len(prefill.wrappers) == expected_len
        assert prefill.workspace_bytes >= float_bytes
        assert all(
            wrapper.float_bytes == prefill.workspace_bytes
            for wrapper in prefill.wrappers
        )
        assert all(
            wrapper.int_bytes == prefill.wrapper_int_bytes
            for wrapper in prefill.wrappers
        )
        total = (
            prefill.workspace_bytes
            + len(prefill.wrappers) * prefill.wrapper_int_bytes
        )
        peak_total_bytes = max(peak_total_bytes, total)

    assert prefill.workspace_bytes == 4096
    assert prefill.wrapper_int_bytes == 512
    assert peak_total_bytes == 4096 + 8 * 512
    # The pool retains up to 8 wrappers and all of them are reset when the
    # shared workspace or int budget grows: 1 (step 2) + 5 (step 3) + 5 (step 4).
    assert len(prefill.wrappers) == 8
    assert len(resets) == 11
    # Only workspace/int growth synchronizes; shrinking the active plan count
    # reuses the retained pool without a stream synchronize.
    assert len(syncs) == 3

    # Repeating an identical or smaller batch reuses the existing wrapper and
    # does not allocate or reset its workspace.
    existing = list(prefill.wrappers)
    resets_before = len(resets)
    syncs_before = len(syncs)
    prefill._prepare_wrappers(1, 128, 32)
    assert prefill.wrappers == existing
    assert len(resets) == resets_before
    assert len(syncs) == syncs_before

    # A new wide batch shares one float workspace; widths still fit inside the
    # retained pool and do not allocate extra wrappers.
    prefill._prepare_wrappers(8, 4096, 512)
    assert len(prefill.wrappers) == 8
    assert len({id(wrapper) for wrapper in prefill.wrappers}) == 8
    prefill._prepare_wrappers(1, 128, 32)
    assert len(prefill.wrappers) == 8
    assert prefill.workspace_bytes == 4096
    assert prefill.wrapper_int_bytes == 512
    assert len(syncs) == syncs_before

    # Growing beyond the retention cap is allowed; pruning back down to the
    # cap is the only shrink that still synchronizes.
    prefill._prepare_wrappers(10, 4096, 512)
    assert len(prefill.wrappers) == 10
    prefill._prepare_wrappers(1, 128, 32)
    assert len(prefill.wrappers) == 8
    assert len(syncs) == syncs_before + 1

    # A growth that also prunes above the retention cap synchronizes once.
    prefill._prepare_wrappers(10, 8192, 1024)
    assert len(prefill.wrappers) == 10
    syncs_before = len(syncs)
    prefill._prepare_wrappers(1, 16384, 2048)
    assert len(prefill.wrappers) == 8
    assert len(syncs) == syncs_before + 1
    print("PASS staged workspace pool lifecycle 1->5->2->8->1")


def check_oom_fallback() -> None:
    prefill = Int4FlashInferPrefill(
        torch.device("cpu"), 16, 16, 1, 128, 128**-0.5
    )
    prefill.workspace = torch.empty(1024, dtype=torch.uint8)
    prefill.workspace_bytes = 1024
    prefill.wrappers = [object(), object()]
    prefill.wrapper_int_bytes = 128
    metadata = SimpleNamespace(
        query_start_loc_cpu=torch.tensor([0, 16], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([16], dtype=torch.int32),
        is_prefilling=torch.tensor([True]),
        num_reqs=1,
        num_actual_tokens=16,
        block_table_tensor=torch.zeros((1, 1), dtype=torch.int32),
        max_seq_len=16,
    )

    def raise_oom(pages):
        raise torch.cuda.OutOfMemoryError("simulated allocation failure")

    prefill._ensure_staged = raise_oom
    assert prefill.plan(metadata) is False
    assert prefill.workspace is None
    assert prefill.wrappers == []
    assert prefill.staged is None
    assert prefill.part_o is None and prefill.part_lse is None
    assert prefill.acc_o is None and prefill.acc_lse is None
    assert prefill.segmented is False
    assert prefill.request_segments == []
    print("PASS staged plan OOM fallback")


if __name__ == "__main__":
    check_lse_merge()
    check_mixed_batch_fallback()
    check_metadata_fallbacks()
    check_workspace_lifecycle()
    check_oom_fallback()
    if torch.cuda.is_available():
        check_segmented_case([6000], [512])
        check_segmented_case([4097, 1024], [512, 128])
        check_segmented_case([4097, 3000], [256, 512])
        check_segmented_case([3072, 2560, 2048, 1536], [256, 192, 128, 64])
        check_segmented_case(
            [3072, 2560, 2048, 1536, 1280], [256, 192, 128, 64, 32]
        )
        print("ALL SEGMENTED PREFILL TESTS PASSED")
