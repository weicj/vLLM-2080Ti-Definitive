# SPDX-License-Identifier: Apache-2.0
"""Check SM75 CUDA MMA grouped-Q split-KV attention for INT4_GROUP32 KV cache."""

import torch
from vllm.v1.attention.ops.int4_g32_gqa_mma import alloc_scratch, run_int4_g32_gqa_mma
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import KVQuantMode


@torch.inference_mode()
def check_case(
    seq_len: int,
    q_lens: list[int],
    nq: int,
    nkv: int,
    block_size: int,
    *,
    rand_bt: bool = True,
    scale_mul: float = 0.1,
    poison_tail: bool = False,
    zero_scale: bool = False,
) -> None:
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    num_seqs = len(q_lens)
    total_q = sum(q_lens)
    nb_per = (seq_len + block_size - 1) // block_size + 1
    nb = nb_per * num_seqs + 2

    torch.manual_seed(1234 + seq_len + total_q + block_size)
    kv = torch.zeros((nb, nkv, block_size, 160), dtype=torch.uint8, device=device)
    kv_g = kv.view(nb, nkv, block_size, 8, 20)
    kv_g[:, :, :, :, :16] = torch.randint(
        0, 256, (nb, nkv, block_size, 8, 16), dtype=torch.uint8, device=device
    )
    scales = (
        torch.zeros((nb, nkv, block_size, 8), device=device)
        if zero_scale
        else torch.rand((nb, nkv, block_size, 8), device=device) * scale_mul
    )
    mins = (torch.rand((nb, nkv, block_size, 8), device=device) - 0.5) * (
        0.5 if not zero_scale else 2.0
    )
    kv_g[:, :, :, :, 16:18] = (
        scales.to(torch.float16).view(torch.uint8).view(nb, nkv, block_size, 8, 2)
    )
    kv_g[:, :, :, :, 18:20] = (
        mins.to(torch.float16).view(torch.uint8).view(nb, nkv, block_size, 8, 2)
    )

    perm = (
        torch.randperm(nb, dtype=torch.int32, device=device)
        if rand_bt
        else torch.arange(nb, dtype=torch.int32, device=device)
    )
    bt = perm[: num_seqs * nb_per].view(num_seqs, nb_per).contiguous()
    if poison_tail and seq_len % block_size != 0:
        last_slot = seq_len % block_size
        last_log_blk = seq_len // block_size
        for s in range(num_seqs):
            phys = bt[s, last_log_blk].item()
            kv_g[phys, :, last_slot:, :, 16:18] = 0xFF
            kv_g[phys, :, last_slot:, :, 18:20] = 0xFF

    k, v = kv.transpose(1, 2).chunk(2, dim=-1)
    q = torch.randn((total_q, nq, 128), dtype=torch.float16, device=device) * 0.5
    cu_q = torch.tensor(
        [0] + torch.tensor(q_lens).cumsum(0).tolist(), dtype=torch.int32, device=device
    )
    seqused = torch.tensor([seq_len] * num_seqs, dtype=torch.int32, device=device)

    ref = torch.empty_like(q)
    rso = torch.empty((total_q, nq, 16, 128), dtype=torch.float32, device=device)
    rsm = torch.empty((total_q, nq, 16), dtype=torch.float32, device=device)
    rse = torch.empty((total_q, nq, 16), dtype=torch.float32, device=device)
    unified_attention(
        q=q,
        k=k,
        v=v,
        out=ref,
        cu_seqlens_q=cu_q,
        max_seqlen_q=max(q_lens),
        seqused_k=seqused,
        max_seqlen_k=seq_len,
        softmax_scale=128**-0.5,
        causal=True,
        window_size=(-1, -1),
        block_table=bt,
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=128,
        num_par_softmax_segments=16,
        softmax_segm_output=rso,
        softmax_segm_max=rsm,
        softmax_segm_expsum=rse,
        kv_quant_mode=KVQuantMode.INT4_GROUP32,
    )

    out = torch.empty_like(q)
    scratch = alloc_scratch(total_q, nq, device)
    assert scratch is not None, "int4_g32_gqa_mma_ext is not available"
    run_int4_g32_gqa_mma(out, scratch, q, k, v, bt, seqused, cu_q, 128**-0.5)
    torch.cuda.synchronize()

    assert torch.isfinite(out).all(), f"non-finite output for seq={seq_len} q={q_lens}"
    diff = (out.float() - ref.float()).abs().max().item()
    rel = diff / (ref.float().abs().max().item() + 1e-8)
    if seq_len >= max(q_lens):
        if scale_mul <= 1.0:
            assert diff < 5e-3, f"diff={diff} for seq={seq_len} q={q_lens}"
        else:
            assert rel < 5e-2, f"rel={rel} for seq={seq_len} q={q_lens}"
    print(
        f"PASS seq={seq_len:5d} q={str(q_lens):8s} nq={nq:2d} nkv={nkv} "
        f"bs={block_size:3d} tail_nan={int(poison_tail)} zero_s={int(zero_scale)} "
        f"smul={scale_mul:<6}: max_diff={diff:.3e} rel={rel:.3e}"
    )


def main() -> None:
    cases = [
        (1, [1], 16, 1, 256, {}),
        (1, [8], 16, 1, 256, {}),
        (31, [8], 16, 1, 256, {"poison_tail": True}),
        (32, [8], 16, 1, 256, {"poison_tail": True}),
        (33, [8], 16, 1, 256, {"poison_tail": True}),
        (255, [7], 16, 1, 256, {"poison_tail": True}),
        (256, [8], 16, 1, 256, {}),
        (257, [5], 16, 1, 256, {"poison_tail": True}),
        (1024, [8], 16, 1, 16, {}),
        (2049, [8], 16, 1, 64, {"poison_tail": True}),
        (4097, [8], 16, 1, 256, {"zero_scale": True}),
        (4097, [8], 16, 1, 256, {"scale_mul": 100.0}),
        (4097, [8], 16, 1, 256, {"scale_mul": 1e-4}),
        (4097, [3, 5], 16, 1, 256, {"poison_tail": True}),
        (4097, [8], 8, 2, 256, {}),
        (4097, [8], 16, 2, 256, {}),
    ]
    for seq, ql, nq, nkv, bs, kw in cases:
        check_case(seq, ql, nq, nkv, bs, **kw)
    print(f"ALL {len(cases)} TESTS PASSED!")


if __name__ == "__main__":
    main()
