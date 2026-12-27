# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (C) 2026 Tencent
# Adapted from Tencent/DSpine (63d70e56a381c0e11c648a1a57746f9bbdb273a7).
# The port uses FP16 tensor cores and vLLM's tensor-parallel collectives.

from __future__ import annotations


import triton
import triton.language as tl


@triton.jit
def _qsa_dequant_lut(x, lut_ptr):
    # L1-resident 256-entry table avoids per-element software exp2 dequantization.
    return tl.load(lut_ptr + x.to(tl.int32))


@triton.jit
def _rmsnorm_kernel(
    x_ptr,  # [N, D] fp16 (or [M, B_SRC, D] if B_DST > 0)
    w_ptr,  # [D] fp16
    out_fp16_ptr,  # [N, D] fp16 (written iff WRITE_FP16)
    stride_xn: int,
    eps: float,
    D: tl.constexpr,
    B_SRC: tl.constexpr = 0,
    B_DST: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    if B_DST > 0:
        src_row = (pid // B_DST) * B_SRC + (pid % B_DST)
    else:
        src_row = pid
    xf = tl.load(x_ptr + src_row * stride_xn + d).to(tl.float32)
    wf = tl.load(w_ptr + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + eps)
    y_bf = (xf * inv * wf).to(tl.float16)
    tl.store(out_fp16_ptr + pid * D + d, y_bf)


@triton.jit
def _conv2_prepare_kernel(
    hn_ptr,  # [M, B, 2048] fp16 contiguous (post input_layernorm)
    c_ptr,  # [M, B, 512] fp16 contiguous (kernel_projection(hn))
    base_ptr,  # [2, 2, 2048] fp16 contiguous
    hn_out_ptr,  # [M, B, 2048] fp16 contiguous (conv-prepared hn)
    B: tl.constexpr,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    d = tl.arange(0, D)
    g = d // 16

    row_idx = pid_m * B + pid_b
    c_base = row_idx * 512
    d0 = tl.load(c_ptr + c_base + g).to(tl.float32)
    b0 = tl.load(base_ptr + d).to(tl.float32)
    h0 = tl.load(hn_ptr + row_idx * D + d).to(tl.float32)
    acc = (b0 + d0) * h0

    if pid_b > 0:
        d1 = tl.load(c_ptr + c_base + 128 + g).to(tl.float32)
        b1 = tl.load(base_ptr + D + d).to(tl.float32)
        h1 = tl.load(hn_ptr + (row_idx - 1) * D + d).to(tl.float32)
        acc += (b1 + d1) * h1

    hc_bf = acc.to(tl.float16)
    tl.store(hn_out_ptr + row_idx * D + d, hc_bf)


@triton.jit
def _conv2_residual_norm_kernel(
    sub_ptr,  # [M, B, 2048] fp16 contiguous (ao or mo)
    c_ptr,  # [M, B, 512] fp16 contiguous (from prepare)
    base_ptr,  # [2, 2, 2048] fp16 contiguous
    res_ptr,  # [M, B, 2048] fp16 contiguous
    extra_ptr,  # [M, 2048] fp16 (optional ctx_delta for next layer iff HAS_EXTRA)
    norm_w_ptr,  # [2048] fp16 (optional next norm weight iff DO_NORM)
    h_out_ptr,  # [M, B, 2048] fp16 (h = res + conv_finish(sub) [+ extra])
    norm_out_ptr,  # [M, B, 2048] fp16 (RMSNorm(h_out) iff DO_NORM)
    eps: float,
    B: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    DO_NORM: tl.constexpr,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    d = tl.arange(0, D)
    g = d // 16

    row_idx = pid_m * B + pid_b
    c_base = row_idx * 512 + 256
    d0 = tl.load(c_ptr + c_base + g).to(tl.float32)
    b0 = tl.load(base_ptr + 2 * D + d).to(tl.float32)
    h0 = tl.load(sub_ptr + row_idx * D + d).to(tl.float32)
    acc = (b0 + d0) * h0

    if pid_b > 0:
        d1 = tl.load(c_ptr + c_base + 128 + g).to(tl.float32)
        b1 = tl.load(base_ptr + 3 * D + d).to(tl.float32)
        h1 = tl.load(sub_ptr + (row_idx - 1) * D + d).to(tl.float32)
        acc += (b1 + d1) * h1

    r = tl.load(res_ptr + row_idx * D + d)
    h_sum = (r + acc.to(tl.float16)).to(tl.float16)
    if HAS_EXTRA:
        ex = tl.load(extra_ptr + pid_m * D + d)
        h_sum = (h_sum + ex).to(tl.float16)
    tl.store(h_out_ptr + row_idx * D + d, h_sum)

    if DO_NORM:
        hf = h_sum.to(tl.float32)
        nw = tl.load(norm_w_ptr + d).to(tl.float32)
        inv = tl.rsqrt(tl.sum(hf * hf, axis=0) / D + eps)
        tl.store(norm_out_ptr + row_idx * D + d, (hf * inv * nw).to(tl.float16))


@triton.jit
def _swiglu_kernel(
    gu_ptr,  # [N, 2 * D_FF] fp16
    out_fp16_ptr,  # [N, D_FF] fp16 (written iff not WRITE_FP8)
    D_FF: tl.constexpr,
    BLOCK_FF: tl.constexpr,
):
    pid = tl.program_id(0)
    base_in = pid * (2 * D_FF)
    base_out = pid * D_FF
    for st in range(0, D_FF, BLOCK_FF):
        offs = st + tl.arange(0, BLOCK_FF)
        m = offs < D_FF
        g = tl.load(gu_ptr + base_in + offs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + base_in + D_FF + offs, mask=m, other=0.0).to(tl.float32)
        act = ((g * tl.sigmoid(g)) * u).to(tl.float16)
        tl.store(out_fp16_ptr + base_out + offs, act, mask=m)


@triton.jit
def _aux5_rmsnorm_kernel(
    aux_ptr,  # [M, 5, 2048] fp16
    valid_ptr,  # [M] bool
    w_ptr,  # [5, 2048] fp16
    out_ptr,  # [M, 10240] fp16
    eps: float,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_t = tl.program_id(1)
    d = tl.arange(0, D)
    vp = tl.load(valid_ptr + pid_m).to(tl.int1)
    if not vp:
        tl.store(out_ptr + (pid_m * 5 + pid_t) * D + d, tl.zeros([D], dtype=tl.float16))
        return
    xf = tl.load(aux_ptr + (pid_m * 5 + pid_t) * D + d).to(tl.float32)
    wf = tl.load(w_ptr + pid_t * D + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + eps)
    tl.store(out_ptr + (pid_m * 5 + pid_t) * D + d, (xf * inv * wf).to(tl.float16))


@triton.jit
def _entry_dual_eh_norm_kernel(
    ea_ptr,  # [M, 2048] fp16 (raw E[x_a])
    hf_ptr,  # [M, 2048] fp16 (h_fused)
    valid_ptr,  # [M] bool
    mtp_ew_ptr,  # [2048] fp16
    mtp_hw_ptr,  # [2048] fp16
    si_ew_ptr,  # [2048] fp16
    si_hw_ptr,  # [2048] fp16
    mtp_cat_ptr,  # [M, 4096] fp16
    si_cat_ptr,  # [M, 4096] fp16
    anc_rms_ptr,  # [M] fp32
    eps: float,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    ef = tl.load(ea_ptr + pid * D + d).to(tl.float32)
    e_sq = tl.sum(ef * ef, axis=0) / D
    tl.store(anc_rms_ptr + pid, tl.sqrt(tl.maximum(e_sq, 1.0e-6)))

    e_inv = tl.rsqrt(e_sq + eps)
    mew = tl.load(mtp_ew_ptr + d).to(tl.float32)
    sew = tl.load(si_ew_ptr + d).to(tl.float32)
    tl.store(mtp_cat_ptr + pid * (2 * D) + d, (ef * e_inv * mew).to(tl.float16))
    tl.store(si_cat_ptr + pid * (2 * D) + d, (ef * e_inv * sew).to(tl.float16))

    vp = tl.load(valid_ptr + pid).to(tl.int1)
    if not vp:
        z = tl.zeros([D], dtype=tl.float16)
        tl.store(mtp_cat_ptr + pid * (2 * D) + D + d, z)
        tl.store(si_cat_ptr + pid * (2 * D) + D + d, z)
        return

    hf = tl.load(hf_ptr + pid * D + d).to(tl.float32)
    h_inv = tl.rsqrt(tl.sum(hf * hf, axis=0) / D + eps)
    mhw = tl.load(mtp_hw_ptr + d).to(tl.float32)
    shw = tl.load(si_hw_ptr + d).to(tl.float32)
    tl.store(mtp_cat_ptr + pid * (2 * D) + D + d, (hf * h_inv * mhw).to(tl.float16))
    tl.store(si_cat_ptr + pid * (2 * D) + D + d, (hf * h_inv * shw).to(tl.float16))


@triton.jit
def _slot_init_assemble_with_ctx0_kernel(
    ea_ptr,  # [M, 2048] fp16
    mtp_delta_ptr,  # [M, 2048] fp16
    tail_delta_ptr,  # [M, 6, 2048] fp16
    slot_emb_ptr,  # [6, 2048] fp16
    anc_rms_ptr,  # [M] fp32
    valid_ptr,  # [M] bool
    ctx0_ptr,  # [M, 2048] fp16 (layer 0 ctx_delta)
    in_norm_w_ptr,  # [2048] fp16 (layers[0].input_layernorm.weight)
    h_out_ptr,  # [M, 7, 2048] fp16
    hn0_out_ptr,  # [M, 7, 2048] fp16 (pre-computed input_layernorm(h_0)!)
    eps: float,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    d = tl.arange(0, D)
    vp = tl.load(valid_ptr + pid_m).to(tl.int1)

    if pid_s == 0:
        ea = tl.load(ea_ptr + pid_m * D + d)
        if vp:
            md = tl.load(mtp_delta_ptr + pid_m * D + d)
            h_val = (ea + md).to(tl.float16)
        else:
            h_val = ea
    else:
        arms = tl.load(anc_rms_ptr + pid_m)
        se = tl.load(slot_emb_ptr + (pid_s - 1) * D + d).to(tl.float32)
        if vp:
            td = tl.load(tail_delta_ptr + (pid_m * 6 + (pid_s - 1)) * D + d).to(
                tl.float32
            )
            h_val = (arms * (se + td)).to(tl.float16)
        else:
            h_val = (arms * se).to(tl.float16)

    if vp:
        c0 = tl.load(ctx0_ptr + pid_m * D + d)
        h_val = (h_val + c0).to(tl.float16)

    out_off = (pid_m * 7 + pid_s) * D + d
    tl.store(h_out_ptr + out_off, h_val)

    hf = h_val.to(tl.float32)
    nw = tl.load(in_norm_w_ptr + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(hf * hf, axis=0) / D + eps)
    tl.store(hn0_out_ptr + out_off, (hf * inv * nw).to(tl.float16))


@triton.jit
def _qsa_qkv_exact_prep_kernel(
    q_in_ptr,  # [M*7, stride_qm] fp16 (N_QH * 512: each head has q[256], gate[256])
    kv_in_ptr,  # [M*7, stride_kvm] fp16 (k[N_KVH*256], v[N_KVH*256] at kv_col_off)
    anc_pos_ptr,  # [M] int64
    inv_freq_ptr,  # [32] fp32
    q_norm_1p_ptr,  # [256] fp32 (1.0 + q_norm.weight)
    q_scale_1p_ptr,  # [N_QH, 256] fp32 (1.0 + q_scale[local_q_slice])
    k_norm_1p_ptr,  # [256] fp32 (1.0 + k_norm.weight)
    q_grp_out_ptr,  # [M, N_KVH, M_GRP, 256] fp16
    k_blk_out_ptr,  # [M, N_KVH, 7, 256] fp16
    v_blk_out_ptr,  # [M, N_KVH, 7, 256] fp16
    stride_qm: int,
    stride_kvm: int,
    kv_col_off: int,
    eps: float,
    N_QH: tl.constexpr = 16,
    N_KVH: tl.constexpr = 2,
    G_PER_KV: tl.constexpr = 8,
    M_GRP: tl.constexpr = 56,
):
    row = tl.program_id(0)  # in [0, M*7)
    hid = tl.program_id(1)  # 0..N_QH-1 = Q heads, N_QH..N_QH+N_KVH-1 = KV heads
    pid_m = row // 7
    pid_s = row - pid_m * 7

    pos = (tl.load(anc_pos_ptr + pid_m) + pid_s).to(tl.float32)
    r32 = tl.arange(0, 32)
    ang = pos * tl.load(inv_freq_ptr + r32)
    cos_v = tl.cos(ang)
    sin_v = tl.sin(ang)
    d256 = tl.arange(0, 256)
    tail_mk = d256 >= 64

    if hid < N_QH:
        q_base = q_in_ptr + row * stride_qm + hid * 512
        qf = tl.load(q_base + d256).to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(qf * qf, axis=0) / 256.0 + eps)

        qn_all = (qf * q_inv * tl.load(q_norm_1p_ptr + d256)).to(tl.float16)
        qs_w = tl.load(q_scale_1p_ptr + hid * 256 + d256).to(tl.float16)

        x1 = (
            (
                tl.load(q_base + r32).to(tl.float32)
                * q_inv
                * tl.load(q_norm_1p_ptr + r32)
            )
            .to(tl.float16)
            .to(tl.float32)
        )
        x2 = (
            (
                tl.load(q_base + 32 + r32).to(tl.float32)
                * q_inv
                * tl.load(q_norm_1p_ptr + 32 + r32)
            )
            .to(tl.float16)
            .to(tl.float32)
        )
        r1 = (x1 * cos_v - x2 * sin_v).to(tl.float16) * tl.load(
            q_scale_1p_ptr + hid * 256 + r32
        ).to(tl.float16)
        r2 = (x2 * cos_v + x1 * sin_v).to(tl.float16) * tl.load(
            q_scale_1p_ptr + hid * 256 + 32 + r32
        ).to(tl.float16)

        kvh = hid // G_PER_KV
        gsub = hid - kvh * G_PER_KV
        m_row = pid_s * G_PER_KV + gsub
        dst_q = q_grp_out_ptr + ((pid_m * N_KVH + kvh) * M_GRP + m_row) * 256
        tl.store(dst_q + d256, (qn_all * qs_w).to(tl.float16), mask=tail_mk)
        tl.store(dst_q + r32, r1.to(tl.float16))
        tl.store(dst_q + 32 + r32, r2.to(tl.float16))
    else:
        kvh = hid - N_QH
        kv_base = kv_in_ptr + row * stride_kvm + kv_col_off
        v_off = N_KVH * 256
        kf = tl.load(kv_base + kvh * 256 + d256).to(tl.float32)
        vf = tl.load(kv_base + v_off + kvh * 256 + d256)
        k_inv = tl.rsqrt(tl.sum(kf * kf, axis=0) / 256.0 + eps)

        kn_all = (kf * k_inv * tl.load(k_norm_1p_ptr + d256)).to(tl.float16)
        x1 = (
            (
                tl.load(kv_base + kvh * 256 + r32).to(tl.float32)
                * k_inv
                * tl.load(k_norm_1p_ptr + r32)
            )
            .to(tl.float16)
            .to(tl.float32)
        )
        x2 = (
            (
                tl.load(kv_base + kvh * 256 + 32 + r32).to(tl.float32)
                * k_inv
                * tl.load(k_norm_1p_ptr + 32 + r32)
            )
            .to(tl.float16)
            .to(tl.float32)
        )
        r1 = (x1 * cos_v - x2 * sin_v).to(tl.float16)
        r2 = (x2 * cos_v + x1 * sin_v).to(tl.float16)

        dst_k = k_blk_out_ptr + ((pid_m * N_KVH + kvh) * 7 + pid_s) * 256
        dst_v = v_blk_out_ptr + ((pid_m * N_KVH + kvh) * 7 + pid_s) * 256
        tl.store(dst_k + d256, kn_all, mask=tail_mk)
        tl.store(dst_k + r32, r1)
        tl.store(dst_k + 32 + r32, r2)
        tl.store(dst_v + d256, vf)


@triton.jit
def _qsa_splitk_indirect_flash_kernel(
    q_grp_ptr,  # [M, N_KVH, M_GRP, 256] fp16
    k_pool_ptr,  # FP16/FP8 KV buffer or uint8 packed FP4 buffer
    v_pool_ptr,  # FP16/FP8 KV buffer or uint8 packed FP4 buffer
    sel_slots_ptr,  # [M, K_SEL] int32 (physical KV pool slots; valid packed at [0..sel_cnt))
    sel_cnt_ptr,  # [M] int32
    o_part_ptr,  # [total_split_rows, M_GRP, 256] fp32
    lse_part_ptr,  # [total_split_rows, M_GRP] fp32
    dq_lut_ptr,  # [256] fp16 E4M3 dequantization table
    stride_ks: int,  # NHD: slot stride; HND: page stride
    stride_kh: int,  # head stride
    stride_kp: int,  # HND: within-page slot stride (0 for NHD)
    stride_vs: int,
    stride_vh: int,
    stride_vp: int,
    stride_sel_m: int,
    k_global_scale: float,
    v_global_scale: float,
    K_SEL: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_KVH: tl.constexpr = 2,
    M_GRP: tl.constexpr = 56,
    M_PAD: tl.constexpr = 64,
    PAGE_SIZE: tl.constexpr = 1,
    HAS_KV_GLOBAL_SCALE: tl.constexpr = False,
):
    pid_mg = tl.program_id(0)
    pid_sk = tl.program_id(1)
    pid_m = pid_mg // N_KVH
    kvh = pid_mg - pid_m * N_KVH

    valid_cnt = tl.load(sel_cnt_ptr + pid_m)
    chunk_n = tl.cdiv(K_SEL, SPLIT_K)
    n_start = pid_sk * chunk_n
    n_end = tl.minimum(n_start + chunk_n, valid_cnt)

    offs_m = tl.arange(0, M_PAD)
    m_mask = offs_m < M_GRP
    part_idx = (pid_m * N_KVH + kvh) * SPLIT_K + pid_sk
    lse_base = lse_part_ptr + part_idx * M_GRP
    if n_start >= n_end:
        tl.store(
            lse_base + offs_m,
            tl.full([M_PAD], -1.0e30, dtype=tl.float32),
            mask=m_mask,
        )
        return

    # Fold 1/sqrt(256) * log2(e) * k_global_scale into Q once before the KV loop!
    qk_scale_log2 = 0.09016844005556021
    if HAS_KV_GLOBAL_SCALE:
        qk_scale_log2 = qk_scale_log2 * k_global_scale

    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 128)
    q_base = q_grp_ptr + (pid_m * N_KVH + kvh) * (M_GRP * 256)

    q_lo = tl.load(
        q_base + offs_m[:, None] * 256 + d0[None, :], mask=m_mask[:, None], other=0.0
    )
    q_hi = tl.load(
        q_base + offs_m[:, None] * 256 + d1[None, :], mask=m_mask[:, None], other=0.0
    )
    q_lo = (q_lo.to(tl.float32) * qk_scale_log2).to(tl.float16)
    q_hi = (q_hi.to(tl.float32) * qk_scale_log2).to(tl.float16)

    m_max = tl.full([M_PAD], -1.0e30, dtype=tl.float32)
    l_sum = tl.zeros([M_PAD], dtype=tl.float32)
    acc_lo = tl.zeros([M_PAD, 128], dtype=tl.float32)
    acc_hi = tl.zeros([M_PAD, 128], dtype=tl.float32)

    sel_row = sel_slots_ptr + pid_m * stride_sel_m
    offs_n = tl.arange(0, BLOCK_N)

    for st in range(n_start, n_end, BLOCK_N):
        cur_n = st + offs_n
        in_rng = cur_n < n_end
        slot = tl.load(sel_row + cur_n, mask=in_rng, other=-1).to(tl.int64)
        v_ok = in_rng & (slot >= 0)
        safe_s = tl.maximum(slot, 0)
        page = safe_s // PAGE_SIZE
        poff = safe_s - page * PAGE_SIZE
        k_row_off = page * stride_ks + kvh * stride_kh + poff * stride_kp
        v_row_off = page * stride_vs + kvh * stride_vh + poff * stride_vp
        k_lo = _qsa_dequant_lut(
            tl.load(
                k_pool_ptr + k_row_off[None, :] + d0[:, None],
                mask=v_ok[None, :],
                other=0,
            ),
            dq_lut_ptr,
        )
        k_hi = _qsa_dequant_lut(
            tl.load(
                k_pool_ptr + k_row_off[None, :] + d1[:, None],
                mask=v_ok[None, :],
                other=0,
            ),
            dq_lut_ptr,
        )

        scores = tl.dot(q_lo, k_lo) + tl.dot(q_hi, k_hi)
        scores = tl.where(v_ok[None, :], scores, -1.0e30)

        row_max = tl.max(scores, axis=1)
        m_new = tl.maximum(m_max, row_max)
        alpha = tl.math.exp2(m_max - m_new)
        p = tl.math.exp2(scores - m_new[:, None])
        v_lo = _qsa_dequant_lut(
            tl.load(
                v_pool_ptr + v_row_off[:, None] + d0[None, :],
                mask=v_ok[:, None],
                other=0,
            ),
            dq_lut_ptr,
        )
        v_hi = _qsa_dequant_lut(
            tl.load(
                v_pool_ptr + v_row_off[:, None] + d1[None, :],
                mask=v_ok[:, None],
                other=0,
            ),
            dq_lut_ptr,
        )

        p_bf = p.to(tl.float16)
        acc_lo = tl.dot(p_bf, v_lo, acc_lo * alpha[:, None])
        acc_hi = tl.dot(p_bf, v_hi, acc_hi * alpha[:, None])
        l_sum = l_sum * alpha + tl.sum(p, axis=1)
        m_max = m_new

    inv_l = tl.where(l_sum > 0.0, 1.0 / l_sum, 0.0)
    if HAS_KV_GLOBAL_SCALE:
        inv_l = inv_l * v_global_scale
    o_lo = acc_lo * inv_l[:, None]
    o_hi = acc_hi * inv_l[:, None]
    # Natural-log LSE = m_max * ln(2) + log(l_sum)
    lse_nat = tl.where(l_sum > 0.0, m_max * 0.6931471805599453 + tl.log(l_sum), -1.0e30)

    tl.store(lse_base + offs_m, lse_nat, mask=m_mask)
    o_base = o_part_ptr + part_idx * (M_GRP * 256)
    tl.store(o_base + offs_m[:, None] * 256 + d0[None, :], o_lo, mask=m_mask[:, None])
    tl.store(o_base + offs_m[:, None] * 256 + d1[None, :], o_hi, mask=m_mask[:, None])


@triton.jit
def _qsa_combine_blk7_sink_gate_kernel(
    q_grp_ptr,  # [M, N_KVH, M_GRP, 256] fp16
    k_blk_ptr,  # [M, N_KVH, 7, 256] fp16
    v_blk_ptr,  # [M, N_KVH, 7, 256] fp16
    q_in_ptr,  # [M*7, stride_qm] fp16 (holds gate at head*512 + 256..512)
    o_part_ptr,  # [M * N_KVH * SPLIT_K, M_GRP, 256] fp32
    lse_part_ptr,  # [M * N_KVH * SPLIT_K, M_GRP] fp32
    sink_ptr,  # [N_QH] fp32
    ao_out_ptr,  # [M*7, N_QH * 256] fp16
    stats_out_ptr,  # [M*7, 2 * N_QH] fp32
    stride_qm: int,
    SPLIT_K: tl.constexpr,
    N_QH: tl.constexpr = 16,
    N_KVH: tl.constexpr = 2,
    G_PER_KV: tl.constexpr = 8,
    M_GRP: tl.constexpr = 56,
):
    row_g = tl.program_id(0)  # 0 .. M*7 - 1
    pid_h = tl.program_id(1)  # 0 .. N_QH - 1
    pid_m = row_g // 7
    s = row_g - pid_m * 7

    kvh = pid_h // G_PER_KV
    gsub = pid_h - kvh * G_PER_KV
    d = tl.arange(0, 256)
    s_sink = tl.load(sink_ptr + pid_h).to(tl.float32)

    grp_idx = pid_m * N_KVH + kvh
    q_base = q_grp_ptr + grp_idx * (M_GRP * 256)
    kb_base = k_blk_ptr + grp_idx * (7 * 256)
    vb_base = v_blk_ptr + grp_idx * (7 * 256)
    op_base = o_part_ptr + grp_idx * (SPLIT_K * M_GRP * 256)
    lp_base = lse_part_ptr + grp_idx * (SPLIT_K * M_GRP)

    m_row = s * G_PER_KV + gsub
    # 1. Combine Split-K prefix attention
    m_pre = -1.0e30
    l_pre = 0.0
    o_pre = tl.zeros([256], dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        lse_k = tl.load(lp_base + sk * M_GRP + m_row)
        if lse_k > -1.0e20:
            ok = tl.load(op_base + (sk * M_GRP + m_row) * 256 + d)
            m_new = tl.maximum(m_pre, lse_k)
            a0 = tl.exp(m_pre - m_new)
            a1 = tl.exp(lse_k - m_new)
            o_pre = o_pre * a0 + ok * a1
            l_pre = l_pre * a0 + a1
            m_pre = m_new
    if l_pre > 0.0:
        o_pre = o_pre / l_pre
        lse_pre = m_pre + tl.log(l_pre)
    else:
        lse_pre = -1.0e30

    # 2. Exact 7x7 causal in-block attention for row s over j = 0..s
    qs = tl.load(q_base + m_row * 256 + d).to(tl.float32)
    m_blk = -1.0e30
    l_blk = 0.0
    o_blk = tl.zeros([256], dtype=tl.float32)
    for j in range(0, s + 1):
        kj = tl.load(kb_base + j * 256 + d).to(tl.float32)
        vj = tl.load(vb_base + j * 256 + d).to(tl.float32)
        sc = tl.sum(qs * kj, axis=0) * 0.0625
        m_new = tl.maximum(m_blk, sc)
        a0 = tl.exp(m_blk - m_new)
        pj = tl.exp(sc - m_new)
        o_blk = o_blk * a0 + pj * vj
        l_blk = l_blk * a0 + pj
        m_blk = m_new
    o_blk = o_blk / l_blk
    lse_blk = m_blk + tl.log(l_blk)

    # 3. Merge prefix + block + sink_logits
    m_kv = tl.maximum(lse_pre, lse_blk)
    if lse_pre > -1.0e20:
        lse_kv = m_kv + tl.log(tl.exp(lse_pre - m_kv) + tl.exp(lse_blk - m_kv))
    else:
        lse_kv = lse_blk

    p_sink = tl.sigmoid(s_sink - lse_kv)
    m_all = tl.maximum(lse_kv, s_sink)
    lse_all = m_all + tl.log(tl.exp(lse_kv - m_all) + tl.exp(s_sink - m_all))

    w_pre = tl.where(lse_pre > -1.0e20, tl.exp(lse_pre - lse_all), 0.0)
    w_blk = tl.exp(lse_blk - lse_all)

    gate = tl.load(q_in_ptr + row_g * stride_qm + pid_h * 512 + 256 + d).to(tl.float32)
    ao = (w_pre * o_pre + w_blk * o_blk) * tl.sigmoid(gate)

    tl.store(ao_out_ptr + row_g * (N_QH * 256) + pid_h * 256 + d, ao.to(tl.float16))
    x2 = 0.2 * lse_kv
    tanh_lse = 2.0 * tl.sigmoid(x2) - 1.0
    st_base = stats_out_ptr + row_g * (2 * N_QH)
    tl.store(st_base + pid_h, p_sink)
    tl.store(st_base + N_QH + pid_h, tanh_lse)


def choose_qsa_split_k(
    batch_size: int, num_sms: int = 78, num_kv_heads: int = 2
) -> int:
    """SM-count-adaptive Split-K (`1..64`): fills high-SM GPUs at small BS while avoiding tail waves on lower-SM GPUs."""
    base_groups = max(1, int(batch_size) * max(1, int(num_kv_heads)))
    target_ctas = max(32, int(num_sms))
    for sk in (64, 32, 16, 8, 4, 2):
        if base_groups * sk <= target_ctas:
            return sk
    return 1


def max_qsa_split_rows(max_bs: int, num_sms: int, num_kv_heads: int = 2) -> int:
    """Exact upper bound on `batch_size * num_kv_heads * choose_qsa_split_k(batch_size)` across all `1 <= batch_size <= max_bs`."""
    return max(max(32, int(num_sms)), max(1, int(max_bs)) * max(1, int(num_kv_heads)))


@triton.jit
def _gdn_conv4_silu_l2norm_prep_kernel(
    q_draft_ptr,  # [M, 7, stride_qd] fp16 (q_draft[N_HK*128] at col 0)
    kvzab_ptr,  # [M, 7, stride_kvd] fp16 (for readonly: z; for wy: k[N_HK*128], v[N_HV*128], z[N_HV*128], ab[2*N_HV] at kv_off)
    qkv_bnd_ptr,  # [M, 3, stride_bnd] fp16 (q_bnd[N_HK*128] [, k_bnd[N_HK*128], v_bnd[N_HV*128]])
    bnd_valid_ptr,  # [M, 3] bool
    conv_w_ptr,  # [N_HK*128 or (2*N_HK+N_HV)*128, 4] fp16
    dt_bias_ptr,  # [N_HV] fp32 (used iff IS_WY)
    a_log_ptr,  # [N_HV] fp32 (used iff IS_WY)
    q_hv_out_ptr,  # [M, N_HV, 7, 128] fp32
    k_hv_out_ptr,  # [M, N_HV, 7, 128] fp32 (written iff IS_WY)
    v_hv_out_ptr,  # [M, N_HV, 7, 128] fp32 (written iff IS_WY)
    g_out_ptr,  # [M, N_HV, 7] fp32 (written iff IS_WY)
    beta_out_ptr,  # [M, N_HV, 7] fp32 (written iff IS_WY)
    stride_qd: int,
    stride_kvd: int,
    stride_bnd: int,
    kv_off: int,
    IS_WY: tl.constexpr,
    N_HV: tl.constexpr = 32,
    N_HK: tl.constexpr = 16,
):
    pid_m = tl.program_id(0)
    pid_hv = tl.program_id(1)  # 0 .. N_HV - 1
    pid_hk = pid_hv // 2  # 0 .. N_HK - 1 (rep = 2)
    d = tl.arange(0, 128)
    k_dim = N_HK * 128
    v_dim = N_HV * 128

    bv0 = tl.load(bnd_valid_ptr + pid_m * 3 + 0).to(tl.int1)
    bv1 = tl.load(bnd_valid_ptr + pid_m * 3 + 1).to(tl.int1)
    bv2 = tl.load(bnd_valid_ptr + pid_m * 3 + 2).to(tl.int1)

    q_col = pid_hk * 128 + d
    cw_q0 = tl.load(conv_w_ptr + q_col * 4 + 0).to(tl.float32)
    cw_q1 = tl.load(conv_w_ptr + q_col * 4 + 1).to(tl.float32)
    cw_q2 = tl.load(conv_w_ptr + q_col * 4 + 2).to(tl.float32)
    cw_q3 = tl.load(conv_w_ptr + q_col * 4 + 3).to(tl.float32)

    qb_base = qkv_bnd_ptr + pid_m * 3 * stride_bnd
    qm3 = tl.where(bv0, tl.load(qb_base + 0 * stride_bnd + q_col).to(tl.float32), 0.0)
    qm2 = tl.where(bv1, tl.load(qb_base + 1 * stride_bnd + q_col).to(tl.float32), 0.0)
    qm1 = tl.where(bv2, tl.load(qb_base + 2 * stride_bnd + q_col).to(tl.float32), 0.0)

    if IS_WY:
        k_col_c = k_dim + pid_hk * 128 + d
        v_col_c = 2 * k_dim + pid_hv * 128 + d
        cw_k0 = tl.load(conv_w_ptr + k_col_c * 4 + 0).to(tl.float32)
        cw_k1 = tl.load(conv_w_ptr + k_col_c * 4 + 1).to(tl.float32)
        cw_k2 = tl.load(conv_w_ptr + k_col_c * 4 + 2).to(tl.float32)
        cw_k3 = tl.load(conv_w_ptr + k_col_c * 4 + 3).to(tl.float32)
        cw_v0 = tl.load(conv_w_ptr + v_col_c * 4 + 0).to(tl.float32)
        cw_v1 = tl.load(conv_w_ptr + v_col_c * 4 + 1).to(tl.float32)
        cw_v2 = tl.load(conv_w_ptr + v_col_c * 4 + 2).to(tl.float32)
        cw_v3 = tl.load(conv_w_ptr + v_col_c * 4 + 3).to(tl.float32)

        km3 = tl.where(
            bv0, tl.load(qb_base + 0 * stride_bnd + k_col_c).to(tl.float32), 0.0
        )
        km2 = tl.where(
            bv1, tl.load(qb_base + 1 * stride_bnd + k_col_c).to(tl.float32), 0.0
        )
        km1 = tl.where(
            bv2, tl.load(qb_base + 2 * stride_bnd + k_col_c).to(tl.float32), 0.0
        )
        vm3 = tl.where(
            bv0, tl.load(qb_base + 0 * stride_bnd + v_col_c).to(tl.float32), 0.0
        )
        vm2 = tl.where(
            bv1, tl.load(qb_base + 1 * stride_bnd + v_col_c).to(tl.float32), 0.0
        )
        vm1 = tl.where(
            bv2, tl.load(qb_base + 2 * stride_bnd + v_col_c).to(tl.float32), 0.0
        )

        exp_a = tl.exp(tl.load(a_log_ptr + pid_hv))
        dtb = tl.load(dt_bias_ptr + pid_hv)

    ab_off = k_dim + 2 * v_dim
    for s in tl.static_range(7):
        row_s = pid_m * 7 + s
        q_cur = tl.load(q_draft_ptr + row_s * stride_qd + q_col).to(tl.float32)
        qc = cw_q3 * q_cur + cw_q2 * qm1 + cw_q1 * qm2 + cw_q0 * qm3
        q_silu = qc * tl.sigmoid(qc)
        q_l2 = q_silu * tl.rsqrt(tl.sum(q_silu * q_silu, axis=0) + 1.0e-6)
        tl.store(q_hv_out_ptr + ((pid_m * N_HV + pid_hv) * 7 + s) * 128 + d, q_l2)
        qm3 = qm2
        qm2 = qm1
        qm1 = q_cur

        if IS_WY:
            kv_base = kvzab_ptr + row_s * stride_kvd + kv_off
            k_cur = tl.load(kv_base + pid_hk * 128 + d).to(tl.float32)
            v_cur = tl.load(kv_base + k_dim + pid_hv * 128 + d).to(tl.float32)

            kc = cw_k3 * k_cur + cw_k2 * km1 + cw_k1 * km2 + cw_k0 * km3
            k_silu = kc * tl.sigmoid(kc)
            k_l2 = k_silu * tl.rsqrt(tl.sum(k_silu * k_silu, axis=0) + 1.0e-6)

            vc = cw_v3 * v_cur + cw_v2 * vm1 + cw_v1 * vm2 + cw_v0 * vm3
            v_silu = vc * tl.sigmoid(vc)

            dst_idx = ((pid_m * N_HV + pid_hv) * 7 + s) * 128 + d
            tl.store(k_hv_out_ptr + dst_idx, k_l2)
            tl.store(v_hv_out_ptr + dst_idx, v_silu)
            km3 = km2
            km2 = km1
            km1 = k_cur
            vm3 = vm2
            vm2 = vm1
            vm1 = v_cur

            a_val = tl.load(kv_base + ab_off + pid_hv).to(tl.float32)
            b_val = tl.load(kv_base + ab_off + N_HV + pid_hv).to(tl.float32)
            x_sp = a_val + dtb
            sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
            g_s = -exp_a * sp
            beta_s = tl.sigmoid(b_val)
            gb_idx = (pid_m * N_HV + pid_hv) * 7 + s
            tl.store(g_out_ptr + gb_idx, g_s)
            tl.store(beta_out_ptr + gb_idx, beta_s)


@triton.jit
def _gdn_state_wy7_gated_norm_kernel(
    q_hv_ptr,  # [M, N_HV, 7, 128] fp32
    k_hv_ptr,  # [M, N_HV, 7, 128] fp32 (used iff IS_WY)
    v_hv_ptr,  # [M, N_HV, 7, 128] fp32 (used iff IS_WY)
    g_ptr,  # [M, N_HV, 7] fp32 (used iff IS_WY)
    beta_ptr,  # [M, N_HV, 7] fp32 (used iff IS_WY)
    z_in_ptr,  # [M*7, stride_zm] fp16 (z[N_HV*128] starting at z_col_off)
    ssm_pool_ptr,  # [slots, N_HV, 128, 128] fp32 or fp16
    mamba_slots_ptr,  # [M] int32 (slot index per req; ignored if DIRECT_BATCH_STATE)
    valid_prev_ptr,  # [M] bool
    norm_w_ptr,  # [128] fp16
    o_out_ptr,  # [M*7, N_HV*128] fp16
    stride_ssm_slot: int,
    stride_ssm_h: int,
    stride_zm: int,
    z_col_off: int,
    eps: float,
    IS_WY: tl.constexpr,
    K_LAST: tl.constexpr,
    DIRECT_BATCH_STATE: tl.constexpr,
    N_HV: tl.constexpr = 32,
):
    pid_m = tl.program_id(0)
    pid_hv = tl.program_id(1)  # 0 .. N_HV - 1

    offs_b = tl.arange(0, 8)
    b_mask = offs_b < 7
    d = tl.arange(0, 128)
    scale = 0.08838834764831845  # 128 ** -0.5

    q_base = q_hv_ptr + (pid_m * N_HV + pid_hv) * (7 * 128)
    q_8 = tl.load(
        q_base + offs_b[:, None] * 128 + d[None, :], mask=b_mask[:, None], other=0.0
    )

    if IS_WY:
        k_base = k_hv_ptr + (pid_m * N_HV + pid_hv) * (7 * 128)
        k_8 = tl.load(
            k_base + offs_b[:, None] * 128 + d[None, :], mask=b_mask[:, None], other=0.0
        )
    else:
        k_8 = tl.zeros([8, 128], dtype=tl.float32)

    vp = tl.load(valid_prev_ptr + pid_m).to(tl.int1)
    if DIRECT_BATCH_STATE:
        slot = pid_m.to(tl.int64)
        s_valid = vp
    else:
        raw_slot = tl.load(mamba_slots_ptr + pid_m)
        s_valid = vp & (raw_slot >= 0)
        slot = tl.maximum(raw_slot, 0).to(tl.int64)

    r_q = tl.zeros([8, 128], dtype=tl.float32)
    r_k = tl.zeros([8, 128], dtype=tl.float32)

    if s_valid:
        s_base = ssm_pool_ptr + slot * stride_ssm_slot + pid_hv * stride_ssm_h
        offs_16 = tl.arange(0, 16)
        is_hi = offs_16 >= 8
        row_mod = offs_16 % 8
        q_16 = tl.load(
            q_base + row_mod[:, None] * 128 + d[None, :],
            mask=((~is_hi) & (row_mod < 7))[:, None],
            other=0.0,
        )
        if IS_WY:
            k_16 = tl.load(
                k_base + row_mod[:, None] * 128 + d[None, :],
                mask=(is_hi & (row_mod < 7))[:, None],
                other=0.0,
            )
            qk_16 = q_16 + k_16
        else:
            qk_16 = q_16

        qk_bf = qk_16.to(tl.float16)
        if K_LAST:
            s_vk = tl.load(s_base + d[:, None] * 128 + d[None, :]).to(tl.float16)
            s_kv = tl.trans(s_vk)
        else:
            s_kv = tl.load(s_base + d[:, None] * 128 + d[None, :]).to(tl.float16)

        prod_16_128 = tl.dot(qk_bf, s_kv)  # [16, 128] fp32
        r_q, r_k = tl.split(tl.permute(tl.reshape(prod_16_128, [2, 8, 128]), (1, 2, 0)))

    if not IS_WY:
        o_8 = r_q * scale
    else:
        v_base = v_hv_ptr + (pid_m * N_HV + pid_hv) * (7 * 128)
        v_8 = tl.load(
            v_base + offs_b[:, None] * 128 + d[None, :], mask=b_mask[:, None], other=0.0
        )
        gb_base = (pid_m * N_HV + pid_hv) * 7
        g_8 = tl.load(g_ptr + gb_base + offs_b, mask=b_mask, other=0.0)
        bt_8 = tl.load(beta_ptr + gb_base + offs_b, mask=b_mask, other=0.0)

        cg = tl.cumsum(g_8, axis=0)
        diff_g = cg[:, None] - cg[None, :]
        strict_tril = (
            (offs_b[:, None] > offs_b[None, :])
            & (offs_b[:, None] < 7)
            & (offs_b[None, :] < 7)
        )
        pd = tl.where(strict_tril, tl.exp(diff_g), 0.0)
        eye8 = ((offs_b[:, None] == offs_b[None, :]) & (offs_b[:, None] < 7)).to(
            tl.float32
        )

        kkT = tl.zeros([8, 8], dtype=tl.float32)
        qkT = tl.zeros([8, 8], dtype=tl.float32)
        for j in tl.static_range(7):
            kj_vec = tl.sum(k_8 * (offs_b[:, None] == j).to(tl.float32), axis=0)
            dot_kk = tl.sum(k_8 * kj_vec[None, :], axis=1)
            dot_qk = tl.sum((q_8 * scale) * kj_vec[None, :], axis=1)
            col_j = (offs_b == j).to(tl.float32)[None, :]
            kkT += dot_kk[:, None] * col_j
            qkT += dot_qk[:, None] * col_j

        L_mat = (kkT * bt_8[:, None]) * pd
        L2 = tl.sum(L_mat[:, :, None] * L_mat[None, :, :], axis=1)
        L4 = tl.sum(L2[:, :, None] * L2[None, :, :], axis=1)
        t1 = tl.sum((eye8 - L_mat)[:, :, None] * (eye8 + L2)[None, :, :], axis=1)
        inv_ut = tl.sum(t1[:, :, None] * (eye8 + L4)[None, :, :], axis=1)

        exp_cg = tl.exp(cg)
        rhs = (v_8 - r_k * exp_cg[:, None]) * bt_8[:, None]

        delta = tl.zeros([8, 128], dtype=tl.float32)
        for j in tl.static_range(7):
            col_w = tl.sum(inv_ut * (offs_b[None, :] == j).to(tl.float32), axis=1)
            rhs_j = tl.sum(rhs * (offs_b[:, None] == j).to(tl.float32), axis=0)
            delta += col_w[:, None] * rhs_j[None, :]

        qk_mat = qkT * (pd + eye8)
        intra = tl.zeros([8, 128], dtype=tl.float32)
        for j in tl.static_range(7):
            col_q = tl.sum(qk_mat * (offs_b[None, :] == j).to(tl.float32), axis=1)
            del_j = tl.sum(delta * (offs_b[:, None] == j).to(tl.float32), axis=0)
            intra += col_q[:, None] * del_j[None, :]

        o_8 = (r_q * scale) * exp_cg[:, None] + intra

    nw = tl.load(norm_w_ptr + d).to(tl.float32)
    out_cols = N_HV * 128
    for s in tl.static_range(7):
        o_s = tl.sum(o_8 * (offs_b[:, None] == s).to(tl.float32), axis=0)
        row_s = pid_m * 7 + s
        z_s = tl.load(z_in_ptr + row_s * stride_zm + z_col_off + pid_hv * 128 + d).to(
            tl.float32
        )
        inv_o = tl.rsqrt(tl.sum(o_s * o_s, axis=0) / 128.0 + eps)
        o_gated = (o_s * inv_o * nw * tl.sigmoid(z_s)).to(tl.float16)
        tl.store(o_out_ptr + row_s * out_cols + pid_hv * 128 + d, o_gated)


@triton.jit
def _clsm_gate_apply_add_kernel(
    ao_ptr,  # [N, 2048] fp16 (in-place updated: ao += go * gate)
    go_ptr,  # [N, 2048] fp16
    dyn_ptr,  # [N, 2048] fp16 (gate_up(lat))
    base_sc_ptr,  # [2048] fp32
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    ao = tl.load(ao_ptr + pid * D + d)
    go = tl.load(go_ptr + pid * D + d).to(tl.float32)
    dy = tl.load(dyn_ptr + pid * D + d).to(tl.float32)
    bs = tl.load(base_sc_ptr + d)
    th = 2.0 * tl.sigmoid(2.0 * dy) - 1.0
    gated = (go * (bs + 0.5 * th)).to(tl.float16)
    tl.store(ao_ptr + pid * D + d, (ao + gated).to(tl.float16))


@triton.jit
def _qsp_spine7_fused_kernel(
    hn_all_ptr,  # [M, 7, 1536] fp16 (q_p[512], gq_p[512], ctx_raw[512])
    en_all_ptr,  # [M, 7, stride_en_b] fp16 (k_p[512], v_p[512], adj_v[512], ge_p[512] [, e_lat[512]])
    u_prev_ptr,  # [M, 7, 512] fp32 (read iff HAS_UPREV, written as u_next!)
    u_next_ptr,  # [M, 7, 512] fp32
    alibi_ptr,  # [8, 7, 7] fp32
    gate_bias_ptr,  # [512] fp32
    rec_bias_ptr,  # [512] fp32 (used iff HAS_UPREV)
    u_mod_out_ptr,  # [M, 7, 512] fp16
    steer_in_ptr,  # [M, 7, 1024] fp16 (written iff HAS_STEER: [e_lat(512), u_next(512)])
    stride_en_b: int,
    HAS_UPREV: tl.constexpr,
    HAS_STEER: tl.constexpr,
):
    pid_m = tl.program_id(0)
    sd = tl.arange(0, 512)

    g_bias = tl.load(gate_bias_ptr + sd)
    if HAS_UPREV:
        rec_g = tl.sigmoid(tl.load(rec_bias_ptr + sd))

    hn_base = hn_all_ptr + pid_m * (7 * 1536)
    en_base = en_all_ptr + pid_m * (7 * stride_en_b)
    un_base = u_next_ptr + pid_m * (7 * 512)
    um_base = u_mod_out_ptr + pid_m * (7 * 512)

    for i in tl.static_range(7):
        qi = tl.load(hn_base + i * 1536 + sd).to(tl.float32)
        gqi = tl.load(hn_base + i * 1536 + 512 + sd).to(tl.float32)
        cxi = tl.load(hn_base + i * 1536 + 1024 + sd).to(tl.float32)

        m_val = tl.full([8], -1.0e30, dtype=tl.float32)
        l_sum = tl.zeros([8], dtype=tl.float32)
        agg_v = tl.zeros([512], dtype=tl.float32)

        for j in tl.static_range(i + 1):
            kj = tl.load(en_base + j * stride_en_b + sd).to(tl.float32)
            vj = tl.load(en_base + j * stride_en_b + 512 + sd).to(tl.float32)
            prod = tl.reshape(qi * kj, [8, 64])
            ab = tl.load(alibi_ptr + tl.arange(0, 8) * 49 + i * 7 + j)
            sc = tl.sum(prod, axis=1) * 0.125 + ab  # 64 ** -0.5 == 0.125

            m_new = tl.maximum(m_val, sc)
            a0 = tl.exp(m_val - m_new)
            pj = tl.exp(sc - m_new)
            a0_512 = tl.reshape(tl.broadcast_to(a0[:, None], [8, 64]), [512])
            pj_512 = tl.reshape(tl.broadcast_to(pj[:, None], [8, 64]), [512])
            agg_v = agg_v * a0_512 + pj_512 * vj
            l_sum = l_sum * a0 + pj
            m_val = m_new

        inv_l_512 = tl.reshape(tl.broadcast_to((1.0 / l_sum)[:, None], [8, 64]), [512])
        agg_v = agg_v * inv_l_512

        adj_i = tl.load(en_base + i * stride_en_b + 1024 + sd).to(tl.float32)
        gei = tl.load(en_base + i * stride_en_b + 1536 + sd).to(tl.float32)
        gate = tl.sigmoid(gqi + gei + g_bias)
        msg = gate * (agg_v + adj_i)

        if HAS_UPREV:
            up_i = tl.load(u_prev_ptr + (pid_m * 7 + i) * 512 + sd)
            u_i = rec_g * up_i + msg
        else:
            u_i = msg

        tl.store(un_base + i * 512 + sd, u_i)
        ctx_m = 2.0 * tl.sigmoid(2.0 * cxi) - 1.0
        u_mod = (u_i * (1.0 + ctx_m)).to(tl.float16)
        tl.store(um_base + i * 512 + sd, u_mod)

        if HAS_STEER:
            elat_i = tl.load(en_base + i * stride_en_b + 2048 + sd)
            st_off = steer_in_ptr + (pid_m * 7 + i) * 1024
            tl.store(st_off + sd, elat_i)
            tl.store(st_off + 512 + sd, u_i.to(tl.float16))


@triton.jit
def _score_sharded_candidates_kernel(
    x_ptr,
    weight_ptr,
    ids_ptr,
    out_ptr,
    K: tl.constexpr,
    VOCAB_START: tl.constexpr,
    SHARD_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    ids = tl.load(ids_ptr + row * K + k, k < K, other=-1) - VOCAB_START
    local = (k < K) & (ids >= 0) & (ids < SHARD_SIZE)
    scores = tl.zeros([BLOCK_K], tl.float32)
    # A tile without a local candidate contributes zeros to the TP reduction.
    if tl.sum(local.to(tl.int32), axis=0) > 0:
        d = tl.arange(0, D)
        x = tl.load(x_ptr + row * D + d).to(tl.float32)
        w = tl.load(
            weight_ptr + ids[:, None] * D + d[None, :], local[:, None], other=0
        ).to(tl.float32)
        scores = tl.sum(w * x[None, :], axis=1)
    tl.store(out_ptr + row * OUT_STRIDE + k, scores, k < K)


@triton.jit
def _weighted_gather_acc_2d_kernel(
    core_ptr,  # [N, D] fp16 partial core embedding
    p_ptr,  # [N, K] fp16
    emb_ptr,  # [V, D] fp16
    ids_ptr,  # [N, K] int32 or int64
    out_ptr,  # [N, D] fp32 partial sum (core + dynamic)
    K: tl.constexpr,
    VOCAB_START: tl.constexpr,
    SHARD_SIZE: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)

    acc = tl.load(
        core_ptr + pid_n * D + offs_d, mask=offs_d < D, other=0.0
    ).to(tl.float32)
    for k_st in range(0, K, BLOCK_K):
        offs_k = k_st + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        p_vec = tl.load(p_ptr + pid_n * K + offs_k, mask=k_mask, other=0.0).to(
            tl.float32
        )
        if tl.max(p_vec, axis=0) > 1.0e-5:
            t_ids = tl.load(ids_ptr + pid_n * K + offs_k, mask=k_mask, other=0).to(
                tl.int64
            )
            t_ids -= VOCAB_START
            local = k_mask & (t_ids >= 0) & (t_ids < SHARD_SIZE)
            e_tile = tl.load(
                emb_ptr + t_ids[:, None] * D + offs_d[None, :],
                mask=local[:, None],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(p_vec[:, None] * e_tile, axis=0)

    tl.store(out_ptr + pid_n * D + offs_d, acc, mask=offs_d < D)


@triton.jit
def _qsp_core_dyn_softmax_kernel(
    core_ptr,  # [N, K_CORE] fp16
    dyn_ptr,  # [N, dyn_stride] fp32, valid K_DYN columns
    p_core_ptr,  # [N, K_CORE] fp16
    p_dyn_ptr,  # [N, K_DYN] fp16
    beta: float,
    dyn_stride: int,
    K_CORE: tl.constexpr,
    K_DYN: tl.constexpr,
    HAS_DYN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    c_base = pid * K_CORE
    m_max = -1.0e30
    for st in range(0, K_CORE, BLOCK):
        offs = st + tl.arange(0, BLOCK)
        v = (
            tl.load(core_ptr + c_base + offs, mask=(offs < K_CORE), other=-1.0e30).to(
                tl.float32
            )
            * beta
        )
        m_max = tl.maximum(m_max, tl.max(v, axis=0))
    if HAS_DYN:
        for dst in range(0, K_DYN, 256):
            d_offs = dst + tl.arange(0, 256)
            dmk = d_offs < K_DYN
            vd = (
                tl.load(dyn_ptr + pid * dyn_stride + d_offs, mask=dmk, other=-1.0e30).to(
                    tl.float32
                )
                * beta
            )
            m_max = tl.maximum(m_max, tl.max(vd, axis=0))

    l_sum = 0.0
    for st in range(0, K_CORE, BLOCK):
        offs = st + tl.arange(0, BLOCK)
        mk = offs < K_CORE
        v = (
            tl.load(core_ptr + c_base + offs, mask=mk, other=-1.0e30).to(tl.float32)
            * beta
        )
        l_sum += tl.sum(tl.where(mk, tl.exp(v - m_max), 0.0), axis=0)
    if HAS_DYN:
        for dst in range(0, K_DYN, 256):
            d_offs = dst + tl.arange(0, 256)
            dmk = d_offs < K_DYN
            vd = (
                tl.load(dyn_ptr + pid * dyn_stride + d_offs, mask=dmk, other=-1.0e30).to(
                    tl.float32
                )
                * beta
            )
            l_sum += tl.sum(tl.where(dmk, tl.exp(vd - m_max), 0.0), axis=0)

    inv_l = 1.0 / l_sum
    for st in range(0, K_CORE, BLOCK):
        offs = st + tl.arange(0, BLOCK)
        mk = offs < K_CORE
        v = (
            tl.load(core_ptr + c_base + offs, mask=mk, other=-1.0e30).to(tl.float32)
            * beta
        )
        pc = tl.exp(v - m_max) * inv_l
        tl.store(p_core_ptr + c_base + offs, pc.to(tl.float16), mask=mk)
    if HAS_DYN:
        for dst in range(0, K_DYN, 256):
            d_offs = dst + tl.arange(0, 256)
            dmk = d_offs < K_DYN
            vd = (
                tl.load(dyn_ptr + pid * dyn_stride + d_offs, mask=dmk, other=-1.0e30).to(
                    tl.float32
                )
                * beta
            )
            pd = tl.exp(vd - m_max) * inv_l
            tl.store(p_dyn_ptr + pid * K_DYN + d_offs, pd.to(tl.float16), mask=dmk)


@triton.jit
def _qsp_rms_writeback_ctx_rmsnorm_kernel(
    h_ptr,  # [M, B, D] fp16
    wproj_ptr,  # [M, B, D] fp16
    ctx_next_ptr,  # [M, D] fp16 (next layer's ctx_delta, added iff HAS_CTX_NEXT)
    valid_ptr,  # [M] bool
    norm_w_ptr,  # [D] fp16 (next layer's input_layernorm.weight, applied iff DO_NORM)
    h_out_ptr,  # [M, B, D] fp16
    hn_out_ptr,  # [M, B, D] fp16
    w_scale: float,
    eps: float,
    B: tl.constexpr,
    HAS_CTX_NEXT: tl.constexpr,
    DO_NORM: tl.constexpr,
    D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    row = pid_m * B + pid_b
    d = tl.arange(0, D)

    hf = tl.load(h_ptr + row * D + d).to(tl.float32)
    pf = tl.load(wproj_ptr + row * D + d).to(tl.float32)
    rms = tl.sqrt(tl.maximum(tl.sum(hf * hf, axis=0) / D, 1.0e-30))
    h_wb = (hf + rms * w_scale * pf).to(tl.float16)

    if HAS_CTX_NEXT:
        vp = tl.load(valid_ptr + pid_m).to(tl.int1)
        if vp:
            cx = tl.load(ctx_next_ptr + pid_m * D + d)
            h_wb = (h_wb + cx).to(tl.float16)

    tl.store(h_out_ptr + row * D + d, h_wb)
    if DO_NORM:
        hwf = h_wb.to(tl.float32)
        nw = tl.load(norm_w_ptr + d).to(tl.float32)
        inv = tl.rsqrt(tl.sum(hwf * hwf, axis=0) / D + eps)
        tl.store(hn_out_ptr + row * D + d, (hwf * inv * nw).to(tl.float16))


@triton.jit
def _tail_innov_prep_kernel(
    ehat_ptr,  # [C, 2048] fp16 (stride_ehc)
    u_ptr,  # [C, 512] fp32/fp16 (stride_uc)
    emb_ptr,  # [C, 2, D], token embeddings followed by LM head rows
    en_w_ptr,  # [2048] fp16
    ln_w_ptr,  # [2048] fp16
    in_w_ptr,  # [2048] fp16 (innov_norm)
    sp_w_ptr,  # [512] fp16 (spine_norm)
    cat_out_ptr,  # [C, 6144] fp16 (writes [2048:6144] once!)
    innov_cat_ptr,  # [C, 2560] fp16
    stride_ehc: int,
    stride_uc: int,
    eps: float,
    D: tl.constexpr,
    DS: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    ds = tl.arange(0, DS)

    e = tl.load(emb_ptr + pid * (2 * D) + d).to(tl.float32)
    w = tl.load(emb_ptr + pid * (2 * D) + D + d).to(tl.float32)
    eh = tl.load(ehat_ptr + pid * stride_ehc + d).to(tl.float32)
    u = tl.load(u_ptr + pid * stride_uc + ds).to(tl.float32)

    ew = tl.load(en_w_ptr + d).to(tl.float32)
    lw = tl.load(ln_w_ptr + d).to(tl.float32)
    iw = tl.load(in_w_ptr + d).to(tl.float32)
    sw = tl.load(sp_w_ptr + ds).to(tl.float32)

    en = (e * tl.rsqrt(tl.sum(e * e, axis=0) / D + eps) * ew).to(tl.float16)
    wn = (w * tl.rsqrt(tl.sum(w * w, axis=0) / D + eps) * lw).to(tl.float16)
    base_cat = cat_out_ptr + pid * (3 * D)
    tl.store(base_cat + D + d, en)
    tl.store(base_cat + 2 * D + d, wn)

    diff = (e - eh).to(tl.float16).to(tl.float32)
    d_inv = tl.rsqrt(tl.sum(diff * diff, axis=0) / D + eps)
    u_bf = u.to(tl.float16).to(tl.float32)
    u_inv = tl.rsqrt(tl.sum(u_bf * u_bf, axis=0) / DS + eps)

    base_in = innov_cat_ptr + pid * (D + DS)
    tl.store(base_in + d, (diff * d_inv * iw).to(tl.float16))
    tl.store(base_in + D + ds, (u_bf * u_inv * sw).to(tl.float16))


@triton.jit
def _tail_innov_finish_kernel(
    hs_ptr,  # [C, 2048] fp16 (stride_hc)
    in_delta_ptr,  # [C, 2048] fp16
    hn_w_ptr,  # [2048] fp16
    cat_fp16_ptr,  # [C, 6144] fp16 (already holds en, wn at [2048:6144])
    m_out_ptr,  # [C, 2048] fp16 (h_base_s = hs + in_delta)
    stride_hc: int,
    eps: float,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)

    hs = tl.load(hs_ptr + pid * stride_hc + d)
    dl = tl.load(in_delta_ptr + pid * D + d)
    hb = (hs + dl).to(tl.float16)
    tl.store(m_out_ptr + pid * D + d, hb)

    hbf = hb.to(tl.float32)
    hw = tl.load(hn_w_ptr + d).to(tl.float32)
    hn = (hbf * tl.rsqrt(tl.sum(hbf * hbf, axis=0) / D + eps) * hw).to(tl.float16)

    base_bf = cat_fp16_ptr + pid * (3 * D)
    tl.store(base_bf + d, hn)


@triton.jit
def _add_and_rmsnorm_kernel(
    a_ptr,  # [C, D] fp16 (stride_ac)
    b_ptr,  # [C, D] fp16 (stride_bc)
    nw_ptr,  # [D] fp16
    sum_out_ptr,  # [C, D] fp16
    norm_fp16_ptr,  # [C, D] fp16 (written iff not WRITE_FP8)
    stride_ac: int,
    stride_bc: int,
    eps: float,
    D: tl.constexpr,
):
    pid = tl.program_id(0)
    d = tl.arange(0, D)
    a = tl.load(a_ptr + pid * stride_ac + d)
    b = tl.load(b_ptr + pid * stride_bc + d)
    s = (a + b).to(tl.float16)
    tl.store(sum_out_ptr + pid * D + d, s)

    sf = s.to(tl.float32)
    nw = tl.load(nw_ptr + d).to(tl.float32)
    yn = (sf * tl.rsqrt(tl.sum(sf * sf, axis=0) / D + eps) * nw).to(tl.float16)
    tl.store(norm_fp16_ptr + pid * D + d, yn)


@triton.jit
def _pfx7_kv_store_and_attn_kernel(
    qkv_ptr,  # [C, 6144] fp16 (q: 0..2048, k: 2048..4096, v: 4096..6144)
    k_buf_ptr,  # [C, 16, 7, 128] fp32
    v_buf_ptr,  # [C, 16, 7, 128] fp32
    alibi_ptr,  # [16, 7, 7] fp32
    ao_out_ptr,  # [C, 2048] fp16
    STEP_S: tl.constexpr,
    NH: tl.constexpr,
    B_MAX: tl.constexpr,
    HD: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    d = tl.arange(0, HD)
    D = NH * HD

    q_off = pid_c * (3 * D) + pid_h * HD + d
    k_off = pid_c * (3 * D) + D + pid_h * HD + d
    v_off = pid_c * (3 * D) + 2 * D + pid_h * HD + d

    q = tl.load(qkv_ptr + q_off).to(tl.float32)
    k_cur = tl.load(qkv_ptr + k_off).to(tl.float32)
    v_cur = tl.load(qkv_ptr + v_off).to(tl.float32)

    kv_base = ((pid_c * NH + pid_h) * B_MAX) * HD
    tl.store(k_buf_ptr + kv_base + STEP_S * HD + d, k_cur)
    tl.store(v_buf_ptr + kv_base + STEP_S * HD + d, v_cur)

    if STEP_S == 0:
        tl.store(ao_out_ptr + pid_c * D + pid_h * HD + d, v_cur.to(tl.float16))
    else:
        scale = 0.08838834764831845  # 128 ** -0.5
        m_val = -1.0e30
        l_sum = 0.0
        acc = tl.zeros([HD], dtype=tl.float32)
        alibi_base = (pid_h * B_MAX + STEP_S) * B_MAX
        for j in tl.static_range(0, STEP_S + 1):
            kj = tl.load(k_buf_ptr + kv_base + j * HD + d)
            vj = tl.load(v_buf_ptr + kv_base + j * HD + d)
            ab = tl.load(alibi_ptr + alibi_base + j)
            sc = tl.sum(q * kj, axis=0) * scale + ab
            m_new = tl.maximum(m_val, sc)
            alpha = tl.exp(m_val - m_new)
            p_j = tl.exp(sc - m_new)
            l_sum = l_sum * alpha + p_j
            acc = acc * alpha + p_j * vj
            m_val = m_new
        ao = acc / l_sum
        tl.store(ao_out_ptr + pid_c * D + pid_h * HD + d, ao.to(tl.float16))


@triton.jit
def stage_qsa_slots(
    packed,
    block_table,
    length_ptr,
    last_row,
    active_ptr,
    slots,
    counts,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    PAGE: tl.constexpr,
    SELECT: tl.constexpr,
    RECENT: tl.constexpr,
):
    length = tl.load(length_ptr).to(tl.int32)
    active = tl.load(active_ptr)
    if not active:
        tl.store(counts, 0)
    elif length <= SELECT:
        short_positions = tl.arange(0, SELECT)
        short_pages = tl.load(
            block_table + short_positions // PAGE,
            (short_positions < length) & (short_positions // PAGE < MAX_BLOCKS),
            other=0,
        )
        # vLLM BlockPool reserves physical block 0 as its null block.
        short_slots = tl.where(
            short_pages > 0,
            short_pages * PAGE + short_positions % PAGE,
            -1,
        )
        tl.store(slots + short_positions, short_slots)
        tl.store(counts, length)
    else:
        row = tl.load(last_row).to(tl.int32)
        start = length - RECENT
        columns = tl.arange(0, TILE)
        entries = tl.load(packed + row * (WIDTH + 1) + WIDTH)
        tokens = tl.load(
            packed + row * (WIDTH + 1) + columns, columns < WIDTH, other=-1
        )
        keep = (columns < entries) & (tokens >= 0) & (tokens < start)
        ranks = tl.cumsum(keep.to(tl.int32)) - 1
        take = keep & (ranks < SELECT - RECENT)
        sparse_pages = tl.load(
            block_table + tokens // PAGE, take & (tokens // PAGE < MAX_BLOCKS), other=0
        )
        sparse_slots = tl.where(
            sparse_pages > 0,
            sparse_pages * PAGE + tokens % PAGE,
            -1,
        )
        tl.store(slots + ranks, sparse_slots, take)

        sparse_count = tl.minimum(tl.sum(keep.to(tl.int32), axis=0), SELECT - RECENT)
        offsets = tl.arange(0, RECENT)
        recent = start + offsets
        recent_pages = tl.load(
            block_table + recent // PAGE, recent // PAGE < MAX_BLOCKS, other=0
        )
        recent_slots = tl.where(
            recent_pages > 0,
            recent_pages * PAGE + recent % PAGE,
            -1,
        )
        tl.store(slots + sparse_count + offsets, recent_slots)
        tl.store(counts, sparse_count + RECENT)


@triton.jit
def _anchor_rows_local_kernel(
    embed_ptr,
    head_ptr,
    tok_ptr,
    out_ptr,
    vocab_start,
    shard_size,
    D: tl.constexpr,
):
    pid_c = tl.program_id(0)
    d = tl.arange(0, D)
    tok = tl.load(tok_ptr + pid_c).to(tl.int64) - vocab_start
    owned = (tok >= 0) & (tok < shard_size)
    safe = tl.maximum(tok, 0).to(tl.int32)
    load_mask = owned & (d < D)
    store_mask = d < D
    base = out_ptr + pid_c * (2 * D)
    tl.store(
        base + d,
        tl.load(embed_ptr + safe * D + d, mask=load_mask, other=0.0),
        mask=store_mask,
    )
    tl.store(
        base + D + d,
        tl.load(head_ptr + safe * D + d, mask=load_mask, other=0.0),
        mask=store_mask,
    )


@triton.jit
def _tail_select_argmax_kernel(
    scores_ptr,
    ids_ptr,
    cur_tok_ptr,
    out_toks_ptr,
    step,
    score_stride,
    B: tl.constexpr,
    K_CAND: tl.constexpr,
    TILE: tl.constexpr,
):
    pid_c = tl.program_id(0)
    offs = tl.arange(0, TILE)
    mask = offs < K_CAND
    scores = tl.load(
        scores_ptr + pid_c * score_stride + offs,
        mask=mask,
        other=-1.0e30,
    )
    best_idx = tl.argmax(scores, axis=0)
    best_id = tl.load(ids_ptr + pid_c * K_CAND + best_idx).to(tl.int64)
    tl.store(cur_tok_ptr + pid_c, best_id)
    tl.store(out_toks_ptr + pid_c * B + step, best_id)


@triton.jit
def _stage_gdn_layer_kernel(
    req_slot_ptr,
    committed_ptr,
    last_row_ptr,
    aux_ptr,
    spec_ptr,
    non_spec_ptr,
    history_ptr,
    boundary_ptr,
    history_valid_ptr,
    boundary_valid_ptr,
    state_slots_ptr,
    spec_stride,
    HAS_SPEC: tl.constexpr,
    UPDATE_VALID: tl.constexpr,
    H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d < H
    is_head = pid_d == 0
    req_slot = tl.load(req_slot_ptr).to(tl.int32)
    committed = tl.load(committed_ptr).to(tl.int32)
    last_row = tl.load(last_row_ptr).to(tl.int32)
    for s in tl.static_range(0, 3):
        shifted = committed + s
        fresh = shifted >= 3
        old_step = tl.minimum(shifted, 2)
        new_idx = tl.maximum(last_row + s - 2, 0)
        old_row = history_ptr + (req_slot * 3 + old_step) * H + d
        new_val = tl.load(aux_ptr + new_idx * H + d, mask=d_mask, other=0.0)
        old_val = tl.load(old_row, mask=d_mask, other=0.0)
        val = tl.where(fresh, new_val, old_val)
        tl.store(history_ptr + (req_slot * 3 + s) * H + d, val, mask=d_mask)
        tl.store(boundary_ptr + s * H + d, val, mask=d_mask)
        if UPDATE_VALID:
            old_valid = tl.load(
                history_valid_ptr + req_slot * 3 + old_step,
                mask=is_head,
                other=0,
            ).to(tl.int1)
            new_valid = old_valid | fresh
            tl.store(
                history_valid_ptr + req_slot * 3 + s,
                new_valid,
                mask=is_head,
            )
            tl.store(boundary_valid_ptr + s, new_valid, mask=is_head)
    if HAS_SPEC:
        col = tl.minimum(tl.maximum(committed - 1, 0), spec_stride - 1)
        slot = tl.load(spec_ptr + col, mask=is_head, other=0)
    else:
        slot = tl.load(non_spec_ptr, mask=is_head, other=0)
    slot = tl.where(committed > 0, slot, 0)
    tl.store(state_slots_ptr, slot.to(tl.int32), mask=is_head)


@triton.jit
def _stage_step_kernel(
    idx_mapping_ptr,
    qsl_ptr,
    num_rejected_ptr,
    seq_lens_ptr,
    num_sampled_ptr,
    last_sampled_ptr,
    last_hidden_ptr,
    aux0_ptr,
    aux1_ptr,
    aux2_ptr,
    aux3_ptr,
    aux4_ptr,
    active_ptr,
    length_ptr,
    anchor_ptr,
    hidden_ptr,
    features_ptr,
    req_slot_ptr,
    committed_ptr,
    last_row_ptr,
    max_rows,
    H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d < H
    slot = tl.load(idx_mapping_ptr).to(tl.int64)
    req_slot = tl.where(slot < 0, 1, slot)
    qsl0 = tl.load(qsl_ptr).to(tl.int64)
    qsl1 = tl.load(qsl_ptr + 1).to(tl.int64)
    num_rej = tl.load(num_rejected_ptr).to(tl.int64)
    end = qsl1 - num_rej
    committed = tl.maximum(end - qsl0, 0)
    committed = tl.where(slot < 0, 0, committed)
    last = tl.minimum(tl.maximum(end - 1, 0), max_rows - 1)
    num_samp = tl.load(num_sampled_ptr).to(tl.int64)
    active = (committed > 0) & (num_samp > 0)
    seq_len = tl.maximum(tl.load(seq_lens_ptr).to(tl.int64) - num_rej, 0)
    safe_slot = tl.maximum(slot, 0)
    tok = tl.load(last_sampled_ptr + safe_slot).to(tl.int64)
    anchor = tl.where(active, tok, 0)
    if pid_d == 0:
        tl.store(active_ptr, active)
        tl.store(length_ptr, seq_len)
        tl.store(anchor_ptr, anchor)
        tl.store(req_slot_ptr, req_slot)
        tl.store(committed_ptr, committed)
        tl.store(last_row_ptr, last)
    src = (last * H).to(tl.int32)
    tl.store(
        hidden_ptr + d,
        tl.load(last_hidden_ptr + src + d, mask=d_mask, other=0.0),
        mask=d_mask,
    )
    tl.store(
        features_ptr + d,
        tl.load(aux0_ptr + src + d, mask=d_mask, other=0.0),
        mask=d_mask,
    )
    tl.store(
        features_ptr + H + d,
        tl.load(aux1_ptr + src + d, mask=d_mask, other=0.0),
        mask=d_mask,
    )
    tl.store(
        features_ptr + 2 * H + d,
        tl.load(aux2_ptr + src + d, mask=d_mask, other=0.0),
        mask=d_mask,
    )
    tl.store(
        features_ptr + 3 * H + d,
        tl.load(aux3_ptr + src + d, mask=d_mask, other=0.0),
        mask=d_mask,
    )
    tl.store(
        features_ptr + 4 * H + d,
        tl.load(aux4_ptr + src + d, mask=d_mask, other=0.0),
        mask=d_mask,
    )
