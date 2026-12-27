// SPDX-License-Identifier: Apache-2.0
// Fast sm_75 mma.sync.m16n8k8 split-KV grouped-Q decode kernel for Muse Glimmer INT4_GROUP32 KV cache.
// Reads and dequantizes each KV token ONCE across all query tokens (q_len <= 8) and all GQA heads (<= 16),
// eliminating the 8x redundant KV reads and scalar byte loads in triton_unified_attention.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t b0,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ uint32_t pack_h2(half a, half b) {
    half2 h = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

struct Group32Raw {
    uint32_t w0, w1, w2, w3, sm;
};

__device__ __forceinline__ Group32Raw load_group32_raw(const uint8_t* __restrict__ ptr) {
    const uint32_t* u = reinterpret_cast<const uint32_t*>(ptr);
    Group32Raw r;
    r.w0 = __ldg(u + 0);
    r.w1 = __ldg(u + 1);
    r.w2 = __ldg(u + 2);
    r.w3 = __ldg(u + 3);
    r.sm = __ldg(u + 4);
    return r;
}

__device__ __forceinline__ void unpack_group32_to_smem(Group32Raw r, half* __restrict__ dst) {
    half2 sm_h2 = *reinterpret_cast<const half2*>(&r.sm);
    half2 s2 = __half2half2(__low2half(sm_h2));
    half2 m2 = __half2half2(__high2half(sm_h2));
    const half2 c1024 = __float2half2_rn(1024.0f);
    uint32_t* out_u = reinterpret_cast<uint32_t*>(dst);
    uint32_t words[4] = {r.w0, r.w1, r.w2, r.w3};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w = words[i];
        uint32_t t0 = __byte_perm(w, 0, 0x4140);
        uint32_t t1 = __byte_perm(w, 0, 0x4342);
        uint32_t lo01 = (t0 & 0x000F000Fu) | 0x64006400u;
        uint32_t lo23 = (t1 & 0x000F000Fu) | 0x64006400u;
        uint32_t hi01 = ((t0 >> 4) & 0x000F000Fu) | 0x64006400u;
        uint32_t hi23 = ((t1 >> 4) & 0x000F000Fu) | 0x64006400u;
        half2 h_lo01 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&lo01), c1024), s2, m2);
        half2 h_lo23 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&lo23), c1024), s2, m2);
        half2 h_hi01 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&hi01), c1024), s2, m2);
        half2 h_hi23 = __hfma2(__hsub2(*reinterpret_cast<const half2*>(&hi23), c1024), s2, m2);
        out_u[i * 2 + 0]     = *reinterpret_cast<const uint32_t*>(&h_lo01);
        out_u[i * 2 + 1]     = *reinterpret_cast<const uint32_t*>(&h_lo23);
        out_u[8 + i * 2 + 0] = *reinterpret_cast<const uint32_t*>(&h_hi01);
        out_u[8 + i * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h_hi23);
    }
}

__device__ __forceinline__ void zero_group32_smem(half* __restrict__ dst) {
    uint4 z = make_uint4(0, 0, 0, 0);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
}

template<int TILE_K, int NUM_WARPS, int D = 128>
__global__ __launch_bounds__(NUM_WARPS * 32, 1)
void int4_g32_gqa_splitkv_mma_kernel(
    float* __restrict__ segm_out,
    float* __restrict__ segm_max,
    float* __restrict__ segm_exp,
    const half* __restrict__ Q_ptr,
    const uint8_t* __restrict__ K_ptr,
    const uint8_t* __restrict__ V_ptr,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ cu_q,
    float scale,
    int64_t bt_stride,
    int64_t q_s0, int64_t q_s1,
    int64_t sk0, int64_t sk1, int64_t sk2,
    int64_t sv0, int64_t sv1, int64_t sv2,
    int block_size,
    int num_q_heads,
    int num_q_per_kv,
    int num_segs
) {
    constexpr int LD = D + 8;
    constexpr int N_NTILES = TILE_K / 8;
    constexpr int K_KTILES = D / 8;
    constexpr int PV_KTILES = TILE_K / 8;
    constexpr int PV_NTILES = D / 8;
    constexpr int GROUPS_PER_SIDE = TILE_K * 4;

    __shared__ __align__(16) half s_K[TILE_K * LD];
    __shared__ __align__(16) half s_V[TILE_K * LD];

    const int seq_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int seg_idx = blockIdx.z;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int lid = lane & 3;

    const int seq_len = seq_lens[seq_idx];
    const int q_start = cu_q[seq_idx];
    const int q_len = cu_q[seq_idx + 1] - q_start;
    if (q_len <= 0 || seq_len <= 0) return;

    const int tiles_per_seg = (seq_len + num_segs * TILE_K - 1) / (num_segs * TILE_K);
    const int tile_lo = seg_idx * tiles_per_seg;
    const int total_tiles = (seq_len + TILE_K - 1) / TILE_K;
    const int tile_hi = min((seg_idx + 1) * tiles_per_seg, total_tiles);
    if (tile_lo >= tile_hi) return;

    const int context_len = seq_len - q_len;
    const int row_base = warp_id * 16;
    const int r0 = row_base + group;
    const int r1 = row_base + group + 8;
    const int qpos0 = r0 / num_q_per_kv;
    const int qpos1 = r1 / num_q_per_kv;
    const int h0 = kv_head * num_q_per_kv + (r0 % num_q_per_kv);
    const int h1 = kv_head * num_q_per_kv + (r1 % num_q_per_kv);
    const bool valid0 = (qpos0 < q_len);
    const bool valid1 = (qpos1 < q_len);
    const int qabs0 = context_len + qpos0;
    const int qabs1 = context_len + qpos1;

    // Pre-scale Q in fp16 (matches reference scale * Q @ K^T within ~1 ULP fp16)
    uint32_t q_a0[K_KTILES], q_a1[K_KTILES];
    const half2 scale2 = __float2half2_rn(scale);
    #pragma unroll
    for (int k = 0; k < K_KTILES; ++k) {
        int col = k * 8 + lid * 2;
        if (valid0) {
            half2 v = *reinterpret_cast<const half2*>(Q_ptr + (int64_t)(q_start + qpos0) * q_s0 + (int64_t)h0 * q_s1 + col);
            v = __hmul2(v, scale2);
            q_a0[k] = *reinterpret_cast<const uint32_t*>(&v);
        } else {
            q_a0[k] = 0u;
        }
        if (valid1) {
            half2 v = *reinterpret_cast<const half2*>(Q_ptr + (int64_t)(q_start + qpos1) * q_s0 + (int64_t)h1 * q_s1 + col);
            v = __hmul2(v, scale2);
            q_a1[k] = *reinterpret_cast<const uint32_t*>(&v);
        } else {
            q_a1[k] = 0u;
        }
    }

    float acc0[PV_NTILES], acc1[PV_NTILES], acc2[PV_NTILES], acc3[PV_NTILES];
    #pragma unroll
    for (int n = 0; n < PV_NTILES; ++n) {
        acc0[n] = 0.0f; acc1[n] = 0.0f; acc2[n] = 0.0f; acc3[n] = 0.0f;
    }
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride;
    const int64_t k_h_off = (int64_t)kv_head * sk2;
    const int64_t v_h_off = (int64_t)kv_head * sv2;

    const bool is_v = (tid >= GROUPS_PER_SIDE);
    const int gidx = is_v ? (tid - GROUPS_PER_SIDE) : tid;
    const int gtok = gidx >> 2;
    const int ggrp = gidx & 3;
    half* const smem_dst = (is_v ? s_V : s_K) + gtok * LD + ggrp * 32;
    const uint8_t* const kv_base = is_v ? (V_ptr + v_h_off + ggrp * 20) : (K_ptr + k_h_off + ggrp * 20);
    const int64_t s0_kv = is_v ? sv0 : sk0;
    const int64_t s1_kv = is_v ? sv1 : sk1;

    auto fetch_tile = [&](int t_idx, Group32Raw &out_raw, bool &out_valid) {
        int seq_pos = t_idx * TILE_K + gtok;
        out_valid = (seq_pos < seq_len);
        if (out_valid) {
            int64_t blk = (int64_t)__ldg(bt_row + seq_pos / block_size);
            int64_t slot = (int64_t)(seq_pos % block_size);
            out_raw = load_group32_raw(kv_base + blk * s0_kv + slot * s1_kv);
        }
    };

    Group32Raw cur_raw;
    bool cur_valid = false;
    fetch_tile(tile_lo, cur_raw, cur_valid);

    for (int t = tile_lo; t < tile_hi; ++t) {
        const int base_seq = t * TILE_K;

        if (cur_valid) unpack_group32_to_smem(cur_raw, smem_dst);
        else zero_group32_smem(smem_dst);
        __syncthreads();

        if (t + 1 < tile_hi) {
            fetch_tile(t + 1, cur_raw, cur_valid);
        }

        // S = Q @ K^T (16 x TILE_K)
        float s0[N_NTILES], s1[N_NTILES], s2[N_NTILES], s3[N_NTILES];
        #pragma unroll
        for (int n = 0; n < N_NTILES; ++n) {
            s0[n] = 0.0f; s1[n] = 0.0f; s2[n] = 0.0f; s3[n] = 0.0f;
            const half* k_row_ptr = s_K + (n * 8 + group) * LD;
            #pragma unroll
            for (int k = 0; k < K_KTILES; ++k) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(k_row_ptr + k * 8 + lid * 2);
                mma_m16n8k8_f32_f16(s0[n], s1[n], s2[n], s3[n], q_a0[k], q_a1[k], b0, s0[n], s1[n], s2[n], s3[n]);
            }
        }

        const bool is_full_tile =
            (base_seq + TILE_K - 1 <= qabs0) &&
            (base_seq + TILE_K - 1 <= qabs1) &&
            valid0 && valid1 &&
            (base_seq + TILE_K <= seq_len);
        if (!is_full_tile) {
            #pragma unroll
            for (int n = 0; n < N_NTILES; ++n) {
                int col0 = base_seq + n * 8 + lid * 2;
                int col1 = col0 + 1;
                if (!valid0 || col0 >= seq_len || col0 > qabs0) s0[n] = -INFINITY;
                if (!valid0 || col1 >= seq_len || col1 > qabs0) s1[n] = -INFINITY;
                if (!valid1 || col0 >= seq_len || col0 > qabs1) s2[n] = -INFINITY;
                if (!valid1 || col1 >= seq_len || col1 > qabs1) s3[n] = -INFINITY;
            }
        }

        float row_max0 = -INFINITY, row_max1 = -INFINITY;
        #pragma unroll
        for (int n = 0; n < N_NTILES; ++n) {
            row_max0 = fmaxf(row_max0, fmaxf(s0[n], s1[n]));
            row_max1 = fmaxf(row_max1, fmaxf(s2[n], s3[n]));
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));

        float m0_new = fmaxf(m0, row_max0);
        float m1_new = fmaxf(m1, row_max1);
        float safe_m0 = (m0_new > -INFINITY) ? m0_new : 0.0f;
        float safe_m1 = (m1_new > -INFINITY) ? m1_new : 0.0f;
        float alpha0 = (m0 > -INFINITY) ? expf(m0 - safe_m0) : 0.0f;
        float alpha1 = (m1 > -INFINITY) ? expf(m1 - safe_m1) : 0.0f;

        float l0_tile = 0.0f, l1_tile = 0.0f;
        uint32_t p_a0[PV_KTILES], p_a1[PV_KTILES];
        #pragma unroll
        for (int n = 0; n < N_NTILES; ++n) {
            float e0 = (s0[n] > -INFINITY) ? expf(s0[n] - safe_m0) : 0.0f;
            float e1 = (s1[n] > -INFINITY) ? expf(s1[n] - safe_m0) : 0.0f;
            float e2 = (s2[n] > -INFINITY) ? expf(s2[n] - safe_m1) : 0.0f;
            float e3 = (s3[n] > -INFINITY) ? expf(s3[n] - safe_m1) : 0.0f;
            l0_tile += e0 + e1;
            l1_tile += e2 + e3;
            p_a0[n] = pack_h2(__float2half(e0), __float2half(e1));
            p_a1[n] = pack_h2(__float2half(e2), __float2half(e3));
        }
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 1);
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 2);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 1);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 2);

        m0 = m0_new; m1 = m1_new;
        l0 = l0 * alpha0 + l0_tile;
        l1 = l1 * alpha1 + l1_tile;

        #pragma unroll
        for (int n = 0; n < PV_NTILES; ++n) {
            acc0[n] *= alpha0; acc1[n] *= alpha0;
            acc2[n] *= alpha1; acc3[n] *= alpha1;
        }

        // acc += P @ V
        #pragma unroll
        for (int k = 0; k < PV_KTILES; ++k) {
            int vk0 = k * 8 + lid * 2;
            const half* vr0 = s_V + vk0 * LD;
            const half* vr1 = s_V + (vk0 + 1) * LD;
            #pragma unroll
            for (int n = 0; n < PV_NTILES; ++n) {
                int d_col = n * 8 + group;
                uint32_t b0 = pack_h2(vr0[d_col], vr1[d_col]);
                mma_m16n8k8_f32_f16(acc0[n], acc1[n], acc2[n], acc3[n], p_a0[k], p_a1[k], b0, acc0[n], acc1[n], acc2[n], acc3[n]);
            }
        }

        __syncthreads();
    }

    const int64_t tok0 = (int64_t)(q_start + qpos0);
    const int64_t tok1 = (int64_t)(q_start + qpos1);
    if (valid0) {
        float* o0 = segm_out + ((tok0 * num_q_heads + h0) * num_segs + seg_idx) * 128;
        #pragma unroll
        for (int n = 0; n < PV_NTILES; ++n) {
            *reinterpret_cast<float2*>(o0 + n * 8 + lid * 2) = make_float2(acc0[n], acc1[n]);
        }
        if (lid == 0) {
            int64_t sidx = (tok0 * num_q_heads + h0) * num_segs + seg_idx;
            segm_max[sidx] = m0;
            segm_exp[sidx] = l0;
        }
    }
    if (valid1) {
        float* o1 = segm_out + ((tok1 * num_q_heads + h1) * num_segs + seg_idx) * 128;
        #pragma unroll
        for (int n = 0; n < PV_NTILES; ++n) {
            *reinterpret_cast<float2*>(o1 + n * 8 + lid * 2) = make_float2(acc2[n], acc3[n]);
        }
        if (lid == 0) {
            int64_t sidx = (tok1 * num_q_heads + h1) * num_segs + seg_idx;
            segm_max[sidx] = m1;
            segm_exp[sidx] = l1;
        }
    }
}

__global__ void reduce_segments_cuda_kernel(
    half* __restrict__ out,
    const float* __restrict__ segm_out,
    const float* __restrict__ segm_max,
    const float* __restrict__ segm_exp,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ cu_q,
    int64_t o_s0, int64_t o_s1,
    int num_seqs, int num_q_heads, int num_segs, int tile_size
) {
    const int tok = blockIdx.x;
    const int head = blockIdx.y;
    const int d = threadIdx.x;
    if (tok >= cu_q[num_seqs]) return;

    int seq_idx = 0;
    if (num_seqs > 1) {
        int l = 0, r = num_seqs;
        while (l < r) {
            int m = (l + r) >> 1;
            if (cu_q[m] <= tok) l = m + 1;
            else r = m;
        }
        seq_idx = l - 1;
    }
    const int seq_len = seq_lens[seq_idx];
    if (seq_len <= 0) return;

    const int tiles_per_seg = (seq_len + num_segs * tile_size - 1) / (num_segs * tile_size);
    const int act_segs = min(num_segs, (seq_len + tiles_per_seg * tile_size - 1) / (tiles_per_seg * tile_size));

    const int64_t stat_base = ((int64_t)tok * num_q_heads + head) * num_segs;
    const int64_t out_base = stat_base * 128 + d;

    float omax = -INFINITY;
    for (int s = 0; s < act_segs; ++s) {
        float se = __ldg(segm_exp + stat_base + s);
        float sm = __ldg(segm_max + stat_base + s);
        if (se > 0.0f && sm != -INFINITY) omax = fmaxf(omax, sm);
    }
    float acc = 0.0f;
    float oexp = 0.0f;
    for (int s = 0; s < act_segs; ++s) {
        float se = __ldg(segm_exp + stat_base + s);
        float sm = __ldg(segm_max + stat_base + s);
        if (se > 0.0f && sm != -INFINITY) {
            float sc = expf(sm - omax);
            oexp += se * sc;
            acc += __ldg(segm_out + out_base + s * 128) * sc;
        }
    }
    float res = (oexp == 0.0f) ? 0.0f : (acc / oexp);
    out[(int64_t)tok * o_s0 + (int64_t)head * o_s1 + d] = __float2half(res);
}

} // namespace

void int4_g32_gqa_mma_fwd(
    torch::Tensor out,
    torch::Tensor segm_out,
    torch::Tensor segm_max,
    torch::Tensor segm_exp,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor block_table,
    torch::Tensor seq_lens,
    torch::Tensor cu_q,
    double scale,
    int64_t block_size,
    int64_t num_q_heads,
    int64_t num_q_per_kv,
    int64_t num_kv_heads,
    int64_t num_segs
) {
    const c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int num_seqs = (int)seq_lens.size(0);
    const int num_tokens = (int)q.size(0);
    if (num_seqs <= 0 || num_tokens <= 0) return;

    dim3 grid(num_seqs, (int)num_kv_heads, (int)num_segs);
    dim3 block(256);
    int4_g32_gqa_splitkv_mma_kernel<32, 8, 128><<<grid, block, 0, stream>>>(
        segm_out.data_ptr<float>(),
        segm_max.data_ptr<float>(),
        segm_exp.data_ptr<float>(),
        reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
        k.data_ptr<uint8_t>(),
        v.data_ptr<uint8_t>(),
        block_table.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        cu_q.data_ptr<int32_t>(),
        (float)scale,
        block_table.stride(0),
        q.stride(0), q.stride(1),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        (int)block_size, (int)num_q_heads, (int)num_q_per_kv, (int)num_segs
    );

    dim3 rgrid(num_tokens, (int)num_q_heads);
    dim3 rblock(128);
    reduce_segments_cuda_kernel<<<rgrid, rblock, 0, stream>>>(
        reinterpret_cast<half*>(out.data_ptr<at::Half>()),
        segm_out.data_ptr<float>(),
        segm_max.data_ptr<float>(),
        segm_exp.data_ptr<float>(),
        seq_lens.data_ptr<int32_t>(),
        cu_q.data_ptr<int32_t>(),
        out.stride(0), out.stride(1),
        num_seqs, (int)num_q_heads, (int)num_segs, 32
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int4_g32_gqa_mma_fwd", &int4_g32_gqa_mma_fwd,
          "Fast sm_75 mma.sync grouped-Q split-KV attention for INT4_GROUP32 KV cache");
}
