// SPDX-License-Identifier: Apache-2.0
#include "wint8_kernel.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace sm75_wint8 {
namespace {

#ifndef WG_R
#define WG_R 4
#endif
#ifndef WG_T
#define WG_T 2
#endif

constexpr int kMaxQuantGroups = 8000;
constexpr int kSmallThreads = 128;
constexpr int kBigThreads = 512;
constexpr int kEpiStride = kRowBlock + 8;

#define CHECK_CUDA(expr)                                                     \
    do {                                                                     \
        cudaError_t err__ = (expr);                                          \
        if (err__ != cudaSuccess) return static_cast<int>(err__);            \
    } while (0)

__device__ __forceinline__ void mma_s8_k16(int& c0, int& c1, unsigned a,
                                           unsigned b) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1)
        : "r"(a), "r"(b));
}

// Four SM75 m8n8k16 instructions form one logical m16n8k32 tile.
// a0/a2 are weight rows 0..7 at even/odd K; a1/a3 are rows 8..15.
// b0/b1 are the matching activation registers.
__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3,
                                       unsigned a0, unsigned a1, unsigned a2,
                                       unsigned a3, unsigned b0, unsigned b1) {
    mma_s8_k16(c0, c1, a0, b0);
    mma_s8_k16(c0, c1, a2, b1);
    mma_s8_k16(c2, c3, a1, b0);
    mma_s8_k16(c2, c3, a3, b1);
}

// Non-volatile variant used only by the W8 per-warp kernel. Its outputs
// are register values only, so ptxas may interleave independent accumulator
// chains across MSTEPS instead of serializing them behind a volatile-asm
// ordering barrier. W4A8 keeps the original volatile mma_s8 unchanged.
__device__ __forceinline__ void mma_s8_k16_nv(int& c0, int& c1, unsigned a,
                                              unsigned b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1)
        : "r"(a), "r"(b));
}

__device__ __forceinline__ void mma_s8_nv(int& c0, int& c1, int& c2, int& c3,
                                          unsigned a0, unsigned a1, unsigned a2,
                                          unsigned a3, unsigned b0,
                                          unsigned b1) {
    mma_s8_k16_nv(c0, c1, a0, b0);
    mma_s8_k16_nv(c0, c1, a2, b1);
    mma_s8_k16_nv(c2, c3, a1, b0);
    mma_s8_k16_nv(c2, c3, a3, b1);
}

__device__ __forceinline__ int clamp_quant_code(float ratio) {
    ratio = fminf(fmaxf(ratio, -127.0f), 127.0f);
    return static_cast<int>(ratio);
}

// Muse's W4 recipe divides by the FP16-rounded scale; Humming's FP32 recipe
// multiplies by the reciprocal. Keep both exact so the generic W8 path matches
// Humming's dynamic-token quantization codes bit-for-bit.
template <bool ROUND_FP16>
__device__ __forceinline__ int quant_code_t(float v, float scale,
                                            float inv_scale) {
    float ratio;
    if constexpr (ROUND_FP16) {
        ratio = rintf(v / scale);
    } else {
        ratio = rintf(v * inv_scale);
    }
    return clamp_quant_code(ratio);
}

// Permute a K index (0..63) inside a 64-K chunk into the activation byte
// order consumed by the INT8 MMA fragment loads.
__device__ __forceinline__ int act_perm_index(int kl) {
    const int half = kl >> 5;
    const int r = kl & 31;
    const int pos = ((r & 1) << 4) | (((r >> 1) & 3) << 2) | (r >> 3);
    const int code_off = half * 32 + pos;
    const int tq = (code_off >> 2) & 3;
    const int reg = code_off >> 4;
    const int b = code_off & 3;
    return tq * 16 + reg * 4 + b;
}

__device__ __forceinline__ uint4 load_uint4(const void* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ float load_bias_or_zero(const __half* bias, int row,
                                                    int n) {
    if (bias != nullptr && row >= 0 && row < n) {
        return __half2float(bias[row]);
    }
    return 0.0f;
}

// ---------------------------------------------------------------------------
// Repack kernels
// ---------------------------------------------------------------------------

__global__ void repack_w4_kernel(const uint8_t* __restrict__ packed,
                                 uint8_t* __restrict__ out_codes,
                                 int64_t total_bytes, int64_t total_frags,
                                 int n, int npad, int k, int packed_stride,
                                 int row_tiles) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = tid; idx < total_bytes; idx += stride) {
        const int64_t frag = idx >> 9;  // 512 bytes per (chunk, row tile)
        const int inner = static_cast<int>(idx & 511);
        const int rt = static_cast<int>(frag % row_tiles);
        const int c = static_cast<int>(frag / row_tiles);
        const int lane = inner >> 4;
        const int bpos = inner & 15;
        const int word = bpos >> 2;
        const int j = bpos & 3;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int row = rt * 16 + g + ((word & 1) ? 8 : 0);
        const int half = (word >= 2) ? 32 : 0;
        const int k_even = c * 64 + half + 8 * j + 2 * t;
        uint8_t val = 0;
        if (row < n && k_even < k) {
            val = packed[static_cast<int64_t>(row) * packed_stride +
                         (k_even >> 1)];
        }
        out_codes[idx] = val;
    }
    (void)total_frags;
    (void)npad;
}

__global__ void repack_w8_kernel(const int8_t* __restrict__ weight,
                                 uint8_t* __restrict__ out_codes,
                                 int64_t total_bytes, int n, int n_pad,
                                 int k, int kpad, int row_tiles) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = tid; idx < total_bytes; idx += stride) {
        const int64_t frag = idx >> 10;  // 1024 bytes per (chunk, row tile)
        const int inner = static_cast<int>(idx & 1023);
        const int rt = static_cast<int>(frag % row_tiles);
        const int c = static_cast<int>(frag / row_tiles);
        // Split each 1024B (chunk,row-tile) fragment into two contiguous 512B
        // halves: bytes 0..511 hold every lane's low 16B (a0), bytes 512..1023
        // hold every lane's high 16B (a1). Both W8 warp loads are then fully
        // coalesced 512B transactions instead of 32B-strided half-line loads.
        const int half_sel = inner >> 9;
        const int rem = inner & 511;
        const int lane = rem >> 4;
        const int bpos = (half_sel << 4) | (rem & 15);
        const int word = bpos >> 2;
        const int b = bpos & 3;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int row = rt * 16 + g + ((word & 1) ? 8 : 0);
        const int half = (word >= 4) ? 32 : 0;
        const int parity = (word >> 1) & 1;
        const int kk = c * 64 + half + 8 * b + 2 * t + parity;
        uint8_t val = 0;
        if (row < n && kk < k) {
            val = static_cast<uint8_t>(weight[static_cast<int64_t>(row) * k + kk]);
        }
        out_codes[idx] = val;
    }
    (void)n_pad;
    (void)kpad;
}

__global__ void repack_params_kernel(const float* __restrict__ scales,
                                     const float* __restrict__ offsets,
                                     float* __restrict__ out_params, int n,
                                     int npad, int groups) {
    const int64_t total = static_cast<int64_t>(groups) * npad;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float2* dst = reinterpret_cast<float2*>(out_params);
    for (int64_t idx = tid; idx < total; idx += stride) {
        const int g = static_cast<int>(idx / npad);
        const int row = static_cast<int>(idx - static_cast<int64_t>(g) * npad);
        float2 p = make_float2(0.0f, 0.0f);
        if (row < n) {
            const int64_t src = static_cast<int64_t>(row) * groups + g;
            p.x = scales ? scales[src] : 0.0f;
            p.y = offsets ? offsets[src] : 0.0f;
        }
        dst[idx] = p;
    }
}

// ---------------------------------------------------------------------------
// Activation quantization
// ---------------------------------------------------------------------------

template <bool PER_CHANNEL, bool ROUND_FP16>
__global__ __launch_bounds__(1024) void quantize_kernel(
    const __half* __restrict__ x, int8_t* __restrict__ codes,
    int32_t* __restrict__ sums, float* __restrict__ scales, int m, int k,
    int kpad, int groups, int group_size, int round_scale_fp16) {
    (void)round_scale_fp16;
    extern __shared__ __align__(16) int smem[];
    const int warp_count = blockDim.x >> 5;
    int* s_sums = smem;  // groups ints
    const int token = blockIdx.x;
    if (token >= m) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __half* row = x + static_cast<int64_t>(token) * k;

    float local_max = 0.0f;
    const int vecs = k >> 3;
    const bool aligned_rows =
        ((k & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);
    if (aligned_rows) {
        for (int v = tid; v < vecs; v += blockDim.x) {
            uint4 raw = *reinterpret_cast<const uint4*>(row + v * 8);
            const __half* h = reinterpret_cast<const __half*>(&raw);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                local_max = fmaxf(local_max, fabsf(__half2float(h[i])));
            }
        }
        for (int i = (vecs << 3) + tid; i < k; i += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(__half2float(row[i])));
        }
    } else {
        for (int i = tid; i < k; i += blockDim.x) {
            local_max = fmaxf(local_max, fabsf(__half2float(row[i])));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max =
            fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float warp_max[32];
    __shared__ float s_scale;
    if (lane == 0) warp_max[warp] = local_max;
    if constexpr (PER_CHANNEL) {
        if (tid == 0) s_sums[0] = 0;
    } else {
        for (int g = tid; g < groups; g += blockDim.x) s_sums[g] = 0;
    }
    __syncthreads();
    float amax = warp_max[0];
    for (int i = 1; i < warp_count; ++i) amax = fmaxf(amax, warp_max[i]);
    if (tid == 0) {
        float scale;
        if constexpr (ROUND_FP16) {
            const float raw_scale =
                fmaxf(amax / 127.0f, 5.9604644775390625e-8f);  // 2^-24
            scale = __half2float(__float2half_rn(raw_scale));
        } else {
            // Match Humming's FP32 dynamic-token INT8 scale recipe.
            scale = fmaxf(amax / 127.0f, 1e-30f);
        }
        s_scale = scale;
        scales[token] = scale;
    }
    __syncthreads();
    const float scale = s_scale;
    const float inv_scale = 1.0f / scale;

    const int code_mpad = (m + 63) & ~63;
    const int64_t chunk_stride = static_cast<int64_t>(code_mpad) * 64;
    const int total_chunks = kpad >> 6;
    const int group_width =
        PER_CHANNEL ? 32 : ((group_size >= 64) ? 32 : 16);
    // For per-channel scales or 32/64-element groups every group sum is
    // produced by a single warp chunk or a warp-local accumulation.  Avoid
    // per-chunk shared atomics (the hot path for per-channel W8 checkpoints
    // such as Muse) and only sync/reduce once per warp or write directly.
    const bool direct_group_write =
        !PER_CHANNEL && (group_size == 32 || group_size == 64);
    const bool row_aligned32 =
        ((reinterpret_cast<uintptr_t>(row) & 3u) == 0u) && ((k & 1) == 0);
    // Prefetch a batch of chunks per warp: the previous scalar loop exposed
    // the full global-load latency at every shared-buffer sync point.
    constexpr int kQuantPrefetch = 8;
    const int perm0 = act_perm_index(lane * 2);
    const int perm1 = act_perm_index(lane * 2 + 1);
    int channel_sum = 0;
    const int warp_step = warp_count * kQuantPrefetch;
    for (int c_base = warp; c_base < total_chunks; c_base += warp_step) {
        uint32_t raw_batch[kQuantPrefetch];
#pragma unroll
        for (int b = 0; b < kQuantPrefetch; ++b) {
            const int c = c_base + b * warp_count;
            uint32_t raw = 0;
            if (c < total_chunks) {
                const int kl0 = c * 64 + lane * 2;
                if (kl0 < k) {
                    if (row_aligned32 && kl0 + 1 < k) {
                        raw = *reinterpret_cast<const uint32_t*>(row + kl0);
                    } else {
                        raw = static_cast<uint32_t>(__half_as_ushort(row[kl0]));
                        if (kl0 + 1 < k) {
                            raw |= static_cast<uint32_t>(
                                       __half_as_ushort(row[kl0 + 1]))
                                   << 16;
                        }
                    }
                }
            }
            raw_batch[b] = raw;
        }
#pragma unroll
        for (int b = 0; b < kQuantPrefetch; ++b) {
            const int c = c_base + b * warp_count;
            if (c >= total_chunks) break;
            int g_of_pair = 0;
            if constexpr (!PER_CHANNEL) {
                g_of_pair = (c * 64 + lane * 2) / group_size;
            }
            const int kl0 = c * 64 + lane * 2;
            const uint32_t raw = raw_batch[b];
            const float f0 =
                __half2float(__ushort_as_half(static_cast<unsigned short>(raw)));
            const float f1 = __half2float(
                __ushort_as_half(static_cast<unsigned short>(raw >> 16)));
            const int code0 =
                (kl0 < k) ? quant_code_t<ROUND_FP16>(f0, scale, inv_scale)
                          : 0;
            const int code1 = (kl0 + 1 < k)
                                  ? quant_code_t<ROUND_FP16>(f1, scale, inv_scale)
                                  : 0;
            const int local_sum = code0 + code1;
            const int64_t out_base = static_cast<int64_t>(c) * chunk_stride +
                                     static_cast<int64_t>(token) * 64;
            codes[out_base + perm0] = static_cast<int8_t>(code0);
            codes[out_base + perm1] = static_cast<int8_t>(code1);
            int group_sum = local_sum;
            if constexpr (PER_CHANNEL) {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    group_sum += __shfl_down_sync(0xffffffffu, group_sum, off,
                                                  32);
                }
                if (lane == 0) channel_sum += group_sum;
            } else {
                for (int off = group_width >> 1; off > 0; off >>= 1) {
                    group_sum += __shfl_down_sync(0xffffffffu, group_sum, off,
                                                  group_width);
                }
                if ((lane & (group_width - 1)) == 0) {
                    const int g = g_of_pair;
                    if (g >= 0 && g < groups) {
                        if (direct_group_write) {
                            s_sums[g] = group_sum;
                        } else {
                            atomicAdd(&s_sums[g], group_sum);
                        }
                    }
                }
            }
        }
    }
    if constexpr (PER_CHANNEL) {
        if (lane == 0) atomicAdd(&s_sums[0], channel_sum);
    }
    __syncthreads();
    const int sum_stride = (m + 7) & ~7;
    for (int g = tid; g < groups; g += blockDim.x) {
        sums[static_cast<int64_t>(g) * sum_stride + token] = s_sums[g];
    }
}

// ---------------------------------------------------------------------------
// Weight fragments and group epilogue
// ---------------------------------------------------------------------------

struct WeightFrag {
    unsigned a0[4];
    unsigned a1[4];
};

template <bool W8>
__device__ __forceinline__ WeightFrag load_weight_frag(
    const uint8_t* __restrict__ weight_codes, int chunk, int rt,
    int row_tiles, int lane) {
    WeightFrag f;
    if constexpr (W8) {
        const int64_t base =
            (static_cast<int64_t>(chunk) * row_tiles + rt) * 1024 +
            static_cast<int64_t>(lane) * 16;
        const uint4 lo = load_uint4(weight_codes + base);
        const uint4 hi = load_uint4(weight_codes + base + 512);
        f.a0[0] = lo.x;
        f.a0[1] = lo.y;
        f.a0[2] = lo.z;
        f.a0[3] = lo.w;
        f.a1[0] = hi.x;
        f.a1[1] = hi.y;
        f.a1[2] = hi.z;
        f.a1[3] = hi.w;
    } else {
        const int64_t base =
            (static_cast<int64_t>(chunk) * row_tiles + rt) * 512 +
            static_cast<int64_t>(lane) * 16;
        const uint4 w = load_uint4(weight_codes + base);
        constexpr unsigned kMask = 0x0f0f0f0fu;
        f.a0[0] = w.x & kMask;
        f.a0[1] = w.y & kMask;
        f.a0[2] = (w.x >> 4) & kMask;
        f.a0[3] = (w.y >> 4) & kMask;
        f.a1[0] = w.z & kMask;
        f.a1[1] = w.w & kMask;
        f.a1[2] = (w.z >> 4) & kMask;
        f.a1[3] = (w.w >> 4) & kMask;
    }
    return f;
}

template <int MSTEPS>
__device__ __forceinline__ int2 load_group_sum_pair(
    const int32_t* __restrict__ group_sums, int group, int sum_stride, int m,
    int warp_tok_base, int lane) {
    int2 v = make_int2(0, 0);
    if (lane >= MSTEPS * 4) return v;
    const int t0 = warp_tok_base + 2 * lane;
    const int32_t* sp =
        group_sums + static_cast<int64_t>(group) * sum_stride;
    if (t0 + 1 < m) {
        v = *reinterpret_cast<const int2*>(sp + t0);
    } else if (t0 < m) {
        v.x = sp[t0];
    }
    return v;
}

template <int MSTEPS>
__device__ __forceinline__ void apply_affine_group(
    const float2* __restrict__ params,
    const int32_t* __restrict__ group_sums, int m, int npad, int sum_stride,
    int group, int row_l0, int row_l1, int warp_tok_base, int lane, int t,
    int (&dot)[MSTEPS][4], float (&res)[MSTEPS][4]) {
    const float2 p0 =
        params[static_cast<int64_t>(group) * npad + row_l0];
    const float2 p1 =
        params[static_cast<int64_t>(group) * npad + row_l1];
    const int2 sp = load_group_sum_pair<MSTEPS>(group_sums, group, sum_stride,
                                                m, warp_tok_base, lane);
#pragma unroll
    for (int mi = 0; mi < MSTEPS; ++mi) {
        const int src = mi * 4 + t;
        const float f0 =
            static_cast<float>(__shfl_sync(0xffffffffu, sp.x, src));
        const float f1 =
            static_cast<float>(__shfl_sync(0xffffffffu, sp.y, src));
        res[mi][0] = fmaf(p0.x, fmaf(p0.y, f0, static_cast<float>(dot[mi][0])),
                          res[mi][0]);
        res[mi][1] = fmaf(p0.x, fmaf(p0.y, f1, static_cast<float>(dot[mi][1])),
                          res[mi][1]);
        res[mi][2] = fmaf(p1.x, fmaf(p1.y, f0, static_cast<float>(dot[mi][2])),
                          res[mi][2]);
        res[mi][3] = fmaf(p1.x, fmaf(p1.y, f1, static_cast<float>(dot[mi][3])),
                          res[mi][3]);
#pragma unroll
        for (int j = 0; j < 4; ++j) dot[mi][j] = 0;
    }
}

template <bool W8, int MSTEPS>
__device__ __forceinline__ void gemm_body(
    const uint8_t* __restrict__ weight_codes,
    const float2* __restrict__ params,
    const int8_t* __restrict__ act_codes,
    const int32_t* __restrict__ group_sums,
    const float* __restrict__ token_scales, const __half* __restrict__ bias,
    __half* __restrict__ out, int m, int n, int kpad, int npad, int groups,
    int group_size, int row0, int token0, int row_warp, int tok_warp,
    int warp_tok_base, int64_t act_tile_base) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_tiles = npad >> 4;
    const int row_base = row0 + row_warp * 16;
    const int rt = row_base >> 4;
    const int row_l0 = row_base + g;
    const int row_l1 = row_l0 + 8;
    const int total_chunks = kpad >> 6;
    const int total_sub = kpad >> 5;
    const int group_units = group_size > 0 ? (group_size >> 5) : 0;
    const int sum_stride = (m + 7) & ~7;
    const int code_mpad = (m + 63) & ~63;
    const int64_t chunk_stride = static_cast<int64_t>(code_mpad) * 64;

    int dot[MSTEPS][4];
    float res[MSTEPS][4];
#pragma unroll
    for (int mi = 0; mi < MSTEPS; ++mi) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot[mi][j] = 0;
            res[mi][j] = 0.0f;
        }
    }

    WeightFrag frag =
        load_weight_frag<W8>(weight_codes, 0, rt, row_tiles, lane);
    for (int c = 0; c < total_chunks; ++c) {
        WeightFrag next;
        if (c + 1 < total_chunks) {
            next = load_weight_frag<W8>(weight_codes, c + 1, rt, row_tiles,
                                        lane);
        }
        const int8_t* act_base =
            act_codes + static_cast<int64_t>(c) * chunk_stride +
            act_tile_base;
        uint4 bv[MSTEPS];
#pragma unroll
        for (int mi = 0; mi < MSTEPS; ++mi) {
            bv[mi] = load_uint4(act_base + mi * 512 + lane * 16);
        }
        // First 32-K subblock.
#pragma unroll
        for (int mi = 0; mi < MSTEPS; ++mi) {
            mma_s8(dot[mi][0], dot[mi][1], dot[mi][2], dot[mi][3],
                   frag.a0[0], frag.a0[1], frag.a0[2], frag.a0[3], bv[mi].x,
                   bv[mi].y);
        }
        {
            const int sub_end = c * 2 + 1;
            const bool boundary =
                (sub_end == total_sub) ||
                (group_size > 0 && (sub_end % group_units) == 0);
            if (boundary) {
                const int grp =
                    group_size > 0 ? (sub_end - 1) / group_units : 0;
                if (grp < groups) {
                    apply_affine_group<MSTEPS>(
                        params, group_sums, m, npad, sum_stride, grp, row_l0,
                        row_l1, warp_tok_base, lane, t, dot, res);
                } else {
#pragma unroll
                    for (int mi = 0; mi < MSTEPS; ++mi) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) dot[mi][j] = 0;
                    }
                }
            }
        }
        // Second 32-K subblock.
#pragma unroll
        for (int mi = 0; mi < MSTEPS; ++mi) {
            mma_s8(dot[mi][0], dot[mi][1], dot[mi][2], dot[mi][3],
                   frag.a1[0], frag.a1[1], frag.a1[2], frag.a1[3], bv[mi].z,
                   bv[mi].w);
        }
        {
            const int sub_end = c * 2 + 2;
            const bool boundary =
                (sub_end == total_sub) ||
                (group_size > 0 && (sub_end % group_units) == 0);
            if (boundary) {
                const int grp =
                    group_size > 0 ? (sub_end - 1) / group_units : 0;
                if (grp < groups) {
                    apply_affine_group<MSTEPS>(
                        params, group_sums, m, npad, sum_stride, grp, row_l0,
                        row_l1, warp_tok_base, lane, t, dot, res);
                } else {
#pragma unroll
                    for (int mi = 0; mi < MSTEPS; ++mi) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) dot[mi][j] = 0;
                    }
                }
            }
        }
        frag = next;
    }

    // Write token-scaled outputs (with optional bias) into shared epilogue.
    extern __shared__ __align__(16) __half epi[];
    const int local_l0 = row_warp * 16 + g;
    const int local_l1 = local_l0 + 8;
    const float bias0 = load_bias_or_zero(bias, row_l0, n);
    const float bias1 = load_bias_or_zero(bias, row_l1, n);
    float ts0 = 0.0f, ts1 = 0.0f;
    if (lane < MSTEPS * 4) {
        const int t0 = warp_tok_base + 2 * lane;
        if (t0 + 1 < m) {
            const float2 v =
                *reinterpret_cast<const float2*>(token_scales + t0);
            ts0 = v.x;
            ts1 = v.y;
        } else if (t0 < m) {
            ts0 = token_scales[t0];
        }
    }
#pragma unroll
    for (int mi = 0; mi < MSTEPS; ++mi) {
        const int src = mi * 4 + t;
        const float sc0 = __shfl_sync(0xffffffffu, ts0, src);
        const float sc1 = __shfl_sync(0xffffffffu, ts1, src);
        const int tl0 = tok_warp * 32 + mi * 8 + 2 * t;
        const int tg0 = token0 + tl0;
        if (tg0 < m) {
            const int64_t e0 = static_cast<int64_t>(tl0) * kEpiStride;
            epi[e0 + local_l0] =
                __float2half_rn(res[mi][0] * sc0 + bias0);
            epi[e0 + local_l1] =
                __float2half_rn(res[mi][2] * sc0 + bias1);
        }
        if (tg0 + 1 < m) {
            const int64_t e1 = static_cast<int64_t>(tl0 + 1) * kEpiStride;
            epi[e1 + local_l0] =
                __float2half_rn(res[mi][1] * sc1 + bias0);
            epi[e1 + local_l1] =
                __float2half_rn(res[mi][3] * sc1 + bias1);
        }
    }
    (void)out;
}

// ---------------------------------------------------------------------------
// Small-M kernel (decode / speculative verification, m <= 64)
// ---------------------------------------------------------------------------

template <bool W8, int MSTEPS>
__global__ __launch_bounds__(kSmallThreads) void gemm_small_kernel(
    const uint8_t* __restrict__ weight_codes,
    const float2* __restrict__ params,
    const int8_t* __restrict__ act_codes,
    const int32_t* __restrict__ group_sums,
    const float* __restrict__ token_scales, const __half* __restrict__ bias,
    __half* __restrict__ out, int m, int n, int kpad, int npad, int groups,
    int group_size) {
    extern __shared__ __align__(16) __half epi[];
    const int row0 = blockIdx.x * kRowBlock;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // 4 row warps, 16 rows each
    gemm_body<W8, MSTEPS>(weight_codes, params, act_codes, group_sums,
                          token_scales, bias, out, m, n, kpad, npad, groups,
                          group_size, row0, 0, warp, 0, 0, 0);
    __syncthreads();
    const bool aligned16 = ((n & 7) == 0);
    constexpr int kRowChunks = kRowBlock / 8;
    const int token_count = min(m, MSTEPS * 8);
    const int total_vec = token_count * kRowChunks;
    for (int v = tid; v < total_vec; v += kSmallThreads) {
        const int tl = v / kRowChunks;
        const int rc = v % kRowChunks;
        const int rl = rc * 8;
        const int rg = row0 + rl;
        if (rg >= n) continue;
        if (aligned16 && rg + 8 <= n) {
            const uint4 vdata = *reinterpret_cast<const uint4*>(
                epi + static_cast<int64_t>(tl) * kEpiStride + rl);
            *reinterpret_cast<uint4*>(out + static_cast<int64_t>(tl) * n + rg) =
                vdata;
        } else {
            const int lim = (rg + 8 <= n) ? 8 : (n - rg);
            for (int j = 0; j < lim; ++j) {
                out[static_cast<int64_t>(tl) * n + rg + j] =
                    epi[static_cast<int64_t>(tl) * kEpiStride + rl + j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Large-M kernel (prefill, m > 64)
// ---------------------------------------------------------------------------

template <bool W8>
__global__ __launch_bounds__(kBigThreads) void gemm_big_kernel(
    const uint8_t* __restrict__ weight_codes,
    const float2* __restrict__ params,
    const int8_t* __restrict__ act_codes,
    const int32_t* __restrict__ group_sums,
    const float* __restrict__ token_scales, const __half* __restrict__ bias,
    __half* __restrict__ out, int m, int n, int kpad, int npad, int groups,
    int group_size) {
    extern __shared__ __align__(16) __half epi[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int row_warp = warp >> 2;  // 0..3 -> 64 rows
    const int tok_warp = warp & 3;   // 0..3 -> 128 tokens
    // Token tiles vary fastest inside a row tile so the 64-row weight
    // fragment stays hot in L2 across all token tiles of the prefill batch.
    const int row0 = blockIdx.y * kRowBlock;
    const int token0 = blockIdx.x * kTokenBlock;
    const int code_mpad = (m + 63) & ~63;
    const int max_tile64 = (code_mpad >> 6) - 1;
    int tile64 = (token0 >> 6) + (tok_warp >> 1);
    if (tile64 > max_tile64) tile64 = max_tile64;
    const int64_t act_tile_base =
        static_cast<int64_t>(tile64) * 4096 + (tok_warp & 1) * 2048;
    gemm_body<W8, 4>(weight_codes, params, act_codes, group_sums, token_scales,
                     bias, out, m, n, kpad, npad, groups, group_size, row0,
                     token0, row_warp, tok_warp, token0 + tok_warp * 32,
                     act_tile_base);
    __syncthreads();
    const int kRowChunks = kRowBlock / 8;
    const bool aligned16 = ((n & 7) == 0);
    const int total_vec = kTokenBlock * kRowChunks;
    for (int v = tid; v < total_vec; v += kBigThreads) {
        const int tl = v / kRowChunks;
        const int rc = v % kRowChunks;
        const int tg = token0 + tl;
        if (tg >= m) continue;
        const int rl = rc * 8;
        const int rg = row0 + rl;
        if (rg >= n) continue;
        if (aligned16 && rg + 8 <= n) {
            const uint4 vdata = *reinterpret_cast<const uint4*>(
                epi + static_cast<int64_t>(tl) * kEpiStride + rl);
            *reinterpret_cast<uint4*>(out + static_cast<int64_t>(tg) * n + rg) =
                vdata;
        } else {
            const int lim = (rg + 8 <= n) ? 8 : (n - rg);
            for (int j = 0; j < lim; ++j) {
                out[static_cast<int64_t>(tg) * n + rg + j] =
                    epi[static_cast<int64_t>(tl) * kEpiStride + rl + j];
            }
        }
    }
}

template <bool W8, int MSTEPS>
int launch_small(const uint8_t* weight_codes, const float2* params,
                 const int8_t* act_codes, const int32_t* group_sums,
                 const float* token_scales, const __half* bias, __half* out,
                 int m, int n, int kpad, int npad, int groups, int group_size,
                 cudaStream_t stream) {
    const int grid = npad / kRowBlock;
    const size_t smem = static_cast<size_t>(MSTEPS * 8) * kEpiStride *
                        sizeof(__half);
    gemm_small_kernel<W8, MSTEPS><<<grid, kSmallThreads, smem, stream>>>(
        weight_codes, params, act_codes, group_sums, token_scales, bias, out,
        m, n, kpad, npad, groups, group_size);
    return static_cast<int>(cudaGetLastError());
}

template <bool W8>
int launch_big(const uint8_t* weight_codes, const float2* params,
               const int8_t* act_codes, const int32_t* group_sums,
               const float* token_scales, const __half* bias, __half* out,
               int m, int n, int kpad, int npad, int groups, int group_size,
               cudaStream_t stream) {
    const dim3 grid((m + kTokenBlock - 1) / kTokenBlock, npad / kRowBlock);
    const size_t smem = static_cast<size_t>(kTokenBlock) * kEpiStride *
                        sizeof(__half);
    gemm_big_kernel<W8><<<grid, kBigThreads, smem, stream>>>(
        weight_codes, params, act_codes, group_sums, token_scales, bias, out,
        m, n, kpad, npad, groups, group_size);
    return static_cast<int>(cudaGetLastError());
}


// ---------------------------------------------------------------------------
// W8 per-channel per-warp-tile direct-load kernel.
// Each warp owns NN row tiles (16 rows each) x NT token tiles (64 tokens,
// MSTEP=8 per tile).  Every weight fragment and every activation fragment is
// loaded exactly once per CTA for the whole tile (zero cross-warp load
// duplication); larger tiles increase MMA instructions per loaded byte.
// ---------------------------------------------------------------------------
#ifndef W8_B
#define W8_B 256
#endif

template <int NN_, int NT_, int B_, int ALU_>
__device__ __forceinline__ void gemm_w8pc_perwarp_impl(
    const uint8_t* __restrict__ weight_codes,
    const float2* __restrict__ params,
    const int8_t* __restrict__ act_codes,
    const int32_t* __restrict__ group_sums,
    const float* __restrict__ token_scales, const __half* __restrict__ bias,
    __half* __restrict__ out, int m, int n, int kpad, int npad,
    int swap_axes) {
    constexpr int NN = NN_;
    constexpr int NT = NT_;
    constexpr int MSTEP = 8;
    constexpr int BM = 64 * NT * WG_T;
    constexpr int kBN = 16 * NN;
    // Per-warp private epilogue: each warp writes its own kBN columns with a
    // kBN+8 half row stride, __syncwarp, then copies its columns out; no CTA
    // barrier and the dynamic shared allocation is computed in kSmem below.
    constexpr int kRowWarpBlock = WG_R * NN;  // row tiles per CTA
    constexpr int kRowBlockC = kRowWarpBlock * 16;
    extern __shared__ __align__(16) __half epi[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int warp_r = warp / WG_T;
    const int warp_t = warp % WG_T;
    const int lane = tid & 31;
    const int row_tiles = npad >> 4;
    const int row_block = swap_axes ? blockIdx.x : blockIdx.y;
    const int tok_block = swap_axes ? blockIdx.y : blockIdx.x;
    int row_tile_base = row_block * kRowWarpBlock + warp_r * NN;
    if (row_tile_base >= row_tiles) row_tile_base = 0;  // tail CTA guard
    const int row0 = row_block * kRowBlockC;
    const int cta_token0 = tok_block * BM;
    const int token0 = cta_token0 + warp_t * (NT * 64);
    const int total_chunks = kpad >> 6;
    const int code_mpad = (m + 63) & ~63;
    const int64_t chunk_stride = static_cast<int64_t>(code_mpad) * 64;
    const int g = lane >> 2;
    const int t = lane & 3;
    // Whole 64-token tiles only; the last partial 64-token tile is clamped to
    // token 0 and its epilogue rows are dropped by tg >= m.
    const int max_tile64 = (code_mpad >> 6) - 1;

    int acc[NT][MSTEP][NN][4];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti)
#pragma unroll
        for (int mi = 0; mi < MSTEP; ++mi)
#pragma unroll
            for (int ni = 0; ni < NN; ++ni)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[ti][mi][ni][j] = 0;

    int act_off[NT];
    bool act_valid[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        int tile64 = (token0 >> 6) + ti;
        if (tile64 > max_tile64) tile64 = max_tile64;
        act_off[ti] = tile64 * 4096 + lane * 16;
        act_valid[ti] = ((token0 >> 6) + ti) <= max_tile64;
    }

    for (int c = 0; c < total_chunks; ++c) {
        const int rt_c0 = (row_tile_base < row_tiles) ? row_tile_base : 0;
        const int rt_c1 = (row_tile_base + 1 < row_tiles) ? row_tile_base + 1 : 0;
        const uint8_t* wp =
            weight_codes +
            (static_cast<int64_t>(c) * row_tiles + rt_c0) * 1024 +
            static_cast<int64_t>(lane) * 16;
        const uint8_t* wp1 =
            weight_codes +
            (static_cast<int64_t>(c) * row_tiles + rt_c1) * 1024 +
            static_cast<int64_t>(lane) * 16;
        const int8_t* act_base = act_codes + static_cast<int64_t>(c) * chunk_stride;
        // Loads are staged per token tile (NT*MSTEP activation + NN*2 weight
        // LDG.128) so the register footprint stays bounded.
        uint4 wlo[NN], whi[NN];
        uint4 bv[MSTEP];
#pragma unroll
        for (int ni = 0; ni < NN; ++ni) {
            const uint8_t* wpi = (ni == 0) ? wp : wp1;
            wlo[ni] = load_uint4(wpi);
            whi[ni] = load_uint4(wpi + 512);
        }
#pragma unroll
        for (int ti = 0; ti < NT; ++ti) {
#pragma unroll
            for (int mi = 0; mi < MSTEP; ++mi) {
                // Tail token tiles of the last BM block have no quantized
                // activation rows; those output rows are discarded by
                // tg >= m, so keep their MMA operands finite instead of
                // reading clamped token-0 bytes.
                bv[mi] = act_valid[ti]
                             ? load_uint4(act_base + act_off[ti] + mi * 512)
                             : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int ni = 0; ni < NN; ++ni) {
#pragma unroll
                for (int mi = 0; mi < MSTEP; ++mi) {
                    mma_s8_nv(acc[ti][mi][ni][0], acc[ti][mi][ni][1],
                              acc[ti][mi][ni][2], acc[ti][mi][ni][3],
                              wlo[ni].x, wlo[ni].y, wlo[ni].z, wlo[ni].w,
                              bv[mi].x, bv[mi].y);
                }
            }
#pragma unroll
            for (int ni = 0; ni < NN; ++ni) {
#pragma unroll
                for (int mi = 0; mi < MSTEP; ++mi) {
                    mma_s8_nv(acc[ti][mi][ni][0], acc[ti][mi][ni][1],
                              acc[ti][mi][ni][2], acc[ti][mi][ni][3],
                              whi[ni].x, whi[ni].y, whi[ni].z, whi[ni].w,
                              bv[mi].z, bv[mi].w);
                }
            }
        }
    }


    float2 p0[NN], p1[NN];
    float bias0[NN], bias1[NN];
    int local_l0[NN];
#pragma unroll
    for (int ni = 0; ni < NN; ++ni) {
        int row_base = (row_tile_base + ni) * 16;
        if (row_base >= npad) row_base = 0;  // tail-warp tile: output discarded
        const int row_l0 = row_base + g;
        const int row_l1 = row_l0 + 8;
        p0[ni] = params[row_l0];
        p1[ni] = params[row_l1];
        bias0[ni] = load_bias_or_zero(bias, row_l0, n);
        bias1[ni] = load_bias_or_zero(bias, row_l1, n);
        local_l0[ni] = ni * 16 + g;  // relative to this warp's kBN column slice
    }
    float ts0[NT], ts1[NT];
    int2 sp[NT];
#pragma unroll
    for (int ti = 0; ti < NT; ++ti) {
        ts0[ti] = 0.0f;
        ts1[ti] = 0.0f;
        sp[ti] = make_int2(0, 0);
        if (lane < MSTEP * 4) {
            const int t0 = token0 + ti * 64 + 2 * lane;
            if (t0 + 1 < m) {
                const float2 v = *reinterpret_cast<const float2*>(token_scales + t0);
                ts0[ti] = v.x;
                ts1[ti] = v.y;
                sp[ti] = *reinterpret_cast<const int2*>(group_sums + t0);
            } else if (t0 < m) {
                ts0[ti] = token_scales[t0];
                sp[ti].x = group_sums[t0];
            }
        }
    }
    // Per-warp private epilogue with 16-token segments: each warp stages
    // 16 token rows x (kBN+8) columns in its own shared slice (8 warps x 16 x
    // 40 x 2B = 10,240 B/CTA), __syncwarp, then coalesced uint4 copy-out;
    // __syncwarp before the next segment reuses the slice.  No CTA barrier.
    constexpr int kSegTokens = 16;
    constexpr int kSegs = (NT * 64) / kSegTokens;  // segments per warp
    constexpr int kSegStride = kBN + 8;
    constexpr int kSegChunks = kBN / 8;
    constexpr int kSegVecs = kSegTokens * kSegChunks;
    const bool aligned16 = ((n & 7) == 0);
#pragma unroll
    for (int seg = 0; seg < kSegs; ++seg) {
#pragma unroll
        for (int mi2 = 0; mi2 < 2; ++mi2) {
            const int mi = seg * 2 + mi2;  // 2 m-steps = 16 tokens
            const int ti = mi / 4;         // token tile (NT=1 -> 0)
            const int step = mi % 4;       // 0..3 within tile (8 tokens each)
            const int src = (ti * 4 + step) * 4 + t;  // NOTE: shfl src uses mi*4+t with MSTEP=8
            (void)src;
            const int src2 = mi * 4 + t;
            const float f0 = __shfl_sync(0xffffffffu, static_cast<float>(sp[ti].x), src2);
            const float f1 = __shfl_sync(0xffffffffu, static_cast<float>(sp[ti].y), src2);
            const float sc0 = __shfl_sync(0xffffffffu, ts0[ti], src2);
            const float sc1 = __shfl_sync(0xffffffffu, ts1[ti], src2);
            const int tl0 = mi2 * 8 + 2 * t;  // row within segment (0..15)
            const int64_t e0 = static_cast<int64_t>(tl0) * kSegStride;
            const int64_t e1 = e0 + kSegStride;
            const int64_t wbase = static_cast<int64_t>(warp) * kSegTokens * kSegStride;
#pragma unroll
            for (int ni = 0; ni < NN; ++ni) {
                const float r00 = fmaf(p0[ni].x, fmaf(p0[ni].y, f0, static_cast<float>(acc[ti][mi][ni][0])), 0.0f);
                const float r01 = fmaf(p0[ni].x, fmaf(p0[ni].y, f1, static_cast<float>(acc[ti][mi][ni][1])), 0.0f);
                const float r10 = fmaf(p1[ni].x, fmaf(p1[ni].y, f0, static_cast<float>(acc[ti][mi][ni][2])), 0.0f);
                const float r11 = fmaf(p1[ni].x, fmaf(p1[ni].y, f1, static_cast<float>(acc[ti][mi][ni][3])), 0.0f);
                epi[wbase + e0 + local_l0[ni]] = __float2half_rn(r00 * sc0 + bias0[ni]);
                epi[wbase + e1 + local_l0[ni]] = __float2half_rn(r01 * sc1 + bias0[ni]);
                epi[wbase + e0 + local_l0[ni] + 8] = __float2half_rn(r10 * sc0 + bias1[ni]);
                epi[wbase + e1 + local_l0[ni] + 8] = __float2half_rn(r11 * sc1 + bias1[ni]);
            }
        }
        __syncwarp();
        for (int v = lane; v < kSegVecs; v += 32) {
            const int tl = v / kSegChunks;      // 0..15
            const int rc = v % kSegChunks;      // column chunk 0..kBN/8-1
            const int tg = token0 + seg * kSegTokens + tl;
            if (tg >= m) continue;
            const int rl = rc * 8;
            const int rg = row0 + warp_r * kBN + rl;
            if (rg >= n) continue;
            const __half* sp_ = epi + static_cast<int64_t>(warp) * kSegTokens * kSegStride +
                                static_cast<int64_t>(tl) * kSegStride + rl;
            if (aligned16 && rg + 8 <= n) {
                *reinterpret_cast<uint4*>(out + static_cast<int64_t>(tg) * n + rg) =
                    *reinterpret_cast<const uint4*>(sp_);
            } else {
                const int lim = (rg + 8 <= n) ? 8 : (n - rg);
                for (int j = 0; j < lim; ++j)
                    out[static_cast<int64_t>(tg) * n + rg + j] = sp_[j];
            }
        }
        __syncwarp();
    }
}

template <int NN_, int NT_, int B_>
__global__ __launch_bounds__(B_, 2) void gemm_big_w8pc_perwarp_kernel(
    const uint8_t* __restrict__ weight_codes,
    const float2* __restrict__ params,
    const int8_t* __restrict__ act_codes,
    const int32_t* __restrict__ group_sums,
    const float* __restrict__ token_scales, const __half* __restrict__ bias,
    __half* __restrict__ out, int m, int n, int kpad, int npad,
    int swap_axes) {
    gemm_w8pc_perwarp_impl<NN_, NT_, B_, 0>(weight_codes, params, act_codes,
        group_sums, token_scales, bias, out, m, n, kpad, npad, swap_axes);
}

template <int NN_, int NT_, int B_>
int launch_big_w8pc_perwarp(const uint8_t* weight_codes,
                            const float2* params, const int8_t* act_codes,
                            const int32_t* group_sums,
                            const float* token_scales, const __half* bias,
                            __half* out, int m, int n, int kpad, int npad,
                            cudaStream_t stream) {
    constexpr int BM = 64 * NT_ * WG_T;
    constexpr int kBN = 16 * NN_;
    constexpr int kWarps = B_ / 32;
    constexpr int kSmem = kWarps * 16 * (16 * NN_ + 8) * sizeof(__half);
    const int swap_axes = (m > 512) ? 1 : 0;
    const int token_tiles = (m + BM - 1) / BM;
    const int row_blocks = (npad + WG_R * kBN - 1) / (WG_R * kBN);
    const dim3 grid(swap_axes ? row_blocks : token_tiles,
                    swap_axes ? token_tiles : row_blocks);
    constexpr int kMaxDynSmem = 65536 - 1024;
    if constexpr (kSmem > kMaxDynSmem) {
        return static_cast<int>(cudaErrorInvalidValue);  // tile needs >64KB shared
    } else {
        if constexpr (kSmem > 48 * 1024) {
            cudaError_t err = cudaFuncSetAttribute(
                gemm_big_w8pc_perwarp_kernel<NN_, NT_, B_>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
            if (err != cudaSuccess) return static_cast<int>(err);
        }
        gemm_big_w8pc_perwarp_kernel<NN_, NT_, B_><<<grid, B_, kSmem, stream>>>(
            weight_codes, params, act_codes, group_sums, token_scales, bias, out,
            m, n, kpad, npad, swap_axes);
        return static_cast<int>(cudaGetLastError());
    }
}

int launch_big_w8pc_priv_dispatch(const uint8_t* weight_codes,
                           const float2* params, const int8_t* act_codes,
                           const int32_t* group_sums,
                           const float* token_scales, const __half* bias,
                           __half* out, int m, int n, int kpad, int npad,
                           cudaStream_t stream) {
    return launch_big_w8pc_perwarp<2, 1, 256>(
        weight_codes, params, act_codes, group_sums, token_scales, bias, out,
        m, n, kpad, npad, stream);
}

}  // namespace

int padded_k(int k) { return (k + 63) & ~63; }
int padded_n(int n) { return (n + 63) & ~63; }

int repack_w4(const uint8_t* weight_packed, const float* scales,
              const float* offsets, uint8_t* out_codes, float* out_params,
              int n, int npad, int k, int kpad, int groups, int group_size,
              cudaStream_t stream) {
    if (n < 0 || k <= 0 || npad != padded_n(n) || kpad != padded_k(k) ||
        npad < 16 || (npad & 15) != 0 || (kpad & 63) != 0 || groups < 1 ||
        (group_size != 0 &&
         (group_size < 32 || (group_size & 31) != 0))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (group_size == 0 && groups != 1) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int row_tiles = npad >> 4;
    const int64_t total_bytes =
        static_cast<int64_t>(kpad >> 6) * row_tiles * 512;
    const int packed_stride = (k + 1) >> 1;
    if (total_bytes > 0) {
        const int threads = 256;
        int64_t blocks = (total_bytes + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;
        repack_w4_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
            weight_packed, out_codes, total_bytes, 0, n, npad, k,
            packed_stride, row_tiles);
        CHECK_CUDA(cudaGetLastError());
    }
    const int64_t param_total = static_cast<int64_t>(groups) * npad;
    if (param_total > 0) {
        const int threads = 256;
        int64_t blocks = (param_total + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;
        repack_params_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
            scales, offsets, out_params, n, npad, groups);
        CHECK_CUDA(cudaGetLastError());
    }
    return 0;
}

int repack_w8(const int8_t* weight, const float* scales, const float* offsets,
              uint8_t* out_codes, float* out_params, int n, int npad, int k,
              int kpad, int groups, int group_size, cudaStream_t stream) {
    if (n < 0 || k <= 0 || npad != padded_n(n) || kpad != padded_k(k) ||
        npad < 16 || (npad & 15) != 0 || (kpad & 63) != 0 || groups < 1 ||
        (group_size != 0 &&
         (group_size < 32 || (group_size & 31) != 0))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (group_size == 0 && groups != 1) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int row_tiles = npad >> 4;
    const int64_t total_bytes =
        static_cast<int64_t>(kpad >> 6) * row_tiles * 1024;
    if (total_bytes > 0) {
        const int threads = 256;
        int64_t blocks = (total_bytes + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;
        repack_w8_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
            weight, out_codes, total_bytes, n, npad, k, kpad, row_tiles);
        CHECK_CUDA(cudaGetLastError());
    }
    const int64_t param_total = static_cast<int64_t>(groups) * npad;
    if (param_total > 0) {
        const int threads = 256;
        int64_t blocks = (param_total + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;
        repack_params_kernel<<<static_cast<int>(blocks), threads, 0, stream>>>(
            scales, offsets, out_params, n, npad, groups);
        CHECK_CUDA(cudaGetLastError());
    }
    return 0;
}

int quantize_activations(const __half* x, int8_t* codes, int32_t* sums,
                         float* scales, int m, int k, int kpad, int groups,
                         int group_size, int round_scale_fp16,
                         cudaStream_t stream) {
    if (m < 0 || k <= 0 || kpad != padded_k(k) || groups < 1 ||
        groups > kMaxQuantGroups ||
        (group_size != 0 &&
         (group_size < 32 || (group_size & 31) != 0))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (group_size == 0 && groups != 1) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m == 0) return 0;
    const int total_chunks = kpad >> 6;
    int threads;
    if (m <= 64) {
        threads = total_chunks * 32;
        if (threads < 128) threads = 128;
        if (threads > 1024) threads = 1024;
    } else {
        threads = 512;
    }
    const size_t smem = static_cast<size_t>(groups) * sizeof(int);
    if (group_size == 0) {
        if (round_scale_fp16) {
            quantize_kernel<true, true><<<m, threads, smem, stream>>>(
                x, codes, sums, scales, m, k, kpad, groups, group_size,
                round_scale_fp16);
        } else {
            quantize_kernel<true, false><<<m, threads, smem, stream>>>(
                x, codes, sums, scales, m, k, kpad, groups, group_size,
                round_scale_fp16);
        }
    } else {
        if (round_scale_fp16) {
            quantize_kernel<false, true><<<m, threads, smem, stream>>>(
                x, codes, sums, scales, m, k, kpad, groups, group_size,
                round_scale_fp16);
        } else {
            quantize_kernel<false, false><<<m, threads, smem, stream>>>(
                x, codes, sums, scales, m, k, kpad, groups, group_size,
                round_scale_fp16);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int gemm(const uint8_t* weight_codes, const float* params,
         const int8_t* act_codes, const int32_t* group_sums,
         const float* token_scales, const __half* bias, __half* out, int m,
         int n, int kpad, int npad, int groups, int group_size, int is_w8,
         cudaStream_t stream) {
    if (m < 0 || n < 0 || kpad <= 0 || (kpad & 63) != 0 || groups < 1 ||
        (npad & 63) != 0 || npad < n ||
        (group_size != 0 &&
         (group_size < 32 || (group_size & 31) != 0))) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (group_size == 0 && groups != 1) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m == 0 || n == 0) return 0;
    const float2* fparams = reinterpret_cast<const float2*>(params);
    int rc;
    if (m <= 8) {
        if (is_w8) {
            rc = launch_small<true, 1>(weight_codes, fparams, act_codes,
                                       group_sums, token_scales, bias, out, m,
                                       n, kpad, npad, groups, group_size,
                                       stream);
        } else {
            rc = launch_small<false, 1>(weight_codes, fparams, act_codes,
                                        group_sums, token_scales, bias, out, m,
                                        n, kpad, npad, groups, group_size,
                                        stream);
        }
    } else if (m <= 16) {
        if (is_w8) {
            rc = launch_small<true, 2>(weight_codes, fparams, act_codes,
                                       group_sums, token_scales, bias, out, m,
                                       n, kpad, npad, groups, group_size,
                                       stream);
        } else {
            rc = launch_small<false, 2>(weight_codes, fparams, act_codes,
                                        group_sums, token_scales, bias, out, m,
                                        n, kpad, npad, groups, group_size,
                                        stream);
        }
    } else if (m <= 32) {
        if (is_w8) {
            rc = launch_small<true, 4>(weight_codes, fparams, act_codes,
                                       group_sums, token_scales, bias, out, m,
                                       n, kpad, npad, groups, group_size,
                                       stream);
        } else {
            rc = launch_small<false, 4>(weight_codes, fparams, act_codes,
                                        group_sums, token_scales, bias, out, m,
                                        n, kpad, npad, groups, group_size,
                                        stream);
        }
    } else if (m <= 64) {
        if (is_w8) {
            rc = launch_small<true, 8>(weight_codes, fparams, act_codes,
                                       group_sums, token_scales, bias, out, m,
                                       n, kpad, npad, groups, group_size,
                                       stream);
        } else {
            rc = launch_small<false, 8>(weight_codes, fparams, act_codes,
                                        group_sums, token_scales, bias, out, m,
                                        n, kpad, npad, groups, group_size,
                                        stream);
        }
    } else {
        const int row_tiles = npad / kRowBlock;
        const int token_tiles = (m + 255) / 256;
        // The per-warp 4x2 tile kernel (CTA 128x128) covers all eligible W8
        // per-channel shapes: wide-N shapes always have >=56 row tiles, and
        // narrow Muse shapes (qkv/gate) only win at M>=512 or on TP2 M=256
        // once the grid has enough CTAs (>=32) to fill the 56-SM T10.
        const bool perwarp_ok = is_w8 && group_size == 0 && m >= 256 &&
                                row_tiles >= 16 &&
                                token_tiles * row_tiles >= 32;
        if (perwarp_ok) {
            rc = launch_big_w8pc_priv_dispatch(
                weight_codes, fparams, act_codes, group_sums, token_scales,
                bias, out, m, n, kpad, npad, stream);
        } else if (is_w8) {
            rc = launch_big<true>(weight_codes, fparams, act_codes, group_sums,
                                  token_scales, bias, out, m, n, kpad, npad,
                                  groups, group_size, stream);
        } else {
            rc = launch_big<false>(weight_codes, fparams, act_codes,
                                   group_sums, token_scales, bias, out, m, n,
                                   kpad, npad, groups, group_size, stream);
        }
    }
    return rc;
}

}  // namespace sm75_wint8

extern "C" {

int sm75_wint8_padded_k(int k) { return sm75_wint8::padded_k(k); }
int sm75_wint8_padded_n(int n) { return sm75_wint8::padded_n(n); }

int sm75_wint8_repack_w4(const void* weight_packed, const void* scales,
                         const void* offsets, void* out_codes,
                         void* out_params, int n, int npad, int k, int kpad,
                         int groups, int group_size, void* stream) {
    return sm75_wint8::repack_w4(
        static_cast<const uint8_t*>(weight_packed),
        static_cast<const float*>(scales),
        static_cast<const float*>(offsets),
        static_cast<uint8_t*>(out_codes), static_cast<float*>(out_params), n,
        npad, k, kpad, groups, group_size,
        reinterpret_cast<cudaStream_t>(stream));
}

int sm75_wint8_repack_w8(const void* weight, const void* scales,
                         const void* offsets, void* out_codes,
                         void* out_params, int n, int npad, int k, int kpad,
                         int groups, int group_size, void* stream) {
    return sm75_wint8::repack_w8(
        static_cast<const int8_t*>(weight), static_cast<const float*>(scales),
        static_cast<const float*>(offsets),
        static_cast<uint8_t*>(out_codes), static_cast<float*>(out_params), n,
        npad, k, kpad, groups, group_size,
        reinterpret_cast<cudaStream_t>(stream));
}

int sm75_wint8_quantize(const void* x, void* codes, void* sums, void* scales,
                        int m, int k, int kpad, int groups, int group_size,
                        int round_scale_fp16, void* stream) {
    return sm75_wint8::quantize_activations(
        static_cast<const __half*>(x), static_cast<int8_t*>(codes),
        static_cast<int32_t*>(sums), static_cast<float*>(scales), m, k, kpad,
        groups, group_size, round_scale_fp16,
        reinterpret_cast<cudaStream_t>(stream));
}

int sm75_wint8_gemm(const void* weight_codes, const void* params,
                    const void* act_codes, const void* group_sums,
                    const void* token_scales, const void* bias, void* out,
                    int m, int n, int kpad, int npad, int groups,
                    int group_size, int is_w8, void* stream) {
    return sm75_wint8::gemm(
        static_cast<const uint8_t*>(weight_codes),
        static_cast<const float*>(params),
        static_cast<const int8_t*>(act_codes),
        static_cast<const int32_t*>(group_sums),
        static_cast<const float*>(token_scales),
        static_cast<const __half*>(bias), static_cast<__half*>(out), m, n,
        kpad, npad, groups, group_size, is_w8,
        reinterpret_cast<cudaStream_t>(stream));
}

}  // extern "C"
