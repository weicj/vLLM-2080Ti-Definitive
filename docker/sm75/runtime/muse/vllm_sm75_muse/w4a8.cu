#include "w4a8_kernel.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#ifndef W4A8_MODE
#define W4A8_MODE 0
#endif
#ifndef W4A8_MINBLOCKS
#define W4A8_MINBLOCKS 1
#endif
#ifndef W4A8_TOKEN_GROUP
#define W4A8_TOKEN_GROUP 4
#endif
#ifndef W4A8_ACT_DEPTH
#define W4A8_ACT_DEPTH 2
#endif
#ifndef W4A8_PAIR_CHUNK
#define W4A8_PAIR_CHUNK 0
#endif
#ifndef W4A8_PARAM_Q
#define W4A8_PARAM_Q 0
#endif
#ifndef W4A8_SUMS_Q
#define W4A8_SUMS_Q 3
#endif
constexpr int kTokenGroup = W4A8_TOKEN_GROUP;
// Upper bound for peer-flag polling.  -1 (default) preserves the legacy
// unbounded wait; a non-negative value aborts once exceeded instead of
// hanging the GPU forever on a lost peer.
constexpr long long kPeerFlagTimeoutNs = -1;
// bit 0: skip global loads, bit 1: skip compute, bit 2: skip group epi,
// bit 3: skip final global store
#define W4A8_NOLOAD ((W4A8_MODE & 1) != 0)
#define W4A8_NOCOMPUTE ((W4A8_MODE & 2) != 0)
#define W4A8_NOEPI ((W4A8_MODE & 4) != 0)
#define W4A8_NOSTORE ((W4A8_MODE & 8) != 0)

namespace muse_w4a8 {
namespace {

__device__ __forceinline__ void mma_s8_k16_nv(int& c0, int& c1, unsigned a,
                                              unsigned b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1)
        : "r"(a), "r"(b));
}

bool fp_fused_peer_allowed() {
    const char* v = std::getenv("VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED");
    if (v == nullptr) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "YES") == 0;
}

constexpr int kMSteps = 8; // per warp token block is 64
constexpr int kWsComputeWarps = 12;
constexpr int kWsProducerWarps = 4;
constexpr int kWsThreads = (kWsComputeWarps + kWsProducerWarps) * 32;

#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        cudaError_t err__ = (expr);                                          \
        if (err__ != cudaSuccess) {                                          \
            std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__,         \
                         __LINE__, #expr, cudaGetErrorString(err__));        \
            return static_cast<int>(err__);                                  \
        }                                                                    \
    } while (0)

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1,
                                            unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

#ifndef W4A8_CPASYNC
#define W4A8_CPASYNC 0
#endif
#ifndef W4A8_P2
#define W4A8_P2 1
#endif
#ifndef W4A8_WLOAD_HINT
#define W4A8_WLOAD_HINT 4
#endif
#ifndef W4A8_ALOAD_HINT
#define W4A8_ALOAD_HINT 0
#endif
__device__ __forceinline__ uint4 load_uint4_stream(const void* ptr) {
#if W4A8_WLOAD_HINT == 4
    return *reinterpret_cast<const uint4*>(ptr);
#else
    uint4 v;
#if W4A8_WLOAD_HINT == 0
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
#elif W4A8_WLOAD_HINT == 1
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
#elif W4A8_WLOAD_HINT == 2
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
#else
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n"
#endif
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#endif
}
__device__ __forceinline__ uint4 load_act_uint4(const void* ptr) {
    uint4 v;
#if W4A8_ALOAD_HINT == 0
    return *reinterpret_cast<const uint4*>(ptr);
#elif W4A8_ALOAD_HINT == 1
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#elif W4A8_ALOAD_HINT == 2
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#else
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
#if W4A8_PF_L1
    asm volatile("prefetch.global.L1 [%0];\n" ::"l"(ptr));
#else
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(ptr));
#endif
}

__device__ __forceinline__ void cp_async_16(void* smem_dst,
                                            const void* gmem_src) {
    const unsigned saddr = smem_addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :
                 : "r"(saddr), "l"(gmem_src));
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" : :);
}
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N));
}

__device__ __forceinline__ void mma_s8_k16(int& c0, int& c1, unsigned a,
                                           unsigned b) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1)
        : "r"(a), "r"(b));
}

// Four SM75 m8n8k16 instructions form one logical m16n8k32 tile.
// a0/a2: rows 0..7 low/high nibbles; a1/a3: rows 8..15 low/high nibbles.
// b0: even-K half, b1: odd-K half (matching the activation permutation).
__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3,
                                       unsigned a0, unsigned a1, unsigned a2,
                                       unsigned a3, unsigned b0, unsigned b1) {
    mma_s8_k16(c0, c1, a0, b0);
    mma_s8_k16(c0, c1, a2, b1);
    mma_s8_k16(c2, c3, a1, b0);
    mma_s8_k16(c2, c3, a3, b1);
}

__device__ __forceinline__ int quant_code(float v, float scale) {
    float ratio = rintf(v / scale);
    ratio = fminf(fmaxf(ratio, -127.0f), 127.0f);
    return static_cast<int>(ratio);
}

__device__ __forceinline__ float2 unpack_scale_offset(uint32_t bits) {
    __half lo = __ushort_as_half(static_cast<unsigned short>(bits & 0xffffu));
    __half hi = __ushort_as_half(static_cast<unsigned short>(bits >> 16));
    return make_float2(__half2float(lo), __half2float(hi));
}

constexpr int kQuantThreads = 256;

// One CTA per token.  Eight warps cooperate on the amax pass, then each warp
// quantizes whole 256-value groups into a small shared staging buffer and
// writes the permuted codes to global memory in coalesced 8-byte stores.
__global__ __launch_bounds__(kQuantThreads) void quantize_kernel(
    const __half* __restrict__ x, int8_t* __restrict__ codes,
    int32_t* __restrict__ sums, float* __restrict__ scales, int m, int k,
    int sum_stride, int code_mpad) {
    const int token = blockIdx.x;
    if (token >= m) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __half* row = x + static_cast<int64_t>(token) * k;

    float local_max = 0.0f;
    const int vecs = k >> 3;
    for (int v = tid; v < vecs; v += kQuantThreads) {
        uint4 raw = *reinterpret_cast<const uint4*>(row + v * 8);
        const __half* h = reinterpret_cast<const __half*>(&raw);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_max = fmaxf(local_max, fabsf(__half2float(h[i])));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max =
            fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float warp_max[8];
    __shared__ float s_scale;
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    float amax = warp_max[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, warp_max[i]);
    if (tid == 0) {
        float raw_scale =
            fmaxf(amax / 127.0f, 5.9604644775390625e-8f);  // 2^-24
        float scale = __half2float(__float2half_rn(raw_scale));
        s_scale = scale;
        scales[token] = scale;
    }
    __syncthreads();
    const float scale = s_scale;

    __shared__ __align__(16) int8_t gbuf[8][256];
    const int groups = k >> 8;
    for (int g = warp; g < groups; g += 8) {
        uint4 raw =
            *reinterpret_cast<const uint4*>(row + g * 256 + lane * 8);
        const __half* h = reinterpret_cast<const __half*>(&raw);
        int local_sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int code = quant_code(__half2float(h[j]), scale);
            local_sum += code;
            const int kl = lane * 8 + j;
            const int chunk = kl >> 6;
            const int rem = kl & 63;
            const int half = rem >> 5;
            const int r = rem & 31;
            const int pos =
                ((r & 1) << 4) | (((r >> 1) & 3) << 2) | (r >> 3);
            const int code_off = half * 32 + pos;
            const int tq = (code_off >> 2) & 3;
            const int reg = code_off >> 4;
            const int b = code_off & 3;
            gbuf[warp][chunk * 64 + tq * 16 + reg * 4 + b] =
                static_cast<int8_t>(code);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
        }
        if (lane == 0) {
            reinterpret_cast<float*>(sums)[static_cast<int64_t>(g) * sum_stride +
                                             token] =
                static_cast<float>(local_sum);
        }
        __syncwarp();
        if (lane < 16) {
            const int qchunk = lane >> 2;
            const int tq = lane & 3;
            const uint4 val = *reinterpret_cast<const uint4*>(
                &gbuf[warp][qchunk * 64 + tq * 16]);
            const int gchunk = g * 4 + qchunk;
            const int token_tile = token >> 6;
            const int tok64 = token & 63;
            const int mstep = tok64 >> 3;
            const int tok_in = tok64 & 7;
            const int64_t stride = static_cast<int64_t>(code_mpad) * 64;
            int8_t* dst = codes + static_cast<int64_t>(gchunk) * stride +
                          static_cast<int64_t>(token_tile) * 4096 +
                          mstep * 512 + (tok_in * 4 + tq) * 16;
            *reinterpret_cast<uint4*>(dst) = val;
        }
        __syncwarp();
    }
}

// Fused Muse RMSNorm + activation quantization for the 6656-wide hidden size.
// Mirrors norm.cu's gemma<false> arithmetic (FP16-rounded normalized values)
// and quantize_kernel's exact scale / code / group-sum recipe, while avoiding
// the intermediate FP16 tensor and its extra global round trip.
__device__ __forceinline__ float inv_rms_6656(const half2 (&x)[13], float eps) {
    __shared__ float partial[8];
    float v = 0.0f;
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        float2 f = __half22float2(x[j]);
        v += f.x * f.x + f.y * f.y;
    }
#pragma unroll
    for (int i = 16; i; i /= 2) v += __shfl_xor_sync(0xffffffffu, v, i);
    if ((threadIdx.x % 32) == 0) partial[threadIdx.x / 32] = v;
    __syncthreads();
    v = partial[threadIdx.x % 8];
#pragma unroll
    for (int i = 4; i; i /= 2) v += __shfl_xor_sync(0xffffffffu, v, i);
    return rsqrtf(v * (1.f / 6656.f) + eps);
}

__global__ __launch_bounds__(256) void norm_quantize_6656_kernel(
    const half2* __restrict__ x, const half2* __restrict__ w,
    int8_t* __restrict__ codes, int32_t* __restrict__ sums,
    float* __restrict__ scales, int m, int sum_stride, int code_mpad,
    float eps) {
    const int token = blockIdx.x;
    if (token >= m) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const half2* const xrow = x + static_cast<int64_t>(token) * 3328;
    half2 a[13];
#pragma unroll
    for (int j = 0; j < 13; ++j) a[j] = xrow[tid + j * 256];
    const float inv = inv_rms_6656(a, eps);
    half2 nv[13];
    float local_max = 0.0f;
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        float2 f = __half22float2(a[j]);
        float2 g = __half22float2(w[tid + j * 256]);
        const half2 tmp = __floats2half2_rn(f.x * inv * (1.f + g.x),
                                            f.y * inv * (1.f + g.y));
        nv[j] = tmp;
        float2 h = __half22float2(tmp);
        local_max = fmaxf(local_max, fmaxf(fabsf(h.x), fabsf(h.y)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max,
                          __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float warp_max[8];
    __shared__ float s_scale;
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    float amax = warp_max[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, warp_max[i]);
    if (tid == 0) {
        const float raw_scale =
            fmaxf(amax / 127.0f, 5.9604644775390625e-8f);
        const float scale = __half2float(__float2half_rn(raw_scale));
        s_scale = scale;
        scales[token] = scale;
    }
    __syncthreads();
    const float scale = s_scale;
    __shared__ __align__(16) int8_t s_codes[26 * 256];
    __shared__ int s_ws[8][13];
    int local_sum[13];
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        const float2 h = __half22float2(nv[j]);
        const int c0 = quant_code(h.x, scale);
        const int c1 = quant_code(h.y, scale);
        local_sum[j] = c0 + c1;
        const int half = (tid >= 128) ? 1 : 0;
        const int g = j * 2 + half;
        const int base = 2 * (tid & 127);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int code = (b == 0) ? c0 : c1;
            const int kl = base + b;
            const int chunk = kl >> 6;
            const int rem = kl & 63;
            const int hh = rem >> 5;
            const int r = rem & 31;
            const int pos =
                ((r & 1) << 4) | (((r >> 1) & 3) << 2) | (r >> 3);
            const int code_off = hh * 32 + pos;
            const int tq = (code_off >> 2) & 3;
            const int reg = code_off >> 4;
            const int bb = code_off & 3;
            s_codes[g * 256 + chunk * 64 + tq * 16 + reg * 4 + bb] =
                static_cast<int8_t>(code);
        }
    }
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        int s = local_sum[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
        }
        if (lane == 0) s_ws[warp][j] = s;
    }
    __syncthreads();
    if (tid < 26) {
        const int j = tid >> 1;
        const int half = tid & 1;
        int s = 0;
#pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
            s += s_ws[half * 4 + w4][j];
        }
        reinterpret_cast<float*>(sums)[static_cast<int64_t>(tid) * sum_stride +
                                       token] = static_cast<float>(s);
    }
    const int token_tile = token >> 6;
    const int tok64 = token & 63;
    const int mstep = tok64 >> 3;
    const int tok_in = tok64 & 7;
    const int64_t stride = static_cast<int64_t>(code_mpad) * 64;
    constexpr int kTotalVec = 26 * 16;
    for (int v = tid; v < kTotalVec; v += 256) {
        const int g = v >> 4;
        const int qchunk = (v >> 2) & 3;
        const int tq = v & 3;
        const uint4 val = *reinterpret_cast<const uint4*>(
            s_codes + g * 256 + qchunk * 64 + tq * 16);
        const int gchunk = g * 4 + qchunk;
        int8_t* const dst =
            codes + gchunk * stride + static_cast<int64_t>(token_tile) * 4096 +
            mstep * 512 + (tok_in * 4 + tq) * 16;
        *reinterpret_cast<uint4*>(dst) = val;
    }
}

__device__ __forceinline__ __half muse_silu_half(__half x) {
    const float xf = __half2float(x);
    return __float2half_rn(xf / (1.0f + expf(-xf)));
}

// Fused SwiGLU (silu(gate) * up) + activation quantization for the 9984-wide
// per-rank MLP intermediate used by Muse-Glimmer.
__global__ __launch_bounds__(256) void silu_quantize_9984_kernel(
    const __half* __restrict__ gate_up, int8_t* __restrict__ codes,
    int32_t* __restrict__ sums, float* __restrict__ scales, int m,
    int sum_stride, int code_mpad) {
    const int token = blockIdx.x;
    if (token >= m) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __half* const row =
        gate_up + static_cast<int64_t>(token) * 19968;
    const __half* const gptr = row;
    const __half* const uptr = row + 9984;
    __half vals[5][8];
    float local_max = 0.0f;
#pragma unroll
    for (int r = 0; r < 5; ++r) {
        const int g = warp + r * 8;
        if (g < 39) {
            const int elem = g * 256 + lane * 8;
            const uint4 gv = *reinterpret_cast<const uint4*>(gptr + elem);
            const uint4 uv = *reinterpret_cast<const uint4*>(uptr + elem);
            const __half* hg = reinterpret_cast<const __half*>(&gv);
            const __half* hu = reinterpret_cast<const __half*>(&uv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const __half v = __hmul(muse_silu_half(hg[j]), hu[j]);
                vals[r][j] = v;
                local_max =
                    fmaxf(local_max, fabsf(__half2float(v)));
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max,
                          __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float warp_max[8];
    __shared__ float s_scale;
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    float amax = warp_max[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, warp_max[i]);
    if (tid == 0) {
        const float raw_scale =
            fmaxf(amax / 127.0f, 5.9604644775390625e-8f);
        const float scale = __half2float(__float2half_rn(raw_scale));
        s_scale = scale;
        scales[token] = scale;
    }
    __syncthreads();
    const float scale = s_scale;
    __shared__ __align__(16) int8_t s_codes[39 * 256];
    __shared__ float s_sums[39];
    int lane_sum[5];
#pragma unroll
    for (int r = 0; r < 5; ++r) {
        const int g = warp + r * 8;
        lane_sum[r] = 0;
        if (g < 39) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int code = quant_code(__half2float(vals[r][j]), scale);
                lane_sum[r] += code;
                const int idx = lane * 8 + j;
                const int chunk = idx >> 6;
                const int rem = idx & 63;
                const int hh = rem >> 5;
                const int rr = rem & 31;
                const int pos =
                    ((rr & 1) << 4) | (((rr >> 1) & 3) << 2) | (rr >> 3);
                const int code_off = hh * 32 + pos;
                const int tq = (code_off >> 2) & 3;
                const int reg = code_off >> 4;
                const int bb = code_off & 3;
                s_codes[g * 256 + chunk * 64 + tq * 16 + reg * 4 + bb] =
                    static_cast<int8_t>(code);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 5; ++r) {
        const int g = warp + r * 8;
        if (g < 39) {
            int s = lane_sum[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }
            if (lane == 0) s_sums[g] = static_cast<float>(s);
        }
    }
    __syncthreads();
    if (tid < 39) {
        reinterpret_cast<float*>(sums)[static_cast<int64_t>(tid) * sum_stride +
                                       token] = s_sums[tid];
    }
    const int token_tile = token >> 6;
    const int tok64 = token & 63;
    const int mstep = tok64 >> 3;
    const int tok_in = tok64 & 7;
    const int64_t stride = static_cast<int64_t>(code_mpad) * 64;
    constexpr int kTotalVec = 39 * 16;
    for (int v = tid; v < kTotalVec; v += 256) {
        const int g = v >> 4;
        const int qchunk = (v >> 2) & 3;
        const int tqv = v & 3;
        const uint4 val = *reinterpret_cast<const uint4*>(
            s_codes + g * 256 + qchunk * 64 + tqv * 16);
        const int gchunk = g * 4 + qchunk;
        int8_t* const dst =
            codes + gchunk * stride + static_cast<int64_t>(token_tile) * 4096 +
            mstep * 512 + (tok_in * 4 + tqv) * 16;
        *reinterpret_cast<uint4*>(dst) = val;
    }
}

__global__ void repack_kernel(const uint8_t* __restrict__ packed,
                              const __half* __restrict__ in_scale,
                              const __half* __restrict__ in_offset,
                              uint8_t* __restrict__ out_codes,
                              uint32_t* __restrict__ out_params, int n,
                              int npad, int k) {
    const int groups = k >> 8;
    const int chunks = k >> 6;
    const int row_tiles = npad >> 4;
    const int64_t code_total =
        static_cast<int64_t>(chunks) * row_tiles * 32;
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = tid; idx < code_total; idx += stride) {
        const int lane = static_cast<int>(idx & 31);
        const int64_t tmp = idx >> 5;
        const int rt = static_cast<int>(tmp % row_tiles);
        const int cg = static_cast<int>(tmp / row_tiles);
        const int g = lane >> 2;
        const int t = lane & 3;
        const int grp = cg >> 2;
        const int q = cg & 3;
        uint8_t outb[16] = {0, 0, 0, 0, 0, 0, 0, 0,
                            0, 0, 0, 0, 0, 0, 0, 0};
        for (int r = 0; r < 2; ++r) {
            const int row = rt * 16 + g + r * 8;
            if (row < n) {
                const uint8_t* base = packed +
                                      static_cast<int64_t>(row) * (k >> 1) +
                                      grp * 128 + q * 32;
                for (int h = 0; h < 2; ++h) {
                    const int word = r + 2 * h;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        outb[4 * word + j] = base[h * 16 + 4 * j + t];
                    }
                }
            }
        }
        uint4 outv;
        std::memcpy(&outv, outb, 16);
        *reinterpret_cast<uint4*>(
            out_codes +
            (static_cast<int64_t>(cg) * row_tiles + rt) * 512 + lane * 16) =
            outv;
    }

    const int64_t param_total = static_cast<int64_t>(npad) * groups;
    for (int64_t idx = tid; idx < param_total; idx += stride) {
        const int g = static_cast<int>(idx / npad);
        const int row = static_cast<int>(idx % npad);
        uint32_t bits = 0;
        if (row < n) {
            __half2 pair = __halves2half2(
                in_scale[static_cast<int64_t>(row) * groups + g],
                in_offset[static_cast<int64_t>(row) * groups + g]);
            std::memcpy(&bits, &pair, sizeof(bits));
        }
        out_params[idx] = bits;
    }
}

__device__ __forceinline__ float inv_rms_6656_buf(const half2 (&x)[13],
                                                  float eps,
                                                  float* partial) {
    float v = 0.0f;
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        float2 f = __half22float2(x[j]);
        v += f.x * f.x + f.y * f.y;
    }
#pragma unroll
    for (int i = 16; i; i /= 2) v += __shfl_xor_sync(0xffffffffu, v, i);
    if ((threadIdx.x % 32) == 0) partial[threadIdx.x / 32] = v;
    __syncthreads();
    v = partial[threadIdx.x % 8];
#pragma unroll
    for (int i = 4; i; i /= 2) v += __shfl_xor_sync(0xffffffffu, v, i);
    return rsqrtf(v * (1.f / 6656.f) + eps);
}

// Polls a peer flag.  Note: enabling a real timeout also requires an
// outbound keep-alive / source-lifetime guarantee in the Python bridge, so
// kPeerFlagTimeoutNs stays -1 (unbounded) until a GPU parity run validates
// the watchdog; callers must not continue with a partially received buffer.
__device__ __forceinline__ void wait_peer_flag(const int* flag, int seq,
                                               long long timeout_ns) {
    if (flag != nullptr) {
        if (threadIdx.x == 0) {
            const int* fp = flag;
            unsigned long long start_ns = 0;
            if (timeout_ns >= 0) start_ns = clock64();
            for (;;) {
                int v;
                asm volatile("ld.global.cv.u32 %0, [%1];"
                             : "=r"(v)
                             : "l"(fp)
                             : "memory");
                if (v >= seq) break;
                if (timeout_ns >= 0 &&
                    clock64() - start_ns > (unsigned long long)timeout_ns) {
                    printf("w4a8 peer flag timeout: slot=%d seq=%d\n", seq & 63,
                           seq);
                    __trap();
                }
                __nanosleep(64);
            }
        }
        __syncthreads();
        __threadfence_system();
    }
}

// Fused TP all-reduce addition + post-attention Gemma norm + residual add +
// pre-feedforward Gemma norm + activation quantization (6656-wide).
__global__ __launch_bounds__(256) void norm_quant_post_attn_fused_kernel(
    const half2* __restrict__ x_local, const half2* __restrict__ x_peer,
    const half2* __restrict__ hidden, const half2* __restrict__ w_post,
    const half2* __restrict__ w_preff, const int* __restrict__ flag,
    int base_seq, int chunk_rows, half2* __restrict__ residual_out,
    int8_t* __restrict__ codes, int32_t* __restrict__ sums,
    float* __restrict__ scales, int m, int sum_stride, int code_mpad,
    float eps_post, float eps_preff, long long timeout_ns) {
    const int token = blockIdx.x;
    if (token >= m) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    {
        const int target = base_seq + token / chunk_rows;
        wait_peer_flag(flag + (target & 63), target, timeout_ns);
    }
    const int64_t row = static_cast<int64_t>(token) * 3328;
    half2 x[13];
    half2 r1[13];
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        const int idx = row + tid + j * 256;
        x[j] = __hadd2(x_local[idx], x_peer[idx]);
    }
    __shared__ float partial1[8];
    __shared__ float partial2[8];
    const float inv1 = inv_rms_6656_buf(x, eps_post, partial1);
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        const int idx = tid + j * 256;
        float2 f = __half22float2(x[j]);
        float2 g = __half22float2(w_post[idx]);
        half2 tmp = __floats2half2_rn(f.x * inv1 * (1.f + g.x),
                                       f.y * inv1 * (1.f + g.y));
        half2 rv = __hadd2(tmp, hidden[row + idx]);
        r1[j] = rv;
        residual_out[row + idx] = rv;
    }
    const float inv2 = inv_rms_6656_buf(r1, eps_preff, partial2);
    half2 nv[13];
    float local_max = 0.0f;
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        const int idx = tid + j * 256;
        float2 f = __half22float2(r1[j]);
        float2 g = __half22float2(w_preff[idx]);
        half2 tmp = __floats2half2_rn(f.x * inv2 * (1.f + g.x),
                                       f.y * inv2 * (1.f + g.y));
        nv[j] = tmp;
        float2 h = __half22float2(tmp);
        local_max = fmaxf(local_max, fmaxf(fabsf(h.x), fabsf(h.y)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max,
                          __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float warp_max[8];
    __shared__ float s_scale;
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    float amax = warp_max[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, warp_max[i]);
    if (tid == 0) {
        const float raw_scale =
            fmaxf(amax / 127.0f, 5.9604644775390625e-8f);
        const float scale = __half2float(__float2half_rn(raw_scale));
        s_scale = scale;
        scales[token] = scale;
    }
    __syncthreads();
    const float scale = s_scale;
    __shared__ __align__(16) int8_t s_codes[26 * 256];
    __shared__ int s_ws[8][13];
    int local_sum[13];
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        const float2 h = __half22float2(nv[j]);
        const int c0 = quant_code(h.x, scale);
        const int c1 = quant_code(h.y, scale);
        local_sum[j] = c0 + c1;
        const int half = (tid >= 128) ? 1 : 0;
        const int g = j * 2 + half;
        const int base = 2 * (tid & 127);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int code = (b == 0) ? c0 : c1;
            const int kl = base + b;
            const int chunk = kl >> 6;
            const int rem = kl & 63;
            const int hh = rem >> 5;
            const int r = rem & 31;
            const int pos =
                ((r & 1) << 4) | (((r >> 1) & 3) << 2) | (r >> 3);
            const int code_off = hh * 32 + pos;
            const int tq = (code_off >> 2) & 3;
            const int reg = code_off >> 4;
            const int bb = code_off & 3;
            s_codes[g * 256 + chunk * 64 + tq * 16 + reg * 4 + bb] =
                static_cast<int8_t>(code);
        }
    }
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        int s = local_sum[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xffffffffu, s, off);
        }
        if (lane == 0) s_ws[warp][j] = s;
    }
    __syncthreads();
    if (tid < 26) {
        const int j = tid >> 1;
        const int half = tid & 1;
        int s = 0;
#pragma unroll
        for (int w4 = 0; w4 < 4; ++w4) {
            s += s_ws[half * 4 + w4][j];
        }
        reinterpret_cast<float*>(sums)[static_cast<int64_t>(tid) * sum_stride +
                                       token] = static_cast<float>(s);
    }
    const int token_tile = token >> 6;
    const int tok64 = token & 63;
    const int mstep = tok64 >> 3;
    const int tok_in = tok64 & 7;
    const int64_t stride = static_cast<int64_t>(code_mpad) * 64;
    constexpr int kTotalVec = 26 * 16;
    for (int v = tid; v < kTotalVec; v += 256) {
        const int g = v >> 4;
        const int qchunk = (v >> 2) & 3;
        const int tq = v & 3;
        const uint4 val = *reinterpret_cast<const uint4*>(
            s_codes + g * 256 + qchunk * 64 + tq * 16);
        const int gchunk = g * 4 + qchunk;
        int8_t* const dst =
            codes + gchunk * stride + static_cast<int64_t>(token_tile) * 4096 +
            mstep * 512 + (tok_in * 4 + tq) * 16;
        *reinterpret_cast<uint4*>(dst) = val;
    }
}

// Fused TP all-reduce addition + post-feedforward Gemma norm + residual add.
__global__ __launch_bounds__(256) void norm_residual_fused_kernel(
    const half2* __restrict__ x_local, const half2* __restrict__ x_peer,
    const half2* __restrict__ residual, const half2* __restrict__ w,
    const int* __restrict__ flag, int base_seq, int chunk_rows,
    half2* __restrict__ y, int m, float eps) {
    const int token = blockIdx.x;
    if (token >= m) return;
    const int tid = threadIdx.x;
    {
        const int target = base_seq + token / chunk_rows;
        wait_peer_flag(flag + (target & 63), target, kPeerFlagTimeoutNs);
    }
    const int64_t row = static_cast<int64_t>(token) * 3328;
    half2 a[13];
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        const int idx = row + tid + j * 256;
        a[j] = __hadd2(x_local[idx], x_peer[idx]);
    }
    __shared__ float partial[8];
    const float inv = inv_rms_6656_buf(a, eps, partial);
#pragma unroll
    for (int j = 0; j < 13; ++j) {
        const int idx = tid + j * 256;
        float2 f = __half22float2(a[j]);
        float2 g = __half22float2(w[idx]);
        half2 tmp = __floats2half2_rn(f.x * inv * (1.f + g.x),
                                       f.y * inv * (1.f + g.y));
        y[row + idx] = __hadd2(tmp, residual[row + idx]);
    }
}

struct BufferRange {
    const char* name;
    const void* ptr;
    uint64_t bytes;
};

bool check_fused_ranges(const char* fn, const BufferRange* ranges,
                        int count, int optional_index = -1) {
    for (int i = 0; i < count; ++i) {
        if (ranges[i].ptr == nullptr && i != optional_index) {
            std::fprintf(stderr, "%s requires non-null %s\n", fn,
                         ranges[i].name);
            return false;
        }
    }
    for (int i = 0; i < count; ++i) {
        if (ranges[i].ptr == nullptr || ranges[i].bytes == 0) continue;
        const std::uintptr_t a =
            reinterpret_cast<std::uintptr_t>(ranges[i].ptr);
        for (int j = i + 1; j < count; ++j) {
            if (ranges[j].ptr == nullptr || ranges[j].bytes == 0) continue;
            const std::uintptr_t b =
                reinterpret_cast<std::uintptr_t>(ranges[j].ptr);
            const bool overlap =
                a <= b ? ranges[i].bytes > static_cast<uint64_t>(b - a)
                       : ranges[j].bytes > static_cast<uint64_t>(a - b);
            if (overlap) {
                std::fprintf(stderr,
                             "%s requires non-overlapping buffers "
                             "(%s overlaps %s)\n",
                             fn, ranges[i].name, ranges[j].name);
                return false;
            }
        }
    }
    return true;
}

}  // namespace

int padded_n(int n) { return (n + kRows - 1) / kRows * kRows; }
int padded_m(int m) { return (m + 7) / 8 * 8; }

int repack_weights(const uint8_t* weight_packed, const __half* weight_scale,
                   const __half* weight_offset, uint8_t* out_codes,
                   uint32_t* out_params, int n, int npad, int k,
                   cudaStream_t stream) {
    if (k <= 0 || k % 256 != 0 || n <= 0 || npad < n || npad % 16 != 0) {
        std::fprintf(stderr,
                     "repack_weights requires K > 0, K %% 256 == 0, "
                     "n > 0 and npad >= n (multiple of 16)\n");
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t work =
        static_cast<int64_t>(npad) * (k >> 8) * 8;
    const int blocks =
        static_cast<int>(std::min<int64_t>((work + 255) / 256, 65535));
    repack_kernel<<<blocks, 256, 0, stream>>>(
        weight_packed, weight_scale, weight_offset, out_codes, out_params, n,
        npad, k);
    CUDA_CHECK(cudaGetLastError());
    return static_cast<int>(cudaSuccess);
}

int quantize_activations(const __half* x, int8_t* codes, int32_t* sums,
                         float* scales, int m, int k, cudaStream_t stream) {
    if (k <= 0 || k % 256 != 0 || m < 0) {
        std::fprintf(stderr,
                     "quantize_activations requires K > 0, K %% 256 == 0 "
                     "and m >= 0\n");
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m == 0) return static_cast<int>(cudaSuccess);
    const int code_mpad = (m + 63) & ~63;
    quantize_kernel<<<m, kQuantThreads, 0, stream>>>(
        x, codes, sums, scales, m, k, padded_m(m), code_mpad);
    CUDA_CHECK(cudaGetLastError());
    return static_cast<int>(cudaSuccess);
}

int norm_quantize_6656(const __half* x, const __half* w, int8_t* codes,
                       int32_t* sums, float* scales, int m, float eps,
                       cudaStream_t stream) {
    if (m <= 0) return static_cast<int>(cudaSuccess);
    const int code_mpad = (m + 63) & ~63;
    const int sum_stride = (m + 7) & ~7;
    norm_quantize_6656_kernel<<<m, 256, 0, stream>>>(
        reinterpret_cast<const half2*>(x), reinterpret_cast<const half2*>(w),
        codes, sums, scales, m, sum_stride, code_mpad, eps);
    CUDA_CHECK(cudaGetLastError());
    return static_cast<int>(cudaSuccess);
}

int fused_post_attn_norm_quant(
    const __half* x_local, const __half* x_peer, const __half* hidden,
    const __half* w_post, const __half* w_preff, const int* flag,
    int base_seq, int chunk_rows, __half* residual_out, int8_t* codes,
    int32_t* sums, float* scales, int m, float eps_post, float eps_preff,
    cudaStream_t stream) {
    if (chunk_rows <= 0) {
        std::fprintf(stderr,
                     "fused_post_attn_norm_quant requires chunk_rows > 0\n");
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m <= 0) return static_cast<int>(cudaSuccess);
    const int code_mpad = (m + 63) & ~63;
    const int sum_stride = (m + 7) & ~7;
    // All kernel pointers below are declared __restrict__; reject any
    // overlapping ranges, not only identical base pointers.
    const uint64_t row_bytes =
        static_cast<uint64_t>(m) * 6656 * sizeof(__half);
    const uint64_t weight_bytes = 6656 * sizeof(__half);
    const BufferRange ranges[] = {
        {"x_local", x_local, row_bytes},
        {"x_peer", x_peer, row_bytes},
        {"hidden", hidden, row_bytes},
        {"w_post", w_post, weight_bytes},
        {"w_preff", w_preff, weight_bytes},
        {"flag", flag, 4096},
        {"residual_out", residual_out, row_bytes},
        {"codes", codes, static_cast<uint64_t>(code_mpad) * 6656},
        {"sums", sums, static_cast<uint64_t>(26) * sum_stride * sizeof(int32_t)},
        {"scales", scales, static_cast<uint64_t>(m) * sizeof(float)},
    };
    if (!check_fused_ranges("fused_post_attn_norm_quant", ranges,
                            sizeof(ranges) / sizeof(ranges[0]), 5)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    norm_quant_post_attn_fused_kernel<<<m, 256, 0, stream>>>(
        reinterpret_cast<const half2*>(x_local),
        reinterpret_cast<const half2*>(x_peer),
        reinterpret_cast<const half2*>(hidden),
        reinterpret_cast<const half2*>(w_post),
        reinterpret_cast<const half2*>(w_preff), flag, base_seq, chunk_rows,
        reinterpret_cast<half2*>(residual_out), codes, sums, scales, m,
        sum_stride, code_mpad, eps_post, eps_preff, kPeerFlagTimeoutNs);
    CUDA_CHECK(cudaGetLastError());
    return static_cast<int>(cudaSuccess);
}

int fused_norm_residual(const __half* x_local, const __half* x_peer,
                        const __half* residual, const __half* w,
                        const int* flag, int base_seq, int chunk_rows,
                        __half* y, int m, float eps, cudaStream_t stream) {
    if (chunk_rows <= 0) {
        std::fprintf(stderr, "fused_norm_residual requires chunk_rows > 0\n");
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m <= 0) return static_cast<int>(cudaSuccess);
    const uint64_t row_bytes =
        static_cast<uint64_t>(m) * 6656 * sizeof(__half);
    const BufferRange ranges[] = {
        {"x_local", x_local, row_bytes},
        {"x_peer", x_peer, row_bytes},
        {"residual", residual, row_bytes},
        {"w", w, 6656 * sizeof(__half)},
        {"flag", flag, 4096},
        {"y", y, row_bytes},
    };
    if (!check_fused_ranges("fused_norm_residual", ranges,
                            sizeof(ranges) / sizeof(ranges[0]), 4)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    norm_residual_fused_kernel<<<m, 256, 0, stream>>>(
        reinterpret_cast<const half2*>(x_local),
        reinterpret_cast<const half2*>(x_peer),
        reinterpret_cast<const half2*>(residual),
        reinterpret_cast<const half2*>(w), flag, base_seq, chunk_rows,
        reinterpret_cast<half2*>(y), m, eps);
    CUDA_CHECK(cudaGetLastError());
    return static_cast<int>(cudaSuccess);
}

int silu_quantize_9984(const __half* gate_up, int8_t* codes, int32_t* sums,
                       float* scales, int m, cudaStream_t stream) {
    if (m <= 0) return static_cast<int>(cudaSuccess);
    const int code_mpad = (m + 63) & ~63;
    const int sum_stride = (m + 7) & ~7;
    silu_quantize_9984_kernel<<<m, 256, 0, stream>>>(
        gate_up, codes, sums, scales, m, sum_stride, code_mpad);
    CUDA_CHECK(cudaGetLastError());
    return static_cast<int>(cudaSuccess);
}

namespace {

constexpr int kStages = W4A8_CPASYNC ? 5 : 2;
constexpr int kComputeBytes = kStages * (kTokens * kChunk);
constexpr int kEpiTokenChunk = 64;
constexpr int kEpilogueBytes =
    kEpiTokenChunk * kEpiStride * static_cast<int>(sizeof(__half));
constexpr int kGemmSmemBytes = kEpilogueBytes;

__device__ __forceinline__ void load_activation_regs(
    const int8_t* __restrict__ act_codes, int chunk, int token0, int m,
    int64_t act_chunk_stride, uint4& areg) {
    const int tid = threadIdx.x;
    const int tok_local = tid >> 2;
    const int seg = tid & 3;
    const int tok = token0 + tok_local;
    if (tok_local >= kTokens) {
        areg = make_uint4(0, 0, 0, 0);
        return;
    }
    if (W4A8_NOLOAD || ((W4A8_MODE & 32) != 0)) {
        areg = make_uint4(seg, tok, chunk, 0);
    } else if (tok < m) {
        areg = load_act_uint4(
            act_codes + static_cast<int64_t>(chunk) * act_chunk_stride +
            static_cast<int64_t>(tok) * 64 + seg * 16);
    } else {
        areg = make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ void issue_activation_cp(
    const int8_t* __restrict__ act_codes, int chunk, int token0, int m,
    int64_t act_chunk_stride, uint8_t* s_act, int stage) {
    const int tid = threadIdx.x;
    const int tok_local = tid >> 2;
    const int seg = tid & 3;
    const int tok = token0 + tok_local;
    const int p = seg ^ ((tok_local >> 1) & 3);
    uint4* dst = reinterpret_cast<uint4*>(
        s_act + (stage * kTokens + tok_local) * 64 + p * 16);
    if (tok < m) {
        cp_async_16(dst,
                    act_codes + static_cast<int64_t>(chunk) * act_chunk_stride +
                        static_cast<int64_t>(tok) * 64 + seg * 16);
    } else {
        *dst = make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ uint4 load_weight_frag(
    const uint8_t* __restrict__ weight_codes, int chunk, int row0, int npad) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = (tid >> 5) & 7;
    const int rt = (row0 >> 4) + warp;
    const int row_tiles = npad >> 4;
    if (W4A8_NOLOAD || ((W4A8_MODE & 16) != 0)) {
        return make_uint4(chunk * 0x01010101u + lane, rt, row0, npad);
    }
    return load_uint4_stream(
        weight_codes +
        (static_cast<int64_t>(chunk) * row_tiles + rt) * 512 + lane * 16);
}

__device__ __forceinline__ void store_stage(uint8_t* s_act, int stage,
                                            uint4 areg) {
    const int tid = threadIdx.x;
    if (tid >= kTokens * 4) return;
    const int tok = tid >> 2;
    const int seg = tid & 3;
    const int p = seg ^ ((tok >> 1) & 3);
    *reinterpret_cast<uint4*>(
        s_act + (stage * kTokens + tok) * 64 + p * 16) = areg;
}

__device__ __forceinline__ void compute_chunk(
    const uint8_t* s_act, uint4 wfrag, int lane, int dot[8][4]) {
    const unsigned w0 = wfrag.x, w1 = wfrag.y, w2 = wfrag.z, w3 = wfrag.w;
    unsigned a0[4], a1[4];
    a0[0] = w0 & 0x0f0f0f0fu;
    a0[1] = w1 & 0x0f0f0f0fu;
    a0[2] = (w0 >> 4) & 0x0f0f0f0fu;
    a0[3] = (w1 >> 4) & 0x0f0f0f0fu;
    a1[0] = w2 & 0x0f0f0f0fu;
    a1[1] = w3 & 0x0f0f0f0fu;
    a1[2] = (w2 >> 4) & 0x0f0f0f0fu;
    a1[3] = (w3 >> 4) & 0x0f0f0f0fu;

#if W4A8_MMA_PIPE
    unsigned bc0, bc1, bc2, bc3;
    {
        const int r = lane & 7;
        const int s = lane >> 3;
        const int p = s ^ ((r >> 1) & 3);
        ldmatrix_x4(bc0, bc1, bc2, bc3, smem_addr(s_act + r * 64 + p * 16));
    }
#pragma unroll
    for (int m = 0; m < kMSteps; ++m) {
        unsigned bn0, bn1, bn2, bn3;
        if (m + 1 < kMSteps) {
            const int r = (m + 1) * 8 + (lane & 7);
            const int s = lane >> 3;
            const int p = s ^ ((r >> 1) & 3);
            ldmatrix_x4(bn0, bn1, bn2, bn3,
                        smem_addr(s_act + r * 64 + p * 16));
        }
        mma_s8(dot[m][0], dot[m][1], dot[m][2], dot[m][3], a0[0], a0[1],
               a0[2], a0[3], bc0, bc1);
        mma_s8(dot[m][0], dot[m][1], dot[m][2], dot[m][3], a1[0], a1[1],
               a1[2], a1[3], bc2, bc3);
        if (m + 1 < kMSteps) {
            bc0 = bn0;
            bc1 = bn1;
            bc2 = bn2;
            bc3 = bn3;
        }
    }
#else
#pragma unroll
    for (int m = 0; m < kMSteps; ++m) {
        const int r = m * 8 + (lane & 7);
        const int s = lane >> 3;
        const int p = s ^ ((r >> 1) & 3);
        unsigned b0, b1, b2, b3;
        ldmatrix_x4(b0, b1, b2, b3, smem_addr(s_act + r * 64 + p * 16));
        mma_s8(dot[m][0], dot[m][1], dot[m][2], dot[m][3], a0[0], a0[1],
               a0[2], a0[3], b0, b1);
        mma_s8(dot[m][0], dot[m][1], dot[m][2], dot[m][3], a1[0], a1[1],
               a1[2], a1[3], b2, b3);
    }
#endif
}

__device__ __forceinline__ void compute_chunk_direct(
    const int8_t* __restrict__ act_chunk_base, int lane, uint4 wfrag,
    int dot[8][4]) {
    const unsigned w0 = wfrag.x, w1 = wfrag.y, w2 = wfrag.z, w3 = wfrag.w;
    unsigned a0[4], a1[4];
    a0[0] = w0 & 0x0f0f0f0fu;
    a0[1] = w1 & 0x0f0f0f0fu;
    a0[2] = (w0 >> 4) & 0x0f0f0f0fu;
    a0[3] = (w1 >> 4) & 0x0f0f0f0fu;
    a1[0] = w2 & 0x0f0f0f0fu;
    a1[1] = w3 & 0x0f0f0f0fu;
    a1[2] = (w2 >> 4) & 0x0f0f0f0fu;
    a1[3] = (w3 >> 4) & 0x0f0f0f0fu;
#pragma unroll
    for (int m = 0; m < kMSteps; ++m) {
        const uint4 bv = *reinterpret_cast<const uint4*>(
            act_chunk_base + m * 512 + lane * 16);
        mma_s8(dot[m][0], dot[m][1], dot[m][2], dot[m][3], a0[0], a0[1],
               a0[2], a0[3], bv.x, bv.y);
        mma_s8(dot[m][0], dot[m][1], dot[m][2], dot[m][3], a1[0], a1[1],
               a1[2], a1[3], bv.z, bv.w);
    }
}

__device__ __forceinline__ void compute_chunk_direct_pair(
    const int8_t* __restrict__ act_chunk_base, int lane, uint4 wf0, uint4 wf1,
    int dot0[4][4], int dot1[4][4]) {
    unsigned a00[4], a01[4], a10[4], a11[4];
    a00[0] = wf0.x & 0x0f0f0f0fu;
    a00[1] = wf0.y & 0x0f0f0f0fu;
    a00[2] = (wf0.x >> 4) & 0x0f0f0f0fu;
    a00[3] = (wf0.y >> 4) & 0x0f0f0f0fu;
    a01[0] = wf0.z & 0x0f0f0f0fu;
    a01[1] = wf0.w & 0x0f0f0f0fu;
    a01[2] = (wf0.z >> 4) & 0x0f0f0f0fu;
    a01[3] = (wf0.w >> 4) & 0x0f0f0f0fu;
    a10[0] = wf1.x & 0x0f0f0f0fu;
    a10[1] = wf1.y & 0x0f0f0f0fu;
    a10[2] = (wf1.x >> 4) & 0x0f0f0f0fu;
    a10[3] = (wf1.y >> 4) & 0x0f0f0f0fu;
    a11[0] = wf1.z & 0x0f0f0f0fu;
    a11[1] = wf1.w & 0x0f0f0f0fu;
    a11[2] = (wf1.z >> 4) & 0x0f0f0f0fu;
    a11[3] = (wf1.w >> 4) & 0x0f0f0f0fu;
    const int8_t* const act_lane = act_chunk_base + lane * 16;
    uint4 bvals[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) bvals[m] = load_act_uint4(act_lane + m * 512);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint4 bv = bvals[m];
        // Four independent accumulator pairs per token step; interleave so
        // consecutive MMAs never touch the same accumulator pair.
        mma_s8_k16(dot0[m][0], dot0[m][1], a00[0], bv.x);
        mma_s8_k16(dot1[m][0], dot1[m][1], a10[0], bv.x);
        mma_s8_k16(dot0[m][2], dot0[m][3], a00[1], bv.x);
        mma_s8_k16(dot1[m][2], dot1[m][3], a10[1], bv.x);
        mma_s8_k16(dot0[m][0], dot0[m][1], a00[2], bv.y);
        mma_s8_k16(dot1[m][0], dot1[m][1], a10[2], bv.y);
        mma_s8_k16(dot0[m][2], dot0[m][3], a00[3], bv.y);
        mma_s8_k16(dot1[m][2], dot1[m][3], a10[3], bv.y);
        mma_s8_k16(dot0[m][0], dot0[m][1], a01[0], bv.z);
        mma_s8_k16(dot1[m][0], dot1[m][1], a11[0], bv.z);
        mma_s8_k16(dot0[m][2], dot0[m][3], a01[1], bv.z);
        mma_s8_k16(dot1[m][2], dot1[m][3], a11[1], bv.z);
        mma_s8_k16(dot0[m][0], dot0[m][1], a01[2], bv.w);
        mma_s8_k16(dot1[m][0], dot1[m][1], a11[2], bv.w);
        mma_s8_k16(dot0[m][2], dot0[m][3], a01[3], bv.w);
        mma_s8_k16(dot1[m][2], dot1[m][3], a11[3], bv.w);
    }
}

__device__ __forceinline__ uint4 load_weight_frag_rt(
    const uint8_t* __restrict__ weight_codes, int chunk, int rt, int row_tiles) {
    const int lane = threadIdx.x & 31;
    if (W4A8_NOLOAD || ((W4A8_MODE & 16) != 0)) {
        return make_uint4(chunk * 0x01010101u + lane, rt, row_tiles, 0);
    }
    return load_uint4_stream(
        weight_codes + (static_cast<int64_t>(chunk) * row_tiles + rt) * 512 +
        lane * 16);
}

__global__ __launch_bounds__(kThreads, W4A8_MINBLOCKS) void w4a8_gemm_kernel(
    const uint8_t* __restrict__ weight_codes,
    const uint32_t* __restrict__ params,
    const int8_t* __restrict__ act_codes,
    const int32_t* __restrict__ group_sums,
    const float* __restrict__ token_scales, __half* __restrict__ out, int m,
    int n, int k, int npad, int token_start, int m_total) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int row_tiles = (n + kRows - 1) / kRows;
    const int token_tiles = (m + kTokens - 1) / kTokens;
    const int full_groups = token_tiles / kTokenGroup;
    const int full_group_blocks = row_tiles * kTokenGroup;
    int row_tile, token_tile;
    const int bid = blockIdx.x;
    if (bid < full_groups * full_group_blocks) {
        const int tg = bid / full_group_blocks;
        const int rem = bid - tg * full_group_blocks;
        row_tile = rem / kTokenGroup;
        token_tile = tg * kTokenGroup + (rem % kTokenGroup);
    } else {
        const int rem = bid - full_groups * full_group_blocks;
        const int rem_tokens = token_tiles - full_groups * kTokenGroup;
        row_tile = rem / rem_tokens;
        token_tile = full_groups * kTokenGroup + rem % rem_tokens;
    }
    const int row0 = row_tile * kRows;
    const int token0 = token_start + token_tile * kTokens;
    const int m_end = token_start + m;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_warp = warp & 3;
    const int tok_warp = warp >> 2;
    const int row_base = row_warp * 32;
    const int row_l0 = row_base + g;
    const int row_l1 = row_l0 + 8;
    const int row_l2 = row_l0 + 16;
    const int row_l3 = row_l0 + 24;
    const int tok_lbase = tok_warp * 32;
    const int total_chunks = k >> 6;
    const int sum_stride = (m_total + 7) & ~7;
    const bool full_token_tile = (token0 + kTokens <= m_end);
    const int code_mpad = (m_total + 63) & ~63;
    const int64_t act_chunk_stride = static_cast<int64_t>(code_mpad) * 64;
    const int weight_row_tiles = npad >> 4;
    const int rt0 = (row0 >> 4) + row_warp * 2;
    const int max_tile64 = (code_mpad >> 6) - 1;
    const int token_tile_idx =
        min((token0 >> 6) + (tok_warp >> 1), max_tile64);
    const int64_t act_tile_base =
        static_cast<int64_t>(token_tile_idx) * 4096 +
        (tok_warp & 1) * 2048;

    int dot0[4][4];
    int dot1[4][4];
    float res0[4][4];
    float res1[4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int ai = 0; ai < 4; ++ai) {
            dot0[mi][ai] = 0;
            dot1[mi][ai] = 0;
            res0[mi][ai] = 0.0f;
            res1[mi][ai] = 0.0f;
        }
    }
    uint4 wcur0 = load_weight_frag_rt(weight_codes, 0, rt0, weight_row_tiles);
    uint4 wcur1 =
        load_weight_frag_rt(weight_codes, 0, rt0 + 1, weight_row_tiles);
    uint4 wnext0, wnext1;
    uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
    float2 my_sums = make_float2(0.0f, 0.0f);
    for (int c = 0; c < total_chunks; ++c) {
        const int grp = c >> 2;
        const int q = c & 3;
        if (q == 0) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
                for (int ai = 0; ai < 4; ++ai) {
                    dot0[mi][ai] = 0;
                    dot1[mi][ai] = 0;
                }
            }
        }
        if (q == W4A8_PARAM_Q) {
            const int64_t base =
                static_cast<int64_t>(grp) * npad + row0 + row_l0;
            p0 = __ldg(params + base);
            p1 = __ldg(params + base + 8);
            p2 = __ldg(params + base + 16);
            p3 = __ldg(params + base + 24);
        }
        if (q == W4A8_SUMS_Q) {
            my_sums = make_float2(0.0f, 0.0f);
            if (lane < 16) {
                const float* const gsp =
                    reinterpret_cast<const float*>(group_sums) +
                    static_cast<int64_t>(grp) * sum_stride;
                const int tg0 = token0 + tok_lbase + 2 * lane;
                if (full_token_tile) {
                    my_sums = *reinterpret_cast<const float2*>(gsp + tg0);
                } else {
                    my_sums.x = (tg0 < m_end) ? gsp[tg0] : 0.0f;
                    my_sums.y = (tg0 + 1 < m_end) ? gsp[tg0 + 1] : 0.0f;
                }
            }
        }
        if (c + 1 < total_chunks) {
            wnext0 =
                load_weight_frag_rt(weight_codes, c + 1, rt0, weight_row_tiles);
            wnext1 = load_weight_frag_rt(weight_codes, c + 1, rt0 + 1,
                                         weight_row_tiles);
        }
        if (!W4A8_NOCOMPUTE) {
            const int8_t* const act_base =
                act_codes + static_cast<int64_t>(c) * act_chunk_stride +
                act_tile_base;
            compute_chunk_direct_pair(act_base, lane, wcur0, wcur1, dot0, dot1);
        }
        if (q == 3 && !W4A8_NOEPI) {
            const float2 s0 = unpack_scale_offset(p0);
            const float2 s1 = unpack_scale_offset(p1);
            const float2 s2 = unpack_scale_offset(p2);
            const float2 s3 = unpack_scale_offset(p3);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int src = mi * 4 + t;
                const float f0 = __shfl_sync(0xffffffffu, my_sums.x, src);
                const float f1 = __shfl_sync(0xffffffffu, my_sums.y, src);
                res0[mi][0] = fmaf(
                    s0.x, fmaf(s0.y, f0, static_cast<float>(dot0[mi][0])),
                    res0[mi][0]);
                res0[mi][1] = fmaf(
                    s0.x, fmaf(s0.y, f1, static_cast<float>(dot0[mi][1])),
                    res0[mi][1]);
                res0[mi][2] = fmaf(
                    s1.x, fmaf(s1.y, f0, static_cast<float>(dot0[mi][2])),
                    res0[mi][2]);
                res0[mi][3] = fmaf(
                    s1.x, fmaf(s1.y, f1, static_cast<float>(dot0[mi][3])),
                    res0[mi][3]);
                res1[mi][0] = fmaf(
                    s2.x, fmaf(s2.y, f0, static_cast<float>(dot1[mi][0])),
                    res1[mi][0]);
                res1[mi][1] = fmaf(
                    s2.x, fmaf(s2.y, f1, static_cast<float>(dot1[mi][1])),
                    res1[mi][1]);
                res1[mi][2] = fmaf(
                    s3.x, fmaf(s3.y, f0, static_cast<float>(dot1[mi][2])),
                    res1[mi][2]);
                res1[mi][3] = fmaf(
                    s3.x, fmaf(s3.y, f1, static_cast<float>(dot1[mi][3])),
                    res1[mi][3]);
            }
        }
        if (c + 1 < total_chunks) {
            wcur0 = wnext0;
            wcur1 = wnext1;
        }
    }
    if (W4A8_NOEPI) {
        int sink = 0;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
            for (int ai = 0; ai < 4; ++ai) sink += dot0[mi][ai] + dot1[mi][ai];
        }
        if (tid == 0 && sink == 0x7fffffff) out[0] = __float2half_rn(0.0f);
    }
    __half* const epi = reinterpret_cast<__half*>(smem);
    const bool aligned16 = ((n & 7) == 0);
    constexpr int kRowChunks = kRows / 8;
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
        if ((tok_warp >> 1) == part) {
            const int lbase = tok_lbase - part * 64;
            if (full_token_tile) {
                float2 ts = make_float2(0.0f, 0.0f);
                if (lane < 16) {
                    ts = *reinterpret_cast<const float2*>(
                        token_scales + token0 + tok_lbase + 2 * lane);
                }
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int src = mi * 4 + t;
                    const float sc0 = __shfl_sync(0xffffffffu, ts.x, src);
                    const float sc1 = __shfl_sync(0xffffffffu, ts.y, src);
                    const int tl0 = lbase + mi * 8 + 2 * t;
                    const int64_t e0 = static_cast<int64_t>(tl0) * kEpiStride;
                    const int64_t e1 =
                        static_cast<int64_t>(tl0 + 1) * kEpiStride;
                    epi[e0 + row_l0] = __float2half_rn(res0[mi][0] * sc0);
                    epi[e1 + row_l0] = __float2half_rn(res0[mi][1] * sc1);
                    epi[e0 + row_l1] = __float2half_rn(res0[mi][2] * sc0);
                    epi[e1 + row_l1] = __float2half_rn(res0[mi][3] * sc1);
                    epi[e0 + row_l2] = __float2half_rn(res1[mi][0] * sc0);
                    epi[e1 + row_l2] = __float2half_rn(res1[mi][1] * sc1);
                    epi[e0 + row_l3] = __float2half_rn(res1[mi][2] * sc0);
                    epi[e1 + row_l3] = __float2half_rn(res1[mi][3] * sc1);
                }
            } else {
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int tl0 = lbase + mi * 8 + 2 * t;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int tl = tl0 + j;
                        const int tg = token0 + part * 64 + tl;
                        if (tg < m_end) {
                            const float sc = token_scales[tg];
                            const int64_t e =
                                static_cast<int64_t>(tl) * kEpiStride;
                            epi[e + row_l0] =
                                __float2half_rn(res0[mi][j] * sc);
                            epi[e + row_l1] =
                                __float2half_rn(res0[mi][2 + j] * sc);
                            epi[e + row_l2] =
                                __float2half_rn(res1[mi][j] * sc);
                            epi[e + row_l3] =
                                __float2half_rn(res1[mi][2 + j] * sc);
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (!W4A8_NOSTORE) {
            const int total_vec = kEpiTokenChunk * kRowChunks;
            for (int v = tid; v < total_vec; v += kThreads) {
                const int tl = v / kRowChunks;
                const int chunk = v % kRowChunks;
                const int tg = token0 + part * 64 + tl;
                if (tg >= m_end) continue;
                const int rl = chunk * 8;
                const int rg = row0 + rl;
                if (rg >= n) continue;
                if (aligned16 && rg + 8 <= n) {
                    const uint4 vdata = *reinterpret_cast<const uint4*>(
                        epi + static_cast<int64_t>(tl) * kEpiStride + rl);
                    *reinterpret_cast<uint4*>(
                        out + static_cast<int64_t>(tg) * n + rg) = vdata;
                } else {
                    const int lim = (rg + 8 <= n) ? 8 : (n - rg);
                    for (int j = 0; j < lim; ++j) {
                        out[static_cast<int64_t>(tg) * n + rg + j] =
                            epi[static_cast<int64_t>(tl) * kEpiStride + rl + j];
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void named_bar_sync(int id, int count) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void named_bar_arrive(int id, int count) {
    asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ uint4 load_weight_frag_warp(
    const uint8_t* __restrict__ weight_codes, int chunk, int row0, int npad,
    int lane, int row_warp) {
    const int rt = (row0 >> 4) + row_warp;
    const int row_tiles = npad >> 4;
    if (W4A8_NOLOAD || ((W4A8_MODE & 16) != 0)) {
        return make_uint4(chunk * 0x01010101u + lane, rt, row0, npad);
    }
    return load_uint4_stream(
        weight_codes +
        (static_cast<int64_t>(chunk) * row_tiles + rt) * 512 + lane * 16);
}

__device__ __forceinline__ void producer_load_chunk(
    const int8_t* __restrict__ act_codes, int chunk, int token0, int m,
    int64_t act_chunk_stride, int tp, uint4& a, uint4& b) {
    const int pwarp = tp >> 5;
    const int lane = tp & 31;
    const int tok_local = pwarp * 8 + (lane >> 2);
    const int seg = lane & 3;
    const int tokA = token0 + tok_local;
    const int tokB = tokA + 32;
    if (W4A8_NOLOAD || ((W4A8_MODE & 32) != 0)) {
        a = make_uint4(seg, tokA, chunk, 0);
        b = make_uint4(seg, tokB, chunk, 0);
        return;
    }
    a = (tokA < m)
            ? load_act_uint4(act_codes +
                             static_cast<int64_t>(chunk) * act_chunk_stride +
                             static_cast<int64_t>(tokA) * 64 + seg * 16)
            : make_uint4(0, 0, 0, 0);
    b = (tokB < m)
            ? load_act_uint4(act_codes +
                             static_cast<int64_t>(chunk) * act_chunk_stride +
                             static_cast<int64_t>(tokB) * 64 + seg * 16)
            : make_uint4(0, 0, 0, 0);
}

__device__ __forceinline__ void producer_store_chunk(uint8_t* s_act,
                                                     int stage, int tp,
                                                     uint4 a, uint4 b) {
    const int pwarp = tp >> 5;
    const int lane = tp & 31;
    const int tok_local = pwarp * 8 + (lane >> 2);
    const int seg = lane & 3;
    const int sw = seg ^ ((tok_local >> 1) & 3);
    *reinterpret_cast<uint4*>(s_act + (stage * kTokens + tok_local) * 64 +
                              sw * 16) = a;
    *reinterpret_cast<uint4*>(s_act + (stage * kTokens + tok_local + 32) * 64 +
                              sw * 16) = b;
}

__global__ __launch_bounds__(kWsThreads, 1) void w4a8_gemm_kernel_ws(
    const uint8_t* __restrict__ weight_codes,
    const uint32_t* __restrict__ params,
    const int8_t* __restrict__ act_codes,
    const int32_t* __restrict__ group_sums,
    const float* __restrict__ token_scales, __half* __restrict__ out, int m,
    int n, int k, int npad) {
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const s_act = smem;
    const int row_tiles = (n + kRows - 1) / kRows;
    const int token_tiles = (m + kTokens - 1) / kTokens;
    const int full_groups = token_tiles / kTokenGroup;
    const int full_group_blocks = row_tiles * kTokenGroup;
    int row_tile, token_tile;
    const int bid = blockIdx.x;
    if (bid < full_groups * full_group_blocks) {
        const int tg = bid / full_group_blocks;
        const int rem = bid - tg * full_group_blocks;
        row_tile = rem / kTokenGroup;
        token_tile = tg * kTokenGroup + (rem % kTokenGroup);
    } else {
        const int rem = bid - full_groups * full_group_blocks;
        const int rem_tokens = token_tiles - full_groups * kTokenGroup;
        row_tile = rem / rem_tokens;
        token_tile = full_groups * kTokenGroup + rem % rem_tokens;
    }
    const int row0 = row_tile * kRows;
    const int token0 = token_tile * kTokens;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int total_chunks = k >> 6;
    const int sum_stride = (m + 7) & ~7;
    const bool full_token_tile = (token0 + kTokens <= m);
    const int code_mpad = (m + 63) & ~63;
    const int64_t act_chunk_stride = static_cast<int64_t>(code_mpad) * 64;

    int dot[kMSteps][4];
    float res[kMSteps][4];
#pragma unroll
    for (int mi = 0; mi < kMSteps; ++mi) {
#pragma unroll
        for (int ai = 0; ai < 4; ++ai) {
            dot[mi][ai] = 0;
            res[mi][ai] = 0.0f;
        }
    }

    if (warp < kWsComputeWarps) {
        const int row_warp = warp;
        const int row_base = row_warp * 16;
        uint4 wcur = load_weight_frag_warp(weight_codes, 0, row0, npad, lane,
                                           row_warp);
        uint4 wnext;
        uint32_t plo = 0, phi = 0;
        int2 my_sums = make_int2(0, 0);
        for (int c = 0; c < total_chunks; ++c) {
            const int grp = c >> 2;
            const int q = c & 3;
            if (q == 0) {
#pragma unroll
                for (int mi = 0; mi < kMSteps; ++mi) {
#pragma unroll
                    for (int ai = 0; ai < 4; ++ai) dot[mi][ai] = 0;
                }
            }
            if (q == W4A8_PARAM_Q) {
                const int grow = row0 + row_base + g;
                plo = __ldg(params + static_cast<int64_t>(grp) * npad + grow);
                phi = __ldg(params + static_cast<int64_t>(grp) * npad + grow +
                            8);
            }
            if (q == W4A8_SUMS_Q) {
                my_sums = make_int2(0, 0);
                if (2 * lane < kTokens) {
                    if (full_token_tile) {
                        my_sums = *reinterpret_cast<const int2*>(
                            group_sums +
                            static_cast<int64_t>(grp) * sum_stride + token0 +
                            2 * lane);
                    } else {
                        const int64_t sum_base =
                            static_cast<int64_t>(grp) * sum_stride;
                        const int tg0 = token0 + 2 * lane;
                        const int s0 =
                            (tg0 < m) ? group_sums[sum_base + tg0] : 0;
                        const int s1 = (tg0 + 1 < m)
                                           ? group_sums[sum_base + tg0 + 1]
                                           : 0;
                        my_sums = make_int2(s0, s1);
                    }
                }
            }
            if (c + 1 < total_chunks) {
                wnext = load_weight_frag_warp(weight_codes, c + 1, row0, npad,
                                              lane, row_warp);
            }
            const int stage = c & 1;
            named_bar_sync(1 + stage, kWsThreads);
            if (!W4A8_NOCOMPUTE) {
                compute_chunk(s_act + stage * (kTokens * kChunk), wcur, lane,
                              dot);
            }
            if (q == 3 && !W4A8_NOEPI) {
                const float2 slo = unpack_scale_offset(plo);
                const float2 shi = unpack_scale_offset(phi);
#pragma unroll
                for (int mi = 0; mi < kMSteps; ++mi) {
                    const int src = mi * 4 + t;
                    const int s0 = __shfl_sync(0xffffffffu, my_sums.x, src);
                    const int s1 = __shfl_sync(0xffffffffu, my_sums.y, src);
                    const float f0 = static_cast<float>(s0);
                    const float f1 = static_cast<float>(s1);
                    res[mi][0] = fmaf(
                        slo.x,
                        fmaf(slo.y, f0, static_cast<float>(dot[mi][0])),
                        res[mi][0]);
                    res[mi][1] = fmaf(
                        slo.x,
                        fmaf(slo.y, f1, static_cast<float>(dot[mi][1])),
                        res[mi][1]);
                    res[mi][2] = fmaf(
                        shi.x,
                        fmaf(shi.y, f0, static_cast<float>(dot[mi][2])),
                        res[mi][2]);
                    res[mi][3] = fmaf(
                        shi.x,
                        fmaf(shi.y, f1, static_cast<float>(dot[mi][3])),
                        res[mi][3]);
                }
            }
            if (c + 2 < total_chunks) {
                named_bar_arrive(3 + stage, kWsThreads);
            }
            if (c + 1 < total_chunks) wcur = wnext;
        }
    } else {
        const int tp = tid - kWsComputeWarps * 32;
        uint4 pa, pb;
        producer_load_chunk(act_codes, 0, token0, m, act_chunk_stride, tp, pa,
                            pb);
        producer_store_chunk(s_act, 0, tp, pa, pb);
        named_bar_arrive(1, kWsThreads);
        producer_load_chunk(act_codes, 1, token0, m, act_chunk_stride, tp, pa,
                            pb);
        producer_store_chunk(s_act, 1, tp, pa, pb);
        named_bar_arrive(2, kWsThreads);
        for (int c = 2; c < total_chunks; ++c) {
            producer_load_chunk(act_codes, c, token0, m, act_chunk_stride, tp,
                                pa, pb);
            const int stage = c & 1;
            named_bar_sync(3 + stage, kWsThreads);
            producer_store_chunk(s_act, stage, tp, pa, pb);
            named_bar_arrive(1 + stage, kWsThreads);
        }
    }
    __syncthreads();
    if (W4A8_NOEPI) {
        int sink = 0;
#pragma unroll
        for (int mi = 0; mi < kMSteps; ++mi) {
#pragma unroll
            for (int ai = 0; ai < 4; ++ai) sink += dot[mi][ai];
        }
        if (tid == 0 && sink == 0x7fffffff) out[0] = __float2half_rn(0.0f);
    }

    __half* const epi = reinterpret_cast<__half*>(smem);
    if (warp < kWsComputeWarps) {
        const int row_base = warp * 16;
        const int row_l0 = row_base + g;
        const int row_l1 = row_l0 + 8;
        if (full_token_tile) {
            float2 ts = make_float2(0.0f, 0.0f);
            if (2 * lane < kTokens) {
                ts = *reinterpret_cast<const float2*>(
                    token_scales + token0 + 2 * lane);
            }
#pragma unroll
            for (int mi = 0; mi < kMSteps; ++mi) {
                const int src = mi * 4 + t;
                const float sc0 = __shfl_sync(0xffffffffu, ts.x, src);
                const float sc1 = __shfl_sync(0xffffffffu, ts.y, src);
                const int tl0 = mi * 8 + 2 * t;
                const int64_t e0 = static_cast<int64_t>(tl0) * kEpiStride;
                const int64_t e1 =
                    static_cast<int64_t>(tl0 + 1) * kEpiStride;
                epi[e0 + row_l0] = __float2half_rn(res[mi][0] * sc0);
                epi[e1 + row_l0] = __float2half_rn(res[mi][1] * sc1);
                epi[e0 + row_l1] = __float2half_rn(res[mi][2] * sc0);
                epi[e1 + row_l1] = __float2half_rn(res[mi][3] * sc1);
            }
        } else {
#pragma unroll
            for (int mi = 0; mi < kMSteps; ++mi) {
                const int tl0 = mi * 8 + 2 * t;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int tl = tl0 + j;
                    const int tg = token0 + tl;
                    if (tg < m) {
                        const float sc = token_scales[tg];
                        const int64_t e =
                            static_cast<int64_t>(tl) * kEpiStride;
                        epi[e + row_l0] = __float2half_rn(res[mi][j] * sc);
                        epi[e + row_l1] =
                            __float2half_rn(res[mi][2 + j] * sc);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (W4A8_NOSTORE) return;

    const bool aligned16 = ((n & 7) == 0);
    const int total_vec = kTokens * (kRows / 8);
    constexpr int kRowChunks = kRows / 8;
    for (int v = tid; v < total_vec; v += kWsThreads) {
        const int tl = v / kRowChunks;
        const int chunk = v % kRowChunks;
        const int tg = token0 + tl;
        if (tg >= m) continue;
        const int rl = chunk * 8;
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

// Small-M (decode / speculative verification) path.  The main kernel computes
// 128 tokens per CTA with 512 threads; at M<=32 that wastes most of the tensor
// core work.  Here four row warps cover a 64-row tile and only MSTEPS*8 tokens
// are computed in each 64-K chunk.  Weight fragments use the same packed
// layout as the prefill kernel, so no second copy of the weights is needed.
constexpr int kSmallRows = 64;
constexpr int kSmallThreads = 128;
constexpr int kSmallStride = kSmallRows + 8;

template <int MSTEPS>
__device__ __forceinline__ void compute_chunk_small(
    const int8_t* __restrict__ act_chunk_base, int lane, uint4 wfrag,
    int dot[MSTEPS][4]) {
    unsigned a0[4], a1[4];
    a0[0] = wfrag.x & 0x0f0f0f0fu;
    a0[1] = wfrag.y & 0x0f0f0f0fu;
    a0[2] = (wfrag.x >> 4) & 0x0f0f0f0fu;
    a0[3] = (wfrag.y >> 4) & 0x0f0f0f0fu;
    a1[0] = wfrag.z & 0x0f0f0f0fu;
    a1[1] = wfrag.w & 0x0f0f0f0fu;
    a1[2] = (wfrag.z >> 4) & 0x0f0f0f0fu;
    a1[3] = (wfrag.w >> 4) & 0x0f0f0f0fu;
#pragma unroll
    for (int mi = 0; mi < MSTEPS; ++mi) {
        const uint4 bv = *reinterpret_cast<const uint4*>(
            act_chunk_base + mi * 512 + lane * 16);
        mma_s8(dot[mi][0], dot[mi][1], dot[mi][2], dot[mi][3], a0[0], a0[1],
               a0[2], a0[3], bv.x, bv.y);
        mma_s8(dot[mi][0], dot[mi][1], dot[mi][2], dot[mi][3], a1[0], a1[1],
               a1[2], a1[3], bv.z, bv.w);
    }
}

template <int MSTEPS>
__global__ __launch_bounds__(kSmallThreads) void w4a8_gemm_small_kernel(
    const uint8_t* __restrict__ weight_codes,
    const uint32_t* __restrict__ params,
    const int8_t* __restrict__ act_codes,
    const int32_t* __restrict__ group_sums,
    const float* __restrict__ token_scales, __half* __restrict__ out, int m,
    int n, int k, int npad) {
    extern __shared__ __align__(16) uint8_t smem[];
    const int row0 = blockIdx.x * kSmallRows;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = warp * 16;
    const int row_l0 = row_base + g;
    const int row_l1 = row_l0 + 8;
    const int total_chunks = k >> 6;
    const int sum_stride = (m + 7) & ~7;
    const int code_mpad = (m + 63) & ~63;
    const int64_t act_chunk_stride = static_cast<int64_t>(code_mpad) * 64;
    const int weight_row_tiles = npad >> 4;
    const int rt = (row0 >> 4) + warp;

    int dot[MSTEPS][4];
    float res[MSTEPS][4];
#pragma unroll
    for (int mi = 0; mi < MSTEPS; ++mi) {
#pragma unroll
        for (int ai = 0; ai < 4; ++ai) {
            dot[mi][ai] = 0;
            res[mi][ai] = 0.0f;
        }
    }
    uint4 wcur = load_weight_frag_rt(weight_codes, 0, rt, weight_row_tiles);
    uint4 wnext;
    uint32_t p0 = 0, p1 = 0;
    float2 my_sums = make_float2(0.0f, 0.0f);
    for (int c = 0; c < total_chunks; ++c) {
        const int grp = c >> 2;
        const int q = c & 3;
        if (q == 0) {
#pragma unroll
            for (int mi = 0; mi < MSTEPS; ++mi) {
#pragma unroll
                for (int ai = 0; ai < 4; ++ai) dot[mi][ai] = 0;
            }
        }
        if (q == W4A8_PARAM_Q) {
            const int64_t base =
                static_cast<int64_t>(grp) * npad + row0 + row_l0;
            p0 = __ldg(params + base);
            p1 = __ldg(params + base + 8);
        }
        if (q == W4A8_SUMS_Q) {
            my_sums = make_float2(0.0f, 0.0f);
            if (lane < MSTEPS * 4) {
                const float* const gsp =
                    reinterpret_cast<const float*>(group_sums) +
                    static_cast<int64_t>(grp) * sum_stride;
                const int tg0 = 2 * lane;
                if (tg0 < m) my_sums.x = gsp[tg0];
                if (tg0 + 1 < m) my_sums.y = gsp[tg0 + 1];
            }
        }
        if (c + 1 < total_chunks) {
            wnext = load_weight_frag_rt(weight_codes, c + 1, rt,
                                        weight_row_tiles);
        }
        compute_chunk_small<MSTEPS>(
            act_codes + static_cast<int64_t>(c) * act_chunk_stride, lane, wcur,
            dot);
        if (q == 3) {
            const float2 s0 = unpack_scale_offset(p0);
            const float2 s1 = unpack_scale_offset(p1);
#pragma unroll
            for (int mi = 0; mi < MSTEPS; ++mi) {
                const int src = mi * 4 + t;
                const float f0 = __shfl_sync(0xffffffffu, my_sums.x, src);
                const float f1 = __shfl_sync(0xffffffffu, my_sums.y, src);
                res[mi][0] =
                    fmaf(s0.x, fmaf(s0.y, f0, static_cast<float>(dot[mi][0])),
                         res[mi][0]);
                res[mi][1] =
                    fmaf(s0.x, fmaf(s0.y, f1, static_cast<float>(dot[mi][1])),
                         res[mi][1]);
                res[mi][2] =
                    fmaf(s1.x, fmaf(s1.y, f0, static_cast<float>(dot[mi][2])),
                         res[mi][2]);
                res[mi][3] =
                    fmaf(s1.x, fmaf(s1.y, f1, static_cast<float>(dot[mi][3])),
                         res[mi][3]);
            }
        }
        if (c + 1 < total_chunks) wcur = wnext;
    }
    if (W4A8_NOEPI) {
        int sink = 0;
#pragma unroll
        for (int mi = 0; mi < MSTEPS; ++mi) {
#pragma unroll
            for (int ai = 0; ai < 4; ++ai) sink += dot[mi][ai];
        }
        if (tid == 0 && sink == 0x7fffffff) out[0] = __float2half_rn(0.0f);
    }
    __half* const epi = reinterpret_cast<__half*>(smem);
#pragma unroll
    for (int mi = 0; mi < MSTEPS; ++mi) {
        const int tl0 = mi * 8 + 2 * t;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int tl = tl0 + j;
            if (tl < m) {
                const float sc = token_scales[tl];
                const int64_t e = static_cast<int64_t>(tl) * kSmallStride;
                epi[e + row_l0] = __float2half_rn(res[mi][j] * sc);
                epi[e + row_l1] = __float2half_rn(res[mi][2 + j] * sc);
            }
        }
    }
    __syncthreads();
    if (W4A8_NOSTORE) return;
    const bool aligned16 = ((n & 7) == 0);
    constexpr int kBlockChunks = kSmallRows / 8;
    const int total_vec = MSTEPS * 8 * kBlockChunks;
    for (int v = tid; v < total_vec; v += kSmallThreads) {
        const int tl = v / kBlockChunks;
        const int chunk = v % kBlockChunks;
        if (tl >= m) continue;
        const int rl = chunk * 8;
        const int rg = row0 + rl;
        if (rg >= n) continue;
        if (aligned16 && rg + 8 <= n) {
            const uint4 vdata = *reinterpret_cast<const uint4*>(
                epi + static_cast<int64_t>(tl) * kSmallStride + rl);
            *reinterpret_cast<uint4*>(
                out + static_cast<int64_t>(tl) * n + rg) = vdata;
        } else {
            const int lim = (rg + 8 <= n) ? 8 : (n - rg);
            for (int j = 0; j < lim; ++j) {
                out[static_cast<int64_t>(tl) * n + rg + j] =
                    epi[static_cast<int64_t>(tl) * kSmallStride + rl + j];
            }
        }
    }
}

template <int MSTEPS>
void launch_w4a8_small(const uint8_t* weight_codes, const uint32_t* params,
                       const int8_t* act_codes, const int32_t* group_sums,
                       const float* token_scales, __half* out, int m, int n,
                       int k, int npad, cudaStream_t stream) {
    const int grid = (n + kSmallRows - 1) / kSmallRows;
    const size_t smem = static_cast<size_t>(MSTEPS) * 8 * kSmallStride *
                        sizeof(__half);
    w4a8_gemm_small_kernel<MSTEPS><<<grid, kSmallThreads, smem, stream>>>(
        weight_codes, params, act_codes, group_sums, token_scales, out, m, n,
        k, npad);
}


// Rank 4 decode variants: non-volatile MMA, MSTEPS=8 for 33..64 tokens,
// kSmallRows=32 for narrow-N M<=8 (more CTAs to fill 56 SMs).
__device__ __forceinline__ void mma_s8_nv(int& c0, int& c1, int& c2, int& c3,
                                         unsigned a0, unsigned a1, unsigned a2,
                                         unsigned a3, unsigned b0, unsigned b1) {
    mma_s8_k16_nv(c0, c1, a0, b0);
    mma_s8_k16_nv(c0, c1, a2, b1);
    mma_s8_k16_nv(c2, c3, a1, b0);
    mma_s8_k16_nv(c2, c3, a3, b1);
}

template <int MSTEPS>
__device__ __forceinline__ void compute_chunk_small_nv(
    const int8_t* __restrict__ act_chunk_base, int lane, const uint4& wfrag,
    int dot[MSTEPS][4]) {
    unsigned a0[4], a1[4];
    a0[0] = wfrag.x & 0x0f0f0f0fu;
    a0[1] = wfrag.y & 0x0f0f0f0fu;
    a0[2] = (wfrag.x >> 4) & 0x0f0f0f0fu;
    a0[3] = (wfrag.y >> 4) & 0x0f0f0f0fu;
    a1[0] = wfrag.z & 0x0f0f0f0fu;
    a1[1] = wfrag.w & 0x0f0f0f0fu;
    a1[2] = (wfrag.z >> 4) & 0x0f0f0f0fu;
    a1[3] = (wfrag.w >> 4) & 0x0f0f0f0fu;
#pragma unroll
    for (int mi = 0; mi < MSTEPS; ++mi) {
        const uint4 bv = *reinterpret_cast<const uint4*>(
            act_chunk_base + mi * 512 + lane * 16);
        mma_s8_nv(dot[mi][0], dot[mi][1], dot[mi][2], dot[mi][3], a0[0],
                  a0[1], a0[2], a0[3], bv.x, bv.y);
        mma_s8_nv(dot[mi][0], dot[mi][1], dot[mi][2], dot[mi][3], a1[0],
                  a1[1], a1[2], a1[3], bv.z, bv.w);
    }
}

template <int MSTEPS, int ROWS_PER_CTA>
__global__ __launch_bounds__((ROWS_PER_CTA / 16) * 32) void w4a8_gemm_decode_kernel(
    const uint8_t* __restrict__ weight_codes,
    const uint32_t* __restrict__ params,
    const int8_t* __restrict__ act_codes,
    const int32_t* __restrict__ group_sums,
    const float* __restrict__ token_scales, __half* __restrict__ out, int m,
    int n, int k, int npad) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int kWarps = ROWS_PER_CTA / 16;
    constexpr int kThreadsD = kWarps * 32;
    constexpr int kStrideD = ROWS_PER_CTA + 8;
    const int row0 = blockIdx.x * ROWS_PER_CTA;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = warp * 16;
    const int row_l0 = row_base + g;
    const int row_l1 = row_l0 + 8;
    const int total_chunks = k >> 6;
    const int sum_stride = (m + 7) & ~7;
    const int code_mpad = (m + 63) & ~63;
    const int64_t act_chunk_stride = static_cast<int64_t>(code_mpad) * 64;
    const int weight_row_tiles = npad >> 4;
    const int rt = (row0 >> 4) + warp;

    int dot[MSTEPS][4];
    float res[MSTEPS][4];
#pragma unroll
    for (int mi = 0; mi < MSTEPS; ++mi) {
#pragma unroll
        for (int ai = 0; ai < 4; ++ai) {
            dot[mi][ai] = 0;
            res[mi][ai] = 0.0f;
        }
    }
    uint4 wcur = load_weight_frag_rt(weight_codes, 0, rt, weight_row_tiles);
    uint4 wnext;
    uint32_t p0 = 0, p1 = 0;
    float2 my_sums = make_float2(0.0f, 0.0f);
    for (int c = 0; c < total_chunks; ++c) {
        const int grp = c >> 2;
        const int q = c & 3;
        if (q == 0) {
#pragma unroll
            for (int mi = 0; mi < MSTEPS; ++mi) {
#pragma unroll
                for (int ai = 0; ai < 4; ++ai) dot[mi][ai] = 0;
            }
        }
        if (q == W4A8_PARAM_Q) {
            const int64_t base =
                static_cast<int64_t>(grp) * npad + row0 + row_l0;
            p0 = __ldg(params + base);
            p1 = __ldg(params + base + 8);
        }
        if (q == W4A8_SUMS_Q) {
            my_sums = make_float2(0.0f, 0.0f);
            if (lane < MSTEPS * 4) {
                const float* const gsp =
                    reinterpret_cast<const float*>(group_sums) +
                    static_cast<int64_t>(grp) * sum_stride;
                const int tg0 = 2 * lane;
                if (tg0 < m) my_sums.x = gsp[tg0];
                if (tg0 + 1 < m) my_sums.y = gsp[tg0 + 1];
            }
        }
        if (c + 1 < total_chunks) {
            wnext = load_weight_frag_rt(weight_codes, c + 1, rt,
                                        weight_row_tiles);
        }
        compute_chunk_small_nv<MSTEPS>(
            act_codes + static_cast<int64_t>(c) * act_chunk_stride, lane, wcur,
            dot);
        if (q == 3) {
            const float2 s0 = unpack_scale_offset(p0);
            const float2 s1 = unpack_scale_offset(p1);
#pragma unroll
            for (int mi = 0; mi < MSTEPS; ++mi) {
                const int src = mi * 4 + t;
                const float f0 = __shfl_sync(0xffffffffu, my_sums.x, src);
                const float f1 = __shfl_sync(0xffffffffu, my_sums.y, src);
                res[mi][0] =
                    fmaf(s0.x, fmaf(s0.y, f0, static_cast<float>(dot[mi][0])),
                         res[mi][0]);
                res[mi][1] =
                    fmaf(s0.x, fmaf(s0.y, f1, static_cast<float>(dot[mi][1])),
                         res[mi][1]);
                res[mi][2] =
                    fmaf(s1.x, fmaf(s1.y, f0, static_cast<float>(dot[mi][2])),
                         res[mi][2]);
                res[mi][3] =
                    fmaf(s1.x, fmaf(s1.y, f1, static_cast<float>(dot[mi][3])),
                         res[mi][3]);
            }
        }
        if (c + 1 < total_chunks) wcur = wnext;
    }
    __half* const epi = reinterpret_cast<__half*>(smem);
#pragma unroll
    for (int mi = 0; mi < MSTEPS; ++mi) {
        const int tl0 = mi * 8 + 2 * t;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int tl = tl0 + j;
            if (tl < m) {
                const float sc = token_scales[tl];
                const int64_t e = static_cast<int64_t>(tl) * kStrideD;
                epi[e + row_l0] = __float2half_rn(res[mi][j] * sc);
                epi[e + row_l1] = __float2half_rn(res[mi][2 + j] * sc);
            }
        }
    }
    __syncthreads();
    const bool aligned16 = ((n & 7) == 0);
    constexpr int kBlockChunks = ROWS_PER_CTA / 8;
    const int total_vec = MSTEPS * 8 * kBlockChunks;
    for (int v = tid; v < total_vec; v += kThreadsD) {
        const int tl = v / kBlockChunks;
        const int chunk = v % kBlockChunks;
        if (tl >= m) continue;
        const int rl = chunk * 8;
        const int rg = row0 + rl;
        if (rg >= n) continue;
        if (aligned16 && rg + 8 <= n) {
            const uint4 vdata = *reinterpret_cast<const uint4*>(
                epi + static_cast<int64_t>(tl) * kStrideD + rl);
            *reinterpret_cast<uint4*>(
                out + static_cast<int64_t>(tl) * n + rg) = vdata;
        } else {
            const int lim = (rg + 8 <= n) ? 8 : (n - rg);
            for (int j = 0; j < lim; ++j) {
                out[static_cast<int64_t>(tl) * n + rg + j] =
                    epi[static_cast<int64_t>(tl) * kStrideD + rl + j];
            }
        }
    }
}

template <int MSTEPS, int ROWS_PER_CTA>
void launch_w4a8_decode(const uint8_t* weight_codes, const uint32_t* params,
                        const int8_t* act_codes, const int32_t* group_sums,
                        const float* token_scales, __half* out, int m, int n,
                        int k, int npad, cudaStream_t stream) {
    const int grid = (n + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    const size_t smem = static_cast<size_t>(MSTEPS) * 8 * (ROWS_PER_CTA + 8) *
                        sizeof(__half);
    w4a8_gemm_decode_kernel<MSTEPS, ROWS_PER_CTA>
        <<<grid, (ROWS_PER_CTA / 16) * 32, smem, stream>>>(
            weight_codes, params, act_codes, group_sums, token_scales, out, m,
            n, k, npad);
}

}  // namespace

int w4a8_gemm(const uint8_t* weight_codes, const uint32_t* params,
              const int8_t* act_codes, const int32_t* group_sums,
              const float* token_scales, __half* out, int m, int n, int k,
              int npad, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || k % 256 != 0 || npad < n ||
        npad % 16 != 0) {
        std::fprintf(stderr,
                     "w4a8_gemm requires m,n,K,npad valid and K %% 256 == 0 "
                     "(npad >= n, multiple of 16)\n");
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (m <= 64) {
        if (m <= 8) {
            launch_w4a8_decode<1, 64>(weight_codes, params, act_codes,
                                      group_sums, token_scales, out, m, n, k,
                                      npad, stream);
        } else if (m <= 16) {
            launch_w4a8_decode<2, 64>(weight_codes, params, act_codes,
                                      group_sums, token_scales, out, m, n, k,
                                      npad, stream);
        } else if (m <= 32) {
            launch_w4a8_small<4>(weight_codes, params, act_codes, group_sums,
                                 token_scales, out, m, n, k, npad, stream);
        } else {
            launch_w4a8_decode<8, 64>(weight_codes, params, act_codes,
                                      group_sums, token_scales, out, m, n, k,
                                      npad, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        return static_cast<int>(cudaSuccess);
    }
    const int row_tiles = (n + kRows - 1) / kRows;
    const int token_tiles = (m + kTokens - 1) / kTokens;
    const int grid = row_tiles * token_tiles;
#if W4A8_WS
    w4a8_gemm_kernel_ws<<<grid, kWsThreads, kGemmSmemBytes, stream>>>(
        weight_codes, params, act_codes, group_sums, token_scales, out, m, n,
        k, npad);
#else
    w4a8_gemm_kernel<<<grid, kThreads, kGemmSmemBytes, stream>>>(
        weight_codes, params, act_codes, group_sums, token_scales, out, m, n,
        k, npad, 0, m);
#endif
    CUDA_CHECK(cudaGetLastError());
    return static_cast<int>(cudaSuccess);
}

// local may alias out (in-place reduce); peer must be a separate buffer.
// No restrict qualifiers here because out and local intentionally alias.
__global__ void w4a8_reduce_add_kernel(const __half* local,
                                      const __half* peer,
                                      __half* out, int numel, int call_id,
                                      int* __restrict__ peer_flags,
                                      int* __restrict__ own_flags, int slot,
                                      long long timeout_ns) {
    if (threadIdx.x == 0) {
        const int* fp = peer_flags + slot;
        const int* fo = own_flags + slot;
        unsigned long long start_ns = 0;
        if (timeout_ns >= 0) start_ns = clock64();
        for (;;) {
            int vp, vo;
            asm volatile("ld.global.cv.u32 %0, [%1];"
                         : "=r"(vp)
                         : "l"(fp)
                         : "memory");
            asm volatile("ld.global.cv.u32 %0, [%1];"
                         : "=r"(vo)
                         : "l"(fo)
                         : "memory");
            if (vp >= call_id && vo >= call_id) break;
            if (timeout_ns >= 0 &&
                clock64() - start_ns > (unsigned long long)timeout_ns) {
                printf("w4a8 peer flag timeout: slot=%d seq=%d\n", slot,
                       call_id);
                __trap();
            }
            __nanosleep(64);
        }
    }
    __syncthreads();
    __threadfence_system();
    const int vec = numel >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (; idx < vec; idx += stride) {
        const int64_t off = static_cast<int64_t>(idx) * 8;
        const uint4 va = *reinterpret_cast<const uint4*>(local + off);
        const uint4 vb = *reinterpret_cast<const uint4*>(peer + off);
        uint4 vo;
        const half2* pa = reinterpret_cast<const half2*>(&va);
        const half2* pb = reinterpret_cast<const half2*>(&vb);
        half2* po = reinterpret_cast<half2*>(&vo);
#pragma unroll
        for (int j = 0; j < 4; ++j) po[j] = __hadd2(pa[j], pb[j]);
        *reinterpret_cast<uint4*>(out + off) = vo;
    }
    const int rem = numel & 7;
    if (rem && blockIdx.x == 0 && threadIdx.x < rem) {
        const int i = (vec << 3) + threadIdx.x;
        out[i] = __hadd(local[i], peer[i]);
    }
}

__global__ void w4a8_signal_peer_kernel(int* own_flags,
                                       volatile int* peer_flags, int slot,
                                       int seq) {
    if (threadIdx.x == 0) {
        asm volatile("st.release.sys.global.u32 [%0], %1;"
                     :
                     : "l"(own_flags + slot), "r"(seq)
                     : "memory");
        asm volatile("st.release.sys.global.u32 [%0], %1;"
                     :
                     : "l"(peer_flags + slot), "r"(seq)
                     : "memory");
    }
}

int w4a8_gemm_pipeline_impl(
    const uint8_t* weight_codes, const uint32_t* params,
    const int8_t* act_codes, const int32_t* group_sums,
    const float* token_scales, __half* out, int m, int n, int k, int npad,
    __half* local_recv, __half* peer_dst, int* local_flags,
    volatile int* remote_flags, int base_seq, int chunk_rows, int buffer_slot,
    int local_dev, int peer_dev, cudaStream_t compute_stream,
    cudaStream_t copy_stream, bool fused) {
    if (m <= 0 || n <= 0 || k <= 0 || k % 256 != 0 || npad < n ||
        npad % 16 != 0 ||
        chunk_rows <= 0 || buffer_slot < 0 || buffer_slot >= 8) {
        std::fprintf(stderr,
                     "w4a8_gemm_pipeline requires m,n,K,npad,nchunk valid "
                     "and K %% 256 == 0 (buffer_slot in [0,8))\n");
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (fused && !fp_fused_peer_allowed()) {
        std::fprintf(stderr,
                     "w4a8_gemm_pipeline_copy is disabled without "
                     "VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED=1\n");
        return static_cast<int>(cudaErrorInvalidValue);
    }
    static constexpr int kMaxChunks = 16;
    // Avoid signed overflow in (m + chunk_rows - 1) for very large m.
    const int nchunks = (m - 1) / chunk_rows + 1;
    if (nchunks > kMaxChunks) {
        std::fprintf(stderr,
                     "w4a8_gemm_pipeline chunk count %d exceeds %d\n",
                     nchunks, kMaxChunks);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t full_bytes = static_cast<size_t>(m) * n * sizeof(__half);
    local_recv = reinterpret_cast<__half*>(
        reinterpret_cast<char*>(local_recv) + full_bytes * buffer_slot);
    peer_dst = reinterpret_cast<__half*>(
        reinterpret_cast<char*>(peer_dst) + full_bytes * buffer_slot);
    int* local_own_flags = local_flags + 64;
    static constexpr int kEventPool = 2048;
    static cudaEvent_t events[kEventPool];
    static bool events_init = false;
    if (!events_init) {
        for (int i = 0; i < kEventPool; ++i) {
            const cudaError_t event_err =
                cudaEventCreateWithFlags(&events[i], cudaEventDisableTiming);
            if (event_err != cudaSuccess) {
                for (int j = 0; j < i; ++j) {
                    cudaEventDestroy(events[j]);
                }
                std::fprintf(stderr,
                             "%s:%d: cudaEventCreateWithFlags failed: %s\n",
                             __FILE__, __LINE__, cudaGetErrorString(event_err));
                return static_cast<int>(event_err);
            }
        }
        events_init = true;
    }
    const int row_tiles = (n + kRows - 1) / kRows;
    int starts[kMaxChunks];
    int rows_a[kMaxChunks];
    int seqs[kMaxChunks];
    for (int i = 0; i < nchunks; ++i) {
        starts[i] = i * chunk_rows;
        int rows = m - starts[i];
        if (rows > chunk_rows) rows = chunk_rows;
        rows_a[i] = rows;
        seqs[i] = base_seq + i;
        const int token_tiles = (rows + kTokens - 1) / kTokens;
        const int grid = row_tiles * token_tiles;
        w4a8_gemm_kernel<<<grid, kThreads, kGemmSmemBytes, compute_stream>>>(
            weight_codes, params, act_codes, group_sums, token_scales, out, rows,
            n, k, npad, starts[i], m);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(events[seqs[i] & (kEventPool - 1)], compute_stream));
    }
    static int* host_flags = nullptr;
    static unsigned host_flag_slot = 0;
    if (fused && host_flags == nullptr) {
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_flags),
                                 16384 * sizeof(int),
                                 cudaHostAllocPortable));
    }
    for (int i = 0; i < nchunks; ++i) {
        const int64_t offset = static_cast<int64_t>(starts[i]) * n;
        const size_t bytes = static_cast<size_t>(rows_a[i]) * n * sizeof(__half);
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream, events[seqs[i] & (kEventPool - 1)], 0));
        CUDA_CHECK(cudaMemcpyPeerAsync(peer_dst + offset, peer_dev,
                                       out + offset, local_dev, bytes,
                                       copy_stream));
        if (fused) {
            const int slot = seqs[i] & 63;
            const unsigned h = host_flag_slot++ & 16383u;
            host_flags[h] = seqs[i];
            CUDA_CHECK(cudaMemcpyAsync(local_own_flags + slot, host_flags + h,
                                       sizeof(int), cudaMemcpyHostToDevice,
                                       copy_stream));
            CUDA_CHECK(cudaMemcpyPeerAsync(
                const_cast<int*>(remote_flags) + slot, peer_dev,
                local_own_flags + slot, local_dev, sizeof(int), copy_stream));
        } else {
            int slot = seqs[i] & 63;
            w4a8_signal_peer_kernel<<<1, 1, 0, copy_stream>>>(
                local_own_flags, remote_flags, slot, seqs[i]);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    if (!fused) {
        for (int i = 0; i < nchunks; ++i) {
            const int64_t offset = static_cast<int64_t>(starts[i]) * n;
            const int numel = rows_a[i] * n;
            const int vec = numel >> 3;
            int blocks = (vec + 255) / 256;
            if (blocks < 1) blocks = 1;
            if (blocks > 128) blocks = 128;
            int slot = seqs[i] & 63;
            w4a8_reduce_add_kernel<<<blocks, 256, 0, compute_stream>>>(
                out + offset, local_recv + offset, out + offset, numel, seqs[i],
                local_flags, local_own_flags, slot, kPeerFlagTimeoutNs);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    return static_cast<int>(cudaSuccess);
}

int w4a8_gemm_pipeline(
    const uint8_t* weight_codes, const uint32_t* params,
    const int8_t* act_codes, const int32_t* group_sums,
    const float* token_scales, __half* out, int m, int n, int k, int npad,
    __half* local_recv, __half* peer_dst, int* local_flags,
    volatile int* remote_flags, int base_seq, int chunk_rows, int buffer_slot,
    int local_dev, int peer_dev, cudaStream_t compute_stream,
    cudaStream_t copy_stream) {
    return w4a8_gemm_pipeline_impl(
        weight_codes, params, act_codes, group_sums, token_scales, out, m, n, k,
        npad, local_recv, peer_dst, local_flags, remote_flags, base_seq,
        chunk_rows, buffer_slot, local_dev, peer_dev, compute_stream,
        copy_stream, false);
}

int w4a8_gemm_pipeline_copy(
    const uint8_t* weight_codes, const uint32_t* params,
    const int8_t* act_codes, const int32_t* group_sums,
    const float* token_scales, __half* out, int m, int n, int k, int npad,
    __half* local_recv, __half* peer_dst, int* local_flags,
    volatile int* remote_flags, int base_seq, int chunk_rows, int buffer_slot,
    int local_dev, int peer_dev, cudaStream_t compute_stream,
    cudaStream_t copy_stream) {
    return w4a8_gemm_pipeline_impl(
        weight_codes, params, act_codes, group_sums, token_scales, out, m, n, k,
        npad, local_recv, peer_dst, local_flags, remote_flags, base_seq,
        chunk_rows, buffer_slot, local_dev, peer_dev, compute_stream,
        copy_stream, true);
}

}  // namespace muse_w4a8


extern "C" {

int muse_w4a8_padded_n(int n) { return muse_w4a8::padded_n(n); }

int muse_w4a8_repack(const void* weight_packed, const void* weight_scale,
                     const void* weight_offset, void* out_codes,
                     void* out_params, int n, int npad, int k,
                     cudaStream_t stream) {
    const int rc = muse_w4a8::repack_weights(
        static_cast<const uint8_t*>(weight_packed),
        static_cast<const __half*>(weight_scale),
        static_cast<const __half*>(weight_offset),
        static_cast<uint8_t*>(out_codes),
        static_cast<uint32_t*>(out_params), n, npad, k, stream);
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

int muse_w4a8_quantize(const void* x, void* codes, void* sums, void* scales,
                       int m, int k, cudaStream_t stream) {
    const int rc = muse_w4a8::quantize_activations(
        static_cast<const __half*>(x), static_cast<int8_t*>(codes),
        static_cast<int32_t*>(sums), static_cast<float*>(scales), m, k,
        stream);
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

int muse_w4a8_norm_quantize(const void* x, const void* w, void* codes,
                            void* sums, void* scales, int m, float eps,
                            void* stream) {
    const int rc = muse_w4a8::norm_quantize_6656(
        static_cast<const __half*>(x), static_cast<const __half*>(w),
        static_cast<int8_t*>(codes), static_cast<int32_t*>(sums),
        static_cast<float*>(scales), m, eps,
        reinterpret_cast<cudaStream_t>(stream));
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

int muse_w4a8_silu_quantize(const void* gate_up, void* codes, void* sums,
                            void* scales, int m, void* stream) {
    const int rc = muse_w4a8::silu_quantize_9984(
        static_cast<const __half*>(gate_up), static_cast<int8_t*>(codes),
        static_cast<int32_t*>(sums), static_cast<float*>(scales), m,
        reinterpret_cast<cudaStream_t>(stream));
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

int muse_w4a8_gemm(const void* weight_codes, const void* params,
                   const void* act_codes, const void* group_sums,
                   const void* token_scales, void* out, int m, int n, int k,
                   int npad, cudaStream_t stream) {
    const int rc = muse_w4a8::w4a8_gemm(
        static_cast<const uint8_t*>(weight_codes),
        static_cast<const uint32_t*>(params),
        static_cast<const int8_t*>(act_codes),
        static_cast<const int32_t*>(group_sums),
        static_cast<const float*>(token_scales), static_cast<__half*>(out), m,
        n, k, npad, stream);
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}


int muse_w4a8_gemm_pipeline(const void* weight_codes, const void* params,
                            const void* act_codes, const void* group_sums,
                            const void* token_scales, void* out, int m, int n,
                            int k, int npad, void* local_recv, void* peer_dst,
                            void* local_flags, void* remote_flags,
                            int base_seq, int chunk_rows, int buffer_slot,
                            int local_dev, int peer_dev, void* compute_stream,
                            void* copy_stream) {
    return muse_w4a8::w4a8_gemm_pipeline(
        static_cast<const uint8_t*>(weight_codes),
        static_cast<const uint32_t*>(params),
        static_cast<const int8_t*>(act_codes),
        static_cast<const int32_t*>(group_sums),
        static_cast<const float*>(token_scales), static_cast<__half*>(out), m,
        n, k, npad, static_cast<__half*>(local_recv),
        static_cast<__half*>(peer_dst), static_cast<int*>(local_flags),
        static_cast<volatile int*>(remote_flags),
        base_seq, chunk_rows, buffer_slot, local_dev, peer_dev,
        reinterpret_cast<cudaStream_t>(compute_stream),
        reinterpret_cast<cudaStream_t>(copy_stream));
}

int muse_w4a8_fused_post_attn_norm_quant(
    const void* x_local, const void* x_peer, const void* hidden,
    const void* w_post, const void* w_preff, const void* flag, int base_seq,
    int chunk_rows, void* residual_out, void* codes, void* sums, void* scales,
    int m, float eps_post, float eps_preff, void* stream) {
    const int rc = muse_w4a8::fused_post_attn_norm_quant(
        static_cast<const __half*>(x_local),
        static_cast<const __half*>(x_peer),
        static_cast<const __half*>(hidden),
        static_cast<const __half*>(w_post),
        static_cast<const __half*>(w_preff),
        static_cast<const int*>(flag), base_seq, chunk_rows,
        static_cast<__half*>(residual_out), static_cast<int8_t*>(codes),
        static_cast<int32_t*>(sums), static_cast<float*>(scales), m,
        eps_post, eps_preff, reinterpret_cast<cudaStream_t>(stream));
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

int muse_w4a8_fused_norm_residual(const void* x_local, const void* x_peer,
                                  const void* residual, const void* w,
                                  const void* flag, int base_seq,
                                  int chunk_rows, void* y, int m, float eps,
                                  void* stream) {
    const int rc = muse_w4a8::fused_norm_residual(
        static_cast<const __half*>(x_local),
        static_cast<const __half*>(x_peer),
        static_cast<const __half*>(residual), static_cast<const __half*>(w),
        static_cast<const int*>(flag), base_seq, chunk_rows,
        static_cast<__half*>(y), m, eps,
        reinterpret_cast<cudaStream_t>(stream));
    if (rc != 0) return rc;
    return static_cast<int>(cudaGetLastError());
}

int muse_w4a8_gemm_pipeline_copy(
    const void* weight_codes, const void* params, const void* act_codes,
    const void* group_sums, const void* token_scales, void* out, int m, int n,
    int k, int npad, void* local_recv, void* peer_dst, void* local_flags,
    void* remote_flags, int base_seq, int chunk_rows, int buffer_slot,
    int local_dev, int peer_dev, void* compute_stream, void* copy_stream) {
    return muse_w4a8::w4a8_gemm_pipeline_copy(
        static_cast<const uint8_t*>(weight_codes),
        static_cast<const uint32_t*>(params),
        static_cast<const int8_t*>(act_codes),
        static_cast<const int32_t*>(group_sums),
        static_cast<const float*>(token_scales), static_cast<__half*>(out), m,
        n, k, npad, static_cast<__half*>(local_recv),
        static_cast<__half*>(peer_dst), static_cast<int*>(local_flags),
        static_cast<volatile int*>(remote_flags), base_seq, chunk_rows,
        buffer_slot, local_dev, peer_dev,
        reinterpret_cast<cudaStream_t>(compute_stream),
        reinterpret_cast<cudaStream_t>(copy_stream));
}

int muse_w4a8_alloc_exchange(size_t bytes, void** out, void* handle) {
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaIpcGetMemHandle(reinterpret_cast<cudaIpcMemHandle_t*>(handle), ptr);
    if (err != cudaSuccess) { cudaFree(ptr); return static_cast<int>(err); }
    *out = ptr;
    return static_cast<int>(cudaSuccess);
}

int muse_w4a8_open_exchange(const void* handle, void** out) {
    void* ptr = nullptr;
    cudaError_t err = cudaIpcOpenMemHandle(
        &ptr, *reinterpret_cast<const cudaIpcMemHandle_t*>(handle),
        cudaIpcMemLazyEnablePeerAccess);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out = ptr;
    return static_cast<int>(cudaSuccess);
}

int muse_w4a8_enable_peer(int peer_device) {
    cudaError_t err = cudaDeviceEnablePeerAccess(peer_device, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) return 0;
    return static_cast<int>(err);
}

int muse_w4a8_zero(void* ptr, size_t bytes) {
    return static_cast<int>(cudaMemset(ptr, 0, bytes));
}

int muse_w4a8_free_exchange(void* ptr) {
    if (ptr == nullptr) return 0;
    return static_cast<int>(cudaFree(ptr));
}

int muse_w4a8_close_exchange(void* ptr) {
    if (ptr == nullptr) return 0;
    return static_cast<int>(cudaIpcCloseMemHandle(ptr));
}

}  // extern "C"
