// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
// One transposed 64-row page per step. Permute K and V for direct m16n8k8
// loads. Input layout [physical block, token within block, 128], K/V views
// interleaved.
__global__ void repack(const half* k, const half* v, const int* pages,
                       unsigned* w, int pageStride, int rowStride, int n) {
  int p = blockIdx.x, i = threadIdx.x;
  int base = pages[p] * pageStride;
  int r = i >> 2, pair = i & 3;
  int d = blockIdx.y * 8;
  __shared__ half tile[64][10];
  const half2 val =
      p * 64 + r < n ? *(const half2*)(v + base + r * rowStride + d + pair * 2)
                     : __float2half2_rn(0.f);
  int j = (((blockIdx.y * 2 + (r >> 5)) * 32 + (r % 8) * 4 + pair) * 4 +
           (r % 32) / 8);
  w[p * 8192 + j] =
      p * 64 + r < n
          ? *(const unsigned*)(k + base + r * rowStride + d + pair * 2)
          : 0;
  *(half2*)(&tile[r][pair * 2]) = val;
  __syncthreads();
  int row = (i >> 5) * 8 + pair * 2, col = (i >> 2) & 7;
  int off = ((blockIdx.y >> 2) * 32 + (i % 32)) * 4 + (blockIdx.y % 4);
#pragma unroll
  for (int a = 0; a < 1; a++) {
    int t = row + a * 32;
    __half2 z = __halves2half2(tile[t][col], tile[t + 1][col]);
    w[p * 8192 + 4096 + (t / 8) * 512 + off] = *(unsigned*)&z;
  }
}
__device__ __forceinline__ void mma(float* c, unsigned a, unsigned b,
                                    unsigned d) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a), "r"(b), "r"(d));
}
__device__ __forceinline__ unsigned hpair(float u, float v) {
  __half2 w = __floats2half2_rn(u, v);
  return *(unsigned*)&w;
}
__device__ __forceinline__ float groupmax(float f) {
  f = fmaxf(f, __shfl_xor_sync(0xffffffff, f, 1));
  return fmaxf(f, __shfl_xor_sync(0xffffffff, f, 2));
}
__device__ __forceinline__ float groupsum(float f) {
  f += __shfl_xor_sync(0xffffffff, f, 1);
  return f + __shfl_xor_sync(0xffffffff, f, 2);
}
__device__ __forceinline__ void mm16(unsigned* c, unsigned a, unsigned b,
                                     unsigned d) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
      "{%0,%1},{%2,%3},{%4},{%0,%1};"
      : "+r"(c[0]), "+r"(c[1])
      : "r"(a), "r"(b), "r"(d));
}
template <int W, int OPT>
__global__ void attn(const half* __restrict__ q, const uint4* __restrict__ w,
                     half* __restrict__ out, int m, int n, int qs, int os,
                     float scale) {
  const int lane = threadIdx.x % 32, tok = blockIdx.x * W + threadIdx.x / 32;
  if (tok >= m) return;
  int limit = n - m + tok + 1;
  float acc[16][4] = {}, mx[2] = {-1e20f, -1e20f}, sums[2] = {};
  unsigned qa[16][2];
#pragma unroll
  for (int d = 0; d < 16; d++) {
    const half* a = q + tok * qs + lane / 4 * 128 + 2 * (lane % 4) + d * 8;
    qa[d][0] = *(const unsigned*)a;
    qa[d][1] = *(const unsigned*)(a + 1024);
  }
  for (int page = 0; page < (limit + 63) / 64; page++) {
    const uint4* ptr = w + page * 2048 + lane;
    float s[8][4] = {};
    unsigned sh[8][2] = {};
#pragma unroll
    for (int d = 0; d < 16; d++) {
#pragma unroll
      for (int j = 0; j < 2; j++) {
        uint4 kv = ptr[(d * 2 + j) * 32];
#pragma unroll
        for (int t = 0; t < 4; t++) {
          if constexpr (OPT & 1)
            mm16(sh[j * 4 + t], qa[d][0], qa[d][1], ((unsigned*)&kv)[t]);
          else
            mma(s[j * 4 + t], qa[d][0], qa[d][1], ((unsigned*)&kv)[t]);
        }
      }
    }
    if constexpr (OPT & 1) {
#pragma unroll
      for (int t = 0; t < 8; t++) {
#pragma unroll
        for (int r = 0; r < 4; r++) s[t][r] = __half2float(((half*)&sh[t])[r]);
      }
    }
    if ((page + 1) * 64 > limit) {
#pragma unroll
      for (int t = 0; t < 8; t++) {
        int idx = page * 64 + t * 8 + (lane % 4) * 2;
        if (idx >= limit) s[t][0] = s[t][2] = -1e20f;
        if (idx + 1 >= limit) s[t][1] = s[t][3] = -1e20f;
      }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
      float b = mx[r];
#pragma unroll
      for (int j = 0; j < 8; j++)
        b = fmaxf(b, fmaxf(s[j][2 * r], s[j][2 * r + 1]));
      if constexpr (OPT & 2) {
        if (!__any_sync(0xffffffff, b > mx[r])) continue;
      }
      b = groupmax(b);

      float f = exp2f((mx[r] - b) * scale);
      sums[r] *= f;
#pragma unroll
      for (int j = 0; j < 16; j++) {
        acc[j][2 * r] *= f;
        acc[j][2 * r + 1] *= f;
      }
      mx[r] = b;
    }
    float tmp[4] = {};
    unsigned p[8][2];
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int r = 0; r < 4; r++) {
        s[j][r] = exp2f(s[j][r] * scale - mx[r / 2] * scale);
        tmp[r] += s[j][r];
      }
      p[j][0] = hpair(s[j][0], s[j][1]);
      p[j][1] = hpair(s[j][2], s[j][3]);
    }
    sums[0] += tmp[0] + tmp[1];
    sums[1] += tmp[2] + tmp[3];
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int d = 0; d < 4; d++) {
        uint4 kv = ptr[1024 + (j * 4 + d) * 32];
#pragma unroll
        for (int t = 0; t < 4; t++)
          mma(acc[d * 4 + t], p[j][0], p[j][1], ((unsigned*)&kv)[t]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    float inv = 1.0f / groupsum(sums[r]);
#pragma unroll
    for (int j = 0; j < 16; j++) {
      half* a =
          out + tok * os + (lane / 4 + 8 * r) * 128 + 2 * (lane % 4) + j * 8;
      *(unsigned*)a = hpair(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
    }
  }
}
extern "C" int launch(const half* q, const half* k, const half* v,
                      const int* pages, unsigned* w, half* o, int ps, int rs,
                      int m, int n, int qs, int os, float scale, int mode,
                      cudaStream_t st) {
  repack<<<dim3((n + 63) / 64, 16), 256, 0, st>>>(k, v, pages, w, ps, rs, n);
  // Mode 6 retains FP32 QK accumulation; mode 7 trades precision for
  // throughput.
  if (mode == 6) {
    attn<4, 2><<<(m + 3) / 4, 128, 0, st>>>(q, (const uint4*)w, o, m, n, qs, os,
                                            scale * 1.44269504f);
  } else if (mode == 7) {
    attn<4, 3><<<(m + 3) / 4, 128, 0, st>>>(q, (const uint4*)w, o, m, n, qs, os,
                                            scale * 1.44269504f);
  } else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}
