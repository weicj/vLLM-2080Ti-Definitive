// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// One thread per NVFP4 block. Only decode the rows requested by this batch.
__global__ void lookup(const long long* ids, const unsigned long long* w,
                       const unsigned char* scales, const float* global,
                       uint4* y, int rows, int vocab) {
  constexpr int groups = 6656 / 16;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * groups) return;
  long long id = ids[i / groups];
  if (id < 0 || id >= vocab) id = 0;
  int idx = int(id) * groups + i % groups;
  unsigned s = scales[idx];
  unsigned magnitude = s & 127u;
  float factor = magnitude < 8
                     ? float(magnitude) / 512.f
                     : __half2float(__ushort_as_half((magnitude + 64u) << 7));
  factor *= (*global) * ((s & 128) ? -16384.f : 16384.f);
  unsigned long long codes = w[idx];
  union {
    uint4 vec;
    half data[8];
  } a;
#pragma unroll
  for (int j = 0; j < 2; j++) {
#pragma unroll
    for (int q = 0; q < 8; q++) {
      unsigned v = (codes >> (4 * (j * 8 + q))) & 15;
      float raw =
          __half2float(__ushort_as_half(((v & 8) << 12) | ((v & 7) << 9)));
      a.data[q] = __float2half_rn(raw * factor);
    }
    y[2 * i + j] = a.vec;
  }
}
extern "C" int gather_fp4(const long long* ids, const unsigned long long* w,
                          const unsigned char* s, const float* g, uint4* y,
                          int rows, int vocab, cudaStream_t stream) {
  if (rows)
    lookup<<<(rows * 416 + 255) / 256, 256, 0, stream>>>(ids, w, s, g, y, rows,
                                                         vocab);
  return cudaGetLastError();
}
