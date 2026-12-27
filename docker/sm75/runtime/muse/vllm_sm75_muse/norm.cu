// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>
#include <cuda_runtime.h>
// Muse Glimmer text layers. Keep FP32 variance, FP32 (1+weight), and
// round to FP16 before residual addition, exactly as in the original path.
__device__ __forceinline__ float inv_rms(const half2 (&x)[13], float eps) {
  __shared__ float partial[8];
  float v = 0;
#pragma unroll
  for (int j = 0; j < 13; j++) {
    float2 f = __half22float2(x[j]);
    v += f.x * f.x + f.y * f.y;
  }
#pragma unroll
  for (int i = 16; i; i /= 2) v += __shfl_xor_sync(0xffffffff, v, i);
  if ((threadIdx.x % 32) == 0) partial[threadIdx.x / 32] = v;
  __syncthreads();
  v = partial[threadIdx.x % 8];
#pragma unroll
  for (int i = 4; i; i /= 2) v += __shfl_xor_sync(0xffffffff, v, i);
  return rsqrtf(v * (1.f / 6656.f) + eps);
}
template <bool ADD>
__global__ void gemma(const half2* x, const half2* w, const half2* residual,
                      half2* y, float eps) {
  const int start = blockIdx.x * 3328 + threadIdx.x;
  half2 a[13];
#pragma unroll
  for (int j = 0; j < 13; j++) a[j] = x[start + j * 256];
  const float scale = inv_rms(a, eps);
#pragma unroll
  for (int j = 0; j < 13; j++) {
    const int off = start + j * 256;
    float2 f = __half22float2(a[j]),
           g = __half22float2(w[threadIdx.x + j * 256]);
    half2 tmp =
        __floats2half2_rn(f.x * scale * (1.f + g.x), f.y * scale * (1.f + g.y));
    if (ADD) tmp = __hadd2(tmp, residual[off]);
    y[off] = tmp;
  }
}
extern "C" int muse_norm(const half2* x, const half2* w, const half2* r,
                         half2* y, int rows, float eps, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (r)
    gemma<true><<<rows, 256, 0, stream>>>(x, w, r, y, eps);
  else
    gemma<false><<<rows, 256, 0, stream>>>(x, w, r, y, eps);
  return cudaGetLastError();
}
