// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>
#include <cuda_runtime.h>
// Invert Marlin's 16x64 interleave, keeping packed storage for decode.
__device__ __forceinline__ half2 pair4(unsigned word, int sh, float scale) {
  unsigned lo = (word >> sh) & 15, hi = (word >> (sh + 16)) & 15;
  // E2M1 codes 0..7 correspond to FP16 exponents biased down by 14.
  float a = __half2float(__ushort_as_half(((lo & 8) << 12) | ((lo & 7) << 9)));
  float b = __half2float(__ushort_as_half(((hi & 8) << 12) | ((hi & 7) << 9)));
  return __floats2half2_rn(a * scale, b * scale);
}
__global__ void deq(const uint4* __restrict__ w,
                    const unsigned char* __restrict__ scales,
                    const float* __restrict__ g, uint4* __restrict__ out, int n,
                    int k) {
  int col = blockIdx.x * 64 + (threadIdx.x % 64);
  int group = blockIdx.y * 4 + threadIdx.x / 64;
  int lane = col % 64;
  int base = group * n + blockIdx.x * 64;
  int perm = (lane % 8) * 8 + lane / 8;
  int si = (perm & ~3) | ((perm & 1) << 1) | ((perm & 2) >> 1);
  unsigned char s = scales[base + si];
  // Convert E4M3's exponent bias 7 to FP16's exponent bias 15.
  float scale = __half2float(__ushort_as_half((unsigned(s) + 64u) << 7)) * (*g);
  // group scale times 128, global scale times 128.
  int i = base * 2 + (lane % 8) * 16 + lane / 16;
  int sh = ((lane / 8) & 1) * 8;
  union {
    uint4 vec;
    half2 v[4];
  } a, b;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    unsigned word = reinterpret_cast<const unsigned*>(w)[i + j * 4];
    a.v[j] = pair4(word, sh, scale);
    b.v[j] = pair4(word, sh + 4, scale);
  }
  out[col * (k / 8) + group * 2] = a.vec;
  out[col * (k / 8) + group * 2 + 1] = b.vec;
}
extern "C" int unpack(const uint4* w, const unsigned char* s, const float* g,
                      uint4* out, int n, int k, cudaStream_t stream) {
  deq<<<dim3(n / 64, k / 64), 256, 0, stream>>>(w, s, g, out, n, k);
  return cudaGetLastError();
}
