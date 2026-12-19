// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>
#include <cuda_runtime.h>
__global__ void barrier(volatile unsigned* local, volatile unsigned* remote,
                        unsigned ticket) {
  *remote = ticket;
  __threadfence_system();
  unsigned long long t = clock64();
  while ((int)(*local - ticket) < 0) {
    __nanosleep(128);
    if (clock64() - t > 15000000000ull) asm volatile("trap;");
  }
}
__global__ void add(uint4* x, const uint4* y, int count) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= count) return;
  union {
    uint4 bits;
    half2 val[4];
  } a, b;
  a.bits = x[i];
  b.bits = y[i];
#pragma unroll
  for (int j = 0; j < 4; j++) a.val[j] = __hadd2(a.val[j], b.val[j]);
  x[i] = a.bits;
}
extern "C" int exchange(unsigned* local, unsigned* remote, uint4* x, int bytes,
                        unsigned id, cudaStream_t stream) {
  barrier<<<1, 1, 0, stream>>>(local, remote, 2 * id - 1);
  auto rc =
      cudaMemcpyAsync(remote + 64, x, bytes, cudaMemcpyDeviceToDevice, stream);
  if (rc != cudaSuccess) return rc;
  barrier<<<1, 1, 0, stream>>>(local, remote, 2 * id);
  add<<<(bytes / 16 + 255) / 256, 256, 0, stream>>>(x, (uint4*)(local + 64),
                                                    bytes / 16);
  return cudaGetLastError();
}
extern "C" int reset_flags(unsigned* p) { return cudaMemset(p, 0, 256); }
