// SPDX-License-Identifier: Apache-2.0
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/Functions.h>
#include <torch/library.h>

#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>

namespace {
using namespace nvcuda;
constexpr int kHeads = 8;
constexpr int kDim = 256;
constexpr int kTile = 32;
constexpr int kSharedStride = 264;
constexpr int kThreads = 128;

// E4M3FN's finite encodings have the same layout as half after the
// exponent rebias. Keep 2^-8 in the converted value and apply it to scales.
__device__ inline half decode_fp8(uint8_t value) {
  return __ushort_as_half(((value & 0x80) << 8) | ((value & 0x7f) << 7));
}

template <typename Op>
__device__ inline float warp_reduce(float value, Op op) {
#pragma unroll
  for (int delta = 16; delta > 0; delta /= 2) {
    value = op(value, __shfl_xor_sync(0xffffffff, value, delta));
  }
  return value;
}

struct Maximum {
  __device__ float operator()(float x, float y) const { return fmaxf(x, y); }
};
struct Sum {
  __device__ float operator()(float x, float y) const { return x + y; }
};

struct alignas(32) Workspace {
  half query[16 * kSharedStride];
  union alignas(32) {
    half operands[kTile * kSharedStride];
    float products[16 * kSharedStride];
  };
  float scores[4][16 * 16];
  half probabilities[16 * kTile];
  int64_t slots[kTile];
  float maxima[kHeads];
  float totals[kHeads];
  float scales[kHeads];
};

__device__ inline void load_operand(
    half* dest, const uint8_t* source, const int64_t* slots) {
  // Each thread handles aligned four-byte slices along the head dimension.
  for (int i = threadIdx.x * 4; i < kTile * kDim; i += kThreads * 4) {
    const int64_t slot = slots[i / kDim];
    const int offset = i % kDim;
    uint32_t bytes = 0;
    if (slot >= 0) {
      bytes = *reinterpret_cast<const uint32_t*>(source + slot + offset);
    }
    const half2 pair0 = __halves2half2(decode_fp8(bytes), decode_fp8(bytes >> 8));
    const half2 pair1 = __halves2half2(decode_fp8(bytes >> 16), decode_fp8(bytes >> 24));
    reinterpret_cast<half2*>(dest + (i / kDim) * kSharedStride + offset)[0] = pair0;
    reinterpret_cast<half2*>(dest + (i / kDim) * kSharedStride + offset)[1] = pair1;
  }
}

__global__ __launch_bounds__(kThreads, 1) void qsa_wmma_kernel(
    const half* query, const uint8_t* key, const uint8_t* value,
    const int* indices, const int* pages, float* output, float* lse,
    int64_t query_row, int64_t query_head, int64_t page_stride,
    int64_t token_stride, int64_t index_stride, int page_size, int page_columns,
    int physical_pages, int topk, float score_scale, float output_scale) {
  extern __shared__ __align__(32) unsigned char shared[];
  auto& ws = *reinterpret_cast<Workspace*>(shared);
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int* chosen = indices + row * index_stride;
  const int count = min(max(chosen[topk], 0), topk);
  for (int i = tid; i < 16 * kDim; i += kThreads) {
    ws.query[(i / kDim) * kSharedStride + i % kDim] = i < kHeads * kDim
        ? query[row * query_row + (i / kDim) * query_head + i % kDim]
        : __float2half(0.0f);
  }
  if (tid < kHeads) {
    ws.maxima[tid] = -CUDART_INF_F;
    ws.totals[tid] = 0.0f;
  }
  float accum[kHeads * kDim / kThreads] = {};
  __syncthreads();

  for (int first = 0; first < count; first += kTile) {
    if (tid < kTile) {
      const int idx = first + tid < count ? chosen[first + tid] : -1;
      const int logical = max(idx, 0) / page_size;
      const int page = idx >= 0 && logical < page_columns ? pages[logical] : -1;
      ws.slots[tid] = page >= 0 && page < physical_pages
          ? page * page_stride + (idx % page_size) * token_stride : -1;
    }
    __syncthreads();
    load_operand(ws.operands, key, ws.slots);
    __syncthreads();
    if (warp < kTile / 16) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> scores;
      wmma::fill_fragment(scores, 0.0f);
#pragma unroll
      for (int dim = 0; dim < kDim; dim += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> k;
        wmma::load_matrix_sync(q, ws.query + dim, kSharedStride);
        wmma::load_matrix_sync(k, ws.operands + warp * 16 * kSharedStride + dim, kSharedStride);
        wmma::mma_sync(scores, q, k, scores);
      }
      wmma::store_matrix_sync(ws.scores[warp], scores, 16, wmma::mem_row_major);
    }
    __syncthreads();

#pragma unroll
    for (int head = warp; head < kHeads; head += 4) {
      float z0 = ws.slots[lane] >= 0
          ? ws.scores[lane / 16][head * 16 + lane % 16] * score_scale
          : -CUDART_INF_F;
      const float prior = ws.maxima[head];
      const float next = fmaxf(prior, warp_reduce(z0, Maximum{}));
      const bool any = next != -CUDART_INF_F;
      const float alpha = any ? exp2f(prior - next) : 0.0f;
      const float p0 = any ? exp2f(z0 - next) : 0.0f;
      const float sum = warp_reduce(p0, Sum{});
      ws.probabilities[head * kTile + lane] = __float2half_rn(p0);
      ws.probabilities[(head + kHeads) * kTile + lane] = __float2half(0.0f);
      if (lane == 0) {
        ws.scales[head] = alpha;
        ws.maxima[head] = next;
        ws.totals[head] = ws.totals[head] * alpha + sum;
      }
    }
    load_operand(ws.operands, value, ws.slots);
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> products[4];
#pragma unroll
    for (auto& product : products) {
      wmma::fill_fragment(product, 0.0f);
    }
#pragma unroll
    for (int p = 0; p < kTile; p += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> probabilities;
      wmma::load_matrix_sync(probabilities, ws.probabilities + p, kTile);
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v;
        const int col = warp * 64 + part * 16;
        wmma::load_matrix_sync(v, ws.operands + p * kSharedStride + col, kSharedStride);
        wmma::mma_sync(products[part], probabilities, v, products[part]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      wmma::store_matrix_sync(ws.products + warp * 64 + part * 16, products[part],
                              kSharedStride, wmma::mem_row_major);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kHeads * kDim / kThreads; ++i) {
      const int off = i * kThreads + tid;
      accum[i] = accum[i] * ws.scales[off / kDim] + ws.products[(off / kDim) * kSharedStride + off % kDim];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < kHeads * kDim / kThreads; ++i) {
    const int off = i * kThreads + tid;
    const float sum = ws.totals[off / kDim];
    output[row * kHeads * kDim + off] = sum > 0 ? output_scale * accum[i] / sum : 0;
  }
  if (tid < kHeads) {
    lse[row * kHeads + tid] = ws.totals[tid] > 0
        ? ws.maxima[tid] + log2f(ws.totals[tid]) : -CUDART_INF_F;
  }
}

std::tuple<at::Tensor, at::Tensor> launch_qsa_wmma(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& indices, const at::Tensor& table, double k_scale, double v_scale) {
  TORCH_CHECK(q.dim() == 3 && q.size(1) == kHeads && q.size(2) == kDim &&
              q.scalar_type() == at::kHalf && q.stride(2) == 1);
  TORCH_CHECK(k.dim() == 4 && k.size(2) == 1 && k.size(3) == kDim &&
              v.sizes() == k.sizes() && k.strides() == v.strides() &&
              k.scalar_type() == at::kByte && v.scalar_type() == at::kByte &&
              k.stride(3) == 1 && k.stride(0) % 4 == 0 && k.stride(1) % 4 == 0);
  TORCH_CHECK(indices.dim() == 2 && indices.size(0) == q.size(0) &&
              indices.size(1) > 1 && indices.stride(1) == 1 &&
              indices.scalar_type() == at::kInt && table.dim() == 2 &&
              table.size(0) == 1 && table.stride(1) == 1 && table.scalar_type() == at::kInt);
  TORCH_CHECK(k.device() == q.device() && v.device() == q.device() &&
              indices.device() == q.device() && table.device() == q.device());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(k.data_ptr()) % 4 == 0 &&
              reinterpret_cast<uintptr_t>(v.data_ptr()) % 4 == 0);
  const c10::cuda::CUDAGuard guard(q.device());
  auto out = at::empty(q.sizes(), q.options().dtype(at::kFloat));
  auto lse = at::empty({q.size(0), kHeads}, out.options());
  if (q.size(0) == 0) {
    return {out, lse};
  }
  static_assert(sizeof(Workspace) <= 48 * 1024);
  qsa_wmma_kernel<<<q.size(0), kThreads, sizeof(Workspace), c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(q.data_ptr<at::Half>()), k.data_ptr<uint8_t>(),
      v.data_ptr<uint8_t>(), indices.data_ptr<int>(), table.data_ptr<int>(),
      out.data_ptr<float>(), lse.data_ptr<float>(), q.stride(0), q.stride(1),
      k.stride(0), k.stride(1), indices.stride(0), k.size(1), table.size(1),
      k.size(0), indices.size(1) - 1, k_scale * 16 * 1.4426950408889634f, v_scale * 256);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(qwen4_sm75, m) {
  m.def("qsa_wmma(Tensor q, Tensor k, Tensor v, Tensor indices, Tensor pages, float k_scale, float v_scale) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(qwen4_sm75, CUDA, m) {
  m.impl("qsa_wmma", &launch_qsa_wmma);
}
