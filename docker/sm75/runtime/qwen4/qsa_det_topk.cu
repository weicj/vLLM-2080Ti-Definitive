// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Deterministic canonicalization for QSA indexer top-k selection.
//
// The existing persistent_topk kernel assigns output slots and boundary ties
// using shared-memory atomics, so its output order (and, for equal scores, the
// selected subset) is nondeterministic.  QSA sparse attention consumes the
// selected indices in row order, which makes FP32 accumulation order (and tie
// sets) depend on thread scheduling.  This extension canonicalizes a kernel
// result in place with a single deterministic CUDA kernel:
//   * rows with visible_blocks <= block_topk are left untouched (the kernel's
//     no-eviction path is already deterministic and all blocks fit);
//   * eviction rows keep every block strictly above the k-th largest score,
//     fill remaining slots with the lowest block indices equal to the
//     threshold, and write all selected block indices in ascending order.
//   * failure rows (eviction rows whose upstream top-k output does not contain
//     K valid in-range entries, or contains a NaN score) deterministically
//     write -1 to all K output slots instead of leaving stale data.  +/-Inf
//     are valid scores and are canonicalized like finite values.
// No host synchronization, dynamic output shape, or atomics are used, so the
// op is safe inside CUDA graph capture/replay.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cmath>

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float warp_min(float v) {
  for (int off = 16; off > 0; off >>= 1) {
    v = fminf(v, __shfl_down_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ int warp_sum(int v) {
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ int warp_incl_sum(int v) {
  const int lane = threadIdx.x & 31;
  for (int off = 1; off < 32; off <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, v, off);
    if (lane >= off) v += n;
  }
  return v;
}

__global__ void canonicalize_topk_kernel(
    const float* __restrict__ logits,
    const int* __restrict__ visible,
    int* __restrict__ indices,
    int rows,
    int width,
    int K,
    int logits_stride,
    int idx_stride) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  int vis = visible[row];
  if (vis <= K) return;  // no eviction: kernel trivial path is deterministic
  if (vis > width) vis = width;
  if (vis <= K) return;

  const float* __restrict__ L =
      logits + static_cast<long long>(row) * logits_stride;
  int* __restrict__ out =
      indices + static_cast<long long>(row) * idx_stride;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  constexpr int kWarps = kThreads / 32;

  __shared__ float s_min[kWarps];
  __shared__ int s_valid_warp[kWarps];
  __shared__ int s_nan_warp[kWarps];
  __shared__ int s_valid_count;
  __shared__ int s_nan_count;
  __shared__ int s_above_warp[kWarps];
  __shared__ int s_above_count;
  __shared__ int s_eq_tot[kWarps];
  __shared__ int s_sel_tot[kWarps];
  __shared__ int s_eq_total;
  __shared__ int s_sel_total;

  // 1) Recover the k-th largest value (threshold) from the kernel's selected
  //    entries.  The selected minimum equals the boundary score regardless of
  //    which tied subset the atomic kernel happened to write.  Also validate
  //    the upstream output: an eviction row must have exactly K valid in-range
  //    selected entries and no NaN among their scores.
  float local_min = INFINITY;
  int local_valid = 0;
  int local_nan = 0;
  for (int j = tid; j < K; j += kThreads) {
    const int idx = out[j];
    if (idx >= 0 && idx < vis) {
      ++local_valid;
      const float score = L[idx];
      if (score != score) ++local_nan;
      local_min = fminf(local_min, score);
    }
  }
  local_min = warp_min(local_min);
  local_valid = warp_sum(local_valid);
  local_nan = warp_sum(local_nan);
  if (lane == 0) {
    s_min[wid] = local_min;
    s_valid_warp[wid] = local_valid;
    s_nan_warp[wid] = local_nan;
  }
  __syncthreads();
  if (wid == 0) {
    float v = lane < kWarps ? s_min[lane] : INFINITY;
    int vc = lane < kWarps ? s_valid_warp[lane] : 0;
    int nc = lane < kWarps ? s_nan_warp[lane] : 0;
    v = warp_min(v);
    vc = warp_sum(vc);
    nc = warp_sum(nc);
    if (lane == 0) {
      s_min[0] = v;
      s_valid_count = vc;
      s_nan_count = nc;
    }
  }
  __syncthreads();
  if (s_valid_count != K || s_nan_count != 0) {
    for (int j = tid; j < K; j += kThreads) out[j] = -1;
    return;
  }
  const float threshold = s_min[0];

  // 2) Count selected entries strictly above the threshold from the kernel's
  //    selected entries (top-k must include all strictly larger values).  This
  //    avoids an extra full-width scan of the logits before writing output.
  int local_above = 0;
  for (int j = tid; j < K; j += kThreads) {
    const int idx = out[j];
    if (idx >= 0 && idx < vis && L[idx] > threshold) {
      ++local_above;
    }
  }
  local_above = warp_sum(local_above);
  if (lane == 0) s_above_warp[wid] = local_above;
  __syncthreads();
  if (wid == 0) {
    int v = lane < kWarps ? s_above_warp[lane] : 0;
    v = warp_sum(v);
    // Keep the total in a dedicated scalar.  Reusing s_eq_tot[0] here is a
    // race: the tiled loop below overwrites s_eq_tot[0] from warp 0 lane 31
    // while other warps may still be reading the old total.
    if (lane == 0) s_above_count = v;
  }
  __syncthreads();
  const int above_count = s_above_count;
  int remaining = K - above_count;
  if (remaining < 0) remaining = 0;

  // 3) Scan columns in ascending index order and write selected indices in
  //    ascending order.  Tiles are processed sequentially so no atomics are
  //    needed for output positions; prefix counts inside each tile are warp
  //    scans (all threads participate in every __syncthreads).
  //    Shared reuse is barrier-separated.  The final per-tile barrier below
  //    (after the output writes) orders all reads of s_eq_tot, s_sel_tot,
  //    s_eq_total and s_sel_total before the next tile's writes: s_eq_tot is
  //    read after the first prefix barrier and rewritten after the final
  //    barrier plus the next tile's first barrier; s_sel_tot is read after the
  //    second prefix barrier and rewritten after the final barrier plus the
  //    next tile's first two barriers; s_eq_total/s_sel_total are read after
  //    the final barrier and rewritten after the next tile's first/second
  //    prefix barriers respectively.
  int eq_seen = 0;
  int out_pos = 0;
  for (int base = 0; base < vis; base += kThreads) {
    const int col = base + tid;
    const bool valid = col < vis;
    const float v = valid ? L[col] : -INFINITY;
    const int eq_flag = (valid && v == threshold) ? 1 : 0;

    const int eq_incl = warp_incl_sum(eq_flag);
    if (lane == 31) s_eq_tot[wid] = eq_incl;
    __syncthreads();
    if (tid == 0) {
      int run = 0;
      for (int w = 0; w < kWarps; ++w) {
        int t = s_eq_tot[w];
        s_eq_tot[w] = run;
        run += t;
      }
      s_eq_total = run;
    }
    __syncthreads();
    const int eq_rank = eq_seen + (eq_incl - eq_flag) + s_eq_tot[wid];

    const int sel_flag =
        (valid && (v > threshold || (v == threshold && eq_rank < remaining)))
            ? 1
            : 0;
    const int sel_incl = warp_incl_sum(sel_flag);
    if (lane == 31) s_sel_tot[wid] = sel_incl;
    __syncthreads();
    if (tid == 0) {
      int run = 0;
      for (int w = 0; w < kWarps; ++w) {
        int t = s_sel_tot[w];
        s_sel_tot[w] = run;
        run += t;
      }
      s_sel_total = run;
    }
    __syncthreads();
    if (sel_flag) {
      const int pos = out_pos + (sel_incl - 1) + s_sel_tot[wid];
      if (pos >= 0 && pos < K) out[pos] = col;
    }
    __syncthreads();
    eq_seen += s_eq_total;
    out_pos += s_sel_total;
  }
  // Defensive: a valid row must produce exactly K output slots.  If duplicate
  // or otherwise inconsistent upstream entries made the scan fill fewer/more,
  // do not leave a partially stale row behind.
  if (out_pos != K) {
    for (int j = tid; j < K; j += kThreads) out[j] = -1;
  }
}

void canonicalize_topk(
    torch::Tensor logits,
    torch::Tensor visible,
    torch::Tensor indices,
    int64_t block_topk) {
  TORCH_CHECK(logits.is_cuda() && visible.is_cuda() && indices.is_cuda(),
              "canonicalize_topk requires CUDA tensors");
  TORCH_CHECK(logits.dim() == 2 && visible.dim() == 1 && indices.dim() == 2,
              "invalid tensor ranks");
  TORCH_CHECK(logits.scalar_type() == torch::kFloat32 &&
                  visible.scalar_type() == torch::kInt32 &&
                  indices.scalar_type() == torch::kInt32,
              "unexpected tensor dtypes");
  TORCH_CHECK(visible.is_contiguous(), "visible must be contiguous");
  TORCH_CHECK(logits.stride(1) == 1, "logits rows must be contiguous");
  TORCH_CHECK(indices.stride(1) == 1, "indices rows must be contiguous");
  TORCH_CHECK(logits.size(0) == visible.size(0) &&
                  logits.size(0) == indices.size(0),
              "row count mismatch");
  TORCH_CHECK(indices.size(1) == block_topk, "block_topk mismatch");
  const int rows = static_cast<int>(logits.size(0));
  const int width = static_cast<int>(logits.size(1));
  if (rows == 0) return;
  const int64_t logits_stride = logits.stride(0);
  const int64_t idx_stride = indices.stride(0);
  TORCH_CHECK(logits_stride <= INT_MAX && idx_stride <= INT_MAX,
              "stride overflow");
  auto stream = c10::cuda::getCurrentCUDAStream();
  canonicalize_topk_kernel<<<rows, kThreads, 0, stream>>>(
      logits.data_ptr<float>(),
      visible.data_ptr<int>(),
      indices.data_ptr<int>(),
      rows,
      width,
      static_cast<int>(block_topk),
      static_cast<int>(logits_stride),
      static_cast<int>(idx_stride));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // Keep this ABI contract in sync with _QSA_DET_TOPK_API_* in
  // qsa_indexer_det_topk.py; the loader rejects stale/legacy .so builds even
  // if they happen to expose a canonicalize_topk attribute.
  m.attr("API_VERSION") = 2;
  m.attr("API_CONTRACT") = "qsa_det_topk.v2";
  m.attr("FAILURE_SENTINEL") = -1;
  m.attr("SUPPORTS_FAILURE_SENTINEL") = true;
  m.def("canonicalize_topk", &canonicalize_topk,
        "Canonicalize QSA top-k block indices deterministically in place");
}
