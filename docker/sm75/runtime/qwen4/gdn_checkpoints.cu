// SPDX-License-Identifier: MIT
#include <torch/extension.h>

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

void check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " +
                             cudaGetErrorString(status));
  }
}

__device__ __forceinline__ float subgroup_sum_lane0(float value,
                                                    int width) {
  constexpr unsigned mask = 0xffffffffU;
  for (int offset = width / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(mask, value, offset, width);
  }
  return value;
}

__device__ __forceinline__ float subgroup_broadcast_lane0(float value,
                                                          int width) {
  return __shfl_sync(0xffffffffU, value, 0, width);
}

template <typename scalar_t, typename gate_t, typename state_t, int D, int COLS, int WIDTH>
__global__ void gdn_forward_kernel(const scalar_t* __restrict__ q,
                                   const scalar_t* __restrict__ k,
                                   const scalar_t* __restrict__ v,
                                   const gate_t* __restrict__ gate,
                                   const gate_t* __restrict__ beta,
                                   const state_t* __restrict__ initial_state,
                                   scalar_t* __restrict__ output,
                                   state_t* __restrict__ final_state,
                                   int batch,
                                   int tokens,
                                   int q_heads,
                                   int v_heads,
                                   int64_t q_stride_b,
                                   int64_t q_stride_t,
                                   int64_t q_stride_h,
                                   int64_t q_stride_d,
                                   int64_t k_stride_b,
                                   int64_t k_stride_t,
                                   int64_t k_stride_h,
                                   int64_t k_stride_d,
                                   int64_t v_stride_b,
                                   int64_t v_stride_t,
                                   int64_t v_stride_h,
                                   int64_t v_stride_d,
                                   int64_t gate_stride_b,
                                   int64_t gate_stride_t,
                                   int64_t gate_stride_h,
                                   int64_t beta_stride_b,
                                   int64_t beta_stride_t,
                                   int64_t beta_stride_h,
                                   int64_t state_stride_b,
                                   int64_t state_stride_h,
                                   int64_t state_stride_row,
                                   int64_t state_stride_col,
                                   float scale,
                                   const int32_t* cu_seqlens,
                                   int input_batch,
                                   float* checkpoints,
                                   const int64_t* checkpoint_starts,
                                   int checkpoint_interval) {
  static_assert(D % (COLS * (32 / WIDTH)) == 0);
  constexpr int subgroups_per_warp = 32 / WIDTH;
  constexpr int rows_per_lane = (D + WIDTH - 1) / WIDTH;

  const int hv = blockIdx.x;
  const int b = blockIdx.y;
  const int seq_start = cu_seqlens == nullptr ? 0 : cu_seqlens[b];
  const int seq_end = cu_seqlens == nullptr ? tokens : cu_seqlens[b + 1];
  const int seq_tokens = seq_end - seq_start;
  const int subgroup = threadIdx.x / WIDTH;
  const int lane = threadIdx.x % WIDTH;
  const int group_base =
      (blockIdx.z * blockDim.y + threadIdx.y) * subgroups_per_warp + subgroup;
  const int col_base = group_base * COLS;
  const int hq = hv / (v_heads / q_heads);
  const int input_row = input_batch == 1 ? 0 : b;
  const auto* q_start = q + input_row * q_stride_b +
      seq_start * q_stride_t + hq * q_stride_h;
  const auto* k_start = k + input_row * k_stride_b +
      seq_start * k_stride_t + hq * k_stride_h;
  const auto* v_start = v + input_row * v_stride_b +
      seq_start * v_stride_t + hv * v_stride_h;
  const auto* gate_start = gate + input_row * gate_stride_b +
      seq_start * gate_stride_t + hv * gate_stride_h;
  const auto* beta_start = beta + input_row * beta_stride_b +
      seq_start * beta_stride_t + hv * beta_stride_h;

  float state_shard[COLS][rows_per_lane];

#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    const int col = col_base + c;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      const int row = r * WIDTH + lane;
      float value = 0.0F;
      if (row < D) {
        const auto state_index =
            static_cast<int64_t>(b) * state_stride_b +
            static_cast<int64_t>(hv) * state_stride_h +
            static_cast<int64_t>(col) * state_stride_row +
            static_cast<int64_t>(row) * state_stride_col;
        value = initial_state == nullptr
                    ? 0.0F
                    : static_cast<float>(initial_state[state_index]);
      }
      state_shard[c][r] = value;
    }
  }

  // Each tile stages operands for all state columns handled by this block.
  // The recurrent state remains in registers and keeps the original FP32
  // update and reduction order.
  constexpr bool stage_inputs =
      D == 128 && WIDTH == 16 && COLS == 1 && std::is_same_v<scalar_t, at::Half>;
  constexpr int tile_tokens = stage_inputs ? 16 : 1;
  constexpr int max_block_columns = 16;
  __shared__ uint4 query_tile[stage_inputs ? tile_tokens * WIDTH : 1];
  __shared__ uint4 key_tile[stage_inputs ? tile_tokens * WIDTH : 1];
  __shared__ float value_tile[stage_inputs ? tile_tokens * max_block_columns : 1];
  __shared__ float gate_tile[tile_tokens];
  __shared__ float beta_tile[tile_tokens];

  int next_checkpoint = checkpoint_interval;
  for (int t = 0; t < seq_tokens; ++t) {
    float gate_value;
    float beta_value;
    float values[COLS] = {};
    float k_reg[rows_per_lane];
    float q_reg[rows_per_lane];
    float kv_partial[COLS] = {};

    if constexpr (stage_inputs) {
      const int slot = t % tile_tokens;
      const int block_columns = blockDim.y * subgroups_per_warp;
      if (slot == 0) {
        __syncthreads();
        const int thread = 32 * threadIdx.y + threadIdx.x;
        const int threads = 32 * blockDim.y;
        const int count = min(tile_tokens, seq_tokens - t);
        for (int index = thread; index < count * WIDTH; index += threads) {
          const int token = t + index / WIDTH;
          const int packed_lane = (index % WIDTH) * rows_per_lane;
          query_tile[index] = *reinterpret_cast<const uint4*>(
              q_start + token * q_stride_t + packed_lane);
          key_tile[index] = *reinterpret_cast<const uint4*>(
              k_start + token * k_stride_t + packed_lane);
        }
        for (int index = thread; index < count * block_columns; index += threads) {
          const int offset = index / block_columns;
          const int column = index % block_columns;
          value_tile[offset * max_block_columns + column] = static_cast<float>(
              v_start[(t + offset) * v_stride_t +
                      (blockIdx.z * block_columns + column) * v_stride_d]);
        }
        if (thread < count) {
          gate_tile[thread] = __expf(static_cast<float>(
              gate_start[(t + thread) * gate_stride_t]));
          beta_tile[thread] = static_cast<float>(
              beta_start[(t + thread) * beta_stride_t]);
        }
        __syncthreads();
      }
      gate_value = gate_tile[slot];
      beta_value = beta_tile[slot];
      const uint4 packed_q = query_tile[slot * WIDTH + lane];
      const uint4 packed_k = key_tile[slot * WIDTH + lane];
      const unsigned q_words[4] = {packed_q.x, packed_q.y, packed_q.z, packed_q.w};
      const unsigned k_words[4] = {packed_k.x, packed_k.y, packed_k.z, packed_k.w};
#pragma unroll
      for (int r = 0; r < rows_per_lane; ++r) {
        const int shift = (r % 2) * 16;
        q_reg[r] = __half2float(__ushort_as_half(q_words[r / 2] >> shift));
        k_reg[r] = __half2float(__ushort_as_half(k_words[r / 2] >> shift));
        kv_partial[0] += state_shard[0][r] * k_reg[r];
      }
      if (lane == 0) {
        const int column = threadIdx.y * subgroups_per_warp + subgroup;
        values[0] = value_tile[slot * max_block_columns + column];
      }
    } else {
      gate_value = 0.0F;
      beta_value = 0.0F;
      if (threadIdx.x == 0) {
        gate_value = __expf(static_cast<float>(gate_start[t * gate_stride_t]));
        beta_value = static_cast<float>(beta_start[t * beta_stride_t]);
      }
      gate_value = __shfl_sync(0xffffffffU, gate_value, 0);
      beta_value = __shfl_sync(0xffffffffU, beta_value, 0);
#pragma unroll
      for (int r = 0; r < rows_per_lane; ++r) {
        const int row = r * WIDTH + lane;
        q_reg[r] = row < D ? static_cast<float>(
            q_start[t * q_stride_t + row * q_stride_d]) : 0.0F;
        k_reg[r] = row < D ? static_cast<float>(
            k_start[t * k_stride_t + row * k_stride_d]) : 0.0F;
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
          kv_partial[c] += state_shard[c][r] * k_reg[r];
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
          values[c] = static_cast<float>(
              v_start[t * v_stride_t + (col_base + c) * v_stride_d]);
        }
      }
    }

    float delta[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const float kv_col = subgroup_sum_lane0(kv_partial[c], WIDTH);
      float delta_value = 0.0F;
      if (lane == 0) {
        delta_value = (values[c] - gate_value * kv_col) * beta_value;
      }
      delta[c] = subgroup_broadcast_lane0(delta_value, WIDTH);
    }

    float attn_partial[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      attn_partial[c] = 0.0F;
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        const float new_state =
            fmaf(k_reg[r], delta[c], gate_value * state_shard[c][r]);
        state_shard[c][r] = new_state;
        attn_partial[c] += new_state * q_reg[r];
      }
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      attn_partial[c] = subgroup_sum_lane0(attn_partial[c], WIDTH);
    }

    if (checkpoints != nullptr && t + 1 == next_checkpoint) {
      const int64_t checkpoint = checkpoint_starts[b] + t / checkpoint_interval;
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
          const int row = r * WIDTH + lane;
          const int col = col_base + c;
          if (row < D) {
            checkpoints[((checkpoint * v_heads + hv) * D + col) * D + row] =
                state_shard[c][r];
          }
        }
      }
      next_checkpoint += checkpoint_interval;
    }

    if (lane == 0) {
      const auto out_base =
          (((static_cast<int64_t>(input_batch == 1 ? seq_start : b * tokens) +
             t) * v_heads + hv) * D);
#pragma unroll
      for (int c = 0; c < COLS; ++c) {
        output[out_base + col_base + c] =
            static_cast<scalar_t>(attn_partial[c] * scale);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    const int col = col_base + c;
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
      const int row = r * WIDTH + lane;
      if (row < D) {
        const auto state_index =
            static_cast<int64_t>(b) * state_stride_b +
            static_cast<int64_t>(hv) * state_stride_h +
            static_cast<int64_t>(col) * state_stride_row +
            static_cast<int64_t>(row) * state_stride_col;
        final_state[state_index] = static_cast<state_t>(state_shard[c][r]);
      }
    }
  }
}

template <typename scalar_t, typename gate_t, typename state_t, int D>
void launch_gdn_forward(const scalar_t* q,
                        const scalar_t* k,
                        const scalar_t* v,
                        const gate_t* gate,
                        const gate_t* beta,
                        const state_t* initial_state,
                        scalar_t* output,
                        state_t* final_state,
                        int batch,
                        int tokens,
                        int q_heads,
                        int v_heads,
                        const torch::Tensor& q_tensor,
                        const torch::Tensor& k_tensor,
                        const torch::Tensor& v_tensor,
                        const torch::Tensor& gate_tensor,
                        const torch::Tensor& beta_tensor,
                        const torch::Tensor& final_state_tensor,
                        float scale,
                        cudaStream_t stream,
                        const int32_t* cu_seqlens = nullptr,
                        int input_batch = -1,
                        float* checkpoints = nullptr,
                        const int64_t* checkpoint_starts = nullptr,
                        int checkpoint_interval = 0) {
  constexpr int cols = D == 128 ? QWEN4_SM75_GDN_COLS : 1;
  constexpr int width = D == 128 ? 16 : 32;
  constexpr int groups_per_warp = 32 / width;
  const char* setting = std::getenv("VLLM_QWEN4_SM75_GDN_WARPS");
  const int column_groups_per_block = setting == nullptr ? 8 : std::atoi(setting);
  if (column_groups_per_block != 1 && column_groups_per_block != 2 &&
      column_groups_per_block != 4 && column_groups_per_block != 8) {
    throw std::runtime_error("Expected 1, 2, 4 or 8 GDN warps per block");
  }
  const dim3 block(32, column_groups_per_block);
  const int groups = D / cols;
  const int z = (groups + column_groups_per_block * groups_per_warp - 1) /
                (column_groups_per_block * groups_per_warp);
  const dim3 grid(v_heads, batch, z);
  gdn_forward_kernel<scalar_t, gate_t, state_t, D, cols, width>
      <<<grid, block, 0, stream>>>(q,
                                   k,
                                   v,
                                   gate,
                                   beta,
                                   initial_state,
                                   output,
                                   final_state,
                                   batch,
                                   tokens,
                                   q_heads,
                                   v_heads,
                                   q_tensor.stride(0),
                                   q_tensor.stride(1),
                                   q_tensor.stride(2),
                                   q_tensor.stride(3),
                                   k_tensor.stride(0),
                                   k_tensor.stride(1),
                                   k_tensor.stride(2),
                                   k_tensor.stride(3),
                                   v_tensor.stride(0),
                                   v_tensor.stride(1),
                                   v_tensor.stride(2),
                                   v_tensor.stride(3),
                                   gate_tensor.stride(0),
                                   gate_tensor.stride(1),
                                   gate_tensor.stride(2),
                                   beta_tensor.stride(0),
                                   beta_tensor.stride(1),
                                   beta_tensor.stride(2),
                                   final_state_tensor.stride(0),
                                   final_state_tensor.stride(1),
                                   final_state_tensor.stride(2),
                                   final_state_tensor.stride(3),
                                   scale,
                                   cu_seqlens,
                                   input_batch < 0 ? batch : input_batch,
                                   checkpoints, checkpoint_starts,
                                   checkpoint_interval);
}

void validate_tensor(const torch::Tensor& tensor,
                     const char* name,
                     int64_t dims) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == torch::kFloat32 ||
                  tensor.scalar_type() == torch::kFloat16,
              name,
              " must be float16 or float32");
  TORCH_CHECK(tensor.dim() == dims, name, " has wrong rank");
}

}  // namespace

std::vector<torch::Tensor> gdn_forward_impl(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor gate,
    torch::Tensor beta,
    c10::optional<torch::Tensor> initial_state,
    double scale,
    c10::optional<torch::Tensor> cu_seqlens,
    c10::optional<torch::Tensor> checkpoints = c10::nullopt,
    c10::optional<torch::Tensor> checkpoint_starts = c10::nullopt,
    int checkpoint_interval = 0) {
  validate_tensor(q, "q", 4);
  validate_tensor(k, "k", 4);
  validate_tensor(v, "v", 4);
  validate_tensor(gate, "gate", 3);
  validate_tensor(beta, "beta", 3);
  TORCH_CHECK(k.scalar_type() == q.scalar_type() &&
                  v.scalar_type() == q.scalar_type(),
              "q, k, and v must have the same dtype");
  TORCH_CHECK(beta.scalar_type() == gate.scalar_type(),
              "gate and beta must have the same dtype");

  TORCH_CHECK(q.sizes() == k.sizes(), "q and k must have the same shape");
  const int input_batch = static_cast<int>(q.size(0));
  const int tokens = static_cast<int>(q.size(1));
  const int q_heads = static_cast<int>(q.size(2));
  const int dim = static_cast<int>(q.size(3));
  const int v_heads = static_cast<int>(v.size(2));
  torch::Tensor offsets;
  const bool ragged = cu_seqlens.has_value() && cu_seqlens.value().defined();
  if (ragged) {
    offsets = cu_seqlens.value();
    TORCH_CHECK(offsets.is_cuda(), "cu_seqlens must be a CUDA tensor");
    TORCH_CHECK(offsets.scalar_type() == torch::kInt32,
                "cu_seqlens must be int32");
    TORCH_CHECK(offsets.dim() == 1 && offsets.size(0) >= 2,
                "cu_seqlens must have shape [batch + 1]");
    TORCH_CHECK(input_batch == 1,
                "packed varlen inputs must have batch dimension 1");
  }
  const int batch = ragged ? static_cast<int>(offsets.size(0) - 1)
                           : input_batch;
  TORCH_CHECK(v.size(0) == input_batch && v.size(1) == tokens &&
                  v.size(3) == dim,
              "v must have shape [B, T, Hv, D] matching q/k");
  TORCH_CHECK(gate.size(0) == input_batch && gate.size(1) == tokens &&
                  gate.size(2) == v_heads,
              "gate must have shape [B, T, Hv]");
  TORCH_CHECK(beta.sizes() == gate.sizes(),
              "beta must have the same shape as gate");
  TORCH_CHECK(v_heads % q_heads == 0, "Hv must be divisible by Hq");
  TORCH_CHECK(dim == 16 || dim == 32 || dim == 64 || dim == 128,
              "D must be one of 16, 32, 64, or 128");

  float* checkpoints_ptr = nullptr;
  const int64_t* checkpoint_starts_ptr = nullptr;
  if (checkpoints.has_value()) {
    const auto& states = checkpoints.value();
    TORCH_CHECK(ragged && checkpoint_starts.has_value() && checkpoint_interval > 0);
    const auto& starts = checkpoint_starts.value();
    TORCH_CHECK(states.device() == q.device() && states.is_contiguous() &&
                states.scalar_type() == torch::kFloat32 && states.dim() == 4 &&
                states.size(1) == v_heads && states.size(2) == dim &&
                states.size(3) == dim, "invalid GDN checkpoint buffer");
    TORCH_CHECK(starts.device() == q.device() && starts.is_contiguous() &&
                starts.scalar_type() == torch::kInt64 && starts.dim() == 1 &&
                starts.size(0) == batch + 1, "invalid GDN checkpoint offsets");
    checkpoints_ptr = states.data_ptr<float>();
    checkpoint_starts_ptr = starts.data_ptr<int64_t>();
  }

  torch::Tensor h0;
  if (initial_state.has_value() && initial_state.value().defined()) {
    h0 = initial_state.value();
    validate_tensor(h0, "initial_state", 4);
    TORCH_CHECK(h0.size(0) == batch && h0.size(1) == v_heads &&
                    h0.size(2) == dim && h0.size(3) == dim,
                "initial_state must have shape [B, Hv, D, D]");
  }

#if QWEN4_SM75_GDN_COLS == 1
  if (dim == 128 && q.scalar_type() == torch::kFloat16) {
    // Pack the eight rows used by a lane into one aligned 16-byte load.
    q = q.reshape({input_batch, tokens, q_heads, 8, 16})
            .transpose(-1, -2).contiguous().flatten(-2);
    k = k.reshape({input_batch, tokens, q_heads, 8, 16})
            .transpose(-1, -2).contiguous().flatten(-2);
  }
#endif

  auto output = torch::empty({input_batch, tokens, v_heads, dim}, q.options());
  auto final_state = h0.defined()
                         ? h0
                         : torch::empty({batch, v_heads, dim, dim}, q.options());

  const auto stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();
  const int32_t* offsets_ptr = ragged ? offsets.data_ptr<int32_t>() : nullptr;
  AT_DISPATCH_FLOATING_TYPES_AND_HALF(q.scalar_type(), "gdn_forward_data", [&] {
    using data_t = scalar_t;
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(gate.scalar_type(), "gdn_forward_gate", [&] {
      using gate_scalar_t = scalar_t;
      const auto state_type = h0.defined() ? h0.scalar_type() : q.scalar_type();
      AT_DISPATCH_FLOATING_TYPES_AND_HALF(state_type, "gdn_forward_state", [&] {
        using state_scalar_t = scalar_t;
        const state_scalar_t* initial_ptr =
            h0.defined() ? h0.data_ptr<state_scalar_t>() : nullptr;
        switch (dim) {
          case 16:
            launch_gdn_forward<data_t, gate_scalar_t, state_scalar_t, 16>(
                q.data_ptr<data_t>(),
                k.data_ptr<data_t>(),
                v.data_ptr<data_t>(),
                gate.data_ptr<gate_scalar_t>(),
                beta.data_ptr<gate_scalar_t>(),
                initial_ptr,
                output.data_ptr<data_t>(),
                final_state.data_ptr<state_scalar_t>(),
                batch,
                tokens,
                q_heads,
                v_heads,
                q,
                k,
                v,
                gate,
                beta,
                final_state,
                static_cast<float>(scale),
                stream,
                offsets_ptr,
                input_batch, checkpoints_ptr, checkpoint_starts_ptr,
                checkpoint_interval);
            break;
          case 32:
            launch_gdn_forward<data_t, gate_scalar_t, state_scalar_t, 32>(
                q.data_ptr<data_t>(),
                k.data_ptr<data_t>(),
                v.data_ptr<data_t>(),
                gate.data_ptr<gate_scalar_t>(),
                beta.data_ptr<gate_scalar_t>(),
                initial_ptr,
                output.data_ptr<data_t>(),
                final_state.data_ptr<state_scalar_t>(),
                batch,
                tokens,
                q_heads,
                v_heads,
                q,
                k,
                v,
                gate,
                beta,
                final_state,
                static_cast<float>(scale),
                stream,
                offsets_ptr,
                input_batch, checkpoints_ptr, checkpoint_starts_ptr,
                checkpoint_interval);
            break;
          case 64:
            launch_gdn_forward<data_t, gate_scalar_t, state_scalar_t, 64>(
                q.data_ptr<data_t>(),
                k.data_ptr<data_t>(),
                v.data_ptr<data_t>(),
                gate.data_ptr<gate_scalar_t>(),
                beta.data_ptr<gate_scalar_t>(),
                initial_ptr,
                output.data_ptr<data_t>(),
                final_state.data_ptr<state_scalar_t>(),
                batch,
                tokens,
                q_heads,
                v_heads,
                q,
                k,
                v,
                gate,
                beta,
                final_state,
                static_cast<float>(scale),
                stream,
                offsets_ptr,
                input_batch, checkpoints_ptr, checkpoint_starts_ptr,
                checkpoint_interval);
            break;
          case 128:
            launch_gdn_forward<data_t, gate_scalar_t, state_scalar_t, 128>(
                q.data_ptr<data_t>(),
                k.data_ptr<data_t>(),
                v.data_ptr<data_t>(),
                gate.data_ptr<gate_scalar_t>(),
                beta.data_ptr<gate_scalar_t>(),
                initial_ptr,
                output.data_ptr<data_t>(),
                final_state.data_ptr<state_scalar_t>(),
                batch,
                tokens,
                q_heads,
                v_heads,
                q,
                k,
                v,
                gate,
                beta,
                final_state,
                static_cast<float>(scale),
                stream,
                offsets_ptr,
                input_batch, checkpoints_ptr, checkpoint_starts_ptr,
                checkpoint_interval);
            break;
        }
      });
    });
  });
  check_cuda(cudaGetLastError(), "gdn_forward launch");
  return {output, final_state};
}

std::vector<torch::Tensor> gdn_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor gate,
    torch::Tensor beta,
    c10::optional<torch::Tensor> initial_state,
    double scale) {
  return gdn_forward_impl(
      q, k, v, gate, beta, initial_state, scale, c10::nullopt);
}

std::vector<torch::Tensor> gdn_forward_varlen(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor gate,
    torch::Tensor beta,
    c10::optional<torch::Tensor> initial_state,
    double scale,
    torch::Tensor cu_seqlens) {
  return gdn_forward_impl(
      q, k, v, gate, beta, initial_state, scale, cu_seqlens);
}

std::vector<torch::Tensor> gdn_forward_varlen_checkpoints(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor gate, torch::Tensor beta, torch::Tensor initial_state,
    double scale, torch::Tensor cu_seqlens, torch::Tensor checkpoints,
    torch::Tensor checkpoint_starts, int checkpoint_interval) {
  return gdn_forward_impl(q, k, v, gate, beta, initial_state, scale,
                          cu_seqlens, checkpoints, checkpoint_starts,
                          checkpoint_interval);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdn_forward_varlen_checkpoints", &gdn_forward_varlen_checkpoints);
  m.def("gdn_forward", &gdn_forward, "SM70/SM75 legacy GDN forward");
  m.def("gdn_forward_varlen",
        &gdn_forward_varlen,
        "SM70/SM75 legacy packed-varlen GDN forward");
}
