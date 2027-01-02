// SPDX-License-Identifier: Apache-2.0
// CUDA kernel contributed by cghgoe in weicj/vLLM-2080Ti-Definitive#279.
// qsa_attn_sm75.cu — Phase 2: native SM75 (Turing) WMMA replacement for
// _qsa_sparse_paged_gqa_splitk_kernel (the Triton sm_75 backend emits zero
// mma.sync here; the shipped kernel runs as FP32 FMA).
//
// Semantics mirror vllm/models/qwen4_exp/nvidia/ops/qsa.py exactly:
//   * exp2-based online softmax with score_scale = softmax_scale * log2(e)
//   * invalid columns masked to -1e20; probabilities zeroed for invalid
//   * fp32 accumulators; K/V dequantized to fp16 (uint8 bytes via a CPU-built
//     256-entry LUT that reproduces _maybe_dequant's bit decode x * 2^-8
//     exactly, including the +-480-after-host-scale NaN-code convention)
//   * epilogue precision order: acc*inv_normalizer -> fp16 round-trip ->
//     fp32 * sigmoid(gate) -> store (non-LSE, NUM_SPLITS==1)
//   * NUM_SPLITS>1 writes fp32 partial_output [splits,rows,heads,256] and
//     partial_lse [splits,rows,heads] with partial_row=(split*rows+row),
//     consumable by the existing Triton _qsa_merge_splitk_kernel unchanged.
//
// Kernel design (operator spec):
//   grid = (num_rows, num_kv_heads, num_splits); block = 128 threads (4 warps)
//   BLOCK_N = 32, HEAD_DIM = 256, BLOCK_M = 8 (GROUP_SIZE <= 8, masked)
//   smem ~26 KB: Q_smem[8][264], KV_smem[32][264] (K/V time-shared),
//   scratch[4][8][32] fp32 (per-warp; QK partials then PV block output),
//   P_smem[8][32] half, lut[256] half (fp8), alpha/max/norm/valid smem.
//   Per tile (BLOCK_N=32):
//     1. 128 threads gather 32 tokens' K via indices+block_table (uint8 -> LUT)
//     2. WMMA Q@K^T: each warp owns a 64-dim segment (4x m8n32k16, A row_major
//        ldm=264, B col_major ldm=264 -> zero transpose), result to scratch[warp]
//     3. online softmax: warp w owns rows 2w/2w+1, lane owns column n; sums the
//        4 scratch partials, *score_scale, masks, shfl_xor row max/sum, updates
//        max/normalizer, writes alpha_smem + P_smem (half)
//     4. gather V over KV_smem (same 32 tokens)
//     5. WMMA P@V: warp w owns output blocks 2w/2w+1 (dims 64w..64w+63;
//        2x m8n32k16 each, A row_major ldm=32, B row_major ldm=264), per-block
//        store to scratch[warp], __syncwarp, then per-thread register update
//        acc_reg[blk][m] = acc_reg[blk][m]*alpha_smem[m] + scratch[warp][m][lane]
//        (thread (w,lane) owns all 8 rows x dims {64w+lane, 64w+32+lane}:
//        16 fp32 registers, bank-conflict-free, zero cross-warp sync)
//   Epilogue matches the Triton kernel for NUM_SPLITS==1 (RETURN_LSE and
//   output_gate variants) and NUM_SPLITS>1 (partials for the Triton merge).
//
#include <torch/extension.h>
#include <cstdint>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#define QSA_BLOCK_M 8
#define QSA_BLOCK_N 32
#define QSA_HEAD_DIM 256
#define QSA_STRIDE 264  // 256 + 8 padding halfs; 528 B rows = 33 * 16 B (aligned)

namespace {

using namespace nvcuda::wmma;

__device__ __forceinline__ float shfl_xor_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float shfl_xor_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

struct GatherCtx {
    const void* cache;             // uint8 (fp8) or half K/V cache
    const half* lut;               // smem LUT (fp8 only)
    unsigned char* valid_smem;     // [32]
    half (*kv_smem)[QSA_STRIDE];   // [32][264]
    const int* indices;            // [rows, TOPK+1] int32
    long long stride_indices_row;
    const int* block_table;        // [num_requests, PAGE_TABLE_WIDTH] int32
    long long stride_table_req;
    int row;
    int tile;
    int TOPK;
    int PAGE_SIZE;
    int PAGE_TABLE_WIDTH;
    int num_cache_blocks;
    long long stride_block;
    long long stride_token;
    long long stride_head;
    int kv_head;
    int safe_request;
    bool valid_request;
};

// Gather one BLOCK_N=32 token tile of K (or V) into KV_smem.
// Thread tid owns token n = tid/4 and dims d0 = (tid%4)*64 .. d0+63.
// Invalid tokens are zero-filled (Triton `other=0.0`); validity is recorded
// in valid_smem for the softmax mask. Vectorized 16 B accesses require the
// cache strides to be 16 B multiples (checked host-side).
template <int KV_FORMAT>
__device__ __forceinline__ void gather_kv_tile(const GatherCtx& ctx, int tid) {
    const int n = tid >> 2;
    const int d0 = (tid & 3) * 64;
    const int column = ctx.tile * QSA_BLOCK_N + n;

    int logical_token = -1;
    if (column < ctx.TOPK) {
        logical_token = ctx.indices[(long long)ctx.row * ctx.stride_indices_row + column];
    }
    const int safe_token = max(logical_token, 0);
    const int logical_page = safe_token / ctx.PAGE_SIZE;
    const int page_offset = safe_token % ctx.PAGE_SIZE;
    bool valid = ctx.valid_request && (logical_token >= 0) &&
                 (logical_page < ctx.PAGE_TABLE_WIDTH);
    int physical_page = -1;
    if (valid) {
        physical_page = ctx.block_table[(long long)ctx.safe_request * ctx.stride_table_req +
                                        min(logical_page, ctx.PAGE_TABLE_WIDTH - 1)];
        valid = (physical_page >= 0) && (physical_page < ctx.num_cache_blocks);
    }
    if ((tid & 3) == 0) {
        ctx.valid_smem[n] = valid ? 1 : 0;
    }

    half* dst = &ctx.kv_smem[n][d0];
    if (valid) {
        const long long base = (long long)physical_page * ctx.stride_block +
                               (long long)page_offset * ctx.stride_token +
                               (long long)ctx.kv_head * ctx.stride_head;
        if constexpr (KV_FORMAT == 2) {
            const auto* src = reinterpret_cast<const unsigned char*>(ctx.cache) + base;
            auto* dst_pairs = reinterpret_cast<half2*>(dst);
            // E2M1 magnitudes have zero in the low byte of their FP16 encoding.
            constexpr uint32_t fp16_high_bytes_0_3 = 0x3e3c3800;
            constexpr uint32_t fp16_high_bytes_4_7 = 0x46444240;
#pragma unroll
            for (int vector = 0; vector < 2; ++vector) {
                const uint4 raw = *reinterpret_cast<const uint4*>(
                    src + d0 / 2 + vector * 16);
                const auto* bytes = reinterpret_cast<const unsigned char*>(&raw);
#pragma unroll
                for (int group = 0; group < 2; ++group) {
                    const int scale_group = vector * 2 + group;
                    const half2 scale = __half2half2(ctx.lut[src[128 + d0 / 16 + scale_group]]);
#pragma unroll
                    for (int pair = 0; pair < 8; ++pair) {
                        const uint32_t packed = bytes[group * 8 + pair];
                        const uint32_t selector = ((packed & 7) << 4) | ((packed & 0x70) << 8);
                        const uint32_t magnitude = __byte_perm(
                            fp16_high_bytes_0_3, fp16_high_bytes_4_7, selector) & 0xff00ff00;
                        const uint32_t bits = magnitude |
                            ((packed & 8) << 12) | ((packed & 0x80) << 24);
                        const __half2_raw unpacked{
                            static_cast<unsigned short>(bits),
                            static_cast<unsigned short>(bits >> 16)};
                        dst_pairs[scale_group * 8 + pair] = __hmul2(scale, half2(unpacked));
                    }
                }
            }
        } else if constexpr (KV_FORMAT == 1) {
            const unsigned char* src =
                reinterpret_cast<const unsigned char*>(ctx.cache) + base;
#pragma unroll
            for (int v4 = 0; v4 < 4; ++v4) {  // 4 * 16 B = 64 bytes -> 64 halfs
                uint4 raw = *reinterpret_cast<const uint4*>(src + d0 + v4 * 16);
                const unsigned char* bytes = reinterpret_cast<const unsigned char*>(&raw);
                alignas(16) half out_half[16];
#pragma unroll
                for (int b = 0; b < 16; ++b) out_half[b] = ctx.lut[bytes[b]];
                *reinterpret_cast<uint4*>(dst + v4 * 16) =
                    *reinterpret_cast<uint4*>(&out_half[0]);
                *reinterpret_cast<uint4*>(dst + v4 * 16 + 8) =
                    *reinterpret_cast<uint4*>(&out_half[8]);
            }
        } else {
            const half* src = reinterpret_cast<const half*>(ctx.cache) + base;
#pragma unroll
            for (int v4 = 0; v4 < 8; ++v4) {  // 8 * 16 B = 64 halfs
                *reinterpret_cast<uint4*>(dst + v4 * 8) =
                    *reinterpret_cast<const uint4*>(src + d0 + v4 * 8);
            }
        }
    } else {
        const uint4 zeros = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int v = 0; v < 8; ++v) {  // 64 halfs = 8 * 16 B
            *reinterpret_cast<uint4*>(dst + v * 8) = zeros;
        }
    }
}

template <int KV_FORMAT, bool RETURN_LSE>
__global__ void __launch_bounds__(128, 2)
qsa_sparse_paged_gqa_splitk_wmma_kernel(
    const half* __restrict__ q,            // [rows, NUM_QUERY_HEADS, 256]
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int* __restrict__ indices,       // [rows, TOPK+1] int32; col TOPK = count
    const int* __restrict__ block_table,   // [num_requests, PAGE_TABLE_WIDTH] int32
    const int* __restrict__ token_to_req,  // [rows] int32
    void* __restrict__ partial_output,     // fp32 [splits, rows, heads, 256] (splits>1)
    void* __restrict__ partial_lse,        // fp32 [splits, rows, heads]        (splits>1)
    void* __restrict__ output,             // half (splits==1, !LSE) / float (LSE)
    const half* __restrict__ output_gate,  // half [rows, heads, 256]
    const half* __restrict__ lut,          // half[256] (FP8_KV)
    float softmax_scale,
    float output_scale,
    long long stride_q_row, long long stride_q_head,
    long long stride_k_block, long long stride_k_token, long long stride_k_head,
    long long stride_v_block, long long stride_v_token, long long stride_v_head,
    long long stride_indices_row, long long stride_table_req,
    long long stride_output_row, long long stride_output_head,
    long long stride_gate_row, long long stride_gate_head,
    int num_rows, int num_cache_blocks, int num_requests,
    int TOPK, int PAGE_SIZE, int PAGE_TABLE_WIDTH,
    int GROUP_SIZE, int NUM_QUERY_HEADS, int NUM_SPLITS, int NUM_TILES) {
    __shared__ __align__(16) half Q_smem[QSA_BLOCK_M][QSA_STRIDE];
    __shared__ __align__(16) half KV_smem[QSA_BLOCK_N][QSA_STRIDE];
    __shared__ __align__(16) float scratch[4][QSA_BLOCK_M][QSA_BLOCK_N];
    __shared__ __align__(16) half P_smem[QSA_BLOCK_M][QSA_BLOCK_N];
    __shared__ __align__(16) half lut_smem[KV_FORMAT != 0 ? 256 : 1];
    __shared__ float alpha_smem[QSA_BLOCK_M];
    __shared__ float row_max_smem[QSA_BLOCK_M];
    __shared__ float row_norm_smem[QSA_BLOCK_M];
    __shared__ unsigned char valid_smem[QSA_BLOCK_N];

    const int row = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_id = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int first_head = kv_head * GROUP_SIZE;

    const int request = token_to_req[row];
    const int safe_request = min(max(request, 0), num_requests - 1);
    const bool valid_request = (request >= 0) && (request < num_requests);
    const int valid_count =
        indices[(long long)row * stride_indices_row + TOPK];
    const int tile_end =
        min(NUM_TILES, (min(valid_count, TOPK) + QSA_BLOCK_N - 1) / QSA_BLOCK_N);
    const float score_scale = softmax_scale * 1.4426950408889634f;

    // ---- Q load: thread covers m = tid/16, dims (tid%16)*16 .. +15 ----
    {
        const int m = tid >> 4;
        const int d0 = (tid & 15) * 16;
        if (m < GROUP_SIZE) {
            const half* src = q + (long long)row * stride_q_row +
                              (long long)(first_head + m) * stride_q_head;
#pragma unroll
            for (int j = 0; j < 16; ++j) Q_smem[m][d0 + j] = src[d0 + j];
        } else {
            const half zero = __float2half(0.0f);
#pragma unroll
            for (int j = 0; j < 16; ++j) Q_smem[m][d0 + j] = zero;
        }
    }
    if constexpr (KV_FORMAT != 0) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) lut_smem[i] = lut[i];
    }
    __syncthreads();

    // ---- per-row online-softmax state (warp owns rows 2*warp, 2*warp+1) ----
    float row_max[2] = {-1.0e20f, -1.0e20f};
    float row_norm[2] = {0.0f, 0.0f};
    float acc_reg[2][QSA_BLOCK_M];  // [output block within warp][row]
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int m = 0; m < QSA_BLOCK_M; ++m) acc_reg[b][m] = 0.0f;

    fragment<matrix_a, 8, 32, 16, half, row_major> frag_a;
    fragment<matrix_b, 8, 32, 16, half, col_major> frag_b_qk;
    fragment<matrix_b, 8, 32, 16, half, row_major> frag_b_pv;
    fragment<accumulator, 8, 32, 16, float> frag_c;

    for (int tile = split_id; tile < tile_end; tile += NUM_SPLITS) {
        // 1. gather K
        {
            GatherCtx ctx{k_cache, lut_smem, valid_smem, KV_smem, indices,
                          stride_indices_row, block_table, stride_table_req, row,
                          tile, TOPK, PAGE_SIZE, PAGE_TABLE_WIDTH,
                          num_cache_blocks, stride_k_block, stride_k_token,
                          stride_k_head, kv_head, safe_request, valid_request};
            gather_kv_tile<KV_FORMAT>(ctx, tid);
        }
        __syncthreads();

        // 2. WMMA Q@K^T partial: warp owns the 64-dim segment
        fill_fragment(frag_c, 0.0f);
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            load_matrix_sync(frag_a, &Q_smem[0][warp * 64 + step * 16], QSA_STRIDE);
            load_matrix_sync(frag_b_qk, &KV_smem[0][warp * 64 + step * 16], QSA_STRIDE);
            mma_sync(frag_c, frag_a, frag_b_qk, frag_c);
        }
        store_matrix_sync(&scratch[warp][0][0], frag_c, QSA_BLOCK_N, mem_row_major);
        __syncthreads();

        // 3. online softmax for rows 2*warp, 2*warp+1 (lane owns column n)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = warp * 2 + r;
            float s = (scratch[0][m][lane] + scratch[1][m][lane] +
                       scratch[2][m][lane] + scratch[3][m][lane]) * score_scale;
            if (!valid_smem[lane]) s = -1.0e20f;
            const float rowmax = shfl_xor_max(s);
            const float next_max = fmaxf(row_max[r], rowmax);
            const float alpha = exp2f(row_max[r] - next_max);
            const float p = valid_smem[lane] ? exp2f(s - next_max) : 0.0f;
            const float psum = shfl_xor_sum(p);
            row_norm[r] = row_norm[r] * alpha + psum;
            row_max[r] = next_max;
            P_smem[m][lane] = __float2half(p);
            if (lane == 0) alpha_smem[m] = alpha;
        }
        __syncthreads();

        // 4. gather V over KV_smem (same 32 tokens)
        {
            GatherCtx ctx{v_cache, lut_smem, valid_smem, KV_smem, indices,
                          stride_indices_row, block_table, stride_table_req, row,
                          tile, TOPK, PAGE_SIZE, PAGE_TABLE_WIDTH,
                          num_cache_blocks, stride_v_block, stride_v_token,
                          stride_v_head, kv_head, safe_request, valid_request};
            gather_kv_tile<KV_FORMAT>(ctx, tid);
        }
        __syncthreads();

        // 5. WMMA P@V: warp owns output blocks 2*warp, 2*warp+1
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const int block_id = warp * 2 + blk;
            fill_fragment(frag_c, 0.0f);
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                load_matrix_sync(frag_a, &P_smem[0][step * 16], QSA_BLOCK_N);
                load_matrix_sync(frag_b_pv, &KV_smem[step * 16][block_id * 32],
                                 QSA_STRIDE);
                mma_sync(frag_c, frag_a, frag_b_pv, frag_c);
            }
            store_matrix_sync(&scratch[warp][0][0], frag_c, QSA_BLOCK_N, mem_row_major);
            __syncwarp();
#pragma unroll
            for (int m = 0; m < QSA_BLOCK_M; ++m) {
                acc_reg[blk][m] =
                    acc_reg[blk][m] * alpha_smem[m] + scratch[warp][m][lane];
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // ---- epilogue ----
    if (lane == 0) {
        row_max_smem[warp * 2] = row_max[0];
        row_max_smem[warp * 2 + 1] = row_max[1];
        row_norm_smem[warp * 2] = row_norm[0];
        row_norm_smem[warp * 2 + 1] = row_norm[1];
    }
    __syncthreads();

    if (NUM_SPLITS == 1) {
        if constexpr (RETURN_LSE) {
            float* out_f = reinterpret_cast<float*>(output);
            float* lse_f = reinterpret_cast<float*>(partial_lse);
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int dim = warp * 64 + blk * 32 + lane;
#pragma unroll
                for (int m = 0; m < QSA_BLOCK_M; ++m) {
                    if (m >= GROUP_SIZE) continue;
                    const bool has = row_norm_smem[m] > 0.0f;
                    const float inv = output_scale / fmaxf(row_norm_smem[m], 1.0e-20f);
                    const float val = has ? acc_reg[blk][m] * inv : 0.0f;
                    out_f[(long long)row * stride_output_row +
                          (long long)(first_head + m) * stride_output_head + dim] = val;
                }
            }
            if (warp == 0 && lane < GROUP_SIZE) {
                const float norm = fmaxf(row_norm_smem[lane], 1.0e-20f);
                const float lse = (row_norm_smem[lane] > 0.0f)
                                      ? row_max_smem[lane] + log2f(norm)
                                      : -INFINITY;
                lse_f[(long long)row * NUM_QUERY_HEADS + first_head + lane] = lse;
            }
        } else {
            half* out_h = reinterpret_cast<half*>(output);
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int dim = warp * 64 + blk * 32 + lane;
#pragma unroll
                for (int m = 0; m < QSA_BLOCK_M; ++m) {
                    if (m >= GROUP_SIZE) continue;
                    const bool has = row_norm_smem[m] > 0.0f;
                    const float inv = output_scale / fmaxf(row_norm_smem[m], 1.0e-20f);
                    float val = has ? acc_reg[blk][m] * inv : 0.0f;
                    // Exact Triton order: fp16 round-trip, then fp32 gate.
                    const float rounded = __half2float(__float2half(val));
                    const float g = __half2float(output_gate[
                        (long long)row * stride_gate_row +
                        (long long)(first_head + m) * stride_gate_head + dim]);
                    const float sig = 1.0f / (1.0f + expf(-g));
                    out_h[(long long)row * stride_output_row +
                          (long long)(first_head + m) * stride_output_head + dim] =
                        __float2half(rounded * sig);
                }
            }
        }
    } else {
        float* p_out = reinterpret_cast<float*>(partial_output);
        float* p_lse = reinterpret_cast<float*>(partial_lse);
        const long long partial_row = (long long)split_id * num_rows + row;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const int dim = warp * 64 + blk * 32 + lane;
#pragma unroll
            for (int m = 0; m < QSA_BLOCK_M; ++m) {
                if (m >= GROUP_SIZE) continue;
                const bool has = row_norm_smem[m] > 0.0f;
                const float inv = output_scale / fmaxf(row_norm_smem[m], 1.0e-20f);
                const float val = has ? acc_reg[blk][m] * inv : 0.0f;
                p_out[(partial_row * NUM_QUERY_HEADS + first_head + m) *
                          QSA_HEAD_DIM + dim] = val;
            }
        }
        if (warp == 0 && lane < GROUP_SIZE) {
            const float norm = fmaxf(row_norm_smem[lane], 1.0e-20f);
            const float lse = (row_norm_smem[lane] > 0.0f)
                                  ? row_max_smem[lane] + log2f(norm)
                                  : -INFINITY;
            p_lse[partial_row * NUM_QUERY_HEADS + first_head + lane] = lse;
        }
    }
}

}  // namespace

void qsa_attn_wmma_launch(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& indices,
    const torch::Tensor& block_table,
    const torch::Tensor& token_to_req,
    const torch::Tensor& partial_output,
    const torch::Tensor& partial_lse,
    const torch::Tensor& output,
    const torch::Tensor& output_gate,
    double softmax_scale,
    double output_scale,
    int64_t num_splits,
    bool return_lse,
    const torch::Tensor& lut) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.scalar_type() == at::kHalf,
                "q must be CUDA fp16 [rows, heads, 256]");
    const auto q_device = q.device();
    TORCH_CHECK(k_cache.device() == q_device &&
                    v_cache.device() == q_device &&
                    indices.device() == q_device &&
                    block_table.device() == q_device &&
                    token_to_req.device() == q_device &&
                    partial_output.device() == q_device &&
                    partial_lse.device() == q_device &&
                    output.device() == q_device &&
                    output_gate.device() == q_device,
                "all QSA tensors must be on q's CUDA device");
    TORCH_CHECK(q.size(2) == QSA_HEAD_DIM, "HEAD_DIM must be 256");
    TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4 &&
                    k_cache.sizes() == v_cache.sizes(),
                "k_cache/v_cache must be 4-D with equal shapes");
    TORCH_CHECK(k_cache.size(1) > 0, "cache page size must be positive");
    const int64_t rows = q.size(0);
    const int64_t heads = q.size(1);
    const int64_t kv_heads = k_cache.size(2);
    const bool nvfp4_bytes = k_cache.size(3) == QSA_HEAD_DIM / 2 + QSA_HEAD_DIM / 16;
    TORCH_CHECK(k_cache.size(3) == QSA_HEAD_DIM || nvfp4_bytes,
                "cache head width must be 256 or 144 (NVFP4)");
    TORCH_CHECK(kv_heads > 0 && heads % kv_heads == 0, "invalid grouped-query heads");
    const int64_t group_size = heads / kv_heads;
    TORCH_CHECK(group_size <= QSA_BLOCK_M, "GROUP_SIZE must be <= 8");
    const bool packed = k_cache.scalar_type() == at::kByte;
    TORCH_CHECK(!nvfp4_bytes || packed, "NVFP4 requires a byte cache");
    TORCH_CHECK(packed || k_cache.scalar_type() == at::kHalf,
                "KV cache must be uint8 (fp8 bytes) or fp16");
    TORCH_CHECK(v_cache.scalar_type() == k_cache.scalar_type(), "K/V dtype mismatch");
    TORCH_CHECK(indices.scalar_type() == at::kInt && indices.dim() == 2 &&
                    indices.size(0) == rows && indices.size(1) >= 2,
                "indices must be int32 [rows, TOPK+1]");
    TORCH_CHECK(block_table.scalar_type() == at::kInt && block_table.dim() == 2,
                "block_table must be int32 2-D");
    TORCH_CHECK(token_to_req.scalar_type() == at::kInt && token_to_req.dim() == 1 &&
                    token_to_req.size(0) == rows,
                "token_to_req must be int32 [rows]");
    TORCH_CHECK(output_gate.scalar_type() == at::kHalf &&
                    output_gate.sizes() == q.sizes(),
                "output_gate must be fp16 with q's shape");
    TORCH_CHECK(output.dim() == 3 && output.sizes() == q.sizes(),
                "output must be 3-D with q's shape");
    TORCH_CHECK(return_lse ? output.scalar_type() == at::kFloat
                           : output.scalar_type() == at::kHalf,
                "output dtype must be fp32 with return_lse else fp16");
    TORCH_CHECK(!packed ||
                    (lut.defined() && lut.scalar_type() == at::kHalf &&
                     lut.numel() == 256 && lut.is_contiguous() &&
                     lut.device() == q_device),
                "packed KV paths require a 256-entry half LUT");
    TORCH_CHECK(!lut.defined() || lut.device() == q_device,
                "LUT must be on q's CUDA device when provided");
    TORCH_CHECK(q.stride(2) == 1 && k_cache.stride(3) == 1 && v_cache.stride(3) == 1 &&
                    indices.stride(1) == 1 && block_table.stride(1) == 1 &&
                    token_to_req.stride(0) == 1 && output.stride(2) == 1 &&
                    output_gate.stride(2) == 1,
                "innermost dims must be contiguous");
    TORCH_CHECK(k_cache.data_ptr() != nullptr &&
                    v_cache.data_ptr() != nullptr &&
                    reinterpret_cast<std::uintptr_t>(k_cache.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<std::uintptr_t>(v_cache.data_ptr()) % 16 == 0,
                "cache base pointers must be 16-byte aligned for the WMMA gather");
    // Vectorized gather needs 16-B-aligned cache strides (elements * itemsize).
    for (int dim_idx = 0; dim_idx < 3; ++dim_idx) {
        const auto kstride = k_cache.stride(dim_idx) *
                             static_cast<int64_t>(k_cache.element_size());
        const auto vstride = v_cache.stride(dim_idx) *
                             static_cast<int64_t>(v_cache.element_size());
        TORCH_CHECK(kstride % 16 == 0 && vstride % 16 == 0,
                    "cache strides must be 16-byte multiples for the WMMA gather");
    }

    if (rows == 0) return;

    const int64_t sel_width = indices.size(1) - 1;
    const int num_tiles = static_cast<int>((sel_width + QSA_BLOCK_N - 1) / QSA_BLOCK_N);
    TORCH_CHECK(num_splits >= 1 && num_splits <= num_tiles,
                "num_splits out of range [1, num_tiles]");
    if (num_splits > 1) {
        const int64_t expected_parts =
            num_splits * rows * heads * QSA_HEAD_DIM;
        const int64_t expected_lse = num_splits * rows * heads;
        TORCH_CHECK(partial_output.scalar_type() == at::kFloat &&
                        partial_lse.scalar_type() == at::kFloat &&
                        partial_output.is_contiguous() &&
                        partial_lse.is_contiguous() &&
                        partial_output.numel() >= expected_parts &&
                        partial_lse.numel() >= expected_lse,
                    "split-K QSA needs contiguous fp32 partial buffers");
    } else if (return_lse) {
        TORCH_CHECK(partial_lse.scalar_type() == at::kFloat &&
                        partial_lse.is_contiguous() &&
                        partial_lse.numel() >= rows * heads,
                    "QSA return_lse needs a contiguous fp32 partial_lse buffer");
    }

    const c10::cuda::CUDAGuard guard(q.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(kv_heads),
                    static_cast<unsigned>(num_splits));

    const half* q_ptr = reinterpret_cast<const half*>(q.data_ptr());
    const void* k_ptr = k_cache.data_ptr();
    const void* v_ptr = v_cache.data_ptr();
    const int* idx_ptr = indices.data_ptr<int>();
    const int* table_ptr = block_table.data_ptr<int>();
    const int* t2r_ptr = token_to_req.data_ptr<int>();
    void* p_out_ptr = partial_output.data_ptr();
    void* p_lse_ptr = partial_lse.data_ptr();
    void* out_ptr = output.data_ptr();
    const half* gate_ptr = reinterpret_cast<const half*>(output_gate.data_ptr());
    const half* lut_ptr =
        (lut.defined() && lut.numel() == 256)
            ? reinterpret_cast<const half*>(lut.data_ptr())
            : nullptr;

    const float s_scale = static_cast<float>(softmax_scale);
    const float o_scale = static_cast<float>(output_scale);

#define QSA_LAUNCH(KERNEL_FP8, KERNEL_LSE)                                        \
    qsa_sparse_paged_gqa_splitk_wmma_kernel<KERNEL_FP8, KERNEL_LSE>               \
        <<<grid, 128, 0, stream>>>(                                               \
            q_ptr, k_ptr, v_ptr, idx_ptr, table_ptr, t2r_ptr, p_out_ptr,          \
            p_lse_ptr, out_ptr, gate_ptr, lut_ptr, s_scale, o_scale,              \
            q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1),       \
            k_cache.stride(2), v_cache.stride(0), v_cache.stride(1),              \
            v_cache.stride(2), indices.stride(0), block_table.stride(0),          \
            output.stride(0), output.stride(1), output_gate.stride(0),            \
            output_gate.stride(1), static_cast<int>(rows),                        \
            static_cast<int>(k_cache.size(0)), static_cast<int>(block_table.size(0)), \
            static_cast<int>(sel_width), static_cast<int>(k_cache.size(1)),       \
            static_cast<int>(block_table.size(1)), static_cast<int>(group_size),  \
            static_cast<int>(heads), static_cast<int>(num_splits), num_tiles)

    if (return_lse) {
        if (nvfp4_bytes) {
            QSA_LAUNCH(2, true);
        } else if (packed) {
            QSA_LAUNCH(1, true);
        } else {
            QSA_LAUNCH(0, true);
        }
    } else {
        if (nvfp4_bytes) {
            QSA_LAUNCH(2, false);
        } else if (packed) {
            QSA_LAUNCH(1, false);
        } else {
            QSA_LAUNCH(0, false);
        }
    }
#undef QSA_LAUNCH

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qsa_attn_wmma_launch", &qsa_attn_wmma_launch,
          "SM75 WMMA QSA sparse paged GQA attention (Phase 2)",
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"),
          py::arg("indices"), py::arg("block_table"), py::arg("token_to_req"),
          py::arg("partial_output"), py::arg("partial_lse"), py::arg("output"),
          py::arg("output_gate"), py::arg("softmax_scale"),
          py::arg("output_scale"), py::arg("num_splits"), py::arg("return_lse"),
          py::arg("lut"));
}
