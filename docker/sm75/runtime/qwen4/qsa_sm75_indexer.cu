// SPDX-License-Identifier: Apache-2.0
// Ported from cghgoe's SM75 WMMA QSA indexer in PR #292.
// Native SM75 (Turing) WMMA persistent-grid QSA compressed-key indexer decode kernel.
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>

namespace {

using namespace nvcuda;

template <int MAX_Q_TILES>
__global__ __launch_bounds__(64, MAX_Q_TILES == 1 ? 4 : 3)
void qsa_indexer_decode_wmma_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k_cache,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ visible_blocks,
    float* __restrict__ logits,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_cache_block,
    int64_t stride_cache_token,
    int64_t stride_table_req,
    int64_t stride_logits_row,
    int page_size,
    int page_table_width,
    int num_phys_blocks,
    int dql) {
    __shared__ alignas(32) half Q_smem[MAX_Q_TILES * 16][136];
    __shared__ alignas(32) half K_smem[32][136];
    __shared__ alignas(32) float S_smem[2][16][20];
    __shared__ int32_t vis_smem[MAX_Q_TILES * 4];

    const int req = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw = tid >> 4;
    const int lane_in_hw = tid & 15;
    const int half_warp = lane >> 4;
    const int m_in_warp = lane & 15;

    const int num_columns = page_table_width * page_size;
    if (tid < dql) {
        vis_smem[tid] = visible_blocks[static_cast<int64_t>(req) * dql + tid];
    }
    __syncthreads();

    int max_vis = 0;
#pragma unroll
    for (int i = 0; i < MAX_Q_TILES * 4; ++i) {
        if (i < dql) {
            const int v = vis_smem[i];
            if (v > max_vis) {
                max_vis = v;
            }
        }
    }
    const int limit = max_vis < num_columns ? max_vis : num_columns;
    const int total_tiles = limit > 0 ? ((limit + 31) >> 5) : 0;
    if (static_cast<int>(blockIdx.y) >= total_tiles) {
        return;
    }

    // Load all query heads [MAX_Q_TILES * 16, 128] once per CTA using half2 (64 pairs/row).
    const int q_total_rows = MAX_Q_TILES * 16;
    const int64_t q_base_row = static_cast<int64_t>(req) * dql;
    for (int r = 0; r < q_total_rows; ++r) {
        const int d = r >> 2;
        const int h = r & 3;
        half2 val = __halves2half2(__float2half(0.0f), __float2half(0.0f));
        if (d < dql) {
            const int64_t q_off =
                static_cast<int64_t>(q_base_row + d) * stride_q_row +
                static_cast<int64_t>(h) * stride_q_head +
                tid * 2;
            val = *reinterpret_cast<const half2*>(q + q_off);
        }
        reinterpret_cast<half2*>(&Q_smem[r][0])[tid] = val;
    }
    __syncthreads();

    for (int tile = static_cast<int>(blockIdx.y); tile < total_tiles;
         tile += static_cast<int>(gridDim.y)) {
        // Gather 32 K rows x 128 halfs (512 uint4 loads = 8 iters x 4 half-warps x 16).
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int key_idx = it * 4 + hw;
            const int col = tile * 32 + key_idx;
            const int log_page = col / page_size;
            const int page_off = col - log_page * page_size;

            int phys_page = -1;
            if (lane_in_hw == 0 && col < limit && log_page < page_table_width) {
                phys_page = page_table[static_cast<int64_t>(req) * stride_table_req + log_page];
            }
            // All 32 threads in the warp enter uniformly; lane & 16 picks hw's lane_in_hw == 0.
            phys_page = __shfl_sync(0xffffffffu, phys_page, lane & 16);

            uint4 kvec = make_uint4(0u, 0u, 0u, 0u);
            if (col < limit && phys_page >= 0 && phys_page < num_phys_blocks) {
                const int64_t addr =
                    static_cast<int64_t>(phys_page) * stride_cache_block +
                    static_cast<int64_t>(page_off) * stride_cache_token +
                    lane_in_hw * 8;
                kvec = *reinterpret_cast<const uint4*>(k_cache + addr);
            }
            *reinterpret_cast<uint4*>(&K_smem[key_idx][lane_in_hw * 8]) = kvec;
        }
        __syncthreads();

        // Compute K_tile (32 x 128) @ Q^T (128 x (dql*4)), warp w computes keys [w*16, w*16+16).
#pragma unroll
        for (int qt = 0; qt < MAX_Q_TILES; ++qt) {
            if (qt * 4 >= dql) {
                break;
            }
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < 128; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
                wmma::load_matrix_sync(a_frag, &K_smem[warp * 16][k], 136);
                wmma::load_matrix_sync(b_frag, &Q_smem[qt * 16][k], 136);
                wmma::mma_sync(acc, a_frag, b_frag, acc);
            }
            wmma::store_matrix_sync(&S_smem[warp][0][0], acc, 20, wmma::mem_row_major);
            __syncwarp();

            const int col = tile * 32 + warp * 16 + m_in_warp;
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int q_d_local = pair * 2 + half_warp;
                const int d = qt * 4 + q_d_local;
                if (d < dql && col < vis_smem[d] && col < num_columns) {
                    const int n0 = q_d_local * 4;
                    const float s0 = fmaxf(S_smem[warp][m_in_warp][n0 + 0], 0.0f);
                    const float s1 = fmaxf(S_smem[warp][m_in_warp][n0 + 1], 0.0f);
                    const float s2 = fmaxf(S_smem[warp][m_in_warp][n0 + 2], 0.0f);
                    const float s3 = fmaxf(S_smem[warp][m_in_warp][n0 + 3], 0.0f);
                    logits[(static_cast<int64_t>(req) * dql + d) *
                               stride_logits_row +
                           col] =
                        (s0 + s1) + (s2 + s3);
                }
            }
            __syncwarp();
        }
        if (tile + static_cast<int>(gridDim.y) < total_tiles) {
            __syncthreads();
        }
    }
}

void configure_carveout() {
    cudaFuncSetAttribute(
        qsa_indexer_decode_wmma_kernel<1>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(
        qsa_indexer_decode_wmma_kernel<2>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    // Ignore error on GPUs/drivers that disallow carveout hints; reset sticky error if any.
    (void)cudaGetLastError();
}

void qsa_indexer_wmma_launch(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& page_table,
    const torch::Tensor& visible_blocks,
    torch::Tensor logits,
    int64_t decode_query_len,
    int64_t grid_y) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.scalar_type() == at::kHalf,
                "q must be CUDA FP16 [rows, 4, 128]");
    TORCH_CHECK(q.size(1) == 4 && q.size(2) == 128 && q.stride(2) == 1 &&
                q.stride(0) >= 0 && q.stride(1) >= 0 &&
                q.stride(0) % 2 == 0 && q.stride(1) % 2 == 0 &&
                reinterpret_cast<uintptr_t>(q.data_ptr()) % 4 == 0,
                "q layout/alignment invalid");
    const auto device = q.device();
    TORCH_CHECK(k_cache.is_cuda() && k_cache.device() == device &&
                k_cache.dim() == 4 && k_cache.scalar_type() == at::kHalf,
                "k_cache must be CUDA FP16 [blocks, page_size, 1, 128]");
    TORCH_CHECK(k_cache.size(2) == 1 && k_cache.size(3) == 128 && k_cache.stride(3) == 1 &&
                k_cache.stride(0) >= 0 && k_cache.stride(1) >= 0 &&
                k_cache.stride(0) % 8 == 0 && k_cache.stride(1) % 8 == 0 &&
                reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 16 == 0,
                "k_cache layout/alignment invalid");
    TORCH_CHECK(page_table.is_cuda() && page_table.device() == device &&
                page_table.dim() == 2 &&
                page_table.scalar_type() == at::kInt && page_table.stride(1) == 1 &&
                page_table.stride(0) >= 0,
                "page_table must be CUDA int32 [num_reqs, page_table_width]");
    TORCH_CHECK(visible_blocks.is_cuda() && visible_blocks.device() == device &&
                visible_blocks.dim() == 1 &&
                visible_blocks.scalar_type() == at::kInt && visible_blocks.is_contiguous(),
                "visible_blocks must be contiguous CUDA int32 [rows]");
    TORCH_CHECK(logits.is_cuda() && logits.device() == device && logits.dim() == 2 &&
                logits.scalar_type() == at::kFloat && logits.stride(1) == 1,
                "logits must be CUDA float32 [rows, cols]");
    const int64_t num_columns = page_table.size(1) * k_cache.size(1);
    TORCH_CHECK(page_table.size(0) <= INT32_MAX && page_table.size(1) <= INT32_MAX &&
                k_cache.size(0) <= INT32_MAX && k_cache.size(1) <= INT32_MAX &&
                num_columns <= INT32_MAX - 32,
                "indexer dimensions exceed int32 range");
    TORCH_CHECK(logits.size(1) >= num_columns && logits.stride(0) >= num_columns,
                "logits columns must cover page_table_width * page_size");
    TORCH_CHECK(grid_y >= 1 && grid_y <= 65535,
                "grid_y must be in [1, 65535]");
    TORCH_CHECK(decode_query_len >= 1 && decode_query_len <= 8,
                "decode_query_len must be in [1, 8]");

    const int num_reqs = static_cast<int>(page_table.size(0));
    const int dql = static_cast<int>(decode_query_len);
    TORCH_CHECK(q.size(0) == num_reqs * dql && visible_blocks.size(0) == num_reqs * dql &&
                logits.size(0) == num_reqs * dql,
                "batch/row count mismatch");
    if (num_reqs == 0 || page_table.size(1) == 0 || k_cache.size(1) == 0) {
        return;
    }

    const c10::cuda::CUDAGuard guard(q.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(static_cast<unsigned>(num_reqs), static_cast<unsigned>(grid_y), 1u);

    const half* q_ptr = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
    const half* k_ptr = reinterpret_cast<const half*>(k_cache.data_ptr<at::Half>());
    const int32_t* pt_ptr = page_table.data_ptr<int32_t>();
    const int32_t* vis_ptr = visible_blocks.data_ptr<int32_t>();
    float* out_ptr = logits.data_ptr<float>();

    if (dql <= 4) {
        qsa_indexer_decode_wmma_kernel<1><<<grid, 64, 0, stream>>>(
            q_ptr, k_ptr, pt_ptr, vis_ptr, out_ptr,
            q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1),
            page_table.stride(0), logits.stride(0),
            static_cast<int>(k_cache.size(1)), static_cast<int>(page_table.size(1)),
            static_cast<int>(k_cache.size(0)), dql);
    } else {
        qsa_indexer_decode_wmma_kernel<2><<<grid, 64, 0, stream>>>(
            q_ptr, k_ptr, pt_ptr, vis_ptr, out_ptr,
            q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1),
            page_table.stride(0), logits.stride(0),
            static_cast<int>(k_cache.size(1)), static_cast<int>(page_table.size(1)),
            static_cast<int>(k_cache.size(0)), dql);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("configure_carveout", &configure_carveout,
          "Set max shared memory carveout hint (call outside CUDA graph capture)");
    m.def("qsa_indexer_wmma_launch", &qsa_indexer_wmma_launch,
          "SM75 WMMA QSA paged indexer decode kernel",
          py::arg("q"), py::arg("k_cache"), py::arg("page_table"),
          py::arg("visible_blocks"), py::arg("logits"),
          py::arg("decode_query_len"), py::arg("grid_y"));
}
