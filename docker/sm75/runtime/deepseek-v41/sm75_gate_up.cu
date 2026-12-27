// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <c10/util/BFloat16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "cuda_compat.h"
#include "ggml-common.h"
#include "vecdotq.cuh"

template <int qi, typename Block, vec_dot_q_cuda_t dot>
__global__ void compact_gate_up(
    const Block* __restrict__ weights, const block_q8_1* __restrict__ activation,
    half* __restrict__ output, const int* __restrict__ ids, int routes, int k,
    int n, float clamp) {
    const int lane = threadIdx.x;
    const unsigned mask = __ballot_sync(0xffffffffu, lane < routes && ids[lane] >= 0);
    const int row_tiles = (n + blockDim.y - 1) / blockDim.y;
    const int work = __popc(mask) * row_tiles;
    const int blocks_per_row = k / QK_K;
    const int blocks_per_warp = 32 / qi;
    for (int tile = blockIdx.x; tile < work; tile += gridDim.x) {
        const int slot = __fns(mask, 0, tile / row_tiles + 1);
        const int row = (tile % row_tiles) * blockDim.y + threadIdx.y;
        if (row >= n) continue;
        const auto* gate = weights + (ids[slot] * (2 * n) + row) * blocks_per_row;
        const auto* up = gate + n * blocks_per_row;
        float g = 0.0f;
        float u = 0.0f;
        for (int i = lane / qi; i < blocks_per_row; i += blocks_per_warp) {
            const auto* values = activation + i * (QK_K / QK8_1);
            g += dot(gate + i, values, lane % qi);
            u += dot(up + i, values, lane % qi);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            g += VLLM_SHFL_XOR_SYNC(g, offset);
            u += VLLM_SHFL_XOR_SYNC(u, offset);
        }
        if (lane == 0) {
            g = __half2float(__float2half_rn(g));
            u = __half2float(__float2half_rn(u));
            g = __half2float(__float2half_rn(fminf(g, clamp)));
            u = fmaxf(fminf(u, clamp), -clamp);
            const float s = __half2float(__float2half_rn(g / (1.0f + expf(-g))));
            output[slot * n + row] = __float2half_rn(s * u);
        }
    }
}

#define FUSED_GATE(TEMPLATE, QI, BLOCK, DOT)                                           \
    case TEMPLATE:                                                                     \
        compact_gate_up<QI, BLOCK, DOT><<<grid, dim3(32, rows), 0, stream>>>(            \
            static_cast<const BLOCK*>(weights), static_cast<const block_q8_1*>(x),     \
            static_cast<half*>(out), ids, routes, k, n, clamp);                        \
        break

static int fused_gate(int type, void* weights, void* x, void* out, const int* ids,
                          int routes, int k, int n, int rows, int grid,
                          cudaStream_t stream, float clamp) {
    switch (type) {
        FUSED_GATE(29, QI1_M, block_iq1_m, vec_dot_iq1_m_q8_1);
        FUSED_GATE(16, QI2_XXS, block_iq2_xxs, vec_dot_iq2_xxs_q8_1);
        FUSED_GATE(17, QI2_XS, block_iq2_xs, vec_dot_iq2_xs_q8_1);
        default: return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}

__global__ void quantize_gate_input(const half* x, block_q8_1* y, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    const float xi = __half2float(x[i]);
    float amax = fabsf(xi);
    float sum = xi;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, VLLM_SHFL_XOR_SYNC_WIDTH(amax, mask, 32));
        sum += VLLM_SHFL_XOR_SYNC_WIDTH(sum, mask, 32);
    }
    // Match the GGUF extension, which compiles Q8_1 with --use_fast_math.
    const float d = __fdividef(amax, 127.0f);
    y[i / 32].qs[i % 32] = amax == 0.0f ? 0 : roundf(__fdividef(xi, d));
    if (i % 32 == 0) {
        y[i / 32].ds.x = __float2half(d);
        y[i / 32].ds.y = __float2half(sum);
    }
}

extern "C" int fused_gate_fp16(int type, void* weights, const half* x, void* q,
                               void* out, const int* ids, int routes, int k,
                               int n, cudaStream_t stream, float limit) {
    quantize_gate_input<<<(k + 255) / 256, 256, 0, stream>>>(
        x, static_cast<block_q8_1*>(q), k);
    return fused_gate(type, weights, q, out, ids, routes, k, n, 4, 896, stream, limit);
}
