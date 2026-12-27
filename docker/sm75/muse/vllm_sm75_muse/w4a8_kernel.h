#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

// Self-developed SM75 W4A8 kernel for Muse fractional Q4.
// Weight packing follows the checkpoint's (uint4 low-nibble-even) layout but
// reorders each 32-K byte block into the register permutation used by
// ldmatrix + mma.m8n8k16.  All arithmetic mirrors the checkpoint's
// (code + offset) * scale with one fp16-rounded activation scale per token.

namespace muse_w4a8 {

constexpr int kGroupSize = 256;
constexpr int kChunk = 64;       // K values per staged chunk
constexpr int kRows = 128;       // output rows per CTA (two 16-row tiles/warp)
constexpr int kTokens = 128;      // tokens per CTA
constexpr int kThreads = 512;
constexpr int kEpiStride = kRows + 8;

int padded_n(int n);
int padded_m(int m);

// Packed weight layout:
//   codes:  uint8 [K/64][Npad/16][32][16]
//           lane-ordered A fragments (four 64-K chunks per 256-group)
//   params: uint32[K/256][Npad]      (half2 {scale, offset} per row)
void repack_weights(const uint8_t* weight_packed, const __half* weight_scale,
                    const __half* weight_offset, uint8_t* out_codes,
                    uint32_t* out_params, int n, int npad, int k,
                    cudaStream_t stream);

// Quantized activation layout:
//   codes:  int8 [M][K] (permuted inside every 64-K chunk)
//   sums:   int32[K/256][padded_m(M)] (rows padded to a multiple of 8)
//   scales: float[M]
void quantize_activations(const __half* x, int8_t* codes, int32_t* sums,
                          float* scales, int m, int k, cudaStream_t stream);

void w4a8_gemm(const uint8_t* weight_codes, const uint32_t* params,
               const int8_t* act_codes, const int32_t* group_sums,
               const float* token_scales, __half* out, int m, int n, int k,
               int npad, cudaStream_t stream);

void w4a8_gemm_pipeline(const uint8_t* weight_codes, const uint32_t* params,
                        const int8_t* act_codes, const int32_t* group_sums,
                        const float* token_scales, __half* out, int m, int n,
                        int k, int npad, __half* local_recv,
                        __half* peer_dst, int* local_flags,
                        volatile int* remote_flags, int base_seq,
                        int chunk_rows, int buffer_slot, int local_dev,
                        int peer_dev, cudaStream_t compute_stream,
                        cudaStream_t copy_stream);

void fused_post_attn_norm_quant(
    const __half* x_local, const __half* x_peer, const __half* hidden,
    const __half* w_post, const __half* w_preff, const int* flag,
    int base_seq, int chunk_rows, __half* residual_out, int8_t* codes,
    int32_t* sums, float* scales, int m, float eps_post, float eps_preff,
    cudaStream_t stream);

void fused_norm_residual(const __half* x_local, const __half* x_peer,
                         const __half* residual, const __half* w,
                         const int* flag, int base_seq, int chunk_rows,
                         __half* y, int m, float eps, cudaStream_t stream);

void w4a8_gemm_pipeline_copy(
    const uint8_t* weight_codes, const uint32_t* params,
    const int8_t* act_codes, const int32_t* group_sums,
    const float* token_scales, __half* out, int m, int n, int k, int npad,
    __half* local_recv, __half* peer_dst, int* local_flags,
    volatile int* remote_flags, int base_seq, int chunk_rows, int buffer_slot,
    int local_dev, int peer_dev, cudaStream_t compute_stream,
    cudaStream_t copy_stream);

}  // namespace muse_w4a8
