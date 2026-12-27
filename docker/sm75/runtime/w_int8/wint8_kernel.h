// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

// Generic SM75 W4/W8 weight x INT8 activation GEMM.
//
// The operator keeps activations in signed INT8 codes with one dynamic
// FP16-rounded scale per token, and supports affine weight groups:
//
//   dequant_weight[n, k] = (code[n, k] + offset[n, group]) * scale[n, group]
//   out[m, n] = token_scale[m] *
//               sum_g scale[n, g] *
//               (dot(act_codes[m, g], code[n, g]) +
//                offset[n, g] * sum(act_codes[m, g])) + bias[n]
//
// W4 codes are unsigned 0..15 (stored in nibble-packed weight layout and
// repacked into tensor-core fragments).  W8 codes are signed INT8.
// Group sizes 32/64/128/256 and per-channel (group_size == 0, groups == 1)
// are supported.  K is padded to a multiple of 64 and N to a multiple of 64
// in the repacked buffers; tail rows/columns are masked in the epilogue.
namespace sm75_wint8 {

constexpr int kRowBlock = 64;
constexpr int kTokenBlock = 128;

int padded_k(int k);
int padded_n(int n);

// Repack row-major nibble-packed W4 weights (low nibble = even K, high
// nibble = odd K; uint8 rows with ceil(k/2) bytes) into the internal fragment
// layout.  scales/offsets are row-major float32 [n, groups] (offsets may be
// null for symmetric zero-offset weights).  out_params is float32
// interleaved {scale, offset} with shape [groups, npad, 2].
int repack_w4(const uint8_t* weight_packed, const float* scales,
              const float* offsets, uint8_t* out_codes, float* out_params,
              int n, int npad, int k, int kpad, int groups, int group_size,
              cudaStream_t stream);

// Repack row-major signed INT8 W8 weights [n, k] into the internal fragment
// layout.  out_params has the same [groups, npad, 2] layout as repack_w4.
int repack_w8(const int8_t* weight, const float* scales, const float* offsets,
              uint8_t* out_codes, float* out_params, int n, int npad, int k,
              int kpad, int groups, int group_size, cudaStream_t stream);

// Quantize FP16 activations [m, k] to INT8 codes in the tensor-core layout.
// codes must hold code_mpad * kpad bytes where
// code_mpad = (m + 63) & ~63.  sums must hold groups * sum_stride int32 where
// sum_stride = (m + 7) & ~7.  scales must hold m float32 values.
int quantize_activations(const __half* x, int8_t* codes, int32_t* sums,
                         float* scales, int m, int k, int kpad, int groups,
                         int group_size, int round_scale_fp16,
                         cudaStream_t stream);

// Run the GEMM.  is_w8 selects the W8 fragment layout; bias may be null.
int gemm(const uint8_t* weight_codes, const float* params,
         const int8_t* act_codes, const int32_t* group_sums,
         const float* token_scales, const __half* bias, __half* out, int m,
         int n, int kpad, int npad, int groups, int group_size, int is_w8,
         cudaStream_t stream);

}  // namespace sm75_wint8
