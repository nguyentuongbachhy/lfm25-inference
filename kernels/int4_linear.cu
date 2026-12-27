#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

// Weight-only 4-bit (W4A16) quantization, dequantization, and fused-dequant linear kernels:
//   1. Symmetric groupwise INT4 (with optional MSE-optimal clipping)
//   2. Asymmetric groupwise INT4 (with optional MSE-optimal clipping)
//   3. NormalFloat4 (NF4) groupwise 4-bit Gaussian-quantile format
//
// Two execution engines:
//   - Low-batch GEMV (M <= 4): warp-coalesced 128-bit uint4 weight loads + __ldg L1-cached X
//     (zero shared-memory bank conflicts, zero __syncthreads() overhead).
//   - Batched / Medium-M Tensor Core WMMA GEMM (M >= 5, and tested at M >= 4):
//     BM=16, BN=64, BK=128 BF16->FP32 Tensor Core fused dequantization (streams only 4-bit
//     weights from GDDR7 while executing multiply-adds on SM120 BF16 Tensor Cores).

constexpr int W4_WARP_SIZE = 32;
constexpr int W4_WARPS_PER_BLOCK = 8;
constexpr int W4_BLOCK_THREADS = W4_WARP_SIZE * W4_WARPS_PER_BLOCK;

// Exact QLoRA NF4 16-level Gaussian quantiles normalized to [-1.0, 1.0].
__device__ __constant__ float NF4_LUT[16] = {
    -1.00000000f,
    -0.69619280f,
    -0.52507305f,
    -0.39491749f,
    -0.28444138f,
    -0.18477343f,
    -0.09105004f,
     0.00000000f,
     0.07958030f,
     0.16093020f,
     0.24611230f,
     0.33791524f,
     0.44070983f,
     0.56261700f,
     0.72295684f,
     1.00000000f
};

__device__ __forceinline__ float unpack_u4_to_f32(uint32_t nib) {
    return __int_as_float(0x4B000000U | nib) - 8388608.0f;
}

__device__ __forceinline__ float unpack_s4_to_f32(uint32_t nib) {
    return __int_as_float(0x4B000000U | nib) - 8388616.0f;
}

__device__ __forceinline__ int quantize_nf4_scalar(float norm_val) {
    // Nearest-neighbor search over monotonic 16-entry NF4_LUT using 4-step binary search.
    int lo = 0;
    int hi = 15;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int mid = (lo + hi) >> 1;
        float thresh = 0.5f * (NF4_LUT[mid] + NF4_LUT[mid + 1]);
        if (norm_val > thresh) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ============================================================================
// GPU-side quantization kernels with MSE-optimal per-group clipping search
// One warp per group (works for group_size in {32, 64, 128}).
// ============================================================================

extern "C" __global__
__launch_bounds__(256)
void quantize_bf16_w4_sym(
    const __nv_bfloat16* __restrict__ weight,
    uint32_t* __restrict__ packed_out,
    __nv_bfloat16* __restrict__ scales_out,
    int n,
    int k,
    int group_size,
    int use_mse_clip
) {
    const int groups_per_row = k / group_size;
    const int total_groups = n * groups_per_row;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_groups) {
        return;
    }

    const int row = warp_global / groups_per_row;
    const int g = warp_global - row * groups_per_row;
    const int k_start = g * group_size;
    const __nv_bfloat16* row_w = weight + static_cast<size_t>(row) * k + k_start;

    float local_max = 0.0f;
    for (int i = lane; i < group_size; i += 32) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(row_w[i])));
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffU, local_max, offset));
    }
    const float amax = __shfl_sync(0xffffffffU, local_max, 0);

    float best_amax = amax;
    if (use_mse_clip && amax > 0.0f) {
        float best_err = 3.402823466e+38f;
        // 8-point clip grid from 0.79 to 1.00
        for (int c = 0; c < 8; ++c) {
            const float ratio = 1.0f - 0.03f * static_cast<float>(c);
            const float cand_s = __bfloat162float(__float2bfloat16((amax * ratio) / 7.0f));
            const float inv_s = (cand_s > 0.0f) ? (1.0f / cand_s) : 0.0f;
            float err = 0.0f;
            for (int i = lane; i < group_size; i += 32) {
                const float v = __bfloat162float(row_w[i]);
                int q = max(-7, min(7, __float2int_rn(v * inv_s)));
                const float d = v - static_cast<float>(q) * cand_s;
                err += d * d;
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                err += __shfl_down_sync(0xffffffffU, err, offset);
            }
            err = __shfl_sync(0xffffffffU, err, 0);
            if (err < best_err) {
                best_err = err;
                best_amax = amax * ratio;
            }
        }
    }

    const __nv_bfloat16 scale_bf16 = __float2bfloat16((best_amax > 0.0f) ? (best_amax / 7.0f) : 0.0f);
    const float scale = __bfloat162float(scale_bf16);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    if (lane == 0) {
        scales_out[warp_global] = scale_bf16;
    }

    const int words_per_group = group_size >> 3;
    uint32_t* row_out = packed_out + static_cast<size_t>(row) * (k >> 3) + (k_start >> 3);
    for (int w_idx = lane; w_idx < words_per_group; w_idx += 32) {
        uint32_t packed = 0U;
        const int base = w_idx << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = __bfloat162float(row_w[base + j]);
            int q = max(-7, min(7, __float2int_rn(val * inv_scale)));
            packed |= static_cast<uint32_t>(q + 8) << (j * 4);
        }
        row_out[w_idx] = packed;
    }
}

extern "C" __global__
__launch_bounds__(256)
void quantize_bf16_w4_asym(
    const __nv_bfloat16* __restrict__ weight,
    uint32_t* __restrict__ packed_out,
    __half2* __restrict__ scale_zeros_out,
    int n,
    int k,
    int group_size,
    int use_mse_clip
) {
    const int groups_per_row = k / group_size;
    const int total_groups = n * groups_per_row;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_groups) {
        return;
    }

    const int row = warp_global / groups_per_row;
    const int g = warp_global - row * groups_per_row;
    const int k_start = g * group_size;
    const __nv_bfloat16* row_w = weight + static_cast<size_t>(row) * k + k_start;

    float local_min = 3.402823466e+38f;
    float local_max = -3.402823466e+38f;
    for (int i = lane; i < group_size; i += 32) {
        const float v = __bfloat162float(row_w[i]);
        local_min = fminf(local_min, v);
        local_max = fmaxf(local_max, v);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_min = fminf(local_min, __shfl_down_sync(0xffffffffU, local_min, offset));
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffU, local_max, offset));
    }
    const float w_min_raw = __shfl_sync(0xffffffffU, local_min, 0);
    const float w_max_raw = __shfl_sync(0xffffffffU, local_max, 0);
    const float mid = 0.5f * (w_min_raw + w_max_raw);
    const float half_span = 0.5f * fmaxf(w_max_raw - w_min_raw, 0.0f);

    float best_min = w_min_raw;
    float best_max = w_max_raw;
    const float FP16_MAX = 65504.0f;
    if (use_mse_clip && half_span > 0.0f) {
        float best_err = 3.402823466e+38f;
        for (int c = 0; c < 8; ++c) {
            const float ratio = 1.0f - 0.03f * static_cast<float>(c);
            const float raw_c_min = fmaxf(-FP16_MAX, fminf(FP16_MAX, mid - half_span * ratio));
            const float c_min = __half2float(__float2half(raw_c_min));
            const float c_max = fmaxf(-FP16_MAX, fminf(FP16_MAX, mid + half_span * ratio));
            const float raw_c_scale = fminf(FP16_MAX, fmaxf(c_max - c_min, 0.0f) / 15.0f);
            const float c_scale = __half2float(__float2half(raw_c_scale));
            const float inv_s = (c_scale > 0.0f) ? (1.0f / c_scale) : 0.0f;
            float err = 0.0f;
            for (int i = lane; i < group_size; i += 32) {
                const float v = __bfloat162float(row_w[i]);
                int q = max(0, min(15, __float2int_rn((v - c_min) * inv_s)));
                const float d = v - fmaf(static_cast<float>(q), c_scale, c_min);
                err += d * d;
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                err += __shfl_down_sync(0xffffffffU, err, offset);
            }
            err = __shfl_sync(0xffffffffU, err, 0);
            if (err < best_err) {
                best_err = err;
                best_min = c_min;
                best_max = c_max;
            }
        }
    }

    const __half zero_f16 = __float2half(fmaxf(-FP16_MAX, fminf(FP16_MAX, best_min)));
    const float zero = __half2float(zero_f16);
    const float span = fmaxf(fminf(FP16_MAX, best_max) - zero, 0.0f);
    const __half scale_f16 = __float2half(fminf(FP16_MAX, span / 15.0f));
    const float scale = __half2float(scale_f16);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    if (lane == 0) {
        scale_zeros_out[warp_global] = __halves2half2(scale_f16, zero_f16);
    }

    const int words_per_group = group_size >> 3;
    uint32_t* row_out = packed_out + static_cast<size_t>(row) * (k >> 3) + (k_start >> 3);
    for (int w_idx = lane; w_idx < words_per_group; w_idx += 32) {
        uint32_t packed = 0U;
        const int base = w_idx << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = __bfloat162float(row_w[base + j]);
            int q = max(0, min(15, __float2int_rn((val - zero) * inv_scale)));
            packed |= static_cast<uint32_t>(q) << (j * 4);
        }
        row_out[w_idx] = packed;
    }
}

extern "C" __global__
__launch_bounds__(256)
void quantize_bf16_nf4(
    const __nv_bfloat16* __restrict__ weight,
    uint32_t* __restrict__ packed_out,
    __nv_bfloat16* __restrict__ scales_out,
    int n,
    int k,
    int group_size,
    int use_mse_clip
) {
    const int groups_per_row = k / group_size;
    const int total_groups = n * groups_per_row;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= total_groups) {
        return;
    }

    const int row = warp_global / groups_per_row;
    const int g = warp_global - row * groups_per_row;
    const int k_start = g * group_size;
    const __nv_bfloat16* row_w = weight + static_cast<size_t>(row) * k + k_start;

    float local_max = 0.0f;
    for (int i = lane; i < group_size; i += 32) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(row_w[i])));
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffU, local_max, offset));
    }
    const float amax = __shfl_sync(0xffffffffU, local_max, 0);

    float best_amax = amax;
    if (use_mse_clip && amax > 0.0f) {
        float best_err = 3.402823466e+38f;
        for (int c = 0; c < 8; ++c) {
            const float ratio = 1.0f - 0.03f * static_cast<float>(c);
            const float cand_s = __bfloat162float(__float2bfloat16(amax * ratio));
            const float inv_s = (cand_s > 0.0f) ? (1.0f / cand_s) : 0.0f;
            float err = 0.0f;
            for (int i = lane; i < group_size; i += 32) {
                const float v = __bfloat162float(row_w[i]);
                const int q = quantize_nf4_scalar(v * inv_s);
                const float d = v - NF4_LUT[q] * cand_s;
                err += d * d;
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                err += __shfl_down_sync(0xffffffffU, err, offset);
            }
            err = __shfl_sync(0xffffffffU, err, 0);
            if (err < best_err) {
                best_err = err;
                best_amax = amax * ratio;
            }
        }
    }

    const __nv_bfloat16 scale_bf16 = __float2bfloat16(best_amax);
    const float scale = __bfloat162float(scale_bf16);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    if (lane == 0) {
        scales_out[warp_global] = scale_bf16;
    }

    const int words_per_group = group_size >> 3;
    uint32_t* row_out = packed_out + static_cast<size_t>(row) * (k >> 3) + (k_start >> 3);
    for (int w_idx = lane; w_idx < words_per_group; w_idx += 32) {
        uint32_t packed = 0U;
        const int base = w_idx << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = __bfloat162float(row_w[base + j]);
            const int q = quantize_nf4_scalar(val * inv_scale);
            packed |= static_cast<uint32_t>(q) << (j * 4);
        }
        row_out[w_idx] = packed;
    }
}

// ============================================================================
// Standalone dequantize kernels: packed W4 [N, K/8] -> BF16 [N, K]
// ============================================================================

extern "C" __global__
__launch_bounds__(256)
void dequant_w4_sym_to_bf16(
    const uint32_t* __restrict__ packed,
    const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int n,
    int k,
    int group_size
) {
    const int k_words = k >> 3;
    const size_t total_words = static_cast<size_t>(n) * k_words;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const int groups_per_row = k / group_size;
    const int words_per_group = group_size >> 3;

    uint4* out_vec8 = reinterpret_cast<uint4*>(out);
    for (size_t w_global = idx; w_global < total_words; w_global += stride) {
        const int row = static_cast<int>(w_global / k_words);
        const int col_word = static_cast<int>(w_global - static_cast<size_t>(row) * k_words);
        const int g = col_word / words_per_group;
        const float s = __bfloat162float(scales[static_cast<size_t>(row) * groups_per_row + g]);
        const uint32_t p = packed[w_global];

        alignas(16) __nv_bfloat16 vals[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t nib = (p >> (j * 4)) & 0xFU;
            vals[j] = __float2bfloat16(unpack_s4_to_f32(nib) * s);
        }
        out_vec8[w_global] = *reinterpret_cast<const uint4*>(vals);
    }
}

extern "C" __global__
__launch_bounds__(256)
void dequant_w4_asym_to_bf16(
    const uint32_t* __restrict__ packed,
    const __half2* __restrict__ scale_zeros,
    __nv_bfloat16* __restrict__ out,
    int n,
    int k,
    int group_size
) {
    const int k_words = k >> 3;
    const size_t total_words = static_cast<size_t>(n) * k_words;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const int groups_per_row = k / group_size;
    const int words_per_group = group_size >> 3;

    uint4* out_vec8 = reinterpret_cast<uint4*>(out);
    for (size_t w_global = idx; w_global < total_words; w_global += stride) {
        const int row = static_cast<int>(w_global / k_words);
        const int col_word = static_cast<int>(w_global - static_cast<size_t>(row) * k_words);
        const int g = col_word / words_per_group;
        const float2 sz = __half22float2(scale_zeros[static_cast<size_t>(row) * groups_per_row + g]);
        const uint32_t p = packed[w_global];

        alignas(16) __nv_bfloat16 vals[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t nib = (p >> (j * 4)) & 0xFU;
            vals[j] = __float2bfloat16(fmaf(unpack_u4_to_f32(nib), sz.x, sz.y));
        }
        out_vec8[w_global] = *reinterpret_cast<const uint4*>(vals);
    }
}

extern "C" __global__
__launch_bounds__(256)
void dequant_nf4_to_bf16(
    const uint32_t* __restrict__ packed,
    const __nv_bfloat16* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    int n,
    int k,
    int group_size
) {
    const int k_words = k >> 3;
    const size_t total_words = static_cast<size_t>(n) * k_words;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const int groups_per_row = k / group_size;
    const int words_per_group = group_size >> 3;

    uint4* out_vec8 = reinterpret_cast<uint4*>(out);
    for (size_t w_global = idx; w_global < total_words; w_global += stride) {
        const int row = static_cast<int>(w_global / k_words);
        const int col_word = static_cast<int>(w_global - static_cast<size_t>(row) * k_words);
        const int g = col_word / words_per_group;
        const float s = __bfloat162float(scales[static_cast<size_t>(row) * groups_per_row + g]);
        const uint32_t p = packed[w_global];

        alignas(16) __nv_bfloat16 vals[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t nib = (p >> (j * 4)) & 0xFU;
            vals[j] = __float2bfloat16(NF4_LUT[nib] * s);
        }
        out_vec8[w_global] = *reinterpret_cast<const uint4*>(vals);
    }
}

// ============================================================================
// Engine 1: Low-Batch Bank-Conflict-Free GEMV (M = 1..4)
// MODE: 0 = Sym, 1 = Asym, 2 = NF4 (via warp-register __shfl_sync LUT!)
// ============================================================================

template <int M_TILE, int MODE>
__device__ __forceinline__ void w4_gemv_core(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const void* __restrict__ meta,
    __nv_bfloat16* __restrict__ out,
    int m_total,
    int n_total,
    int k_total,
    int group_shift
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_n = blockIdx.x * W4_WARPS_PER_BLOCK + warp_id;
    const int m_base = blockIdx.y * M_TILE;
    const int m_active = min(M_TILE, m_total - m_base);
    if (row_n >= n_total) {
        return;
    }

    // For NF4: load the 16-entry LUT into warp lanes 0..15 once -> 1-cycle __shfl_sync lookup!
    const float nf4_lane_val = (MODE == 2) ? NF4_LUT[lane & 15] : 0.0f;

    float acc[M_TILE];
    #pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        acc[mi] = 0.0f;
    }

    const int k_words = k_total >> 3;
    const int groups_per_row = k_total >> group_shift;
    const uint32_t* w_row = w_packed + static_cast<size_t>(row_n) * k_words;
    const __nv_bfloat16* sym_scales_row = (MODE != 1)
        ? (reinterpret_cast<const __nv_bfloat16*>(meta) + static_cast<size_t>(row_n) * groups_per_row)
        : nullptr;
    const __half2* asym_sz_row = (MODE == 1)
        ? (reinterpret_cast<const __half2*>(meta) + static_cast<size_t>(row_n) * groups_per_row)
        : nullptr;

    // Zero __syncthreads(), zero shared memory bank conflicts! X fits in L1 cache (<= 16 KB).
    for (int k_base = 0; k_base < k_total; k_base += 1024) {
        const int k_lane = k_base + (lane << 5);
        const bool valid_k = (k_lane < k_total);
        uint4 w4 = make_uint4(0U, 0U, 0U, 0U);
        float scale = 0.0f;
        float zero = 0.0f;
        if (valid_k) {
            w4 = __ldg(reinterpret_cast<const uint4*>(w_row + (k_lane >> 3)));
            const int g_idx = k_lane >> group_shift;
            if constexpr (MODE == 1) {
                const float2 sz = __half22float2(__ldg(&asym_sz_row[g_idx]));
                scale = sz.x;
                zero = sz.y;
            } else {
                scale = __bfloat162float(__ldg(&sym_scales_row[g_idx]));
            }
        }
        const uint32_t words[4] = { w4.x, w4.y, w4.z, w4.w };

        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t p = words[wi];
            float wf[8];
            if constexpr (MODE == 1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    wf[j] = valid_k ? fmaf(unpack_u4_to_f32((p >> (j * 4)) & 0xFU), scale, zero) : 0.0f;
                }
            } else if constexpr (MODE == 2) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int nib = static_cast<int>((p >> (j * 4)) & 0xFU);
                    const float lut_v = __shfl_sync(0xffffffffU, nf4_lane_val, nib);
                    wf[j] = valid_k ? (lut_v * scale) : 0.0f;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    wf[j] = valid_k ? (unpack_s4_to_f32((p >> (j * 4)) & 0xFU) * scale) : 0.0f;
                }
            }

            if (valid_k) {
                const int k_off = k_lane + (wi << 3);
                if (m_active == M_TILE) {
                    #pragma unroll
                    for (int mi = 0; mi < M_TILE; ++mi) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                            x + static_cast<size_t>(m_base + mi) * k_total + k_off
                        ));
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                        acc[mi] = fmaf(f0.x, wf[0], acc[mi]);
                        acc[mi] = fmaf(f0.y, wf[1], acc[mi]);
                        acc[mi] = fmaf(f1.x, wf[2], acc[mi]);
                        acc[mi] = fmaf(f1.y, wf[3], acc[mi]);
                        acc[mi] = fmaf(f2.x, wf[4], acc[mi]);
                        acc[mi] = fmaf(f2.y, wf[5], acc[mi]);
                        acc[mi] = fmaf(f3.x, wf[6], acc[mi]);
                        acc[mi] = fmaf(f3.y, wf[7], acc[mi]);
                    }
                } else {
                    for (int mi = 0; mi < m_active; ++mi) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                            x + static_cast<size_t>(m_base + mi) * k_total + k_off
                        ));
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                        acc[mi] = fmaf(f0.x, wf[0], acc[mi]);
                        acc[mi] = fmaf(f0.y, wf[1], acc[mi]);
                        acc[mi] = fmaf(f1.x, wf[2], acc[mi]);
                        acc[mi] = fmaf(f1.y, wf[3], acc[mi]);
                        acc[mi] = fmaf(f2.x, wf[4], acc[mi]);
                        acc[mi] = fmaf(f2.y, wf[5], acc[mi]);
                        acc[mi] = fmaf(f3.x, wf[6], acc[mi]);
                        acc[mi] = fmaf(f3.y, wf[7], acc[mi]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        if (mi < m_active) {
            float sum = acc[mi];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_down_sync(0xffffffffU, sum, offset);
            }
            if (lane == 0) {
                out[static_cast<size_t>(m_base + mi) * n_total + row_n] = __float2bfloat16(sum);
            }
        }
    }
}

// ============================================================================
// Engine 2: Tensor Core WMMA Fused-Dequant GEMM (M >= 4, 8, 16, 32, 64, ...)
//
// Tile: BM = 16, BN = 64, BK = 128; 4 warps (128 threads) per CTA.
// Each warp computes a 16x16 BF16->FP32 Tensor Core tile (4 warps cover BN = 64).
// Weight reads: 4 consecutive threads load 4 uint4 (64 bytes = 128 weights) per row
// -> 100% coalesced GDDR7 traffic, dequantized on-the-fly into bank-conflict-free
// shared memory s_w[64][128 + 8], then multiplied on BF16 Tensor Cores!
// ============================================================================

constexpr int WMMA_BM = 16;
constexpr int WMMA_BN = 64;
constexpr int WMMA_BK = 128;
constexpr int WMMA_STRIDE = WMMA_BK + 8; // +8 BF16 (16 B) padding eliminates shared-mem bank conflicts
constexpr int WMMA_THREADS = 128;        // 4 warps

template <int MODE>
__device__ __forceinline__ void w4_wmma_gemm_core(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const void* __restrict__ meta,
    __nv_bfloat16* __restrict__ out,
    int m_total,
    int n_total,
    int k_total,
    int group_shift
) {
    using namespace nvcuda;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_block = blockIdx.x * WMMA_BN;
    const int m_block = blockIdx.y * WMMA_BM;

    __shared__ __nv_bfloat16 s_x[WMMA_BM][WMMA_STRIDE];
    __shared__ __nv_bfloat16 s_w[WMMA_BN][WMMA_STRIDE];
    __shared__ float s_out[WMMA_BM][WMMA_BN];

    const float nf4_lane_val = (MODE == 2) ? NF4_LUT[lane & 15] : 0.0f;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    const int k_words = k_total >> 3;
    const int groups_per_row = k_total >> group_shift;
    const __nv_bfloat16* sym_scales = (MODE != 1) ? reinterpret_cast<const __nv_bfloat16*>(meta) : nullptr;
    const __half2* asym_sz = (MODE == 1) ? reinterpret_cast<const __half2*>(meta) : nullptr;

    for (int k_base = 0; k_base < k_total; k_base += WMMA_BK) {
        // 1. Cooperative load of X[m_block..m_block+16, k_base..k_base+128]:
        //    16 rows * 16 uint4/row = 256 uint4 total -> 2 uint4 per thread.
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * WMMA_THREADS;
            const int r = idx >> 4;        // 0..15
            const int v = idx & 15;        // 0..15 (each v is 8 BF16)
            const int gm = m_block + r;
            const int gk = k_base + (v << 3);
            uint4 x_vec = make_uint4(0U, 0U, 0U, 0U);
            if (gm < m_total && gk < k_total) {
                x_vec = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<size_t>(gm) * k_total + gk
                ));
            }
            reinterpret_cast<uint4*>(&s_x[r][v << 3])[0] = x_vec;
        }

        // 2. Cooperative load + fused dequant of W[n_block..n_block+64, k_base..k_base+128]:
        //    64 rows * 4 uint4/row (each uint4 = 32 weights) = 256 uint4 -> 2 uint4 per thread!
        //    4 consecutive threads load 1 row (64 contiguous bytes) -> 100% coalesced!
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * WMMA_THREADS;
            const int r = idx >> 2;        // 0..63
            const int q_chunk = idx & 3;   // 0..3 (each chunk = 32 weights)
            const int gn = n_block + r;
            const int gk = k_base + (q_chunk << 5);
            const bool valid_w = (gn < n_total && gk < k_total);
            uint4 w4 = make_uint4(0U, 0U, 0U, 0U);
            float scale = 0.0f;
            float zero = 0.0f;
            if (valid_w) {
                w4 = __ldg(reinterpret_cast<const uint4*>(
                    w_packed + static_cast<size_t>(gn) * k_words + (gk >> 3)
                ));
                const int g_idx = gk >> group_shift;
                if constexpr (MODE == 1) {
                    const float2 sz = __half22float2(
                        __ldg(&asym_sz[static_cast<size_t>(gn) * groups_per_row + g_idx])
                    );
                    scale = sz.x;
                    zero = sz.y;
                } else {
                    scale = __bfloat162float(
                        __ldg(&sym_scales[static_cast<size_t>(gn) * groups_per_row + g_idx])
                    );
                }
            }
            const uint32_t words[4] = { w4.x, w4.y, w4.z, w4.w };
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t p = words[wi];
                alignas(16) __nv_bfloat16 vals[8];
                if constexpr (MODE == 1) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        vals[j] = valid_w
                            ? __float2bfloat16(fmaf(unpack_u4_to_f32((p >> (j * 4)) & 0xFU), scale, zero))
                            : __float2bfloat16(0.0f);
                    }
                } else if constexpr (MODE == 2) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int nib = static_cast<int>((p >> (j * 4)) & 0xFU);
                        const float lut_v = __shfl_sync(0xffffffffU, nf4_lane_val, nib);
                        vals[j] = valid_w ? __float2bfloat16(lut_v * scale) : __float2bfloat16(0.0f);
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        vals[j] = valid_w
                            ? __float2bfloat16(unpack_s4_to_f32((p >> (j * 4)) & 0xFU) * scale)
                            : __float2bfloat16(0.0f);
                    }
                }
                *reinterpret_cast<uint4*>(&s_w[r][(q_chunk << 5) + (wi << 3)]) =
                    *reinterpret_cast<const uint4*>(vals);
            }
        }
        __syncthreads();

        // 3. 8 Tensor Core BF16->FP32 MMA steps (BK = 128 / 16 = 8).
        const int warp_n_off = warp_id * 16;
        #pragma unroll
        for (int ks = 0; ks < WMMA_BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b_frag;
            wmma::load_matrix_sync(a_frag, &s_x[0][ks], WMMA_STRIDE);
            wmma::load_matrix_sync(b_frag, &s_w[warp_n_off][ks], WMMA_STRIDE);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();
    }

    // Store warp's 16x16 FP32 accumulator into s_out, then write valid (m, n) as BF16.
    wmma::store_matrix_sync(&s_out[0][warp_id * 16], c_frag, WMMA_BN, wmma::mem_row_major);
    __syncthreads();

    // 16 * 64 = 1024 outputs -> 8 outputs per thread.
    for (int idx = tid; idx < WMMA_BM * WMMA_BN; idx += WMMA_THREADS) {
        const int r = idx / WMMA_BN;
        const int c = idx - r * WMMA_BN;
        const int gm = m_block + r;
        const int gn = n_block + c;
        if (gm < m_total && gn < n_total) {
            out[static_cast<size_t>(gm) * n_total + gn] = __float2bfloat16(s_out[r][c]);
        }
    }
}

// ============================================================================
// Engine 1b (Campaign VII M51): Spill-free single-unpack factored GEMV (M=1..4)
// Factors (scale, zero) outside the 32-weight inner loop:
//   sum_j x_j * (q_j * s + z) = s * sum_j(x_j * q_j) + z * sum_j(x_j)
// Eliminates 32 FMAs per 32 weights and eliminates M=2 local-memory spills.
// ============================================================================
template <int M_TILE, int WARPS_PER_BLOCK>
__device__ __forceinline__ void w4_asym_gemv_factored_core(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const __half2* __restrict__ asym_sz,
    __nv_bfloat16* __restrict__ out,
    int m_total,
    int n_total,
    int k_total,
    int group_shift
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int m_base = blockIdx.y * M_TILE;
    if (row_n >= n_total) {
        return;
    }

    float acc[M_TILE];
    #pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        acc[mi] = 0.0f;
    }

    const int k_words = k_total >> 3;
    const int groups_per_row = k_total >> group_shift;
    const uint32_t* w_row = w_packed + static_cast<size_t>(row_n) * k_words;
    const __half2* sz_row = asym_sz + static_cast<size_t>(row_n) * groups_per_row;

    for (int k_base = 0; k_base < k_total; k_base += 1024) {
        const int k_lane = k_base + (lane << 5);
        if (k_lane < k_total) {
            const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(w_row + (k_lane >> 3)));
            const float2 sz = __half22float2(__ldg(&sz_row[k_lane >> group_shift]));
            const uint32_t words[4] = { w4.x, w4.y, w4.z, w4.w };

            float q_dot[M_TILE];
            float x_sum[M_TILE];
            #pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                q_dot[mi] = 0.0f;
                x_sum[mi] = 0.0f;
            }

            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t p = words[wi];
                const float q0 = unpack_u4_to_f32(p & 0xFU);
                const float q1 = unpack_u4_to_f32((p >> 4) & 0xFU);
                const float q2 = unpack_u4_to_f32((p >> 8) & 0xFU);
                const float q3 = unpack_u4_to_f32((p >> 12) & 0xFU);
                const float q4 = unpack_u4_to_f32((p >> 16) & 0xFU);
                const float q5 = unpack_u4_to_f32((p >> 20) & 0xFU);
                const float q6 = unpack_u4_to_f32((p >> 24) & 0xFU);
                const float q7 = unpack_u4_to_f32((p >> 28) & 0xFU);
                const int k_off = k_lane + (wi << 3);

                #pragma unroll
                for (int mi = 0; mi < M_TILE; ++mi) {
                    const int gm = m_base + mi;
                    if (gm < m_total) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                            x + static_cast<size_t>(gm) * k_total + k_off
                        ));
                        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                        x_sum[mi] += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
                        q_dot[mi] = fmaf(f0.x, q0, q_dot[mi]);
                        q_dot[mi] = fmaf(f0.y, q1, q_dot[mi]);
                        q_dot[mi] = fmaf(f1.x, q2, q_dot[mi]);
                        q_dot[mi] = fmaf(f1.y, q3, q_dot[mi]);
                        q_dot[mi] = fmaf(f2.x, q4, q_dot[mi]);
                        q_dot[mi] = fmaf(f2.y, q5, q_dot[mi]);
                        q_dot[mi] = fmaf(f3.x, q6, q_dot[mi]);
                        q_dot[mi] = fmaf(f3.y, q7, q_dot[mi]);
                    }
                }
            }

            #pragma unroll
            for (int mi = 0; mi < M_TILE; ++mi) {
                acc[mi] = fmaf(q_dot[mi], sz.x, fmaf(x_sum[mi], sz.y, acc[mi]));
            }
        }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILE; ++mi) {
        const int gm = m_base + mi;
        if (gm < m_total) {
            float sum = acc[mi];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_down_sync(0xffffffffU, sum, offset);
            }
            if (lane == 0) {
                out[static_cast<size_t>(gm) * n_total + row_n] = __float2bfloat16(sum);
            }
        }
    }
}

// ============================================================================
// Engine 3 (Campaign VII M51-M52): SM120 Native mma.sync.m16n8k16 + 3-Stage
// 100%-Async cp.async Pipeline + In-Register Exact-FP16 Dequantization.
//
// Features:
//   - 100% asynchronous cp.async staging for X (16B), packed W4 (16B), and
//     FP16 (scale, zero) metadata (8B for g=32, 4B for g>=64).
//   - Zero unpacked weight traffic to shared memory (4x less SMEM than BF16).
//   - XOR-swizzled s_x for bank-conflict-free ldmatrix.x4.
//   - Exact FP16-precision vectorized nibble unpacking via 0x6400 magic +
//     __hsub2 + __hfma2 -> packed bf16x2 directly into MMA B operand registers.
//   - Single __syncthreads() per BK=64 tile and direct register epilogue.
//   - Requires K % 64 == 0 and group_size in {32, 64, 128} (verified by launcher).
// ============================================================================

__device__ __forceinline__ void w4_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0U, 0U, 0U, 0U);
    }
}

__device__ __forceinline__ void w4_cp_async_ca_8(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint2*>(smem_ptr) = make_uint2(0U, 0U);
    }
}

__device__ __forceinline__ void w4_cp_async_ca_4(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint32_t*>(smem_ptr) = 0U;
    }
}

__device__ __forceinline__ void w4_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void w4_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void w4_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void w4_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ uint32_t w4_dequant_u4_pair_fp16_to_bf16x2(
    uint32_t word, uint32_t byte_shift, __half2 scale_h2, __half2 zero_h2
) {
    uint32_t bp = (word >> byte_shift) & 0xFFU;
    uint32_t biased = ((bp & 0x0FU) | ((bp & 0xF0U) << 12)) | 0x64006400U;
    uint32_t c1024 = 0x64006400U;
    __half2 q2 = __hsub2(
        *reinterpret_cast<const __half2*>(&biased),
        *reinterpret_cast<const __half2*>(&c1024)
    );
    __half2 w2 = __hfma2(q2, scale_h2, zero_h2);
    float2 wf = __half22float2(w2);
    __nv_bfloat162 bf = __float22bfloat162_rn(wf);
    return *reinterpret_cast<const uint32_t*>(&bf);
}

template <int BM, int BN, int WARPS_M, int WARPS_N, int STAGES>
__device__ __forceinline__ void w4_asym_mma_sm120_core(
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ w_packed,
    const __half2* __restrict__ asym_sz,
    __nv_bfloat16* __restrict__ out,
    int m_total,
    int n_total,
    int k_total,
    int group_shift
) {
    constexpr int BK = 64;
    constexpr int BK_WORDS = BK / 8;         // 8 uint32 words = 32 bytes
    constexpr int BK_VECS = BK / 8;          // 8 uint4 (16B) chunks
    constexpr int NUM_WARPS = WARPS_M * WARPS_N;
    constexpr int THREADS = NUM_WARPS * 32;
    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int WM_TILES = WM / 16;
    constexpr int WN_TILES = WN / 8;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    const int n_block = blockIdx.x * BN;
    const int m_block = blockIdx.y * BM;
    const int num_tiles = k_total / BK;
    if (num_tiles <= 0) {
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 s_x[STAGES][BM][BK];
    __shared__ __align__(16) uint32_t s_w[STAGES][BN][BK_WORDS];
    __shared__ __align__(16) __half2 s_sz[STAGES][BN][2];

    float c_acc[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            c_acc[mi][ni][0] = 0.0f;
            c_acc[mi][ni][1] = 0.0f;
            c_acc[mi][ni][2] = 0.0f;
            c_acc[mi][ni][3] = 0.0f;
        }
    }

    const int k_words_total = k_total >> 3;
    const int groups_per_row = k_total >> group_shift;
    const bool is_g32 = (group_shift == 5);

    auto issue_stage = [&](int st, int k_tile) {
        const int k_base = k_tile * BK;
        constexpr int X_TOTAL_VECS = BM * BK_VECS;
        #pragma unroll
        for (int idx = tid; idx < X_TOTAL_VECS; idx += THREADS) {
            const int r = idx >> 3;
            const int c = idx & 7;
            const int c_swz = c ^ (r & 7);
            const int gm = m_block + r;
            const int gk = k_base + (c << 3);
            w4_cp_async_cg_16(
                &s_x[st][r][c_swz << 3],
                x + static_cast<size_t>(gm) * k_total + gk,
                gm < m_total
            );
        }
        constexpr int W_TOTAL_VECS = BN * 2;
        #pragma unroll
        for (int idx = tid; idx < W_TOTAL_VECS; idx += THREADS) {
            const int r = idx >> 1;
            const int c = idx & 1;
            const int gn = n_block + r;
            const int gk_word = (k_base >> 3) + (c << 2);
            w4_cp_async_cg_16(
                &s_w[st][r][c << 2],
                w_packed + static_cast<size_t>(gn) * k_words_total + gk_word,
                gn < n_total
            );
        }
        if (is_g32) {
            #pragma unroll
            for (int r = tid; r < BN; r += THREADS) {
                const int gn = n_block + r;
                const int g_idx = k_base >> 5;
                w4_cp_async_ca_8(
                    &s_sz[st][r][0],
                    &asym_sz[static_cast<size_t>(gn) * groups_per_row + g_idx],
                    gn < n_total
                );
            }
        } else {
            #pragma unroll
            for (int r = tid; r < BN; r += THREADS) {
                const int gn = n_block + r;
                const int g_idx = k_base >> group_shift;
                w4_cp_async_ca_4(
                    &s_sz[st][r][0],
                    &asym_sz[static_cast<size_t>(gn) * groups_per_row + g_idx],
                    gn < n_total
                );
            }
        }
        w4_cp_async_commit();
    };

    const int preload = min(STAGES - 1, num_tiles);
    for (int s = 0; s < preload; ++s) {
        issue_stage(s, s);
    }
    if (preload >= STAGES - 1) {
        w4_cp_async_wait<STAGES - 2>();
    } else {
        w4_cp_async_wait<0>();
    }
    __syncthreads();

    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;
    const uint32_t byte_shift = static_cast<uint32_t>(t_in_g << 3);
    const int ldm_row_off = lane & 15;
    const int ldm_col_bit = (lane >> 4) & 1;

    for (int t = 0; t < num_tiles; ++t) {
        const int cur_st = t % STAGES;
        const int next_t = t + STAGES - 1;

        #pragma unroll
        for (int g_sub = 0; g_sub < 2; ++g_sub) {
            uint32_t a0[WM_TILES][4];
            uint32_t a1[WM_TILES][4];
            #pragma unroll
            for (int mi = 0; mi < WM_TILES; ++mi) {
                const int r_ldm = warp_m * WM + mi * 16 + ldm_row_off;
                const int c0 = ((g_sub << 2) + ldm_col_bit) ^ (r_ldm & 7);
                const int c1 = ((g_sub << 2) + 2 + ldm_col_bit) ^ (r_ldm & 7);
                w4_ldmatrix_x4(a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], &s_x[cur_st][r_ldm][c0 << 3]);
                w4_ldmatrix_x4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], &s_x[cur_st][r_ldm][c1 << 3]);
            }

            const int sz_slot = is_g32 ? g_sub : 0;
            #pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                const int w_r = warp_n * WN + ni * 8 + g_id;
                const uint4 w4 = *reinterpret_cast<const uint4*>(&s_w[cur_st][w_r][g_sub << 2]);
                const __half2 sz_raw = s_sz[cur_st][w_r][sz_slot];
                const __half2 s_h2 = __low2half2(sz_raw);
                const __half2 z_h2 = __high2half2(sz_raw);
                const uint32_t b00 = w4_dequant_u4_pair_fp16_to_bf16x2(w4.x, byte_shift, s_h2, z_h2);
                const uint32_t b01 = w4_dequant_u4_pair_fp16_to_bf16x2(w4.y, byte_shift, s_h2, z_h2);
                const uint32_t b10 = w4_dequant_u4_pair_fp16_to_bf16x2(w4.z, byte_shift, s_h2, z_h2);
                const uint32_t b11 = w4_dequant_u4_pair_fp16_to_bf16x2(w4.w, byte_shift, s_h2, z_h2);

                #pragma unroll
                for (int mi = 0; mi < WM_TILES; ++mi) {
                    w4_mma_m16n8k16_bf16(
                        c_acc[mi][ni][0], c_acc[mi][ni][1], c_acc[mi][ni][2], c_acc[mi][ni][3],
                        a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3],
                        b00, b01,
                        c_acc[mi][ni][0], c_acc[mi][ni][1], c_acc[mi][ni][2], c_acc[mi][ni][3]
                    );
                    w4_mma_m16n8k16_bf16(
                        c_acc[mi][ni][0], c_acc[mi][ni][1], c_acc[mi][ni][2], c_acc[mi][ni][3],
                        a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3],
                        b10, b11,
                        c_acc[mi][ni][0], c_acc[mi][ni][1], c_acc[mi][ni][2], c_acc[mi][ni][3]
                    );
                }
            }
        }

        if (next_t < num_tiles) {
            issue_stage(next_t % STAGES, next_t);
            w4_cp_async_wait<STAGES - 2>();
        } else {
            w4_cp_async_wait<0>();
        }
        __syncthreads();
    }

    const bool even_n = ((n_total & 1) == 0);
    #pragma unroll
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int gm0 = m_block + warp_m * WM + mi * 16 + g_id;
        const int gm1 = gm0 + 8;
        #pragma unroll
        for (int ni = 0; ni < WN_TILES; ++ni) {
            const int gn0 = n_block + warp_n * WN + ni * 8 + (t_in_g << 1);
            if (even_n && gn0 + 1 < n_total) {
                if (gm0 < m_total) {
                    *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<size_t>(gm0) * n_total + gn0]) =
                        __float22bfloat162_rn(make_float2(c_acc[mi][ni][0], c_acc[mi][ni][1]));
                }
                if (gm1 < m_total) {
                    *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<size_t>(gm1) * n_total + gn0]) =
                        __float22bfloat162_rn(make_float2(c_acc[mi][ni][2], c_acc[mi][ni][3]));
                }
            } else {
                if (gm0 < m_total) {
                    if (gn0 < n_total) out[static_cast<size_t>(gm0) * n_total + gn0] = __float2bfloat16(c_acc[mi][ni][0]);
                    if (gn0 + 1 < n_total) out[static_cast<size_t>(gm0) * n_total + gn0 + 1] = __float2bfloat16(c_acc[mi][ni][1]);
                }
                if (gm1 < m_total) {
                    if (gn0 < n_total) out[static_cast<size_t>(gm1) * n_total + gn0] = __float2bfloat16(c_acc[mi][ni][2]);
                    if (gn0 + 1 < n_total) out[static_cast<size_t>(gm1) * n_total + gn0 + 1] = __float2bfloat16(c_acc[mi][ni][3]);
                }
            }
        }
    }
}

#define DEFINE_W4_GEMV(NAME, M_TILE, MODE) \
extern "C" __global__ \
__launch_bounds__(W4_BLOCK_THREADS) \
void NAME( \
    const __nv_bfloat16* __restrict__ x, \
    const uint32_t* __restrict__ w_packed, \
    const void* __restrict__ meta, \
    __nv_bfloat16* __restrict__ out, \
    int m_total, \
    int n_total, \
    int k_total, \
    int group_shift \
) { \
    w4_gemv_core<M_TILE, MODE>(x, w_packed, meta, out, m_total, n_total, k_total, group_shift); \
}

#define DEFINE_W4_ASYM_GEMV_FACTORED(NAME, M_TILE, WARPS) \
extern "C" __global__ \
__launch_bounds__((WARPS) * 32) \
void NAME( \
    const __nv_bfloat16* __restrict__ x, \
    const uint32_t* __restrict__ w_packed, \
    const void* __restrict__ meta, \
    __nv_bfloat16* __restrict__ out, \
    int m_total, \
    int n_total, \
    int k_total, \
    int group_shift \
) { \
    w4_asym_gemv_factored_core<M_TILE, WARPS>( \
        x, w_packed, reinterpret_cast<const __half2*>(meta), out, m_total, n_total, k_total, group_shift \
    ); \
}

#define DEFINE_W4_WMMA(NAME, MODE) \
extern "C" __global__ \
__launch_bounds__(WMMA_THREADS) \
void NAME( \
    const __nv_bfloat16* __restrict__ x, \
    const uint32_t* __restrict__ w_packed, \
    const void* __restrict__ meta, \
    __nv_bfloat16* __restrict__ out, \
    int m_total, \
    int n_total, \
    int k_total, \
    int group_shift \
) { \
    w4_wmma_gemm_core<MODE>(x, w_packed, meta, out, m_total, n_total, k_total, group_shift); \
}

#define DEFINE_W4_ASYM_MMA(NAME, BM, BN, WM, WN, STAGES) \
extern "C" __global__ \
__launch_bounds__((WM) * (WN) * 32) \
void NAME( \
    const __nv_bfloat16* __restrict__ x, \
    const uint32_t* __restrict__ w_packed, \
    const void* __restrict__ meta, \
    __nv_bfloat16* __restrict__ out, \
    int m_total, \
    int n_total, \
    int k_total, \
    int group_shift \
) { \
    w4_asym_mma_sm120_core<BM, BN, WM, WN, STAGES>( \
        x, w_packed, reinterpret_cast<const __half2*>(meta), out, m_total, n_total, k_total, group_shift \
    ); \
}

DEFINE_W4_GEMV(w4_sym_linear_m1, 1, 0)
DEFINE_W4_GEMV(w4_sym_linear_m2, 2, 0)
DEFINE_W4_GEMV(w4_sym_linear_m4, 4, 0)
DEFINE_W4_WMMA(w4_sym_linear_wmma, 0)

DEFINE_W4_ASYM_GEMV_FACTORED(w4_asym_linear_m1, 1, 8)
DEFINE_W4_ASYM_GEMV_FACTORED(w4_asym_linear_m1_small_n, 1, 4)
DEFINE_W4_ASYM_GEMV_FACTORED(w4_asym_linear_m2, 2, 8)
DEFINE_W4_ASYM_GEMV_FACTORED(w4_asym_linear_m2_small_n, 2, 4)
DEFINE_W4_ASYM_GEMV_FACTORED(w4_asym_linear_m4, 4, 8)
DEFINE_W4_GEMV(w4_legacy_asym_m1, 1, 1)
DEFINE_W4_GEMV(w4_legacy_asym_m2, 2, 1)
DEFINE_W4_GEMV(w4_legacy_asym_m4, 4, 1)
DEFINE_W4_WMMA(w4_asym_linear_wmma, 1)
DEFINE_W4_ASYM_MMA(w4_asym_linear_mma_16x64, 16, 64, 1, 4, 3)
DEFINE_W4_ASYM_MMA(w4_asym_linear_mma_32x64, 32, 64, 2, 2, 3)
DEFINE_W4_ASYM_MMA(w4_asym_linear_mma_64x64, 64, 64, 2, 2, 3)

DEFINE_W4_GEMV(w4_nf4_linear_m1, 1, 2)
DEFINE_W4_GEMV(w4_nf4_linear_m2, 2, 2)
DEFINE_W4_GEMV(w4_nf4_linear_m4, 4, 2)
DEFINE_W4_WMMA(w4_nf4_linear_wmma, 2)
