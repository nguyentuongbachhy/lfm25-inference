#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>

constexpr int FP8_QUANTIZE_BLOCK_SIZE = 256;
constexpr int MXFP8_WARP_SIZE = 32;
constexpr float E4M3_MAX_FINITE = 448.0f;

extern "C" __global__
__launch_bounds__(FP8_QUANTIZE_BLOCK_SIZE)
void quantize_bf16_e4m3(
    const __nv_bfloat16* __restrict__ input,
    unsigned char* __restrict__ output,
    size_t numel,
    float scale
) {
    const size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    const size_t stride = blockDim.x * gridDim.x;

    // Fast 128-bit vectorized path (8 BF16 -> 8 E4M3 per thread iteration)
    const size_t vec8_count = numel >> 3;
    const uint4* __restrict__ in_vec8 = reinterpret_cast<const uint4*>(input);
    uint2* __restrict__ out_vec8 = reinterpret_cast<uint2*>(output);

    for (size_t idx = tid; idx < vec8_count; idx += stride) {
        const uint4 raw = in_vec8[idx];
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        const __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
        const __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);

        const float2 f0 = __bfloat1622float2(p0);
        const float2 f1 = __bfloat1622float2(p1);
        const float2 f2 = __bfloat1622float2(p2);
        const float2 f3 = __bfloat1622float2(p3);

        uint32_t lo = 0U;
        lo |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f0.x * scale, __NV_SATFINITE, __NV_E4M3));
        lo |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f0.y * scale, __NV_SATFINITE, __NV_E4M3)) << 8U;
        lo |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f1.x * scale, __NV_SATFINITE, __NV_E4M3)) << 16U;
        lo |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f1.y * scale, __NV_SATFINITE, __NV_E4M3)) << 24U;

        uint32_t hi = 0U;
        hi |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f2.x * scale, __NV_SATFINITE, __NV_E4M3));
        hi |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f2.y * scale, __NV_SATFINITE, __NV_E4M3)) << 8U;
        hi |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f3.x * scale, __NV_SATFINITE, __NV_E4M3)) << 16U;
        hi |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f3.y * scale, __NV_SATFINITE, __NV_E4M3)) << 24U;

        uint2 out_pack;
        out_pack.x = lo;
        out_pack.y = hi;
        out_vec8[idx] = out_pack;
    }

    const size_t tail_start = vec8_count << 3;
    for (size_t idx = tail_start + tid; idx < numel; idx += stride) {
        output[idx] = __nv_cvt_float_to_fp8(
            __bfloat162float(input[idx]) * scale,
            __NV_SATFINITE,
            __NV_E4M3
        );
    }
}

// Pass 1 for GPU-side dynamic tensorwide FP8 scaling: compute global absmax into `amax_bits`
// (caller must zero `amax_bits` before launch). Uses 128-bit vectorized loads + warp/block reduce.
extern "C" __global__
__launch_bounds__(FP8_QUANTIZE_BLOCK_SIZE)
void absmax_bf16_reduce(
    const __nv_bfloat16* __restrict__ input,
    uint32_t* __restrict__ amax_bits,
    size_t numel
) {
    const size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    const size_t stride = blockDim.x * gridDim.x;
    float local_max = 0.0f;

    const size_t vec8_count = numel >> 3;
    const uint4* __restrict__ in_vec8 = reinterpret_cast<const uint4*>(input);
    for (size_t idx = tid; idx < vec8_count; idx += stride) {
        const uint4 raw = in_vec8[idx];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        local_max = fmaxf(local_max, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        local_max = fmaxf(local_max, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        local_max = fmaxf(local_max, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    const size_t tail_start = vec8_count << 3;
    for (size_t idx = tail_start + tid; idx < numel; idx += stride) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(input[idx])));
    }

    // Warp reduction
    #pragma unroll
    for (uint32_t offset = 16U; offset > 0U; offset >>= 1U) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffU, local_max, offset));
    }

    __shared__ float warp_max[FP8_QUANTIZE_BLOCK_SIZE / 32];
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    if (lane == 0U) {
        warp_max[warp] = local_max;
    }
    __syncthreads();

    if (warp == 0U) {
        float val = (lane < (FP8_QUANTIZE_BLOCK_SIZE / 32)) ? warp_max[lane] : 0.0f;
        #pragma unroll
        for (uint32_t offset = 16U; offset > 0U; offset >>= 1U) {
            val = fmaxf(val, __shfl_down_sync(0xffffffffU, val, offset));
        }
        if (lane == 0U && val > 0.0f) {
            // Non-negative finite IEEE-754 f32 values preserve ordering as u32 bits.
            atomicMax(amax_bits, __float_as_uint(val));
        }
    }
}

// Pass 2 for GPU-side dynamic tensorwide FP8 scaling: reads device `amax_bits`,
// writes `dequant_scale_out[0] = max(amax, 1e-12) / 448.0`, and quantizes `input -> output`.
extern "C" __global__
__launch_bounds__(FP8_QUANTIZE_BLOCK_SIZE)
void quantize_bf16_e4m3_dynamic(
    const __nv_bfloat16* __restrict__ input,
    unsigned char* __restrict__ output,
    const uint32_t* __restrict__ amax_bits,
    float* __restrict__ dequant_scale_out,
    size_t numel
) {
    const float amax = __uint_as_float(amax_bits[0]);
    const float safe_amax = (isfinite(amax) && amax > 1e-12f) ? amax : 1.0f;
    const float scale = E4M3_MAX_FINITE / safe_amax;
    const size_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    const size_t stride = blockDim.x * gridDim.x;

    if (tid == 0) {
        dequant_scale_out[0] = safe_amax / E4M3_MAX_FINITE;
    }

    const size_t vec8_count = numel >> 3;
    const uint4* __restrict__ in_vec8 = reinterpret_cast<const uint4*>(input);
    uint2* __restrict__ out_vec8 = reinterpret_cast<uint2*>(output);

    for (size_t idx = tid; idx < vec8_count; idx += stride) {
        const uint4 raw = in_vec8[idx];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));

        uint32_t lo = 0U;
        lo |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f0.x * scale, __NV_SATFINITE, __NV_E4M3));
        lo |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f0.y * scale, __NV_SATFINITE, __NV_E4M3)) << 8U;
        lo |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f1.x * scale, __NV_SATFINITE, __NV_E4M3)) << 16U;
        lo |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f1.y * scale, __NV_SATFINITE, __NV_E4M3)) << 24U;

        uint32_t hi = 0U;
        hi |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f2.x * scale, __NV_SATFINITE, __NV_E4M3));
        hi |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f2.y * scale, __NV_SATFINITE, __NV_E4M3)) << 8U;
        hi |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f3.x * scale, __NV_SATFINITE, __NV_E4M3)) << 16U;
        hi |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f3.y * scale, __NV_SATFINITE, __NV_E4M3)) << 24U;

        uint2 out_pack;
        out_pack.x = lo;
        out_pack.y = hi;
        out_vec8[idx] = out_pack;
    }

    const size_t tail_start = vec8_count << 3;
    for (size_t idx = tail_start + tid; idx < numel; idx += stride) {
        output[idx] = __nv_cvt_float_to_fp8(
            __bfloat162float(input[idx]) * scale,
            __NV_SATFINITE,
            __NV_E4M3
        );
    }
}

// Native Blackwell MXFP8 Block-32 quantizer with cuBLASLt 128x4 (512-byte) swizzled UE8M0 scale tiles.
extern "C" __global__
__launch_bounds__(FP8_QUANTIZE_BLOCK_SIZE)
void quantize_bf16_mxfp8_vec32(
    const __nv_bfloat16* __restrict__ input,
    unsigned char* __restrict__ output,
    unsigned char* __restrict__ scales,
    size_t outer,
    size_t inner,
    size_t scale_storage_len
) {
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    const uint32_t warps_per_block = blockDim.x >> 5U;
    const size_t logical_block =
        static_cast<size_t>(blockIdx.x) * warps_per_block + warp;
    const size_t inner_blocks = inner >> 5U;
    const size_t total_blocks = outer * inner_blocks;
    if (logical_block >= total_blocks) {
        return;
    }

    const size_t outer_index = logical_block / inner_blocks;
    const size_t inner_block = logical_block - outer_index * inner_blocks;
    const size_t column = inner_block * MXFP8_WARP_SIZE + lane;
    const size_t index = outer_index * inner + column;

    const float value = __bfloat162float(input[index]);
    float amax = fabsf(value);
    #pragma unroll
    for (uint32_t offset = 16U; offset > 0U; offset >>= 1U) {
        amax = fmaxf(amax, __shfl_down_sync(0xffffffffU, amax, offset));
    }

    uint32_t scale_bits = 127U;
    if (lane == 0U && amax > 0.0f) {
        const float raw_scale = amax / E4M3_MAX_FINITE;
        scale_bits = static_cast<uint32_t>(__nv_cvt_float_to_e8m0(
            raw_scale,
            __NV_SATFINITE,
            cudaRoundPosInf
        ));
        if (scale_bits == 0xffU) {
            scale_bits = 0xfeU;
        }
    }
    scale_bits = __shfl_sync(0xffffffffU, scale_bits, 0);
    const float inv_scale = (scale_bits > 0U && scale_bits < 254U)
        ? __uint_as_float((254U - scale_bits) << 23U)
        : ldexpf(1.0f, 127 - static_cast<int>(scale_bits));
    output[index] = __nv_cvt_float_to_fp8(
        value * inv_scale,
        __NV_SATFINITE,
        __NV_E4M3
    );

    if (lane == 0U) {
        const size_t outer_tile = outer_index >> 7U;
        const size_t local_outer = outer_index & 127U;
        const size_t inner_tile = inner_block >> 2U;
        const size_t local_inner = inner_block & 3U;
        const size_t inner_tiles = (inner_blocks + 3U) >> 2U;
        const size_t tile = outer_tile * inner_tiles + inner_tile;
        const size_t local_offset =
            (local_outer & 31U) * 16U + (local_outer >> 5U) * 4U + local_inner;
        const size_t scale_offset = tile * 512U + local_offset;
        if (scale_offset < scale_storage_len) {
            scales[scale_offset] = static_cast<unsigned char>(scale_bits);
        }
    }
}
