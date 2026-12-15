#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>

constexpr int KV_CACHE_LFM2_BLOCK_SIZE = 256;

constexpr uint32_t LFM2_NUM_KV_HEADS = 8U;
constexpr uint32_t LFM2_HEAD_DIM = 64U;
constexpr uint32_t LFM2_PAIRS_PER_HEAD = LFM2_HEAD_DIM >> 1;
constexpr uint32_t LFM2_PAIRS_PER_TOKEN =
    LFM2_NUM_KV_HEADS * LFM2_PAIRS_PER_HEAD;

template <int PAGE_SIZE>
struct PageTraits;

template <>
struct PageTraits<16> {
    static constexpr uint32_t SHIFT = 4U;
    static constexpr size_t MASK = 15U;
};

template <>
struct PageTraits<32> {
    static constexpr uint32_t SHIFT = 5U;
    static constexpr size_t MASK = 31U;
};

template <int PAGE_SIZE>
__device__ __forceinline__ void kv_cache_write_lfm2_bf16_body(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ key_cache,
    __nv_bfloat16* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping,
    size_t num_tokens,
    size_t num_pages
) {
    const size_t token = blockIdx.x;

    if (token >= num_tokens) {
        return;
    }

    const int64_t slot = slot_mapping[token];

    if (slot < 0) {
        return;
    }

    const size_t physical_slot =
        static_cast<size_t>(slot);

    const size_t page =
        physical_slot >> PageTraits<PAGE_SIZE>::SHIFT;

    if (page >= num_pages) {
        return;
    }

    const size_t page_offset =
        physical_slot & PageTraits<PAGE_SIZE>::MASK;

    constexpr size_t cache_head_stride =
        PAGE_SIZE * LFM2_PAIRS_PER_HEAD;

    constexpr size_t cache_page_stride =
        LFM2_NUM_KV_HEADS * cache_head_stride;

    const size_t source_base =
        token * LFM2_PAIRS_PER_TOKEN;

    const size_t cache_page_base =
        page * cache_page_stride;

    const size_t cache_offset_base =
        page_offset * LFM2_PAIRS_PER_HEAD;

    const __nv_bfloat162* __restrict__ key_vec =
        reinterpret_cast<const __nv_bfloat162*>(key);

    const __nv_bfloat162* __restrict__ value_vec =
        reinterpret_cast<const __nv_bfloat162*>(value);

    __nv_bfloat162* __restrict__ key_cache_vec =
        reinterpret_cast<__nv_bfloat162*>(key_cache);

    __nv_bfloat162* __restrict__ value_cache_vec =
        reinterpret_cast<__nv_bfloat162*>(value_cache);

    for (
        uint32_t work = threadIdx.x;
        work < LFM2_PAIRS_PER_TOKEN;
        work += blockDim.x
    ) {
        const uint32_t head = work >> 5;
        const uint32_t pair = work & 31U;

        const size_t source_index =
            source_base + work;

        const size_t cache_index =
            cache_page_base
            + head * cache_head_stride
            + cache_offset_base
            + pair;

        const __nv_bfloat162 key_value =
            key_vec[source_index];

        const __nv_bfloat162 value_value =
            value_vec[source_index];

        key_cache_vec[cache_index] =
            key_value;

        value_cache_vec[cache_index] =
            value_value;
    }
}

extern "C" __global__
__launch_bounds__(KV_CACHE_LFM2_BLOCK_SIZE)
void kv_cache_write_lfm2_bf16_ps16(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ key_cache,
    __nv_bfloat16* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping,
    size_t num_tokens,
    size_t num_pages
) {
    kv_cache_write_lfm2_bf16_body<16>(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        num_tokens,
        num_pages
    );
}

extern "C" __global__
__launch_bounds__(KV_CACHE_LFM2_BLOCK_SIZE)
void kv_cache_write_lfm2_bf16_ps32(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ key_cache,
    __nv_bfloat16* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping,
    size_t num_tokens,
    size_t num_pages
) {
    kv_cache_write_lfm2_bf16_body<32>(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        num_tokens,
        num_pages
    );
}

// Per-(token, KV-head) dynamic E4M3 quantization during KV write.
// 256 threads = 8 warps = 8 KV heads; each warp quantizes 64 elements of K and V
// independently so incremental appends never requantize existing page tokens and
// published prefix pages remain strictly immutable.
template <int PAGE_SIZE>
__device__ __forceinline__ void kv_cache_write_lfm2_fp8_e4m3_body(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    uint8_t* __restrict__ key_cache,
    uint8_t* __restrict__ value_cache,
    float* __restrict__ key_scales,
    float* __restrict__ value_scales,
    const int64_t* __restrict__ slot_mapping,
    size_t num_tokens,
    size_t num_pages
) {
    const size_t token = blockIdx.x;
    if (token >= num_tokens) {
        return;
    }
    const int64_t slot = slot_mapping[token];
    if (slot < 0) {
        return;
    }
    const size_t physical_slot = static_cast<size_t>(slot);
    const size_t page = physical_slot >> PageTraits<PAGE_SIZE>::SHIFT;
    if (page >= num_pages) {
        return;
    }
    const size_t page_offset = physical_slot & PageTraits<PAGE_SIZE>::MASK;

    const uint32_t warp = threadIdx.x >> 5;   // 0..7 = KV head
    const uint32_t lane = threadIdx.x & 31U;  // 0..31 -> dims lane and lane + 32
    if (warp >= LFM2_NUM_KV_HEADS) {
        return;
    }

    const size_t src_base = (token * LFM2_NUM_KV_HEADS + warp) * LFM2_HEAD_DIM;
    const size_t vec_idx = (page * LFM2_NUM_KV_HEADS + warp) * PAGE_SIZE + page_offset;
    const size_t dst_base = vec_idx * LFM2_HEAD_DIM;

    const float k0 = __bfloat162float(key[src_base + lane]);
    const float k1 = __bfloat162float(key[src_base + lane + 32U]);
    float k_amax = fmaxf(
        isfinite(k0) ? fabsf(k0) : 0.0f,
        isfinite(k1) ? fabsf(k1) : 0.0f
    );
    #pragma unroll
    for (uint32_t delta = 16U; delta > 0U; delta >>= 1U) {
        k_amax = fmaxf(k_amax, __shfl_xor_sync(0xffffffffU, k_amax, delta));
    }
    // Clamp tiny positive/subnormal amax to >= 1e-12f so inv_scale (448 / amax)
    // never overflows to +INF and scale (amax / 448) never underflows to subnormal/zero.
    // All-zero heads use scale=1.0f, inv=0.0f so zeros remain exact.
    constexpr float kMinFiniteAmax = 1e-12f;
    const float k_eff = fmaxf(k_amax, kMinFiniteAmax);
    const float k_scale = (k_amax > 0.0f) ? (k_eff / 448.0f) : 1.0f;
    const float k_inv = (k_amax > 0.0f) ? (448.0f / k_eff) : 0.0f;
    if (lane == 0U) {
        key_scales[vec_idx] = k_scale;
    }
    key_cache[dst_base + lane] = __nv_cvt_float_to_fp8(
        isfinite(k0) ? (k0 * k_inv) : k0,
        __NV_SATFINITE,
        __NV_E4M3
    );
    key_cache[dst_base + lane + 32U] = __nv_cvt_float_to_fp8(
        isfinite(k1) ? (k1 * k_inv) : k1,
        __NV_SATFINITE,
        __NV_E4M3
    );

    const float v0 = __bfloat162float(value[src_base + lane]);
    const float v1 = __bfloat162float(value[src_base + lane + 32U]);
    float v_amax = fmaxf(
        isfinite(v0) ? fabsf(v0) : 0.0f,
        isfinite(v1) ? fabsf(v1) : 0.0f
    );
    #pragma unroll
    for (uint32_t delta = 16U; delta > 0U; delta >>= 1U) {
        v_amax = fmaxf(v_amax, __shfl_xor_sync(0xffffffffU, v_amax, delta));
    }
    const float v_eff = fmaxf(v_amax, kMinFiniteAmax);
    const float v_scale = (v_amax > 0.0f) ? (v_eff / 448.0f) : 1.0f;
    const float v_inv = (v_amax > 0.0f) ? (448.0f / v_eff) : 0.0f;
    if (lane == 0U) {
        value_scales[vec_idx] = v_scale;
    }
    value_cache[dst_base + lane] = __nv_cvt_float_to_fp8(
        isfinite(v0) ? (v0 * v_inv) : v0,
        __NV_SATFINITE,
        __NV_E4M3
    );
    value_cache[dst_base + lane + 32U] = __nv_cvt_float_to_fp8(
        isfinite(v1) ? (v1 * v_inv) : v1,
        __NV_SATFINITE,
        __NV_E4M3
    );
}

extern "C" __global__
__launch_bounds__(KV_CACHE_LFM2_BLOCK_SIZE)
void kv_cache_write_lfm2_fp8_e4m3_ps16(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    uint8_t* __restrict__ key_cache,
    uint8_t* __restrict__ value_cache,
    float* __restrict__ key_scales,
    float* __restrict__ value_scales,
    const int64_t* __restrict__ slot_mapping,
    size_t num_tokens,
    size_t num_pages
) {
    kv_cache_write_lfm2_fp8_e4m3_body<16>(
        key, value, key_cache, value_cache, key_scales, value_scales,
        slot_mapping, num_tokens, num_pages
    );
}

extern "C" __global__
__launch_bounds__(KV_CACHE_LFM2_BLOCK_SIZE)
void kv_cache_write_lfm2_fp8_e4m3_ps32(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    uint8_t* __restrict__ key_cache,
    uint8_t* __restrict__ value_cache,
    float* __restrict__ key_scales,
    float* __restrict__ value_scales,
    const int64_t* __restrict__ slot_mapping,
    size_t num_tokens,
    size_t num_pages
) {
    kv_cache_write_lfm2_fp8_e4m3_body<32>(
        key, value, key_cache, value_cache, key_scales, value_scales,
        slot_mapping, num_tokens, num_pages
    );
}