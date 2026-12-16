#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>

using namespace nvcuda::wmma;

constexpr int ATTENTION_MAX_BLOCK_SIZE = 256;
constexpr int ATTENTION_FLASH_BLOCK_SIZE = 128;
constexpr uint32_t TILE_Q = 16U;
constexpr uint32_t TILE_K = 16U;
constexpr uint32_t LFM2_NUM_Q_HEADS = 32U;
constexpr uint32_t LFM2_NUM_KV_HEADS = 8U;
constexpr uint32_t LFM2_HEAD_DIM = 64U;
constexpr uint32_t LFM2_Q_PER_KV = 4U;
constexpr float LFM2_ATTN_SCALE = 0.125f;
constexpr uint32_t PREFILL_QUERY_TILE = 2U;
constexpr uint32_t PREFILL_KEY_TILE = 32U;

extern "C" __global__
__launch_bounds__(ATTENTION_MAX_BLOCK_SIZE)
void prefill_gqa_lfm2_bf16(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens
) {
    const size_t query_tile = blockIdx.x / LFM2_NUM_KV_HEADS;
    const uint32_t kv_head = blockIdx.x % LFM2_NUM_KV_HEADS;
    const size_t query_start = query_tile * PREFILL_QUERY_TILE;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t num_warps = blockDim.x >> 5;
    const uint32_t tasks = PREFILL_QUERY_TILE * LFM2_Q_PER_KV;
    const uint32_t task_waves = (tasks + num_warps - 1U) / num_warps;
    __shared__ __nv_bfloat16 key_tile[PREFILL_KEY_TILE * LFM2_HEAD_DIM];
    __shared__ __nv_bfloat16 value_tile[PREFILL_KEY_TILE * LFM2_HEAD_DIM];

    for (uint32_t wave = 0U; wave < task_waves; ++wave) {
        const uint32_t task = wave * num_warps + warp;
        const uint32_t query_offset = task / LFM2_Q_PER_KV;
        const uint32_t q_offset = task % LFM2_Q_PER_KV;
        const size_t token = query_start + query_offset;
        const bool active = task < tasks && token < num_tokens;
        const uint32_t q_head = kv_head * LFM2_Q_PER_KV + q_offset;
        const size_t query_base =
            (token * LFM2_NUM_Q_HEADS + q_head) * LFM2_HEAD_DIM;
        const size_t dim0 = lane;
        const size_t dim1 = lane + 32U;
        const float q0 = active
            ? __bfloat162float(query[query_base + dim0])
            : 0.0f;
        const float q1 = active
            ? __bfloat162float(query[query_base + dim1])
            : 0.0f;
        float maximum = -INFINITY;
        float denominator = 0.0f;
        float accumulator0 = 0.0f;
        float accumulator1 = 0.0f;

        const size_t max_query_position =
            query_start + PREFILL_QUERY_TILE - 1 < num_tokens
                ? query_start + PREFILL_QUERY_TILE - 1
                : num_tokens - 1;
        for (
            size_t key_start = 0;
            key_start <= max_query_position;
            key_start += PREFILL_KEY_TILE
        ) {
            const size_t remaining = max_query_position + 1 - key_start;
            const size_t tile_tokens = remaining < PREFILL_KEY_TILE
                ? remaining
                : PREFILL_KEY_TILE;
            const size_t tile_elements = tile_tokens * LFM2_HEAD_DIM;

            for (
                size_t element = threadIdx.x;
                element < tile_elements;
                element += blockDim.x
            ) {
                const size_t key_offset = element / LFM2_HEAD_DIM;
                const size_t dim = element % LFM2_HEAD_DIM;
                const size_t source =
                    ((key_start + key_offset) * LFM2_NUM_KV_HEADS + kv_head)
                    * LFM2_HEAD_DIM
                    + dim;
                key_tile[element] = key[source];
                value_tile[element] = value[source];
            }
            __syncthreads();

            if (active && key_start <= token) {
                const size_t valid_tokens = token + 1 - key_start < tile_tokens
                    ? token + 1 - key_start
                    : tile_tokens;
                for (size_t key_offset = 0; key_offset < valid_tokens; ++key_offset) {
                    const size_t key_base = key_offset * LFM2_HEAD_DIM;
                    const size_t index0 = key_base + dim0;
                    const size_t index1 = key_base + dim1;
                    float dot =
                        q0 * __bfloat162float(key_tile[index0])
                        + q1 * __bfloat162float(key_tile[index1]);

                    for (uint32_t delta = 16U; delta > 0U; delta >>= 1U) {
                        dot += __shfl_down_sync(0xffffffffU, dot, delta);
                    }

                    dot = __shfl_sync(0xffffffffU, dot, 0) * LFM2_ATTN_SCALE;
                    const float next_maximum = fmaxf(maximum, dot);
                    const float old_scale = expf(maximum - next_maximum);
                    const float new_scale = expf(dot - next_maximum);
                    const float value0 = __bfloat162float(value_tile[index0]);
                    const float value1 = __bfloat162float(value_tile[index1]);
                    accumulator0 = accumulator0 * old_scale + value0 * new_scale;
                    accumulator1 = accumulator1 * old_scale + value1 * new_scale;
                    denominator = denominator * old_scale + new_scale;
                    maximum = next_maximum;
                }
            }
            __syncthreads();
        }

        if (active) {
            output[query_base + dim0] =
                __float2bfloat16_rn(accumulator0 / denominator);
            output[query_base + dim1] =
                __float2bfloat16_rn(accumulator1 / denominator);
        }
    }
}

template <int PAGE_SIZE>
__device__ __forceinline__ size_t cache_index(
    size_t page,
    size_t kv_head,
    size_t offset,
    size_t dim
) {
    return (
        ((page * LFM2_NUM_KV_HEADS + kv_head) * PAGE_SIZE + offset)
        * LFM2_HEAD_DIM
        + dim
    );
}

template <int PAGE_SIZE, bool RAGGED>
__device__ __forceinline__ void paged_gqa_lfm2_bf16_body(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_length,
    size_t block_table_stride
) {
    const size_t token = blockIdx.x / LFM2_NUM_KV_HEADS;
    const uint32_t kv_head = blockIdx.x % LFM2_NUM_KV_HEADS;

    if (token >= num_tokens) {
        return;
    }

    const uint32_t position = position_ids[token];
    const size_t capacity = block_table_length * PAGE_SIZE;
    const size_t request_slot = RAGGED ? request_slots[token] : 0;
    const uint32_t* __restrict__ token_block_table =
        block_table + request_slot * block_table_stride;

    if (position >= capacity) {
        return;
    }

    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t num_warps = blockDim.x >> 5;
    __shared__ __nv_bfloat16 key_tile[PAGE_SIZE * LFM2_HEAD_DIM];
    __shared__ __nv_bfloat16 value_tile[PAGE_SIZE * LFM2_HEAD_DIM];

    const uint32_t q_waves =
        (LFM2_Q_PER_KV + num_warps - 1U) / num_warps;

    for (uint32_t wave = 0U; wave < q_waves; ++wave) {
        const uint32_t q_offset = wave * num_warps + warp;
        const bool active = q_offset < LFM2_Q_PER_KV;
        const uint32_t q_head = kv_head * LFM2_Q_PER_KV + q_offset;
        const size_t query_base =
            (token * LFM2_NUM_Q_HEADS + q_head) * LFM2_HEAD_DIM;

        const size_t dim0 = lane;
        const size_t dim1 = lane + 32U;

        const float q0 = active
            ? __bfloat162float(query[query_base + dim0])
            : 0.0f;
        const float q1 = active
            ? __bfloat162float(query[query_base + dim1])
            : 0.0f;

        float maximum = -INFINITY;
        float denominator = 0.0f;
        float accumulator0 = 0.0f;
        float accumulator1 = 0.0f;

        const size_t last_page = position / PAGE_SIZE;
        for (size_t page = 0; page <= last_page; ++page) {
            const size_t physical_page = token_block_table[page];

            if (physical_page >= num_pages) {
                return;
            }
            const size_t page_start = page * PAGE_SIZE;
            const size_t remaining = static_cast<size_t>(position) + 1 - page_start;
            const size_t page_tokens = remaining < PAGE_SIZE ? remaining : PAGE_SIZE;
            const size_t tile_elements = page_tokens * LFM2_HEAD_DIM;

            for (
                size_t element = threadIdx.x;
                element < tile_elements;
                element += blockDim.x
            ) {
                const size_t offset = element / LFM2_HEAD_DIM;
                const size_t dim = element % LFM2_HEAD_DIM;
                const size_t index =
                    cache_index<PAGE_SIZE>(physical_page, kv_head, offset, dim);
                key_tile[element] = key_cache[index];
                value_tile[element] = value_cache[index];
            }
            __syncthreads();

            if (active) {
                for (size_t key_offset = 0; key_offset < page_tokens; ++key_offset) {
                    const size_t key_base = key_offset * LFM2_HEAD_DIM;
                    const size_t key_index0 = key_base + dim0;
                    const size_t key_index1 = key_base + dim1;

                    float dot =
                        q0 * __bfloat162float(key_tile[key_index0])
                        + q1 * __bfloat162float(key_tile[key_index1]);

                    for (uint32_t delta = 16U; delta > 0U; delta >>= 1U) {
                        dot += __shfl_down_sync(0xffffffffU, dot, delta);
                    }

                    dot = __shfl_sync(0xffffffffU, dot, 0) * LFM2_ATTN_SCALE;

                    const float next_maximum = fmaxf(maximum, dot);
                    const float old_scale = expf(maximum - next_maximum);
                    const float new_scale = expf(dot - next_maximum);

                    const float value0 = __bfloat162float(value_tile[key_index0]);
                    const float value1 = __bfloat162float(value_tile[key_index1]);

                    accumulator0 = accumulator0 * old_scale + value0 * new_scale;
                    accumulator1 = accumulator1 * old_scale + value1 * new_scale;
                    denominator = denominator * old_scale + new_scale;
                    maximum = next_maximum;
                }
            }
            __syncthreads();
        }

        if (active) {
            output[query_base + dim0] =
                __float2bfloat16_rn(accumulator0 / denominator);
            output[query_base + dim1] =
                __float2bfloat16_rn(accumulator1 / denominator);
        }
    }
}

extern "C" __global__
__launch_bounds__(ATTENTION_MAX_BLOCK_SIZE)
void paged_gqa_lfm2_bf16_ps16(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ position_ids,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_length
) {
    paged_gqa_lfm2_bf16_body<16, false>(
        query,
        key_cache,
        value_cache,
        block_table,
        nullptr,
        position_ids,
        output,
        num_tokens,
        num_pages,
        block_table_length,
        block_table_length
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_MAX_BLOCK_SIZE)
void paged_gqa_lfm2_bf16_ps32(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ position_ids,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_length
) {
    paged_gqa_lfm2_bf16_body<32, false>(
        query,
        key_cache,
        value_cache,
        block_table,
        nullptr,
        position_ids,
        output,
        num_tokens,
        num_pages,
        block_table_length,
        block_table_length
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_MAX_BLOCK_SIZE)
void paged_ragged_gqa_lfm2_bf16_ps16(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_length,
    size_t block_table_stride
) {
    paged_gqa_lfm2_bf16_body<16, true>(
        query,
        key_cache,
        value_cache,
        block_table,
        request_slots,
        position_ids,
        output,
        num_tokens,
        num_pages,
        block_table_length,
        block_table_stride
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_MAX_BLOCK_SIZE)
void paged_ragged_gqa_lfm2_bf16_ps32(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_length,
    size_t block_table_stride
) {
    paged_gqa_lfm2_bf16_body<32, true>(
        query,
        key_cache,
        value_cache,
        block_table,
        request_slots,
        position_ids,
        output,
        num_tokens,
        num_pages,
        block_table_length,
        block_table_stride
    );
}

template <int PAGE_SIZE>
__device__ __forceinline__ void hybrid_ragged_gqa_lfm2_bf16_body(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ current_key,
    const __nv_bfloat16* __restrict__ current_value,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t num_segments
) {
    const size_t token = blockIdx.x / LFM2_NUM_KV_HEADS;
    const uint32_t kv_head = blockIdx.x % LFM2_NUM_KV_HEADS;
    if (token >= num_tokens) {
        return;
    }

    size_t segment_begin = 0;
    for (size_t segment = 0; segment < num_segments; ++segment) {
        const size_t begin = segment_offsets[segment];
        const size_t end = segment_offsets[segment + 1];
        if (token >= begin && token < end) {
            segment_begin = begin;
            break;
        }
    }
    const uint32_t position = position_ids[token];
    const size_t current_offset = token - segment_begin;
    if (position < current_offset) {
        return;
    }
    const size_t prefix_tokens = position - current_offset;
    const size_t request_slot = request_slots[token];
    const uint32_t* __restrict__ token_block_table =
        block_table + request_slot * block_table_stride;

    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t num_warps = blockDim.x >> 5;
    __shared__ __nv_bfloat16 key_tile[PAGE_SIZE * LFM2_HEAD_DIM];
    __shared__ __nv_bfloat16 value_tile[PAGE_SIZE * LFM2_HEAD_DIM];
    const uint32_t q_waves =
        (LFM2_Q_PER_KV + num_warps - 1U) / num_warps;

    for (uint32_t wave = 0U; wave < q_waves; ++wave) {
        const uint32_t q_offset = wave * num_warps + warp;
        const bool active = q_offset < LFM2_Q_PER_KV;
        const uint32_t q_head = kv_head * LFM2_Q_PER_KV + q_offset;
        const size_t query_base =
            (token * LFM2_NUM_Q_HEADS + q_head) * LFM2_HEAD_DIM;
        const size_t dim0 = lane;
        const size_t dim1 = lane + 32U;
        const float q0 = active
            ? __bfloat162float(query[query_base + dim0])
            : 0.0f;
        const float q1 = active
            ? __bfloat162float(query[query_base + dim1])
            : 0.0f;
        float maximum = -INFINITY;
        float denominator = 0.0f;
        float accumulator0 = 0.0f;
        float accumulator1 = 0.0f;

        for (size_t page_start = 0; page_start < prefix_tokens; page_start += PAGE_SIZE) {
            const size_t logical_page = page_start / PAGE_SIZE;
            const size_t physical_page = token_block_table[logical_page];
            if (physical_page >= num_pages) {
                return;
            }
            const size_t remaining = prefix_tokens - page_start;
            const size_t page_tokens = remaining < PAGE_SIZE ? remaining : PAGE_SIZE;
            const size_t tile_elements = page_tokens * LFM2_HEAD_DIM;
            for (
                size_t element = threadIdx.x;
                element < tile_elements;
                element += blockDim.x
            ) {
                const size_t offset = element / LFM2_HEAD_DIM;
                const size_t dim = element % LFM2_HEAD_DIM;
                const size_t index =
                    cache_index<PAGE_SIZE>(physical_page, kv_head, offset, dim);
                key_tile[element] = key_cache[index];
                value_tile[element] = value_cache[index];
            }
            __syncthreads();
            if (active) {
                for (size_t key_offset = 0; key_offset < page_tokens; ++key_offset) {
                    const size_t key_base = key_offset * LFM2_HEAD_DIM;
                    float dot =
                        q0 * __bfloat162float(key_tile[key_base + dim0])
                        + q1 * __bfloat162float(key_tile[key_base + dim1]);
                    for (uint32_t delta = 16U; delta > 0U; delta >>= 1U) {
                        dot += __shfl_down_sync(0xffffffffU, dot, delta);
                    }
                    dot = __shfl_sync(0xffffffffU, dot, 0) * LFM2_ATTN_SCALE;
                    const float next_maximum = fmaxf(maximum, dot);
                    const float old_scale = expf(maximum - next_maximum);
                    const float new_scale = expf(dot - next_maximum);
                    accumulator0 = accumulator0 * old_scale
                        + __bfloat162float(value_tile[key_base + dim0]) * new_scale;
                    accumulator1 = accumulator1 * old_scale
                        + __bfloat162float(value_tile[key_base + dim1]) * new_scale;
                    denominator = denominator * old_scale + new_scale;
                    maximum = next_maximum;
                }
            }
            __syncthreads();
        }

        const size_t current_tokens = current_offset + 1;
        for (
            size_t tile_start = 0;
            tile_start < current_tokens;
            tile_start += PAGE_SIZE
        ) {
            const size_t remaining = current_tokens - tile_start;
            const size_t tile_tokens = remaining < PAGE_SIZE ? remaining : PAGE_SIZE;
            const size_t tile_elements = tile_tokens * LFM2_HEAD_DIM;
            for (
                size_t element = threadIdx.x;
                element < tile_elements;
                element += blockDim.x
            ) {
                const size_t offset = element / LFM2_HEAD_DIM;
                const size_t dim = element % LFM2_HEAD_DIM;
                const size_t source =
                    ((segment_begin + tile_start + offset) * LFM2_NUM_KV_HEADS + kv_head)
                    * LFM2_HEAD_DIM
                    + dim;
                key_tile[element] = current_key[source];
                value_tile[element] = current_value[source];
            }
            __syncthreads();
            if (active) {
                for (size_t key_offset = 0; key_offset < tile_tokens; ++key_offset) {
                    const size_t key_base = key_offset * LFM2_HEAD_DIM;
                    float dot =
                        q0 * __bfloat162float(key_tile[key_base + dim0])
                        + q1 * __bfloat162float(key_tile[key_base + dim1]);
                    for (uint32_t delta = 16U; delta > 0U; delta >>= 1U) {
                        dot += __shfl_down_sync(0xffffffffU, dot, delta);
                    }
                    dot = __shfl_sync(0xffffffffU, dot, 0) * LFM2_ATTN_SCALE;
                    const float next_maximum = fmaxf(maximum, dot);
                    const float old_scale = expf(maximum - next_maximum);
                    const float new_scale = expf(dot - next_maximum);
                    accumulator0 = accumulator0 * old_scale
                        + __bfloat162float(value_tile[key_base + dim0]) * new_scale;
                    accumulator1 = accumulator1 * old_scale
                        + __bfloat162float(value_tile[key_base + dim1]) * new_scale;
                    denominator = denominator * old_scale + new_scale;
                    maximum = next_maximum;
                }
            }
            __syncthreads();
        }

        if (active) {
            output[query_base + dim0] =
                __float2bfloat16_rn(accumulator0 / denominator);
            output[query_base + dim1] =
                __float2bfloat16_rn(accumulator1 / denominator);
        }
    }
}

extern "C" __global__
__launch_bounds__(ATTENTION_MAX_BLOCK_SIZE)
void hybrid_ragged_gqa_lfm2_bf16_ps16(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ current_key,
    const __nv_bfloat16* __restrict__ current_value,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t num_segments
) {
    hybrid_ragged_gqa_lfm2_bf16_body<16>(
        query, current_key, current_value, key_cache, value_cache, block_table,
        request_slots, position_ids, segment_offsets, output, num_tokens,
        num_pages, block_table_stride, num_segments
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_MAX_BLOCK_SIZE)
void hybrid_ragged_gqa_lfm2_bf16_ps32(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ current_key,
    const __nv_bfloat16* __restrict__ current_value,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t num_segments
) {
    hybrid_ragged_gqa_lfm2_bf16_body<32>(
        query, current_key, current_value, key_cache, value_cache, block_table,
        request_slots, position_ids, segment_offsets, output, num_tokens,
        num_pages, block_table_stride, num_segments
    );
}

template <int PAGE_SIZE>
__device__ __forceinline__ void hybrid_ragged_gqa_lfm2_fp8_e4m3_body(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ current_key,
    const __nv_bfloat16* __restrict__ current_value,
    const uint8_t* __restrict__ key_cache_fp8,
    const uint8_t* __restrict__ value_cache_fp8,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t num_segments
) {
    const size_t token = blockIdx.x / LFM2_NUM_KV_HEADS;
    const uint32_t kv_head = blockIdx.x % LFM2_NUM_KV_HEADS;
    if (token >= num_tokens) {
        return;
    }

    size_t segment_begin = 0;
    for (size_t segment = 0; segment < num_segments; ++segment) {
        const size_t begin = segment_offsets[segment];
        const size_t end = segment_offsets[segment + 1];
        if (token >= begin && token < end) {
            segment_begin = begin;
            break;
        }
    }
    const uint32_t position = position_ids[token];
    const size_t current_offset = token - segment_begin;
    if (position < current_offset) {
        return;
    }
    const size_t prefix_tokens = position - current_offset;
    const size_t request_slot = request_slots[token];
    const uint32_t* __restrict__ token_block_table =
        block_table + request_slot * block_table_stride;

    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t num_warps = blockDim.x >> 5;
    __shared__ __nv_bfloat16 key_tile[PAGE_SIZE * LFM2_HEAD_DIM];
    __shared__ __nv_bfloat16 value_tile[PAGE_SIZE * LFM2_HEAD_DIM];
    const uint32_t q_waves = (LFM2_Q_PER_KV + num_warps - 1U) / num_warps;

    for (uint32_t wave = 0U; wave < q_waves; ++wave) {
        const uint32_t q_offset = wave * num_warps + warp;
        const bool active = q_offset < LFM2_Q_PER_KV;
        const uint32_t q_head = kv_head * LFM2_Q_PER_KV + q_offset;
        const size_t query_base = (token * LFM2_NUM_Q_HEADS + q_head) * LFM2_HEAD_DIM;
        const size_t dim0 = lane;
        const size_t dim1 = lane + 32U;
        const float q0 = active ? __bfloat162float(query[query_base + dim0]) : 0.0f;
        const float q1 = active ? __bfloat162float(query[query_base + dim1]) : 0.0f;
        float maximum = -INFINITY;
        float denominator = 0.0f;
        float accumulator0 = 0.0f;
        float accumulator1 = 0.0f;

        for (size_t page_start = 0; page_start < prefix_tokens; page_start += PAGE_SIZE) {
            const size_t logical_page = page_start / PAGE_SIZE;
            const size_t physical_page = token_block_table[logical_page];
            if (physical_page >= num_pages) {
                return;
            }
            const size_t remaining = prefix_tokens - page_start;
            const size_t page_tokens = remaining < PAGE_SIZE ? remaining : PAGE_SIZE;
            const size_t tile_elements = page_tokens * LFM2_HEAD_DIM;
            for (size_t element = threadIdx.x; element < tile_elements; element += blockDim.x) {
                const size_t offset = element / LFM2_HEAD_DIM;
                const size_t dim = element % LFM2_HEAD_DIM;
                const size_t vec_idx =
                    (physical_page * LFM2_NUM_KV_HEADS + kv_head) * PAGE_SIZE + offset;
                const size_t index = vec_idx * LFM2_HEAD_DIM + dim;
                const float k_val = __half2float(
                    __nv_cvt_fp8_to_halfraw(key_cache_fp8[index], __NV_E4M3)
                ) * key_scales[vec_idx];
                const float v_val = __half2float(
                    __nv_cvt_fp8_to_halfraw(value_cache_fp8[index], __NV_E4M3)
                ) * value_scales[vec_idx];
                key_tile[element] = __float2bfloat16_rn(k_val);
                value_tile[element] = __float2bfloat16_rn(v_val);
            }
            __syncthreads();
            if (active) {
                for (size_t key_offset = 0; key_offset < page_tokens; ++key_offset) {
                    const size_t key_base = key_offset * LFM2_HEAD_DIM;
                    float dot =
                        q0 * __bfloat162float(key_tile[key_base + dim0])
                        + q1 * __bfloat162float(key_tile[key_base + dim1]);
                    for (uint32_t delta = 16U; delta > 0U; delta >>= 1U) {
                        dot += __shfl_down_sync(0xffffffffU, dot, delta);
                    }
                    dot = __shfl_sync(0xffffffffU, dot, 0) * LFM2_ATTN_SCALE;
                    const float next_maximum = fmaxf(maximum, dot);
                    const float old_scale = expf(maximum - next_maximum);
                    const float new_scale = expf(dot - next_maximum);
                    accumulator0 = accumulator0 * old_scale
                        + __bfloat162float(value_tile[key_base + dim0]) * new_scale;
                    accumulator1 = accumulator1 * old_scale
                        + __bfloat162float(value_tile[key_base + dim1]) * new_scale;
                    denominator = denominator * old_scale + new_scale;
                    maximum = next_maximum;
                }
            }
            __syncthreads();
        }

        const size_t current_tokens = current_offset + 1;
        for (size_t tile_start = 0; tile_start < current_tokens; tile_start += PAGE_SIZE) {
            const size_t remaining = current_tokens - tile_start;
            const size_t tile_tokens = remaining < PAGE_SIZE ? remaining : PAGE_SIZE;
            const size_t tile_elements = tile_tokens * LFM2_HEAD_DIM;
            for (size_t element = threadIdx.x; element < tile_elements; element += blockDim.x) {
                const size_t offset = element / LFM2_HEAD_DIM;
                const size_t dim = element % LFM2_HEAD_DIM;
                const size_t key_token = segment_begin + tile_start + offset;
                const size_t index =
                    (key_token * LFM2_NUM_KV_HEADS + kv_head) * LFM2_HEAD_DIM + dim;
                key_tile[element] = current_key[index];
                value_tile[element] = current_value[index];
            }
            __syncthreads();
            if (active) {
                for (size_t key_offset = 0; key_offset < tile_tokens; ++key_offset) {
                    const size_t key_base = key_offset * LFM2_HEAD_DIM;
                    float dot =
                        q0 * __bfloat162float(key_tile[key_base + dim0])
                        + q1 * __bfloat162float(key_tile[key_base + dim1]);
                    for (uint32_t delta = 16U; delta > 0U; delta >>= 1U) {
                        dot += __shfl_down_sync(0xffffffffU, dot, delta);
                    }
                    dot = __shfl_sync(0xffffffffU, dot, 0) * LFM2_ATTN_SCALE;
                    const float next_maximum = fmaxf(maximum, dot);
                    const float old_scale = expf(maximum - next_maximum);
                    const float new_scale = expf(dot - next_maximum);
                    accumulator0 = accumulator0 * old_scale
                        + __bfloat162float(value_tile[key_base + dim0]) * new_scale;
                    accumulator1 = accumulator1 * old_scale
                        + __bfloat162float(value_tile[key_base + dim1]) * new_scale;
                    denominator = denominator * old_scale + new_scale;
                    maximum = next_maximum;
                }
            }
            __syncthreads();
        }

        if (active) {
            output[query_base + dim0] = __float2bfloat16_rn(accumulator0 / denominator);
            output[query_base + dim1] = __float2bfloat16_rn(accumulator1 / denominator);
        }
    }
}

extern "C" __global__
__launch_bounds__(ATTENTION_MAX_BLOCK_SIZE)
void hybrid_ragged_gqa_lfm2_fp8_e4m3_ps16(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ current_key,
    const __nv_bfloat16* __restrict__ current_value,
    const uint8_t* __restrict__ key_cache_fp8,
    const uint8_t* __restrict__ value_cache_fp8,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t num_segments
) {
    hybrid_ragged_gqa_lfm2_fp8_e4m3_body<16>(
        query, current_key, current_value, key_cache_fp8, value_cache_fp8,
        key_scales, value_scales, block_table, request_slots, position_ids,
        segment_offsets, output, num_tokens, num_pages, block_table_stride,
        num_segments
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_MAX_BLOCK_SIZE)
void hybrid_ragged_gqa_lfm2_fp8_e4m3_ps32(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ current_key,
    const __nv_bfloat16* __restrict__ current_value,
    const uint8_t* __restrict__ key_cache_fp8,
    const uint8_t* __restrict__ value_cache_fp8,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t num_segments
) {
    hybrid_ragged_gqa_lfm2_fp8_e4m3_body<32>(
        query, current_key, current_value, key_cache_fp8, value_cache_fp8,
        key_scales, value_scales, block_table, request_slots, position_ids,
        segment_offsets, output, num_tokens, num_pages, block_table_stride,
        num_segments
    );
}

constexpr uint32_t FLASH_TILE_K = 32U;

struct __align__(16) FlashSharedWorkspace {
    union {
        __nv_bfloat16 s_Q[4][TILE_Q * LFM2_HEAD_DIM];
        struct {
            __nv_bfloat16 s_K[FLASH_TILE_K * LFM2_HEAD_DIM];
            __nv_bfloat16 s_V[FLASH_TILE_K * LFM2_HEAD_DIM];
        } kv;
    } qkv;
    float s_S[4][2][TILE_Q * TILE_K];
    __nv_bfloat16 s_P[4][2][TILE_Q * TILE_K];
    float s_O_tile[4][TILE_Q * 16];
};

// Shared Blackwell WMMA TILE_K=32 step (preloaded q_frag[4] in registers, 2x 16x16 QK^T,
// single online softmax across 32 keys, single O_acc rescale, fused 2-subtile PV accumulation).
__device__ __forceinline__ void flash_wmma_tile32_step(
    FlashSharedWorkspace& smem,
    const fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> q_frag[4],
    float O_acc[32],
    float& M_run,
    float& L_run,
    uint32_t warp,
    uint32_t r,
    uint32_t d_half,
    uint32_t d_base,
    size_t k_pos_base,
    size_t q_pos,
    size_t kv_len,
    bool q_valid,
    bool full_causal_tile
) {
    // 1. S_sub0 = Q * K_sub0^T, S_sub1 = Q * K_sub1^T
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> k_frag;
        fragment<accumulator, 16, 16, 16, float> s_frag;
        fill_fragment(s_frag, 0.0f);
        const __nv_bfloat16* k_ptr = &smem.qkv.kv.s_K[sub * (TILE_K * LFM2_HEAD_DIM)];
        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            load_matrix_sync(k_frag, k_ptr + k_step * 16, LFM2_HEAD_DIM);
            mma_sync(s_frag, q_frag[k_step], k_frag, s_frag);
        }
        store_matrix_sync(&smem.s_S[warp][sub][0], s_frag, 16, mem_row_major);
    }
    __syncwarp();

    // 2. Online softmax over all 32 keys in this tile
    float m_curr = -INFINITY;
    if (full_causal_tile && q_valid) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float score = smem.s_S[warp][sub][r * 16 + j] * LFM2_ATTN_SCALE;
                m_curr = fmaxf(m_curr, score);
            }
        }
    } else if (q_valid) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const size_t sub_base = k_pos_base + static_cast<size_t>(sub) * 16U;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const size_t k_pos = sub_base + static_cast<size_t>(j);
                if (k_pos <= q_pos && k_pos < kv_len) {
                    const float score = smem.s_S[warp][sub][r * 16 + j] * LFM2_ATTN_SCALE;
                    m_curr = fmaxf(m_curr, score);
                }
            }
        }
    }

    const float m_new = fmaxf(M_run, m_curr);
    const float alpha = (M_run == -INFINITY) ? 0.0f : __expf(M_run - m_new);
    float l_curr = 0.0f;

    if (full_causal_tile && q_valid) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float p = __expf(smem.s_S[warp][sub][r * 16 + j] * LFM2_ATTN_SCALE - m_new);
                if (d_half == 0U) {
                    smem.s_P[warp][sub][r * 16 + j] = __float2bfloat16_rn(p);
                }
                l_curr += p;
            }
        }
    } else {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const size_t sub_base = k_pos_base + static_cast<size_t>(sub) * 16U;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const size_t k_pos = sub_base + static_cast<size_t>(j);
                float p = 0.0f;
                if (q_valid && k_pos <= q_pos && k_pos < kv_len && m_curr != -INFINITY) {
                    p = __expf(smem.s_S[warp][sub][r * 16 + j] * LFM2_ATTN_SCALE - m_new);
                }
                if (d_half == 0U) {
                    smem.s_P[warp][sub][r * 16 + j] = __float2bfloat16_rn(p);
                }
                l_curr += p;
            }
        }
    }

    L_run = L_run * alpha + l_curr;
    M_run = m_new;

    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        O_acc[d] *= alpha;
    }
    __syncwarp();

    // 3. O_tile = P_sub0 * V_sub0 + P_sub1 * V_sub1 (accumulated in registers before 1 smem store)
    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> p_frag0;
    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> p_frag1;
    load_matrix_sync(p_frag0, &smem.s_P[warp][0][0], 16);
    load_matrix_sync(p_frag1, &smem.s_P[warp][1][0], 16);

    #pragma unroll
    for (int d_tile = 0; d_tile < 4; ++d_tile) {
        fragment<matrix_b, 16, 16, 16, __nv_bfloat16, row_major> v_frag0;
        fragment<matrix_b, 16, 16, 16, __nv_bfloat16, row_major> v_frag1;
        fragment<accumulator, 16, 16, 16, float> o_frag;
        fill_fragment(o_frag, 0.0f);
        load_matrix_sync(v_frag0, &smem.qkv.kv.s_V[d_tile * 16], LFM2_HEAD_DIM);
        mma_sync(o_frag, p_frag0, v_frag0, o_frag);
        load_matrix_sync(v_frag1, &smem.qkv.kv.s_V[TILE_K * LFM2_HEAD_DIM + d_tile * 16], LFM2_HEAD_DIM);
        mma_sync(o_frag, p_frag1, v_frag1, o_frag);
        store_matrix_sync(&smem.s_O_tile[warp][0], o_frag, 16, mem_row_major);
        __syncwarp();

        const int global_d0 = d_tile * 16;
        if (global_d0 >= static_cast<int>(d_base) && global_d0 < static_cast<int>(d_base) + 32) {
            const int local_base = global_d0 - static_cast<int>(d_base);
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                O_acc[local_base + d] += smem.s_O_tile[warp][r * 16 + d];
            }
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void flash_load_q_tile_vec8(
    FlashSharedWorkspace& smem,
    const __nv_bfloat16* __restrict__ query,
    size_t q_tok_start,
    size_t seg_end,
    size_t total_tokens,
    uint32_t kv_head
) {
    // 4 Q heads * 16 tokens * 64 dims = 512 uint4 vectors; 128 threads -> 4 uint4 per thread.
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    #pragma unroll
    for (uint32_t iter = 0U; iter < 4U; ++iter) {
        const uint32_t vec_idx = iter * 128U + threadIdx.x; // 0..511
        const uint32_t h = vec_idx >> 7U;                   // 0..3
        const uint32_t rem = vec_idx & 127U;
        const uint32_t t = rem >> 3U;                       // 0..15
        const uint32_t d_vec = rem & 7U;                    // 0..7 (x8 bf16)
        const size_t token = q_tok_start + static_cast<size_t>(t);
        uint4* dst = reinterpret_cast<uint4*>(&smem.qkv.s_Q[h][0]);
        if (token < seg_end && token < total_tokens) {
            const uint32_t q_head = kv_head * LFM2_Q_PER_KV + h;
            const size_t src_elem = (token * LFM2_NUM_Q_HEADS + q_head) * LFM2_HEAD_DIM;
            const uint4* src = reinterpret_cast<const uint4*>(query + src_elem);
            dst[rem] = src[d_vec];
        } else {
            dst[rem] = zero4;
        }
    }
}

__device__ __forceinline__ void flash_store_output_vec(
    __nv_bfloat16* __restrict__ output,
    const float O_acc[32],
    float L_run,
    size_t q_token,
    uint32_t q_head,
    uint32_t d_base
) {
    const size_t out_base = (q_token * LFM2_NUM_Q_HEADS + q_head) * LFM2_HEAD_DIM + d_base;
    const float inv_L = (L_run > 0.0f) ? (1.0f / L_run) : 0.0f;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(output + out_base);
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        out2[d] = __floats2bfloat162_rn(O_acc[d * 2] * inv_L, O_acc[d * 2 + 1] * inv_L);
    }
}

extern "C" __global__
__launch_bounds__(ATTENTION_FLASH_BLOCK_SIZE)
void prefill_gqa_lfm2_bf16_flash(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens
) {
    const size_t q_tile_idx = blockIdx.x / LFM2_NUM_KV_HEADS;
    const uint32_t kv_head = blockIdx.x % LFM2_NUM_KV_HEADS;
    const size_t q_start = q_tile_idx * TILE_Q;
    if (q_start >= num_tokens) {
        return;
    }

    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    __shared__ FlashSharedWorkspace smem;

    flash_load_q_tile_vec8(smem, query, q_start, num_tokens, num_tokens, kv_head);
    __syncthreads();

    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> q_frag[4];
    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
        load_matrix_sync(q_frag[k_step], &smem.qkv.s_Q[warp][k_step * 16], LFM2_HEAD_DIM);
    }
    __syncthreads();

    const uint32_t r = lane >> 1U;
    const uint32_t d_half = lane & 1U;
    const uint32_t d_base = d_half * 32U;
    const size_t q_pos = q_start + r;
    const bool q_valid = q_pos < num_tokens;

    float O_acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        O_acc[i] = 0.0f;
    }
    float M_run = -INFINITY;
    float L_run = 0.0f;

    const size_t kv_len = (q_start + TILE_Q < num_tokens) ? (q_start + TILE_Q) : num_tokens;
    const size_t k_tiles_32 = (kv_len + FLASH_TILE_K - 1U) / FLASH_TILE_K;
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    const uint32_t t_local = threadIdx.x >> 3U; // 0..15
    const uint32_t d_vec = threadIdx.x & 7U;    // 0..7

    for (size_t k_tile = 0; k_tile < k_tiles_32; ++k_tile) {
        const size_t k_base = k_tile * FLASH_TILE_K;
        uint4* s_k4 = reinterpret_cast<uint4*>(smem.qkv.kv.s_K);
        uint4* s_v4 = reinterpret_cast<uint4*>(smem.qkv.kv.s_V);
        #pragma unroll
        for (uint32_t sub = 0U; sub < 2U; ++sub) {
            const size_t tok = k_base + static_cast<size_t>(sub) * 16U + t_local;
            const uint32_t dst_idx = sub * 128U + threadIdx.x;
            if (tok < kv_len) {
                const size_t src_elem = (tok * LFM2_NUM_KV_HEADS + kv_head) * LFM2_HEAD_DIM;
                s_k4[dst_idx] = reinterpret_cast<const uint4*>(key + src_elem)[d_vec];
                s_v4[dst_idx] = reinterpret_cast<const uint4*>(value + src_elem)[d_vec];
            } else {
                s_k4[dst_idx] = zero4;
                s_v4[dst_idx] = zero4;
            }
        }
        __syncthreads();

        const bool full_causal = (k_base + FLASH_TILE_K <= q_start) && (k_base + FLASH_TILE_K <= kv_len);
        flash_wmma_tile32_step(
            smem, q_frag, O_acc, M_run, L_run,
            warp, r, d_half, d_base,
            k_base, q_pos, kv_len, q_valid, full_causal
        );
        __syncthreads();
    }

    if (q_valid) {
        flash_store_output_vec(output, O_acc, L_run, q_pos, kv_head * LFM2_Q_PER_KV + warp, d_base);
    }
}

extern "C" __global__
__launch_bounds__(ATTENTION_FLASH_BLOCK_SIZE)
void segmented_prefill_gqa_lfm2_bf16_flash(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_segments,
    size_t total_tokens
) {
    const uint32_t seg_idx = blockIdx.y;
    if (seg_idx >= num_segments) {
        return;
    }
    const size_t seg_start = segment_offsets[seg_idx];
    const size_t seg_end = segment_offsets[seg_idx + 1];
    if (seg_end <= seg_start || seg_start >= total_tokens) {
        return;
    }
    const size_t seq_len = seg_end - seg_start;
    const size_t q_tile_in_seg = blockIdx.x / LFM2_NUM_KV_HEADS;
    const uint32_t kv_head = blockIdx.x % LFM2_NUM_KV_HEADS;
    if (q_tile_in_seg * TILE_Q >= seq_len) {
        return;
    }
    const size_t q_start_rel = q_tile_in_seg * TILE_Q;
    const size_t q_tok_start = seg_start + q_start_rel;

    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    __shared__ FlashSharedWorkspace smem;

    flash_load_q_tile_vec8(smem, query, q_tok_start, seg_end, total_tokens, kv_head);
    __syncthreads();

    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> q_frag[4];
    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
        load_matrix_sync(q_frag[k_step], &smem.qkv.s_Q[warp][k_step * 16], LFM2_HEAD_DIM);
    }
    __syncthreads();

    const uint32_t r = lane >> 1U;
    const uint32_t d_half = lane & 1U;
    const uint32_t d_base = d_half * 32U;
    const size_t q_pos_rel = q_start_rel + r;
    const bool q_valid = (q_tok_start + r < seg_end) && (q_tok_start + r < total_tokens);

    float O_acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        O_acc[i] = 0.0f;
    }
    float M_run = -INFINITY;
    float L_run = 0.0f;

    const size_t kv_len = (q_start_rel + TILE_Q < seq_len) ? (q_start_rel + TILE_Q) : seq_len;
    const size_t k_tiles_32 = (kv_len + FLASH_TILE_K - 1U) / FLASH_TILE_K;
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    const uint32_t t_local = threadIdx.x >> 3U;
    const uint32_t d_vec = threadIdx.x & 7U;

    for (size_t k_tile = 0; k_tile < k_tiles_32; ++k_tile) {
        const size_t k_base_rel = k_tile * FLASH_TILE_K;
        uint4* s_k4 = reinterpret_cast<uint4*>(smem.qkv.kv.s_K);
        uint4* s_v4 = reinterpret_cast<uint4*>(smem.qkv.kv.s_V);
        #pragma unroll
        for (uint32_t sub = 0U; sub < 2U; ++sub) {
            const size_t rel_tok = k_base_rel + static_cast<size_t>(sub) * 16U + t_local;
            const size_t abs_tok = seg_start + rel_tok;
            const uint32_t dst_idx = sub * 128U + threadIdx.x;
            if (rel_tok < kv_len && abs_tok < seg_end && abs_tok < total_tokens) {
                const size_t src_elem = (abs_tok * LFM2_NUM_KV_HEADS + kv_head) * LFM2_HEAD_DIM;
                s_k4[dst_idx] = reinterpret_cast<const uint4*>(key + src_elem)[d_vec];
                s_v4[dst_idx] = reinterpret_cast<const uint4*>(value + src_elem)[d_vec];
            } else {
                s_k4[dst_idx] = zero4;
                s_v4[dst_idx] = zero4;
            }
        }
        __syncthreads();

        const bool full_causal =
            (k_base_rel + FLASH_TILE_K <= q_start_rel) && (k_base_rel + FLASH_TILE_K <= kv_len);
        flash_wmma_tile32_step(
            smem, q_frag, O_acc, M_run, L_run,
            warp, r, d_half, d_base,
            k_base_rel, q_pos_rel, kv_len, q_valid, full_causal
        );
        __syncthreads();
    }

    if (q_valid) {
        flash_store_output_vec(
            output, O_acc, L_run, q_tok_start + r, kv_head * LFM2_Q_PER_KV + warp, d_base
        );
    }
}

// Unified Paged-KV Hybrid Ragged Tensor Core FlashAttention (BF16 KV):
// Handles cold contiguous, cold segmented, chunked prefill, cached-prefix extension,
// and mixed prefill+decode directly from the paged KV arena (after K/V write).
template <int PAGE_SIZE>
__device__ __forceinline__ void paged_hybrid_ragged_gqa_lfm2_bf16_flash_body(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_segments,
    size_t total_tokens,
    size_t num_pages,
    size_t block_table_stride
) {
    const uint32_t seg_idx = blockIdx.y;
    if (seg_idx >= num_segments) {
        return;
    }
    const size_t seg_start = segment_offsets[seg_idx];
    const size_t seg_end = segment_offsets[seg_idx + 1];
    if (seg_end <= seg_start || seg_start >= total_tokens) {
        return;
    }
    const size_t seq_len = seg_end - seg_start;
    const size_t q_tile_in_seg = blockIdx.x / LFM2_NUM_KV_HEADS;
    const uint32_t kv_head = blockIdx.x % LFM2_NUM_KV_HEADS;
    if (q_tile_in_seg * TILE_Q >= seq_len) {
        return;
    }
    const size_t q_tok_start = seg_start + q_tile_in_seg * TILE_Q;
    const size_t pos_start = static_cast<size_t>(position_ids[seg_start]);
    const size_t q_pos_start = pos_start + q_tile_in_seg * TILE_Q;
    const size_t pos_end = pos_start + seq_len;
    const size_t kv_len = (q_pos_start + TILE_Q < pos_end) ? (q_pos_start + TILE_Q) : pos_end;
    const size_t request_slot = static_cast<size_t>(request_slots[seg_start]);
    const uint32_t* __restrict__ token_block_table =
        block_table + request_slot * block_table_stride;

    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    __shared__ FlashSharedWorkspace smem;

    flash_load_q_tile_vec8(smem, query, q_tok_start, seg_end, total_tokens, kv_head);
    __syncthreads();

    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> q_frag[4];
    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
        load_matrix_sync(q_frag[k_step], &smem.qkv.s_Q[warp][k_step * 16], LFM2_HEAD_DIM);
    }
    __syncthreads();

    const uint32_t r = lane >> 1U;
    const uint32_t d_half = lane & 1U;
    const uint32_t d_base = d_half * 32U;
    const size_t q_pos = q_pos_start + r;
    const bool q_valid = (q_tok_start + r < seg_end) && (q_tok_start + r < total_tokens);

    float O_acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        O_acc[i] = 0.0f;
    }
    float M_run = -INFINITY;
    float L_run = 0.0f;

    const size_t k_tiles_32 = (kv_len + FLASH_TILE_K - 1U) / FLASH_TILE_K;
    const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
    const uint32_t t_local = threadIdx.x >> 3U; // 0..15
    const uint32_t d_vec = threadIdx.x & 7U;    // 0..7

    for (size_t k_tile = 0; k_tile < k_tiles_32; ++k_tile) {
        const size_t k_base = k_tile * FLASH_TILE_K;
        uint4* s_k4 = reinterpret_cast<uint4*>(smem.qkv.kv.s_K);
        uint4* s_v4 = reinterpret_cast<uint4*>(smem.qkv.kv.s_V);
        #pragma unroll
        for (uint32_t sub = 0U; sub < 2U; ++sub) {
            const size_t sub_start = k_base + static_cast<size_t>(sub) * 16U;
            const uint32_t dst_idx = sub * 128U + threadIdx.x;
            if (sub_start < kv_len) {
                const size_t logical_page = sub_start / PAGE_SIZE;
                const size_t page_sub_offset = sub_start % PAGE_SIZE;
                const size_t phys_page = (logical_page < block_table_stride)
                    ? static_cast<size_t>(token_block_table[logical_page])
                    : num_pages;
                const size_t k_pos = sub_start + t_local;
                if (phys_page < num_pages && k_pos < kv_len) {
                    const size_t base_elem = cache_index<PAGE_SIZE>(
                        phys_page, kv_head, page_sub_offset + t_local, 0U
                    );
                    s_k4[dst_idx] = reinterpret_cast<const uint4*>(key_cache + base_elem)[d_vec];
                    s_v4[dst_idx] = reinterpret_cast<const uint4*>(value_cache + base_elem)[d_vec];
                } else {
                    s_k4[dst_idx] = zero4;
                    s_v4[dst_idx] = zero4;
                }
            } else {
                s_k4[dst_idx] = zero4;
                s_v4[dst_idx] = zero4;
            }
        }
        __syncthreads();

        const bool full_causal =
            (k_base + FLASH_TILE_K <= q_pos_start) && (k_base + FLASH_TILE_K <= kv_len);
        flash_wmma_tile32_step(
            smem, q_frag, O_acc, M_run, L_run,
            warp, r, d_half, d_base,
            k_base, q_pos, kv_len, q_valid, full_causal
        );
        __syncthreads();
    }

    if (q_valid) {
        flash_store_output_vec(
            output, O_acc, L_run, q_tok_start + r, kv_head * LFM2_Q_PER_KV + warp, d_base
        );
    }
}

// Unified Paged-KV Hybrid Ragged Tensor Core FlashAttention (FP8 E4M3 KV):
template <int PAGE_SIZE>
__device__ __forceinline__ void paged_hybrid_ragged_gqa_lfm2_fp8_e4m3_flash_body(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache_fp8,
    const uint8_t* __restrict__ value_cache_fp8,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_segments,
    size_t total_tokens,
    size_t num_pages,
    size_t block_table_stride
) {
    const uint32_t seg_idx = blockIdx.y;
    if (seg_idx >= num_segments) {
        return;
    }
    const size_t seg_start = segment_offsets[seg_idx];
    const size_t seg_end = segment_offsets[seg_idx + 1];
    if (seg_end <= seg_start || seg_start >= total_tokens) {
        return;
    }
    const size_t seq_len = seg_end - seg_start;
    const size_t q_tile_in_seg = blockIdx.x / LFM2_NUM_KV_HEADS;
    const uint32_t kv_head = blockIdx.x % LFM2_NUM_KV_HEADS;
    if (q_tile_in_seg * TILE_Q >= seq_len) {
        return;
    }
    const size_t q_tok_start = seg_start + q_tile_in_seg * TILE_Q;
    const size_t pos_start = static_cast<size_t>(position_ids[seg_start]);
    const size_t q_pos_start = pos_start + q_tile_in_seg * TILE_Q;
    const size_t pos_end = pos_start + seq_len;
    const size_t kv_len = (q_pos_start + TILE_Q < pos_end) ? (q_pos_start + TILE_Q) : pos_end;
    const size_t request_slot = static_cast<size_t>(request_slots[seg_start]);
    const uint32_t* __restrict__ token_block_table =
        block_table + request_slot * block_table_stride;

    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    __shared__ FlashSharedWorkspace smem;

    flash_load_q_tile_vec8(smem, query, q_tok_start, seg_end, total_tokens, kv_head);
    __syncthreads();

    fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> q_frag[4];
    #pragma unroll
    for (int k_step = 0; k_step < 4; ++k_step) {
        load_matrix_sync(q_frag[k_step], &smem.qkv.s_Q[warp][k_step * 16], LFM2_HEAD_DIM);
    }
    __syncthreads();

    const uint32_t r = lane >> 1U;
    const uint32_t d_half = lane & 1U;
    const uint32_t d_base = d_half * 32U;
    const size_t q_pos = q_pos_start + r;
    const bool q_valid = (q_tok_start + r < seg_end) && (q_tok_start + r < total_tokens);

    float O_acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        O_acc[i] = 0.0f;
    }
    float M_run = -INFINITY;
    float L_run = 0.0f;

    const size_t k_tiles_32 = (kv_len + FLASH_TILE_K - 1U) / FLASH_TILE_K;
    const uint32_t t_local = threadIdx.x >> 3U; // 0..15
    const uint32_t d_vec = threadIdx.x & 7U;    // 0..7 (8 elements per thread)

    for (size_t k_tile = 0; k_tile < k_tiles_32; ++k_tile) {
        const size_t k_base = k_tile * FLASH_TILE_K;
        #pragma unroll
        for (uint32_t sub = 0U; sub < 2U; ++sub) {
            const size_t sub_start = k_base + static_cast<size_t>(sub) * 16U;
            const size_t dst_elem = (static_cast<size_t>(sub) * 16U + t_local) * LFM2_HEAD_DIM + d_vec * 8U;
            if (sub_start < kv_len) {
                const size_t logical_page = sub_start / PAGE_SIZE;
                const size_t page_sub_offset = sub_start % PAGE_SIZE;
                const size_t phys_page = (logical_page < block_table_stride)
                    ? static_cast<size_t>(token_block_table[logical_page])
                    : num_pages;
                const size_t k_pos = sub_start + t_local;
                if (phys_page < num_pages && k_pos < kv_len) {
                    const size_t vec_idx =
                        (phys_page * LFM2_NUM_KV_HEADS + kv_head) * PAGE_SIZE + page_sub_offset + t_local;
                    const float ks = key_scales[vec_idx];
                    const float vs = value_scales[vec_idx];
                    const size_t src_elem = vec_idx * LFM2_HEAD_DIM + d_vec * 8U;
                    #pragma unroll
                    for (uint32_t j = 0U; j < 8U; ++j) {
                        const float kv = __half2float(
                            __nv_cvt_fp8_to_halfraw(key_cache_fp8[src_elem + j], __NV_E4M3)
                        ) * ks;
                        const float vv = __half2float(
                            __nv_cvt_fp8_to_halfraw(value_cache_fp8[src_elem + j], __NV_E4M3)
                        ) * vs;
                        smem.qkv.kv.s_K[dst_elem + j] = __float2bfloat16_rn(kv);
                        smem.qkv.kv.s_V[dst_elem + j] = __float2bfloat16_rn(vv);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t j = 0U; j < 8U; ++j) {
                        smem.qkv.kv.s_K[dst_elem + j] = __float2bfloat16_rn(0.0f);
                        smem.qkv.kv.s_V[dst_elem + j] = __float2bfloat16_rn(0.0f);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0U; j < 8U; ++j) {
                    smem.qkv.kv.s_K[dst_elem + j] = __float2bfloat16_rn(0.0f);
                    smem.qkv.kv.s_V[dst_elem + j] = __float2bfloat16_rn(0.0f);
                }
            }
        }
        __syncthreads();

        const bool full_causal =
            (k_base + FLASH_TILE_K <= q_pos_start) && (k_base + FLASH_TILE_K <= kv_len);
        flash_wmma_tile32_step(
            smem, q_frag, O_acc, M_run, L_run,
            warp, r, d_half, d_base,
            k_base, q_pos, kv_len, q_valid, full_causal
        );
        __syncthreads();
    }

    if (q_valid) {
        flash_store_output_vec(
            output, O_acc, L_run, q_tok_start + r, kv_head * LFM2_Q_PER_KV + warp, d_base
        );
    }
}

extern "C" __global__
__launch_bounds__(ATTENTION_FLASH_BLOCK_SIZE)
void paged_hybrid_ragged_gqa_lfm2_bf16_flash_ps16(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_segments,
    size_t total_tokens,
    size_t num_pages,
    size_t block_table_stride
) {
    paged_hybrid_ragged_gqa_lfm2_bf16_flash_body<16>(
        query, key_cache, value_cache, block_table, request_slots, position_ids,
        segment_offsets, output, num_segments, total_tokens, num_pages, block_table_stride
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_FLASH_BLOCK_SIZE)
void paged_hybrid_ragged_gqa_lfm2_bf16_flash_ps32(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_segments,
    size_t total_tokens,
    size_t num_pages,
    size_t block_table_stride
) {
    paged_hybrid_ragged_gqa_lfm2_bf16_flash_body<32>(
        query, key_cache, value_cache, block_table, request_slots, position_ids,
        segment_offsets, output, num_segments, total_tokens, num_pages, block_table_stride
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_FLASH_BLOCK_SIZE)
void paged_hybrid_ragged_gqa_lfm2_fp8_e4m3_flash_ps16(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache_fp8,
    const uint8_t* __restrict__ value_cache_fp8,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_segments,
    size_t total_tokens,
    size_t num_pages,
    size_t block_table_stride
) {
    paged_hybrid_ragged_gqa_lfm2_fp8_e4m3_flash_body<16>(
        query, key_cache_fp8, value_cache_fp8, key_scales, value_scales,
        block_table, request_slots, position_ids, segment_offsets, output,
        num_segments, total_tokens, num_pages, block_table_stride
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_FLASH_BLOCK_SIZE)
void paged_hybrid_ragged_gqa_lfm2_fp8_e4m3_flash_ps32(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache_fp8,
    const uint8_t* __restrict__ value_cache_fp8,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    const uint32_t* __restrict__ segment_offsets,
    __nv_bfloat16* __restrict__ output,
    size_t num_segments,
    size_t total_tokens,
    size_t num_pages,
    size_t block_table_stride
) {
    paged_hybrid_ragged_gqa_lfm2_fp8_e4m3_flash_body<32>(
        query, key_cache_fp8, value_cache_fp8, key_scales, value_scales,
        block_table, request_slots, position_ids, segment_offsets, output,
        num_segments, total_tokens, num_pages, block_table_stride
    );
}


