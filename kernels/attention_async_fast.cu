#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>

constexpr int ATTENTION_ASYNC_FAST_BLOCK_SIZE = 256;
constexpr int ATTENTION_SPLITK_MERGE_BLOCK_SIZE = 128;
constexpr uint32_t LFM2_NUM_Q_HEADS = 32U;
constexpr uint32_t LFM2_NUM_KV_HEADS = 8U;
constexpr uint32_t LFM2_HEAD_DIM = 64U;
constexpr uint32_t LFM2_Q_PER_KV = 4U;
constexpr uint32_t LFM2_SPLITK_PARTIAL_STRIDE = LFM2_HEAD_DIM + 2U;
constexpr float LFM2_ATTN_SCALE = 0.125f;

template <int PAGE_SIZE>
__device__ __forceinline__ size_t cache_index(
    size_t page,
    uint32_t kv_head,
    size_t offset,
    size_t dim
) {
    return (((page * LFM2_NUM_KV_HEADS + kv_head) * PAGE_SIZE + offset)
        * LFM2_HEAD_DIM + dim);
}

// M19 GQA-4 Register-Reused Vectorized LDG.128 Paged Decode Attention.
//
// Execution topology:
// - 256 threads = 8 warps = 32 sub-warp groups of 8 threads.
// - Each 8-thread group owns 8 contiguous BF16 head dimensions per thread
//   (16 bytes = one coalesced 128-bit uint4 load; 8 threads = one 128-byte
//   cache line for a full d=64 K or V vector).
// - Every K/V vector loaded once into registers is reused across all 4 GQA
//   query heads sharing that KV head (4x GQA register reuse).
// - All 256 threads remain 100% active through the entire KV scan with zero
//   __syncthreads() inside the loop, processing 32 tokens (2 PS16 pages or
//   1 PS32 page) in parallel per outer iteration without integer div/mod.
// - Epilogue reduces 4 groups per warp via warp shuffles first, then uses one
//   single __syncthreads() barrier across 8,448 bytes of shared memory so
//   warps 0..3 reduce all 4 Q-heads in parallel.
template <int PAGE_SIZE, bool RAGGED, bool SPLITK>
__device__ __forceinline__ void paged_gqa4_vec128_body(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t block_table_rows,
    uint32_t num_splits
) {
    const size_t split = SPLITK ? (blockIdx.x % num_splits) : 0U;
    const size_t item = SPLITK ? (blockIdx.x / num_splits) : blockIdx.x;
    const size_t token = item / LFM2_NUM_KV_HEADS;
    const uint32_t kv_head = static_cast<uint32_t>(item % LFM2_NUM_KV_HEADS);
    if (token >= num_tokens || block_table_stride == 0) {
        return;
    }
    if (SPLITK && num_splits <= 1U) {
        return;
    }

    size_t table_row = 0;
    if (RAGGED) {
        table_row = static_cast<size_t>(request_slots[token]);
        if (table_row >= block_table_rows) {
            return;
        }
    }
    const uint32_t* __restrict__ block_table =
        block_tables + table_row * block_table_stride;

    const uint32_t position = position_ids[token];
    if (static_cast<size_t>(position) >= block_table_stride * PAGE_SIZE) {
        return;
    }

    const size_t seq_len = static_cast<size_t>(position) + 1U;
    const size_t total_pages = static_cast<size_t>(position) / PAGE_SIZE + 1U;
    const size_t first_page = SPLITK ? (total_pages * split / num_splits) : 0U;
    const size_t end_page = SPLITK ? (total_pages * (split + 1U) / num_splits) : total_pages;

    const uint32_t warp = threadIdx.x >> 5;           // 0..7
    const uint32_t lane = threadIdx.x & 31U;          // 0..31
    const uint32_t group_in_warp = lane >> 3;         // 0..3
    const uint32_t sublane = lane & 7U;               // 0..7
    const uint32_t group_id = threadIdx.x >> 3;       // 0..31
    const uint32_t dim_base = sublane * 8U;
    // Uniform 8-lane mask for this sub-warp group so partial tail pages
    // (where some groups in a warp have tok_idx >= seq_len) never deadlock.
    const uint32_t group_mask = 0xffU << (group_in_warp * 8U);

    if (SPLITK && first_page >= end_page) {
        if (warp < LFM2_Q_PER_KV) {
            const uint32_t q_head = kv_head * LFM2_Q_PER_KV + warp;
            const size_t partial_base =
                ((token * LFM2_NUM_Q_HEADS + q_head) * num_splits + split)
                * LFM2_SPLITK_PARTIAL_STRIDE;
            if (lane == 0U) {
                partials[partial_base] = -INFINITY;
                partials[partial_base + 1U] = 0.0f;
            }
            partials[partial_base + 2U + lane] = 0.0f;
            partials[partial_base + 2U + 32U + lane] = 0.0f;
        }
        return;
    }

    float q[LFM2_Q_PER_KV][8];
    #pragma unroll
    for (uint32_t h = 0; h < LFM2_Q_PER_KV; ++h) {
        const uint32_t q_head = kv_head * LFM2_Q_PER_KV + h;
        const size_t q_off =
            (token * LFM2_NUM_Q_HEADS + q_head) * LFM2_HEAD_DIM + dim_base;
        const uint4 qv = *reinterpret_cast<const uint4*>(query + q_off);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(q2[i]);
            q[h][2 * i] = f.x * LFM2_ATTN_SCALE;
            q[h][2 * i + 1] = f.y * LFM2_ATTN_SCALE;
        }
    }

    float max_val[LFM2_Q_PER_KV] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float denom[LFM2_Q_PER_KV] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[LFM2_Q_PER_KV][8];
    #pragma unroll
    for (uint32_t h = 0; h < LFM2_Q_PER_KV; ++h) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[h][i] = 0.0f;
        }
    }

    constexpr size_t PAGES_PER_ITER = (PAGE_SIZE == 16) ? 2U : 1U;
    const size_t page_delta = (PAGE_SIZE == 16) ? static_cast<size_t>(group_id >> 4) : 0U;
    const size_t page_off = (PAGE_SIZE == 16)
        ? static_cast<size_t>(group_id & 15U)
        : static_cast<size_t>(group_id);

    for (size_t base_page = first_page; base_page < end_page; base_page += PAGES_PER_ITER) {
        const size_t logical_page = base_page + page_delta;
        if (logical_page < end_page) {
            const size_t tok_idx = logical_page * PAGE_SIZE + page_off;
            if (tok_idx < seq_len) {
                const size_t phys_page = static_cast<size_t>(block_table[logical_page]);
                if (phys_page < num_pages) {
                    const size_t kv_off =
                        cache_index<PAGE_SIZE>(phys_page, kv_head, page_off, dim_base);
                    const uint4 kv_raw = *reinterpret_cast<const uint4*>(key_cache + kv_off);
                    const uint4 vv_raw = *reinterpret_cast<const uint4*>(value_cache + kv_off);
                    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv_raw);
                    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv_raw);
                    float kf[8];
                    float vf[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 fk = __bfloat1622float2(k2[i]);
                        const float2 fv = __bfloat1622float2(v2[i]);
                        kf[2 * i] = fk.x;
                        kf[2 * i + 1] = fk.y;
                        vf[2 * i] = fv.x;
                        vf[2 * i + 1] = fv.y;
                    }

                    #pragma unroll
                    for (uint32_t h = 0; h < LFM2_Q_PER_KV; ++h) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            dot += q[h][i] * kf[i];
                        }
                        dot += __shfl_xor_sync(group_mask, dot, 4, 8);
                        dot += __shfl_xor_sync(group_mask, dot, 2, 8);
                        dot += __shfl_xor_sync(group_mask, dot, 1, 8);

                        const float next_m = fmaxf(max_val[h], dot);
                        const float old_s =
                            (denom[h] == 0.0f) ? 0.0f : __expf(max_val[h] - next_m);
                        const float new_s = isfinite(dot) ? __expf(dot - next_m) : 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[h][i] = acc[h][i] * old_s + vf[i] * new_s;
                        }
                        denom[h] = denom[h] * old_s + new_s;
                        max_val[h] = next_m;
                    }
                }
            }
        }
    }

    __shared__ float smem_m[LFM2_Q_PER_KV][8];
    __shared__ float smem_l[LFM2_Q_PER_KV][8];
    __shared__ float smem_o[LFM2_Q_PER_KV][8][LFM2_HEAD_DIM];

    // Step 1: Intra-warp reduction across the 4 groups (32 -> 8 warp partials).
    #pragma unroll
    for (uint32_t h = 0; h < LFM2_Q_PER_KV; ++h) {
        #pragma unroll
        for (int delta = 16; delta >= 8; delta >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffU, max_val[h], delta);
            const float ol = __shfl_xor_sync(0xffffffffU, denom[h], delta);
            const float nm = fmaxf(max_val[h], om);
            const float s_self = (denom[h] == 0.0f) ? 0.0f : __expf(max_val[h] - nm);
            const float s_other = (ol == 0.0f) ? 0.0f : __expf(om - nm);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float oa = __shfl_xor_sync(0xffffffffU, acc[h][i], delta);
                acc[h][i] = acc[h][i] * s_self + oa * s_other;
            }
            denom[h] = denom[h] * s_self + ol * s_other;
            max_val[h] = nm;
        }
        if (group_in_warp == 0U) {
            if (sublane == 0U) {
                smem_m[h][warp] = max_val[h];
                smem_l[h][warp] = denom[h];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem_o[h][warp][dim_base + i] = acc[h][i];
            }
        }
    }

    __syncthreads();

    // Step 2: Warps 0..3 reduce all 4 Q-heads in parallel across the 8 warp partials.
    if (warp < LFM2_Q_PER_KV) {
        const uint32_t h = warp;
        const float wm = (lane < 8U) ? smem_m[h][lane] : -INFINITY;
        const float wl = (lane < 8U) ? smem_l[h][lane] : 0.0f;

        float gm = wm;
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffU, gm, 4, 8));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffU, gm, 2, 8));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffU, gm, 1, 8));
        gm = __shfl_sync(0xffffffffU, gm, 0);

        const float w_scale = (lane < 8U && wl > 0.0f) ? __expf(wm - gm) : 0.0f;
        float gl = (lane < 8U) ? (wl * w_scale) : 0.0f;
        gl += __shfl_xor_sync(0xffffffffU, gl, 4, 8);
        gl += __shfl_xor_sync(0xffffffffU, gl, 2, 8);
        gl += __shfl_xor_sync(0xffffffffU, gl, 1, 8);
        gl = __shfl_sync(0xffffffffU, gl, 0);

        float o0 = 0.0f;
        float o1 = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 8U; ++w) {
            const float sw = __shfl_sync(0xffffffffU, w_scale, w);
            o0 += smem_o[h][w][lane] * sw;
            o1 += smem_o[h][w][lane + 32U] * sw;
        }

        const uint32_t q_head = kv_head * LFM2_Q_PER_KV + h;
        if (SPLITK) {
            const size_t partial_base =
                ((token * LFM2_NUM_Q_HEADS + q_head) * num_splits + split)
                * LFM2_SPLITK_PARTIAL_STRIDE;
            if (lane == 0U) {
                partials[partial_base] = gm;
                partials[partial_base + 1U] = gl;
            }
            partials[partial_base + 2U + lane] = o0;
            partials[partial_base + 2U + 32U + lane] = o1;
        } else {
            const size_t output_base =
                (token * LFM2_NUM_Q_HEADS + q_head) * LFM2_HEAD_DIM;
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            output[output_base + lane] = __float2bfloat16_rn(o0 * inv_l);
            output[output_base + lane + 32U] = __float2bfloat16_rn(o1 * inv_l);
        }
    }
}

// Parallel 128-thread split-K merge (4 warps = 4 Q-heads, zero idle warps,
// supports 2..=32 splits via warp-wide shuffle reductions).
extern "C" __global__
__launch_bounds__(ATTENTION_SPLITK_MERGE_BLOCK_SIZE)
void merge_ragged_gqa_lfm2_bf16_splitk(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    uint32_t num_splits
) {
    const size_t token = blockIdx.x / LFM2_NUM_KV_HEADS;
    const uint32_t kv_head = static_cast<uint32_t>(blockIdx.x % LFM2_NUM_KV_HEADS);
    if (token >= num_tokens || num_splits <= 1U || num_splits > 32U) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5;
    if (warp >= LFM2_Q_PER_KV) {
        return;
    }
    const uint32_t q_head = kv_head * LFM2_Q_PER_KV + warp;
    const size_t q_base =
        (token * LFM2_NUM_Q_HEADS + q_head) * num_splits * LFM2_SPLITK_PARTIAL_STRIDE;

    const float sm = (lane < num_splits)
        ? partials[q_base + lane * LFM2_SPLITK_PARTIAL_STRIDE]
        : -INFINITY;
    const float sl = (lane < num_splits)
        ? partials[q_base + lane * LFM2_SPLITK_PARTIAL_STRIDE + 1U]
        : 0.0f;

    float gm = sm;
    #pragma unroll
    for (uint32_t delta = 16U; delta > 0U; delta >>= 1U) {
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffU, gm, delta));
    }

    const float w_lane = (lane < num_splits && sl > 0.0f) ? __expf(sm - gm) : 0.0f;
    float gl = (lane < num_splits) ? (sl * w_lane) : 0.0f;
    #pragma unroll
    for (uint32_t delta = 16U; delta > 0U; delta >>= 1U) {
        gl += __shfl_xor_sync(0xffffffffU, gl, delta);
    }

    float o0 = 0.0f;
    float o1 = 0.0f;
    for (uint32_t split = 0; split < num_splits; ++split) {
        const float ws = __shfl_sync(0xffffffffU, w_lane, split);
        if (ws != 0.0f) {
            const size_t base = q_base + split * LFM2_SPLITK_PARTIAL_STRIDE + 2U;
            o0 += partials[base + lane] * ws;
            o1 += partials[base + lane + 32U] * ws;
        }
    }

    const size_t output_base =
        (token * LFM2_NUM_Q_HEADS + q_head) * LFM2_HEAD_DIM;
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    output[output_base + lane] = __float2bfloat16_rn(o0 * inv_l);
    output[output_base + lane + 32U] = __float2bfloat16_rn(o1 * inv_l);
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_gqa_lfm2_bf16_async_fast_ps16(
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
    paged_gqa4_vec128_body<16, false, false>(
        query, key_cache, value_cache, block_table, nullptr, position_ids,
        nullptr, output, num_tokens, num_pages, block_table_length, 1, 1U
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_gqa_lfm2_bf16_async_fast_ps32(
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
    paged_gqa4_vec128_body<32, false, false>(
        query, key_cache, value_cache, block_table, nullptr, position_ids,
        nullptr, output, num_tokens, num_pages, block_table_length, 1, 1U
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_gqa_lfm2_bf16_splitk_ps16(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ position_ids,
    float* __restrict__ partials,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_length,
    uint32_t num_splits
) {
    paged_gqa4_vec128_body<16, false, true>(
        query, key_cache, value_cache, block_table, nullptr, position_ids,
        partials, nullptr, num_tokens, num_pages, block_table_length, 1, num_splits
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_gqa_lfm2_bf16_splitk_ps32(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ position_ids,
    float* __restrict__ partials,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_length,
    uint32_t num_splits
) {
    paged_gqa4_vec128_body<32, false, true>(
        query, key_cache, value_cache, block_table, nullptr, position_ids,
        partials, nullptr, num_tokens, num_pages, block_table_length, 1, num_splits
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_ragged_gqa_lfm2_bf16_async_fast_ps16(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t block_table_rows
) {
    paged_gqa4_vec128_body<16, true, false>(
        query, key_cache, value_cache, block_tables, request_slots, position_ids,
        nullptr, output, num_tokens, num_pages, block_table_stride, block_table_rows, 1U
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_ragged_gqa_lfm2_bf16_async_fast_ps32(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t block_table_rows
) {
    paged_gqa4_vec128_body<32, true, false>(
        query, key_cache, value_cache, block_tables, request_slots, position_ids,
        nullptr, output, num_tokens, num_pages, block_table_stride, block_table_rows, 1U
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_ragged_gqa_lfm2_bf16_splitk_ps16(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    float* __restrict__ partials,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t block_table_rows,
    uint32_t num_splits
) {
    paged_gqa4_vec128_body<16, true, true>(
        query, key_cache, value_cache, block_tables, request_slots, position_ids,
        partials, nullptr, num_tokens, num_pages, block_table_stride, block_table_rows,
        num_splits
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_ragged_gqa_lfm2_bf16_splitk_ps32(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key_cache,
    const __nv_bfloat16* __restrict__ value_cache,
    const uint32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    float* __restrict__ partials,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t block_table_rows,
    uint32_t num_splits
) {
    paged_gqa4_vec128_body<32, true, true>(
        query, key_cache, value_cache, block_tables, request_slots, position_ids,
        partials, nullptr, num_tokens, num_pages, block_table_stride, block_table_rows,
        num_splits
    );
}

// M20 FP8 E4M3 Paged GQA-4 Decode Attention with fused register dequantization.
// Uses coalesced 64-bit loads (8 E4M3 bytes/thread = 64 bytes/token) plus
// per-(token, KV-head) dynamic FP32 scales applied once per head reduction.
template <int PAGE_SIZE, bool RAGGED, bool SPLITK>
__device__ __forceinline__ void paged_gqa4_fp8_e4m3_body(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache_fp8,
    const uint8_t* __restrict__ value_cache_fp8,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t block_table_rows,
    uint32_t num_splits
) {
    const size_t split = SPLITK ? (blockIdx.x % num_splits) : 0U;
    const size_t item = SPLITK ? (blockIdx.x / num_splits) : blockIdx.x;
    const size_t token = item / LFM2_NUM_KV_HEADS;
    const uint32_t kv_head = static_cast<uint32_t>(item % LFM2_NUM_KV_HEADS);
    if (token >= num_tokens || block_table_stride == 0) {
        return;
    }
    if (SPLITK && num_splits <= 1U) {
        return;
    }

    size_t table_row = 0;
    if (RAGGED) {
        table_row = static_cast<size_t>(request_slots[token]);
        if (table_row >= block_table_rows) {
            return;
        }
    }
    const uint32_t* __restrict__ block_table =
        block_tables + table_row * block_table_stride;

    const uint32_t position = position_ids[token];
    if (static_cast<size_t>(position) >= block_table_stride * PAGE_SIZE) {
        return;
    }

    const size_t seq_len = static_cast<size_t>(position) + 1U;
    const size_t total_pages = static_cast<size_t>(position) / PAGE_SIZE + 1U;
    const size_t first_page = SPLITK ? (total_pages * split / num_splits) : 0U;
    const size_t end_page = SPLITK ? (total_pages * (split + 1U) / num_splits) : total_pages;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t group_in_warp = lane >> 3;
    const uint32_t sublane = lane & 7U;
    const uint32_t group_id = threadIdx.x >> 3;
    const uint32_t dim_base = sublane * 8U;
    const uint32_t group_mask = 0xffU << (group_in_warp * 8U);

    if (SPLITK && first_page >= end_page) {
        if (warp < LFM2_Q_PER_KV) {
            const uint32_t q_head = kv_head * LFM2_Q_PER_KV + warp;
            const size_t partial_base =
                ((token * LFM2_NUM_Q_HEADS + q_head) * num_splits + split)
                * LFM2_SPLITK_PARTIAL_STRIDE;
            if (lane == 0U) {
                partials[partial_base] = -INFINITY;
                partials[partial_base + 1U] = 0.0f;
            }
            partials[partial_base + 2U + lane] = 0.0f;
            partials[partial_base + 2U + 32U + lane] = 0.0f;
        }
        return;
    }

    float q[LFM2_Q_PER_KV][8];
    #pragma unroll
    for (uint32_t h = 0; h < LFM2_Q_PER_KV; ++h) {
        const uint32_t q_head = kv_head * LFM2_Q_PER_KV + h;
        const size_t q_off =
            (token * LFM2_NUM_Q_HEADS + q_head) * LFM2_HEAD_DIM + dim_base;
        const uint4 qv = *reinterpret_cast<const uint4*>(query + q_off);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(q2[i]);
            q[h][2 * i] = f.x * LFM2_ATTN_SCALE;
            q[h][2 * i + 1] = f.y * LFM2_ATTN_SCALE;
        }
    }

    float max_val[LFM2_Q_PER_KV] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float denom[LFM2_Q_PER_KV] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[LFM2_Q_PER_KV][8];
    #pragma unroll
    for (uint32_t h = 0; h < LFM2_Q_PER_KV; ++h) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[h][i] = 0.0f;
        }
    }

    constexpr size_t PAGES_PER_ITER = (PAGE_SIZE == 16) ? 2U : 1U;
    const size_t page_delta = (PAGE_SIZE == 16) ? static_cast<size_t>(group_id >> 4) : 0U;
    const size_t page_off = (PAGE_SIZE == 16)
        ? static_cast<size_t>(group_id & 15U)
        : static_cast<size_t>(group_id);

    for (size_t base_page = first_page; base_page < end_page; base_page += PAGES_PER_ITER) {
        const size_t logical_page = base_page + page_delta;
        if (logical_page < end_page) {
            const size_t tok_idx = logical_page * PAGE_SIZE + page_off;
            if (tok_idx < seq_len) {
                const size_t phys_page = static_cast<size_t>(block_table[logical_page]);
                if (phys_page < num_pages) {
                    const size_t vec_idx =
                        (phys_page * LFM2_NUM_KV_HEADS + kv_head) * PAGE_SIZE + page_off;
                    const size_t kv_off = vec_idx * LFM2_HEAD_DIM + dim_base;
                    const uint2 kv_raw = *reinterpret_cast<const uint2*>(key_cache_fp8 + kv_off);
                    const uint2 vv_raw = *reinterpret_cast<const uint2*>(value_cache_fp8 + kv_off);
                    const float ks = key_scales[vec_idx];
                    const float vs = value_scales[vec_idx];

                    const __nv_fp8x2_storage_t* k2 =
                        reinterpret_cast<const __nv_fp8x2_storage_t*>(&kv_raw);
                    const __nv_fp8x2_storage_t* v2 =
                        reinterpret_cast<const __nv_fp8x2_storage_t*>(&vv_raw);
                    float kf[8];
                    float vf[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const __half2 hk = __nv_cvt_fp8x2_to_halfraw2(k2[i], __NV_E4M3);
                        const __half2 hv = __nv_cvt_fp8x2_to_halfraw2(v2[i], __NV_E4M3);
                        const float2 fk = __half22float2(hk);
                        const float2 fv = __half22float2(hv);
                        kf[2 * i] = fk.x;
                        kf[2 * i + 1] = fk.y;
                        vf[2 * i] = fv.x;
                        vf[2 * i + 1] = fv.y;
                    }

                    #pragma unroll
                    for (uint32_t h = 0; h < LFM2_Q_PER_KV; ++h) {
                        float dot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            dot += q[h][i] * kf[i];
                        }
                        dot += __shfl_xor_sync(group_mask, dot, 4, 8);
                        dot += __shfl_xor_sync(group_mask, dot, 2, 8);
                        dot += __shfl_xor_sync(group_mask, dot, 1, 8);
                        dot *= ks;

                        const float next_m = fmaxf(max_val[h], dot);
                        const float old_s =
                            (denom[h] == 0.0f) ? 0.0f : __expf(max_val[h] - next_m);
                        const float new_s = isfinite(dot) ? __expf(dot - next_m) : 0.0f;
                        const float v_weight = new_s * vs;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            acc[h][i] = acc[h][i] * old_s + vf[i] * v_weight;
                        }
                        denom[h] = denom[h] * old_s + new_s;
                        max_val[h] = next_m;
                    }
                }
            }
        }
    }

    __shared__ float smem_m[LFM2_Q_PER_KV][8];
    __shared__ float smem_l[LFM2_Q_PER_KV][8];
    __shared__ float smem_o[LFM2_Q_PER_KV][8][LFM2_HEAD_DIM];

    #pragma unroll
    for (uint32_t h = 0; h < LFM2_Q_PER_KV; ++h) {
        #pragma unroll
        for (int delta = 16; delta >= 8; delta >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffU, max_val[h], delta);
            const float ol = __shfl_xor_sync(0xffffffffU, denom[h], delta);
            const float nm = fmaxf(max_val[h], om);
            const float s_self = (denom[h] == 0.0f) ? 0.0f : __expf(max_val[h] - nm);
            const float s_other = (ol == 0.0f) ? 0.0f : __expf(om - nm);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float oa = __shfl_xor_sync(0xffffffffU, acc[h][i], delta);
                acc[h][i] = acc[h][i] * s_self + oa * s_other;
            }
            denom[h] = denom[h] * s_self + ol * s_other;
            max_val[h] = nm;
        }
        if (group_in_warp == 0U) {
            if (sublane == 0U) {
                smem_m[h][warp] = max_val[h];
                smem_l[h][warp] = denom[h];
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem_o[h][warp][dim_base + i] = acc[h][i];
            }
        }
    }
    __syncthreads();

    if (warp < LFM2_Q_PER_KV) {
        const uint32_t h = warp;
        const float wm = (lane < 8U) ? smem_m[h][lane] : -INFINITY;
        const float wl = (lane < 8U) ? smem_l[h][lane] : 0.0f;

        float gm = wm;
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffU, gm, 4, 8));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffU, gm, 2, 8));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffU, gm, 1, 8));
        gm = __shfl_sync(0xffffffffU, gm, 0);

        const float w_scale = (lane < 8U && wl > 0.0f) ? __expf(wm - gm) : 0.0f;
        float gl = (lane < 8U) ? (wl * w_scale) : 0.0f;
        gl += __shfl_xor_sync(0xffffffffU, gl, 4, 8);
        gl += __shfl_xor_sync(0xffffffffU, gl, 2, 8);
        gl += __shfl_xor_sync(0xffffffffU, gl, 1, 8);
        gl = __shfl_sync(0xffffffffU, gl, 0);

        float o0 = 0.0f;
        float o1 = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 8U; ++w) {
            const float sw = __shfl_sync(0xffffffffU, w_scale, w);
            o0 += smem_o[h][w][lane] * sw;
            o1 += smem_o[h][w][lane + 32U] * sw;
        }

        const uint32_t q_head = kv_head * LFM2_Q_PER_KV + h;
        if (SPLITK) {
            const size_t partial_base =
                ((token * LFM2_NUM_Q_HEADS + q_head) * num_splits + split)
                * LFM2_SPLITK_PARTIAL_STRIDE;
            if (lane == 0U) {
                partials[partial_base] = gm;
                partials[partial_base + 1U] = gl;
            }
            partials[partial_base + 2U + lane] = o0;
            partials[partial_base + 2U + 32U + lane] = o1;
        } else {
            const size_t output_base =
                (token * LFM2_NUM_Q_HEADS + q_head) * LFM2_HEAD_DIM;
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            output[output_base + lane] = __float2bfloat16_rn(o0 * inv_l);
            output[output_base + lane + 32U] = __float2bfloat16_rn(o1 * inv_l);
        }
    }
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_gqa_lfm2_fp8_e4m3_ps16(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache,
    const uint8_t* __restrict__ value_cache,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ position_ids,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_length
) {
    paged_gqa4_fp8_e4m3_body<16, false, false>(
        query, key_cache, value_cache, key_scales, value_scales,
        block_table, nullptr, position_ids, nullptr, output,
        num_tokens, num_pages, block_table_length, 1, 1U
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_gqa_lfm2_fp8_e4m3_ps32(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache,
    const uint8_t* __restrict__ value_cache,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ position_ids,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_length
) {
    paged_gqa4_fp8_e4m3_body<32, false, false>(
        query, key_cache, value_cache, key_scales, value_scales,
        block_table, nullptr, position_ids, nullptr, output,
        num_tokens, num_pages, block_table_length, 1, 1U
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_gqa_lfm2_fp8_e4m3_splitk_ps16(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache,
    const uint8_t* __restrict__ value_cache,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ position_ids,
    float* __restrict__ partials,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_length,
    uint32_t num_splits
) {
    paged_gqa4_fp8_e4m3_body<16, false, true>(
        query, key_cache, value_cache, key_scales, value_scales,
        block_table, nullptr, position_ids, partials, nullptr,
        num_tokens, num_pages, block_table_length, 1, num_splits
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_gqa_lfm2_fp8_e4m3_splitk_ps32(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache,
    const uint8_t* __restrict__ value_cache,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ position_ids,
    float* __restrict__ partials,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_length,
    uint32_t num_splits
) {
    paged_gqa4_fp8_e4m3_body<32, false, true>(
        query, key_cache, value_cache, key_scales, value_scales,
        block_table, nullptr, position_ids, partials, nullptr,
        num_tokens, num_pages, block_table_length, 1, num_splits
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_ragged_gqa_lfm2_fp8_e4m3_ps16(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache,
    const uint8_t* __restrict__ value_cache,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t block_table_rows
) {
    paged_gqa4_fp8_e4m3_body<16, true, false>(
        query, key_cache, value_cache, key_scales, value_scales,
        block_tables, request_slots, position_ids, nullptr, output,
        num_tokens, num_pages, block_table_stride, block_table_rows, 1U
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_ragged_gqa_lfm2_fp8_e4m3_ps32(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache,
    const uint8_t* __restrict__ value_cache,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    __nv_bfloat16* __restrict__ output,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t block_table_rows
) {
    paged_gqa4_fp8_e4m3_body<32, true, false>(
        query, key_cache, value_cache, key_scales, value_scales,
        block_tables, request_slots, position_ids, nullptr, output,
        num_tokens, num_pages, block_table_stride, block_table_rows, 1U
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_ragged_gqa_lfm2_fp8_e4m3_splitk_ps16(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache,
    const uint8_t* __restrict__ value_cache,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    float* __restrict__ partials,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t block_table_rows,
    uint32_t num_splits
) {
    paged_gqa4_fp8_e4m3_body<16, true, true>(
        query, key_cache, value_cache, key_scales, value_scales,
        block_tables, request_slots, position_ids, partials, nullptr,
        num_tokens, num_pages, block_table_stride, block_table_rows, num_splits
    );
}

extern "C" __global__
__launch_bounds__(ATTENTION_ASYNC_FAST_BLOCK_SIZE)
void paged_ragged_gqa_lfm2_fp8_e4m3_splitk_ps32(
    const __nv_bfloat16* __restrict__ query,
    const uint8_t* __restrict__ key_cache,
    const uint8_t* __restrict__ value_cache,
    const float* __restrict__ key_scales,
    const float* __restrict__ value_scales,
    const uint32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ request_slots,
    const uint32_t* __restrict__ position_ids,
    float* __restrict__ partials,
    size_t num_tokens,
    size_t num_pages,
    size_t block_table_stride,
    size_t block_table_rows,
    uint32_t num_splits
) {
    paged_gqa4_fp8_e4m3_body<32, true, true>(
        query, key_cache, value_cache, key_scales, value_scales,
        block_tables, request_slots, position_ids, partials, nullptr,
        num_tokens, num_pages, block_table_stride, block_table_rows, num_splits
    );
}
