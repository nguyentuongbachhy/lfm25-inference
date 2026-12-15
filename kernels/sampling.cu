#include <cuda_bf16.h>

#include <float.h>
#include <stddef.h>
#include <stdint.h>

constexpr int SAMPLING_MAX_BLOCK_SIZE = 256;
constexpr int ARGMAX_ATOMIC_BLOCKS_PER_ROW = 32;

extern "C" __global__
__launch_bounds__(SAMPLING_MAX_BLOCK_SIZE)
void argmax_bf16(
    const __nv_bfloat16* __restrict__ input,
    uint32_t* __restrict__ output,
    size_t numel
) {
    __shared__ float maxima[SAMPLING_MAX_BLOCK_SIZE];
    __shared__ uint32_t indices[SAMPLING_MAX_BLOCK_SIZE];

    float local_maximum = -FLT_MAX;
    uint32_t local_index = 0U;

    for (size_t index = threadIdx.x; index < numel; index += blockDim.x) {
        const float value = __bfloat162float(input[index]);

        if (value > local_maximum) {
            local_maximum = value;
            local_index = static_cast<uint32_t>(index);
        }
    }

    maxima[threadIdx.x] = local_maximum;
    indices[threadIdx.x] = local_index;
    __syncthreads();

    if (threadIdx.x == 0) {
        float maximum = maxima[0];
        uint32_t index = indices[0];

        for (uint32_t thread = 1U; thread < blockDim.x; ++thread) {
            if (maxima[thread] > maximum) {
                maximum = maxima[thread];
                index = indices[thread];
            }
        }

        output[0] = index;
    }
}

extern "C" __global__
__launch_bounds__(SAMPLING_MAX_BLOCK_SIZE)
void argmax_rows_bf16(
    const __nv_bfloat16* __restrict__ input,
    uint32_t* __restrict__ output,
    size_t rows,
    size_t columns
) {
    const size_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    __shared__ float maxima[SAMPLING_MAX_BLOCK_SIZE];
    __shared__ uint32_t indices[SAMPLING_MAX_BLOCK_SIZE];
    float local_maximum = -FLT_MAX;
    uint32_t local_index = 0U;
    const size_t row_base = row * columns;
    for (size_t column = threadIdx.x; column < columns; column += blockDim.x) {
        const float value = __bfloat162float(input[row_base + column]);
        if (value > local_maximum) {
            local_maximum = value;
            local_index = static_cast<uint32_t>(column);
        }
    }
    maxima[threadIdx.x] = local_maximum;
    indices[threadIdx.x] = local_index;
    __syncthreads();
    if (threadIdx.x == 0) {
        float maximum = maxima[0];
        uint32_t index = indices[0];
        for (uint32_t thread = 1U; thread < blockDim.x; ++thread) {
            if (maxima[thread] > maximum) {
                maximum = maxima[thread];
                index = indices[thread];
            }
        }
        output[row] = index;
    }
}

// Pack one BF16 logit together with the exact legacy argmax tie priority into
// a sortable 32-bit key. Production vocab is <= 65536, so eight bits are
// sufficient for both the legacy logical lane (column % 256) and the offset
// within that lane (column / 256).
//
// Legacy behavior that must be preserved:
// - each logical lane scans columns in increasing order and replaces only on >;
// - the final serial reduction prefers the smaller logical lane on equal values;
// - NaN and -inf never beat the -FLT_MAX initialization;
// - +0 and -0 compare equal and are therefore resolved only by tie priority.
__device__ __forceinline__ uint32_t argmax_atomic_key(
    const __nv_bfloat16* __restrict__ input,
    size_t index,
    uint32_t column
) {
    uint16_t bits = reinterpret_cast<const uint16_t*>(input)[index];
    const uint16_t magnitude = bits & 0x7fffU;

    // Ignore NaN exactly as the legacy strict-float comparison does.
    if ((magnitude & 0x7f80U) == 0x7f80U && (magnitude & 0x007fU) != 0U) {
        return 0U;
    }
    // -inf never beats the legacy -FLT_MAX initialization.
    if (bits == 0xff80U) {
        return 0U;
    }
    // Signed zero compares equal in the legacy path.
    if (magnitude == 0U) {
        bits = 0U;
    }

    // Monotonic unsigned encoding for non-NaN BF16 values.
    const uint16_t ordered = (bits & 0x8000U)
        ? static_cast<uint16_t>(~bits)
        : static_cast<uint16_t>(bits ^ 0x8000U);
    const uint32_t logical_lane = column & 0xffU;
    const uint32_t lane_offset = column >> 8U;

    // Larger packed key wins atomicMax. Lower logical lane wins equal-value
    // cross-lane ties; lower offset wins equal-value ties inside one lane.
    return (static_cast<uint32_t>(ordered) << 16U)
        | ((0xffU - logical_lane) << 8U)
        | (0xffU - lane_offset);
}

// Scratchless multi-CTA argmax. `output[row]` is used as the atomic accumulator
// after the Rust launcher asynchronously zeroes it. Each CTA performs a local
// reduction first, limiting global contention to 32 atomicMax operations/row.
extern "C" __global__
__launch_bounds__(SAMPLING_MAX_BLOCK_SIZE)
void argmax_rows_bf16_atomic_stage1(
    const __nv_bfloat16* __restrict__ input,
    uint32_t* __restrict__ output,
    size_t rows,
    size_t columns
) {
    const size_t row = blockIdx.x / ARGMAX_ATOMIC_BLOCKS_PER_ROW;
    const uint32_t row_block =
        static_cast<uint32_t>(blockIdx.x % ARGMAX_ATOMIC_BLOCKS_PER_ROW);
    if (row >= rows) {
        return;
    }

    const uint32_t worker = row_block * SAMPLING_MAX_BLOCK_SIZE + threadIdx.x;
    constexpr uint32_t WORKERS_PER_ROW =
        ARGMAX_ATOMIC_BLOCKS_PER_ROW * SAMPLING_MAX_BLOCK_SIZE;
    const size_t row_base = row * columns;
    uint32_t best_key = 0U;

    for (size_t column = worker; column < columns; column += WORKERS_PER_ROW) {
        const uint32_t key = argmax_atomic_key(
            input,
            row_base + column,
            static_cast<uint32_t>(column)
        );
        best_key = max(best_key, key);
    }

    const uint32_t lane = threadIdx.x & 31U;
    const uint32_t warp = threadIdx.x >> 5U;
    #pragma unroll
    for (uint32_t offset = 16U; offset > 0U; offset >>= 1U) {
        best_key = max(best_key, __shfl_down_sync(0xffffffffU, best_key, offset));
    }

    __shared__ uint32_t warp_keys[8];
    if (lane == 0U) {
        warp_keys[warp] = best_key;
    }
    __syncthreads();

    if (warp == 0U) {
        best_key = lane < 8U ? warp_keys[lane] : 0U;
        #pragma unroll
        for (uint32_t offset = 16U; offset > 0U; offset >>= 1U) {
            best_key = max(best_key, __shfl_down_sync(0xffffffffU, best_key, offset));
        }
        if (lane == 0U) {
            atomicMax(output + row, best_key);
        }
    }
}

// Decode the packed winner in place. Zero means every candidate behaved like
// the legacy initialization (for example an all-NaN/-inf row), whose result is
// index zero.
extern "C" __global__
__launch_bounds__(SAMPLING_MAX_BLOCK_SIZE)
void argmax_rows_bf16_atomic_decode(
    uint32_t* __restrict__ output,
    size_t rows
) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }

    const uint32_t key = output[row];
    if (key == 0U) {
        output[row] = 0U;
        return;
    }

    const uint32_t logical_lane = 0xffU - ((key >> 8U) & 0xffU);
    const uint32_t lane_offset = 0xffU - (key & 0xffU);
    output[row] = (lane_offset << 8U) | logical_lane;
}

extern "C" __global__
__launch_bounds__(SAMPLING_MAX_BLOCK_SIZE)
void apply_logit_mask_bf16(
    __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ bitmasks,
    const uint8_t* __restrict__ row_has_mask,
    size_t rows,
    size_t columns,
    size_t mask_words_per_row
) {
    const size_t row = blockIdx.y;
    if (row >= rows || row_has_mask[row] == 0U) {
        return;
    }
    const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= columns) {
        return;
    }
    const uint32_t word = bitmasks[row * mask_words_per_row + (col >> 5U)];
    if (((word >> (col & 31U)) & 1U) == 0U) {
        reinterpret_cast<uint16_t*>(logits)[row * columns + col] = 0xff80U; // -inf in BF16
    }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) == 0U) {
        bits = 0U;
    }
    return (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
}

__device__ __forceinline__ uint64_t pack_logit_key(float val, uint32_t col) {
    const uint32_t ord = float_to_ordered_u32(val);
    return (static_cast<uint64_t>(ord) << 16ULL) | static_cast<uint64_t>(0xffffU - (col & 0xffffU));
}

__device__ __forceinline__ bool read_penalized_logit(
    const __nv_bfloat16* __restrict__ row_logits,
    const uint32_t* __restrict__ seen_mask,
    bool has_rep_penalty,
    float rep_penalty,
    uint32_t col,
    float* out_val
) {
    float val = __bfloat162float(row_logits[col]);
    if (isnan(val) || (isinf(val) && val < 0.0f)) {
        return false;
    }
    if (isinf(val) && val > 0.0f) {
        val = FLT_MAX;
    }
    if (val == 0.0f) {
        val = 0.0f; // normalize -0.0f to +0.0f for deterministic ordering
    }
    if (has_rep_penalty && ((seen_mask[col >> 5U] >> (col & 31U)) & 1U) != 0U) {
        val = (val >= 0.0f) ? (val / rep_penalty) : (val * rep_penalty);
        if (!isfinite(val)) {
            val = (val > 0.0f) ? FLT_MAX : -FLT_MAX;
        }
        if (val == 0.0f) {
            val = 0.0f;
        }
    }
    *out_val = val;
    return true;
}

__device__ __forceinline__ double next_unit_f64_dev(uint64_t* state) {
    uint64_t x = *state;
    if (x == 0ULL) {
        x = 0x9e3779b97f4a7c15ULL;
    }
    x ^= x << 13ULL;
    x ^= x >> 7ULL;
    x ^= x << 17ULL;
    *state = x;
    return static_cast<double>(x >> 11ULL) * (1.0 / 9007199254740992.0);
}

// GPU-native batched sampler supporting per-row temperature, top-k, top-p,
// repetition penalty, and seeded deterministic RNG without downloading logits
// to CPU. Expects columns <= 65536 (LFM2 vocab = 65536).
extern "C" __global__
__launch_bounds__(SAMPLING_MAX_BLOCK_SIZE)
void sample_rows_bf16(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ temperatures,
    const uint32_t* __restrict__ top_ks,
    const float* __restrict__ top_ps,
    const float* __restrict__ rep_penalties,
    const uint32_t* __restrict__ history_tokens,
    const uint32_t* __restrict__ history_offsets,
    uint64_t* __restrict__ rng_states,
    uint32_t* __restrict__ output,
    size_t rows,
    size_t columns
) {
    const size_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const uint32_t tid = threadIdx.x;
    const __nv_bfloat16* row_logits = logits + row * columns;

    const float temperature = temperatures[row];
    const uint32_t raw_top_k = top_ks[row];
    const float top_p = top_ps[row];
    const float rep_penalty = rep_penalties[row];
    const bool has_rep_penalty = rep_penalty > 1.0f;

    __shared__ uint32_t seen_mask[2048];
    __shared__ uint32_t hist_counts[256];
    __shared__ double hist_probs[256];
    __shared__ float top_scores[256];
    __shared__ uint32_t top_ids[256];
    __shared__ double thread_sums[256];
    __shared__ float warp_max[8];
    __shared__ uint32_t warp_idx[8];
    __shared__ uint32_t warp_cnt[8];
    __shared__ uint64_t s_prefix;
    __shared__ uint64_t s_mask;
    __shared__ uint32_t s_rem_k;
    __shared__ uint32_t s_done;
    __shared__ uint32_t s_top_count;
    __shared__ uint32_t s_valid_count;
    __shared__ float s_max_logit;
    __shared__ uint32_t s_prob_ord_prefix;
    __shared__ uint32_t s_prob_ord_mask;
    __shared__ double s_rem_prob;
    __shared__ double s_total_prob;
    __shared__ double s_target_prob;
    __shared__ uint32_t s_owner_tid;
    __shared__ double s_owner_base;

    if (has_rep_penalty) {
        for (uint32_t w = tid; w < 2048U; w += SAMPLING_MAX_BLOCK_SIZE) {
            seen_mask[w] = 0U;
        }
        __syncthreads();
        const uint32_t h_start = history_offsets[row];
        const uint32_t h_end = history_offsets[row + 1];
        for (uint32_t h = h_start + tid; h < h_end; h += SAMPLING_MAX_BLOCK_SIZE) {
            const uint32_t tok = history_tokens[h];
            if (tok < columns && tok < 65536U) {
                atomicOr(&seen_mask[tok >> 5U], 1U << (tok & 31U));
            }
        }
        __syncthreads();
    }

    // Pass 1: find maximum valid logit + argmax index + valid token count.
    float local_max = -FLT_MAX;
    uint32_t local_idx = 0U;
    uint32_t local_valid = 0U;
    for (uint32_t col = tid; col < columns; col += SAMPLING_MAX_BLOCK_SIZE) {
        float val = 0.0f;
        if (read_penalized_logit(row_logits, seen_mask, has_rep_penalty, rep_penalty, col, &val)) {
            if (local_valid == 0U || val > local_max || (val == local_max && col < local_idx)) {
                local_max = val;
                local_idx = col;
            }
            local_valid += 1U;
        }
    }

    const uint32_t lane = tid & 31U;
    const uint32_t warp = tid >> 5U;
    uint32_t w_valid = local_valid;
    #pragma unroll
    for (uint32_t offset = 16U; offset > 0U; offset >>= 1U) {
        const float other_max = __shfl_down_sync(0xffffffffU, local_max, offset);
        const uint32_t other_idx = __shfl_down_sync(0xffffffffU, local_idx, offset);
        const uint32_t other_valid = __shfl_down_sync(0xffffffffU, w_valid, offset);
        if (other_valid > 0U && (local_valid == 0U || other_max > local_max || (other_max == local_max && other_idx < local_idx))) {
            local_max = other_max;
            local_idx = other_idx;
            local_valid = 1U;
        }
        w_valid += other_valid;
    }
    if (lane == 0U) {
        warp_max[warp] = local_max;
        warp_idx[warp] = local_idx;
        warp_cnt[warp] = w_valid;
    }
    __syncthreads();

    if (tid == 0U) {
        uint32_t total_valid = 0U;
        float best_val = -FLT_MAX;
        uint32_t best_col = 0U;
        for (uint32_t w = 0U; w < 8U; ++w) {
            if (warp_cnt[w] > 0U) {
                if (total_valid == 0U || warp_max[w] > best_val || (warp_max[w] == best_val && warp_idx[w] < best_col)) {
                    best_val = warp_max[w];
                    best_col = warp_idx[w];
                }
                total_valid += warp_cnt[w];
            }
        }
        s_valid_count = total_valid;
        s_max_logit = best_val;
        warp_idx[0] = best_col;
    }
    __syncthreads();

    const uint32_t valid_count = s_valid_count;
    if (valid_count == 0U) {
        if (tid == 0U) {
            output[row] = 0U;
        }
        return;
    }

    const uint32_t effective_k = (raw_top_k == 0U || raw_top_k > valid_count) ? valid_count : raw_top_k;
    if (temperature <= 0.0f || effective_k == 1U || valid_count == 1U) {
        if (tid == 0U) {
            output[row] = warp_idx[0];
        }
        return;
    }

    // Find exact 64-bit threshold key for top-k when effective_k < valid_count.
    uint64_t thresh_key = 0ULL;
    if (effective_k < valid_count) {
        if (tid == 0U) {
            s_prefix = 0ULL;
            s_mask = 0ULL;
            s_rem_k = effective_k;
            s_done = 0U;
        }
        __syncthreads();

        const uint32_t shifts[6] = {40U, 32U, 24U, 16U, 8U, 0U};
        for (int pass = 0; pass < 6; ++pass) {
            if (s_done != 0U) {
                break;
            }
            const uint32_t shift = shifts[pass];
            const uint64_t prefix = s_prefix;
            const uint64_t mask = s_mask;
            hist_counts[tid] = 0U;
            __syncthreads();

            for (uint32_t col = tid; col < columns; col += SAMPLING_MAX_BLOCK_SIZE) {
                float val = 0.0f;
                if (!read_penalized_logit(row_logits, seen_mask, has_rep_penalty, rep_penalty, col, &val)) {
                    continue;
                }
                const uint64_t key = pack_logit_key(val, col);
                if ((key & mask) == prefix) {
                    atomicAdd(&hist_counts[static_cast<uint32_t>((key >> shift) & 0xffULL)], 1U);
                }
            }
            __syncthreads();

            if (tid == 0U) {
                uint32_t rem = s_rem_k;
                for (int bin = 255; bin >= 0; --bin) {
                    const uint32_t c = hist_counts[bin];
                    if (c == 0U) {
                        continue;
                    }
                    if (c >= rem) {
                        s_prefix = prefix | (static_cast<uint64_t>(bin) << shift);
                        s_mask = mask | (0xffULL << shift);
                        s_rem_k = rem;
                        if (c == rem) {
                            s_done = 1U;
                        }
                        break;
                    }
                    rem -= c;
                }
            }
            __syncthreads();
        }
        thresh_key = s_prefix;
    }

    const float max_logit = s_max_logit;
    const double inv_temp = 1.0 / static_cast<double>(temperature);

    // Fast exact path for effective_k <= 256: gather, sort, exact top-p, sample.
    if (effective_k <= 256U) {
        if (tid == 0U) {
            s_top_count = 0U;
        }
        __syncthreads();

        for (uint32_t col = tid; col < columns; col += SAMPLING_MAX_BLOCK_SIZE) {
            float val = 0.0f;
            if (!read_penalized_logit(row_logits, seen_mask, has_rep_penalty, rep_penalty, col, &val)) {
                continue;
            }
            const uint64_t key = pack_logit_key(val, col);
            if (key >= thresh_key) {
                const uint32_t pos = atomicAdd(&s_top_count, 1U);
                if (pos < 256U) {
                    top_scores[pos] = val;
                    top_ids[pos] = col;
                }
            }
        }
        __syncthreads();

        if (tid == 0U) {
            const uint32_t n = (s_top_count < 256U) ? s_top_count : 256U;
            // Insertion sort descending by (score, -id) for exact deterministic ordering.
            for (uint32_t i = 1U; i < n; ++i) {
                const float sc = top_scores[i];
                const uint32_t id = top_ids[i];
                int j = static_cast<int>(i) - 1;
                while (j >= 0 && (top_scores[j] < sc || (top_scores[j] == sc && top_ids[j] > id))) {
                    top_scores[j + 1] = top_scores[j];
                    top_ids[j + 1] = top_ids[j];
                    --j;
                }
                top_scores[j + 1] = sc;
                top_ids[j + 1] = id;
            }

            double total = 0.0;
            for (uint32_t i = 0U; i < n; ++i) {
                const double p = exp(static_cast<double>(top_scores[i] - max_logit) * inv_temp);
                hist_probs[i] = p;
                total += p;
            }
            if (!(total > 0.0) || isnan(total) || isinf(total)) {
                output[row] = warp_idx[0];
                return;
            }

            uint32_t keep = n;
            double nucleus_total = total;
            if (top_p < 1.0f) {
                const double cutoff = static_cast<double>(top_p) * total;
                double cum = 0.0;
                for (uint32_t i = 0U; i < n; ++i) {
                    cum += hist_probs[i];
                    if (cum >= cutoff) {
                        keep = i + 1U;
                        nucleus_total = cum;
                        break;
                    }
                }
            }

            uint64_t rng = rng_states[row];
            const double u = next_unit_f64_dev(&rng);
            rng_states[row] = rng;
            double threshold = u * nucleus_total;
            uint32_t chosen = top_ids[keep - 1U];
            for (uint32_t i = 0U; i < keep; ++i) {
                if (threshold <= hist_probs[i]) {
                    chosen = top_ids[i];
                    break;
                }
                threshold -= hist_probs[i];
            }
            output[row] = chosen;
        }
        return;
    }

    // Large effective_k (> 256): exact probability-weighted radix nucleus + deterministic scan.
    uint32_t min_ord = 0U;
    if (top_p < 1.0f) {
        double local_sum = 0.0;
        for (uint32_t col = tid; col < columns; col += SAMPLING_MAX_BLOCK_SIZE) {
            float val = 0.0f;
            if (!read_penalized_logit(row_logits, seen_mask, has_rep_penalty, rep_penalty, col, &val)) {
                continue;
            }
            if (pack_logit_key(val, col) >= thresh_key) {
                local_sum += exp(static_cast<double>(val - max_logit) * inv_temp);
            }
        }
        thread_sums[tid] = local_sum;
        __syncthreads();
        if (tid == 0U) {
            double total = 0.0;
            for (uint32_t i = 0U; i < SAMPLING_MAX_BLOCK_SIZE; ++i) {
                total += thread_sums[i];
            }
            s_total_prob = total;
            s_prob_ord_prefix = 0U;
            s_prob_ord_mask = 0U;
            s_rem_prob = static_cast<double>(top_p) * total;
            s_done = 0U;
        }
        __syncthreads();

        const uint32_t ord_shifts[4] = {24U, 16U, 8U, 0U};
        for (int pass = 0; pass < 4; ++pass) {
            if (s_done != 0U) {
                break;
            }
            const uint32_t shift = ord_shifts[pass];
            const uint32_t prefix = s_prob_ord_prefix;
            const uint32_t mask = s_prob_ord_mask;
            hist_probs[tid] = 0.0;
            __syncthreads();

            for (uint32_t col = tid; col < columns; col += SAMPLING_MAX_BLOCK_SIZE) {
                float val = 0.0f;
                if (!read_penalized_logit(row_logits, seen_mask, has_rep_penalty, rep_penalty, col, &val)) {
                    continue;
                }
                if (pack_logit_key(val, col) < thresh_key) {
                    continue;
                }
                const uint32_t ord = float_to_ordered_u32(val);
                if ((ord & mask) == prefix) {
                    const double p = exp(static_cast<double>(val - max_logit) * inv_temp);
                    atomicAdd(&hist_probs[(ord >> shift) & 0xffU], p);
                }
            }
            __syncthreads();

            if (tid == 0U) {
                double rem = s_rem_prob;
                for (int bin = 255; bin >= 0; --bin) {
                    const double p = hist_probs[bin];
                    if (p <= 0.0) {
                        continue;
                    }
                    if (p >= rem) {
                        s_prob_ord_prefix = prefix | (static_cast<uint32_t>(bin) << shift);
                        s_prob_ord_mask = mask | (0xffU << shift);
                        s_rem_prob = rem;
                        break;
                    }
                    rem -= p;
                }
            }
            __syncthreads();
        }
        min_ord = s_prob_ord_prefix;
    }

    // Contiguous chunk scan per thread for deterministic increasing-index sampling.
    const uint32_t chunk = (static_cast<uint32_t>(columns) + SAMPLING_MAX_BLOCK_SIZE - 1U) / SAMPLING_MAX_BLOCK_SIZE;
    const uint32_t c_start = tid * chunk;
    const uint32_t c_end = (c_start + chunk < columns) ? (c_start + chunk) : static_cast<uint32_t>(columns);

    double chunk_sum = 0.0;
    for (uint32_t col = c_start; col < c_end; ++col) {
        float val = 0.0f;
        if (!read_penalized_logit(row_logits, seen_mask, has_rep_penalty, rep_penalty, col, &val)) {
            continue;
        }
        if (pack_logit_key(val, col) >= thresh_key && float_to_ordered_u32(val) >= min_ord) {
            chunk_sum += exp(static_cast<double>(val - max_logit) * inv_temp);
        }
    }
    thread_sums[tid] = chunk_sum;
    __syncthreads();

    if (tid == 0U) {
        double total = 0.0;
        for (uint32_t i = 0U; i < SAMPLING_MAX_BLOCK_SIZE; ++i) {
            total += thread_sums[i];
        }
        if (!(total > 0.0) || isnan(total) || isinf(total)) {
            s_owner_tid = SAMPLING_MAX_BLOCK_SIZE;
            output[row] = warp_idx[0];
        } else {
            uint64_t rng = rng_states[row];
            const double u = next_unit_f64_dev(&rng);
            rng_states[row] = rng;
            const double target = u * total;
            s_target_prob = target;
            double cum = 0.0;
            uint32_t owner = SAMPLING_MAX_BLOCK_SIZE - 1U;
            double base = 0.0;
            for (uint32_t i = 0U; i < SAMPLING_MAX_BLOCK_SIZE; ++i) {
                if (thread_sums[i] > 0.0) {
                    owner = i;
                    base = cum;
                    if (cum + thread_sums[i] >= target) {
                        break;
                    }
                    cum += thread_sums[i];
                }
            }
            s_owner_tid = owner;
            s_owner_base = base;
        }
    }
    __syncthreads();

    if (tid == s_owner_tid) {
        const double target = s_target_prob;
        double cum = s_owner_base;
        uint32_t chosen = warp_idx[0];
        for (uint32_t col = c_start; col < c_end; ++col) {
            float val = 0.0f;
            if (!read_penalized_logit(row_logits, seen_mask, has_rep_penalty, rep_penalty, col, &val)) {
                continue;
            }
            if (pack_logit_key(val, col) >= thresh_key && float_to_ordered_u32(val) >= min_ord) {
                const double p = exp(static_cast<double>(val - max_logit) * inv_temp);
                chosen = col;
                cum += p;
                if (cum >= target) {
                    break;
                }
            }
        }
        output[row] = chosen;
    }
}
