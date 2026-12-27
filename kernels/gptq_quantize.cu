#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// ============================================================================
// Campaign VII M54: Native GPU Offline GPTQ Calibration Kernels
//
// Exact blocked Cholesky, lower-triangular inversion, H^{-1} Cholesky, and
// 128-column blockwise GPTQ with Hessian-diagonal-weighted FP16 (scale, zero)
// asymmetric 4-bit quantization. Runs strictly offline during calibration;
// production inference uses zero-overhead pre-calibrated W4 weights.
// ============================================================================

// 1. Accumulate H += X^T * X (lower triangle only) where X is [T, K] BF16 and H is [K, K] FP32.
extern "C" __global__ void gptq_accumulate_hessian_bf16_f32(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ h,
    int t_rows,
    int k_dim
) {
    constexpr int TILE = 32;
    if (blockIdx.x > blockIdx.y) return;
    __shared__ float s_a[TILE][TILE + 1];
    __shared__ float s_b[TILE][TILE + 1];

    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;
    for (int t0 = 0; t0 < t_rows; t0 += TILE) {
        const int tr = t0 + threadIdx.x;
        const int tc = t0 + threadIdx.y;
        s_a[threadIdx.y][threadIdx.x] = (row < k_dim && tr < t_rows)
            ? __bfloat162float(x[static_cast<size_t>(tr) * k_dim + row])
            : 0.0f;
        s_b[threadIdx.y][threadIdx.x] = (col < k_dim && tc < t_rows)
            ? __bfloat162float(x[static_cast<size_t>(tc) * k_dim + col])
            : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < TILE; ++p) {
            acc = fmaf(s_a[threadIdx.y][p], s_b[p][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < k_dim && col < k_dim && row >= col) {
        h[static_cast<size_t>(row) * k_dim + col] += acc;
    }
}

// 2. Extract diagonal of [K, K] matrix into [K] vector (avoids downloading K*K to host).
extern "C" __global__ void gptq_extract_diag_f32(
    const float* __restrict__ h,
    float* __restrict__ diag_out,
    int k_dim
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k_dim) {
        diag_out[i] = h[static_cast<size_t>(i) * k_dim + i];
    }
}

// 3. Copy raw lower-triangle H into damped symmetric H_out, scale by 2/T, record h_diag_out.
extern "C" __global__ void gptq_finalize_and_damp_hessian(
    const float* __restrict__ h_raw,
    float* __restrict__ h_out,
    float* __restrict__ h_diag_out,
    int k_dim,
    float scale,
    float damp_add
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= k_dim || col >= k_dim) return;
    if (row == col) {
        float v = h_raw[static_cast<size_t>(row) * k_dim + row] * scale;
        h_diag_out[row] = v;
        if (!(v > 0.0f)) v = 1.0f;
        h_out[static_cast<size_t>(row) * k_dim + row] = v + damp_add;
    } else if (row > col) {
        const float v = h_raw[static_cast<size_t>(row) * k_dim + col] * scale;
        h_out[static_cast<size_t>(row) * k_dim + col] = v;
        h_out[static_cast<size_t>(col) * k_dim + row] = v;
    }
}

// 4. Unblocked Cholesky of diagonal panel A[j0:j0+b, j0:j0+b] (lower triangle, in-place).
//    Sets *status = 1 if a non-positive pivot is encountered.
extern "C" __global__ void gptq_chol_diag_panel(
    float* __restrict__ a,
    int n,
    int j0,
    int b,
    int* __restrict__ status
) {
    __shared__ float s[32][33];
    const int tid = threadIdx.x;
    for (int idx = tid; idx < b * b; idx += blockDim.x) {
        const int r = idx / b;
        const int c = idx % b;
        s[r][c] = (c <= r) ? a[static_cast<size_t>(j0 + r) * n + (j0 + c)] : 0.0f;
    }
    __syncthreads();

    for (int k = 0; k < b; ++k) {
        if (tid == 0) {
            float d = s[k][k];
            if (!(d > 1e-12f)) {
                *status = 1;
                d = 1e-12f;
            }
            s[k][k] = sqrtf(d);
        }
        __syncthreads();
        const float inv_diag = 1.0f / s[k][k];
        for (int i = k + 1 + tid; i < b; i += blockDim.x) {
            s[i][k] *= inv_diag;
        }
        __syncthreads();
        const int rem = b - k - 1;
        for (int idx = tid; idx < rem * rem; idx += blockDim.x) {
            const int r = k + 1 + idx / rem;
            const int c = k + 1 + idx % rem;
            if (c <= r) {
                s[r][c] = fmaf(-s[r][k], s[c][k], s[r][c]);
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < b * b; idx += blockDim.x) {
        const int r = idx / b;
        const int c = idx % b;
        a[static_cast<size_t>(j0 + r) * n + (j0 + c)] = (c <= r) ? s[r][c] : 0.0f;
    }
}

// 5. Solve A[i, j0:j0+b] = A[i, j0:j0+b] * L_{panel}^{-T} for all rows i >= j0 + b.
extern "C" __global__ void gptq_chol_trsm_panel(
    float* __restrict__ a,
    int n,
    int j0,
    int b
) {
    __shared__ float s_l[32][33];
    const int tid = threadIdx.x;
    for (int idx = tid; idx < b * b; idx += blockDim.x) {
        const int r = idx / b;
        const int c = idx % b;
        s_l[r][c] = (c <= r) ? a[static_cast<size_t>(j0 + r) * n + (j0 + c)] : 0.0f;
    }
    __syncthreads();

    const int i = j0 + b + blockIdx.x * blockDim.x + tid;
    if (i >= n) return;

    float row_vals[32];
    for (int c = 0; c < b; ++c) {
        row_vals[c] = a[static_cast<size_t>(i) * n + (j0 + c)];
    }
    for (int k = 0; k < b; ++k) {
        float sum = row_vals[k];
        for (int p = 0; p < k; ++p) {
            sum = fmaf(-row_vals[p], s_l[k][p], sum);
        }
        row_vals[k] = sum / s_l[k][k];
    }
    for (int c = 0; c < b; ++c) {
        a[static_cast<size_t>(i) * n + (j0 + c)] = row_vals[c];
    }
}

// 6. Trailing lower-triangle SYRK update: A[r, c] -= sum_{p=0..b-1} A[r, j0+p] * A[c, j0+p].
extern "C" __global__ void gptq_chol_syrk_trailing(
    float* __restrict__ a,
    int n,
    int j0,
    int b
) {
    constexpr int TILE = 32;
    if (blockIdx.x > blockIdx.y) return;
    __shared__ float s_r[TILE][33];
    __shared__ float s_c[TILE][33];

    const int r0 = j0 + b + blockIdx.y * TILE;
    const int c0 = j0 + b + blockIdx.x * TILE;
    const int r = r0 + threadIdx.y;
    const int c = c0 + threadIdx.x;

    s_r[threadIdx.y][threadIdx.x] = (r < n && threadIdx.x < b)
        ? a[static_cast<size_t>(r) * n + (j0 + threadIdx.x)]
        : 0.0f;
    s_c[threadIdx.y][threadIdx.x] = (c0 + threadIdx.y < n && threadIdx.x < b)
        ? a[static_cast<size_t>(c0 + threadIdx.y) * n + (j0 + threadIdx.x)]
        : 0.0f;
    __syncthreads();

    if (r < n && c < n && r >= c) {
        float acc = 0.0f;
        #pragma unroll
        for (int p = 0; p < 32; ++p) {
            if (p < b) {
                acc = fmaf(s_r[threadIdx.y][p], s_c[threadIdx.x][p], acc);
            }
        }
        a[static_cast<size_t>(r) * n + c] -= acc;
    }
}

// 7. Invert lower-triangular L -> L_inv (column-tiled coalesced forward substitution).
extern "C" __global__ void gptq_invert_lower_tri_blocked(
    const float* __restrict__ l,
    float* __restrict__ linv,
    int n
) {
    __shared__ float s_lrow[32];
    const int c0 = blockIdx.x * blockDim.x;
    const int col = c0 + threadIdx.x;
    const int tid = threadIdx.x;

    // Zero upper triangle above c0 for this block's columns so subsequent reads are clean.
    if (col < n) {
        for (int i = 0; i < c0; ++i) {
            linv[static_cast<size_t>(i) * n + col] = 0.0f;
        }
    }

    for (int i = c0; i < n; ++i) {
        float sum = (i == col) ? 1.0f : 0.0f;
        for (int k0 = c0; k0 < i; k0 += 32) {
            const int k_end = (i - k0 < 32) ? (i - k0) : 32;
            if (tid < k_end) {
                s_lrow[tid] = l[static_cast<size_t>(i) * n + (k0 + tid)];
            }
            __syncthreads();
            if (col < n && i > col) {
                const int start_p = (col > k0) ? (col - k0) : 0;
                #pragma unroll 4
                for (int p = start_p; p < k_end; ++p) {
                    sum = fmaf(-s_lrow[p], linv[static_cast<size_t>(k0 + p) * n + col], sum);
                }
            }
            __syncthreads();
        }
        const float diag = l[static_cast<size_t>(i) * n + i];
        if (col < n) {
            linv[static_cast<size_t>(i) * n + col] = (i >= col) ? (sum / diag) : 0.0f;
        }
        __syncthreads();
    }
}

// 8. Compute symmetric H_inv = L_inv^T * L_inv (tiled 32x32).
extern "C" __global__ void gptq_form_hinv_from_linv(
    const float* __restrict__ linv,
    float* __restrict__ hinv,
    int n
) {
    constexpr int TILE = 32;
    if (blockIdx.x > blockIdx.y) return;
    __shared__ float s_a[TILE][TILE + 1];
    __shared__ float s_b[TILE][TILE + 1];

    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;
    const int p_start = blockIdx.y * TILE;

    float acc = 0.0f;
    for (int p0 = p_start; p0 < n; p0 += TILE) {
        const int pr = p0 + threadIdx.x;
        const int pc = p0 + threadIdx.y;
        s_a[threadIdx.y][threadIdx.x] = (row < n && pr < n && pr >= row)
            ? linv[static_cast<size_t>(pr) * n + row]
            : 0.0f;
        s_b[threadIdx.y][threadIdx.x] = (col < n && pc < n && pc >= col)
            ? linv[static_cast<size_t>(pc) * n + col]
            : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc = fmaf(s_a[threadIdx.y][k], s_b[k][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < n && col < n && row >= col) {
        hinv[static_cast<size_t>(row) * n + col] = acc;
        hinv[static_cast<size_t>(col) * n + row] = acc;
    }
}

// 9. Transpose lower-triangular Cholesky of H_inv into upper-triangular U: U[r, c] = L_hinv[c, r].
extern "C" __global__ void gptq_transpose_lower_to_upper(
    const float* __restrict__ l_in,
    float* __restrict__ u_out,
    int n
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;
    u_out[static_cast<size_t>(row) * n + col] =
        (col >= row) ? l_in[static_cast<size_t>(col) * n + row] : 0.0f;
}

// 10. Convert BF16 [N, K] weight matrix into FP32 [N, K] working buffer.
extern "C" __global__ void gptq_bf16_to_f32_matrix(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    size_t numel
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < numel) {
        dst[idx] = __bfloat162float(src[idx]);
    }
}

// 11. GPTQ 128-column block quantizer (1 thread per output row r in 0..N-1).
//     Quantizes columns [j0 .. j0 + block_b) with g=32 or g=64 Hessian-diagonal-weighted
//     16-point MSE clipping, emits packed u32 nibbles + FP16 (scale, zero), writes scaled
//     errors E[r, 0..block_b), and performs intra-block error compensation.
extern "C" __global__ void gptq_quantize_block_128(
    float* __restrict__ w,
    const float* __restrict__ u,
    const float* __restrict__ h_diag,
    float* __restrict__ err_block,
    uint32_t* __restrict__ packed_out,
    uint32_t* __restrict__ sz_out_u32,
    int n_rows,
    int k_dim,
    int j0,
    int block_b,
    int group_size,
    int clip_steps
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;

    float* w_row = w + static_cast<size_t>(r) * k_dim + j0;
    float* e_row = err_block + static_cast<size_t>(r) * block_b;
    uint32_t* p_row = packed_out + static_cast<size_t>(r) * (k_dim >> 3) + (j0 >> 3);
    __half2* sz_row = reinterpret_cast<__half2*>(sz_out_u32)
        + static_cast<size_t>(r) * (k_dim / group_size)
        + (j0 / group_size);

    float w_loc[128];
    for (int c = 0; c < block_b; ++c) {
        w_loc[c] = w_row[c];
    }

    constexpr float FP16_MAX = 65504.0f;
    float cur_scale = 0.0f;
    float cur_zero = 0.0f;
    float cur_inv_scale = 0.0f;

    for (int c = 0; c < block_b; ++c) {
        if ((c % group_size) == 0) {
            float w_min = 3.4e38f;
            float w_max = -3.4e38f;
            for (int t = 0; t < group_size; ++t) {
                const float v = w_loc[c + t];
                w_min = fminf(w_min, v);
                w_max = fmaxf(w_max, v);
            }
            const float mid = 0.5f * (w_min + w_max);
            const float half_span = 0.5f * fmaxf(w_max - w_min, 0.0f);
            float best_min = w_min;
            float best_max = w_max;
            if (half_span > 0.0f && clip_steps > 1) {
                float best_err = 3.4e38f;
                const float step_delta = 0.30f / static_cast<float>(clip_steps - 1);
                for (int step = 0; step < clip_steps; ++step) {
                    const float ratio = 1.0f - step_delta * static_cast<float>(step);
                    const float c_min = __half2float(__float2half(
                        fmaxf(-FP16_MAX, fminf(FP16_MAX, mid - half_span * ratio))));
                    const float c_max =
                        fmaxf(-FP16_MAX, fminf(FP16_MAX, mid + half_span * ratio));
                    const float c_scale = __half2float(__float2half(
                        fminf(FP16_MAX, fmaxf(c_max - c_min, 0.0f) / 15.0f)));
                    const float inv_s = (c_scale > 0.0f) ? (1.0f / c_scale) : 0.0f;
                    float err = 0.0f;
                    for (int t = 0; t < group_size; ++t) {
                        const float v = w_loc[c + t];
                        int q = __float2int_rn((v - c_min) * inv_s);
                        q = (q < 0) ? 0 : ((q > 15) ? 15 : q);
                        const float d = v - fmaf(static_cast<float>(q), c_scale, c_min);
                        const float hw = fmaxf(h_diag[j0 + c + t], 1e-8f);
                        err = fmaf(hw, d * d, err);
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_min = c_min;
                        best_max = c_max;
                    }
                }
            }
            const __half z_f16 = __float2half(fmaxf(-FP16_MAX, fminf(FP16_MAX, best_min)));
            cur_zero = __half2float(z_f16);
            const float span = fmaxf(fminf(FP16_MAX, best_max) - cur_zero, 0.0f);
            const __half s_f16 = __float2half(fminf(FP16_MAX, span / 15.0f));
            cur_scale = __half2float(s_f16);
            cur_inv_scale = (cur_scale > 0.0f) ? (1.0f / cur_scale) : 0.0f;
            sz_row[c / group_size] = __halves2half2(s_f16, z_f16);
        }

        const float w_val = w_loc[c];
        int q = __float2int_rn((w_val - cur_zero) * cur_inv_scale);
        q = (q < 0) ? 0 : ((q > 15) ? 15 : q);
        const float q_deq = fmaf(static_cast<float>(q), cur_scale, cur_zero);

        const int w_idx = c >> 3;
        const int nib_idx = c & 7;
        if (nib_idx == 0) {
            p_row[w_idx] = static_cast<uint32_t>(q);
        } else {
            p_row[w_idx] |= (static_cast<uint32_t>(q) << (nib_idx * 4));
        }

        const int col_global = j0 + c;
        const float diag_u = u[static_cast<size_t>(col_global) * k_dim + col_global];
        const float err = (w_val - q_deq) / fmaxf(diag_u, 1e-12f);
        e_row[c] = err;

        const float* u_row = u + static_cast<size_t>(col_global) * k_dim + j0;
        for (int k = c + 1; k < block_b; ++k) {
            w_loc[k] = fmaf(-err, u_row[k], w_loc[k]);
        }
    }
}

// 12. Trailing block update: W[r, j_tail] -= sum_{p=0..block_b-1} E[r, p] * U[j0+p, j_tail].
extern "C" __global__ void gptq_trailing_update(
    float* __restrict__ w,
    const float* __restrict__ err_block,
    const float* __restrict__ u,
    int n_rows,
    int k_dim,
    int j0,
    int block_b
) {
    constexpr int TILE = 32;
    __shared__ float s_e[TILE][TILE + 1];
    __shared__ float s_u[TILE][TILE + 1];

    const int r = blockIdx.y * TILE + threadIdx.y;
    const int c = j0 + block_b + blockIdx.x * TILE + threadIdx.x;

    float acc = 0.0f;
    for (int p0 = 0; p0 < block_b; p0 += TILE) {
        s_e[threadIdx.y][threadIdx.x] = (r < n_rows && p0 + threadIdx.x < block_b)
            ? err_block[static_cast<size_t>(r) * block_b + (p0 + threadIdx.x)]
            : 0.0f;
        s_u[threadIdx.y][threadIdx.x] = (c < k_dim && p0 + threadIdx.y < block_b)
            ? u[static_cast<size_t>(j0 + p0 + threadIdx.y) * k_dim + c]
            : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc = fmaf(s_e[threadIdx.y][k], s_u[k][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (r < n_rows && c < k_dim) {
        w[static_cast<size_t>(r) * k_dim + c] -= acc;
    }
}
