use anyhow::{Context as _, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;

use crate::{
    cuda::CudaRuntime,
    tensor::{Shape, Tensor},
};

/// Accumulates `H += X^T * X` (lower triangle) on GPU where `x` has shape `[T, K]`.
pub(crate) fn gptq_accumulate_hessian(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    h_raw: &mut CudaSlice<f32>,
) -> Result<()> {
    let dims = x.dims();
    ensure!(
        dims.len() == 2,
        "GPTQ Hessian input must be 2D, got {dims:?}"
    );
    let t_rows = dims[0];
    let k_dim = dims[1];
    ensure!(
        h_raw.len() == k_dim * k_dim,
        "GPTQ Hessian buffer len {} != K*K ({})",
        h_raw.len(),
        k_dim * k_dim
    );
    unsafe {
        runtime
            .kernels()
            .gptq_quantize()?
            .launch_accumulate_hessian(runtime.stream(), x.storage(), h_raw, t_rows, k_dim)
    }
}

/// Prepared upper-triangular Cholesky factor `U = chol(H^{-1})^T` and raw scaled `diag(H)` on GPU.
pub(crate) struct PreparedGptqHessian {
    pub(crate) u_hinv: CudaSlice<f32>,
    pub(crate) h_diag: CudaSlice<f32>,
    pub(crate) k_dim: usize,
    pub(crate) applied_damp_percent: f32,
}

/// Computes `U = chol(H^{-1})^T` and `h_diag` from accumulated `H_raw = sum X^T X` on GPU.
/// Uses at most two `[K, K]` FP32 buffers (512 MiB peak for `K=8192`) and escalates damping
/// automatically if Cholesky encounters a non-positive pivot.
pub(crate) fn gptq_prepare_hessian_inverse_chol(
    runtime: &CudaRuntime,
    h_raw: &CudaSlice<f32>,
    k_dim: usize,
    total_tokens: usize,
    base_damp_percent: f32,
) -> Result<PreparedGptqHessian> {
    ensure!(
        k_dim > 0 && total_tokens > 0,
        "GPTQ Hessian requires K>0 and T>0"
    );
    ensure!(
        h_raw.len() == k_dim * k_dim,
        "GPTQ H_raw len {} != {}",
        h_raw.len(),
        k_dim * k_dim
    );

    let kernels = runtime.kernels().gptq_quantize()?;
    let stream = runtime.stream();
    let scale = 2.0f32 / (total_tokens as f32);

    // Extract raw diagonal to compute mean(diag(H)) on host (only K floats!).
    let mut h_diag: CudaSlice<f32> = stream
        .alloc_zeros(k_dim)
        .context("failed to allocate GPTQ h_diag")?;
    unsafe {
        kernels.launch_extract_diag(stream, h_raw, &mut h_diag, k_dim)?;
    }
    let diag_host = stream
        .clone_dtoh(&h_diag)
        .context("failed to download GPTQ Hessian diagonal")?;
    let mean_diag = (diag_host
        .iter()
        .map(|&v| f64::from(v) * f64::from(scale))
        .sum::<f64>()
        / (k_dim as f64))
        .max(1e-8) as f32;

    let mut buf_a: CudaSlice<f32> = stream
        .alloc_zeros(k_dim * k_dim)
        .context("failed to allocate GPTQ matrix buffer A")?;
    let mut buf_b: CudaSlice<f32> = stream
        .alloc_zeros(k_dim * k_dim)
        .context("failed to allocate GPTQ matrix buffer B")?;
    let mut status_dev: CudaSlice<i32> = stream
        .alloc_zeros(1)
        .context("failed to allocate GPTQ status flag")?;

    let damp_schedule = [
        base_damp_percent,
        (base_damp_percent * 5.0).max(0.05),
        (base_damp_percent * 10.0).max(0.10),
        0.25,
    ];

    let mut applied_damp = base_damp_percent;
    let mut succeeded = false;
    for &damp_pct in &damp_schedule {
        let damp_add = (damp_pct * mean_diag).max(1e-6);
        stream
            .memset_zeros(&mut status_dev)
            .context("failed to reset GPTQ status flag")?;
        unsafe {
            kernels.launch_finalize_and_damp(
                stream,
                h_raw,
                &mut buf_a,
                &mut h_diag,
                k_dim,
                scale,
                damp_add,
            )?;
            // 1. Cholesky H = L L^T in buf_a
            kernels.launch_cholesky_in_place(stream, &mut buf_a, k_dim, &mut status_dev)?;
        }
        let st1 = stream.clone_dtoh(&status_dev)?[0];
        if st1 != 0 {
            continue;
        }
        unsafe {
            // 2. Invert L (buf_a) -> L_inv (buf_b)
            kernels.launch_invert_lower_tri(stream, &buf_a, &mut buf_b, k_dim)?;
            // 3. Form H_inv = L_inv^T L_inv into buf_a
            kernels.launch_form_hinv(stream, &buf_b, &mut buf_a, k_dim)?;
            // 4. Cholesky H_inv = L_hinv L_hinv^T in buf_a
            kernels.launch_cholesky_in_place(stream, &mut buf_a, k_dim, &mut status_dev)?;
        }
        let st2 = stream.clone_dtoh(&status_dev)?[0];
        if st2 != 0 {
            continue;
        }
        unsafe {
            // 5. Transpose lower L_hinv (buf_a) -> upper U (buf_b)
            kernels.launch_transpose_lower_to_upper(stream, &buf_a, &mut buf_b, k_dim)?;
        }
        applied_damp = damp_pct;
        succeeded = true;
        break;
    }

    ensure!(
        succeeded,
        "GPTQ Cholesky failed to produce a positive-definite factorization even at damp=0.25 (K={k_dim})"
    );
    drop(buf_a);
    runtime.synchronize()?;

    Ok(PreparedGptqHessian {
        u_hinv: buf_b,
        h_diag,
        k_dim,
        applied_damp_percent: applied_damp,
    })
}

/// Runs exact 128-column blockwise GPTQ with Hessian-diagonal-weighted MSE clipping on GPU,
/// returning `(packed, scale_zeros)` directly in the runtime `W4AsymLinearWeight` layout.
pub(crate) fn gptq_quantize_weight_w4_asym(
    runtime: &CudaRuntime,
    weight: &Tensor<bf16>,
    hessian: &PreparedGptqHessian,
    group_size: usize,
    clip_steps: usize,
) -> Result<(Tensor<u32>, Tensor<u32>)> {
    let dims = weight.dims();
    ensure!(dims.len() == 2, "GPTQ weight must be 2D, got {dims:?}");
    let n = dims[0];
    let k = dims[1];
    ensure!(
        k == hessian.k_dim,
        "GPTQ weight K={k} does not match Hessian K={}",
        hessian.k_dim
    );
    ensure!(
        matches!(group_size, 32 | 64 | 128) && k.is_multiple_of(128),
        "GPTQ W4 requires group_size in {{32,64,128}} and K multiple of 128, got g={group_size} K={k}"
    );

    let stream = runtime.stream();
    let kernels = runtime.kernels().gptq_quantize()?;
    let mut w_f32: CudaSlice<f32> = stream
        .alloc_zeros(n * k)
        .context("failed to allocate GPTQ FP32 working weight")?;
    let mut err_block: CudaSlice<f32> = stream
        .alloc_zeros(n * 128)
        .context("failed to allocate GPTQ error block")?;
    let mut packed = runtime.zeros::<u32>(Shape::new([n, k / 8]))?;
    let mut scale_zeros = runtime.zeros::<u32>(Shape::new([n, k / group_size]))?;

    unsafe {
        kernels.launch_bf16_to_f32(stream, weight.storage(), &mut w_f32, n * k)?;
        kernels.launch_quantize_gptq_w4_asym(
            stream,
            &mut w_f32,
            &hessian.u_hinv,
            &hessian.h_diag,
            &mut err_block,
            packed.storage_mut(),
            scale_zeros.storage_mut(),
            n,
            k,
            group_size,
            clip_steps,
        )?;
    }
    runtime.synchronize()?;
    Ok((packed, scale_zeros))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m59_gptq_diagonal_hessian_and_two_blocks() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let k = 256;
        let x = runtime.upload(
            &(0..k * k)
                .map(|i| bf16::from_f32(if i / k == i % k { 1.0 } else { 0.0 }))
                .collect::<Vec<_>>(),
            Shape::new([k, k]),
        )?;
        let mut raw = runtime.stream().alloc_zeros(k * k)?;
        gptq_accumulate_hessian(&runtime, &x, &mut raw)?;
        let prep = gptq_prepare_hessian_inverse_chol(&runtime, &raw, k, k, 0.05)?;
        let u = runtime.stream().clone_dtoh(&prep.u_hinv)?;
        for (i, v) in u.iter().enumerate() {
            let expected = if i / k == i % k {
                (k as f32 / 2.1).sqrt()
            } else {
                0.0
            };
            assert!((v - expected).abs() < 1e-4, "{i}: {v} vs {expected}");
        }
        let n = 35;
        let weights = (0..n * k)
            .map(|i| bf16::from_f32(((i * 7) % 16) as f32 - 7.0))
            .collect::<Vec<_>>();
        let w = runtime.upload(&weights, Shape::new([n, k]))?;
        for g in [32, 64] {
            let (p, s) = gptq_quantize_weight_w4_asym(&runtime, &w, &prep, g, 16)?;
            let output = crate::ops::linear_w4_asym(&runtime, &x, &p, &s, n, k, g)?;
            for (i, v) in runtime.download(&output)?.iter().enumerate() {
                assert_eq!(*v, weights[(i % n) * k + i / n]);
            }
        }
        Ok(())
    }
}
