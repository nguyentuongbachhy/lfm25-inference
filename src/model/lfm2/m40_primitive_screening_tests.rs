#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use std::{
    env,
    ffi::c_void,
    fs,
    mem::size_of,
    path::{Path, PathBuf},
};

use anyhow::{Result, ensure};
use cudarc::cublaslt::{result as blaslt_res, sys as blaslt_sys};
use half::bf16;
use serde::Serialize;

use crate::{
    cuda::{CudaRuntime, Fp8LinearConfig, Fp8ScaleMode},
    ops,
    precision::ScalarScale,
    tensor::{Shape, Tensor},
};

use super::*;

fn model_dir() -> PathBuf {
    env::var_os("LFM25_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/LFM2.5-1.2B-Instruct"))
}

fn out_path() -> PathBuf {
    env::var_os("LFM25_M40_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("docs/campaign_vi/m40_primitive_screening.json"))
}

fn time_cuda_us<F>(runtime: &CudaRuntime, warmup: usize, iters: usize, mut f: F) -> Result<f64>
where
    F: FnMut(usize) -> Result<()>,
{
    for i in 0..warmup {
        f(i)?;
    }
    runtime.synchronize()?;
    let start = runtime.record_timing_event()?;
    for i in 0..iters {
        f(i)?;
    }
    let end = runtime.record_timing_event()?;
    let elapsed_ms = runtime.elapsed_ms(&start, &end)?;
    Ok((elapsed_ms * 1000.0) / iters as f64)
}

#[derive(Serialize)]
struct NativeFp4ProbeRow {
    name: String,
    a_type: String,
    b_type: String,
    scale_mode: String,
    m: usize,
    n: usize,
    k: usize,
    supported: bool,
    algo_count: i32,
    status: String,
    workspace_bytes: usize,
}

fn probe_cublaslt_combo(
    runtime: &CudaRuntime,
    name: &str,
    a_type: blaslt_sys::cudaDataType_t,
    a_name: &str,
    b_type: blaslt_sys::cudaDataType_t,
    b_name: &str,
    scale_mode: Option<blaslt_sys::cublasLtMatmulMatrixScale_t>,
    scale_name: &str,
    m: usize,
    n: usize,
    k: usize,
) -> NativeFp4ProbeRow {
    let probe = || -> Result<(i32, usize)> {
        let desc = blaslt_res::create_matmul_desc(
            blaslt_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            blaslt_sys::cudaDataType_t::CUDA_R_32F,
        )
        .map_err(|e| anyhow::anyhow!("create_matmul_desc: {e:?}"))?;

        let trans_a = 1_i32;
        let trans_b = 0_i32;
        unsafe {
            blaslt_res::set_matmul_desc_attribute(
                desc,
                blaslt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                &trans_a as *const _ as *const c_void,
                size_of::<i32>(),
            )
            .map_err(|e| anyhow::anyhow!("TRANSA: {e:?}"))?;
            blaslt_res::set_matmul_desc_attribute(
                desc,
                blaslt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
                &trans_b as *const _ as *const c_void,
                size_of::<i32>(),
            )
            .map_err(|e| anyhow::anyhow!("TRANSB: {e:?}"))?;
            if let Some(sm) = scale_mode {
                blaslt_res::set_matmul_desc_attribute(
                    desc,
                    blaslt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                    &sm as *const _ as *const c_void,
                    size_of::<blaslt_sys::cublasLtMatmulMatrixScale_t>(),
                )
                .map_err(|e| anyhow::anyhow!("A_SCALE_MODE: {e:?}"))?;
                blaslt_res::set_matmul_desc_attribute(
                    desc,
                    blaslt_sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                    &sm as *const _ as *const c_void,
                    size_of::<blaslt_sys::cublasLtMatmulMatrixScale_t>(),
                )
                .map_err(|e| anyhow::anyhow!("B_SCALE_MODE: {e:?}"))?;
            }
        }

        let layout_a = blaslt_res::create_matrix_layout(b_type, k as u64, n as u64, k as i64)
            .map_err(|e| anyhow::anyhow!("layout_a: {e:?}"))?;
        let layout_b = blaslt_res::create_matrix_layout(a_type, k as u64, m as u64, k as i64)
            .map_err(|e| anyhow::anyhow!("layout_b: {e:?}"))?;
        let layout_c = blaslt_res::create_matrix_layout(
            blaslt_sys::cudaDataType_t::CUDA_R_16BF,
            n as u64,
            m as u64,
            n as i64,
        )
        .map_err(|e| anyhow::anyhow!("layout_c: {e:?}"))?;
        let layout_d = blaslt_res::create_matrix_layout(
            blaslt_sys::cudaDataType_t::CUDA_R_16BF,
            n as u64,
            m as u64,
            n as i64,
        )
        .map_err(|e| anyhow::anyhow!("layout_d: {e:?}"))?;

        let pref =
            blaslt_res::create_matmul_pref().map_err(|e| anyhow::anyhow!("create_pref: {e:?}"))?;
        let max_ws: usize = 32 * 1024 * 1024;
        unsafe {
            blaslt_res::set_matmul_pref_attribute(
                pref,
                blaslt_sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &max_ws as *const _ as *const c_void,
                size_of::<usize>(),
            )
            .map_err(|e| anyhow::anyhow!("set_pref_ws: {e:?}"))?;
        }

        let handle =
            blaslt_res::create_handle().map_err(|e| anyhow::anyhow!("create_handle: {e:?}"))?;
        let heuristic = unsafe {
            blaslt_res::get_matmul_algo_heuristic(
                handle, desc, layout_a, layout_b, layout_c, layout_d, pref,
            )
        };

        unsafe {
            let _ = blaslt_res::destroy_handle(handle);
            let _ = blaslt_res::destroy_matmul_pref(pref);
            let _ = blaslt_res::destroy_matrix_layout(layout_a);
            let _ = blaslt_res::destroy_matrix_layout(layout_b);
            let _ = blaslt_res::destroy_matrix_layout(layout_c);
            let _ = blaslt_res::destroy_matrix_layout(layout_d);
            let _ = blaslt_res::destroy_matmul_desc(desc);
        }
        let _ = runtime;

        let res = heuristic.map_err(|e| anyhow::anyhow!("heuristic: {e:?}"))?;
        let ok = res.state == blaslt_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS;
        Ok((if ok { 1 } else { 0 }, res.workspaceSize))
    };

    match probe() {
        Ok((count, ws)) => NativeFp4ProbeRow {
            name: name.to_string(),
            a_type: a_name.to_string(),
            b_type: b_name.to_string(),
            scale_mode: scale_name.to_string(),
            m,
            n,
            k,
            supported: count > 0,
            algo_count: count,
            status: if count > 0 {
                "OK".to_string()
            } else {
                "NO_ALGO".to_string()
            },
            workspace_bytes: ws,
        },
        Err(err) => NativeFp4ProbeRow {
            name: name.to_string(),
            a_type: a_name.to_string(),
            b_type: b_name.to_string(),
            scale_mode: scale_name.to_string(),
            m,
            n,
            k,
            supported: false,
            algo_count: 0,
            status: format!("{err}"),
            workspace_bytes: 0,
        },
    }
}

#[derive(Serialize)]
struct ColdDramBenchRow {
    shape: String,
    n: usize,
    k: usize,
    m: usize,
    pool_copies: usize,
    bf16_us: f64,
    bf16_dram_gb_s: f64,
    fp8_us: f64,
    fp8_dram_gb_s: f64,
    w4_sym_g64_us: f64,
    w4_asym_g64_us: f64,
    w4_nf4_g64_us: f64,
    w4_nf4_g32_us: f64,
    w4_asym_g32_us: f64,
    w4_nf4_g64_dram_gb_s: f64,
    w4_nf4_g64_vs_bf16: f64,
    w4_nf4_g64_vs_fp8: f64,
    w4_asym_g64_vs_bf16: f64,
    w4_asym_g64_vs_fp8: f64,
    dequant_plus_bf16_us: Option<f64>,
}

#[derive(Serialize)]
struct LocalQuantErrorRow {
    site: String,
    family: String,
    n: usize,
    k: usize,
    variant: String,
    mse_clip: bool,
    bits_per_param: f64,
    weight_nrmse: f64,
    weight_cosine: f64,
    matvec_nrmse: f64,
    matvec_cosine: f64,
}

#[derive(Serialize)]
struct M40Report {
    native_fp4_probes: Vec<NativeFp4ProbeRow>,
    cold_dram_benchmarks: Vec<ColdDramBenchRow>,
    local_quant_errors: Vec<LocalQuantErrorRow>,
}

fn nrmse_and_cosine(ref_v: &[bf16], test_v: &[bf16]) -> (f64, f64) {
    let mut err2 = 0.0f64;
    let mut ref2 = 0.0f64;
    let mut tst2 = 0.0f64;
    let mut dot = 0.0f64;
    for (&r, &t) in ref_v.iter().zip(test_v.iter()) {
        let rf = f64::from(r.to_f32());
        let tf = f64::from(t.to_f32());
        let d = tf - rf;
        err2 += d * d;
        ref2 += rf * rf;
        tst2 += tf * tf;
        dot += rf * tf;
    }
    let nrmse = if ref2 > 0.0 {
        (err2 / ref2).sqrt()
    } else {
        0.0
    };
    let cos = if ref2 > 0.0 && tst2 > 0.0 {
        dot / (ref2.sqrt() * tst2.sqrt())
    } else {
        1.0
    };
    (nrmse, cos)
}

#[test]
fn m40_int4_kernel_matches_dequant_reference() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    // Use N=96 (non-multiple of 64!) and K=256 (multiple of 128) to test edge-case bounds too!
    let n = 96usize;
    let k = 256usize;
    let mut w_host = vec![bf16::from_f32(0.0); n * k];
    for r in 0..n {
        for c in 0..k {
            let v = match r {
                0 => 0.0f32,
                1 => -0.5f32 - ((c % 17) as f32) * 0.04,
                2 => {
                    if c == 19 {
                        2.75
                    } else {
                        ((c as f32) - 128.0) * 0.002
                    }
                }
                _ => (((r * 31 + c * 17) % 199) as f32 - 99.0) * 0.004,
            };
            w_host[r * k + c] = bf16::from_f32(v);
        }
    }
    let w_gpu = runtime.upload(&w_host, Shape::new([n, k]))?;

    for &group_size in &[32usize, 64, 128] {
        // Symmetric
        let mut p_sym = runtime.alloc_uninit::<u32>(Shape::new([n, k / 8]))?;
        let mut s_sym = runtime.alloc_uninit::<bf16>(Shape::new([n, k / group_size]))?;
        let mut d_sym = runtime.alloc_bf16(Shape::new([n, k]))?;
        // Asymmetric
        let mut p_asym = runtime.alloc_uninit::<u32>(Shape::new([n, k / 8]))?;
        let mut sz_asym = runtime.alloc_uninit::<u32>(Shape::new([n, k / group_size]))?;
        let mut d_asym = runtime.alloc_bf16(Shape::new([n, k]))?;
        // NF4
        let mut p_nf4 = runtime.alloc_uninit::<u32>(Shape::new([n, k / 8]))?;
        let mut s_nf4 = runtime.alloc_uninit::<bf16>(Shape::new([n, k / group_size]))?;
        let mut d_nf4 = runtime.alloc_bf16(Shape::new([n, k]))?;

        unsafe {
            let ik = runtime.kernels().int4_linear();
            ik.launch_quantize_sym(
                runtime.stream(),
                w_gpu.storage(),
                p_sym.storage_mut(),
                s_sym.storage_mut(),
                n,
                k,
                group_size,
                true,
            )?;
            ik.launch_dequant_sym(
                runtime.stream(),
                p_sym.storage(),
                s_sym.storage(),
                d_sym.storage_mut(),
                n,
                k,
                group_size,
            )?;
            ik.launch_quantize_asym(
                runtime.stream(),
                w_gpu.storage(),
                p_asym.storage_mut(),
                sz_asym.storage_mut(),
                n,
                k,
                group_size,
                true,
            )?;
            ik.launch_dequant_asym(
                runtime.stream(),
                p_asym.storage(),
                sz_asym.storage(),
                d_asym.storage_mut(),
                n,
                k,
                group_size,
            )?;
            ik.launch_quantize_nf4(
                runtime.stream(),
                w_gpu.storage(),
                p_nf4.storage_mut(),
                s_nf4.storage_mut(),
                n,
                k,
                group_size,
                true,
            )?;
            ik.launch_dequant_nf4(
                runtime.stream(),
                p_nf4.storage(),
                s_nf4.storage(),
                d_nf4.storage_mut(),
                n,
                k,
                group_size,
            )?;
        }

        // Cover GEMV (M=1..4) AND Tensor Core WMMA (M=5, 7, 8, 16, 20, 32)!
        for &m in &[1usize, 2, 3, 4, 5, 7, 8, 16, 20, 32] {
            let x_host: Vec<bf16> = (0..m * k)
                .map(|i| bf16::from_f32((((i * 29 + 7) % 101) as f32 - 50.0) * 0.02))
                .collect();
            let x_gpu = runtime.upload(&x_host, Shape::new([m, k]))?;

            let mut out = runtime.alloc_bf16(Shape::new([m, n]))?;
            let mut ref_out = runtime.alloc_bf16(Shape::new([m, n]))?;

            // Sym
            unsafe {
                runtime.kernels().int4_linear().launch_linear_sym(
                    runtime.stream(),
                    x_gpu.storage(),
                    p_sym.storage(),
                    s_sym.storage(),
                    out.storage_mut(),
                    m,
                    n,
                    k,
                    group_size,
                )?;
            }
            ops::linear_bf16_into(&runtime, &x_gpu, &d_sym, &mut ref_out)?;
            let (e, c) = nrmse_and_cosine(&runtime.download(&ref_out)?, &runtime.download(&out)?);
            ensure!(
                e < 8e-3 && c > 0.9999,
                "Sym g={group_size} M={m} mismatch: nrmse={e} cos={c}"
            );

            // Asym
            unsafe {
                runtime.kernels().int4_linear().launch_linear_asym(
                    runtime.stream(),
                    x_gpu.storage(),
                    p_asym.storage(),
                    sz_asym.storage(),
                    out.storage_mut(),
                    m,
                    n,
                    k,
                    group_size,
                )?;
            }
            ops::linear_bf16_into(&runtime, &x_gpu, &d_asym, &mut ref_out)?;
            let (e, c) = nrmse_and_cosine(&runtime.download(&ref_out)?, &runtime.download(&out)?);
            ensure!(
                e < 8e-3 && c > 0.9999,
                "Asym g={group_size} M={m} mismatch: nrmse={e} cos={c}"
            );

            // NF4
            unsafe {
                runtime.kernels().int4_linear().launch_linear_nf4(
                    runtime.stream(),
                    x_gpu.storage(),
                    p_nf4.storage(),
                    s_nf4.storage(),
                    out.storage_mut(),
                    m,
                    n,
                    k,
                    group_size,
                )?;
            }
            ops::linear_bf16_into(&runtime, &x_gpu, &d_nf4, &mut ref_out)?;
            let (e, c) = nrmse_and_cosine(&runtime.download(&ref_out)?, &runtime.download(&out)?);
            ensure!(
                e < 8e-3 && c > 0.9999,
                "NF4 g={group_size} M={m} mismatch: nrmse={e} cos={c}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "Campaign VI M40 hardware feasibility (SM120 FP4 probe) and cold-DRAM W4A16/NF4 WMMA screening"]
fn m40_run_primitive_screening() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;

    // 1. M40.2 Native SM120 cuBLASLt FP4 / INT4 capability probe.
    let mut native_fp4_probes = Vec::new();
    for &(m, n, k) in &[
        (1usize, 2048usize, 8192usize),
        (16, 2048, 8192),
        (128, 2048, 8192),
    ] {
        native_fp4_probes.push(probe_cublaslt_combo(
            &runtime,
            "nvfp4_w4a4_vec16_ue4m3",
            blaslt_sys::cudaDataType_t::CUDA_R_4F_E2M1,
            "CUDA_R_4F_E2M1",
            blaslt_sys::cudaDataType_t::CUDA_R_4F_E2M1,
            "CUDA_R_4F_E2M1",
            Some(blaslt_sys::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3),
            "VEC16_UE4M3",
            m,
            n,
            k,
        ));
        native_fp4_probes.push(probe_cublaslt_combo(
            &runtime,
            "mxfp4_w4a4_vec32_ue8m0",
            blaslt_sys::cudaDataType_t::CUDA_R_4F_E2M1,
            "CUDA_R_4F_E2M1",
            blaslt_sys::cudaDataType_t::CUDA_R_4F_E2M1,
            "CUDA_R_4F_E2M1",
            Some(blaslt_sys::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0),
            "VEC32_UE8M0",
            m,
            n,
            k,
        ));
        native_fp4_probes.push(probe_cublaslt_combo(
            &runtime,
            "w4a8_fp4_x_fp8",
            blaslt_sys::cudaDataType_t::CUDA_R_8F_E4M3,
            "CUDA_R_8F_E4M3",
            blaslt_sys::cudaDataType_t::CUDA_R_4F_E2M1,
            "CUDA_R_4F_E2M1",
            None,
            "NONE",
            m,
            n,
            k,
        ));
        native_fp4_probes.push(probe_cublaslt_combo(
            &runtime,
            "w4a16_fp4_x_bf16",
            blaslt_sys::cudaDataType_t::CUDA_R_16BF,
            "CUDA_R_16BF",
            blaslt_sys::cudaDataType_t::CUDA_R_4F_E2M1,
            "CUDA_R_4F_E2M1",
            None,
            "NONE",
            m,
            n,
            k,
        ));
        native_fp4_probes.push(probe_cublaslt_combo(
            &runtime,
            "w4a16_int4_x_bf16",
            blaslt_sys::cudaDataType_t::CUDA_R_16BF,
            "CUDA_R_16BF",
            blaslt_sys::cudaDataType_t::CUDA_R_4I,
            "CUDA_R_4I",
            None,
            "NONE",
            m,
            n,
            k,
        ));
    }

    // 2. M40.3 L2-flushed cold-DRAM benchmarks across all 6 distinct LFM2.5 linear shapes.
    let shapes = [
        (16384usize, 2048usize),
        (2048, 8192),
        (6144, 2048),
        (2048, 2048),
        (512, 2048),
        (65536, 2048),
    ];
    let dummy_scale = ScalarScale {
        clip_amax: 1.0,
        quantize_multiplier: 448.0,
        dequantize_multiplier: 1.0 / 448.0,
    };

    let mut cold_dram_benchmarks = Vec::new();
    for &(n, k) in &shapes {
        let w4_bytes = n * (k / 2);
        let target_pool_bytes: usize = 96 * 1024 * 1024;
        let copies_w4 = target_pool_bytes.div_ceil(w4_bytes).clamp(2, 24);
        let copies_fp8 = target_pool_bytes.div_ceil(n * k).clamp(2, 16);
        let copies_bf16 = target_pool_bytes.div_ceil(n * k * 2).clamp(2, 10);

        let w_init_h: Vec<bf16> = (0..n * k)
            .map(|i| bf16::from_f32((((i * 13 + 5) % 97) as f32 - 48.0) * 0.005))
            .collect();
        let w_base = runtime.upload(&w_init_h, Shape::new([n, k]))?;
        drop(w_init_h);

        let mut bf16_pool = Vec::with_capacity(copies_bf16);
        for _ in 0..copies_bf16 {
            let mut dst = runtime.alloc_bf16(Shape::new([n, k]))?;
            runtime
                .stream()
                .memcpy_dtod(w_base.storage(), dst.storage_mut())?;
            bf16_pool.push(dst);
        }
        let mut fp8_pool = Vec::with_capacity(copies_fp8);
        for _ in 0..copies_fp8 {
            fp8_pool.push(ops::quantize_weight_e4m3(&runtime, &w_base, dummy_scale)?);
        }

        let build_sym = |g: usize| -> Result<Vec<(Tensor<u32>, Tensor<bf16>)>> {
            let mut pool = Vec::with_capacity(copies_w4);
            for _ in 0..copies_w4 {
                let mut p = runtime.alloc_uninit::<u32>(Shape::new([n, k / 8]))?;
                let mut s = runtime.alloc_uninit::<bf16>(Shape::new([n, k / g]))?;
                unsafe {
                    runtime.kernels().int4_linear().launch_quantize_sym(
                        runtime.stream(),
                        w_base.storage(),
                        p.storage_mut(),
                        s.storage_mut(),
                        n,
                        k,
                        g,
                        false,
                    )?;
                }
                pool.push((p, s));
            }
            Ok(pool)
        };
        let build_asym = |g: usize| -> Result<Vec<(Tensor<u32>, Tensor<u32>)>> {
            let mut pool = Vec::with_capacity(copies_w4);
            for _ in 0..copies_w4 {
                let mut p = runtime.alloc_uninit::<u32>(Shape::new([n, k / 8]))?;
                let mut sz = runtime.alloc_uninit::<u32>(Shape::new([n, k / g]))?;
                unsafe {
                    runtime.kernels().int4_linear().launch_quantize_asym(
                        runtime.stream(),
                        w_base.storage(),
                        p.storage_mut(),
                        sz.storage_mut(),
                        n,
                        k,
                        g,
                        false,
                    )?;
                }
                pool.push((p, sz));
            }
            Ok(pool)
        };
        let build_nf4 = |g: usize| -> Result<Vec<(Tensor<u32>, Tensor<bf16>)>> {
            let mut pool = Vec::with_capacity(copies_w4);
            for _ in 0..copies_w4 {
                let mut p = runtime.alloc_uninit::<u32>(Shape::new([n, k / 8]))?;
                let mut s = runtime.alloc_uninit::<bf16>(Shape::new([n, k / g]))?;
                unsafe {
                    runtime.kernels().int4_linear().launch_quantize_nf4(
                        runtime.stream(),
                        w_base.storage(),
                        p.storage_mut(),
                        s.storage_mut(),
                        n,
                        k,
                        g,
                        false,
                    )?;
                }
                pool.push((p, s));
            }
            Ok(pool)
        };

        let sym64_pool = build_sym(64)?;
        let asym64_pool = build_asym(64)?;
        let asym32_pool = build_asym(32)?;
        let nf4_64_pool = build_nf4(64)?;
        let nf4_32_pool = build_nf4(32)?;
        let mut dequant_scratch = runtime.alloc_bf16(Shape::new([n, k]))?;
        runtime.synchronize()?;

        for &m in &[1usize, 2, 4, 8, 16, 32, 64] {
            let x_h: Vec<bf16> = (0..m * k)
                .map(|i| bf16::from_f32(((i % 67) as f32 - 33.0) * 0.01))
                .collect();
            let x = runtime.upload(&x_h, Shape::new([m, k]))?;
            let mut x_fp8 = runtime.alloc_fp8(Shape::new([m, k]))?;
            let mut out = runtime.alloc_bf16(Shape::new([m, n]))?;
            let _ = Fp8LinearConfig {
                m,
                n,
                k,
                scale_mode: Fp8ScaleMode::Tensorwide,
                output_scale: 1.0,
            };

            let iters = 64usize;
            let bf16_us = time_cuda_us(&runtime, 16, iters, |i| {
                ops::linear_bf16_into(&runtime, &x, &bf16_pool[i % bf16_pool.len()], &mut out)
            })?;
            let fp8_us = time_cuda_us(&runtime, 16, iters, |i| {
                ops::linear_fp8_e4m3_into(
                    &runtime,
                    &x,
                    &fp8_pool[i % fp8_pool.len()],
                    dummy_scale,
                    dummy_scale,
                    &mut x_fp8,
                    &mut out,
                )
            })?;
            let w4_sym_g64_us = time_cuda_us(&runtime, 16, iters, |i| {
                let (p, s) = &sym64_pool[i % sym64_pool.len()];
                unsafe {
                    runtime.kernels().int4_linear().launch_linear_sym(
                        runtime.stream(),
                        x.storage(),
                        p.storage(),
                        s.storage(),
                        out.storage_mut(),
                        m,
                        n,
                        k,
                        64,
                    )
                }
            })?;
            let w4_asym_g64_us = time_cuda_us(&runtime, 16, iters, |i| {
                let (p, sz) = &asym64_pool[i % asym64_pool.len()];
                unsafe {
                    runtime.kernels().int4_linear().launch_linear_asym(
                        runtime.stream(),
                        x.storage(),
                        p.storage(),
                        sz.storage(),
                        out.storage_mut(),
                        m,
                        n,
                        k,
                        64,
                    )
                }
            })?;
            let w4_asym_g32_us = time_cuda_us(&runtime, 16, iters, |i| {
                let (p, sz) = &asym32_pool[i % asym32_pool.len()];
                unsafe {
                    runtime.kernels().int4_linear().launch_linear_asym(
                        runtime.stream(),
                        x.storage(),
                        p.storage(),
                        sz.storage(),
                        out.storage_mut(),
                        m,
                        n,
                        k,
                        32,
                    )
                }
            })?;
            let w4_nf4_g64_us = time_cuda_us(&runtime, 16, iters, |i| {
                let (p, s) = &nf4_64_pool[i % nf4_64_pool.len()];
                unsafe {
                    runtime.kernels().int4_linear().launch_linear_nf4(
                        runtime.stream(),
                        x.storage(),
                        p.storage(),
                        s.storage(),
                        out.storage_mut(),
                        m,
                        n,
                        k,
                        64,
                    )
                }
            })?;
            let w4_nf4_g32_us = time_cuda_us(&runtime, 16, iters, |i| {
                let (p, s) = &nf4_32_pool[i % nf4_32_pool.len()];
                unsafe {
                    runtime.kernels().int4_linear().launch_linear_nf4(
                        runtime.stream(),
                        x.storage(),
                        p.storage(),
                        s.storage(),
                        out.storage_mut(),
                        m,
                        n,
                        k,
                        32,
                    )
                }
            })?;
            let dequant_plus_bf16_us = if m >= 32 {
                Some(time_cuda_us(&runtime, 8, 32, |i| {
                    let (p, s) = &nf4_64_pool[i % nf4_64_pool.len()];
                    unsafe {
                        runtime.kernels().int4_linear().launch_dequant_nf4(
                            runtime.stream(),
                            p.storage(),
                            s.storage(),
                            dequant_scratch.storage_mut(),
                            n,
                            k,
                            64,
                        )?;
                    }
                    ops::linear_bf16_into(&runtime, &x, &dequant_scratch, &mut out)
                })?)
            } else {
                None
            };

            let bf16_bytes = (n * k * 2 + m * (k + n) * 2) as f64;
            let fp8_bytes = (n * k + m * (k + n * 2)) as f64;
            let nf4_64_bytes = (n * k / 2 + (n * k / 64) * 2 + m * (k + n) * 2) as f64;

            cold_dram_benchmarks.push(ColdDramBenchRow {
                shape: format!("{n}x{k}"),
                n,
                k,
                m,
                pool_copies: copies_w4,
                bf16_us,
                bf16_dram_gb_s: bf16_bytes / (bf16_us * 1e3),
                fp8_us,
                fp8_dram_gb_s: fp8_bytes / (fp8_us * 1e3),
                w4_sym_g64_us,
                w4_asym_g64_us,
                w4_nf4_g64_us,
                w4_nf4_g32_us,
                w4_asym_g32_us,
                w4_nf4_g64_dram_gb_s: nf4_64_bytes / (w4_nf4_g64_us * 1e3),
                w4_nf4_g64_vs_bf16: bf16_us / w4_nf4_g64_us,
                w4_nf4_g64_vs_fp8: fp8_us / w4_nf4_g64_us,
                w4_asym_g64_vs_bf16: bf16_us / w4_asym_g64_us,
                w4_asym_g64_vs_fp8: fp8_us / w4_asym_g64_us,
                dequant_plus_bf16_us,
            });
        }
    }

    // 3. Real LFM2.5 checkpoint local quantization error: Sym vs Asym vs NF4, with & without MSE clip!
    let model = Lfm2Model::load(&runtime, &model_dir())?;
    let rep_sites: Vec<(String, String, &Tensor<bf16>)> = vec![
        (
            "layers.0.conv.input".into(),
            "conv.input".into(),
            match &model.weights.layers[0].operator {
                OperatorWeights::Conv(c) => c.input.bf16_ref()?,
                _ => unreachable!(),
            },
        ),
        (
            "layers.0.conv.output".into(),
            "conv.output".into(),
            match &model.weights.layers[0].operator {
                OperatorWeights::Conv(c) => c.output.bf16_ref()?,
                _ => unreachable!(),
            },
        ),
        (
            "layers.2.attention.query".into(),
            "attention.query".into(),
            match &model.weights.layers[2].operator {
                OperatorWeights::Attention(a) => a.query.bf16_ref()?,
                _ => unreachable!(),
            },
        ),
        (
            "layers.2.attention.output".into(),
            "attention.output".into(),
            match &model.weights.layers[2].operator {
                OperatorWeights::Attention(a) => a.output.bf16_ref()?,
                _ => unreachable!(),
            },
        ),
        (
            "layers.8.mlp.gate_up".into(),
            "mlp.gate_up".into(),
            model.weights.layers[8].feed_forward.gate_up.bf16_ref()?,
        ),
        (
            "layers.8.mlp.down".into(),
            "mlp.down".into(),
            model.weights.layers[8].feed_forward.down.bf16_ref()?,
        ),
        ("lm_head".into(), "lm_head".into(), &model.weights.embedding),
    ];

    let mut local_quant_errors = Vec::new();
    for (site, family, w) in rep_sites {
        let n = w.dims()[0];
        let k = w.dims()[1];
        let w_ref_h = runtime.download(w)?;
        let x_h: Vec<bf16> = (0..4 * k)
            .map(|i| {
                let base = (((i * 37 + 11) % 251) as f32 - 125.0) / 125.0;
                bf16::from_f32(if i % 64 == 7 { base * 4.5 } else { base * 0.6 })
            })
            .collect();
        let x = runtime.upload(&x_h, Shape::new([4, k]))?;
        let mut y_ref = runtime.alloc_bf16(Shape::new([4, n]))?;
        ops::linear_bf16_into(&runtime, &x, w, &mut y_ref)?;
        let y_ref_h = runtime.download(&y_ref)?;

        let mut y_out = runtime.alloc_bf16(Shape::new([4, n]))?;
        let mut w_deq = runtime.alloc_bf16(Shape::new([n, k]))?;

        for &g in &[32usize, 64] {
            for &mse_clip in &[false, true] {
                let mut p = runtime.alloc_uninit::<u32>(Shape::new([n, k / 8]))?;
                let mut s = runtime.alloc_uninit::<bf16>(Shape::new([n, k / g]))?;
                let mut sz = runtime.alloc_uninit::<u32>(Shape::new([n, k / g]))?;

                // Asym
                unsafe {
                    let ik = runtime.kernels().int4_linear();
                    ik.launch_quantize_asym(
                        runtime.stream(),
                        w.storage(),
                        p.storage_mut(),
                        sz.storage_mut(),
                        n,
                        k,
                        g,
                        mse_clip,
                    )?;
                    ik.launch_dequant_asym(
                        runtime.stream(),
                        p.storage(),
                        sz.storage(),
                        w_deq.storage_mut(),
                        n,
                        k,
                        g,
                    )?;
                    ik.launch_linear_asym(
                        runtime.stream(),
                        x.storage(),
                        p.storage(),
                        sz.storage(),
                        y_out.storage_mut(),
                        4,
                        n,
                        k,
                        g,
                    )?;
                }
                let (wn, wc) = nrmse_and_cosine(&w_ref_h, &runtime.download(&w_deq)?);
                let (yn, yc) = nrmse_and_cosine(&y_ref_h, &runtime.download(&y_out)?);
                local_quant_errors.push(LocalQuantErrorRow {
                    site: site.clone(),
                    family: family.clone(),
                    n,
                    k,
                    variant: format!("w4_asym_g{g}"),
                    mse_clip,
                    bits_per_param: 4.0 + 32.0 / g as f64,
                    weight_nrmse: wn,
                    weight_cosine: wc,
                    matvec_nrmse: yn,
                    matvec_cosine: yc,
                });

                // NF4
                unsafe {
                    let ik = runtime.kernels().int4_linear();
                    ik.launch_quantize_nf4(
                        runtime.stream(),
                        w.storage(),
                        p.storage_mut(),
                        s.storage_mut(),
                        n,
                        k,
                        g,
                        mse_clip,
                    )?;
                    ik.launch_dequant_nf4(
                        runtime.stream(),
                        p.storage(),
                        s.storage(),
                        w_deq.storage_mut(),
                        n,
                        k,
                        g,
                    )?;
                    ik.launch_linear_nf4(
                        runtime.stream(),
                        x.storage(),
                        p.storage(),
                        s.storage(),
                        y_out.storage_mut(),
                        4,
                        n,
                        k,
                        g,
                    )?;
                }
                let (wn, wc) = nrmse_and_cosine(&w_ref_h, &runtime.download(&w_deq)?);
                let (yn, yc) = nrmse_and_cosine(&y_ref_h, &runtime.download(&y_out)?);
                local_quant_errors.push(LocalQuantErrorRow {
                    site: site.clone(),
                    family: family.clone(),
                    n,
                    k,
                    variant: format!("w4_nf4_g{g}"),
                    mse_clip,
                    bits_per_param: 4.0 + 16.0 / g as f64,
                    weight_nrmse: wn,
                    weight_cosine: wc,
                    matvec_nrmse: yn,
                    matvec_cosine: yc,
                });
            }
        }
    }

    let report = M40Report {
        native_fp4_probes,
        cold_dram_benchmarks,
        local_quant_errors,
    };
    let out = out_path();
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out, serde_json::to_string_pretty(&report)?)?;

    println!("=== M40.3 Cold-DRAM GEMV (M<=4) + Tensor Core WMMA (M>=8) vs BF16/FP8 ===");
    for r in &report.cold_dram_benchmarks {
        if matches!(r.m, 1 | 4 | 8 | 16 | 32 | 64) {
            println!(
                "  {:11} M={:2} BF16={:6.1}us FP8={:5.1}us nf4_g64={:5.1}us ({:.2}x/BF16 {:.2}x/FP8, {:5.1}GB/s) asym64={:5.1}us nf4_g32={:5.1}us",
                r.shape,
                r.m,
                r.bf16_us,
                r.fp8_us,
                r.w4_nf4_g64_us,
                r.w4_nf4_g64_vs_bf16,
                r.w4_nf4_g64_vs_fp8,
                r.w4_nf4_g64_dram_gb_s,
                r.w4_asym_g64_us,
                r.w4_nf4_g32_us
            );
        }
    }
    println!(
        "=== M40.3 Real Weight Local Quant Error (layers.8.mlp.gate_up, layers.8.mlp.down, lm_head) ==="
    );
    for e in &report.local_quant_errors {
        if e.site == "layers.8.mlp.gate_up" || e.site == "layers.8.mlp.down" || e.site == "lm_head"
        {
            println!(
                "  {:22} {:11} mse={:<5} bpp={:.2} w_nrmse={:.4} mv_nrmse={:.4} mv_cos={:.5}",
                e.site,
                e.variant,
                e.mse_clip,
                e.bits_per_param,
                e.weight_nrmse,
                e.matvec_nrmse,
                e.matvec_cosine
            );
        }
    }
    println!("M40 JSON written to {}", Path::new(&out).display());
    Ok(())
}

/// Compare the actual fused dispatch with dequantization + cuBLASLt. The
/// allocator, quantizer, transfers and correctness checks are outside timing.
#[test]
#[ignore = "M59 rotating weight pools, 216 production shapes, GPU required"]
fn m59_rotating_linear_matrix() -> Result<()> {
    let rt = CudaRuntime::new(0)?;
    ensure!(rt.compute_capability()? == (12, 0), "SM120 matrix only");
    let mut rows = Vec::new();
    for (n, k) in [
        (16384usize, 2048usize),
        (2048, 8192),
        (6144, 2048),
        (2048, 2048),
        (512, 2048),
        (65536, 2048),
    ] {
        let w = rt.upload(
            &(0..n * k)
                .map(|i| {
                    bf16::from_f32(
                        ((i.wrapping_mul(2654435761) >> 10) % 211) as f32 * 0.0009 - 0.09,
                    )
                })
                .collect::<Vec<_>>(),
            Shape::new([n, k]),
        )?;
        for g in [32, 64] {
            let copies = (96usize << 20).div_ceil(n * k / 2).max(2);
            let pool = (0..copies)
                .map(|_| ops::quantize_weight_w4_asym(&rt, &w, g, true))
                .collect::<Result<Vec<_>>>()?;
            let mut scratch = rt.alloc_bf16(Shape::new([n, k]))?;
            for m in [
                1usize, 2, 3, 4, 8, 16, 24, 31, 32, 33, 36, 48, 64, 96, 128, 256, 512, 576,
            ] {
                let x = rt.upload(
                    &(0..m * k)
                        .map(|i| bf16::from_f32(((i * 31) % 257) as f32 / 128.0 - 1.0))
                        .collect::<Vec<_>>(),
                    Shape::new([m, k]),
                )?;
                let mut y = rt.alloc_bf16(Shape::new([m, n]))?;
                let mut samples = [Vec::new(), Vec::new()];
                let mut check = Vec::new();
                for arm in [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0] {
                    let iters = copies.max(8);
                    let us = time_cuda_us(&rt, copies, iters, |i| {
                        let (p, s) = &pool[i % copies];
                        if arm == 0 {
                            ops::linear_w4_asym_into(&rt, &x, p, s, n, k, g, &mut y)
                        } else {
                            ops::linear_w4_asym_dequant_bf16_into(
                                &rt,
                                &x,
                                p,
                                s,
                                n,
                                k,
                                g,
                                &mut scratch,
                                &mut y,
                            )
                        }
                    })?;
                    if samples[arm].is_empty() {
                        let v = rt.download(&y)?;
                        ensure!(v.iter().all(|z| z.is_finite()), "non-finite output");
                        check.push(v);
                    }
                    samples[arm].push(us);
                }
                let (err, cos) = nrmse_and_cosine(&check[1], &check[0]);
                ensure!(
                    err < 0.025 && cos > 0.9995,
                    "M={m} N={n} K={k} G={g}: {err}, {cos}"
                );
                rows.push(serde_json::json!({"m":m,"n":n,"k":k,"g":g,"copies":copies,
                    "flops":2*m*n*k,"logical_bytes":n*k/2+4*n*k/g+2*m*(k+n),
                    "fused_us":samples[0],"fallback_us":samples[1],"nrmse":err,"cosine":cos}));
            }
            eprintln!("M59 N={n} K={k} g={g} {} rows", rows.len());
            fs::write(
                "docs/campaign_vii/verification/linear.json",
                serde_json::to_vec(&rows)?,
            )?;
        }
    }
    Ok(())
}
