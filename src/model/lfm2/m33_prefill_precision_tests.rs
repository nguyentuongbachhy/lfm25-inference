#![allow(clippy::type_complexity)]

use std::{collections::HashMap, env, fs, path::PathBuf};

use anyhow::Result;
use half::bf16;
use serde::Serialize;

use crate::{
    cache::KvPageSize,
    cuda::{CudaRuntime, Fp8LinearConfig, Fp8ScaleMode},
    model::{CalibrationCollector, CalibrationPhase, Fp8PrecisionPolicy},
    ops,
    precision::{
        ActivationQuantization, ExecutionPhase, Fp8ExecutionDomain, Fp8PolicyProvenance,
        Fp8SitePolicy, ScaleStrategy, tensorwide_e4m3_scale_candidates,
    },
    tensor::Shape,
    tokenizer::Lfm2Tokenizer,
};

use super::*;

fn model_dir() -> PathBuf {
    env::var_os("LFM25_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/LFM2.5-1.2B-Instruct"))
}

fn decode_policy_path() -> PathBuf {
    env::var_os("LFM25_FP8_POLICY")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("docs/benchmarks/fp8/selected-policy.json"))
}

fn out_dir() -> PathBuf {
    PathBuf::from("docs/campaign_v")
}

#[derive(Debug, Serialize)]
struct Mxfp8ShapeResult {
    shape: String,
    m: usize,
    n: usize,
    k: usize,
    bf16_us: f64,
    static_fp8_quant_us: f64,
    static_fp8_gemm_us: f64,
    static_fp8_total_us: f64,
    static_fp8_speedup: f64,
    dynamic_fp8_quant_us: f64,
    dynamic_fp8_gemm_us: f64,
    dynamic_fp8_total_us: f64,
    dynamic_fp8_speedup: f64,
    mxfp8_supported: bool,
    mxfp8_error: Option<String>,
    mxfp8_candidates: usize,
    mxfp8_quant_us: f64,
    mxfp8_gemm_us: f64,
    mxfp8_total_us: f64,
    mxfp8_speedup: f64,
    mxfp8_tflops: f64,
}

#[derive(Debug, Serialize)]
struct LocalErrorRow {
    site: String,
    m: usize,
    n: usize,
    k: usize,
    static_nrmse: f64,
    static_cosine: f64,
    dynamic_nrmse: f64,
    dynamic_cosine: f64,
    mxfp8_nrmse: Option<f64>,
    mxfp8_cosine: Option<f64>,
    mxfp8_non_finite: usize,
}

#[derive(Debug, Serialize)]
struct CandidateQualitySummary {
    name: String,
    enabled_sites: usize,
    activation_mode: String,
    extra_weight_mib: f64,
    heldout_tokens: usize,
    bf16_nll: f64,
    cand_nll: f64,
    ppl_delta_pct: f64,
    logit_nrmse: f64,
    logit_cosine: f64,
    mean_kl_nats: f64,
    top1_agree_pct: f64,
    top5_agree_pct: f64,
    non_finite_count: usize,
    needle_2048_match: bool,
    needle_4096_match: bool,
    ar_32tok_agree_pct: f64,
    prefill_ms_128: f64,
    prefill_ms_256: f64,
    prefill_ms_512: f64,
    prefill_ms_1024: f64,
    prefill_ms_1825: f64,
    prefill_ms_2048: f64,
    speedup_512: f64,
    speedup_1024: f64,
    speedup_2048: f64,
    passes_strict_gate: bool,
}

fn error_metrics(ref_vals: &[bf16], cand_vals: &[bf16]) -> (f64, f64, usize) {
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    let mut sq_cand = 0.0f64;
    let mut dot = 0.0f64;
    let mut non_finite = 0usize;
    for (&r, &c) in ref_vals.iter().zip(cand_vals.iter()) {
        let rf = f64::from(r.to_f32());
        let cf = f64::from(c.to_f32());
        if !cf.is_finite() {
            non_finite += 1;
            continue;
        }
        let d = cf - rf;
        sq_err += d * d;
        sq_ref += rf * rf;
        sq_cand += cf * cf;
        dot += rf * cf;
    }
    let nrmse = if sq_ref > 0.0 {
        (sq_err / sq_ref).sqrt()
    } else {
        0.0
    };
    let cosine = if sq_ref > 0.0 && sq_cand > 0.0 {
        dot / (sq_ref.sqrt() * sq_cand.sqrt())
    } else {
        0.0
    };
    (nrmse, cosine, non_finite)
}

fn log_softmax_and_topk(logits: &[bf16]) -> (Vec<f64>, usize, [usize; 5], usize) {
    let mut non_finite = 0usize;
    let mut max_v = f64::NEG_INFINITY;
    for &v in logits {
        let f = f64::from(v.to_f32());
        if !f.is_finite() {
            non_finite += 1;
        } else if f > max_v {
            max_v = f;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        let f = f64::from(v.to_f32());
        if f.is_finite() {
            sum_exp += (f - max_v).exp();
        }
    }
    let lse = max_v + sum_exp.ln();
    let log_probs: Vec<f64> = logits
        .iter()
        .map(|&v| {
            let f = f64::from(v.to_f32());
            if f.is_finite() { f - lse } else { -100.0 }
        })
        .collect();
    let mut top5 = [(usize::MAX, f64::NEG_INFINITY); 5];
    for (i, &lp) in log_probs.iter().enumerate() {
        if lp > top5[4].1 {
            top5[4] = (i, lp);
            top5.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
    }
    (
        log_probs,
        top5[0].0,
        [top5[0].0, top5[1].0, top5[2].0, top5[3].0, top5[4].0],
        non_finite,
    )
}

// Calibration prompts (completely disjoint from held-out evaluation prompts)
const CALIBRATION_PROMPTS: &[&str] = &[
    "Explain the architecture of a modern NVMe SSD controller, including FTL wear leveling, DRAM mapping tables, garbage collection, write amplification, and PCIe Gen5 lane utilization in detail.",
    "Write a Rust implementation of an intrusive doubly linked LRU cache with O(1) eviction, generation-tagged arena indices, and strict memory bounds without unsafe raw pointers.",
    "Derive the Euler-Lagrange equations for a double pendulum in generalized coordinates, then linearize the system around the stable downward equilibrium to obtain the normal mode frequencies.",
    "In database query optimizers, compare System R dynamic programming join enumeration against Cascades top-down memoized search with branch-and-bound cost pruning and physical property enforcers.",
    "Analyze the monetary transmission mechanism when a central bank shifts from scarce reserves to an ample reserves floor system using interest on reserve balances and overnight reverse repos.",
    "Describe the biochemical steps of the citric acid cycle, highlighting rate-limiting allosteric enzymes, NADH and FADH2 stoichiometry, and anaplerotic replenishment pathways.",
    "Compare TCP BBR congestion control against CUBIC under high bandwidth-delay product links with shallow router buffers, stochastic packet loss, and competing flows.",
    "Explain how transformer key-value paging reduces internal fragmentation compared to contiguous static slabs, and discuss radix-tree prefix sharing across concurrent requests.",
];

// Independent held-out validation prompts (diverse domains + multilingual)
const HELDOUT_PROMPTS: &[(&str, &str)] = &[
    (
        "code_rust_cuda",
        "Implement a warp-level parallel prefix scan in CUDA C++ using __shfl_up_sync for 32 threads, then extend it to a block-wide exclusive scan with shared memory bank-conflict avoidance and explain every synchronization barrier.",
    ),
    (
        "math_linear_algebra",
        "Prove that every real symmetric positive-definite matrix A admits a unique Cholesky factorization A = L L^T where L is lower triangular with strictly positive diagonal entries, and bound the condition number of L in terms of cond(A).",
    ),
    (
        "json_api_spec",
        "Design a strict JSON schema for a distributed job scheduler telemetry payload containing fields job_id, tenant_namespace, queue_delay_ms, gpu_memory_mib, preemption_count, status enum, and nested retry_policy with exponential backoff parameters.",
    ),
    (
        "systems_prose",
        "When designing low-latency GPU inference runtimes for edge laptops with 8 GiB VRAM, thermal power limits often cap sustained Tensor Core clocks below desktop boost frequencies. Consequently, roofline crossover points shift toward lower arithmetic intensities, making memory-traffic elimination and cache-resident workspaces disproportionately valuable.",
    ),
    (
        "multilingual_vi",
        "Hãy giải thích chi tiết cách hoạt động của cơ chế chú ý nhóm (Grouped-Query Attention) trong các mô hình ngôn ngữ lớn hiện đại, so sánh lượng băng thông bộ nhớ tiêu thụ với Multi-Head Attention và Multi-Query Attention khi xử lý ngữ cảnh dài.",
    ),
    (
        "multilingual_fr",
        "Expliquez les principes fondamentaux de la quantification en virgule flottante 8 bits (FP8 E4M3) pour l'inférence des réseaux de neurones profonds, en précisant les compromis entre plage dynamique, précision de mantisse et facteurs d'échelle par bloc.",
    ),
    (
        "multilingual_de",
        "Erläutern Sie die Funktionsweise von Seiten-Tabellen und virtueller Speicherverwaltung in modernen Betriebssystemen, einschließlich TLB-Fehlzugriffen, mehrstufigen Seitentabellen und Huge-Pages für datenintensive Anwendungen.",
    ),
    (
        "multilingual_ja",
        "大規模言語モデルの推論最適化において、プレフィル段階とデコード段階の計算特性の違いを説明し、バッチサイズとコンテキスト長がメモリ帯域と演算効率に与える影響を述べてください。",
    ),
];

fn build_needle_prompt(target_words: usize, needle_code: &str) -> String {
    let filler = "The telemetry subsystem records periodic snapshots of cluster temperature, fan duty cycle, voltage rails, and scheduler queue depth without altering active request state. ";
    let filler_words = filler.split_whitespace().count();
    let half_reps = (target_words / 2) / filler_words;
    let mut s = String::with_capacity(target_words * 7);
    s.push_str("Read the following technical log carefully and answer the final question.\n\n");
    for _ in 0..half_reps {
        s.push_str(filler);
    }
    s.push_str(&format!(
        "\nIMPORTANT VERIFICATION RECORD: The secret calibration passkey is {needle_code}.\n"
    ));
    for _ in 0..half_reps {
        s.push_str(filler);
    }
    s.push_str("\nQuestion: What is the exact secret calibration passkey mentioned in the log? Answer with the passkey only:\nPasskey:");
    s
}

fn measure_contiguous_ms(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    cache: &mut BatchModelCache,
    bos: u32,
    len: usize,
) -> Result<f64> {
    let toks: Vec<u32> = (0..len)
        .map(|i| {
            if i == 0 {
                bos
            } else {
                100 + ((i * 17 + 7) % 5000) as u32
            }
        })
        .collect();
    let pos: Vec<u32> = (0..len as u32).collect();
    let slots = vec![0u32; len];
    let offsets = [0u32, len as u32];
    let seg_slots = [0u32];
    let out_rows = [(len - 1) as u32];
    let input = || RaggedBatchInput {
        token_ids: &toks,
        positions: &pos,
        request_slots: &slots,
        segment_offsets: &offsets,
        segment_slots: &seg_slots,
        output_rows: &out_rows,
        execution_phase: ExecutionPhase::PurePrefill,
    };

    let reps = if len >= 1825 { 2 } else { 3 };
    let mut sum = 0.0;
    for iter in 0..(reps + 1) {
        let _ = cache.release(runtime, 0);
        cache.reserve(0, len + 16)?;
        runtime.synchronize()?;
        let s = runtime.record_timing_event()?;
        let _ = model.forward_ragged_batch(runtime, cache, input())?;
        let e = runtime.record_timing_event()?;
        let ms = runtime.elapsed_ms(&s, &e)?;
        if iter > 0 {
            sum += ms;
        }
    }
    let _ = cache.release(runtime, 0);
    Ok(sum / reps as f64)
}

#[test]
#[ignore]
fn m33_prefill_precision_and_mxfp8_study() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let mut model = Lfm2Model::load(&runtime, &model_dir())?;
    let bos = model.config().bos_token_id;
    let decode_policy: Fp8PrecisionPolicy =
        serde_json::from_slice(&fs::read(decode_policy_path())?)?;
    model.install_fp8_policy_with_provenance_gate(&runtime, &decode_policy, true)?;
    model.prepare_batched_fp8(&runtime, 64)?;
    let base_weight_bytes = model.resident_weight_bytes();

    // =========================================================================
    // PART A: M33.2 MXFP8 Feasibility & Isolated Prototype vs BF16 & Tensorwide
    // =========================================================================
    let mut mxfp8_results = Vec::new();
    let test_shapes: &[(&str, usize, usize)] = &[
        ("mlp_gate_up", 16384, 2048),
        ("mlp_down", 2048, 8192),
        ("conv_in", 6144, 2048),
        ("proj_2048x2048", 2048, 2048),
        ("attn_kv", 512, 2048),
    ];
    let test_ms = [32usize, 128, 256, 289, 512, 1024, 1825, 2048];
    let mut amax_scratch = runtime.alloc_u32(Shape::new([1]))?;
    let mut dyn_scale = runtime.alloc_uninit::<f32>(Shape::new([1]))?;

    for &(shape_name, n, k) in test_shapes {
        let w_bf16 = runtime.zeros::<bf16>(Shape::new([n, k]))?;
        let w_fp8 = runtime.zeros::<u8>(Shape::new([n, k]))?;
        let w_mx_scale_len = crate::cuda::mxfp8_scale_storage_len(n, k)?;
        let mut w_mx_scales = runtime.zeros::<u8>(Shape::new([w_mx_scale_len]))?;
        let mut w_mx_data = runtime.zeros::<u8>(Shape::new([n, k]))?;
        unsafe {
            runtime.kernels().fp8_quantize().launch_bf16_mxfp8_vec32(
                runtime.stream(),
                w_bf16.storage(),
                w_mx_data.storage_mut(),
                w_mx_scales.storage_mut(),
                n,
                k,
            )?;
        }
        runtime.synchronize()?;

        for &m in &test_ms {
            let x_bf16 = runtime.zeros::<bf16>(Shape::new([m, k]))?;
            let mut x_fp8 = runtime.zeros::<u8>(Shape::new([m, k]))?;
            let mut out_bf16 = runtime.zeros::<bf16>(Shape::new([m, n]))?;
            let x_mx_scale_len = crate::cuda::mxfp8_scale_storage_len(m, k)?;
            let mut x_mx_scales = runtime.zeros::<u8>(Shape::new([x_mx_scale_len]))?;
            let iters = if m >= 1024 { 8 } else { 20 };

            // 1. BF16
            runtime.blaslt().prepare_linear_bf16(m, n, k)?;
            for _ in 0..3 {
                unsafe {
                    runtime.blaslt().linear_bf16(
                        x_bf16.storage(),
                        w_bf16.storage(),
                        out_bf16.storage_mut(),
                        m,
                        n,
                        k,
                    )?;
                }
            }
            runtime.synchronize()?;
            let s = runtime.record_timing_event()?;
            for _ in 0..iters {
                unsafe {
                    runtime.blaslt().linear_bf16(
                        x_bf16.storage(),
                        w_bf16.storage(),
                        out_bf16.storage_mut(),
                        m,
                        n,
                        k,
                    )?;
                }
            }
            let e = runtime.record_timing_event()?;
            let bf16_us = runtime.elapsed_ms(&s, &e)? * 1000.0 / iters as f64;

            // 2. Static Tensorwide FP8 (vectorized uint4 quant + GEMM)
            runtime
                .blaslt()
                .prepare_linear_fp8(m, n, k, Fp8ScaleMode::Tensorwide)?;
            for _ in 0..3 {
                unsafe {
                    runtime.kernels().fp8_quantize().launch_bf16_e4m3(
                        runtime.stream(),
                        x_bf16.storage(),
                        x_fp8.storage_mut(),
                        m * k,
                        1.0,
                    )?;
                }
            }
            runtime.synchronize()?;
            let s = runtime.record_timing_event()?;
            for _ in 0..iters {
                unsafe {
                    runtime.kernels().fp8_quantize().launch_bf16_e4m3(
                        runtime.stream(),
                        x_bf16.storage(),
                        x_fp8.storage_mut(),
                        m * k,
                        1.0,
                    )?;
                }
            }
            let e = runtime.record_timing_event()?;
            let static_q_us = runtime.elapsed_ms(&s, &e)? * 1000.0 / iters as f64;

            let fp8_cfg = Fp8LinearConfig {
                m,
                n,
                k,
                scale_mode: Fp8ScaleMode::Tensorwide,
                output_scale: 1.0,
            };
            for _ in 0..3 {
                unsafe {
                    runtime.blaslt().linear_fp8_scaled(
                        x_fp8.storage(),
                        w_fp8.storage(),
                        out_bf16.storage_mut(),
                        fp8_cfg,
                    )?;
                }
            }
            runtime.synchronize()?;
            let s = runtime.record_timing_event()?;
            for _ in 0..iters {
                unsafe {
                    runtime.blaslt().linear_fp8_scaled(
                        x_fp8.storage(),
                        w_fp8.storage(),
                        out_bf16.storage_mut(),
                        fp8_cfg,
                    )?;
                }
            }
            let e = runtime.record_timing_event()?;
            let static_gemm_us = runtime.elapsed_ms(&s, &e)? * 1000.0 / iters as f64;

            // 3. Dynamic Tensorwide FP8 (amax + quant + device-scale GEMM)
            for _ in 0..3 {
                unsafe {
                    runtime.kernels().fp8_quantize().launch_bf16_e4m3_dynamic(
                        runtime.stream(),
                        x_bf16.storage(),
                        x_fp8.storage_mut(),
                        amax_scratch.storage_mut(),
                        dyn_scale.storage_mut(),
                        m * k,
                    )?;
                }
            }
            runtime.synchronize()?;
            let s = runtime.record_timing_event()?;
            for _ in 0..iters {
                unsafe {
                    runtime.kernels().fp8_quantize().launch_bf16_e4m3_dynamic(
                        runtime.stream(),
                        x_bf16.storage(),
                        x_fp8.storage_mut(),
                        amax_scratch.storage_mut(),
                        dyn_scale.storage_mut(),
                        m * k,
                    )?;
                }
            }
            let e = runtime.record_timing_event()?;
            let dyn_q_us = runtime.elapsed_ms(&s, &e)? * 1000.0 / iters as f64;

            for _ in 0..3 {
                unsafe {
                    runtime.blaslt().linear_fp8_dynamic_a_scale(
                        x_fp8.storage(),
                        dyn_scale.storage(),
                        w_fp8.storage(),
                        1.0,
                        out_bf16.storage_mut(),
                        m,
                        n,
                        k,
                    )?;
                }
            }
            runtime.synchronize()?;
            let s = runtime.record_timing_event()?;
            for _ in 0..iters {
                unsafe {
                    runtime.blaslt().linear_fp8_dynamic_a_scale(
                        x_fp8.storage(),
                        dyn_scale.storage(),
                        w_fp8.storage(),
                        1.0,
                        out_bf16.storage_mut(),
                        m,
                        n,
                        k,
                    )?;
                }
            }
            let e = runtime.record_timing_event()?;
            let dyn_gemm_us = runtime.elapsed_ms(&s, &e)? * 1000.0 / iters as f64;

            // 4. MXFP8 Block32 (VEC32_UE8M0)
            let mx_probe = unsafe {
                runtime.blaslt().linear_mxfp8_block32(
                    x_fp8.storage(),
                    x_mx_scales.storage(),
                    w_mx_data.storage(),
                    w_mx_scales.storage(),
                    out_bf16.storage_mut(),
                    m,
                    n,
                    k,
                    true,
                )
            };
            let (mx_ok, mx_err, mx_cands, mx_q_us, mx_gemm_us) = match mx_probe {
                Ok(cands) => {
                    for _ in 0..3 {
                        unsafe {
                            runtime.kernels().fp8_quantize().launch_bf16_mxfp8_vec32(
                                runtime.stream(),
                                x_bf16.storage(),
                                x_fp8.storage_mut(),
                                x_mx_scales.storage_mut(),
                                m,
                                k,
                            )?;
                        }
                    }
                    runtime.synchronize()?;
                    let s = runtime.record_timing_event()?;
                    for _ in 0..iters {
                        unsafe {
                            runtime.kernels().fp8_quantize().launch_bf16_mxfp8_vec32(
                                runtime.stream(),
                                x_bf16.storage(),
                                x_fp8.storage_mut(),
                                x_mx_scales.storage_mut(),
                                m,
                                k,
                            )?;
                        }
                    }
                    let e = runtime.record_timing_event()?;
                    let q_us = runtime.elapsed_ms(&s, &e)? * 1000.0 / iters as f64;

                    for _ in 0..3 {
                        unsafe {
                            let _ = runtime.blaslt().linear_mxfp8_block32(
                                x_fp8.storage(),
                                x_mx_scales.storage(),
                                w_mx_data.storage(),
                                w_mx_scales.storage(),
                                out_bf16.storage_mut(),
                                m,
                                n,
                                k,
                                false,
                            )?;
                        }
                    }
                    runtime.synchronize()?;
                    let s = runtime.record_timing_event()?;
                    for _ in 0..iters {
                        unsafe {
                            let _ = runtime.blaslt().linear_mxfp8_block32(
                                x_fp8.storage(),
                                x_mx_scales.storage(),
                                w_mx_data.storage(),
                                w_mx_scales.storage(),
                                out_bf16.storage_mut(),
                                m,
                                n,
                                k,
                                false,
                            )?;
                        }
                    }
                    let e = runtime.record_timing_event()?;
                    let g_us = runtime.elapsed_ms(&s, &e)? * 1000.0 / iters as f64;
                    (true, None, cands, q_us, g_us)
                }
                Err(err) => (false, Some(format!("{err:#}")), 0, 0.0, 0.0),
            };

            let static_tot = static_q_us + static_gemm_us;
            let dyn_tot = dyn_q_us + dyn_gemm_us;
            let mx_tot = mx_q_us + mx_gemm_us;
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            let row = Mxfp8ShapeResult {
                shape: shape_name.to_string(),
                m,
                n,
                k,
                bf16_us,
                static_fp8_quant_us: static_q_us,
                static_fp8_gemm_us: static_gemm_us,
                static_fp8_total_us: static_tot,
                static_fp8_speedup: bf16_us / static_tot,
                dynamic_fp8_quant_us: dyn_q_us,
                dynamic_fp8_gemm_us: dyn_gemm_us,
                dynamic_fp8_total_us: dyn_tot,
                dynamic_fp8_speedup: bf16_us / dyn_tot,
                mxfp8_supported: mx_ok,
                mxfp8_error: mx_err,
                mxfp8_candidates: mx_cands,
                mxfp8_quant_us: mx_q_us,
                mxfp8_gemm_us: mx_gemm_us,
                mxfp8_total_us: mx_tot,
                mxfp8_speedup: if mx_ok && mx_tot > 0.0 {
                    bf16_us / mx_tot
                } else {
                    0.0
                },
                mxfp8_tflops: if mx_ok && mx_tot > 0.0 {
                    flops / (mx_tot * 1e6)
                } else {
                    0.0
                },
            };
            if matches!(m, 128 | 289 | 512 | 1024 | 1825 | 2048) {
                println!(
                    "[M33.2] {:14} M={:4} BF16={:6.1}us | StFP8={:6.1}us({:.2}x) | DynFP8={:6.1}us(q={:4.1},{:.2}x) | MXFP8={} {:6.1}us(q={:4.1},g={:6.1},{:.2}x,{:.1}TF,c={})",
                    row.shape,
                    row.m,
                    row.bf16_us,
                    row.static_fp8_total_us,
                    row.static_fp8_speedup,
                    row.dynamic_fp8_total_us,
                    row.dynamic_fp8_quant_us,
                    row.dynamic_fp8_speedup,
                    if row.mxfp8_supported { "OK" } else { "NO" },
                    row.mxfp8_total_us,
                    row.mxfp8_quant_us,
                    row.mxfp8_gemm_us,
                    row.mxfp8_speedup,
                    row.mxfp8_tflops,
                    row.mxfp8_candidates,
                );
            }
            mxfp8_results.push(row);
        }
    }

    // Real-weight local numerical accuracy check (M=512, real LFM2.5 weights + synthetic realistic activations with outliers)
    let mut local_errors = Vec::new();
    {
        let m = 512usize;
        let site_weights: Vec<(&str, &Tensor<bf16>)> = vec![
            (
                "layers.0.mlp.gate_up",
                model.weights.layers[0].feed_forward.gate_up.bf16_ref()?,
            ),
            (
                "layers.0.mlp.down",
                model.weights.layers[0].feed_forward.down.bf16_ref()?,
            ),
            (
                "layers.8.mlp.gate_up",
                model.weights.layers[8].feed_forward.gate_up.bf16_ref()?,
            ),
            (
                "layers.15.mlp.down",
                model.weights.layers[15].feed_forward.down.bf16_ref()?,
            ),
        ];
        for (site_name, w) in site_weights {
            let n = w.dims()[0];
            let k = w.dims()[1];
            // Realistic activation distribution with occasional channel outliers (5x)
            let x_host: Vec<bf16> = (0..(m * k))
                .map(|i| {
                    let c = i % k;
                    let t = i / k;
                    let base = (((t * 131 + c * 17) % 1000) as f32 / 500.0) - 1.0;
                    let mult = if c == 7 || c == 513 { 6.0 } else { 0.45 };
                    bf16::from_f32(base * mult)
                })
                .collect();
            let x_bf16 = runtime.upload(&x_host, Shape::new([m, k]))?;
            let ref_out = ops::linear_bf16(&runtime, &x_bf16, w)?;
            let ref_host = crate::cuda::testing::readback(&runtime, &ref_out)?;

            // Weight amax
            let w_host = crate::cuda::testing::readback(&runtime, w)?;
            let w_amax = w_host
                .iter()
                .map(|v| v.to_f32().abs())
                .fold(0.0f32, f32::max);
            let x_amax = x_host
                .iter()
                .map(|v| v.to_f32().abs())
                .fold(0.0f32, f32::max);
            let w_scale = tensorwide_e4m3_scale_candidates(w_amax, w_amax, w_amax, w_amax).max;
            let x_scale = tensorwide_e4m3_scale_candidates(x_amax, x_amax, x_amax, x_amax).max;
            let w_fp8 = ops::quantize_weight_e4m3(&runtime, w, w_scale)?;

            let st_out = ops::linear_fp8_e4m3(&runtime, &x_bf16, &w_fp8, x_scale, w_scale)?;
            let st_host = crate::cuda::testing::readback(&runtime, &st_out)?;
            let (st_nrmse, st_cos, _) = error_metrics(&ref_host, &st_host);

            let dyn_out = ops::linear_fp8_e4m3_dynamic(&runtime, &x_bf16, &w_fp8, w_scale)?;
            let dyn_host = crate::cuda::testing::readback(&runtime, &dyn_out)?;
            let (dyn_nrmse, dyn_cos, _) = error_metrics(&ref_host, &dyn_host);

            // MXFP8
            let w_mx_slen = crate::cuda::mxfp8_scale_storage_len(n, k)?;
            let x_mx_slen = crate::cuda::mxfp8_scale_storage_len(m, k)?;
            let mut w_mx = runtime.zeros::<u8>(Shape::new([n, k]))?;
            let mut w_mx_sc = runtime.zeros::<u8>(Shape::new([w_mx_slen]))?;
            let mut x_mx = runtime.zeros::<u8>(Shape::new([m, k]))?;
            let mut x_mx_sc = runtime.zeros::<u8>(Shape::new([x_mx_slen]))?;
            let mut mx_out = runtime.zeros::<bf16>(Shape::new([m, n]))?;
            unsafe {
                runtime.kernels().fp8_quantize().launch_bf16_mxfp8_vec32(
                    runtime.stream(),
                    w.storage(),
                    w_mx.storage_mut(),
                    w_mx_sc.storage_mut(),
                    n,
                    k,
                )?;
                runtime.kernels().fp8_quantize().launch_bf16_mxfp8_vec32(
                    runtime.stream(),
                    x_bf16.storage(),
                    x_mx.storage_mut(),
                    x_mx_sc.storage_mut(),
                    m,
                    k,
                )?;
            }
            let mx_res = unsafe {
                runtime.blaslt().linear_mxfp8_block32(
                    x_mx.storage(),
                    x_mx_sc.storage(),
                    w_mx.storage(),
                    w_mx_sc.storage(),
                    mx_out.storage_mut(),
                    m,
                    n,
                    k,
                    false,
                )
            };
            let (mx_nrmse, mx_cos, mx_nf) = match mx_res {
                Ok(_) => {
                    let mx_host = crate::cuda::testing::readback(&runtime, &mx_out)?;
                    let (nr, co, nf) = error_metrics(&ref_host, &mx_host);
                    (Some(nr), Some(co), nf)
                }
                Err(_) => (None, None, 0),
            };
            println!(
                "[M33.2 LOCAL ACC] {:22} Static(nrmse={:.4},cos={:.5}) Dyn(nrmse={:.4},cos={:.5}) MXFP8(nrmse={:?},cos={:?},nf={})",
                site_name, st_nrmse, st_cos, dyn_nrmse, dyn_cos, mx_nrmse, mx_cos, mx_nf
            );
            local_errors.push(LocalErrorRow {
                site: site_name.to_string(),
                m,
                n,
                k,
                static_nrmse: st_nrmse,
                static_cosine: st_cos,
                dynamic_nrmse: dyn_nrmse,
                dynamic_cosine: dyn_cos,
                mxfp8_nrmse: mx_nrmse,
                mxfp8_cosine: mx_cos,
                mxfp8_non_finite: mx_nf,
            });
        }
    }

    // =========================================================================
    // PART B: M33.1 Prefill-Specific Activation Calibration (Disjoint Corpus)
    // =========================================================================
    model.set_decode_fp8_enabled(false)?;
    let mut cal_collector = CalibrationCollector::new(64);
    cal_collector.set_activation_phase(CalibrationPhase::Prefill)?;
    model.collect_calibration_weights(&runtime, &mut cal_collector)?;
    for prompt in CALIBRATION_PROMPTS {
        let mut ids = tokenizer.encode_text(prompt)?;
        if ids.first().copied() != Some(bos) {
            ids.insert(0, bos);
        }
        // Repeat prompt to exercise 128-384 token prefill distributions
        let base = ids.clone();
        while ids.len() < 192 {
            ids.extend_from_slice(&base[1..]);
        }
        ids.truncate(256);
        let mut seq_cache = model.new_cache(&runtime, ids.len() + 16, KvPageSize::P16)?;
        let _ =
            model.forward_logits_calibrated(&runtime, &mut seq_cache, &ids, &mut cal_collector)?;
    }
    let valid_sites_all = model.config().valid_fp8_site_names();
    let mut act_amax_by_site: HashMap<String, f32> = HashMap::new();
    let mut wt_amax_by_site: HashMap<String, f32> = HashMap::new();
    for site in &valid_sites_all {
        if let Some(cands) =
            cal_collector.scale_candidates(CalibrationPhase::Prefill, &format!("{site}.input"))
        {
            act_amax_by_site.insert(site.clone(), cands.max.clip_amax);
        }
        if let Some(cands) =
            cal_collector.scale_candidates(CalibrationPhase::Weight, &format!("{site}.weight"))
        {
            wt_amax_by_site.insert(site.clone(), cands.max.clip_amax);
        }
    }
    // Print sample prefill vs decode activation amax comparison
    let decode_sites: HashMap<&str, &Fp8SitePolicy> = decode_policy
        .sites
        .iter()
        .map(|s| (s.site.as_str(), s))
        .collect();
    for sample_site in [
        "layers.0.mlp.gate_up",
        "layers.0.mlp.down",
        "layers.8.mlp.gate_up",
        "layers.15.mlp.down",
    ] {
        let pref_a = act_amax_by_site.get(sample_site).copied().unwrap_or(0.0);
        let dec_a = decode_sites
            .get(sample_site)
            .map(|s| s.activation_scale.clip_amax)
            .unwrap_or(0.0);
        println!(
            "[M33.1 CAL DIFF] {:22} prefill_act_amax={:.4} vs decode_act_amax={:.4} (ratio={:.2}x)",
            sample_site,
            pref_a,
            dec_a,
            if dec_a > 0.0 { pref_a / dec_a } else { 0.0 }
        );
    }

    // Build prefill Fp8PrecisionPolicy helper (capturing immutable metadata so model can be mutated)
    let model_sha_clone = model.model_sha256.clone();
    let cfg_sha_clone = model.config().config_sha256.clone();
    let tok_sha_clone = model.tokenizer_sha256.clone();
    let make_prefill_policy = |name: &str,
                               act_mode: ActivationQuantization,
                               include_fn: fn(&str) -> bool|
     -> Fp8PrecisionPolicy {
        let sites = valid_sites_all
            .iter()
            .cloned()
            .map(|site| {
                let enabled = include_fn(&site);
                let a_amax = act_amax_by_site
                    .get(&site)
                    .copied()
                    .unwrap_or(1.0)
                    .max(1e-4);
                // Reuse exact decode weight scale when present so Arc<Tensor<u8>> weight sharing triggers!
                let w_scale = decode_sites
                    .get(site.as_str())
                    .map(|s| s.weight_scale)
                    .unwrap_or_else(|| {
                        let w_amax = wt_amax_by_site.get(&site).copied().unwrap_or(1.0).max(1e-4);
                        tensorwide_e4m3_scale_candidates(w_amax, w_amax, w_amax, w_amax).max
                    });
                let a_scale = tensorwide_e4m3_scale_candidates(a_amax, a_amax, a_amax, a_amax).max;
                Fp8SitePolicy {
                    site,
                    enabled,
                    activation_strategy: ScaleStrategy::Amax,
                    weight_strategy: ScaleStrategy::Amax,
                    activation_scale: a_scale,
                    weight_scale: w_scale,
                    local_nrmse: 0.0,
                    local_cosine: 1.0,
                    expected_decode_saving_us: 0.0,
                }
            })
            .collect();
        Fp8PrecisionPolicy {
            schema_version: 2,
            name: name.to_string(),
            source: "m33_prefill_calibrated".to_string(),
            decode_only: false,
            execution_domain: Some(Fp8ExecutionDomain::PrefillAndMixed),
            activation_quantization: act_mode,
            provenance: Some(Fp8PolicyProvenance {
                model_sha256: Some(model_sha_clone.clone()),
                config_sha256: Some(cfg_sha_clone.clone()),
                tokenizer_sha256: tok_sha_clone.clone(),
                gpu_compute_capability: Some("12.0".to_string()),
                cuda_version: Some("12.8".to_string()),
                ..Default::default()
            }),
            sites,
        }
    };

    // =========================================================================
    // PART C: M33.3 Held-Out Numerical Quality Gate + E2E Prefill Latency
    // =========================================================================
    // Tokenize held-out prompts (padded to >=128 tokens by natural context so prefill FP8 activates!)
    let mut heldout_seqs: Vec<(String, Vec<u32>)> = Vec::new();
    for &(dom, text) in HELDOUT_PROMPTS {
        let mut ids = tokenizer.encode_text(text)?;
        if ids.first().copied() != Some(bos) {
            ids.insert(0, bos);
        }
        // Build a ~160-token sequence (natural text + continuation question) so M >= 128
        let follow = tokenizer.encode_text(
            " Provide a structured, mathematically precise summary covering assumptions, complexity bounds, and practical failure modes.",
        )?;
        ids.extend_from_slice(&follow);
        while ids.len() < 144 {
            ids.extend_from_slice(&follow);
        }
        ids.truncate(160);
        heldout_seqs.push((dom.to_string(), ids));
    }

    let needle_2048_text = build_needle_prompt(1500, "ALPHA-7492-OMEGA");
    let mut needle_2048_ids = tokenizer.encode_text(&needle_2048_text)?;
    if needle_2048_ids.first().copied() != Some(bos) {
        needle_2048_ids.insert(0, bos);
    }
    let needle_4096_text = build_needle_prompt(3000, "SIGMA-3819-DELTA");
    let mut needle_4096_ids = tokenizer.encode_text(&needle_4096_text)?;
    if needle_4096_ids.first().copied() != Some(bos) {
        needle_4096_ids.insert(0, bos);
    }
    println!(
        "[M33.3] Held-out: {} domains, needle_2048={} tok, needle_4096={} tok",
        heldout_seqs.len(),
        needle_2048_ids.len(),
        needle_4096_ids.len()
    );

    // Helper: run teacher-forced prefill + 16-tok decode-step evaluation + needle + 32-tok AR
    // IMPORTANT: Keep subsequent decode STRICTLY BF16 for EVERY candidate so zero error is concealed!
    model.set_decode_fp8_enabled(false)?;

    let run_eval_pass = |model: &Lfm2Model| -> Result<(
        Vec<(Vec<bf16>, Vec<f64>, usize, [usize; 5], usize, u32)>,
        String,
        String,
        Vec<Vec<u32>>,
    )> {
        let mut eval_rows = Vec::new();
        // Teacher-forced: prefill prefix[0..N-16], then BF16 decode 16 positions (testing prefill KV/conv state propagation!)
        // PLUS evaluate the prefill's own final-position logits!
        for (_dom, ids) in &heldout_seqs {
            let split = ids.len() - 16;
            let mut c = model.new_cache(&runtime, ids.len() + 48, KvPageSize::P16)?;
            let prefill_logits = model.forward_logits(&runtime, &mut c, &ids[..split])?;
            let host = crate::cuda::testing::readback(&runtime, &prefill_logits)?;
            let (lp, t1, t5, nf) = log_softmax_and_topk(&host);
            eval_rows.push((host, lp, t1, t5, nf, ids[split]));
            for pos in split..(ids.len() - 1) {
                let dec_logits = model.forward_logits(&runtime, &mut c, &[ids[pos]])?;
                let host = crate::cuda::testing::readback(&runtime, &dec_logits)?;
                let (lp, t1, t5, nf) = log_softmax_and_topk(&host);
                eval_rows.push((host, lp, t1, t5, nf, ids[pos + 1]));
            }
        }

        // Needle retrieval (prefill whole needle prompt, then 16 greedy BF16 decode tokens)
        let eval_needle = |ids: &[u32]| -> Result<String> {
            let mut c = model.new_cache(&runtime, ids.len() + 32, KvPageSize::P16)?;
            let mut logits = model.forward_logits(&runtime, &mut c, ids)?;
            let mut generated = Vec::new();
            for _ in 0..16 {
                let host = crate::cuda::testing::readback(&runtime, &logits)?;
                let next = host
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                generated.push(next);
                logits = model.forward_logits(&runtime, &mut c, &[next])?;
            }
            tokenizer.decode(&generated)
        };
        let n2048 = eval_needle(&needle_2048_ids)?;
        let n4096 = eval_needle(&needle_4096_ids)?;

        // 32-token greedy AR rollout on 4 diverse prompts (code, math, Vietnamese, Japanese)
        let mut ar_seqs = Vec::new();
        for idx in [0usize, 1, 4, 7] {
            let ids = &heldout_seqs[idx].1;
            let mut c = model.new_cache(&runtime, ids.len() + 48, KvPageSize::P16)?;
            let mut logits = model.forward_logits(&runtime, &mut c, ids)?;
            let mut generated = Vec::with_capacity(32);
            for _ in 0..32 {
                let host = crate::cuda::testing::readback(&runtime, &logits)?;
                let next = host
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                generated.push(next);
                logits = model.forward_logits(&runtime, &mut c, &[next])?;
            }
            ar_seqs.push(generated);
        }
        Ok((eval_rows, n2048, n4096, ar_seqs))
    };

    // Baseline BF16 reference
    let (ref_rows, ref_n2048, ref_n4096, ref_ar) = run_eval_pass(&model)?;
    let ref_nll: f64 = ref_rows
        .iter()
        .map(|(_, lp, _, _, _, tgt)| -lp[*tgt as usize])
        .sum::<f64>()
        / ref_rows.len() as f64;
    println!(
        "[M33.3 BF16 REF] rows={} nll={:.4} ppl={:.3} needle2048={:?} needle4096={:?}",
        ref_rows.len(),
        ref_nll,
        ref_nll.exp(),
        ref_n2048.trim(),
        ref_n4096.trim()
    );

    let mut bench_cache = model.new_batch_cache(&runtime, 4, 2048, 256, KvPageSize::P16)?;
    let bf16_128 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 128)?;
    let bf16_256 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 256)?;
    let bf16_512 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 512)?;
    let bf16_1024 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 1024)?;
    let bf16_1825 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 1825)?;
    let bf16_2048 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 2048)?;
    println!(
        "[M33.3 BF16 LAT] 128={:.2}ms 256={:.2}ms 512={:.2}ms 1024={:.2}ms 1825={:.2}ms 2048={:.2}ms",
        bf16_128, bf16_256, bf16_512, bf16_1024, bf16_1825, bf16_2048
    );

    // Evaluate candidates
    let is_mlp: fn(&str) -> bool = |s| s.contains(".mlp.");
    let is_mlp_convin: fn(&str) -> bool = |s| s.contains(".mlp.") || s.ends_with(".conv.input");
    let is_mlp_conv: fn(&str) -> bool = |s| s.contains(".mlp.") || s.contains(".conv.");
    let is_all_linear: fn(&str) -> bool = |s| s != "lm_head";

    let candidate_specs: Vec<(&str, ActivationQuantization, fn(&str) -> bool)> = vec![
        (
            "static_mlp_32",
            ActivationQuantization::StaticTensorwideE4M3,
            is_mlp,
        ),
        (
            "static_mlp_convin_42",
            ActivationQuantization::StaticTensorwideE4M3,
            is_mlp_convin,
        ),
        (
            "static_mlp_conv_52",
            ActivationQuantization::StaticTensorwideE4M3,
            is_mlp_conv,
        ),
        (
            "static_all_linear_76",
            ActivationQuantization::StaticTensorwideE4M3,
            is_all_linear,
        ),
        (
            "dynamic_mlp_32",
            ActivationQuantization::DynamicTensorwideE4M3,
            is_mlp,
        ),
        (
            "dynamic_mlp_convin_42",
            ActivationQuantization::DynamicTensorwideE4M3,
            is_mlp_convin,
        ),
        (
            "dynamic_mlp_conv_52",
            ActivationQuantization::DynamicTensorwideE4M3,
            is_mlp_conv,
        ),
        (
            "dynamic_all_linear_76",
            ActivationQuantization::DynamicTensorwideE4M3,
            is_all_linear,
        ),
    ];

    let mut summaries = Vec::new();
    let mut best_passing_policy: Option<(f64, Fp8PrecisionPolicy)> = None;

    for (name, act_mode, pred) in candidate_specs {
        let pol = make_prefill_policy(name, act_mode, pred);
        let enabled = model.install_prefill_fp8_policy(&runtime, &pol, true, 128, true)?;
        let extra_mib = model
            .resident_weight_bytes()
            .saturating_sub(base_weight_bytes) as f64
            / (1024.0 * 1024.0);

        let (cand_rows, cand_n2048, cand_n4096, cand_ar) = run_eval_pass(&model)?;
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        let mut sq_cand = 0.0f64;
        let mut dot = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut top1_ok = 0usize;
        let mut top5_ok = 0usize;
        let mut nf_tot = 0usize;
        let mut cand_nll_sum = 0.0f64;

        for ((r_h, r_lp, r_t1, r_t5, _, tgt), (c_h, c_lp, c_t1, _, c_nf, _)) in
            ref_rows.iter().zip(cand_rows.iter())
        {
            nf_tot += *c_nf;
            cand_nll_sum += -c_lp[*tgt as usize];
            if r_t1 == c_t1 {
                top1_ok += 1;
            }
            if r_t5.contains(c_t1) {
                top5_ok += 1;
            }
            for (&rv, &cv) in r_h.iter().zip(c_h.iter()) {
                let rf = f64::from(rv.to_f32());
                let cf = f64::from(cv.to_f32());
                if cf.is_finite() {
                    let d = cf - rf;
                    sq_err += d * d;
                    sq_ref += rf * rf;
                    sq_cand += cf * cf;
                    dot += rf * cf;
                }
            }
            let mut kl = 0.0f64;
            for (&rlp, &clp) in r_lp.iter().zip(c_lp.iter()) {
                let p = rlp.exp();
                if p > 1e-12 {
                    kl += p * (rlp - clp);
                }
            }
            kl_sum += kl.max(0.0);
        }
        let n_rows = ref_rows.len() as f64;
        let cand_nll = cand_nll_sum / n_rows;
        let ppl_delta_pct = ((cand_nll.exp() / ref_nll.exp()) - 1.0) * 100.0;
        let logit_nrmse = (sq_err / sq_ref).sqrt();
        let logit_cosine = dot / (sq_ref.sqrt() * sq_cand.sqrt());
        let mean_kl = kl_sum / n_rows;
        let top1_pct = 100.0 * top1_ok as f64 / n_rows;
        let top5_pct = 100.0 * top5_ok as f64 / n_rows;

        let n2048_ok =
            cand_n2048.contains("ALPHA-7492-OMEGA") == ref_n2048.contains("ALPHA-7492-OMEGA");
        let n4096_ok =
            cand_n4096.contains("SIGMA-3819-DELTA") == ref_n4096.contains("SIGMA-3819-DELTA");
        let mut ar_match = 0usize;
        let mut ar_total = 0usize;
        for (ra, ca) in ref_ar.iter().zip(cand_ar.iter()) {
            for (a, b) in ra.iter().zip(ca.iter()) {
                ar_total += 1;
                if a == b {
                    ar_match += 1;
                }
            }
        }
        let ar_pct = 100.0 * ar_match as f64 / ar_total as f64;

        let m128 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 128)?;
        let m256 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 256)?;
        let m512 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 512)?;
        let m1024 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 1024)?;
        let m1825 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 1825)?;
        let m2048 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 2048)?;

        // Pre-registered strict M33.3 promotion gate:
        let passes = nf_tot == 0
            && ppl_delta_pct <= 1.0
            && logit_nrmse <= 0.08
            && logit_cosine >= 0.997
            && mean_kl <= 0.015
            && top1_pct >= 93.0
            && top5_pct >= 99.5
            && n2048_ok
            && n4096_ok;

        let sp512 = bf16_512 / m512;
        let sp1024 = bf16_1024 / m1024;
        let sp2048 = bf16_2048 / m2048;

        println!(
            "[M33.3] {:22} sites={:2} +VRAM={:5.1}MiB | PPL={:+.3}% NRMSE={:.4} cos={:.5} KL={:.5} T1={:5.1}% T5={:5.1}% AR={:5.1}% N2k={} N4k={} | 512={:.1}ms({:.2}x) 2048={:.1}ms({:.2}x) | GATE={}",
            name,
            enabled,
            extra_mib,
            ppl_delta_pct,
            logit_nrmse,
            logit_cosine,
            mean_kl,
            top1_pct,
            top5_pct,
            ar_pct,
            n2048_ok,
            n4096_ok,
            m512,
            sp512,
            m2048,
            sp2048,
            if passes { "PASS" } else { "FAIL" }
        );

        if passes
            && best_passing_policy
                .as_ref()
                .is_none_or(|(best_sp, _)| sp512 > *best_sp)
        {
            best_passing_policy = Some((sp512, pol));
        }

        summaries.push(CandidateQualitySummary {
            name: name.to_string(),
            enabled_sites: enabled,
            activation_mode: format!("{act_mode:?}"),
            extra_weight_mib: extra_mib,
            heldout_tokens: ref_rows.len(),
            bf16_nll: ref_nll,
            cand_nll,
            ppl_delta_pct,
            logit_nrmse,
            logit_cosine,
            mean_kl_nats: mean_kl,
            top1_agree_pct: top1_pct,
            top5_agree_pct: top5_pct,
            non_finite_count: nf_tot,
            needle_2048_match: n2048_ok,
            needle_4096_match: n4096_ok,
            ar_32tok_agree_pct: ar_pct,
            prefill_ms_128: m128,
            prefill_ms_256: m256,
            prefill_ms_512: m512,
            prefill_ms_1024: m1024,
            prefill_ms_1825: m1825,
            prefill_ms_2048: m2048,
            speedup_512: sp512,
            speedup_1024: sp1024,
            speedup_2048: sp2048,
            passes_strict_gate: passes,
        });
    }

    #[derive(Serialize)]
    struct M33Report {
        bf16_ref_nll: f64,
        bf16_ref_ms: [f64; 6],
        mxfp8_benchmarks: Vec<Mxfp8ShapeResult>,
        local_error_checks: Vec<LocalErrorRow>,
        candidates: Vec<CandidateQualitySummary>,
    }

    let report = M33Report {
        bf16_ref_nll: ref_nll,
        bf16_ref_ms: [
            bf16_128, bf16_256, bf16_512, bf16_1024, bf16_1825, bf16_2048,
        ],
        mxfp8_benchmarks: mxfp8_results,
        local_error_checks: local_errors,
        candidates: summaries,
    };

    let dir = out_dir();
    fs::create_dir_all(&dir)?;
    fs::write(
        dir.join("m33_precision_study.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    if let Some((best_sp, best_pol)) = best_passing_policy {
        let pol_path = dir.join("prefill_fp8_validated_policy.json");
        fs::write(&pol_path, serde_json::to_string_pretty(&best_pol)?)?;
        println!(
            "[M33] Saved best passing prefill policy {:?} (512-tok speedup {:.2}x) to {}",
            best_pol.name,
            best_sp,
            pol_path.display()
        );
    } else {
        println!("[M33] No candidate passed strict M33.3 promotion gate.");
    }
    Ok(())
}

// Longer, natural, non-repeated held-out prompts (140-200 tokens each) for clean PPL/KL/hidden-state evaluation
const NATURAL_HELDOUT_PROMPTS: &[(&str, &str)] = &[
    (
        "code_cuda_systems",
        "In CUDA programming for Blackwell GPUs, warp-level matrix multiply-accumulate instructions operate on tiled fragments stored across registers of 32 participating lanes. When designing a custom attention or matrix kernel, developers must balance register pressure against shared-memory bank conflicts, asynchronous global-to-shared memory copies, and warp occupancy across streaming multiprocessors. If register count exceeds 128 per thread, occupancy drops to two warps per scheduler, hiding memory latency less effectively during irregular paged key-value fetches. Conversely, excessive spilling to local memory injects uncached DRAM traffic that negates Tensor Core throughput gains. A disciplined kernel design therefore profiles live register ranges, aligns shared-memory strides to avoid 32-bank collisions, and verifies exact numerical equivalence against an unoptimized FP32 reference across boundary sequence lengths.",
    ),
    (
        "math_optimization",
        "Consider a twice continuously differentiable convex objective function f defined over an n-dimensional Euclidean space whose Hessian matrix satisfies uniform strong convexity with lower bound mu and Lipschitz gradient smoothness with upper bound L. Under exact line search or fixed step size 1/L, standard gradient descent converges linearly at rate determined by the condition number kappa = L/mu, requiring O(kappa log(1/epsilon)) iterations to reach epsilon suboptimality. Nesterov accelerated gradient introduces a momentum extrapolation step that improves iteration complexity to O(sqrt(kappa) log(1/epsilon)), which matches the information-theoretic lower bound for first-order black-box oracle methods. In stochastic settings with bounded variance sigma squared, variance-reduced estimators such as SVRG recover linear convergence by periodically evaluating full gradients.",
    ),
    (
        "json_telemetry_spec",
        "When specifying a production HTTP inference server telemetry schema, every metric counter must be monotonic and lock-free so observation never stalls the GPU submission loop. Standard JSON fields should include admitted_total, completed_total, cancelled_total, rejected_ttft_slo, rejected_tpot_slo, rejected_kv_exhausted, active_slots, kv_used_pages, kv_total_pages, prefix_cache_hit_ratio, and per-regime exponentially weighted moving average prediction error in milliseconds. Clients consuming these metrics over authenticated endpoints expect deterministic field names, strict UTF-8 encoding, finite floating-point numbers without NaN or Infinity literals, and backward-compatible schema versioning so dashboards remain stable across runtime upgrades.",
    ),
    (
        "multilingual_vi",
        "Trong kiến trúc các mô hình ngôn ngữ hiện đại kết hợp tích chập ngắn và cơ chế chú ý toàn phần, giai đoạn xử lý tiền tố (prefill) thường bị giới hạn bởi năng lực tính toán của các nhân Tensor Core khi độ dài chuỗi vượt quá vài trăm token, trong khi giai đoạn sinh tuần tự (decode) lại bị giới hạn bởi băng thông bộ nhớ truy cập trọng số và bộ nhớ đệm khóa-giá trị. Việc phân tách rõ ràng chính sách độ chính xác giữa hai pha cho phép tối ưu hóa thông lượng mà không làm suy giảm chất lượng sinh văn bản tiếng Việt, lập trình hay suy luận toán học trên các ngữ cảnh dài hàng nghìn token.",
    ),
    (
        "multilingual_fr",
        "Dans les moteurs d'inférence GPU modernes, la gestion efficace de la mémoire vidéo repose sur la pagination dynamique du cache clé-valeur et le partage de préfixes communs via un arbre radix. Cette approche réduit considérablement la fragmentation interne tout en accélérant le temps jusqu'au premier jeton lors des conversations multi-tours ou des requêtes partageant un long prompt système. Toutefois, les requêtes froides de grande longueur nécessitent également des noyaux d'attention vectorisés et une quantification précise des projections linéaires pour maintenir des objectifs de latence stricts sous charge concurrente.",
    ),
    (
        "multilingual_de",
        "Bei der Entwicklung speichereffizienter Laufzeitumgebungen für Sprachmodelle auf Consumer-Grafikkarten mit acht Gigabyte Videospeicher spielen sowohl die Größe der Modellgewichte als auch temporäre Aktivierungszwischenspeicher eine entscheidende Rolle. Durch einen persistenten, lebenszeitbasierten Arbeitsspeicher für die Prefill-Phase lassen sich wiederholte Speicherzuweisungen und Fragmentierung vermeiden, während fein granulare Block-Skalierung im FP8-Format den Rechendurchsatz deutlich steigert und numerische Abweichungen selbst bei Ausreißern in den Aktivierungen gering hält.",
    ),
];

#[test]
#[ignore]
fn m33_mxfp8_and_selective_fp8_full_model_gate() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let mut model = Lfm2Model::load(&runtime, &model_dir())?;
    let bos = model.config().bos_token_id;
    let decode_policy: Fp8PrecisionPolicy =
        serde_json::from_slice(&fs::read(decode_policy_path())?)?;
    model.install_fp8_policy_with_provenance_gate(&runtime, &decode_policy, true)?;
    model.prepare_batched_fp8(&runtime, 64)?;
    model.set_decode_fp8_enabled(false)?;
    let base_weight_bytes = model.resident_weight_bytes();

    // Calibrate prefill scales on disjoint CALIBRATION_PROMPTS
    let mut cal_collector = CalibrationCollector::new(64);
    cal_collector.set_activation_phase(CalibrationPhase::Prefill)?;
    model.collect_calibration_weights(&runtime, &mut cal_collector)?;
    for prompt in CALIBRATION_PROMPTS {
        let mut ids = tokenizer.encode_text(prompt)?;
        if ids.first().copied() != Some(bos) {
            ids.insert(0, bos);
        }
        let mut seq_cache = model.new_cache(&runtime, ids.len() + 16, KvPageSize::P16)?;
        let _ =
            model.forward_logits_calibrated(&runtime, &mut seq_cache, &ids, &mut cal_collector)?;
    }
    let valid_sites_all = model.config().valid_fp8_site_names();
    let mut act_amax_by_site: HashMap<String, f32> = HashMap::new();
    let mut wt_amax_by_site: HashMap<String, f32> = HashMap::new();
    for site in &valid_sites_all {
        if let Some(cands) =
            cal_collector.scale_candidates(CalibrationPhase::Prefill, &format!("{site}.input"))
        {
            act_amax_by_site.insert(site.clone(), cands.max.clip_amax);
        }
        if let Some(cands) =
            cal_collector.scale_candidates(CalibrationPhase::Weight, &format!("{site}.weight"))
        {
            wt_amax_by_site.insert(site.clone(), cands.max.clip_amax);
        }
    }
    let decode_enabled_set: std::collections::HashSet<String> = decode_policy
        .sites
        .iter()
        .filter(|s| s.enabled && s.site != "lm_head")
        .map(|s| s.site.clone())
        .collect();
    let decode_sites_map: HashMap<String, Fp8SitePolicy> = decode_policy
        .sites
        .iter()
        .map(|s| (s.site.clone(), s.clone()))
        .collect();
    let model_sha = model.model_sha256.clone();
    let cfg_sha = model.config().config_sha256.clone();
    let tok_sha = model.tokenizer_sha256.clone();

    let build_tw_policy = |name: &str,
                           act_mode: ActivationQuantization,
                           pred: &dyn Fn(&str) -> bool|
     -> Fp8PrecisionPolicy {
        let sites = valid_sites_all
            .iter()
            .cloned()
            .map(|site| {
                let enabled = pred(&site);
                let a_amax = act_amax_by_site
                    .get(&site)
                    .copied()
                    .unwrap_or(1.0)
                    .max(1e-4);
                let w_scale = decode_sites_map
                    .get(&site)
                    .map(|s| s.weight_scale)
                    .unwrap_or_else(|| {
                        let w_amax = wt_amax_by_site.get(&site).copied().unwrap_or(1.0).max(1e-4);
                        tensorwide_e4m3_scale_candidates(w_amax, w_amax, w_amax, w_amax).max
                    });
                let a_scale = tensorwide_e4m3_scale_candidates(a_amax, a_amax, a_amax, a_amax).max;
                Fp8SitePolicy {
                    site,
                    enabled,
                    activation_strategy: ScaleStrategy::Amax,
                    weight_strategy: ScaleStrategy::Amax,
                    activation_scale: a_scale,
                    weight_scale: w_scale,
                    local_nrmse: 0.0,
                    local_cosine: 1.0,
                    expected_decode_saving_us: 0.0,
                }
            })
            .collect();
        Fp8PrecisionPolicy {
            schema_version: 2,
            name: name.to_string(),
            source: "m33_prefill_calibrated_selective".to_string(),
            decode_only: false,
            execution_domain: Some(Fp8ExecutionDomain::PrefillAndMixed),
            activation_quantization: act_mode,
            provenance: Some(Fp8PolicyProvenance {
                model_sha256: Some(model_sha.clone()),
                config_sha256: Some(cfg_sha.clone()),
                tokenizer_sha256: tok_sha.clone(),
                gpu_compute_capability: Some("12.0".to_string()),
                cuda_version: Some("12.8".to_string()),
                ..Default::default()
            }),
            sites,
        }
    };

    // Tokenize natural held-out prompts (ZERO repetition!)
    let mut heldout_seqs: Vec<(String, Vec<u32>)> = Vec::new();
    for &(dom, text) in NATURAL_HELDOUT_PROMPTS {
        let mut ids = tokenizer.encode_text(text)?;
        if ids.first().copied() != Some(bos) {
            ids.insert(0, bos);
        }
        heldout_seqs.push((dom.to_string(), ids));
    }
    let needle_2048_text = build_needle_prompt(1500, "ALPHA-7492-OMEGA");
    let mut needle_2048_ids = tokenizer.encode_text(&needle_2048_text)?;
    if needle_2048_ids.first().copied() != Some(bos) {
        needle_2048_ids.insert(0, bos);
    }
    let needle_4096_text = build_needle_prompt(3000, "SIGMA-3819-DELTA");
    let mut needle_4096_ids = tokenizer.encode_text(&needle_4096_text)?;
    if needle_4096_ids.first().copied() != Some(bos) {
        needle_4096_ids.insert(0, bos);
    }

    // Helper evaluating full quality suite + hidden-state capture on final RMSNorm!
    let eval_suite = |model: &Lfm2Model| -> Result<(
        Vec<(Vec<bf16>, Vec<f64>, usize, [usize; 5], usize, u32)>,
        Vec<Vec<bf16>>,
        String,
        String,
        Vec<Vec<u32>>,
    )> {
        let mut eval_rows = Vec::new();
        let mut final_hiddens = Vec::new();
        for (_dom, ids) in &heldout_seqs {
            let split = ids.len() - 24;
            let mut c = model.new_cache(&runtime, ids.len() + 64, KvPageSize::P16)?;
            let mut cap = HiddenCapture::default();
            let prefill_logits =
                model.forward_logits_captured(&runtime, &mut c, &ids[..split], &mut cap)?;
            if let Some(h) = cap.into_points().remove("final_rms_norm") {
                final_hiddens.push(h);
            }
            let host = crate::cuda::testing::readback(&runtime, &prefill_logits)?;
            let (lp, t1, t5, nf) = log_softmax_and_topk(&host);
            eval_rows.push((host, lp, t1, t5, nf, ids[split]));
            for pos in split..(ids.len() - 1) {
                let dec_logits = model.forward_logits(&runtime, &mut c, &[ids[pos]])?;
                let host = crate::cuda::testing::readback(&runtime, &dec_logits)?;
                let (lp, t1, t5, nf) = log_softmax_and_topk(&host);
                eval_rows.push((host, lp, t1, t5, nf, ids[pos + 1]));
            }
        }
        let eval_needle = |ids: &[u32]| -> Result<String> {
            let mut c = model.new_cache(&runtime, ids.len() + 32, KvPageSize::P16)?;
            let mut logits = model.forward_logits(&runtime, &mut c, ids)?;
            let mut generated = Vec::new();
            for _ in 0..16 {
                let host = crate::cuda::testing::readback(&runtime, &logits)?;
                let next = host
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                generated.push(next);
                logits = model.forward_logits(&runtime, &mut c, &[next])?;
            }
            tokenizer.decode(&generated)
        };
        let n2048 = eval_needle(&needle_2048_ids)?;
        let n4096 = eval_needle(&needle_4096_ids)?;

        let mut ar_seqs = Vec::new();
        for idx in [0usize, 1, 3, 4] {
            let ids = &heldout_seqs[idx].1;
            let mut c = model.new_cache(&runtime, ids.len() + 48, KvPageSize::P16)?;
            let mut logits = model.forward_logits(&runtime, &mut c, ids)?;
            let mut generated = Vec::with_capacity(32);
            for _ in 0..32 {
                let host = crate::cuda::testing::readback(&runtime, &logits)?;
                let next = host
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                generated.push(next);
                logits = model.forward_logits(&runtime, &mut c, &[next])?;
            }
            ar_seqs.push(generated);
        }
        Ok((eval_rows, final_hiddens, n2048, n4096, ar_seqs))
    };

    // Baseline BF16 reference
    model.clear_prefill_precision();
    let (ref_rows, ref_hiddens, ref_n2048, ref_n4096, ref_ar) = eval_suite(&model)?;
    let ref_nll: f64 = ref_rows
        .iter()
        .map(|(_, lp, _, _, _, tgt)| -lp[*tgt as usize])
        .sum::<f64>()
        / ref_rows.len() as f64;
    let mut bench_cache = model.new_batch_cache(&runtime, 4, 2048, 256, KvPageSize::P16)?;
    let bf16_128 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 128)?;
    let bf16_256 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 256)?;
    let bf16_512 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 512)?;
    let bf16_1024 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 1024)?;
    let bf16_1825 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 1825)?;
    let bf16_2048 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 2048)?;
    println!(
        "[M33-P2 BF16 REF] rows={} nll={:.4} ppl={:.3} | 128={:.2} 256={:.2} 512={:.2} 1024={:.2} 1825={:.2} 2048={:.2}ms",
        ref_rows.len(),
        ref_nll,
        ref_nll.exp(),
        bf16_128,
        bf16_256,
        bf16_512,
        bf16_1024,
        bf16_1825,
        bf16_2048
    );

    #[derive(Serialize)]
    struct P2Row {
        name: String,
        kind: String,
        enabled_sites: usize,
        extra_weight_mib: f64,
        hidden_nrmse: f64,
        hidden_cosine: f64,
        bf16_nll: f64,
        cand_nll: f64,
        ppl_delta_pct: f64,
        logit_nrmse: f64,
        logit_cosine: f64,
        mean_kl_nats: f64,
        top1_agree_pct: f64,
        top5_agree_pct: f64,
        non_finite: usize,
        needle_2048_match: bool,
        needle_4096_match: bool,
        ar_32tok_agree_pct: f64,
        ms_128: f64,
        ms_256: f64,
        ms_512: f64,
        ms_1024: f64,
        ms_1825: f64,
        ms_2048: f64,
        speedup_512: f64,
        speedup_1024: f64,
        speedup_1825: f64,
        speedup_2048: f64,
        passes_strict_gate: bool,
    }

    enum Spec {
        Tensorwide(
            &'static str,
            ActivationQuantization,
            Box<dyn Fn(&str) -> bool>,
        ),
        Mxfp8(&'static str, Box<dyn Fn(&str) -> bool>),
    }

    let de_set_1 = decode_enabled_set.clone();
    let de_set_2 = decode_enabled_set.clone();
    let is_mid_mlp = |s: &str| -> bool {
        if !s.contains(".mlp.") {
            return false;
        }
        let layer_num: Option<usize> = s.split('.').nth(1).and_then(|v| v.parse().ok());
        layer_num.is_some_and(|l| (2..=13).contains(&l))
    };

    let specs: Vec<Spec> = vec![
        Spec::Tensorwide(
            "tw_static_frontier_15",
            ActivationQuantization::StaticTensorwideE4M3,
            Box::new(move |s| de_set_1.contains(s)),
        ),
        Spec::Tensorwide(
            "tw_dynamic_frontier_15",
            ActivationQuantization::DynamicTensorwideE4M3,
            Box::new(move |s| de_set_2.contains(s)),
        ),
        Spec::Tensorwide(
            "tw_static_mid_mlp_24",
            ActivationQuantization::StaticTensorwideE4M3,
            Box::new(is_mid_mlp),
        ),
        Spec::Mxfp8("mxfp8_mlp_32", Box::new(|s| s.contains(".mlp."))),
        Spec::Mxfp8(
            "mxfp8_mlp_convin_42",
            Box::new(|s| s.contains(".mlp.") || s.ends_with(".conv.input")),
        ),
        Spec::Mxfp8(
            "mxfp8_mlp_conv_52",
            Box::new(|s| s.contains(".mlp.") || s.contains(".conv.")),
        ),
        Spec::Mxfp8("mxfp8_all_linear_76", Box::new(|s| s != "lm_head")),
    ];

    let mut results = Vec::new();
    for spec in specs {
        model.clear_prefill_precision();
        let (name, kind, enabled) = match spec {
            Spec::Tensorwide(name, act_mode, pred) => {
                let pol = build_tw_policy(name, act_mode, pred.as_ref());
                let en = model.install_prefill_fp8_policy(&runtime, &pol, true, 64, true)?;
                (name, format!("tensorwide_{act_mode:?}"), en)
            }
            Spec::Mxfp8(name, pred) => {
                let en = model.install_prefill_mxfp8(&runtime, 64, true, pred)?;
                (name, "mxfp8_block32".to_string(), en)
            }
        };
        let extra_mib = model
            .resident_weight_bytes()
            .saturating_sub(base_weight_bytes) as f64
            / (1024.0 * 1024.0);

        let (cand_rows, cand_hiddens, cand_n2048, cand_n4096, cand_ar) = eval_suite(&model)?;

        // Hidden-state error across all prompts' final_rms_norm
        let mut h_sq_err = 0.0f64;
        let mut h_sq_ref = 0.0f64;
        let mut h_sq_cand = 0.0f64;
        let mut h_dot = 0.0f64;
        for (rh, ch) in ref_hiddens.iter().zip(cand_hiddens.iter()) {
            for (&rv, &cv) in rh.iter().zip(ch.iter()) {
                let rf = f64::from(rv.to_f32());
                let cf = f64::from(cv.to_f32());
                if cf.is_finite() {
                    let d = cf - rf;
                    h_sq_err += d * d;
                    h_sq_ref += rf * rf;
                    h_sq_cand += cf * cf;
                    h_dot += rf * cf;
                }
            }
        }
        let hidden_nrmse = if h_sq_ref > 0.0 {
            (h_sq_err / h_sq_ref).sqrt()
        } else {
            0.0
        };
        let hidden_cosine = if h_sq_ref > 0.0 && h_sq_cand > 0.0 {
            h_dot / (h_sq_ref.sqrt() * h_sq_cand.sqrt())
        } else {
            1.0
        };

        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        let mut sq_cand = 0.0f64;
        let mut dot = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut top1_ok = 0usize;
        let mut top5_ok = 0usize;
        let mut nf_tot = 0usize;
        let mut cand_nll_sum = 0.0f64;
        for ((r_h, r_lp, r_t1, r_t5, _, tgt), (c_h, c_lp, c_t1, _, c_nf, _)) in
            ref_rows.iter().zip(cand_rows.iter())
        {
            nf_tot += *c_nf;
            cand_nll_sum += -c_lp[*tgt as usize];
            if r_t1 == c_t1 {
                top1_ok += 1;
            }
            if r_t5.contains(c_t1) {
                top5_ok += 1;
            }
            for (&rv, &cv) in r_h.iter().zip(c_h.iter()) {
                let rf = f64::from(rv.to_f32());
                let cf = f64::from(cv.to_f32());
                if cf.is_finite() {
                    let d = cf - rf;
                    sq_err += d * d;
                    sq_ref += rf * rf;
                    sq_cand += cf * cf;
                    dot += rf * cf;
                }
            }
            let mut kl = 0.0f64;
            for (&rlp, &clp) in r_lp.iter().zip(c_lp.iter()) {
                let p = rlp.exp();
                if p > 1e-12 {
                    kl += p * (rlp - clp);
                }
            }
            kl_sum += kl.max(0.0);
        }
        let n_rows = ref_rows.len() as f64;
        let cand_nll = cand_nll_sum / n_rows;
        let ppl_delta_pct = ((cand_nll.exp() / ref_nll.exp()) - 1.0) * 100.0;
        let logit_nrmse = (sq_err / sq_ref).sqrt();
        let logit_cosine = dot / (sq_ref.sqrt() * sq_cand.sqrt());
        let mean_kl = kl_sum / n_rows;
        let top1_pct = 100.0 * top1_ok as f64 / n_rows;
        let top5_pct = 100.0 * top5_ok as f64 / n_rows;

        let n2048_ok =
            cand_n2048.contains("ALPHA-7492-OMEGA") == ref_n2048.contains("ALPHA-7492-OMEGA");
        let n4096_ok =
            cand_n4096.contains("SIGMA-3819-DELTA") == ref_n4096.contains("SIGMA-3819-DELTA");
        let mut ar_match = 0usize;
        let mut ar_total = 0usize;
        for (ra, ca) in ref_ar.iter().zip(cand_ar.iter()) {
            for (a, b) in ra.iter().zip(ca.iter()) {
                ar_total += 1;
                if a == b {
                    ar_match += 1;
                }
            }
        }
        let ar_pct = 100.0 * ar_match as f64 / ar_total as f64;

        let m128 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 128)?;
        let m256 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 256)?;
        let m512 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 512)?;
        let m1024 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 1024)?;
        let m1825 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 1825)?;
        let m2048 = measure_contiguous_ms(&runtime, &model, &mut bench_cache, bos, 2048)?;

        // Pre-registered strict M33.3 promotion gate:
        let passes = nf_tot == 0
            && ppl_delta_pct <= 1.0
            && logit_nrmse <= 0.08
            && logit_cosine >= 0.997
            && mean_kl <= 0.015
            && top1_pct >= 93.0
            && top5_pct >= 99.5
            && n2048_ok
            && n4096_ok;

        let sp512 = bf16_512 / m512;
        let sp1024 = bf16_1024 / m1024;
        let sp1825 = bf16_1825 / m1825;
        let sp2048 = bf16_2048 / m2048;

        println!(
            "[M33-P2] {:22} s={:2} +VRAM={:6.1}MiB | hNRMSE={:.4} PPL={:+.3}% NRMSE={:.4} cos={:.5} KL={:.5} T1={:5.1}% T5={:5.1}% AR={:5.1}% N2k={} N4k={} | 512={:5.1}ms({:.2}x) 1024={:5.1}ms({:.2}x) 2048={:5.1}ms({:.2}x) | {}",
            name,
            enabled,
            extra_mib,
            hidden_nrmse,
            ppl_delta_pct,
            logit_nrmse,
            logit_cosine,
            mean_kl,
            top1_pct,
            top5_pct,
            ar_pct,
            n2048_ok,
            n4096_ok,
            m512,
            sp512,
            m1024,
            sp1024,
            m2048,
            sp2048,
            if passes { "PASS" } else { "FAIL" }
        );
        results.push(P2Row {
            name: name.to_string(),
            kind,
            enabled_sites: enabled,
            extra_weight_mib: extra_mib,
            hidden_nrmse,
            hidden_cosine,
            bf16_nll: ref_nll,
            cand_nll,
            ppl_delta_pct,
            logit_nrmse,
            logit_cosine,
            mean_kl_nats: mean_kl,
            top1_agree_pct: top1_pct,
            top5_agree_pct: top5_pct,
            non_finite: nf_tot,
            needle_2048_match: n2048_ok,
            needle_4096_match: n4096_ok,
            ar_32tok_agree_pct: ar_pct,
            ms_128: m128,
            ms_256: m256,
            ms_512: m512,
            ms_1024: m1024,
            ms_1825: m1825,
            ms_2048: m2048,
            speedup_512: sp512,
            speedup_1024: sp1024,
            speedup_1825: sp1825,
            speedup_2048: sp2048,
            passes_strict_gate: passes,
        });
    }

    let dir = out_dir();
    fs::create_dir_all(&dir)?;
    fs::write(
        dir.join("m33_mxfp8_and_selective_gate.json"),
        serde_json::to_string_pretty(&results)?,
    )?;
    println!("[M33-P2] Wrote results to docs/campaign_v/m33_mxfp8_and_selective_gate.json");
    Ok(())
}
