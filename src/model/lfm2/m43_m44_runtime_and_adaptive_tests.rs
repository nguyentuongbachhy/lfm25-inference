#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use std::{
    env, fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::sys;
use half::bf16;
use serde::Serialize;

use crate::{
    cache::{KvPageSize, KvPrecision},
    cuda::CudaRuntime,
    model::{Fp8PrecisionPolicy, RaggedBatchInput},
    precision::{ExecutionPhase, W4CompressionPolicy, W4ResidencyMode},
};

use super::*;

fn model_dir() -> PathBuf {
    env::var_os("LFM25_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/LFM2.5-1.2B-Instruct"))
}

fn fp8_policy_path() -> PathBuf {
    env::var_os("LFM25_FP8_POLICY")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("docs/benchmarks/fp8/selected-policy.json"))
}

fn load_w4_policy(path: &str) -> Result<W4CompressionPolicy> {
    let raw = fs::read_to_string(path).with_context(|| format!("read {path}"))?;
    Ok(serde_json::from_str(&raw)?)
}

fn prefill_chunked(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    batch: usize,
    context: usize,
    kv_precision: KvPrecision,
) -> Result<BatchModelCache> {
    let page_size = KvPageSize::P16;
    let capacity = context + 64;
    let physical_pages = batch * capacity.div_ceil(page_size.value());
    let chunk_size = 512usize;
    let mut cache = model.new_batch_cache_with_precision(
        runtime,
        batch,
        chunk_size.max(batch),
        physical_pages,
        page_size,
        kv_precision,
    )?;
    for slot in 0..batch {
        cache.reserve(slot, capacity)?;
    }

    for slot in 0..batch {
        let mut start = 0usize;
        while start < context {
            let len = (context - start).min(chunk_size);
            let mut token_ids = Vec::with_capacity(len);
            let mut positions = Vec::with_capacity(len);
            let request_slots = vec![slot as u32; len];
            for off in 0..len {
                let pos = start + off;
                let tok = if pos == 0 {
                    model.config().bos_token_id
                } else {
                    100u32 + ((slot * 37 + pos * 13) % 4000) as u32
                };
                token_ids.push(tok);
                positions.push(pos as u32);
            }
            let segment_offsets = [0u32, len as u32];
            let segment_slots = [slot as u32];
            let output_rows = [(len - 1) as u32];
            let _ = model.forward_ragged_batch(
                runtime,
                &mut cache,
                RaggedBatchInput {
                    token_ids: &token_ids,
                    positions: &positions,
                    request_slots: &request_slots,
                    segment_offsets: &segment_offsets,
                    segment_slots: &segment_slots,
                    output_rows: &output_rows,
                    execution_phase: ExecutionPhase::PurePrefill,
                },
            )?;
            start += len;
        }
    }
    runtime.synchronize()?;
    Ok(cache)
}

#[test]
#[ignore = "Campaign VI M43 compressed residency, CUDA Graph parity, FP8 KV, and provenance integration test"]
fn m43_w4_runtime_integration_and_cuda_graph_parity() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;
    let w4_policy = load_w4_policy("docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json")?;

    let mut model = Lfm2Model::load(&runtime, &model_dir())?;
    let bf16_resident = model.resident_weight_bytes();

    // 1. Provenance gate rejects tampered policy before mutating weights.
    let mut bad_policy = w4_policy.clone();
    bad_policy.model_weights_sha256_prefix = "0000dead".to_string();
    ensure!(
        model
            .install_w4_policy(
                &runtime,
                &bad_policy,
                Some(&fp8_policy),
                W4ResidencyMode::CompressedDeployment,
                false,
            )
            .is_err(),
        "expected provenance gate to reject mismatched model hash"
    );

    // 2. Install compressed deployment W4 policy and verify genuine VRAM drop!
    let t0 = Instant::now();
    let summary = model.install_w4_policy(
        &runtime,
        &w4_policy,
        Some(&fp8_policy),
        W4ResidencyMode::CompressedDeployment,
        false,
    )?;
    let install_ms = t0.elapsed().as_secs_f64() * 1000.0;
    ensure!(summary.w4_sites == 64 && summary.fp8_sites == 1 && summary.bf16_sites == 12);
    ensure!(
        summary.resident_weight_bytes + 1_100_000_000 < bf16_resident,
        "expected >1.1 GB resident savings vs BF16: bf16={} compressed={}",
        bf16_resident,
        summary.resident_weight_bytes
    );

    // 3. Verify Eager vs CUDA Graph exact parity across B=1, B=8, BF16 KV & FP8 KV!
    for &(batch, kv_prec) in &[
        (1usize, KvPrecision::Bf16),
        (8, KvPrecision::Bf16),
        (1, KvPrecision::Fp8E4M3),
    ] {
        let mut cache_eager = prefill_chunked(&runtime, &model, batch, 128, kv_prec)?;
        let mut cache_graph = prefill_chunked(&runtime, &model, batch, 128, kv_prec)?;
        let mut exec_eager = model.new_decode_executor(&runtime, batch)?;
        let mut exec_graph = model.new_decode_executor(&runtime, batch)?;
        exec_eager.set_cuda_graphs_enabled_for_test(false);
        exec_graph.set_cuda_graphs_enabled_for_test(true);
        exec_graph.set_expanded_cuda_graphs_for_test(true);

        let req_slots: Vec<u32> = (0..batch).map(|s| s as u32).collect();
        let seg_offsets: Vec<u32> = (0..=batch).map(|s| s as u32).collect();
        let seg_slots = req_slots.clone();
        let out_rows = req_slots.clone();

        for step in 0..4usize {
            let toks: Vec<u32> = (0..batch).map(|s| 4200 + (step * 11 + s) as u32).collect();
            let pos = vec![(128 + step) as u32; batch];
            let inp = RaggedBatchInput {
                token_ids: &toks,
                positions: &pos,
                request_slots: &req_slots,
                segment_offsets: &seg_offsets,
                segment_slots: &seg_slots,
                output_rows: &out_rows,
                execution_phase: ExecutionPhase::PureDecode,
            };
            let (le_t, _) = model
                .try_forward_ragged_decode_logits(
                    &runtime,
                    &mut cache_eager,
                    &mut exec_eager,
                    &inp,
                )?
                .context("eager decode executor rejected input")?;
            let l_eager = runtime.download(le_t)?;
            let (lg_t, _) = model
                .try_forward_ragged_decode_logits(
                    &runtime,
                    &mut cache_graph,
                    &mut exec_graph,
                    &inp,
                )?
                .context("graph decode executor rejected input")?;
            let l_graph = runtime.download(lg_t)?;
            let max_diff = l_eager
                .iter()
                .zip(l_graph.iter())
                .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
                .fold(0.0f32, f32::max);
            ensure!(
                max_diff == 0.0,
                "CUDA Graph mismatch under W4A16 (B={batch} kv={kv_prec:?} step={step}): max_diff={max_diff}"
            );
        }
    }

    println!(
        "M43 integration PASS: install={:.1}ms, resident BF16={:.1}MiB -> W4_compressed={:.1}MiB (dropped_bf16={:.1}MiB); CUDA Graph exact bit-parity PASS (B=1,8 BF16-KV & B=1 FP8-KV)",
        install_ms,
        bf16_resident as f64 / (1024.0 * 1024.0),
        summary.resident_weight_bytes as f64 / (1024.0 * 1024.0),
        summary.dropped_bf16_bytes as f64 / (1024.0 * 1024.0),
    );
    Ok(())
}

#[derive(Serialize)]
struct EngineDecodeRow {
    policy: String,
    residency: String,
    kv_precision: String,
    batch: usize,
    context: usize,
    tpot_mean_ms: f64,
    tpot_p50_ms: f64,
    tpot_p95_ms: f64,
    agg_tok_s: f64,
    resident_weight_mib: f64,
    vram_used_mib: f64,
}

#[derive(Serialize)]
struct PrefillAdaptiveRow {
    policy: String,
    residency: String,
    threshold: usize,
    prompt_len: usize,
    ttft_ms: f64,
    prefill_tok_s: f64,
}

#[derive(Serialize)]
struct M44Report {
    startup_quant_ms: Vec<(String, f64, f64)>,
    decode_rows: Vec<EngineDecodeRow>,
    prefill_adaptive_rows: Vec<PrefillAdaptiveRow>,
}

fn bench_graphed_decode(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    policy_name: &str,
    residency: &str,
    kv_precision: KvPrecision,
    batch: usize,
    context: usize,
) -> Result<EngineDecodeRow> {
    let mut cache = prefill_chunked(runtime, model, batch, context, kv_precision)?;
    let mut executor = model.new_decode_executor(runtime, batch)?;
    let req_slots: Vec<u32> = (0..batch).map(|s| s as u32).collect();
    let seg_offsets: Vec<u32> = (0..=batch).map(|s| s as u32).collect();
    let seg_slots = req_slots.clone();
    let out_rows = req_slots.clone();

    // Warm eager pass
    {
        let toks: Vec<u32> = (0..batch).map(|s| 5000 + s as u32).collect();
        let pos = vec![context as u32; batch];
        let inp = RaggedBatchInput {
            token_ids: &toks,
            positions: &pos,
            request_slots: &req_slots,
            segment_offsets: &seg_offsets,
            segment_slots: &seg_slots,
            output_rows: &out_rows,
            execution_phase: ExecutionPhase::PureDecode,
        };
        cache.prepare_ragged(runtime, &inp)?;
        executor.forward_prepared(model, runtime, &mut cache)?;
        runtime.synchronize()?;
    }

    let warmup = 8usize;
    let measured = 24usize;
    let mut graph = None;
    let mut samples = Vec::with_capacity(measured);

    for step in 1..=(1 + warmup + measured) {
        let toks: Vec<u32> = (0..batch).map(|s| 5100 + (step * 17 + s) as u32).collect();
        let pos = vec![(context + step) as u32; batch];
        let inp = RaggedBatchInput {
            token_ids: &toks,
            positions: &pos,
            request_slots: &req_slots,
            segment_offsets: &seg_offsets,
            segment_slots: &seg_slots,
            output_rows: &out_rows,
            execution_phase: ExecutionPhase::PureDecode,
        };
        if step == 1 {
            cache.prepare_ragged(runtime, &inp)?;
            runtime.synchronize()?;
            let stream = runtime.stream();
            stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let r = executor.forward_prepared(model, runtime, &mut cache);
            let ended = stream.end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            );
            r?;
            let g = ended?.context("graph capture returned None")?;
            g.launch()?;
            runtime.synchronize()?;
            graph = Some(g);
            continue;
        }
        let s = runtime.record_timing_event()?;
        cache.prepare_ragged(runtime, &inp)?;
        graph.as_ref().unwrap().launch()?;
        let e = runtime.record_timing_event()?;
        if step > 1 + warmup {
            samples.push(runtime.elapsed_ms(&s, &e)?);
        }
    }

    let (free_b, total_b) = runtime.memory_info()?;
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let p50 = samples[samples.len() / 2];
    let p95 = samples[((samples.len() * 95) / 100).min(samples.len() - 1)];

    Ok(EngineDecodeRow {
        policy: policy_name.to_string(),
        residency: residency.to_string(),
        kv_precision: match kv_precision {
            KvPrecision::Bf16 => "bf16".into(),
            KvPrecision::Fp8E4M3 => "fp8_e4m3".into(),
        },
        batch,
        context,
        tpot_mean_ms: mean,
        tpot_p50_ms: p50,
        tpot_p95_ms: p95,
        agg_tok_s: (batch as f64 * 1000.0) / mean,
        resident_weight_mib: model.resident_weight_bytes() as f64 / (1024.0 * 1024.0),
        vram_used_mib: (total_b - free_b) as f64 / (1024.0 * 1024.0),
    })
}

fn bench_prefill_ttft(runtime: &CudaRuntime, model: &Lfm2Model, prompt_len: usize) -> Result<f64> {
    let page_size = KvPageSize::P16;
    let chunk_size = 512usize;
    let pages = (prompt_len + 32).div_ceil(page_size.value());
    let mut cache =
        model.new_batch_cache(runtime, 1, chunk_size.min(prompt_len), pages, page_size)?;
    cache.reserve(0, prompt_len + 32)?;

    let run_once = |cache: &mut BatchModelCache| -> Result<()> {
        cache.release(runtime, 0)?;
        cache.reserve(0, prompt_len + 32)?;
        let mut start = 0usize;
        while start < prompt_len {
            let len = (prompt_len - start).min(chunk_size);
            let toks: Vec<u32> = (0..len)
                .map(|i| {
                    if start + i == 0 {
                        model.config().bos_token_id
                    } else {
                        100 + ((start + i) * 13 % 4000) as u32
                    }
                })
                .collect();
            let pos: Vec<u32> = (0..len).map(|i| (start + i) as u32).collect();
            let slots = vec![0u32; len];
            let offsets = [0u32, len as u32];
            let seg_slots = [0u32];
            let out_rows = [(len - 1) as u32];
            let inp = RaggedBatchInput {
                token_ids: &toks,
                positions: &pos,
                request_slots: &slots,
                segment_offsets: &offsets,
                segment_slots: &seg_slots,
                output_rows: &out_rows,
                execution_phase: ExecutionPhase::PurePrefill,
            };
            if start + len < prompt_len {
                model.forward_ragged_batch_no_logits(runtime, cache, inp)?;
            } else {
                let _ = model.forward_ragged_batch(runtime, cache, inp)?;
            }
            start += len;
        }
        Ok(())
    };

    // Warmup 2 runs
    for _ in 0..2 {
        run_once(&mut cache)?;
    }
    runtime.synchronize()?;
    let s = runtime.record_timing_event()?;
    let iters = 5usize;
    for _ in 0..iters {
        run_once(&mut cache)?;
    }
    let e = runtime.record_timing_event()?;
    Ok(runtime.elapsed_ms(&s, &e)? / iters as f64)
}

#[test]
#[ignore = "Campaign VI M44 full-model decode scaling (B=1..32, C=128..16384) and workload-adaptive prefill crossover"]
fn m44_run_adaptive_dispatch_and_engine_bench() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;

    let mut startup_quant_ms = Vec::new();
    let mut decode_rows = Vec::new();
    let mut prefill_adaptive_rows = Vec::new();

    // 1. Campaign V FP8 baseline
    {
        let mut model = Lfm2Model::load(&runtime, &model_dir())?;
        let t0 = Instant::now();
        model.install_fp8_policy(&runtime, &fp8_policy)?;
        model.maximum_fp8_batch = 16;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        startup_quant_ms.push((
            "campaign_v_fp8".into(),
            ms,
            model.resident_weight_bytes() as f64 / (1024.0 * 1024.0),
        ));
        for &b in &[1usize, 2, 4, 8, 16] {
            decode_rows.push(bench_graphed_decode(
                &runtime,
                &model,
                "campaign_v_fp8",
                "bf16+fp8",
                KvPrecision::Bf16,
                b,
                128,
            )?);
        }
        for &ctx in &[8192usize, 16384] {
            decode_rows.push(bench_graphed_decode(
                &runtime,
                &model,
                "campaign_v_fp8",
                "bf16+fp8",
                KvPrecision::Bf16,
                1,
                ctx,
            )?);
        }
        for &len in &[128usize, 512, 1825] {
            let ttft = bench_prefill_ttft(&runtime, &model, len)?;
            prefill_adaptive_rows.push(PrefillAdaptiveRow {
                policy: "campaign_v_fp8".into(),
                residency: "bf16+fp8".into(),
                threshold: 0,
                prompt_len: len,
                ttft_ms: ttft,
                prefill_tok_s: len as f64 * 1000.0 / ttft,
            });
        }
    }

    // 2. Promoted W4A16 Pareto Policies (Compressed Deployment Mode!)
    for &(label, path) in &[
        (
            "q1_quality_first_16w4",
            "docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json",
        ),
        (
            "b1_balanced_40w4",
            "docs/campaign_vi/policies/b1_prot_top40_g32_cvfp8.json",
        ),
        (
            "m1_memory_speed_64w4",
            "docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json",
        ),
        (
            "m2_max_memory_68w4_0fp8",
            "docs/campaign_vi/policies/m2_prot_top68_g32_lmbf16.json",
        ),
    ] {
        let w4_pol = load_w4_policy(path)?;
        let mut model = Lfm2Model::load(&runtime, &model_dir())?;
        let t0 = Instant::now();
        let fp8_opt = if w4_pol.count_fp8_sites() > 0 {
            Some(&fp8_policy)
        } else {
            None
        };
        let summary = model.install_w4_policy(
            &runtime,
            &w4_pol,
            fp8_opt,
            W4ResidencyMode::CompressedDeployment,
            false,
        )?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        startup_quant_ms.push((
            label.into(),
            ms,
            summary.resident_weight_bytes as f64 / (1024.0 * 1024.0),
        ));

        for &b in &[1usize, 2, 4, 8, 16] {
            decode_rows.push(bench_graphed_decode(
                &runtime,
                &model,
                label,
                "compressed",
                KvPrecision::Bf16,
                b,
                128,
            )?);
        }
        if label == "b1_balanced_40w4" || label == "m1_memory_speed_64w4" {
            for &ctx in &[8192usize, 16384] {
                decode_rows.push(bench_graphed_decode(
                    &runtime,
                    &model,
                    label,
                    "compressed",
                    KvPrecision::Bf16,
                    1,
                    ctx,
                )?);
            }
            decode_rows.push(bench_graphed_decode(
                &runtime,
                &model,
                label,
                "compressed",
                KvPrecision::Fp8E4M3,
                1,
                16384,
            )?);
        }

        // Sweep adaptive W4 prefill crossover threshold on `m1_memory_speed_64w4`!
        let thresholds: &[usize] = if label == "m1_memory_speed_64w4" {
            &[16, 32, 64]
        } else {
            &[32]
        };
        for &thr in thresholds {
            model.set_w4_dequant_prefill_threshold(thr);
            for &len in &[128usize, 512, 1825] {
                let ttft = bench_prefill_ttft(&runtime, &model, len)?;
                prefill_adaptive_rows.push(PrefillAdaptiveRow {
                    policy: label.into(),
                    residency: "compressed".into(),
                    threshold: thr,
                    prompt_len: len,
                    ttft_ms: ttft,
                    prefill_tok_s: len as f64 * 1000.0 / ttft,
                });
            }
        }
    }

    let report = M44Report {
        startup_quant_ms,
        decode_rows,
        prefill_adaptive_rows,
    };
    let out_path = env::var("LFM25_M44_OUT")
        .unwrap_or_else(|_| "docs/campaign_vi/m44_adaptive_engine_bench.json".to_string());
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;

    println!("=== M44 Startup Quantization & Resident Weight Memory ===");
    for (name, ms, mib) in &report.startup_quant_ms {
        println!(
            "  {:26} install={:6.1}ms  resident_weights={:6.1} MiB",
            name, ms, mib
        );
    }
    println!("=== M44 Graphed Full-Model Decode TPOT (B=1, 4, 8, 16 @ C=128 & 8K/16K) ===");
    for r in &report.decode_rows {
        if matches!(r.batch, 1 | 4 | 8 | 16) {
            println!(
                "  {:24} B={:2} C={:5} kv={:8} mean={:5.2}ms p95={:5.2}ms tok/s={:7.1} res={:6.1}MiB vram={:4.0}MiB",
                r.policy,
                r.batch,
                r.context,
                r.kv_precision,
                r.tpot_mean_ms,
                r.tpot_p95_ms,
                r.agg_tok_s,
                r.resident_weight_mib,
                r.vram_used_mib
            );
        }
    }
    println!("=== M44 Adaptive Prefill TTFT (dequant+BF16 vs threshold) ===");
    for r in &report.prefill_adaptive_rows {
        println!(
            "  {:24} thr={:2} L={:4} ttft={:6.2}ms ({:7.1} tok/s)",
            r.policy, r.threshold, r.prompt_len, r.ttft_ms, r.prefill_tok_s
        );
    }
    let _ = Path::new("docs/campaign_vi/m44_adaptive_engine_bench.json");
    let _ = bf16::from_f32(0.0);
    Ok(())
}
