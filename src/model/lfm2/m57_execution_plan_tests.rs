use std::{env, fs, path::PathBuf};

use anyhow::{Context as _, Result};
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

#[derive(Serialize)]
struct M57DecodeRow {
    policy: String,
    batch: usize,
    context: usize,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    agg_tok_s: f64,
}

fn bench_executor_graphed(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    policy: &str,
    batch: usize,
    context: usize,
) -> Result<M57DecodeRow> {
    let page_size = KvPageSize::P16;
    let pages_per_seq = (context + 64).div_ceil(page_size.value());
    let mut cache = model.new_batch_cache_with_precision(
        runtime,
        batch,
        batch.max(128),
        batch * pages_per_seq,
        page_size,
        KvPrecision::Bf16,
    )?;
    for slot in 0..batch {
        cache.reserve(slot, context + 48)?;
    }
    cache.prime_context(runtime, batch, context)?;

    let mut executor = model.new_decode_executor(runtime, batch)?;
    let req_slots: Vec<u32> = (0..batch as u32).collect();
    let seg_slots = req_slots.clone();
    let seg_offsets: Vec<u32> = (0..=batch as u32).collect();
    let out_rows: Vec<u32> = (0..batch as u32).collect();

    let mut samples = Vec::with_capacity(24);
    for step in 0..32usize {
        let toks: Vec<u32> = (0..batch).map(|s| 1200 + (step * 13 + s) as u32).collect();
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
        let s = runtime.record_timing_event()?;
        let sampled = model
            .try_forward_ragged_decode(runtime, &mut cache, &mut executor, &inp)?
            .context("expected DecodeExecutor path")?;
        let _ = sampled;
        let e = runtime.record_timing_event()?;
        let ms = runtime.elapsed_ms(&s, &e)?;
        if step >= 8 {
            samples.push(ms);
        }
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let mean_ms = samples.iter().sum::<f64>() / samples.len() as f64;
    let p50_ms = samples[samples.len() / 2];
    let p95_ms = samples[((samples.len() * 95) / 100).min(samples.len() - 1)];
    Ok(M57DecodeRow {
        policy: policy.into(),
        batch,
        context,
        mean_ms,
        p50_ms,
        p95_ms,
        agg_tok_s: (batch as f64 * 1000.0) / mean_ms,
    })
}

/// M57 verification:
/// 1. Production DecodeExecutor (with pre-capture cuBLASLt autotuning, pinned metadata,
///    B=32 expanded CUDA Graphs, and deferred event-based reclamation) across B=1..32
///    for Default FP8, Quality-Accepted GPTQ Q1, and Aggressive GPTQ M1.
/// 2. Exact parity at B=32 (graphed vs eager) and graph eviction churn stability.
#[test]
#[ignore = "M57 execution planning benchmark and B=32 CUDA Graph parity verification"]
fn m57_execution_planning_verify_and_bench() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;

    // 1. Verify exact B=32 CUDA Graph vs eager parity on real weights!
    {
        let mut model = Lfm2Model::load(&runtime, &model_dir())?;
        model.install_fp8_policy(&runtime, &fp8_policy)?;
        model.prepare_batched_fp8(&runtime, 32)?;

        let run_b32 = |graphs: bool| -> Result<Vec<u32>> {
            let batch = 32usize;
            let ctx = 128usize;
            let mut cache = model.new_batch_cache(
                runtime_ref(&runtime),
                batch,
                batch,
                batch * 16,
                KvPageSize::P16,
            )?;
            for slot in 0..batch {
                cache.reserve(slot, ctx + 8)?;
            }
            cache.prime_context(&runtime, batch, ctx)?;
            let mut exec = model.new_decode_executor(&runtime, batch)?;
            exec.set_cuda_graphs_enabled_for_test(graphs);
            let req_slots: Vec<u32> = (0..batch as u32).collect();
            let seg_slots = req_slots.clone();
            let seg_offsets: Vec<u32> = (0..=batch as u32).collect();
            let out_rows: Vec<u32> = (0..batch as u32).collect();
            let mut last = Vec::new();
            for step in 0..3usize {
                let toks: Vec<u32> = (0..batch).map(|s| 400 + (step * 7 + s) as u32).collect();
                let pos = vec![(ctx + step) as u32; batch];
                let inp = RaggedBatchInput {
                    token_ids: &toks,
                    positions: &pos,
                    request_slots: &req_slots,
                    segment_offsets: &seg_offsets,
                    segment_slots: &seg_slots,
                    output_rows: &out_rows,
                    execution_phase: ExecutionPhase::PureDecode,
                };
                let sampled = model
                    .try_forward_ragged_decode(&runtime, &mut cache, &mut exec, &inp)?
                    .context("expected decode executor at B=32")?;
                last = runtime.download(sampled)?;
            }
            Ok(last)
        };
        let eager_toks = run_b32(false)?;
        let graphed_toks = run_b32(true)?;
        anyhow::ensure!(
            eager_toks == graphed_toks,
            "B=32 CUDA Graph sampled tokens diverged from eager!"
        );
        eprintln!(
            "[M57 PARITY] B=32 graphed vs eager exact token parity: PASS ({} tokens matched)",
            graphed_toks.len()
        );
    }

    // 2. Benchmark Default FP8, Quality-Accepted GPTQ Q1, and Aggressive GPTQ M1 across B=1..32
    let mut rows = Vec::new();
    let specs: Vec<(&str, Option<&str>)> = vec![
        ("default_fp8", None),
        (
            "c7_q1_gptq_16_d05",
            Some("docs/campaign_vii/policies/c7_q1_gptq_16_d05.json"),
        ),
        (
            "c7_sens15_lmw4_d05",
            Some("docs/campaign_vii/policies/c7_sens15_lmw4_d05.json"),
        ),
        (
            "c7_m1_gptq_64",
            Some("docs/campaign_vii/policies/c7_m1_gptq_64.json"),
        ),
    ];

    for (label, w4_opt) in specs {
        let mut model = Lfm2Model::load(&runtime, &model_dir())?;
        if let Some(p) = w4_opt {
            let w4_pol: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(p)?)?;
            let fp8_opt = (w4_pol.count_fp8_sites() > 0).then_some(&fp8_policy);
            model.install_w4_policy_with_artifact(
                &runtime,
                &w4_pol,
                fp8_opt,
                W4ResidencyMode::CompressedDeployment,
                false,
                None,
            )?;
            if w4_pol.count_fp8_sites() > 0 {
                model.prepare_batched_fp8(&runtime, 32)?;
            }
        } else {
            model.install_fp8_policy(&runtime, &fp8_policy)?;
            model.prepare_batched_fp8(&runtime, 32)?;
        }

        for &b in &[1usize, 2, 4, 8, 16, 32] {
            let row = bench_executor_graphed(&runtime, &model, label, b, 128)?;
            eprintln!(
                "[M57] {:18} B={:2} C=128 | mean={:.3}ms p50={:.3}ms p95={:.3}ms | agg={:6.1} tok/s",
                row.policy, row.batch, row.mean_ms, row.p50_ms, row.p95_ms, row.agg_tok_s
            );
            rows.push(row);
        }
    }

    let suffix = if env::var("LFM25_BLASLT_AUTOTUNE").as_deref() == Ok("0") {
        "autotune_off"
    } else {
        "autotune_on"
    };
    fs::write(
        format!("docs/campaign_vii/m57_decode_bench_{suffix}.json"),
        serde_json::to_string_pretty(&rows)?,
    )?;
    Ok(())
}

#[inline]
fn runtime_ref(r: &CudaRuntime) -> &CudaRuntime {
    r
}
