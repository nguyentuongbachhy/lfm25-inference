use std::{env, fs, path::PathBuf};

use anyhow::{Context as _, Result};
use serde::Serialize;

use crate::{
    cache::{KvPageSize, KvPrecision},
    cuda::CudaRuntime,
    model::{Fp8PrecisionPolicy, RaggedBatchInput},
    precision::{ExecutionPhase, W4ResidencyMode},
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
    kv: String,
    graph_entries: usize,
    graph_clock: u64,
    samples_ms: Vec<f64>,
    vram_mib: f64,
    model_mib: f64,
    mean_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    agg_tok_s: f64,
}

fn bench_executor(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    policy: &str,
    batch: usize,
    context: usize,
    kv: KvPrecision,
    graphs: bool,
) -> Result<(M57DecodeRow, Vec<u32>)> {
    let resolved = model.resolve_step_precision(ExecutionPhase::PureDecode, batch);
    assert_eq!(
        resolved.fp8_bank == crate::precision::ActiveFp8Bank::Decode,
        policy != "bf16"
    );
    assert_eq!(
        resolved.w4_enabled,
        matches!(policy, "q1" | "retained_q1" | "m1")
    );
    let page_size = KvPageSize::P16;
    let pages_per_seq = (context + 64).div_ceil(page_size.value());
    let mut cache = model.new_batch_cache_with_precision(
        runtime,
        batch,
        batch.max(128),
        batch * pages_per_seq,
        page_size,
        kv,
    )?;
    for slot in 0..batch {
        cache.reserve(slot, context + 48)?;
    }
    cache.prime_context(runtime, batch, context)?;

    let mut executor = model.new_decode_executor(runtime, batch)?;
    executor.set_cuda_graphs_enabled_for_test(graphs);
    let mut outputs = Vec::new();
    let req_slots: Vec<u32> = (0..batch as u32).collect();
    let seg_slots = req_slots.clone();
    let seg_offsets: Vec<u32> = (0..=batch as u32).collect();
    let out_rows: Vec<u32> = (0..batch as u32).collect();

    let mut samples = Vec::with_capacity(24);
    for step in 0..16usize {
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

        let e = runtime.record_timing_event()?;
        let ms = runtime.elapsed_ms(&s, &e)?;
        outputs.extend(runtime.download(sampled)?);
        if step >= 4 {
            samples.push(ms);
        }
    }
    let samples_ms = samples.clone();
    samples.sort_by(|a, b| a.total_cmp(b));
    let mean_ms = samples.iter().sum::<f64>() / samples.len() as f64;
    let p50_ms = samples[samples.len() / 2];
    let p95_ms = samples[((samples.len() * 95) / 100).min(samples.len() - 1)];
    let (free, total) = runtime.memory_info()?;
    let (graph_entries, graph_clock) = executor.graph_stats();
    Ok((
        M57DecodeRow {
            kv: if kv.is_fp8() { "fp8" } else { "bf16" }.into(),
            graph_entries,
            graph_clock,
            samples_ms,
            vram_mib: (total - free) as f64 / 1048576.0,
            model_mib: model.resident_weight_bytes() as f64 / 1048576.0,
            policy: policy.into(),
            batch,
            context,
            mean_ms,
            p50_ms,
            p95_ms,
            agg_tok_s: (batch as f64 * 1000.0) / mean_ms,
        },
        outputs,
    ))
}

// Zero-filled, mapped KV and fixed teacher tokens isolate step cost. M56 also
// populates the cache through real chunked prefill for representative cases.
#[test]
#[ignore = "M59 bounded production decode grid, eager parity and graph eviction"]
fn m57_execution_planning_verify_and_bench() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let fp8: Fp8PrecisionPolicy = serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;
    let mut rows = Vec::new();
    let mut skips = Vec::new();
    for label in ["default", "q1", "m1", "retained_q1", "bf16"] {
        let mut model = Lfm2Model::load(&runtime, &model_dir())?;
        if label == "default" {
            model.install_fp8_policy(&runtime, &fp8)?;
            exercise_eviction(&runtime, &model)?;
        } else if label != "bf16" {
            let name = if label == "m1" {
                "c7_m1_gptq_64"
            } else {
                "c7_q1_gptq_16_d05"
            };
            let pol = serde_json::from_str(&fs::read_to_string(format!(
                "docs/campaign_vii/policies/{name}.json"
            ))?)?;
            let mode = if label == "retained_q1" {
                W4ResidencyMode::RetainBf16Reference
            } else {
                W4ResidencyMode::CompressedDeployment
            };
            model.install_w4_policy(&runtime, &pol, Some(&fp8), mode, false)?;
        }
        for kv in [KvPrecision::Bf16, KvPrecision::Fp8E4M3] {
            for b in [1usize, 2, 4, 8, 16, 32, 64] {
                for c in [128usize, 512, 2048, 4096, 8192, 16384, 32768] {
                    let required = b * (c + 64) * if kv.is_fp8() { 6912 } else { 12288 };
                    let (free, total) = runtime.memory_info()?;
                    if required + total / 10 + (512 << 20) > free {
                        skips.push((label, kv.is_fp8(), b, c, required, free));
                        continue;
                    }
                    let (auto, tokens) = bench_executor(&runtime, &model, label, b, c, kv, true)?;
                    if b <= 16 && c < 32768 {
                        anyhow::ensure!(
                            auto.graph_entries > 0 && auto.graph_clock > 16,
                            "graph not captured {label} b{b} c{c}"
                        );
                        let (eager, expected) =
                            bench_executor(&runtime, &model, label, b, c, kv, false)?;
                        anyhow::ensure!(
                            tokens == expected,
                            "sample parity failure {label} b{b} c{c}"
                        );
                        rows.push(eager);
                    }
                    rows.push(auto);
                }
            }
            eprintln!(
                "grid {label} kv={kv:?} measured={} skipped={}",
                rows.len(),
                skips.len()
            );
            fs::write(
                "docs/campaign_vii/verification/decode.json",
                serde_json::to_vec(&(&rows, &skips))?,
            )?;
        }
    }
    Ok(())
}

fn exercise_eviction(rt: &CudaRuntime, model: &Lfm2Model) -> Result<()> {
    let mut exec = model.new_decode_executor(rt, 1)?;
    let mut reference = Vec::new();
    for generation in 0..52 {
        let mut cache = model.new_batch_cache(rt, 1, 1, 16, KvPageSize::P16)?;
        cache.reserve(0, 140)?;
        cache.prime_context(rt, 1, 128)?;
        let mut got = Vec::new();
        for pos in [128, 129] {
            let inp = RaggedBatchInput {
                token_ids: &[1250],
                positions: &[pos],
                request_slots: &[0],
                segment_offsets: &[0, 1],
                segment_slots: &[0],
                output_rows: &[0],
                execution_phase: ExecutionPhase::PureDecode,
            };
            let tokens = model
                .try_forward_ragged_decode(rt, &mut cache, &mut exec, &inp)?
                .context("missing decode")?;
            got.extend(rt.download(tokens)?);
        }
        if generation == 0 {
            reference = got.clone();
        }
        assert_eq!(reference, got);
        assert_eq!(exec.graph_stats().0, (generation + 1).min(48));
    }
    eprintln!("graph eviction verified across 52 cache identities");
    Ok(())
}
