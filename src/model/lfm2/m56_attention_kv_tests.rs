#![allow(clippy::too_many_arguments)]

use std::{env, fs, path::PathBuf};

use anyhow::{Context as _, Result};
use cudarc::driver::sys;
use half::bf16;
use serde::Serialize;

use crate::{
    cache::{KvPageSize, KvPrecision, PagedKvArena},
    cuda::CudaRuntime,
    model::{Fp8PrecisionPolicy, RaggedBatchInput},
    ops,
    precision::{ExecutionPhase, W4CompressionPolicy, W4ResidencyMode},
    tensor::Shape,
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
struct AttnKernelRow {
    kv_precision: String,
    batch: usize,
    context: usize,
    splits: usize,
    mean_us: f64,
    p50_us: f64,
    logical_kv_bytes: usize,
    achieved_gb_s: f64,
    six_layers_ms: f64,
}

#[derive(Serialize)]
struct E2eLongCtxRow {
    policy: String,
    kv_precision: String,
    batch: usize,
    context: usize,
    tpot_mean_ms: f64,
    tpot_p50_ms: f64,
    agg_tok_s: f64,
    vram_used_mib: f64,
}

#[derive(Serialize)]
struct M56ProfileReport {
    kernel_matrix: Vec<AttnKernelRow>,
    e2e_matrix: Vec<E2eLongCtxRow>,
}

fn bench_isolated_attention(
    runtime: &CudaRuntime,
    kv_precision: KvPrecision,
    batch: usize,
    context: usize,
    splits_override: Option<usize>,
) -> Result<AttnKernelRow> {
    let page_size = KvPageSize::P16;
    let pages_per_seq = context.div_ceil(page_size.value());
    let total_pages = batch * pages_per_seq;
    // Allocate a 64 MiB flush buffer to ensure cold L2 when total KV < 32 MiB
    let flush_elems = 32 * 1024 * 1024;
    let flush_a = runtime.zeros::<bf16>(Shape::new([flush_elems]))?;
    let mut flush_b = runtime.zeros::<bf16>(Shape::new([flush_elems]))?;

    let mut arena =
        PagedKvArena::new_with_precision(runtime, total_pages, page_size, kv_precision)?;
    // Initialize KV arena with synthetic non-zero values via a single kv write or zeroed pages
    let mut block_tables_host = vec![0u32; batch * pages_per_seq];
    for b in 0..batch {
        for p in 0..pages_per_seq {
            block_tables_host[b * pages_per_seq + p] = (b * pages_per_seq + p) as u32;
        }
    }
    let block_tables = runtime.upload(&block_tables_host, Shape::new([batch, pages_per_seq]))?;
    let req_slots_host: Vec<u32> = (0..batch as u32).collect();
    let req_slots = runtime.upload(&req_slots_host, Shape::new([batch]))?;
    let pos_host = vec![(context - 1) as u32; batch];
    let positions = runtime.upload(&pos_host, Shape::new([batch]))?;
    let q_host = vec![bf16::from_f32(0.05); batch * 32 * 64];
    let query = runtime.upload(&q_host, Shape::new([batch, 32, 64]))?;
    let mut output = runtime.zeros::<bf16>(Shape::new([batch, 32, 64]))?;

    let splits = splits_override
        .unwrap_or_else(|| ops::splitk_decode_splits(batch, context, page_size.value()));
    let mut partials = runtime.zeros::<f32>(Shape::new([
        (batch * 32 * splits.max(2) * 66).max(32 * 32 * 66)
    ]))?;
    let _ = &mut arena;

    let run_once = |out: &mut Tensor<bf16>, part: &mut Tensor<f32>| -> Result<()> {
        let inp = ops::FastRaggedAttentionInput {
            query: &query,
            arena: &arena,
            block_tables: &block_tables,
            block_table_stride: pages_per_seq,
            request_slots: &req_slots,
            position_ids: &positions,
        };
        if splits > 1 {
            ops::paged_ragged_attention_splitk_lfm2_bf16_into(runtime, inp, part, splits, out)
        } else {
            ops::paged_ragged_attention_fast_lfm2_bf16_into(runtime, inp, out)
        }
    };

    for _ in 0..4 {
        run_once(&mut output, &mut partials)?;
    }
    runtime.synchronize()?;

    let mut samples_us = Vec::with_capacity(20);
    for _ in 0..20 {
        // Flush L2 cache (64 MiB D2D copy) before timing each cold-DRAM KV scan!
        runtime
            .stream()
            .memcpy_dtod(flush_a.storage(), flush_b.storage_mut())?;
        let s = runtime.record_timing_event()?;
        run_once(&mut output, &mut partials)?;
        let e = runtime.record_timing_event()?;
        samples_us.push(runtime.elapsed_ms(&s, &e)? * 1000.0);
    }
    samples_us.sort_by(|a, b| a.total_cmp(b));
    let mean_us = samples_us.iter().sum::<f64>() / samples_us.len() as f64;
    let p50_us = samples_us[samples_us.len() / 2];

    let bytes_per_tok_layer = if kv_precision.is_fp8() {
        // 8 heads * 64 dims * 2 (K+V) * 1B + 8 heads * 2 (K+V) * 4B scales = 1024 + 64 = 1088 B
        1088usize
    } else {
        // 8 heads * 64 dims * 2 (K+V) * 2B = 2048 B
        2048usize
    };
    let logical_kv_bytes = batch * context * bytes_per_tok_layer;
    let achieved_gb_s = (logical_kv_bytes as f64) / (mean_us * 1e3);

    Ok(AttnKernelRow {
        kv_precision: if kv_precision.is_fp8() { "fp8" } else { "bf16" }.into(),
        batch,
        context,
        splits,
        mean_us,
        p50_us,
        logical_kv_bytes,
        achieved_gb_s,
        six_layers_ms: mean_us * 6.0 / 1000.0,
    })
}

fn bench_e2e_long_ctx(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    policy: &str,
    kv_precision: KvPrecision,
    batch: usize,
    context: usize,
) -> Result<E2eLongCtxRow> {
    let page_size = KvPageSize::P16;
    let pages_per_seq = (context + 64).div_ceil(page_size.value());
    let max_batch_toks = (batch * 128).clamp(batch, 512);
    let mut cache = model.new_batch_cache_with_precision(
        runtime,
        batch,
        max_batch_toks,
        batch * pages_per_seq,
        page_size,
        kv_precision,
    )?;
    for slot in 0..batch {
        cache.reserve(slot, context + 48)?;
    }

    // Fast synthetic KV population via chunked prefill
    let chunk_toks = (max_batch_toks / batch).max(1);
    let mut pos_cur = 0usize;
    while pos_cur < context {
        let len = (context - pos_cur).min(chunk_toks);
        let mut token_ids = Vec::with_capacity(batch * len);
        let mut positions = Vec::with_capacity(batch * len);
        let mut request_slots = Vec::with_capacity(batch * len);
        let mut segment_offsets = Vec::with_capacity(batch + 1);
        let mut segment_slots = Vec::with_capacity(batch);
        let mut output_rows = Vec::with_capacity(batch);
        segment_offsets.push(0u32);
        for slot in 0..batch {
            for p in pos_cur..(pos_cur + len) {
                token_ids.push(((p * 17 + slot * 31 + 5) % 30000) as u32 + 10);
                positions.push(p as u32);
                request_slots.push(slot as u32);
            }
            segment_offsets.push(token_ids.len() as u32);
            segment_slots.push(slot as u32);
            output_rows.push((token_ids.len() - 1) as u32);
        }
        model.forward_ragged_batch_no_logits(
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
        pos_cur += len;
    }

    let mut executor = model.new_decode_executor(runtime, batch)?;
    let req_slots: Vec<u32> = (0..batch as u32).collect();
    let seg_slots = req_slots.clone();
    let seg_offsets: Vec<u32> = (0..=batch as u32).collect();
    let out_rows: Vec<u32> = (0..batch as u32).collect();
    let mut graph = None;
    let mut samples = Vec::with_capacity(24);
    for step in 1..=30usize {
        let toks: Vec<u32> = (0..batch).map(|s| 5100 + (step * 17 + s) as u32).collect();
        let pos = vec![(context + step - 1) as u32; batch];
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
        if step > 6 {
            samples.push(runtime.elapsed_ms(&s, &e)?);
        }
    }
    let (free_b, total_b) = runtime.memory_info()?;
    samples.sort_by(|a, b| a.total_cmp(b));
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let p50 = samples[samples.len() / 2];

    Ok(E2eLongCtxRow {
        policy: policy.into(),
        kv_precision: if kv_precision.is_fp8() { "fp8" } else { "bf16" }.into(),
        batch,
        context,
        tpot_mean_ms: mean,
        tpot_p50_ms: p50,
        agg_tok_s: (batch as f64 * 1000.0) / mean,
        vram_used_mib: (total_b - free_b) as f64 / (1024.0 * 1024.0),
    })
}

#[test]
#[ignore = "M56 cold-L2 attention kernel and long-context E2E profiling up to C=32768"]
fn m56_long_context_attention_profile() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let mut kernel_matrix = Vec::new();

    eprintln!("=== M56.1 Cold-L2 Isolated Attention Kernel Roofline ===");
    for &kv in &[KvPrecision::Bf16, KvPrecision::Fp8E4M3] {
        for &(b, c) in &[
            (1usize, 128usize),
            (1, 512),
            (1, 2048),
            (1, 4096),
            (1, 8192),
            (1, 16384),
            (1, 32768),
            (4, 2048),
            (4, 8192),
            (4, 16384),
            (8, 2048),
            (8, 8192),
            (16, 512),
            (16, 2048),
            (16, 4096),
        ] {
            let row = bench_isolated_attention(&runtime, kv, b, c, None)?;
            eprintln!(
                "  kv={:4} B={:2} C={:5} splits={:2} | mean={:7.1}us (6L={:.3}ms) | KV={:6.2}MiB | BW={:5.1} GB/s",
                row.kv_precision,
                row.batch,
                row.context,
                row.splits,
                row.mean_us,
                row.six_layers_ms,
                row.logical_kv_bytes as f64 / (1024.0 * 1024.0),
                row.achieved_gb_s
            );
            kernel_matrix.push(row);
        }
    }

    // Also test split-K sensitivity for FP8 KV at B=1 C=4096..32768 and B=4 C=8192
    eprintln!("=== M56.2 Split-K Sweep on FP8 & BF16 KV (B=1 C=8192/16384/32768) ===");
    for &kv in &[KvPrecision::Bf16, KvPrecision::Fp8E4M3] {
        for &c in &[8192usize, 16384, 32768] {
            for &sp in &[8usize, 16, 32] {
                let row = bench_isolated_attention(&runtime, kv, 1, c, Some(sp))?;
                eprintln!(
                    "  sweep kv={:4} B=1 C={:5} splits={:2} | mean={:7.1}us (6L={:.3}ms) | BW={:5.1} GB/s",
                    row.kv_precision,
                    row.context,
                    row.splits,
                    row.mean_us,
                    row.six_layers_ms,
                    row.achieved_gb_s
                );
            }
        }
    }

    // E2E long-context matrix across Default FP8, Quality-Accepted GPTQ Q1, and Aggressive GPTQ M1
    let mut e2e_matrix = Vec::new();
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;

    eprintln!("=== M56.3 Full-Model Long-Context E2E Decode (C=128..32768) ===");
    let model_specs: Vec<(&str, Option<&str>)> = vec![
        ("default_fp8", None),
        (
            "c7_q1_gptq_16_d05",
            Some("docs/campaign_vii/policies/c7_q1_gptq_16_d05.json"),
        ),
        (
            "c7_m1_gptq_64",
            Some("docs/campaign_vii/policies/c7_m1_gptq_64.json"),
        ),
    ];

    for (label, w4_path_opt) in model_specs {
        let mut model = Lfm2Model::load(&runtime, &model_dir())?;
        if let Some(p) = w4_path_opt {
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
        } else {
            model.install_fp8_policy(&runtime, &fp8_policy)?;
            model.prepare_batched_fp8(&runtime, 16)?;
        }

        for &(kv, b, c) in &[
            (KvPrecision::Bf16, 1usize, 128usize),
            (KvPrecision::Bf16, 1, 2048),
            (KvPrecision::Bf16, 1, 8192),
            (KvPrecision::Bf16, 1, 16384),
            (KvPrecision::Bf16, 1, 32768),
            (KvPrecision::Fp8E4M3, 1, 8192),
            (KvPrecision::Fp8E4M3, 1, 16384),
            (KvPrecision::Fp8E4M3, 1, 32768),
            (KvPrecision::Bf16, 8, 2048),
            (KvPrecision::Fp8E4M3, 8, 8192),
        ] {
            let row = bench_e2e_long_ctx(&runtime, &model, label, kv, b, c)?;
            eprintln!(
                "  E2E {:18} kv={:4} B={:2} C={:5} | mean={:.3}ms p50={:.3}ms tok/s={:6.1} | VRAM={:.0}MiB",
                row.policy,
                row.kv_precision,
                row.batch,
                row.context,
                row.tpot_mean_ms,
                row.tpot_p50_ms,
                row.agg_tok_s,
                row.vram_used_mib
            );
            e2e_matrix.push(row);
        }
    }

    let report = M56ProfileReport {
        kernel_matrix,
        e2e_matrix,
    };
    fs::write(
        "docs/campaign_vii/m56_attention_kv_profile.json",
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(())
}
