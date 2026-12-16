#![allow(clippy::type_complexity)]

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::sys;
use half::bf16;
use serde::Serialize;

use crate::{
    cache::{KvPageSize, KvPrecision},
    cuda::{CudaRuntime, Fp8LinearConfig, Fp8ScaleMode},
    model::{Fp8PrecisionPolicy, RaggedBatchInput},
    ops,
    tensor::Shape,
};

use super::*;

fn model_dir() -> PathBuf {
    env::var_os("LFM25_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/LFM2.5-1.2B-Instruct"))
}

fn policy_path() -> PathBuf {
    env::var_os("LFM25_FP8_POLICY")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("docs/benchmarks/fp8/selected-policy.json"))
}

fn output_path() -> PathBuf {
    env::var_os("LFM25_M39_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("docs/campaign_vi/m39_weight_inventory.json"))
}

#[derive(Serialize)]
struct ShapeBenchmark {
    shape_key: String,
    n: usize,
    k: usize,
    params: usize,
    m_rows: usize,
    bf16_us: f64,
    bf16_logical_gb_s: f64,
    fp8_total_us: f64,
    fp8_gemm_only_us: f64,
    fp8_quant_us: f64,
    fp8_logical_gb_s: f64,
    fp8_vs_bf16_speedup: f64,
}

#[derive(Serialize)]
struct ProjectionInventoryRow {
    site: String,
    layer: Option<usize>,
    family: String,
    n: usize,
    k: usize,
    params: usize,
    decode_precision: String,
    bf16_resident_bytes: usize,
    fp8_decode_resident_bytes: usize,
    total_resident_bytes: usize,
    m1_logical_bytes_read: usize,
    bf16_m1_us: f64,
    fp8_m1_us: f64,
    active_m1_us: f64,
    active_m1_logical_gb_s: f64,
    potential_w4_bytes_saved_vs_active: usize,
    potential_w4_resident_bytes_saved_vs_bf16: usize,
}

#[derive(Serialize)]
struct FamilySummary {
    family: String,
    site_count: usize,
    fp8_site_count: usize,
    bf16_site_count: usize,
    total_params: usize,
    bf16_resident_mb: f64,
    fp8_resident_mb: f64,
    active_m1_traffic_mb: f64,
    active_m1_traffic_share_pct: f64,
    active_m1_estimated_us: f64,
    w4_g64_m1_traffic_mb: f64,
}

#[derive(Serialize)]
struct DecodeBaselineRow {
    label: String,
    precision: String,
    kv_precision: String,
    batch: usize,
    context: usize,
    graphed: bool,
    tpot_mean_ms: f64,
    tpot_p50_ms: f64,
    tpot_p95_ms: f64,
    agg_tok_s: f64,
    vram_used_mib: f64,
    vram_free_mib: f64,
}

#[derive(Serialize)]
struct M39Report {
    prefill_workspace_576_bytes: usize,
    prefill_workspace_576_mib: f64,
    effective_intermediate_size: usize,
    raw_intermediate_size: usize,
    total_linear_sites: usize,
    fp8_decode_sites: usize,
    bf16_decode_sites: usize,
    total_linear_params: usize,
    non_linear_params: usize,
    non_linear_bytes: usize,
    embedding_params: usize,
    embedding_bytes: usize,
    bf16_linear_resident_mb: f64,
    fp8_decode_extra_resident_mb: f64,
    active_m1_logical_weight_traffic_mb: f64,
    active_m1_sum_linear_us: f64,
    shape_benchmarks: Vec<ShapeBenchmark>,
    family_summaries: Vec<FamilySummary>,
    projections: Vec<ProjectionInventoryRow>,
    decode_baselines: Vec<DecodeBaselineRow>,
}

fn time_cuda_us<F>(runtime: &CudaRuntime, warmup: usize, iters: usize, mut f: F) -> Result<f64>
where
    F: FnMut() -> Result<()>,
{
    for _ in 0..warmup {
        f()?;
    }
    runtime.synchronize()?;
    let start = runtime.record_timing_event()?;
    for _ in 0..iters {
        f()?;
    }
    let end = runtime.record_timing_event()?;
    let elapsed_ms = runtime.elapsed_ms(&start, &end)?;
    Ok((elapsed_ms * 1000.0) / iters as f64)
}

fn benchmark_shape(
    runtime: &CudaRuntime,
    n: usize,
    k: usize,
    weight_bf16: &Tensor<bf16>,
    weight_fp8: &Tensor<u8>,
    m_rows: usize,
) -> Result<ShapeBenchmark> {
    let x_host: Vec<bf16> = (0..m_rows * k)
        .map(|i| bf16::from_f32(((i % 97) as f32 - 48.0) * 0.01))
        .collect();
    let x = runtime.upload(&x_host, Shape::new([m_rows, k]))?;
    let mut x_fp8 = runtime.alloc_fp8(Shape::new([m_rows, k]))?;
    let mut out = runtime.alloc_bf16(Shape::new([m_rows, n]))?;
    let act_scale = crate::precision::ScalarScale {
        clip_amax: 1.0,
        quantize_multiplier: 448.0,
        dequantize_multiplier: 1.0 / 448.0,
    };
    let w_scale = act_scale;

    let bf16_us = time_cuda_us(runtime, 25, 120, || {
        ops::linear_bf16_into(runtime, &x, weight_bf16, &mut out)
    })?;

    let fp8_total_us = time_cuda_us(runtime, 25, 120, || {
        ops::linear_fp8_e4m3_into(
            runtime, &x, weight_fp8, act_scale, w_scale, &mut x_fp8, &mut out,
        )
    })?;

    let fp8_gemm_only_us = time_cuda_us(runtime, 25, 120, || {
        unsafe {
            runtime.blaslt().linear_fp8_scaled(
                x_fp8.storage(),
                weight_fp8.storage(),
                out.storage_mut(),
                Fp8LinearConfig {
                    m: m_rows,
                    n,
                    k,
                    scale_mode: Fp8ScaleMode::Tensorwide,
                    output_scale: act_scale.dequantize_multiplier * w_scale.dequantize_multiplier,
                },
            )?;
        }
        Ok(())
    })?;

    let bf16_bytes = (n * k * 2 + m_rows * (k + n) * 2) as f64;
    let fp8_bytes = (n * k + m_rows * (k + n * 2)) as f64;
    let bf16_logical_gb_s = bf16_bytes / (bf16_us * 1e3);
    let fp8_logical_gb_s = fp8_bytes / (fp8_total_us * 1e3);

    Ok(ShapeBenchmark {
        shape_key: format!("{n}x{k}"),
        n,
        k,
        params: n * k,
        m_rows,
        bf16_us,
        bf16_logical_gb_s,
        fp8_total_us,
        fp8_gemm_only_us,
        fp8_quant_us: (fp8_total_us - fp8_gemm_only_us).max(0.0),
        fp8_logical_gb_s,
        fp8_vs_bf16_speedup: bf16_us / fp8_total_us,
    })
}

fn prefill_chunked(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    batch: usize,
    context: usize,
    kv_precision: KvPrecision,
) -> Result<BatchModelCache> {
    let page_size = KvPageSize::P16;
    let headroom = 64usize;
    let capacity = context + headroom;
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
                    execution_phase: crate::precision::ExecutionPhase::PurePrefill,
                },
            )?;
            start += len;
        }
    }
    runtime.synchronize()?;
    Ok(cache)
}

fn measure_graphed_decode(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    label: &str,
    precision_label: &str,
    kv_precision: KvPrecision,
    batch: usize,
    context: usize,
) -> Result<DecodeBaselineRow> {
    let mut cache = prefill_chunked(runtime, model, batch, context, kv_precision)?;
    let mut executor = model.new_decode_executor(runtime, batch)?;
    let request_slots: Vec<u32> = (0..batch).map(|s| s as u32).collect();
    let segment_offsets: Vec<u32> = (0..=batch).map(|s| s as u32).collect();
    let segment_slots = request_slots.clone();
    let output_rows = request_slots.clone();

    let warmup_steps = 8usize;
    let measured_steps = 24usize;
    let total_steps = 1 + warmup_steps + measured_steps;

    // Warm eager step before capture so cuBLASLt/PTX caches are hot.
    {
        let token_ids: Vec<u32> = (0..batch).map(|s| 5000 + s as u32).collect();
        let positions = vec![context as u32; batch];
        let input = RaggedBatchInput {
            token_ids: &token_ids,
            positions: &positions,
            request_slots: &request_slots,
            segment_offsets: &segment_offsets,
            segment_slots: &segment_slots,
            output_rows: &output_rows,
            execution_phase: crate::precision::ExecutionPhase::PureDecode,
        };
        ensure!(executor.eligible(&input), "decode input not graph eligible");
        cache.prepare_ragged(runtime, &input)?;
        executor.forward_prepared(model, runtime, &mut cache)?;
        runtime.synchronize()?;
    }

    let mut graph = None;
    let mut samples_ms = Vec::with_capacity(measured_steps);

    for step in 1..=total_steps {
        let token_ids: Vec<u32> = (0..batch).map(|s| 5100 + (step * 17 + s) as u32).collect();
        let positions = vec![(context + step) as u32; batch];
        let input = RaggedBatchInput {
            token_ids: &token_ids,
            positions: &positions,
            request_slots: &request_slots,
            segment_offsets: &segment_offsets,
            segment_slots: &segment_slots,
            output_rows: &output_rows,
            execution_phase: crate::precision::ExecutionPhase::PureDecode,
        };

        if step == 1 {
            cache.prepare_ragged(runtime, &input)?;
            runtime.synchronize()?;
            let stream = runtime.stream();
            stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .context("begin CUDA graph capture")?;
            let capture_res = executor.forward_prepared(model, runtime, &mut cache);
            let ended = stream.end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            );
            capture_res?;
            let captured = ended?.context("CUDA graph capture returned None")?;
            captured.launch()?;
            runtime.synchronize()?;
            graph = Some(captured);
            continue;
        }

        let start = runtime.record_timing_event()?;
        cache.prepare_ragged(runtime, &input)?;
        graph.as_ref().expect("graph captured").launch()?;
        let end = runtime.record_timing_event()?;
        if step > 1 + warmup_steps {
            samples_ms.push(runtime.elapsed_ms(&start, &end)?);
        }
    }

    let (free_b, total_b) = runtime.memory_info()?;
    let vram_used_mib = (total_b - free_b) as f64 / (1024.0 * 1024.0);
    let vram_free_mib = free_b as f64 / (1024.0 * 1024.0);

    samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = samples_ms.iter().sum::<f64>() / samples_ms.len() as f64;
    let p50 = samples_ms[samples_ms.len() / 2];
    let p95 = samples_ms[((samples_ms.len() * 95) / 100).min(samples_ms.len() - 1)];

    Ok(DecodeBaselineRow {
        label: label.to_string(),
        precision: precision_label.to_string(),
        kv_precision: match kv_precision {
            KvPrecision::Bf16 => "bf16".to_string(),
            KvPrecision::Fp8E4M3 => "fp8_e4m3".to_string(),
        },
        batch,
        context,
        graphed: true,
        tpot_mean_ms: mean,
        tpot_p50_ms: p50,
        tpot_p95_ms: p95,
        agg_tok_s: (batch as f64 * 1000.0) / mean,
        vram_used_mib,
        vram_free_mib,
    })
}

#[test]
#[ignore = "Campaign VI M39 exact weight inventory and post-Campaign-V decode baseline"]
fn m39_run_weight_inventory_and_baseline() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let mut model = Lfm2Model::load(&runtime, &model_dir())?;
    let policy: Fp8PrecisionPolicy = serde_json::from_str(&fs::read_to_string(policy_path())?)?;
    model.install_fp8_policy(&runtime, &policy)?;

    let cfg = model.config().clone();
    let pw_bytes = PrefillWorkspace::required_bytes(&cfg, 576)?;

    // 1. Collect representative weight tensors per distinct [N, K] shape for CUDA-event timing.
    let mut shape_samples: BTreeMap<(usize, usize), (&Tensor<bf16>, Tensor<u8>)> = BTreeMap::new();
    let dummy_scale = crate::precision::ScalarScale {
        clip_amax: 1.0,
        quantize_multiplier: 448.0,
        dequantize_multiplier: 1.0 / 448.0,
    };
    let mut shape_weights: Vec<&Tensor<bf16>> = Vec::new();
    for layer in &model.weights.layers {
        shape_weights.push(layer.feed_forward.gate_up.bf16_ref()?);
        shape_weights.push(layer.feed_forward.down.bf16_ref()?);
        match &layer.operator {
            OperatorWeights::Conv(c) => {
                shape_weights.push(c.input.bf16_ref()?);
                shape_weights.push(c.output.bf16_ref()?);
            }
            OperatorWeights::Attention(a) => {
                shape_weights.push(a.query.bf16_ref()?);
                shape_weights.push(a.key.bf16_ref()?);
                shape_weights.push(a.value.bf16_ref()?);
                shape_weights.push(a.output.bf16_ref()?);
            }
        }
    }
    shape_weights.push(&model.weights.embedding);
    for w_bf16 in shape_weights {
        let dims = w_bf16.dims();
        let key = (dims[0], dims[1]);
        if let std::collections::btree_map::Entry::Vacant(e) = shape_samples.entry(key) {
            let fp8 = ops::quantize_weight_e4m3(&runtime, w_bf16, dummy_scale)?;
            e.insert((w_bf16, fp8));
        }
    }

    let mut shape_benchmarks = Vec::new();
    let mut m1_timings: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();
    for (&(n, k), &(w_bf16, ref w_fp8)) in &shape_samples {
        for &m in &[1usize, 2, 4, 8, 16, 32, 64] {
            let sb = benchmark_shape(&runtime, n, k, w_bf16, w_fp8, m)?;
            if m == 1 {
                m1_timings.insert((n, k), (sb.bf16_us, sb.fp8_total_us));
            }
            shape_benchmarks.push(sb);
        }
    }

    // 2. Enumerate exact 77 linear projections + non-linear weights.
    let mut projections = Vec::with_capacity(77);
    let mut non_linear_params = model.weights.final_norm.numel();
    let mut add_proj =
        |site: String, layer: Option<usize>, family: &str, w_bf16: &Tensor<bf16>, has_fp8: bool| {
            let n = w_bf16.dims()[0];
            let k = w_bf16.dims()[1];
            let params = n * k;
            let bf16_bytes = params * 2;
            let fp8_bytes = if has_fp8 { params } else { 0 };
            let m1_bytes = if has_fp8 { params } else { params * 2 };
            let (bf16_m1_us, fp8_m1_us) = m1_timings[&(n, k)];
            let active_m1_us = if has_fp8 { fp8_m1_us } else { bf16_m1_us };
            // W4A16 g=64 symmetric: 0.5 B/param + 2 B/64 params = 0.53125 B/param.
            let w4_g64_bytes = params / 2 + (params / 64) * 2;
            projections.push(ProjectionInventoryRow {
                site,
                layer,
                family: family.to_string(),
                n,
                k,
                params,
                decode_precision: if has_fp8 { "FP8_E4M3" } else { "BF16" }.to_string(),
                bf16_resident_bytes: bf16_bytes,
                fp8_decode_resident_bytes: fp8_bytes,
                total_resident_bytes: bf16_bytes + fp8_bytes,
                m1_logical_bytes_read: m1_bytes,
                bf16_m1_us,
                fp8_m1_us,
                active_m1_us,
                active_m1_logical_gb_s: m1_bytes as f64 / (active_m1_us * 1e3),
                potential_w4_bytes_saved_vs_active: m1_bytes.saturating_sub(w4_g64_bytes),
                potential_w4_resident_bytes_saved_vs_bf16: bf16_bytes.saturating_sub(w4_g64_bytes),
            });
        };

    for (idx, layer) in model.weights.layers.iter().enumerate() {
        non_linear_params += layer.operator_norm.numel() + layer.ffn_norm.numel();
        match &layer.operator {
            OperatorWeights::Conv(c) => {
                non_linear_params += c.convolution.numel();
                add_proj(
                    format!("layers.{idx}.conv.input"),
                    Some(idx),
                    "conv.input",
                    c.input.bf16_ref()?,
                    c.input.decode_fp8.is_some(),
                );
                add_proj(
                    format!("layers.{idx}.conv.output"),
                    Some(idx),
                    "conv.output",
                    c.output.bf16_ref()?,
                    c.output.decode_fp8.is_some(),
                );
            }
            OperatorWeights::Attention(a) => {
                non_linear_params += a.query_norm.numel() + a.key_norm.numel();
                add_proj(
                    format!("layers.{idx}.attention.query"),
                    Some(idx),
                    "attention.query",
                    a.query.bf16_ref()?,
                    a.query.decode_fp8.is_some(),
                );
                add_proj(
                    format!("layers.{idx}.attention.key"),
                    Some(idx),
                    "attention.key",
                    a.key.bf16_ref()?,
                    a.key.decode_fp8.is_some(),
                );
                add_proj(
                    format!("layers.{idx}.attention.value"),
                    Some(idx),
                    "attention.value",
                    a.value.bf16_ref()?,
                    a.value.decode_fp8.is_some(),
                );
                add_proj(
                    format!("layers.{idx}.attention.output"),
                    Some(idx),
                    "attention.output",
                    a.output.bf16_ref()?,
                    a.output.decode_fp8.is_some(),
                );
            }
        }
        add_proj(
            format!("layers.{idx}.mlp.gate_up"),
            Some(idx),
            "mlp.gate_up",
            layer.feed_forward.gate_up.bf16_ref()?,
            layer.feed_forward.gate_up.decode_fp8.is_some(),
        );
        add_proj(
            format!("layers.{idx}.mlp.down"),
            Some(idx),
            "mlp.down",
            layer.feed_forward.down.bf16_ref()?,
            layer.feed_forward.down.decode_fp8.is_some(),
        );
    }
    add_proj(
        "lm_head".to_string(),
        None,
        "lm_head",
        &model.weights.embedding,
        model.weights.lm_head_decode_fp8.is_some(),
    );

    let total_m1_bytes: usize = projections.iter().map(|p| p.m1_logical_bytes_read).sum();
    let total_linear_params: usize = projections.iter().map(|p| p.params).sum();
    let total_bf16_bytes: usize = projections.iter().map(|p| p.bf16_resident_bytes).sum();
    let total_fp8_bytes: usize = projections
        .iter()
        .map(|p| p.fp8_decode_resident_bytes)
        .sum();
    let active_m1_sum_linear_us: f64 = projections.iter().map(|p| p.active_m1_us).sum();

    let mut by_family: BTreeMap<String, Vec<&ProjectionInventoryRow>> = BTreeMap::new();
    for p in &projections {
        by_family.entry(p.family.clone()).or_default().push(p);
    }
    let mut family_summaries = Vec::new();
    for (family, rows) in by_family {
        let params: usize = rows.iter().map(|r| r.params).sum();
        let bf16_b: usize = rows.iter().map(|r| r.bf16_resident_bytes).sum();
        let fp8_b: usize = rows.iter().map(|r| r.fp8_decode_resident_bytes).sum();
        let m1_b: usize = rows.iter().map(|r| r.m1_logical_bytes_read).sum();
        let active_us: f64 = rows.iter().map(|r| r.active_m1_us).sum();
        let w4_b: usize = rows
            .iter()
            .map(|r| r.params / 2 + (r.params / 64) * 2)
            .sum();
        family_summaries.push(FamilySummary {
            family,
            site_count: rows.len(),
            fp8_site_count: rows
                .iter()
                .filter(|r| r.decode_precision == "FP8_E4M3")
                .count(),
            bf16_site_count: rows.iter().filter(|r| r.decode_precision == "BF16").count(),
            total_params: params,
            bf16_resident_mb: bf16_b as f64 / 1e6,
            fp8_resident_mb: fp8_b as f64 / 1e6,
            active_m1_traffic_mb: m1_b as f64 / 1e6,
            active_m1_traffic_share_pct: (m1_b as f64 / total_m1_bytes as f64) * 100.0,
            active_m1_estimated_us: active_us,
            w4_g64_m1_traffic_mb: w4_b as f64 / 1e6,
        });
    }
    family_summaries.sort_by(|a, b| {
        b.active_m1_traffic_mb
            .partial_cmp(&a.active_m1_traffic_mb)
            .unwrap()
    });

    // Drop temporary shape fp8 samples before engine decode benchmarks to keep VRAM clean.
    drop(shape_samples);

    // 3. Engine graphed decode baseline (FP8 selected-policy + BF16 KV & FP8 KV; short B=1..32 & 8K-16K M=1).
    let mut decode_baselines = Vec::new();
    for &b in &[1usize, 2, 4, 8, 16, 32] {
        decode_baselines.push(measure_graphed_decode(
            &runtime,
            &model,
            &format!("fp8_decode_bf16kv_b{b}_c128"),
            "fp8_selected_policy",
            KvPrecision::Bf16,
            b,
            128,
        )?);
    }
    for &ctx in &[2048usize, 8192, 16384] {
        decode_baselines.push(measure_graphed_decode(
            &runtime,
            &model,
            &format!("fp8_decode_bf16kv_b1_c{ctx}"),
            "fp8_selected_policy",
            KvPrecision::Bf16,
            1,
            ctx,
        )?);
    }
    for &ctx in &[128usize, 8192, 16384] {
        decode_baselines.push(measure_graphed_decode(
            &runtime,
            &model,
            &format!("fp8_decode_fp8kv_b1_c{ctx}"),
            "fp8_selected_policy",
            KvPrecision::Fp8E4M3,
            1,
            ctx,
        )?);
    }

    // Drop FP8 model before loading BF16 reference so peak VRAM stays minimal.
    drop(model);
    let bf16_model = Lfm2Model::load(&runtime, &model_dir())?;
    for &b in &[1usize, 8, 16] {
        decode_baselines.push(measure_graphed_decode(
            &runtime,
            &bf16_model,
            &format!("bf16_ref_bf16kv_b{b}_c128"),
            "bf16_reference",
            KvPrecision::Bf16,
            b,
            128,
        )?);
    }

    let report = M39Report {
        prefill_workspace_576_bytes: pw_bytes,
        prefill_workspace_576_mib: pw_bytes as f64 / (1024.0 * 1024.0),
        effective_intermediate_size: cfg.effective_intermediate_size(),
        raw_intermediate_size: cfg.intermediate_size,
        total_linear_sites: projections.len(),
        fp8_decode_sites: projections
            .iter()
            .filter(|p| p.decode_precision == "FP8_E4M3")
            .count(),
        bf16_decode_sites: projections
            .iter()
            .filter(|p| p.decode_precision == "BF16")
            .count(),
        total_linear_params,
        non_linear_params,
        non_linear_bytes: non_linear_params * 2,
        embedding_params: bf16_model.weights.embedding.numel(),
        embedding_bytes: bf16_model.weights.embedding.numel() * 2,
        bf16_linear_resident_mb: total_bf16_bytes as f64 / 1e6,
        fp8_decode_extra_resident_mb: total_fp8_bytes as f64 / 1e6,
        active_m1_logical_weight_traffic_mb: total_m1_bytes as f64 / 1e6,
        active_m1_sum_linear_us,
        shape_benchmarks,
        family_summaries,
        projections,
        decode_baselines,
    };

    let out = output_path();
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out, serde_json::to_string_pretty(&report)?)?;

    println!(
        "M39 inventory complete: {} linear sites ({} FP8, {} BF16), active M=1 traffic = {:.2} MB, sum linear = {:.2} ms, PrefillWorkspace(576) = {:.2} MiB (eff_inter={} vs raw={})",
        report.total_linear_sites,
        report.fp8_decode_sites,
        report.bf16_decode_sites,
        report.active_m1_logical_weight_traffic_mb,
        report.active_m1_sum_linear_us / 1000.0,
        report.prefill_workspace_576_mib,
        report.effective_intermediate_size,
        report.raw_intermediate_size,
    );
    for fam in &report.family_summaries {
        println!(
            "  family {:18} sites={:2} (FP8={:2}) traffic={:6.1} MB ({:4.1}%) est={:6.1} us -> W4g64={:6.1} MB",
            fam.family,
            fam.site_count,
            fam.fp8_site_count,
            fam.active_m1_traffic_mb,
            fam.active_m1_traffic_share_pct,
            fam.active_m1_estimated_us,
            fam.w4_g64_m1_traffic_mb,
        );
    }
    for row in &report.decode_baselines {
        println!(
            "  decode {:28} B={:2} C={:5} kv={:8} mean={:5.2}ms p95={:5.2}ms tok/s={:7.1} vram={:.0}MiB",
            row.label,
            row.batch,
            row.context,
            row.kv_precision,
            row.tpot_mean_ms,
            row.tpot_p95_ms,
            row.agg_tok_s,
            row.vram_used_mib,
        );
    }
    println!("M39 JSON written to {}", Path::new(&out).display());
    Ok(())
}
