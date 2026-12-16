use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context as _, Result, ensure};
use half::bf16;
use serde::Serialize;

use crate::{
    cache::KvPageSize,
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

fn output_dir() -> PathBuf {
    env::var_os("LFM25_M31_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("docs/campaign_v"))
}

fn make_token(bos: u32, seq_id: usize, pos: usize) -> u32 {
    if pos == 0 {
        bos
    } else {
        100u32 + (((seq_id * 1009 + pos) * 17 + 43) % 5000) as u32
    }
}

struct BuiltRagged {
    token_ids: Vec<u32>,
    positions: Vec<u32>,
    request_slots: Vec<u32>,
    segment_offsets: Vec<u32>,
    segment_slots: Vec<u32>,
    output_rows: Vec<u32>,
}

impl BuiltRagged {
    fn as_input(&self) -> RaggedBatchInput<'_> {
        let mut has_multi = false;
        let mut has_single_gt0 = false;
        for w in self.segment_offsets.windows(2) {
            let s = w[0] as usize;
            let len = (w[1] - w[0]) as usize;
            if len > 1 {
                has_multi = true;
            } else if len == 1 && self.positions[s] > 0 {
                has_single_gt0 = true;
            }
        }
        let execution_phase = match (has_multi, has_single_gt0) {
            (true, true) => crate::precision::ExecutionPhase::MixedPrefillDecode,
            (false, true) => crate::precision::ExecutionPhase::PureDecode,
            _ => crate::precision::ExecutionPhase::PurePrefill,
        };
        RaggedBatchInput {
            token_ids: &self.token_ids,
            positions: &self.positions,
            request_slots: &self.request_slots,
            segment_offsets: &self.segment_offsets,
            segment_slots: &self.segment_slots,
            output_rows: &self.output_rows,
            execution_phase,
        }
    }
}

/// Segments are `(slot, start_pos, num_tokens)`.
fn build_segments(bos: u32, segments: &[(usize, usize, usize)]) -> BuiltRagged {
    let total: usize = segments.iter().map(|s| s.2).sum();
    let mut token_ids = Vec::with_capacity(total);
    let mut positions = Vec::with_capacity(total);
    let mut request_slots = Vec::with_capacity(total);
    let mut segment_offsets = Vec::with_capacity(segments.len() + 1);
    let mut segment_slots = Vec::with_capacity(segments.len());
    let mut output_rows = Vec::with_capacity(segments.len());
    segment_offsets.push(0u32);
    for &(slot, start_pos, len) in segments {
        for offset in 0..len {
            let pos = start_pos + offset;
            token_ids.push(make_token(bos, slot, pos));
            positions.push(pos as u32);
            request_slots.push(slot as u32);
        }
        segment_offsets.push(token_ids.len() as u32);
        segment_slots.push(slot as u32);
        output_rows.push((token_ids.len() - 1) as u32);
    }
    BuiltRagged {
        token_ids,
        positions,
        request_slots,
        segment_offsets,
        segment_slots,
        output_rows,
    }
}

#[derive(Debug, Serialize)]
struct WorkloadResult {
    category: String,
    name: String,
    total_tokens: usize,
    num_segments: usize,
    gpu_ms_mean: f64,
    gpu_ms_min: f64,
    gpu_ms_max: f64,
    wall_ms_mean: f64,
    tokens_per_sec: f64,
    bf16_pool_hits_per_step: f64,
    bf16_pool_misses_per_step: f64,
    bf16_pool_dropped_elem_per_step: f64,
    bf16_pool_frag_mib_per_step: f64,
    free_vram_before_mib: f64,
    free_vram_after_mib: f64,
}

#[derive(Debug, Serialize)]
struct Fp8LeakCheck {
    scenario: String,
    token_count: usize,
    maximum_fp8_batch: usize,
    max_abs_diff: f32,
    bit_diffs: usize,
    vocab_size: usize,
    leaked_decode_fp8: bool,
}

#[derive(Debug, Serialize)]
struct AttributionResult {
    name: String,
    total_tokens: usize,
    num_segments: usize,
    attention_path: String,
    total_gpu_ms: f64,
    total_wall_ms: f64,
    sum_components_ms: f64,
    other_gpu_ms: f64,
    cpu_overhead_ms: f64,
    bf16_pool_hits: u64,
    bf16_pool_misses: u64,
    bf16_pool_dropped_elements: u64,
    bf16_pool_frag_mib: f64,
    components_ms: BTreeMap<String, f64>,
    components_pct: BTreeMap<String, f64>,
}

#[derive(Debug, Serialize)]
struct GemmRooflineRow {
    shape_name: String,
    m: usize,
    n: usize,
    k: usize,
    bf16_us: f64,
    bf16_tflops: f64,
    bf16_gb_s: f64,
    fp8_gemm_us: f64,
    fp8_gemm_tflops: f64,
    fp8_quant_us: f64,
    fp8_total_us: f64,
    fp8_total_tflops: f64,
    fp8_vs_bf16_speedup: f64,
}

fn free_vram_mib(runtime: &CudaRuntime) -> Result<f64> {
    let (free, _total) = runtime.memory_info()?;
    Ok(free as f64 / (1024.0 * 1024.0))
}

fn measure_ragged_once(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    cache: &mut BatchModelCache,
    built: &BuiltRagged,
) -> Result<(f64, f64, u64, u64, u64, u64)> {
    runtime.synchronize()?;
    let before = runtime.bf16_pool_stats();
    let wall_start = Instant::now();
    let start_ev = runtime.record_timing_event()?;
    let _logits = model.forward_ragged_batch(runtime, cache, built.as_input())?;
    let end_ev = runtime.record_timing_event()?;
    let gpu_ms = runtime.elapsed_ms(&start_ev, &end_ev)?;
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    let after = runtime.bf16_pool_stats();
    Ok((
        gpu_ms,
        wall_ms,
        after.hits.saturating_sub(before.hits),
        after.misses.saturating_sub(before.misses),
        after
            .dropped_elements
            .saturating_sub(before.dropped_elements),
        after
            .internal_fragment_elements
            .saturating_sub(before.internal_fragment_elements),
    ))
}

fn run_attributed_forward_prepared(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    cache: &mut BatchModelCache,
    built: &BuiltRagged,
) -> Result<AttributionResult> {
    let before_pool = runtime.bf16_pool_stats();
    runtime.synchronize()?;
    let wall_start = Instant::now();
    let total_start = runtime.record_timing_event()?;

    // 1. Metadata preparation
    let meta_s = runtime.record_timing_event()?;
    cache.prepare_ragged(runtime, &built.as_input())?;
    let meta_e = runtime.record_timing_event()?;

    let token_count = cache.gpu_batch.token_ids().numel();
    let precision = model.resolve_step_precision(cache.execution_phase, token_count);
    let metadata = &cache.gpu_batch;

    let mut spans: Vec<(
        &'static str,
        crate::cuda::TimingEvent,
        crate::cuda::TimingEvent,
    )> = Vec::with_capacity(256);
    spans.push(("metadata_prepare", meta_s, meta_e));

    macro_rules! timed {
        ($label:expr, $body:expr) => {{
            let s = runtime.record_timing_event()?;
            let res = $body;
            let e = runtime.record_timing_event()?;
            spans.push(($label, s, e));
            res
        }};
    }

    let mut hidden = timed!(
        "embedding",
        ops::embedding_bf16(runtime, metadata.token_ids(), &model.weights.embedding)?
    );
    let mut normalized = timed!(
        "rms_norm_residual",
        ops::rms_norm_bf16(
            runtime,
            &hidden,
            &model.weights.layers[0].operator_norm,
            model.config.norm_eps,
        )?
    );

    let mut attn_path_label = String::from("none");

    for layer in 0..model.config.num_hidden_layers {
        let weights = &model.weights.layers[layer];
        let operator_output = match (&weights.operator, &mut cache.layers[layer]) {
            (OperatorWeights::Attention(operator), BatchLayerCache::Attention(arena)) => {
                let num_tokens = normalized.dims()[0];
                let (mut query, mut key, value) = timed!("attn_qkv_gemm", {
                    let q = linear_dispatch(runtime, &normalized, &operator.query, precision)?
                        .reshape(Shape::new([num_tokens, 32, 64]))?;
                    let k = linear_dispatch(runtime, &normalized, &operator.key, precision)?
                        .reshape(Shape::new([num_tokens, 8, 64]))?;
                    let v = linear_dispatch(runtime, &normalized, &operator.value, precision)?
                        .reshape(Shape::new([num_tokens, 8, 64]))?;
                    (q, k, v)
                });
                query = timed!(
                    "attn_qk_norm_rope",
                    ops::rms_norm_bf16(
                        runtime,
                        &query,
                        &operator.query_norm,
                        model.config.norm_eps
                    )?
                );
                key = timed!(
                    "attn_qk_norm_rope",
                    ops::rms_norm_bf16(runtime, &key, &operator.key_norm, model.config.norm_eps)?
                );
                timed!(
                    "attn_qk_norm_rope",
                    ops::rope_qk_bf16_inplace(
                        runtime,
                        &mut query,
                        &mut key,
                        &model.inv_freq,
                        metadata.positions(),
                    )?
                );
                timed!(
                    "attn_kv_write",
                    arena.write_lfm2(runtime, &key, &value, metadata.physical_slots())?
                );
                let attended = if cache.is_contiguous_prefill {
                    attn_path_label = "contiguous_flash".to_string();
                    timed!(
                        "attn_core",
                        ops::prefill_attention_lfm2_bf16(runtime, &query, &key, &value)?
                    )
                } else if cache.is_segmented_prefill
                    && ops::prefill_dispatch::flash_prefill_enabled()
                {
                    attn_path_label = "segmented_flash".to_string();
                    timed!(
                        "attn_core",
                        ops::segmented_prefill_attention_lfm2_bf16(
                            runtime,
                            &query,
                            &key,
                            &value,
                            metadata.segment_offsets(),
                            metadata.segment_offsets().numel() - 1,
                            cache.max_segment_tokens,
                        )?
                    )
                } else {
                    attn_path_label = "hybrid_ragged_scalar".to_string();
                    timed!(
                        "attn_core",
                        ops::hybrid_ragged_attention_lfm2_bf16(
                            runtime,
                            ops::HybridRaggedAttentionInput {
                                query: &query,
                                current_key: &key,
                                current_value: &value,
                                arena,
                                block_tables: metadata.block_tables(),
                                block_table_stride: metadata.block_table_stride(),
                                request_slots: metadata.request_slots(),
                                position_ids: metadata.positions(),
                                segment_offsets: metadata.segment_offsets(),
                            },
                        )?
                    )
                }
                .reshape(Shape::new([num_tokens, model.config.hidden_size]))?;
                timed!(
                    "attn_out_gemm",
                    linear_dispatch(runtime, &attended, &operator.output, precision)?
                )
            }
            (OperatorWeights::Conv(operator), BatchLayerCache::Conv(states)) => {
                let projected = timed!(
                    "conv_in_gemm",
                    linear_dispatch(runtime, &normalized, &operator.input, precision)?
                );
                let mixed = timed!(
                    "conv_kernel",
                    ops::short_conv_segmented_lfm2_bf16(
                        runtime,
                        &projected,
                        &operator.convolution,
                        states,
                        metadata.segment_offsets(),
                        metadata.segment_slots(),
                    )?
                );
                timed!(
                    "conv_out_gemm",
                    linear_dispatch(runtime, &mixed, &operator.output, precision)?
                )
            }
            _ => anyhow::bail!("layer type mismatch"),
        };

        let (post_operator, ffn_input) = timed!(
            "rms_norm_residual",
            ops::residual_rms_norm_bf16(
                runtime,
                &hidden,
                &operator_output,
                &weights.ffn_norm,
                model.config.norm_eps,
            )?
        );
        let gate_up = timed!(
            "mlp_gate_up_gemm",
            linear_dispatch(
                runtime,
                &ffn_input,
                &weights.feed_forward.gate_up,
                precision
            )?
        );
        let activated = timed!("mlp_swiglu", ops::silu_mul_packed_bf16(runtime, &gate_up)?);
        let ffn_output = timed!(
            "mlp_down_gemm",
            linear_dispatch(runtime, &activated, &weights.feed_forward.down, precision)?
        );
        let next_norm = if layer + 1 < model.config.num_hidden_layers {
            &model.weights.layers[layer + 1].operator_norm
        } else {
            &model.weights.final_norm
        };
        (hidden, normalized) = timed!(
            "rms_norm_residual",
            ops::residual_rms_norm_bf16(
                runtime,
                &post_operator,
                &ffn_output,
                next_norm,
                model.config.norm_eps,
            )?
        );
    }

    let logits_input = timed!(
        "gather_rows",
        ops::gather_rows_bf16(runtime, &normalized, metadata.output_rows())?
    );
    let _logits = timed!(
        "lm_head",
        match model.weights.lm_head_fp8_for_bank(precision.fp8_bank) {
            Some(fp8) => ops::linear_fp8_e4m3(
                runtime,
                &logits_input,
                &fp8.data,
                fp8.activation_scale,
                fp8.weight_scale,
            )?,
            _ => ops::linear_bf16(runtime, &logits_input, &model.weights.embedding)?,
        }
    );

    let total_end = runtime.record_timing_event()?;
    let total_gpu_ms = runtime.elapsed_ms(&total_start, &total_end)?;
    let total_wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    let after_pool = runtime.bf16_pool_stats();

    let mut components_ms: BTreeMap<String, f64> = BTreeMap::new();
    for (label, s, e) in spans {
        let ms = runtime.elapsed_ms(&s, &e)?;
        *components_ms.entry(label.to_string()).or_insert(0.0) += ms;
    }
    let sum_components_ms: f64 = components_ms.values().sum();
    let mut components_pct: BTreeMap<String, f64> = BTreeMap::new();
    for (k, v) in &components_ms {
        components_pct.insert(
            k.clone(),
            if total_gpu_ms > 0.0 {
                v * 100.0 / total_gpu_ms
            } else {
                0.0
            },
        );
    }

    Ok(AttributionResult {
        name: String::new(),
        total_tokens: token_count,
        num_segments: built.segment_slots.len(),
        attention_path: attn_path_label,
        total_gpu_ms,
        total_wall_ms,
        sum_components_ms,
        other_gpu_ms: (total_gpu_ms - sum_components_ms).max(0.0),
        cpu_overhead_ms: (total_wall_ms - total_gpu_ms).max(0.0),
        bf16_pool_hits: after_pool.hits.saturating_sub(before_pool.hits),
        bf16_pool_misses: after_pool.misses.saturating_sub(before_pool.misses),
        bf16_pool_dropped_elements: after_pool
            .dropped_elements
            .saturating_sub(before_pool.dropped_elements),
        bf16_pool_frag_mib: after_pool
            .internal_fragment_elements
            .saturating_sub(before_pool.internal_fragment_elements)
            as f64
            * 2.0
            / (1024.0 * 1024.0),
        components_ms,
        components_pct,
    })
}

fn load_model_bf16_and_fp8(runtime: &CudaRuntime) -> Result<Lfm2Model> {
    let mut model = Lfm2Model::load(runtime, &model_dir())?;
    let bytes = fs::read(policy_path()).context("failed to read selected FP8 policy")?;
    let policy: Fp8PrecisionPolicy = serde_json::from_slice(&bytes)?;
    let enabled = model.install_fp8_policy(runtime, &policy)?;
    ensure!(enabled > 0, "FP8 policy must enable >= 1 site");
    model.prepare_batched_fp8(runtime, 64)?;
    Ok(model)
}

#[test]
#[ignore]
fn m31_run_all_baseline_measurements() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let mut model = load_model_bf16_and_fp8(&runtime)?;
    let bos = model.config().bos_token_id;
    let out_dir = output_dir();
    fs::create_dir_all(&out_dir)?;

    // ------------------------------------------------------------------------
    // 1. Explicit verification of silent decode-FP8 leak into prefill/mixed
    // ------------------------------------------------------------------------
    let mut fp8_leak_checks = Vec::new();
    {
        let mut cache = model.new_batch_cache(&runtime, 16, 512, 256, KvPageSize::P16)?;
        for (scenario, segs) in [
            ("pure_prefill_32", vec![(0, 0, 32)]),
            (
                "mixed_1x32_prefill_plus_8x1_decode",
                vec![
                    (0, 0, 32),
                    (1, 32, 1),
                    (2, 32, 1),
                    (3, 32, 1),
                    (4, 32, 1),
                    (5, 32, 1),
                    (6, 32, 1),
                    (7, 32, 1),
                    (8, 32, 1),
                ],
            ),
        ] {
            for s in 0..9 {
                let _ = cache.release(&runtime, s);
                cache.reserve(s, 128)?;
            }
            // Prime decode slots 1..9 with 32 tokens if mixed
            if segs.len() > 1 {
                let prime = build_segments(bos, &(1..=8).map(|s| (s, 0, 32)).collect::<Vec<_>>());
                let _ = model.forward_ragged_batch(&runtime, &mut cache, prime.as_input())?;
                runtime.synchronize()?;
            }
            let built = build_segments(bos, &segs);
            model.set_decode_fp8_enabled(false)?;
            let bf16_logits = model.forward_ragged_batch(&runtime, &mut cache, built.as_input())?;
            let bf16_host = crate::cuda::testing::readback(&runtime, &bf16_logits)?;

            // Reset slots and re-prime identically
            for s in 0..9 {
                cache.release(&runtime, s)?;
                cache.reserve(s, 128)?;
            }
            if segs.len() > 1 {
                let prime = build_segments(bos, &(1..=8).map(|s| (s, 0, 32)).collect::<Vec<_>>());
                model.set_decode_fp8_enabled(false)?;
                let _ = model.forward_ragged_batch(&runtime, &mut cache, prime.as_input())?;
                runtime.synchronize()?;
            }
            model.set_decode_fp8_enabled(true)?;
            let fp8_logits = model.forward_ragged_batch(&runtime, &mut cache, built.as_input())?;
            let fp8_host = crate::cuda::testing::readback(&runtime, &fp8_logits)?;

            let mut max_abs = 0.0f32;
            let mut bit_diffs = 0usize;
            for (a, b) in bf16_host.iter().zip(fp8_host.iter()) {
                if a.to_bits() != b.to_bits() {
                    bit_diffs += 1;
                }
                max_abs = max_abs.max((a.to_f32() - b.to_f32()).abs());
            }
            fp8_leak_checks.push(Fp8LeakCheck {
                scenario: scenario.to_string(),
                token_count: built.token_ids.len(),
                maximum_fp8_batch: model.maximum_fp8_batch(),
                max_abs_diff: max_abs,
                bit_diffs,
                vocab_size: bf16_host.len(),
                leaked_decode_fp8: bit_diffs > 0,
            });
            println!(
                "[M31 FP8 LEAK CHECK] {}: tokens={} max_fp8_batch={} bit_diffs={}/{} max_abs={:.4} leaked={}",
                scenario,
                built.token_ids.len(),
                model.maximum_fp8_batch(),
                bit_diffs,
                bf16_host.len(),
                max_abs,
                bit_diffs > 0
            );
        }
    }

    // Keep baseline serving config: decode_fp8_enabled = true (maximum_fp8_batch = 64)
    // For pure prefill measurements we measure BOTH default (with leak at <=64) and pure BF16!
    model.set_decode_fp8_enabled(false)?;

    // ------------------------------------------------------------------------
    // 2. M31.1 Workload characterization (Pure BF16 baseline)
    // ------------------------------------------------------------------------
    let mut workloads: Vec<WorkloadResult> = Vec::new();
    let max_pages = 2048usize; // 2048 * 16 = 32768 tokens (~64 MiB KV)
    let mut cache = model.new_batch_cache(&runtime, 24, 8192, max_pages, KvPageSize::P16)?;

    let run_bench = |cache: &mut BatchModelCache,
                     category: &str,
                     name: &str,
                     prime_segs: &[(usize, usize, usize)],
                     measure_segs: &[(usize, usize, usize)],
                     max_slot_tokens: usize,
                     repeats: usize|
     -> Result<WorkloadResult> {
        let slots_used: Vec<usize> = {
            let mut s: Vec<usize> = prime_segs
                .iter()
                .chain(measure_segs.iter())
                .map(|x| x.0)
                .collect();
            s.sort_unstable();
            s.dedup();
            s
        };
        let prime_built = (!prime_segs.is_empty()).then(|| build_segments(bos, prime_segs));
        let meas_built = build_segments(bos, measure_segs);

        let vram_before = free_vram_mib(&runtime)?;
        let mut gpus = Vec::with_capacity(repeats);
        let mut walls = Vec::with_capacity(repeats);
        let mut hits_sum = 0u64;
        let mut misses_sum = 0u64;
        let mut dropped_sum = 0u64;
        let mut frag_sum = 0u64;

        for iter in 0..(repeats + 1) {
            for &s in &slots_used {
                let _ = cache.release(&runtime, s);
                cache.reserve(s, max_slot_tokens)?;
            }
            if let Some(ref prime) = prime_built {
                let _ = model.forward_ragged_batch(&runtime, cache, prime.as_input())?;
                runtime.synchronize()?;
            }
            let (gpu_ms, wall_ms, hits, misses, dropped, frag) =
                measure_ragged_once(&runtime, &model, cache, &meas_built)?;
            if iter > 0 {
                gpus.push(gpu_ms);
                walls.push(wall_ms);
                hits_sum += hits;
                misses_sum += misses;
                dropped_sum += dropped;
                frag_sum += frag;
            }
        }
        for &s in &slots_used {
            let _ = cache.release(&runtime, s);
        }
        let vram_after = free_vram_mib(&runtime)?;
        let gpu_mean = gpus.iter().sum::<f64>() / gpus.len() as f64;
        let wall_mean = walls.iter().sum::<f64>() / walls.len() as f64;
        let gpu_min = gpus.iter().copied().fold(f64::INFINITY, f64::min);
        let gpu_max = gpus.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total_tokens = meas_built.token_ids.len();
        let res = WorkloadResult {
            category: category.to_string(),
            name: name.to_string(),
            total_tokens,
            num_segments: measure_segs.len(),
            gpu_ms_mean: gpu_mean,
            gpu_ms_min: gpu_min,
            gpu_ms_max: gpu_max,
            wall_ms_mean: wall_mean,
            tokens_per_sec: total_tokens as f64 / (gpu_mean / 1000.0),
            bf16_pool_hits_per_step: hits_sum as f64 / repeats as f64,
            bf16_pool_misses_per_step: misses_sum as f64 / repeats as f64,
            bf16_pool_dropped_elem_per_step: dropped_sum as f64 / repeats as f64,
            bf16_pool_frag_mib_per_step: (frag_sum as f64 / repeats as f64) * 2.0
                / (1024.0 * 1024.0),
            free_vram_before_mib: vram_before,
            free_vram_after_mib: vram_after,
        };
        println!(
            "[M31.1] {:20} {:28} tok={:5} seg={:2} gpu={:7.2}ms wall={:7.2}ms tok/s={:8.1} miss={:4.1} drop={:8.0} vram_free={:.0}MiB",
            res.category,
            res.name,
            res.total_tokens,
            res.num_segments,
            res.gpu_ms_mean,
            res.wall_ms_mean,
            res.tokens_per_sec,
            res.bf16_pool_misses_per_step,
            res.bf16_pool_dropped_elem_per_step,
            res.free_vram_after_mib,
        );
        Ok(res)
    };

    // A. Cold contiguous prefill (32 .. 8192)
    for &len in &[32usize, 128, 256, 512, 1024, 1825, 2048, 4096, 8192] {
        let reps = if len >= 4096 { 2 } else { 4 };
        workloads.push(run_bench(
            &mut cache,
            "cold_contiguous",
            &format!("contiguous_{len}"),
            &[],
            &[(0, 0, len)],
            len + 16,
            reps,
        )?);
    }

    // B. Cold ragged prefill
    for &(b, l) in &[
        (4usize, 128usize),
        (8, 64),
        (2, 512),
        (4, 256),
        (8, 256),
        (2, 1024),
    ] {
        let segs: Vec<_> = (0..b).map(|i| (i, 0, l)).collect();
        workloads.push(run_bench(
            &mut cache,
            "cold_ragged",
            &format!("ragged_{b}x{l}"),
            &[],
            &segs,
            l + 16,
            4,
        )?);
    }

    // C. Cached-prefix extension
    for &(prefix, ext) in &[
        (512usize, 64usize),
        (1024, 64),
        (1792, 33),
        (512, 512),
        (1024, 512),
        (1536, 289),
        (2048, 128),
        (4096, 128),
    ] {
        workloads.push(run_bench(
            &mut cache,
            "prefix_extension",
            &format!("c{prefix}_q{ext}"),
            &[(0, 0, prefix)],
            &[(0, prefix, ext)],
            prefix + ext + 16,
            3,
        )?);
    }

    // D. Chunked prefill full prompt latency comparison (multi-step)
    for (name, chunks) in [
        (
            "chunked_1825_sched_pow2_6step",
            vec![512usize, 512, 512, 256, 32, 1],
        ),
        ("chunked_1825_exact_4step", vec![512, 512, 512, 289]),
        ("chunked_1825_2step_1024", vec![1024, 801]),
        ("chunked_2048_4x512", vec![512, 512, 512, 512]),
        ("chunked_2048_2x1024", vec![1024, 1024]),
    ] {
        let total: usize = chunks.iter().sum();
        let repeats = 3usize;
        let vram_before = free_vram_mib(&runtime)?;
        let mut gpus = Vec::new();
        let mut walls = Vec::new();
        let mut hits_sum = 0u64;
        let mut misses_sum = 0u64;
        let mut dropped_sum = 0u64;
        let mut frag_sum = 0u64;
        for iter in 0..(repeats + 1) {
            let _ = cache.release(&runtime, 0);
            cache.reserve(0, total + 16)?;
            let mut pos = 0usize;
            let mut step_gpu = 0.0;
            let mut step_wall = 0.0;
            let mut h = 0;
            let mut m = 0;
            let mut d = 0;
            let mut f = 0;
            for &c in &chunks {
                let b = build_segments(bos, &[(0, pos, c)]);
                let (g, w, hh, mm, dd, ff) = measure_ragged_once(&runtime, &model, &mut cache, &b)?;
                step_gpu += g;
                step_wall += w;
                h += hh;
                m += mm;
                d += dd;
                f += ff;
                pos += c;
            }
            if iter > 0 {
                gpus.push(step_gpu);
                walls.push(step_wall);
                hits_sum += h;
                misses_sum += m;
                dropped_sum += d;
                frag_sum += f;
            }
        }
        let _ = cache.release(&runtime, 0);
        let vram_after = free_vram_mib(&runtime)?;
        let gpu_mean = gpus.iter().sum::<f64>() / gpus.len() as f64;
        let wall_mean = walls.iter().sum::<f64>() / walls.len() as f64;
        let res = WorkloadResult {
            category: "chunked_prefill".to_string(),
            name: name.to_string(),
            total_tokens: total,
            num_segments: chunks.len(),
            gpu_ms_mean: gpu_mean,
            gpu_ms_min: gpus.iter().copied().fold(f64::INFINITY, f64::min),
            gpu_ms_max: gpus.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            wall_ms_mean: wall_mean,
            tokens_per_sec: total as f64 / (gpu_mean / 1000.0),
            bf16_pool_hits_per_step: hits_sum as f64 / repeats as f64,
            bf16_pool_misses_per_step: misses_sum as f64 / repeats as f64,
            bf16_pool_dropped_elem_per_step: dropped_sum as f64 / repeats as f64,
            bf16_pool_frag_mib_per_step: (frag_sum as f64 / repeats as f64) * 2.0
                / (1024.0 * 1024.0),
            free_vram_before_mib: vram_before,
            free_vram_after_mib: vram_after,
        };
        println!(
            "[M31.1] {:20} {:28} tok={:5} stp={:2} gpu={:7.2}ms wall={:7.2}ms tok/s={:8.1}",
            res.category,
            res.name,
            res.total_tokens,
            res.num_segments,
            res.gpu_ms_mean,
            res.wall_ms_mean,
            res.tokens_per_sec,
        );
        workloads.push(res);
    }

    // E. Mixed prefill/decode
    for &(name, pref_c, pref_q, dec_b, dec_ctx) in &[
        (
            "mixed_1x512_cold_plus_8d_512",
            0usize,
            512usize,
            8usize,
            512usize,
        ),
        ("mixed_1x512_c512_plus_8d_512", 512, 512, 8, 512),
        ("mixed_1x256_cold_plus_16d_512", 0, 256, 16, 512),
        ("mixed_1x512_cold_plus_8d_1825", 0, 512, 8, 1825),
        ("mixed_1x32_cold_plus_8d_512", 0, 32, 8, 512),
    ] {
        let mut prime = Vec::new();
        if pref_c > 0 {
            prime.push((0, 0, pref_c));
        }
        for d in 0..dec_b {
            prime.push((d + 1, 0, dec_ctx));
        }
        let mut meas = vec![(0, pref_c, pref_q)];
        for d in 0..dec_b {
            meas.push((d + 1, dec_ctx, 1));
        }
        // Prime each slot sequentially to stay within max_batch_tokens
        let slots_used: Vec<usize> = (0..=dec_b).collect();
        let meas_built = build_segments(bos, &meas);
        let max_slot_tokens = (pref_c + pref_q).max(dec_ctx + 16) + 16;
        let repeats = 3usize;
        let vram_before = free_vram_mib(&runtime)?;
        let mut gpus = Vec::new();
        let mut walls = Vec::new();
        let mut hits_sum = 0u64;
        let mut misses_sum = 0u64;
        let mut dropped_sum = 0u64;
        let mut frag_sum = 0u64;
        for iter in 0..(repeats + 1) {
            for &s in &slots_used {
                let _ = cache.release(&runtime, s);
                cache.reserve(s, max_slot_tokens)?;
            }
            for &(s, sp, len) in &prime {
                let pb = build_segments(bos, &[(s, sp, len)]);
                let _ = model.forward_ragged_batch(&runtime, &mut cache, pb.as_input())?;
            }
            runtime.synchronize()?;
            let (g, w, h, m, d, f) =
                measure_ragged_once(&runtime, &model, &mut cache, &meas_built)?;
            if iter > 0 {
                gpus.push(g);
                walls.push(w);
                hits_sum += h;
                misses_sum += m;
                dropped_sum += d;
                frag_sum += f;
            }
        }
        for &s in &slots_used {
            let _ = cache.release(&runtime, s);
        }
        let vram_after = free_vram_mib(&runtime)?;
        let gpu_mean = gpus.iter().sum::<f64>() / gpus.len() as f64;
        let wall_mean = walls.iter().sum::<f64>() / walls.len() as f64;
        let total_tokens = meas_built.token_ids.len();
        let res = WorkloadResult {
            category: "mixed_prefill_decode".to_string(),
            name: name.to_string(),
            total_tokens,
            num_segments: meas.len(),
            gpu_ms_mean: gpu_mean,
            gpu_ms_min: gpus.iter().copied().fold(f64::INFINITY, f64::min),
            gpu_ms_max: gpus.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            wall_ms_mean: wall_mean,
            tokens_per_sec: total_tokens as f64 / (gpu_mean / 1000.0),
            bf16_pool_hits_per_step: hits_sum as f64 / repeats as f64,
            bf16_pool_misses_per_step: misses_sum as f64 / repeats as f64,
            bf16_pool_dropped_elem_per_step: dropped_sum as f64 / repeats as f64,
            bf16_pool_frag_mib_per_step: (frag_sum as f64 / repeats as f64) * 2.0
                / (1024.0 * 1024.0),
            free_vram_before_mib: vram_before,
            free_vram_after_mib: vram_after,
        };
        println!(
            "[M31.1] {:20} {:28} tok={:5} seg={:2} gpu={:7.2}ms wall={:7.2}ms tok/s={:8.1}",
            res.category,
            res.name,
            res.total_tokens,
            res.num_segments,
            res.gpu_ms_mean,
            res.wall_ms_mean,
            res.tokens_per_sec,
        );
        workloads.push(res);
    }

    // F. Heterogeneous prompt lengths
    for (name, lens) in [
        ("hetero_512_256_128_64", vec![512usize, 256, 128, 64]),
        ("hetero_1024_32_32_32", vec![1024, 32, 32, 32]),
        ("hetero_1825_64_64_64", vec![1825, 64, 64, 64]),
    ] {
        let segs: Vec<_> = lens.iter().enumerate().map(|(i, &l)| (i, 0, l)).collect();
        let max_l = lens.iter().copied().max().unwrap_or(64);
        workloads.push(run_bench(
            &mut cache,
            "heterogeneous",
            name,
            &[],
            &segs,
            max_l + 16,
            3,
        )?);
    }

    // ------------------------------------------------------------------------
    // 3. M31.2 Fine-grained bottleneck attribution
    // ------------------------------------------------------------------------
    let mut attributions = Vec::new();
    type AttrCase<'a> = (
        &'a str,
        Vec<(usize, usize, usize)>,
        Vec<(usize, usize, usize)>,
        usize,
    );
    let attr_cases: Vec<AttrCase<'_>> = vec![
        ("contiguous_32", vec![], vec![(0, 0, 32)], 64),
        ("contiguous_128", vec![], vec![(0, 0, 128)], 256),
        ("contiguous_512", vec![], vec![(0, 0, 512)], 640),
        ("contiguous_1024", vec![], vec![(0, 0, 1024)], 1152),
        ("contiguous_2048", vec![], vec![(0, 0, 2048)], 2176),
        ("contiguous_4096", vec![], vec![(0, 0, 4096)], 4224),
        (
            "chunked_c1024_q512",
            vec![(0, 0, 1024)],
            vec![(0, 1024, 512)],
            1600,
        ),
        (
            "mixed_1x512_plus_8d_512",
            (1..=8).map(|s| (s, 0, 512)).collect(),
            std::iter::once((0, 0, 512))
                .chain((1..=8).map(|s| (s, 512, 1)))
                .collect(),
            640,
        ),
    ];

    for (name, prime, meas, cap) in attr_cases {
        let slots_used: Vec<usize> = {
            let mut s: Vec<usize> = prime.iter().chain(meas.iter()).map(|x| x.0).collect();
            s.sort_unstable();
            s.dedup();
            s
        };
        let built = build_segments(bos, &meas);
        // Warmup run (then reset & re-prime cleanly)
        for &s in &slots_used {
            let _ = cache.release(&runtime, s);
            cache.reserve(s, cap)?;
        }
        for &(s, sp, len) in &prime {
            let pb = build_segments(bos, &[(s, sp, len)]);
            let _ = model.forward_ragged_batch(&runtime, &mut cache, pb.as_input())?;
        }
        let _ = model.forward_ragged_batch(&runtime, &mut cache, built.as_input())?;
        runtime.synchronize()?;

        for &s in &slots_used {
            let _ = cache.release(&runtime, s);
            cache.reserve(s, cap)?;
        }
        for &(s, sp, len) in &prime {
            let pb = build_segments(bos, &[(s, sp, len)]);
            let _ = model.forward_ragged_batch(&runtime, &mut cache, pb.as_input())?;
        }
        runtime.synchronize()?;
        let mut attr = run_attributed_forward_prepared(&runtime, &model, &mut cache, &built)?;
        attr.name = name.to_string();
        println!(
            "[M31.2 ATTR] {:24} path={:20} gpu={:7.2}ms wall={:7.2}ms sum={:7.2}ms cpu={:5.2}ms miss={}",
            attr.name,
            attr.attention_path,
            attr.total_gpu_ms,
            attr.total_wall_ms,
            attr.sum_components_ms,
            attr.cpu_overhead_ms,
            attr.bf16_pool_misses,
        );
        // Print top 6 components
        let mut sorted: Vec<_> = attr.components_ms.iter().collect();
        sorted.sort_by(|a, b| b.1.total_cmp(a.1));
        let top_str: Vec<String> = sorted
            .iter()
            .take(6)
            .map(|(k, v)| format!("{}={:.2}ms({:.1}%)", k, v, attr.components_pct[*k]))
            .collect();
        println!("    top: {}", top_str.join(", "));
        for &s in &slots_used {
            let _ = cache.release(&runtime, s);
        }
        attributions.push(attr);
    }

    drop(cache);

    // ------------------------------------------------------------------------
    // 4. Measured Tensor Core Throughput Roofline (BF16 vs FP8 E4M3)
    // ------------------------------------------------------------------------
    let mut gemm_rows = Vec::new();
    let shapes: &[(&str, usize, usize, usize)] = &[
        ("mlp_gate_up", 16384, 2048, 4096),
        ("mlp_down", 2048, 8192, 4096),
        ("conv_in", 6144, 2048, 4096),
        ("proj_2048x2048", 2048, 2048, 4096),
        ("attn_kv", 512, 2048, 4096),
        ("lm_head", 65536, 2048, 64),
    ];
    let ms = [1usize, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096];

    for &(shape_name, n, k, max_m) in shapes {
        let w_bf16 = runtime.zeros::<bf16>(Shape::new([n, k]))?;
        let w_fp8 = runtime.zeros::<u8>(Shape::new([n, k]))?;
        for &m in &ms {
            if m > max_m {
                continue;
            }
            let x_bf16 = runtime.zeros::<bf16>(Shape::new([m, k]))?;
            let mut x_fp8 = runtime.zeros::<u8>(Shape::new([m, k]))?;
            let mut out_bf16 = runtime.zeros::<bf16>(Shape::new([m, n]))?;

            runtime.blaslt().prepare_linear_bf16(m, n, k)?;
            runtime
                .blaslt()
                .prepare_linear_fp8(m, n, k, Fp8ScaleMode::Tensorwide)?;

            let iters = if m >= 1024 { 10 } else { 30 };

            // Warmup + measure BF16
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

            // Warmup + measure FP8 quantize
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
            let fp8_quant_us = runtime.elapsed_ms(&s, &e)? * 1000.0 / iters as f64;

            // Warmup + measure FP8 GEMM
            let cfg = Fp8LinearConfig {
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
                        cfg,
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
                        cfg,
                    )?;
                }
            }
            let e = runtime.record_timing_event()?;
            let fp8_gemm_us = runtime.elapsed_ms(&s, &e)? * 1000.0 / iters as f64;

            let flops = 2.0 * (m as f64) * (n as f64) * (k as f64);
            let bytes_bf16 = 2.0 * ((m * k + n * k + m * n) as f64);
            let fp8_total_us = fp8_gemm_us + fp8_quant_us;
            let row = GemmRooflineRow {
                shape_name: shape_name.to_string(),
                m,
                n,
                k,
                bf16_us,
                bf16_tflops: flops / (bf16_us * 1e6),
                bf16_gb_s: bytes_bf16 / (bf16_us * 1e3),
                fp8_gemm_us,
                fp8_gemm_tflops: flops / (fp8_gemm_us * 1e6),
                fp8_quant_us,
                fp8_total_us,
                fp8_total_tflops: flops / (fp8_total_us * 1e6),
                fp8_vs_bf16_speedup: bf16_us / fp8_total_us,
            };
            if matches!(m, 32 | 128 | 512 | 1024 | 2048 | 4096) || shape_name == "lm_head" {
                println!(
                    "[M31 GEMM] {:15} M={:4} BF16={:7.1}us ({:5.1} TF/s) FP8={:7.1}us (q={:5.1}us, {:5.1} TF/s) speedup={:.2}x",
                    row.shape_name,
                    row.m,
                    row.bf16_us,
                    row.bf16_tflops,
                    row.fp8_total_us,
                    row.fp8_quant_us,
                    row.fp8_total_tflops,
                    row.fp8_vs_bf16_speedup,
                );
            }
            gemm_rows.push(row);
        }
    }

    #[derive(Serialize)]
    struct M31Bundle {
        gpu_name: String,
        compute_capability: (i32, i32),
        resident_weight_mib: f64,
        fp8_leak_checks: Vec<Fp8LeakCheck>,
        workloads: Vec<WorkloadResult>,
        attributions: Vec<AttributionResult>,
        gemm_roofline: Vec<GemmRooflineRow>,
    }

    let bundle = M31Bundle {
        gpu_name: runtime.device_name()?,
        compute_capability: runtime.compute_capability()?,
        resident_weight_mib: model.resident_weight_bytes() as f64 / (1024.0 * 1024.0),
        fp8_leak_checks,
        workloads,
        attributions,
        gemm_roofline: gemm_rows,
    };

    let out_path = Path::new(&out_dir).join("m31_baseline_measurements.json");
    fs::write(&out_path, serde_json::to_string_pretty(&bundle)?)?;
    println!(
        "[M31] Wrote complete baseline evidence to {}",
        out_path.display()
    );
    Ok(())
}
