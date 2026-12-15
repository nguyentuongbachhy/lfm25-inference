use std::time::Instant;

use anyhow::{Context as _, Result, ensure};
use serde::Serialize;

use crate::{
    generation::SamplingConfig,
    model::RaggedBatchInput,
    scheduler::{CostCurve, CostPoint, HardwareCostModel},
};

use super::runner::{
    Engine, GenerationMetrics, GenerationOptions, cpu_argmax_bf16, elapsed_ms, mean, percentile,
};

#[derive(Debug, Clone, Serialize)]
pub struct Fp8BenchmarkSummary {
    pub ttft_mean_ms: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub tpot_mean_ms: f64,
    pub tpot_p50_ms: f64,
    pub tpot_p95_ms: f64,
    pub total_mean_ms: f64,
    pub bf16_pool_hits: u64,
    pub bf16_pool_misses: u64,
    pub fp8_pool_hits: u64,
    pub fp8_pool_misses: u64,
    pub decode_bf16_pool_hits: u64,
    pub decode_bf16_pool_misses: u64,
    pub decode_fp8_pool_hits: u64,
    pub decode_fp8_pool_misses: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Fp8BenchmarkWorkload {
    pub requested_context_tokens: usize,
    pub actual_prompt_tokens: usize,
    pub completion_tokens: usize,
    pub warmup_pairs: usize,
    pub measured_pairs: usize,
    pub bf16: Fp8BenchmarkSummary,
    pub fp8: Fp8BenchmarkSummary,
    pub paired_tpot_speedup_mean: f64,
    pub paired_tpot_speedup_p50: f64,
    pub paired_tpot_speedup_p95: f64,
    pub paired_tpot_speedup_min: f64,
    pub paired_tpot_speedup_max: f64,
    pub paired_ttft_ratio_mean: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Fp8BenchmarkReport {
    pub schema_version: u32,
    pub design: &'static str,
    pub warmup_pairs: usize,
    pub measured_pairs: usize,
    pub completion_tokens: usize,
    pub workloads: Vec<Fp8BenchmarkWorkload>,
}

#[derive(Debug, Serialize)]
pub struct ServingDecodePoint {
    pub batch_size: usize,
    pub context_tokens: usize,
    pub precision: &'static str,
    pub warmup_steps: usize,
    pub measured_steps: usize,
    pub step_mean_ms: f64,
    pub step_p50_ms: f64,
    pub step_p95_ms: f64,
    pub output_tokens_per_second: f64,
    pub goodput_tokens_per_second: f64,
    pub tpot_slo_pass: bool,
    pub kv_pages_allocated: usize,
    pub kv_internal_fragmentation_ratio: f64,
    pub h2d_bytes_per_output_token: f64,
    pub h2d_calls_per_step: f64,
    pub bf16_pool_misses_after_warmup: u64,
    pub fp8_pool_misses_after_warmup: u64,
    pub identical_sequence_row_nrmse_max: f64,
    pub identical_sequence_top1_agreement: bool,
}

#[derive(Debug, Serialize)]
pub struct ServingDecodeBenchmarkReport {
    pub schema_version: u32,
    pub design: &'static str,
    pub page_size: usize,
    pub tpot_slo_ms: f64,
    pub ragged_prefill_validation: RaggedPrefillValidation,
    pub points: Vec<ServingDecodePoint>,
    pub skipped_capacity_points: Vec<ServingSkippedPoint>,
}

#[derive(Debug, Serialize)]
pub struct ServingSkippedPoint {
    pub batch_size: usize,
    pub context_tokens: usize,
    pub required_kv_bytes: usize,
    pub free_vram_bytes: usize,
    pub kv_vram_budget_bytes: usize,
    pub reason: &'static str,
}

#[derive(Debug, Serialize)]
pub struct RaggedPrefillValidation {
    pub tokens_per_sequence: usize,
    pub batch_size: usize,
    pub legacy_contiguous_ms: f64,
    pub ragged_paged_ms: f64,
    pub final_logits_nrmse_max: f64,
    pub final_logits_cosine_min: f64,
    pub top1_agreement: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ServingPrefillPoint {
    pub prompt_tokens: usize,
    pub warmup_steps: usize,
    pub measured_steps: usize,
    pub wall_mean_ms: f64,
    pub wall_p50_ms: f64,
    pub wall_p95_ms: f64,
    pub gpu_mean_ms: f64,
    pub gpu_p95_ms: f64,
    pub submit_cpu_mean_ms: f64,
    pub bf16_pool_misses_after_warmup: u64,
    pub bf16_pool_dropped_elements: u64,
}

#[derive(Debug, Serialize)]
pub struct HardwareProfileBenchmarkReport {
    pub schema_version: u32,
    pub gpu_name: String,
    pub page_size: usize,
    pub free_vram_bytes_before_benchmark: usize,
    pub total_vram_bytes: usize,
    pub interactive_ttft_headroom_ms: f64,
    pub decode: ServingDecodeBenchmarkReport,
    pub prefill: Vec<ServingPrefillPoint>,
    pub cost_model: HardwareCostModel,
}

#[derive(Debug, Serialize)]
pub struct BatchedFp8Point {
    pub batch_size: usize,
    pub context_tokens: usize,
    pub warmup_pairs: usize,
    pub measured_pairs: usize,
    pub bf16_mean_ms: f64,
    pub bf16_p95_ms: f64,
    pub fp8_mean_ms: f64,
    pub fp8_p95_ms: f64,
    pub paired_speedup_mean: f64,
    pub logit_nrmse: f64,
    pub logit_cosine: f64,
    pub top1_agreement_ratio: f64,
    pub non_finite_logits: usize,
    pub smoke_quality_pass: bool,
    pub performance_pass: bool,
}

#[derive(Debug, Serialize)]
pub struct BatchedFp8BenchmarkReport {
    pub schema_version: u32,
    pub format: &'static str,
    pub history_mode: &'static str,
    pub quality_scope: &'static str,
    pub promotion_gate: &'static str,
    pub points: Vec<BatchedFp8Point>,
    pub all_smoke_quality_pass: bool,
    pub all_performance_pass: bool,
    pub promoted: bool,
}


impl Engine {
    pub fn benchmark_hardware_profile(&self) -> Result<HardwareProfileBenchmarkReport> {
        let gpu_name = self.runtime.device_name()?;
        let (free_vram_bytes_before_benchmark, total_vram_bytes) = self.runtime.memory_info()?;
        let decode = self.benchmark_continuous_decode(
            &[1, 2, 4, 8, 16, 32, 64],
            &[128, 512, 2048, 8192],
            4,
            20,
        )?;
        let prefill =
            self.benchmark_prefill_chunks(&[32, 128, 512, 1024, 2048, 4096, 8192], 2, 5)?;
        let decode_points = decode
            .points
            .iter()
            .map(|point| CostPoint {
                batch: point.batch_size,
                tokens: 1,
                context: point.context_tokens,
                milliseconds: point.step_p95_ms,
            })
            .collect::<Vec<_>>();
        let prefill_points = prefill
            .iter()
            .map(|point| CostPoint {
                batch: 1,
                tokens: point.prompt_tokens,
                context: point.prompt_tokens,
                milliseconds: point.wall_p95_ms,
            })
            .collect::<Vec<_>>();
        let interactive_prompt_limit = prefill
            .iter()
            .filter(|point| point.wall_p95_ms < 350.0)
            .map(|point| point.prompt_tokens)
            .max()
            .unwrap_or(0);
        let cost_model = HardwareCostModel {
            schema_version: 1,
            gpu_name: gpu_name.clone(),
            page_size: self.config.kv_page_size.value(),
            decode_bf16: CostCurve::new(decode_points.clone())?,
            decode_fp8: CostCurve::new(decode_points)?,
            prefill_bf16: CostCurve::new(prefill_points)?,
            prefill_model: None,
            interactive_prompt_limit,
            ttft_slo_ms: 400.0,
            tpot_slo_ms: 50.0,
        };
        Ok(HardwareProfileBenchmarkReport {
            schema_version: 1,
            gpu_name,
            page_size: self.config.kv_page_size.value(),
            free_vram_bytes_before_benchmark,
            total_vram_bytes,
            interactive_ttft_headroom_ms: 50.0,
            decode,
            prefill,
            cost_model,
        })
    }

    pub fn benchmark_batched_fp8(
        &mut self,
        batch_sizes: &[usize],
        contexts: &[usize],
        warmup_pairs: usize,
        measured_pairs: usize,
    ) -> Result<BatchedFp8BenchmarkReport> {
        ensure!(
            self.model.decode_fp8_enabled(),
            "FP8 policy is not installed"
        );
        ensure!(!batch_sizes.is_empty(), "batched FP8 benchmark is empty");
        ensure!(measured_pairs > 0, "batched FP8 benchmark needs pairs");
        let maximum_batch = *batch_sizes.iter().max().context("missing batch size")?;
        self.model
            .prepare_batched_fp8(&self.runtime, maximum_batch)?;
        let mut points = Vec::with_capacity(batch_sizes.len() * contexts.len());
        for &context in contexts {
            for &batch in batch_sizes {
                let sequence_capacity = context
                    .checked_add(warmup_pairs)
                    .and_then(|value| value.checked_add(measured_pairs))
                    .context("batched FP8 sequence capacity overflow")?;
                ensure!(
                    sequence_capacity <= self.model.config().max_position_embeddings,
                    "batched FP8 benchmark exceeds model context"
                );
                let pages_per_sequence =
                    sequence_capacity.div_ceil(self.config.kv_page_size.value());
                let physical_pages = batch
                    .checked_mul(pages_per_sequence)
                    .context("batched FP8 KV page count overflow")?;
                let mut bf16_cache = self.model.new_batch_cache(
                    &self.runtime,
                    batch,
                    batch,
                    physical_pages,
                    self.config.kv_page_size,
                )?;
                let mut fp8_cache = self.model.new_batch_cache(
                    &self.runtime,
                    batch,
                    batch,
                    physical_pages,
                    self.config.kv_page_size,
                )?;
                for slot in 0..batch {
                    bf16_cache.reserve(slot, sequence_capacity)?;
                    fp8_cache.reserve(slot, sequence_capacity)?;
                }
                bf16_cache.prime_context(&self.runtime, batch, context)?;
                fp8_cache.prime_context(&self.runtime, batch, context)?;
                let mut token_ids = vec![42u32; batch];
                let mut positions = vec![0u32; batch];
                let request_slots = (0..batch)
                    .map(u32::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                for pair in 0..warmup_pairs {
                    positions.fill(u32::try_from(context + pair)?);
                    token_ids.fill(42 + u32::try_from(pair % 11)?);
                    self.model.set_decode_fp8_enabled(false)?;
                    let _ = self.model.forward_decode_batch(
                        &self.runtime,
                        &mut bf16_cache,
                        &token_ids,
                        &positions,
                        &request_slots,
                    )?;
                    self.model.set_decode_fp8_enabled(true)?;
                    let _ = self.model.forward_decode_batch(
                        &self.runtime,
                        &mut fp8_cache,
                        &token_ids,
                        &positions,
                        &request_slots,
                    )?;
                }
                self.runtime.synchronize()?;
                let mut bf16_samples = Vec::with_capacity(measured_pairs);
                let mut fp8_samples = Vec::with_capacity(measured_pairs);
                let mut final_bf16 = None;
                let mut final_fp8 = None;
                for pair in 0..measured_pairs {
                    positions.fill(u32::try_from(context + warmup_pairs + pair)?);
                    token_ids.fill(53 + u32::try_from(pair % 13)?);
                    let bf16_first = pair % 2 == 0;
                    for fp8 in [!bf16_first, bf16_first] {
                        self.model.set_decode_fp8_enabled(fp8)?;
                        let started = self.runtime.record_timing_event()?;
                        let logits = if fp8 {
                            self.model.forward_decode_batch(
                                &self.runtime,
                                &mut fp8_cache,
                                &token_ids,
                                &positions,
                                &request_slots,
                            )?
                        } else {
                            self.model.forward_decode_batch(
                                &self.runtime,
                                &mut bf16_cache,
                                &token_ids,
                                &positions,
                                &request_slots,
                            )?
                        };
                        let finished = self.runtime.record_timing_event()?;
                        let elapsed = self.runtime.elapsed_ms(&started, &finished)?;
                        if fp8 {
                            fp8_samples.push(elapsed);
                            if pair + 1 == measured_pairs {
                                final_fp8 = Some(logits);
                            }
                        } else {
                            bf16_samples.push(elapsed);
                            if pair + 1 == measured_pairs {
                                final_bf16 = Some(logits);
                            }
                        }
                    }
                }
                let reference = self
                    .runtime
                    .download(final_bf16.as_ref().context("missing BF16 logits")?)?;
                let candidate = self
                    .runtime
                    .download(final_fp8.as_ref().context("missing FP8 logits")?)?;
                ensure!(reference.len() == candidate.len(), "logit size mismatch");
                let mut squared_error = 0.0f64;
                let mut reference_energy = 0.0f64;
                let mut candidate_energy = 0.0f64;
                let mut dot = 0.0f64;
                let mut non_finite_logits = 0usize;
                for (&left, &right) in reference.iter().zip(&candidate) {
                    let left = left.to_f32() as f64;
                    let right = right.to_f32() as f64;
                    if !left.is_finite() || !right.is_finite() {
                        non_finite_logits = non_finite_logits.saturating_add(1);
                        continue;
                    }
                    squared_error += (left - right) * (left - right);
                    reference_energy += left * left;
                    candidate_energy += right * right;
                    dot += left * right;
                }
                let logit_nrmse = (squared_error / reference_energy.max(f64::MIN_POSITIVE)).sqrt();
                let logit_cosine = dot
                    / (reference_energy * candidate_energy)
                        .sqrt()
                        .max(f64::MIN_POSITIVE);
                let vocab = self.model.config().vocab_size;
                let mut top1_agreement = 0usize;
                for row in 0..batch {
                    let range = row * vocab..(row + 1) * vocab;
                    if cpu_argmax_bf16(&reference[range.clone()])
                        == cpu_argmax_bf16(&candidate[range])
                    {
                        top1_agreement = top1_agreement.saturating_add(1);
                    }
                }
                let top1_agreement_ratio = top1_agreement as f64 / batch as f64;
                let bf16_mean_ms = mean(&bf16_samples).context("missing BF16 samples")?;
                let fp8_mean_ms = mean(&fp8_samples).context("missing FP8 samples")?;
                let smoke_quality_pass = non_finite_logits == 0
                    && logit_nrmse <= 0.10
                    && logit_cosine >= 0.995
                    && top1_agreement_ratio >= 0.99;
                let paired_speedup_mean = bf16_mean_ms / fp8_mean_ms;
                points.push(BatchedFp8Point {
                    batch_size: batch,
                    context_tokens: context,
                    warmup_pairs,
                    measured_pairs,
                    bf16_mean_ms,
                    bf16_p95_ms: percentile(&bf16_samples, 0.95).context("missing BF16 p95")?,
                    fp8_mean_ms,
                    fp8_p95_ms: percentile(&fp8_samples, 0.95).context("missing FP8 p95")?,
                    paired_speedup_mean,
                    logit_nrmse,
                    logit_cosine,
                    top1_agreement_ratio,
                    non_finite_logits,
                    smoke_quality_pass,
                    performance_pass: paired_speedup_mean > 1.02,
                });
            }
        }
        self.model.restrict_fp8_batch(1)?;
        self.model.set_decode_fp8_enabled(true)?;
        let all_smoke_quality_pass = points.iter().all(|point| point.smoke_quality_pass);
        let all_performance_pass = points.iter().all(|point| point.performance_pass);
        Ok(BatchedFp8BenchmarkReport {
            schema_version: 1,
            format: "tensorwide_e4m3",
            history_mode: "paired_teacher_forced_identical_tokens_independent_kv_caches",
            quality_scope: "synthetic_logit_smoke_only_not_checkpoint_corpus",
            promotion_gate: "not_promoted_without_disjoint_checkpoint_corpus_and_goodput_gain",
            points,
            all_smoke_quality_pass,
            all_performance_pass,
            promoted: false,
        })
    }

    fn benchmark_prefill_chunks(
        &self,
        prompt_lengths: &[usize],
        warmup_steps: usize,
        measured_steps: usize,
    ) -> Result<Vec<ServingPrefillPoint>> {
        ensure!(!prompt_lengths.is_empty(), "prefill profile is empty");
        ensure!(measured_steps > 0, "prefill profile needs samples");
        let mut points = Vec::with_capacity(prompt_lengths.len());
        for &tokens in prompt_lengths {
            ensure!(
                tokens > 0 && tokens <= self.model.config().max_position_embeddings,
                "invalid prefill profile length {tokens}"
            );
            let run_once = || -> Result<(f64, f64, f64)> {
                let pages = tokens.div_ceil(self.config.kv_page_size.value());
                let mut cache = self.model.new_batch_cache(
                    &self.runtime,
                    1,
                    tokens,
                    pages,
                    self.config.kv_page_size,
                )?;
                cache.reserve(0, tokens)?;
                let mut token_ids = vec![42u32; tokens];
                token_ids[0] = self.model.config().bos_token_id;
                let positions = (0..tokens)
                    .map(u32::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let request_slots = vec![0u32; tokens];
                let segment_offsets = [0u32, u32::try_from(tokens)?];
                let segment_slots = [0u32];
                let output_rows = [u32::try_from(tokens - 1)?];
                let gpu_started = self.runtime.record_timing_event()?;
                let wall_started = Instant::now();
                let submit_started = Instant::now();
                let logits = self.model.forward_ragged_batch(
                    &self.runtime,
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
                let gpu_finished = self.runtime.record_timing_event()?;
                let submit_ms = elapsed_ms(submit_started);
                let gpu_ms = self.runtime.elapsed_ms(&gpu_started, &gpu_finished)?;
                let wall_ms = elapsed_ms(wall_started);
                drop(logits);
                Ok((wall_ms, gpu_ms, submit_ms))
            };
            for _ in 0..warmup_steps {
                let _ = run_once()?;
            }
            let pool_started = self.runtime.bf16_pool_stats();
            let mut wall = Vec::with_capacity(measured_steps);
            let mut gpu = Vec::with_capacity(measured_steps);
            let mut submit = Vec::with_capacity(measured_steps);
            for _ in 0..measured_steps {
                let (wall_ms, gpu_ms, submit_ms) = run_once()?;
                wall.push(wall_ms);
                gpu.push(gpu_ms);
                submit.push(submit_ms);
            }
            let pool_finished = self.runtime.bf16_pool_stats();
            let point = ServingPrefillPoint {
                prompt_tokens: tokens,
                warmup_steps,
                measured_steps,
                wall_mean_ms: mean(&wall).context("missing prefill wall samples")?,
                wall_p50_ms: percentile(&wall, 0.50).context("missing prefill wall p50")?,
                wall_p95_ms: percentile(&wall, 0.95).context("missing prefill wall p95")?,
                gpu_mean_ms: mean(&gpu).context("missing prefill GPU samples")?,
                gpu_p95_ms: percentile(&gpu, 0.95).context("missing prefill GPU p95")?,
                submit_cpu_mean_ms: mean(&submit).context("missing submit samples")?,
                bf16_pool_misses_after_warmup: pool_finished
                    .misses
                    .saturating_sub(pool_started.misses),
                bf16_pool_dropped_elements: pool_finished
                    .dropped_elements
                    .saturating_sub(pool_started.dropped_elements),
            };
            eprintln!(
                "prefill T={tokens}: wall_p95={:.3}ms gpu_p95={:.3}ms submit_mean={:.3}ms misses={}",
                point.wall_p95_ms,
                point.gpu_p95_ms,
                point.submit_cpu_mean_ms,
                point.bf16_pool_misses_after_warmup,
            );
            points.push(point);
        }
        Ok(points)
    }


    pub fn benchmark_continuous_decode(
        &self,
        batch_sizes: &[usize],
        contexts: &[usize],
        warmup_steps: usize,
        measured_steps: usize,
    ) -> Result<ServingDecodeBenchmarkReport> {
        ensure!(
            !batch_sizes.is_empty(),
            "serving benchmark needs batch sizes"
        );
        ensure!(!contexts.is_empty(), "serving benchmark needs contexts");
        ensure!(measured_steps > 0, "serving benchmark needs measured steps");
        let maximum_batch = *batch_sizes.iter().max().context("missing maximum batch")?;
        ensure!(maximum_batch > 0, "batch size must be positive");
        let maximum_context = *contexts.iter().max().context("missing maximum context")?;
        ensure!(
            maximum_context
                .checked_add(warmup_steps)
                .and_then(|value| value.checked_add(measured_steps))
                .context("serving benchmark sequence length overflow")?
                <= self.model.config().max_position_embeddings,
            "serving benchmark exceeds model context"
        );
        let ragged_prefill_validation = self.validate_ragged_prefill(32, 4)?;
        let attention_layers = self
            .model
            .config()
            .layer_types
            .iter()
            .filter(|kind| kind.as_str() == "full_attention")
            .count();
        let page_bytes = self
            .config
            .kv_precision
            .bytes_per_page(
                attention_layers,
                self.model.config().num_key_value_heads,
                self.config.kv_page_size.value(),
                self.model.config().head_dim(),
            )
            .context("serving benchmark KV page byte overflow")?;
        let (free_vram_bytes, _) = self.runtime.memory_info()?;
        // Reserve 512 MiB for scratch/activations/workspaces so the benchmark
        // KV arena never spills into unified host memory over PCIe.
        let kv_vram_budget = free_vram_bytes.saturating_sub(512 * 1024 * 1024);
        let max_vram_pages = (kv_vram_budget / page_bytes.max(1)).max(1);
        let requested_pages = contexts
            .iter()
            .flat_map(|&context| {
                batch_sizes.iter().filter_map(move |&batch| {
                    let capacity = context
                        .checked_add(warmup_steps)?
                        .checked_add(measured_steps)?;
                    let pages =
                        batch.checked_mul(capacity.div_ceil(self.config.kv_page_size.value()))?;
                    (pages <= max_vram_pages).then_some(pages)
                })
            })
            .max()
            .unwrap_or(1);
        let maximum_pages = requested_pages.min(max_vram_pages);
        let mut cache = self.model.new_batch_cache_with_precision(
            &self.runtime,
            maximum_batch,
            maximum_batch,
            maximum_pages,
            self.config.kv_page_size,
            self.config.kv_precision,
        )?;
        let mut points = Vec::new();
        let mut skipped_capacity_points = Vec::new();
        for &context in contexts {
            for &batch in batch_sizes {
                let capacity = context
                    .checked_add(warmup_steps)
                    .and_then(|value| value.checked_add(measured_steps))
                    .context("serving decode capacity overflow")?;
                let required_pages = batch
                    .checked_mul(capacity.div_ceil(self.config.kv_page_size.value()))
                    .context("serving decode KV page requirement overflow")?;
                let required_kv_bytes = required_pages
                    .checked_mul(page_bytes)
                    .context("serving decode KV byte requirement overflow")?;
                if required_pages > maximum_pages || required_kv_bytes > kv_vram_budget {
                    skipped_capacity_points.push(ServingSkippedPoint {
                        batch_size: batch,
                        context_tokens: context,
                        required_kv_bytes,
                        free_vram_bytes,
                        kv_vram_budget_bytes: kv_vram_budget,
                        reason: "insufficient_free_vram_before_kv_allocation",
                    });
                    continue;
                }
                for slot in 0..batch {
                    cache.reserve(slot, capacity)?;
                }
                cache.prime_context(&self.runtime, batch, context)?;
                let request_slots = (0..batch)
                    .map(u32::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let mut token_ids = vec![42u32; batch];
                let mut positions = vec![u32::try_from(context)?; batch];
                for step in 0..warmup_steps {
                    token_ids.fill(42 + u32::try_from(step % 17)?);
                    positions.fill(u32::try_from(context + step)?);
                    let logits = self.model.forward_decode_batch(
                        &self.runtime,
                        &mut cache,
                        &token_ids,
                        &positions,
                        &request_slots,
                    )?;
                    drop(logits);
                }
                self.runtime.synchronize()?;
                let transfers_started = cache.transfers();
                let bf16_started = self.runtime.bf16_pool_stats();
                let fp8_started = self.runtime.fp8_pool_stats();
                let mut samples = Vec::with_capacity(measured_steps);
                let mut final_logits = None;
                for step in 0..measured_steps {
                    token_ids.fill(59 + u32::try_from(step % 23)?);
                    positions.fill(u32::try_from(context + warmup_steps + step)?);
                    let started = self.runtime.record_timing_event()?;
                    let logits = self.model.forward_decode_batch(
                        &self.runtime,
                        &mut cache,
                        &token_ids,
                        &positions,
                        &request_slots,
                    )?;
                    let finished = self.runtime.record_timing_event()?;
                    samples.push(self.runtime.elapsed_ms(&started, &finished)?);
                    final_logits = Some(logits);
                }
                let transfers_finished = cache.transfers();
                let bf16_finished = self.runtime.bf16_pool_stats();
                let fp8_finished = self.runtime.fp8_pool_stats();
                let step_mean_ms = mean(&samples).context("missing serving decode mean")?;
                let step_p50_ms = percentile(&samples, 0.50).context("missing serving p50")?;
                let step_p95_ms = percentile(&samples, 0.95).context("missing serving p95")?;
                let output_tokens_per_second = batch as f64 * 1000.0 / step_mean_ms;
                let tpot_slo_pass = step_p95_ms < 50.0;
                let snapshot = cache.kv_snapshot();
                let live_tokens = batch * (context + warmup_steps + measured_steps);
                let physical_token_capacity =
                    snapshot.allocated_pages * self.config.kv_page_size.value();
                let fragmentation = if physical_token_capacity == 0 {
                    0.0
                } else {
                    (physical_token_capacity.saturating_sub(live_tokens)) as f64
                        / physical_token_capacity as f64
                };
                let output_tokens = batch
                    .checked_mul(measured_steps)
                    .context("output token count overflow")?;
                let logits_host = self
                    .runtime
                    .download(final_logits.as_ref().context("missing final logits")?)?;
                let vocab = self.model.config().vocab_size;
                let reference = &logits_host[..vocab];
                let reference_top1 = reference
                    .iter()
                    .enumerate()
                    .max_by(|left, right| left.1.to_f32().total_cmp(&right.1.to_f32()))
                    .map(|(index, _)| index)
                    .context("empty reference logits")?;
                let reference_energy = reference
                    .iter()
                    .map(|value| {
                        let value = value.to_f32() as f64;
                        value * value
                    })
                    .sum::<f64>()
                    .max(f64::MIN_POSITIVE);
                let mut row_nrmse_max = 0.0f64;
                let mut row_top1_agreement = true;
                for row in 1..batch {
                    let candidate = &logits_host[row * vocab..(row + 1) * vocab];
                    let squared_error = reference
                        .iter()
                        .zip(candidate)
                        .map(|(reference, candidate)| {
                            let difference = reference.to_f32() as f64 - candidate.to_f32() as f64;
                            difference * difference
                        })
                        .sum::<f64>();
                    row_nrmse_max = row_nrmse_max.max((squared_error / reference_energy).sqrt());
                    let candidate_top1 = candidate
                        .iter()
                        .enumerate()
                        .max_by(|left, right| left.1.to_f32().total_cmp(&right.1.to_f32()))
                        .map(|(index, _)| index)
                        .context("empty candidate logits")?;
                    row_top1_agreement &= candidate_top1 == reference_top1;
                }
                points.push(ServingDecodePoint {
                    batch_size: batch,
                    context_tokens: context,
                    precision: if self.model.decode_fp8_enabled()
                        && batch <= self.model.maximum_fp8_batch()
                    {
                        "selective_e4m3"
                    } else {
                        "bf16"
                    },
                    warmup_steps,
                    measured_steps,
                    step_mean_ms,
                    step_p50_ms,
                    step_p95_ms,
                    output_tokens_per_second,
                    goodput_tokens_per_second: if tpot_slo_pass {
                        output_tokens_per_second
                    } else {
                        0.0
                    },
                    tpot_slo_pass,
                    kv_pages_allocated: snapshot.allocated_pages,
                    kv_internal_fragmentation_ratio: fragmentation,
                    h2d_bytes_per_output_token: transfers_finished
                        .h2d_bytes
                        .saturating_sub(transfers_started.h2d_bytes)
                        as f64
                        / output_tokens as f64,
                    h2d_calls_per_step: transfers_finished
                        .h2d_calls
                        .saturating_sub(transfers_started.h2d_calls)
                        as f64
                        / measured_steps as f64,
                    bf16_pool_misses_after_warmup: bf16_finished
                        .misses
                        .saturating_sub(bf16_started.misses),
                    fp8_pool_misses_after_warmup: fp8_finished
                        .misses
                        .saturating_sub(fp8_started.misses),
                    identical_sequence_row_nrmse_max: row_nrmse_max,
                    identical_sequence_top1_agreement: row_top1_agreement,
                });
                for slot in 0..batch {
                    cache.release(&self.runtime, slot)?;
                }
                eprintln!(
                    "serving decode B={batch} ctx={context}: mean={step_mean_ms:.3}ms p95={step_p95_ms:.3}ms tok/s={output_tokens_per_second:.1}"
                );
            }
        }
        Ok(ServingDecodeBenchmarkReport {
            schema_version: 1,
            design: "persistent_shared_kv_ragged_true_m_equals_batch_fixed_token_decode",
            page_size: self.config.kv_page_size.value(),
            tpot_slo_ms: 50.0,
            ragged_prefill_validation,
            points,
            skipped_capacity_points,
        })
    }

    fn validate_ragged_prefill(
        &self,
        tokens_per_sequence: usize,
        batch_size: usize,
    ) -> Result<RaggedPrefillValidation> {
        ensure!(
            tokens_per_sequence > 0 && batch_size > 1,
            "invalid ragged validation shape"
        );
        let mut sequence = vec![42u32; tokens_per_sequence];
        sequence[0] = self.model.config().bos_token_id;
        let mut legacy_cache =
            self.model
                .new_cache(&self.runtime, tokens_per_sequence, self.config.kv_page_size)?;
        let legacy_started = self.runtime.record_timing_event()?;
        let legacy_logits =
            self.model
                .forward_logits(&self.runtime, &mut legacy_cache, &sequence)?;
        let legacy_finished = self.runtime.record_timing_event()?;
        let legacy_ms = self.runtime.elapsed_ms(&legacy_started, &legacy_finished)?;
        let pages = batch_size
            .checked_mul(tokens_per_sequence.div_ceil(self.config.kv_page_size.value()))
            .context("ragged validation page overflow")?;
        let flattened_tokens = batch_size
            .checked_mul(tokens_per_sequence)
            .context("ragged validation token overflow")?;
        let mut cache = self.model.new_batch_cache(
            &self.runtime,
            batch_size,
            flattened_tokens,
            pages,
            self.config.kv_page_size,
        )?;
        for slot in 0..batch_size {
            cache.reserve(slot, tokens_per_sequence)?;
        }
        let mut tokens = Vec::with_capacity(flattened_tokens);
        let mut positions = Vec::with_capacity(flattened_tokens);
        let mut request_slots = Vec::with_capacity(flattened_tokens);
        let mut segment_offsets = Vec::with_capacity(batch_size + 1);
        let mut segment_slots = Vec::with_capacity(batch_size);
        let mut output_rows = Vec::with_capacity(batch_size);
        segment_offsets.push(0u32);
        for slot in 0..batch_size {
            tokens.extend_from_slice(&sequence);
            positions.extend(
                (0..tokens_per_sequence)
                    .map(u32::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            );
            request_slots.extend(std::iter::repeat_n(
                u32::try_from(slot)?,
                tokens_per_sequence,
            ));
            segment_offsets.push(u32::try_from(tokens.len())?);
            segment_slots.push(u32::try_from(slot)?);
            output_rows.push(u32::try_from(tokens.len() - 1)?);
        }
        let ragged_started = self.runtime.record_timing_event()?;
        let ragged_logits = self.model.forward_ragged_batch(
            &self.runtime,
            &mut cache,
            RaggedBatchInput {
                token_ids: &tokens,
                positions: &positions,
                request_slots: &request_slots,
                segment_offsets: &segment_offsets,
                segment_slots: &segment_slots,
                output_rows: &output_rows,
                execution_phase: crate::precision::ExecutionPhase::PurePrefill,
            },
        )?;
        let ragged_finished = self.runtime.record_timing_event()?;
        let ragged_ms = self.runtime.elapsed_ms(&ragged_started, &ragged_finished)?;
        let reference = self.runtime.download(&legacy_logits)?;
        let candidate = self.runtime.download(&ragged_logits)?;
        let mut nrmse_max = 0.0f64;
        let mut cosine_min = 1.0f64;
        let reference_top1 = cpu_argmax_bf16(&reference).context("empty legacy logits")?;
        let mut top1_agreement = true;
        for row in 0..batch_size {
            let values = &candidate[row * reference.len()..(row + 1) * reference.len()];
            let mut squared_error = 0.0f64;
            let mut reference_energy = 0.0f64;
            let mut candidate_energy = 0.0f64;
            let mut dot = 0.0f64;
            for (left, right) in reference.iter().zip(values) {
                let left = left.to_f32() as f64;
                let right = right.to_f32() as f64;
                squared_error += (left - right) * (left - right);
                reference_energy += left * left;
                candidate_energy += right * right;
                dot += left * right;
            }
            nrmse_max =
                nrmse_max.max((squared_error / reference_energy.max(f64::MIN_POSITIVE)).sqrt());
            cosine_min = cosine_min.min(
                dot / (reference_energy * candidate_energy)
                    .sqrt()
                    .max(f64::MIN_POSITIVE),
            );
            top1_agreement &= cpu_argmax_bf16(values) == Some(reference_top1);
        }
        Ok(RaggedPrefillValidation {
            tokens_per_sequence,
            batch_size,
            legacy_contiguous_ms: legacy_ms,
            ragged_paged_ms: ragged_ms,
            final_logits_nrmse_max: nrmse_max,
            final_logits_cosine_min: cosine_min,
            top1_agreement,
        })
    }


    pub fn benchmark_installed_fp8(
        &mut self,
        requested_contexts: &[usize],
        completion_tokens: usize,
        warmup_pairs: usize,
        measured_pairs: usize,
    ) -> Result<Fp8BenchmarkReport> {
        ensure!(
            completion_tokens >= 2,
            "benchmark requires at least two generated tokens"
        );
        ensure!(measured_pairs > 0, "benchmark requires measured pairs");
        let options = GenerationOptions {
            max_new_tokens: completion_tokens,
            sampling: SamplingConfig {
                temperature: 0.0,
                ..SamplingConfig::default()
            },
            speculative_draft: 0,
        };
        let mut workloads = Vec::with_capacity(requested_contexts.len());
        for &requested_context_tokens in requested_contexts {
            let prompt = self.benchmark_prompt(requested_context_tokens, completion_tokens)?;
            let actual_prompt_tokens = self.tokenizer.encode_user_prompt(&prompt)?.len();
            eprintln!(
                "benchmarking BF16/FP8 context requested={} actual={} pairs={}",
                requested_context_tokens, actual_prompt_tokens, measured_pairs
            );
            for _ in 0..warmup_pairs {
                self.model.set_decode_fp8_enabled(false)?;
                let _reference = self.generate_fixed_steps(&prompt, options)?;
                self.model.set_decode_fp8_enabled(true)?;
                let _candidate = self.generate_fixed_steps(&prompt, options)?;
            }
            let mut bf16 = Vec::with_capacity(measured_pairs);
            let mut fp8 = Vec::with_capacity(measured_pairs);
            let mut paired_tpot_speedups = Vec::with_capacity(measured_pairs);
            let mut paired_ttft_ratios = Vec::with_capacity(measured_pairs);
            for pair in 0..measured_pairs {
                let fp8_first = pair % 2 == 1;
                let (reference, candidate) = if fp8_first {
                    self.model.set_decode_fp8_enabled(true)?;
                    let candidate = self.generate_fixed_steps(&prompt, options)?;
                    self.model.set_decode_fp8_enabled(false)?;
                    let reference = self.generate_fixed_steps(&prompt, options)?;
                    (reference, candidate)
                } else {
                    self.model.set_decode_fp8_enabled(false)?;
                    let reference = self.generate_fixed_steps(&prompt, options)?;
                    self.model.set_decode_fp8_enabled(true)?;
                    let candidate = self.generate_fixed_steps(&prompt, options)?;
                    (reference, candidate)
                };
                ensure!(
                    reference.completion_tokens == completion_tokens
                        && candidate.completion_tokens == completion_tokens,
                    "benchmark generation stopped early: BF16={} FP8={} requested={}",
                    reference.completion_tokens,
                    candidate.completion_tokens,
                    completion_tokens
                );
                let reference_tpot = reference
                    .metrics
                    .tpot_mean_ms
                    .context("missing BF16 benchmark TPOT")?;
                let candidate_tpot = candidate
                    .metrics
                    .tpot_mean_ms
                    .context("missing FP8 benchmark TPOT")?;
                paired_tpot_speedups.push(reference_tpot / candidate_tpot);
                paired_ttft_ratios.push(reference.metrics.ttft_ms / candidate.metrics.ttft_ms);
                bf16.push(reference.metrics);
                fp8.push(candidate.metrics);
            }
            self.model.set_decode_fp8_enabled(false)?;
            workloads.push(Fp8BenchmarkWorkload {
                requested_context_tokens,
                actual_prompt_tokens,
                completion_tokens,
                warmup_pairs,
                measured_pairs,
                bf16: summarize_generation_metrics(&bf16)?,
                fp8: summarize_generation_metrics(&fp8)?,
                paired_tpot_speedup_mean: mean(&paired_tpot_speedups)
                    .context("missing paired TPOT speedup")?,
                paired_tpot_speedup_p50: percentile(&paired_tpot_speedups, 0.50)
                    .context("missing paired TPOT p50 speedup")?,
                paired_tpot_speedup_p95: percentile(&paired_tpot_speedups, 0.95)
                    .context("missing paired TPOT p95 speedup")?,
                paired_tpot_speedup_min: paired_tpot_speedups
                    .iter()
                    .copied()
                    .min_by(f64::total_cmp)
                    .context("missing paired TPOT minimum")?,
                paired_tpot_speedup_max: paired_tpot_speedups
                    .iter()
                    .copied()
                    .max_by(f64::total_cmp)
                    .context("missing paired TPOT maximum")?,
                paired_ttft_ratio_mean: mean(&paired_ttft_ratios)
                    .context("missing paired TTFT ratio")?,
            });
        }
        Ok(Fp8BenchmarkReport {
            schema_version: 1,
            design: "same_process_interleaved_order_balanced_bf16_vs_decode_only_fp8",
            warmup_pairs,
            measured_pairs,
            completion_tokens,
            workloads,
        })
    }

    fn benchmark_prompt(&self, target_tokens: usize, completion_tokens: usize) -> Result<String> {
        ensure!(target_tokens > 0, "benchmark context must be positive");
        let unit =
            "A careful systems benchmark reports workload, hardware, method, and uncertainty. ";
        let suffix = "\nWrite the integers from 1 to 1000, separated by commas.";
        let mut repetitions = 1usize;
        let mut prompt = format!("{unit}{suffix}");
        loop {
            let actual = self.tokenizer.encode_user_prompt(&prompt)?.len();
            if actual >= target_tokens {
                ensure!(
                    actual
                        .checked_add(completion_tokens)
                        .context("benchmark sequence length overflow")?
                        <= self.model.config().max_position_embeddings,
                    "benchmark context {} plus completion {} exceeds model limit {}",
                    actual,
                    completion_tokens,
                    self.model.config().max_position_embeddings
                );
                return Ok(prompt);
            }
            let missing_ratio = target_tokens as f64 / actual.max(1) as f64;
            let next = ((repetitions as f64 * missing_ratio).ceil() as usize)
                .max(repetitions.saturating_add(1));
            repetitions = next;
            prompt = format!("{}{suffix}", unit.repeat(repetitions));
        }
    }

}

fn summarize_generation_metrics(samples: &[GenerationMetrics]) -> Result<Fp8BenchmarkSummary> {
    ensure!(!samples.is_empty(), "cannot summarize an empty benchmark");
    let ttft = samples
        .iter()
        .map(|sample| sample.ttft_ms)
        .collect::<Vec<_>>();
    let tpot = samples
        .iter()
        .map(|sample| sample.tpot_mean_ms.context("benchmark sample has no TPOT"))
        .collect::<Result<Vec<_>>>()?;
    let total = samples
        .iter()
        .map(|sample| sample.total_ms)
        .collect::<Vec<_>>();
    Ok(Fp8BenchmarkSummary {
        ttft_mean_ms: mean(&ttft).context("missing TTFT mean")?,
        ttft_p50_ms: percentile(&ttft, 0.50).context("missing TTFT p50")?,
        ttft_p95_ms: percentile(&ttft, 0.95).context("missing TTFT p95")?,
        tpot_mean_ms: mean(&tpot).context("missing TPOT mean")?,
        tpot_p50_ms: percentile(&tpot, 0.50).context("missing TPOT p50")?,
        tpot_p95_ms: percentile(&tpot, 0.95).context("missing TPOT p95")?,
        total_mean_ms: mean(&total).context("missing total mean")?,
        bf16_pool_hits: samples.iter().map(|sample| sample.bf16_pool_hits).sum(),
        bf16_pool_misses: samples.iter().map(|sample| sample.bf16_pool_misses).sum(),
        fp8_pool_hits: samples.iter().map(|sample| sample.fp8_pool_hits).sum(),
        fp8_pool_misses: samples.iter().map(|sample| sample.fp8_pool_misses).sum(),
        decode_bf16_pool_hits: samples
            .iter()
            .map(|sample| sample.decode_bf16_pool_hits)
            .sum(),
        decode_bf16_pool_misses: samples
            .iter()
            .map(|sample| sample.decode_bf16_pool_misses)
            .sum(),
        decode_fp8_pool_hits: samples
            .iter()
            .map(|sample| sample.decode_fp8_pool_hits)
            .sum(),
        decode_fp8_pool_misses: samples
            .iter()
            .map(|sample| sample.decode_fp8_pool_misses)
            .sum(),
    })
}

