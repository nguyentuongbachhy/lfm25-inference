use std::{env, fs, path::PathBuf};

use anyhow::{Context as _, Result, ensure};

use crate::{cache::KvPageSize, cuda::CudaRuntime, ops::set_atomic_argmax_test_override};

use super::{Fp8PrecisionPolicy, Lfm2Model, RaggedBatchInput};

const BENCH_WARMUP_STEPS: usize = 4;
const BENCH_MEASURED_STEPS: usize = 24;
const CACHE_DECODE_HEADROOM: usize = 64;

// These are the production-eligible shapes for which the target RTX 5060 ABBA
// measurements showed stable mean/p95 gains. B>16 is deliberately excluded
// because the production dispatcher falls back to the legacy implementation.
const BENCH_SHAPES: &[(usize, usize)] = &[
    (1, 128),
    (2, 128),
    (8, 128),
    (16, 128),
    (1, 512),
    (8, 512),
    (1, 2048),
    (8, 2048),
];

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

fn load_model(runtime: &CudaRuntime) -> Result<Lfm2Model> {
    let mut model = Lfm2Model::load(runtime, &model_dir())?;
    let bytes = fs::read(policy_path()).context("failed to read selected FP8 policy")?;
    let policy: Fp8PrecisionPolicy =
        serde_json::from_slice(&bytes).context("failed to parse selected FP8 policy")?;
    let enabled = model.install_fp8_policy(runtime, &policy)?;
    ensure!(enabled > 0, "selected FP8 policy enables no sites");
    Ok(model)
}

fn prefill_cache(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    batch: usize,
    context: usize,
) -> Result<super::BatchModelCache> {
    let page_size = KvPageSize::P16;
    let capacity = context + CACHE_DECODE_HEADROOM;
    let physical_pages = batch
        .checked_mul(capacity.div_ceil(page_size.value()))
        .context("atomic argmax benchmark page count overflow")?;
    let maximum_batch_tokens = batch
        .checked_mul(context)
        .context("atomic argmax benchmark prefill token count overflow")?;
    let mut cache = model.new_batch_cache(
        runtime,
        batch,
        maximum_batch_tokens.max(batch),
        physical_pages,
        page_size,
    )?;
    for slot in 0..batch {
        cache.reserve(slot, capacity)?;
    }

    let mut token_ids = Vec::with_capacity(maximum_batch_tokens);
    let mut positions = Vec::with_capacity(maximum_batch_tokens);
    let mut request_slots = Vec::with_capacity(maximum_batch_tokens);
    let mut segment_offsets = Vec::with_capacity(batch + 1);
    let mut segment_slots = Vec::with_capacity(batch);
    let mut output_rows = Vec::with_capacity(batch);
    segment_offsets.push(0);

    for slot in 0..batch {
        for position in 0..context {
            let token = if position == 0 {
                model.config().bos_token_id
            } else {
                100u32 + u32::try_from((slot * 37 + position * 13) % 4000)?
            };
            token_ids.push(token);
            positions.push(u32::try_from(position)?);
            request_slots.push(u32::try_from(slot)?);
        }
        segment_offsets.push(u32::try_from(token_ids.len())?);
        segment_slots.push(u32::try_from(slot)?);
        output_rows.push(u32::try_from(token_ids.len() - 1)?);
    }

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
    Ok(cache)
}

#[allow(clippy::type_complexity)]
fn decode_metadata(batch: usize) -> Result<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)> {
    let request_slots = (0..batch)
        .map(u32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let segment_offsets = (0..=batch)
        .map(u32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let segment_slots = request_slots.clone();
    let output_rows = request_slots.clone();
    Ok((request_slots, segment_offsets, segment_slots, output_rows))
}

fn forced_tokens(batch: usize, step: usize) -> Result<Vec<u32>> {
    (0..batch)
        .map(|slot| Ok(5000u32 + u32::try_from(step * 17 + slot)?))
        .collect::<Result<Vec<_>>>()
}

#[derive(Debug)]
struct DecodePass {
    samples_ms: Vec<f64>,
    sampled_trace: Vec<Vec<u32>>,
}

fn run_decode_pass(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    batch: usize,
    context: usize,
    atomic_enabled: bool,
) -> Result<DecodePass> {
    set_atomic_argmax_test_override(Some(atomic_enabled));
    let result = (|| {
        let mut cache = prefill_cache(runtime, model, batch, context)?;
        let mut executor = model.new_decode_executor(runtime, batch)?;
        let (request_slots, segment_offsets, segment_slots, output_rows) = decode_metadata(batch)?;
        let total_steps = BENCH_WARMUP_STEPS + BENCH_MEASURED_STEPS;
        let mut sampled_trace = Vec::with_capacity(total_steps);

        for step in 0..BENCH_WARMUP_STEPS {
            let token_ids = forced_tokens(batch, step)?;
            let positions = vec![u32::try_from(context + step)?; batch];
            let sampled = model
                .try_forward_ragged_decode(
                    runtime,
                    &mut cache,
                    &mut executor,
                    &RaggedBatchInput {
                        token_ids: &token_ids,
                        positions: &positions,
                        request_slots: &request_slots,
                        segment_offsets: &segment_offsets,
                        segment_slots: &segment_slots,
                        output_rows: &output_rows,
                        execution_phase: crate::precision::ExecutionPhase::PureDecode,
                    },
                )?
                .context("decode executor rejected atomic argmax warmup input")?;
            sampled_trace.push(runtime.download(sampled)?);
        }
        runtime.synchronize()?;

        let mut samples_ms = Vec::with_capacity(BENCH_MEASURED_STEPS);
        for measured in 0..BENCH_MEASURED_STEPS {
            let step = BENCH_WARMUP_STEPS + measured;
            let token_ids = forced_tokens(batch, step)?;
            let positions = vec![u32::try_from(context + step)?; batch];
            let started = runtime.record_timing_event()?;
            let sampled = model
                .try_forward_ragged_decode(
                    runtime,
                    &mut cache,
                    &mut executor,
                    &RaggedBatchInput {
                        token_ids: &token_ids,
                        positions: &positions,
                        request_slots: &request_slots,
                        segment_offsets: &segment_offsets,
                        segment_slots: &segment_slots,
                        output_rows: &output_rows,
                        execution_phase: crate::precision::ExecutionPhase::PureDecode,
                    },
                )?
                .context("decode executor rejected atomic argmax benchmark input")?;
            let finished = runtime.record_timing_event()?;
            samples_ms.push(runtime.elapsed_ms(&started, &finished)?);
            sampled_trace.push(runtime.download(sampled)?);
        }

        Ok(DecodePass {
            samples_ms,
            sampled_trace,
        })
    })();
    // Always restore normal environment-controlled dispatch, including errors.
    set_atomic_argmax_test_override(None);
    result
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn percentile(values: &[f64], quantile: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * quantile).round() as usize]
}

#[test]
#[ignore = "real checkpoint full-model atomic argmax ABBA benchmark"]
fn bench_production_atomic_argmax_abba() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let model = load_model(&runtime)?;

    for &(batch, context) in BENCH_SHAPES {
        let mut legacy_samples = Vec::with_capacity(BENCH_MEASURED_STEPS * 2);
        let mut atomic_samples = Vec::with_capacity(BENCH_MEASURED_STEPS * 2);
        let mut reference_trace: Option<Vec<Vec<u32>>> = None;
        let mut top1_agreement = true;

        // Balanced ABBA across complete decode passes. Every pass starts from
        // the same deterministic prefill and receives the same forced token
        // history. The entire warmup+measured sampled trace must be identical.
        for atomic_enabled in [false, true, true, false] {
            let pass = run_decode_pass(&runtime, &model, batch, context, atomic_enabled)?;
            match &reference_trace {
                Some(reference) => top1_agreement &= pass.sampled_trace == *reference,
                None => reference_trace = Some(pass.sampled_trace.clone()),
            }
            if atomic_enabled {
                atomic_samples.extend(pass.samples_ms);
            } else {
                legacy_samples.extend(pass.samples_ms);
            }
        }

        let legacy_mean = mean(&legacy_samples);
        let atomic_mean = mean(&atomic_samples);
        let legacy_p95 = percentile(&legacy_samples, 0.95);
        let atomic_p95 = percentile(&atomic_samples, 0.95);
        println!(
            "atomic_argmax_production B={} C={} legacy_mean_ms={:.6} atomic_mean_ms={:.6} mean_speedup={:.4}x saving_us={:.3} legacy_p95_ms={:.6} atomic_p95_ms={:.6} p95_speedup={:.4}x top1_agreement={}",
            batch,
            context,
            legacy_mean,
            atomic_mean,
            legacy_mean / atomic_mean,
            (legacy_mean - atomic_mean) * 1000.0,
            legacy_p95,
            atomic_p95,
            legacy_p95 / atomic_p95,
            top1_agreement,
        );
        ensure!(
            top1_agreement,
            "atomic argmax production ABBA sampled-trace mismatch at B={batch} C={context}"
        );
    }

    Ok(())
}
