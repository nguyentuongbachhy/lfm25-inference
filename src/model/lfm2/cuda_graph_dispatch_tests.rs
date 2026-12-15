use std::{env, fs, path::PathBuf, time::Instant};

use anyhow::{Context as _, Result, ensure};

use crate::{cache::KvPageSize, cuda::CudaRuntime, model::Fp8PrecisionPolicy};

use super::*;

const WARMUP_STEPS: usize = 4;
const MEASURED_STEPS: usize = 16;
const CACHE_HEADROOM: usize = 64;
const SHAPES: &[(usize, usize)] = &[(1, 4096), (1, 4352)];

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
    ensure!(
        model.install_fp8_policy(runtime, &policy)? > 0,
        "selected FP8 policy enables no sites"
    );
    Ok(model)
}

fn prefill_cache(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    batch: usize,
    context: usize,
) -> Result<BatchModelCache> {
    let page_size = KvPageSize::P16;
    let capacity = context + CACHE_HEADROOM;
    let physical_pages = batch
        .checked_mul(capacity.div_ceil(page_size.value()))
        .context("CUDA Graph dispatch page count overflow")?;
    let maximum_batch_tokens = batch
        .checked_mul(context)
        .context("CUDA Graph dispatch token count overflow")?;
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
            token_ids.push(if position == 0 {
                model.config().bos_token_id
            } else {
                100u32 + u32::try_from((slot * 37 + position * 13) % 4000)?
            });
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

struct DispatchPass {
    gpu_ms: Vec<f64>,
    submit_us: Vec<f64>,
    trace: Vec<Vec<u32>>,
}

fn run_pass(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    batch: usize,
    context: usize,
    graph_enabled: bool,
) -> Result<DispatchPass> {
    let mut cache = prefill_cache(runtime, model, batch, context)?;
    let mut executor = model.new_decode_executor(runtime, batch)?;
    executor.set_cuda_graphs_enabled_for_test(graph_enabled);

    let request_slots = (0..batch)
        .map(u32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let segment_offsets = (0..=batch)
        .map(u32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let segment_slots = request_slots.clone();
    let output_rows = request_slots.clone();
    let total_steps = WARMUP_STEPS + MEASURED_STEPS;
    let mut gpu_ms = Vec::with_capacity(MEASURED_STEPS);
    let mut submit_us = Vec::with_capacity(MEASURED_STEPS);
    let mut trace = Vec::with_capacity(total_steps);

    for step in 0..total_steps {
        let token_ids = (0..batch)
            .map(|slot| Ok(5000u32 + u32::try_from(step * 17 + slot)?))
            .collect::<Result<Vec<_>>>()?;
        let positions = vec![u32::try_from(context + step)?; batch];
        let input = RaggedBatchInput {
            token_ids: &token_ids,
            positions: &positions,
            request_slots: &request_slots,
            segment_offsets: &segment_offsets,
            segment_slots: &segment_slots,
            output_rows: &output_rows,
            execution_phase: crate::precision::ExecutionPhase::PureDecode,
        };

        let gpu_started = runtime.record_timing_event()?;
        let submit_started = Instant::now();
        let sampled = model
            .try_forward_ragged_decode(runtime, &mut cache, &mut executor, &input)?
            .context("production decode dispatch unexpectedly fell back")?;
        let gpu_finished = runtime.record_timing_event()?;
        let submit = submit_started.elapsed().as_secs_f64() * 1_000_000.0;
        let elapsed = runtime.elapsed_ms(&gpu_started, &gpu_finished)?;
        trace.push(runtime.download(sampled)?);

        if step >= WARMUP_STEPS {
            gpu_ms.push(elapsed);
            submit_us.push(submit);
        }
    }
    Ok(DispatchPass {
        gpu_ms,
        submit_us,
        trace,
    })
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn percentile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    sorted[((sorted.len() - 1) as f64 * q).round() as usize]
}

#[test]
#[ignore = "real-checkpoint production CUDA Graph dispatch ABBA benchmark"]
fn bench_cuda_graph_production_dispatch_abba() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    ensure!(
        runtime.graph_capture_compatible(),
        "set LFM25_CUDA_GRAPHS=1 before running the production dispatch gate"
    );
    let model = load_model(&runtime)?;

    for &(batch, context) in SHAPES {
        let mut direct_gpu = Vec::with_capacity(MEASURED_STEPS * 2);
        let mut graph_gpu = Vec::with_capacity(MEASURED_STEPS * 2);
        let mut direct_submit = Vec::with_capacity(MEASURED_STEPS * 2);
        let mut graph_submit = Vec::with_capacity(MEASURED_STEPS * 2);
        let mut reference_trace: Option<Vec<Vec<u32>>> = None;
        let mut top1_agreement = true;

        for graph_enabled in [false, true, true, false] {
            let pass = run_pass(&runtime, &model, batch, context, graph_enabled)?;
            match &reference_trace {
                Some(reference) => top1_agreement &= pass.trace == *reference,
                None => reference_trace = Some(pass.trace.clone()),
            }
            if graph_enabled {
                graph_gpu.extend(pass.gpu_ms);
                graph_submit.extend(pass.submit_us);
            } else {
                direct_gpu.extend(pass.gpu_ms);
                direct_submit.extend(pass.submit_us);
            }
        }

        ensure!(
            top1_agreement,
            "production CUDA Graph token trace mismatch at B={batch} C={context}"
        );
        let direct_mean = mean(&direct_gpu);
        let graph_mean = mean(&graph_gpu);
        let direct_p95 = percentile(&direct_gpu, 0.95);
        let graph_p95 = percentile(&graph_gpu, 0.95);
        let direct_submit_mean = mean(&direct_submit);
        let graph_submit_mean = mean(&graph_submit);
        println!(
            "cuda_graph_production_dispatch B={} C={} direct_mean_ms={:.6} graph_mean_ms={:.6} mean_speedup={:.4}x direct_p95_ms={:.6} graph_p95_ms={:.6} p95_speedup={:.4}x direct_submit_us={:.3} graph_submit_us={:.3} submit_speedup={:.4}x top1_agreement={}",
            batch,
            context,
            direct_mean,
            graph_mean,
            direct_mean / graph_mean,
            direct_p95,
            graph_p95,
            direct_p95 / graph_p95,
            direct_submit_mean,
            graph_submit_mean,
            direct_submit_mean / graph_submit_mean,
            top1_agreement,
        );
    }
    Ok(())
}

#[test]
fn expanded_multibatch_cuda_graphs_exact_parity() -> Result<()> {
    if !model_dir().exists() || !policy_path().exists() {
        return Ok(());
    }
    let runtime = CudaRuntime::new(0)?;
    let model = load_model(&runtime)?;
    for &(batch, context) in &[
        (1usize, 32usize),
        (1, 512),
        (2, 32),
        (4, 32),
        (8, 32),
        (16, 32),
        (2, 256),
        (4, 256),
        (8, 256),
        (16, 256),
    ] {
        let mut direct_gpu = Vec::new();
        let mut graph_gpu = Vec::new();
        let mut direct_submit = Vec::new();
        let mut graph_submit = Vec::new();
        let mut reference_trace: Option<Vec<Vec<u32>>> = None;

        for expanded in [false, true, true, false] {
            let mut cache = prefill_cache(&runtime, &model, batch, context)?;
            let mut executor = model.new_decode_executor(&runtime, batch)?;
            executor.set_cuda_graphs_enabled_for_test(expanded);
            executor.set_expanded_cuda_graphs_for_test(expanded);

            let request_slots: Vec<u32> = (0..batch).map(|i| i as u32).collect();
            let segment_offsets: Vec<u32> = (0..=batch).map(|i| i as u32).collect();
            let mut trace = Vec::with_capacity(WARMUP_STEPS + MEASURED_STEPS);

            for step in 0..(WARMUP_STEPS + MEASURED_STEPS) {
                let token_ids: Vec<u32> = (0..batch)
                    .map(|slot| 5000u32 + (step * 17 + slot) as u32)
                    .collect();
                let positions = vec![(context + step) as u32; batch];
                let input = RaggedBatchInput {
                    token_ids: &token_ids,
                    positions: &positions,
                    request_slots: &request_slots,
                    segment_offsets: &segment_offsets,
                    segment_slots: &request_slots,
                    output_rows: &request_slots,
                    execution_phase: crate::precision::ExecutionPhase::PureDecode,
                };
                let gpu_started = runtime.record_timing_event()?;
                let submit_started = Instant::now();
                let sampled = model
                    .try_forward_ragged_decode(&runtime, &mut cache, &mut executor, &input)?
                    .context("decode dispatch fell back")?;
                let gpu_finished = runtime.record_timing_event()?;
                let submit = submit_started.elapsed().as_secs_f64() * 1_000_000.0;
                let elapsed = runtime.elapsed_ms(&gpu_started, &gpu_finished)?;
                trace.push(runtime.download(sampled)?);
                if step >= WARMUP_STEPS {
                    if expanded {
                        graph_gpu.push(elapsed);
                        graph_submit.push(submit);
                    } else {
                        direct_gpu.push(elapsed);
                        direct_submit.push(submit);
                    }
                }
            }
            if let Some(ref expected) = reference_trace {
                ensure!(
                    trace == *expected,
                    "expanded CUDA Graph trace mismatch at B={batch} C={context}"
                );
            } else {
                reference_trace = Some(trace);
            }
        }
        let d_mean = mean(&direct_gpu);
        let g_mean = mean(&graph_gpu);
        let d_p95 = percentile(&direct_gpu, 0.95);
        let g_p95 = percentile(&graph_gpu, 0.95);
        let d_sub = mean(&direct_submit);
        let g_sub = mean(&graph_submit);
        eprintln!(
            "expanded_cuda_graph_abba B={batch} C={context} direct_ms={d_mean:.4} graph_ms={g_mean:.4} speedup={:.4}x direct_p95={d_p95:.4} graph_p95={g_p95:.4} p95_speedup={:.4}x submit_us={d_sub:.1}->{g_sub:.1} ({:.1}x) exact=true",
            d_mean / g_mean,
            d_p95 / g_p95,
            d_sub / g_sub,
        );
    }

    // Verify logits-only CUDA Graph replay (used by stochastic sampling & JSON grammar)
    // matches eager logits-only bit-for-bit across all 65,536 vocab logits!
    for &(batch, context) in &[(1usize, 32usize), (4, 64)] {
        let mut ref_logits_steps: Option<Vec<Vec<u16>>> = None;
        for graph_on in [false, true] {
            let mut cache = prefill_cache(&runtime, &model, batch, context)?;
            let mut executor = model.new_decode_executor(&runtime, batch)?;
            executor.set_cuda_graphs_enabled_for_test(graph_on);
            executor.set_expanded_cuda_graphs_for_test(graph_on);
            let request_slots: Vec<u32> = (0..batch).map(|i| i as u32).collect();
            let segment_offsets: Vec<u32> = (0..=batch).map(|i| i as u32).collect();
            let mut steps = Vec::new();
            for step in 0..4usize {
                let token_ids: Vec<u32> = (0..batch)
                    .map(|slot| 4000u32 + (step * 19 + slot) as u32)
                    .collect();
                let positions = vec![(context + step) as u32; batch];
                let input = RaggedBatchInput {
                    token_ids: &token_ids,
                    positions: &positions,
                    request_slots: &request_slots,
                    segment_offsets: &segment_offsets,
                    segment_slots: &request_slots,
                    output_rows: &request_slots,
                    execution_phase: crate::precision::ExecutionPhase::PureDecode,
                };
                let (logits, _) = model
                    .try_forward_ragged_decode_logits(&runtime, &mut cache, &mut executor, &input)?
                    .context("logits-only decode fell back")?;
                let bits: Vec<u16> = runtime
                    .download(logits)?
                    .into_iter()
                    .map(half::bf16::to_bits)
                    .collect();
                steps.push(bits);
            }
            if let Some(ref expected) = ref_logits_steps {
                ensure!(
                    steps == *expected,
                    "logits-only CUDA Graph mismatch at B={batch} C={context}"
                );
            } else {
                ref_logits_steps = Some(steps);
            }
        }
    }
    Ok(())
}
