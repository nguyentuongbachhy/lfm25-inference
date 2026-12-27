use std::{
    sync::atomic::Ordering,
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context as _, Result, ensure};
use half::bf16;
use tokio::sync::mpsc;

use crate::{
    cache::PageRadixCache,
    model::{ConvCheckpointPool, RaggedBatchInput},
    ops,
    scheduler::{RequestInit, RequestPhase, RequestSlotId, RequestSlots, ScheduledWork, Scheduler},
};

use super::{
    ContinuousEngineConfig, Engine, PreparedRequest, ResponseState, ServingError,
    ServingOwnerReport, finish_request, monotonic_us, warm_serving_path,
};

const RADIX_KV_BUDGET_DIVISOR: usize = 4;

struct PrefixReuse<'a> {
    radix: &'a mut PageRadixCache,
    checkpoints: &'a mut ConvCheckpointPool,
    matched_pages: &'a mut Vec<u32>,
}

pub(super) fn run_owner_radix(
    engine: Engine,
    config: ContinuousEngineConfig,
    mut receiver: mpsc::Receiver<PreparedRequest>,
    ready: std::sync::mpsc::SyncSender<()>,
) -> Result<ServingOwnerReport> {
    let mut cache = engine.model.new_batch_cache_with_precision(
        &engine.runtime,
        config.maximum_request_slots,
        config.maximum_batch_tokens,
        config.physical_kv_pages,
        engine.config.kv_page_size,
        engine.config.kv_precision,
    )?;
    let mut slots =
        RequestSlots::new(config.maximum_request_slots, config.maximum_sequence_tokens)?;
    let mut responses: Vec<ResponseState> = (0..config.maximum_request_slots)
        .map(|_| ResponseState::vacant(config.maximum_sequence_tokens))
        .collect();
    let mut scheduler = Scheduler::new(
        config.maximum_request_slots,
        config.scheduler,
        config.cost_model.clone(),
    )?;
    let mut work = Vec::with_capacity(config.maximum_request_slots + 1);
    let mut token_ids = Vec::with_capacity(config.maximum_batch_tokens);
    let mut positions = Vec::with_capacity(config.maximum_batch_tokens);
    let mut request_slots = Vec::with_capacity(config.maximum_batch_tokens);
    let mut segment_offsets = Vec::with_capacity(config.maximum_request_slots + 2);
    let mut segment_slots = Vec::with_capacity(config.maximum_request_slots + 1);
    let mut output_rows = Vec::with_capacity(config.maximum_request_slots + 1);
    let mut finished = Vec::with_capacity(config.maximum_request_slots);
    let mut sampled_host = engine
        .runtime
        .pinned_u32(config.maximum_request_slots + 1)?;

    warm_serving_path(&engine, &config, &mut cache)?;
    let mut decode_executor = engine
        .model
        .new_decode_executor(&engine.runtime, config.maximum_request_slots)?;

    let prefix_page_budget = (config.physical_kv_pages / RADIX_KV_BUDGET_DIVISOR).max(1);
    let mut radix = PageRadixCache::new(engine.config.kv_page_size, prefix_page_budget)?;
    let convolution_layers = engine
        .model
        .config()
        .layer_types
        .iter()
        .filter(|kind| kind.as_str() != "full_attention")
        .count();
    let mut checkpoints = ConvCheckpointPool::new(
        &engine.runtime,
        convolution_layers,
        config.conv_checkpoint_capacity,
        engine.model.config().hidden_size,
        engine.model.config().conv_l_cache - 1,
    )?;
    let mut matched_pages = Vec::with_capacity(
        config
            .maximum_sequence_tokens
            .div_ceil(engine.config.kv_page_size.value()),
    );
    let mut grammar_vocab: Option<crate::generation::JsonGrammarVocab> = None;
    let mut grammar_vocab_builder = {
        let tok = engine.tokenizer_clone();
        let vocab_size = engine.model.config().vocab_size;
        let eos = engine.model.config().eos_token_id;
        Some(
            std::thread::Builder::new()
                .name("json-grammar-vocab".to_string())
                .spawn(move || {
                    let started = Instant::now();
                    let vocab =
                        crate::generation::JsonGrammarVocab::from_tokenizer(&tok, vocab_size, eos);
                    (vocab, started.elapsed().as_secs_f64() * 1000.0)
                })
                .context("failed to spawn JSON grammar vocab builder")?,
        )
    };
    let mut sampling_workspace = ops::SamplingWorkspace::new(
        &engine.runtime,
        config.maximum_request_slots + 1,
        engine.model.config().vocab_size,
    )?;
    let mut sampling_temps: Vec<f32> = Vec::with_capacity(config.maximum_request_slots + 1);
    let mut sampling_top_ks: Vec<u32> = Vec::with_capacity(config.maximum_request_slots + 1);
    let mut sampling_top_ps: Vec<f32> = Vec::with_capacity(config.maximum_request_slots + 1);
    let mut sampling_reps: Vec<f32> = Vec::with_capacity(config.maximum_request_slots + 1);
    let mut sampling_rngs: Vec<u64> = Vec::with_capacity(config.maximum_request_slots + 1);
    let mut sampling_hist_tokens: Vec<u32> = Vec::new();
    let mut sampling_hist_offsets: Vec<u32> = Vec::with_capacity(config.maximum_request_slots + 2);
    let mut mask_flags: Vec<u8> = Vec::with_capacity(config.maximum_request_slots + 1);
    let mut mask_bits: Vec<u32> = Vec::new();

    let gpu_started_ev = engine.runtime.create_timing_event()?;
    let gpu_finished_ev = engine.runtime.create_timing_event()?;
    let copy_finished_ev = engine.runtime.create_timing_event()?;

    cache.begin_serving_measurement();
    let serving_bf16_pool_started = engine.runtime.bf16_pool_stats();
    let serving_fp8_pool_started = engine.runtime.fp8_pool_stats();
    ready
        .send(())
        .map_err(|_| anyhow::anyhow!("async frontend stopped before GPU owner became ready"))?;
    let owner_started = Instant::now();
    let mut engine_steps = 0u64;
    let mut completed_requests = 0u64;
    let mut generated_tokens = 0u64;
    let mut model_input_tokens = 0u64;
    let mut maximum_active_requests = 0usize;

    let diag_local = config
        .diagnostics
        .clone()
        .unwrap_or_else(|| std::sync::Arc::new(super::AdmissionDiagnostics::new()));
    let diag = diag_local.as_ref();
    diag.kv_total_pages
        .store(cache.kv_snapshot().total_pages as u64, Ordering::Relaxed);

    loop {
        while let Ok(request) = receiver.try_recv() {
            admit_request_radix(
                &engine,
                &config,
                &scheduler,
                diag,
                &mut cache,
                &mut slots,
                &mut responses,
                PrefixReuse {
                    radix: &mut radix,
                    checkpoints: &mut checkpoints,
                    matched_pages: &mut matched_pages,
                },
                request,
            )?;
        }
        let completed_before_reap = completed_requests;
        reap_disconnected_requests(
            &engine,
            &mut cache,
            &mut slots,
            &mut responses,
            &mut finished,
            &mut completed_requests,
        )?;
        let reaped = completed_requests.saturating_sub(completed_before_reap);
        if reaped > 0 {
            diag.cancelled_total.fetch_add(reaped, Ordering::Relaxed);
        }
        if slots.free_count() == config.maximum_request_slots {
            let Some(request) = receiver.blocking_recv() else {
                break;
            };
            admit_request_radix(
                &engine,
                &config,
                &scheduler,
                diag,
                &mut cache,
                &mut slots,
                &mut responses,
                PrefixReuse {
                    radix: &mut radix,
                    checkpoints: &mut checkpoints,
                    matched_pages: &mut matched_pages,
                },
                request,
            )?;
            continue;
        }

        if config.prefix_cache_enabled
            && let Err(err) = refresh_unscheduled_prefixes(
                &engine,
                &mut cache,
                &mut slots,
                &mut responses,
                &mut radix,
                &checkpoints,
                &mut matched_pages,
            )
        {
            eprintln!("warning: prefix cache refresh skipped after error: {err:#}");
        }

        maximum_active_requests = maximum_active_requests.max(
            config
                .maximum_request_slots
                .saturating_sub(slots.free_count()),
        );

        let scheduler_started = Instant::now();
        let now_us = monotonic_us();
        work.clear();
        let (predicted_step_ms, decode_regime, prefill_regime, is_pure_decode_step) = {
            let plan = scheduler.schedule(&slots, now_us);
            work.extend_from_slice(plan.work());
            (
                plan.predicted_ms,
                plan.decode_regime,
                plan.prefill_regime,
                plan.decode_count > 0 && plan.prefill_tokens == 0,
            )
        };
        let split_truncated = if config.prefix_cache_enabled {
            split_prefill_at_reusable_boundary(
                &mut work,
                &slots,
                engine.config.kv_page_size.value(),
            )?
        } else {
            false
        };
        if work.is_empty() {
            thread::sleep(Duration::from_micros(100));
            continue;
        }
        engine_steps = engine_steps.saturating_add(1);
        let scheduler_elapsed_ms = scheduler_started.elapsed().as_secs_f64() * 1000.0;
        token_ids.clear();
        positions.clear();
        request_slots.clear();
        segment_offsets.clear();
        segment_slots.clear();
        output_rows.clear();
        segment_offsets.push(0);
        for item in &work {
            let (slot_id, start, length) = match *item {
                ScheduledWork::Decode { slot } => {
                    let request = slots.get(slot)?;
                    (slot, request.tokens().len() - 1, 1)
                }
                ScheduledWork::Prefill { slot, tokens } => {
                    let request = slots.get(slot)?;
                    let remaining = request.prompt_len.saturating_sub(request.prefilled);
                    (slot, request.prefilled, tokens.min(remaining))
                }
            };
            let request = slots.get(slot_id)?;
            let end = start
                .checked_add(length)
                .context("scheduled token range overflow")?;
            ensure!(
                end <= request.tokens().len(),
                "scheduled token range exceeds request"
            );
            token_ids.extend_from_slice(&request.tokens()[start..end]);
            for position in start..end {
                positions.push(u32::try_from(position)?);
            }
            request_slots.extend(std::iter::repeat_n(slot_id.0, length));
            segment_offsets.push(u32::try_from(token_ids.len())?);
            segment_slots.push(slot_id.0);
            output_rows.push(u32::try_from(token_ids.len() - 1)?);
        }
        model_input_tokens = model_input_tokens.saturating_add(token_ids.len() as u64);
        let step_started = Instant::now();
        for item in &work {
            let slot = match *item {
                ScheduledWork::Decode { slot } | ScheduledWork::Prefill { slot, .. } => slot,
            };
            let state = &mut responses[slot.0 as usize];
            state.scheduler_cpu_ms += scheduler_elapsed_ms;
            if state.first_scheduled.is_none() {
                state.first_scheduled = Some(step_started);
            }
        }
        let needs_custom_sampling = work.iter().any(|item| {
            let slot = match *item {
                ScheduledWork::Decode { slot } | ScheduledWork::Prefill { slot, .. } => slot,
            };
            let state = &responses[slot.0 as usize];
            !state.sampling.is_greedy() || state.grammar.is_some()
        });
        let has_grammar_row = needs_custom_sampling
            && work.iter().any(|item| {
                let slot = match *item {
                    ScheduledWork::Decode { slot } | ScheduledWork::Prefill { slot, .. } => slot,
                };
                responses[slot.0 as usize].grammar.is_some()
            });
        if has_grammar_row && grammar_vocab.is_none() {
            if let Some(handle) = grammar_vocab_builder.take() {
                match handle.join() {
                    Ok((Ok(vocab), elapsed_ms)) => {
                        eprintln!(
                            "json grammar vocab ready (built off GPU-owner thread in {elapsed_ms:.2} ms)"
                        );
                        grammar_vocab = Some(vocab);
                    }
                    Ok((Err(err), _)) => return Err(err),
                    Err(_) => anyhow::bail!("JSON grammar vocab builder thread panicked"),
                }
            } else {
                let vocab = crate::generation::JsonGrammarVocab::from_tokenizer(
                    &engine.tokenizer_clone(),
                    engine.model.config().vocab_size,
                    engine.model.config().eos_token_id,
                )?;
                grammar_vocab = Some(vocab);
            }
        }
        let bf16_pool_started = engine.runtime.bf16_pool_stats();
        let fp8_pool_started = engine.runtime.fp8_pool_stats();
        engine.runtime.record_into_timing_event(&gpu_started_ev)?;
        let submit_started = Instant::now();
        let has_decode = work
            .iter()
            .any(|item| matches!(item, ScheduledWork::Decode { .. }));
        let has_prefill = work
            .iter()
            .any(|item| matches!(item, ScheduledWork::Prefill { .. }));
        let execution_phase = match (has_decode, has_prefill) {
            (true, false) => crate::precision::ExecutionPhase::PureDecode,
            (false, true) => crate::precision::ExecutionPhase::PurePrefill,
            _ => crate::precision::ExecutionPhase::MixedPrefillDecode,
        };
        let input = RaggedBatchInput {
            token_ids: &token_ids,
            positions: &positions,
            request_slots: &request_slots,
            segment_offsets: &segment_offsets,
            segment_slots: &segment_slots,
            output_rows: &output_rows,
            execution_phase,
        };

        let any_row_emits = work.iter().any(|item| match *item {
            ScheduledWork::Decode { .. } => true,
            ScheduledWork::Prefill { slot, tokens } => slots
                .get(slot)
                .is_ok_and(|req| req.prefilled.saturating_add(tokens) >= req.prompt_len),
        });

        let mut fallback_sampled;
        let (submit_cpu_ms, gpu_ms, d2h_ms) = if !any_row_emits {
            engine
                .model
                .forward_ragged_batch_no_logits(&engine.runtime, &mut cache, input)?;
            engine.runtime.record_into_timing_event(&gpu_finished_ev)?;
            let submit_cpu_ms = submit_started.elapsed().as_secs_f64() * 1000.0;
            let gpu_ms = engine
                .runtime
                .elapsed_ms(&gpu_started_ev, &gpu_finished_ev)?;
            (submit_cpu_ms, gpu_ms, 0.0)
        } else {
            let sampled = if !needs_custom_sampling {
                match engine.model.try_forward_ragged_decode(
                    &engine.runtime,
                    &mut cache,
                    &mut decode_executor,
                    &input,
                )? {
                    Some(sampled) => sampled,
                    None => {
                        let logits = engine.model.forward_ragged_batch(
                            &engine.runtime,
                            &mut cache,
                            input,
                        )?;
                        fallback_sampled = ops::argmax_rows_bf16(&engine.runtime, &logits)?;
                        &fallback_sampled
                    }
                }
            } else {
                let mut fallback_logits;
                let (logits_mut, sampled_mut) =
                    match engine.model.try_forward_ragged_decode_logits(
                        &engine.runtime,
                        &mut cache,
                        &mut decode_executor,
                        &input,
                    )? {
                        Some((logits, sampled)) => (logits, sampled),
                        None => {
                            fallback_logits = engine.model.forward_ragged_batch(
                                &engine.runtime,
                                &mut cache,
                                input,
                            )?;
                            fallback_sampled = engine
                                .runtime
                                .alloc_u32(crate::tensor::Shape::new([work.len()]))?;
                            (&mut fallback_logits, &mut fallback_sampled)
                        }
                    };

                if has_grammar_row {
                    let vocab = grammar_vocab
                        .as_ref()
                        .expect("grammar vocab initialized above");
                    let words = vocab.mask_words();
                    mask_flags.clear();
                    mask_bits.resize(work.len() * words, 0u32);
                    for (row, item) in work.iter().enumerate() {
                        let slot = match *item {
                            ScheduledWork::Decode { slot }
                            | ScheduledWork::Prefill { slot, .. } => slot,
                        };
                        let state = &responses[slot.0 as usize];
                        // Only mask rows that will emit a token on this step (decode or final prefill chunk).
                        let will_emit = match *item {
                            ScheduledWork::Decode { .. } => true,
                            ScheduledWork::Prefill { tokens, .. } => {
                                let req = slots.get(slot)?;
                                req.prefilled.saturating_add(tokens) >= req.prompt_len
                            }
                        };
                        if will_emit && let Some(grammar) = &state.grammar {
                            mask_flags.push(1);
                            let row_slice = &mut mask_bits[row * words..(row + 1) * words];
                            vocab.fill_allowed_mask(grammar, row_slice);
                        } else {
                            mask_flags.push(0);
                        }
                    }
                    if mask_flags.iter().any(|&f| f != 0) {
                        sampling_workspace.apply_logit_mask_bf16_inplace(
                            &engine.runtime,
                            logits_mut,
                            &mask_bits,
                            &mask_flags,
                            words,
                        )?;
                    }
                }

                let all_emitting_greedy = work.iter().all(|item| {
                    let (slot, will_emit) = match *item {
                        ScheduledWork::Decode { slot } => (slot, true),
                        ScheduledWork::Prefill { slot, tokens } => {
                            let ok = slots.get(slot).is_ok_and(|req| {
                                req.prefilled.saturating_add(tokens) >= req.prompt_len
                            });
                            (slot, ok)
                        }
                    };
                    !will_emit || responses[slot.0 as usize].sampling.is_greedy()
                });

                if all_emitting_greedy {
                    // Specialized fast dispatch for greedy structured-JSON rows: skip general
                    // stochastic sampling kernel and use scratchless argmax directly.
                    ops::argmax_rows_bf16_into(&engine.runtime, logits_mut, sampled_mut)?;
                } else {
                    sampling_temps.clear();
                    sampling_top_ks.clear();
                    sampling_top_ps.clear();
                    sampling_reps.clear();
                    sampling_rngs.clear();
                    sampling_hist_tokens.clear();
                    sampling_hist_offsets.clear();
                    sampling_hist_offsets.push(0);
                    let mut row_will_emit = Vec::with_capacity(work.len());
                    let vocab_size = engine.model.config().vocab_size;
                    for item in &work {
                        let (slot, will_emit) = match *item {
                            ScheduledWork::Decode { slot } => (slot, true),
                            ScheduledWork::Prefill { slot, tokens } => {
                                let req = slots.get(slot)?;
                                (slot, req.prefilled.saturating_add(tokens) >= req.prompt_len)
                            }
                        };
                        row_will_emit.push(will_emit);
                        if !will_emit {
                            sampling_temps.push(0.0);
                            sampling_top_ks.push(0);
                            sampling_top_ps.push(1.0);
                            sampling_reps.push(1.0);
                            sampling_rngs.push(0);
                            sampling_hist_offsets.push(
                                u32::try_from(sampling_hist_tokens.len()).unwrap_or(u32::MAX),
                            );
                            continue;
                        }
                        let state = &responses[slot.0 as usize];
                        sampling_temps.push(state.sampling.temperature);
                        sampling_top_ks.push(
                            u32::try_from(state.sampling.top_k.min(vocab_size)).unwrap_or(u32::MAX),
                        );
                        sampling_top_ps.push(state.sampling.top_p);
                        sampling_reps.push(state.sampling.repetition_penalty);
                        sampling_rngs.push(state.rng_state);
                        if state.sampling.repetition_penalty > 1.0 {
                            let req = slots.get(slot)?;
                            sampling_hist_tokens.extend_from_slice(req.tokens());
                        }
                        sampling_hist_offsets
                            .push(u32::try_from(sampling_hist_tokens.len()).unwrap_or(u32::MAX));
                    }

                    sampling_workspace.sample_rows_bf16_into(
                        &engine.runtime,
                        logits_mut,
                        ops::BatchedSamplingParams {
                            temperatures: &sampling_temps,
                            top_ks: &sampling_top_ks,
                            top_ps: &sampling_top_ps,
                            repetition_penalties: &sampling_reps,
                            history_tokens: &sampling_hist_tokens,
                            history_offsets: &sampling_hist_offsets,
                            rng_states: &mut sampling_rngs,
                        },
                        sampled_mut,
                    )?;

                    for (row, item) in work.iter().enumerate() {
                        if !row_will_emit[row] {
                            continue;
                        }
                        let slot = match *item {
                            ScheduledWork::Decode { slot }
                            | ScheduledWork::Prefill { slot, .. } => slot,
                        };
                        responses[slot.0 as usize].rng_state = sampling_rngs[row];
                    }
                }
                &*sampled_mut
            };
            engine.runtime.record_into_timing_event(&gpu_finished_ev)?;
            let submit_cpu_ms = submit_started.elapsed().as_secs_f64() * 1000.0;

            enqueue_sampled_download(&engine, sampled, &mut sampled_host)?;
            engine.runtime.record_into_timing_event(&copy_finished_ev)?;
            // Synchronizing the copy-complete event waits for both model execution
            // and the following D2H copy. The GPU-complete event is therefore ready
            // when its interval is queried below, removing the host scheduling gap
            // between the two operations without changing their measured boundaries.
            let d2h_ms = engine
                .runtime
                .elapsed_ms(&gpu_finished_ev, &copy_finished_ev)?;
            let gpu_ms = engine
                .runtime
                .elapsed_ms(&gpu_started_ev, &gpu_finished_ev)?;
            (submit_cpu_ms, gpu_ms, d2h_ms)
        };
        if is_pure_decode_step {
            scheduler.observe_step_latency(decode_regime, predicted_step_ms, gpu_ms);
        } else if !split_truncated && let Some(p_regime) = prefill_regime {
            scheduler.observe_prefill_step_latency(p_regime, predicted_step_ms, gpu_ms);
        }
        let sampled = if any_row_emits {
            sampled_host
                .as_slice()
                .context("failed to synchronize pinned token output")?
        } else {
            &[]
        };
        let bf16_pool_finished = engine.runtime.bf16_pool_stats();
        let fp8_pool_finished = engine.runtime.fp8_pool_stats();
        let bf16_hits = bf16_pool_finished
            .hits
            .saturating_sub(bf16_pool_started.hits);
        let bf16_misses = bf16_pool_finished
            .misses
            .saturating_sub(bf16_pool_started.misses);
        let fp8_hits = fp8_pool_finished.hits.saturating_sub(fp8_pool_started.hits);
        let fp8_misses = fp8_pool_finished
            .misses
            .saturating_sub(fp8_pool_started.misses);
        let token_ready = Instant::now();
        let token_ready_us = monotonic_us();
        let step_ms = token_ready.duration_since(step_started).as_secs_f64() * 1000.0;
        if config.trace_steps
            && work
                .iter()
                .any(|item| matches!(item, ScheduledWork::Prefill { .. }))
        {
            eprintln!(
                "radix_serving_step tokens={} segments={} wall_ms={step_ms:.3} submit_cpu_ms={submit_cpu_ms:.3} gpu_ms={gpu_ms:.3} d2h_ms={d2h_ms:.3} bf16_hits={bf16_hits} bf16_misses={bf16_misses} bf16_retained={} bf16_dropped={}",
                token_ids.len(),
                work.len(),
                bf16_pool_finished.available_elements,
                bf16_pool_finished.dropped_elements,
            );
        }

        finished.clear();
        for (row, item) in work.iter().enumerate() {
            let slot = match *item {
                ScheduledWork::Decode { slot } | ScheduledWork::Prefill { slot, .. } => slot,
            };
            let request = slots.get_mut(slot)?;
            if let ScheduledWork::Prefill { tokens, .. } = *item {
                let state = &mut responses[slot.0 as usize];
                state.prefill_step_ms += gpu_ms;
                state.prefill_submit_cpu_ms += submit_cpu_ms;
                state.prefill_d2h_ms += d2h_ms;
                state.bf16_pool_hits = state.bf16_pool_hits.saturating_add(bf16_hits);
                state.bf16_pool_misses = state.bf16_pool_misses.saturating_add(bf16_misses);
                state.fp8_pool_hits = state.fp8_pool_hits.saturating_add(fp8_hits);
                state.fp8_pool_misses = state.fp8_pool_misses.saturating_add(fp8_misses);
                let remaining = request.prompt_len.saturating_sub(request.prefilled);
                request.advance_prefill(tokens.min(remaining))?;

                if config.prefix_cache_enabled
                    && request.prefilled > 0
                    && request
                        .prefilled
                        .is_multiple_of(engine.config.kv_page_size.value())
                    && let Err(err) = cache.publish_prefix_checkpoint(
                        &engine.runtime,
                        slot.0 as usize,
                        state.cache_namespace,
                        request.tokens(),
                        request.prefilled,
                        &mut radix,
                        &mut checkpoints,
                    )
                {
                    eprintln!(
                        "warning: best-effort prefix cache publication skipped for slot {}: {err:#}",
                        slot.0
                    );
                }
                if request.prefilled < request.prompt_len {
                    continue;
                }
            }
            if matches!(*item, ScheduledWork::Decode { .. }) {
                let state = &mut responses[slot.0 as usize];
                state.decode_step_ms += gpu_ms;
                state.decode_submit_cpu_ms += submit_cpu_ms;
                state.decode_d2h_ms += d2h_ms;
                state.bf16_pool_hits = state.bf16_pool_hits.saturating_add(bf16_hits);
                state.bf16_pool_misses = state.bf16_pool_misses.saturating_add(bf16_misses);
                state.fp8_pool_hits = state.fp8_pool_hits.saturating_add(fp8_hits);
                state.fp8_pool_misses = state.fp8_pool_misses.saturating_add(fp8_misses);
            }
            let token = sampled[row];
            generated_tokens = generated_tokens.saturating_add(1);
            let state = &mut responses[slot.0 as usize];
            if let (Some(grammar), Some(vocab)) = (state.grammar.as_mut(), grammar_vocab.as_ref()) {
                let _ = vocab.advance_token(grammar, token);
            }
            if let Some(last) = state.last_token_ready {
                state
                    .inter_token_ms
                    .push(token_ready.duration_since(last).as_secs_f64() * 1000.0);
            } else {
                state.first_token_ready = Some(token_ready);
            }
            state.last_token_ready = Some(token_ready);
            state.generated_tokens += 1;
            let eos = state.stop_on_eos && token == engine.model.config().eos_token_id;
            let length = state.generated_tokens >= state.maximum_new_tokens;
            let mut client_dropped = state.response.as_ref().is_some_and(|r| r.is_closed());
            if !client_dropped
                && let Some(streamer) = &state.token_stream
                && !eos
                && streamer.try_send(token).is_err()
            {
                // Closed channel OR full bounded buffer (slow consumer): abort cleanly
                // without blocking the GPU-owner thread.
                client_dropped = true;
            }
            if !eos && !length && !client_dropped {
                request.push_token(token, token_ready_us, config.scheduler.tpot_slo_us)?;
            } else {
                if !eos {
                    request.push_token(token, token_ready_us, config.scheduler.tpot_slo_us)?;
                }
                finished.push((
                    slot,
                    if client_dropped {
                        "abort"
                    } else if eos {
                        "stop"
                    } else {
                        "length"
                    },
                ));
            }
        }
        for (slot, reason) in finished.drain(..) {
            finish_request(
                &engine,
                &mut cache,
                &mut slots,
                &mut responses,
                slot,
                reason,
            )?;
            completed_requests = completed_requests.saturating_add(1);
            if reason == "abort" {
                diag.cancelled_total.fetch_add(1, Ordering::Relaxed);
            } else {
                diag.completed_total.fetch_add(1, Ordering::Relaxed);
            }
        }
        let kv_snap = cache.kv_snapshot();
        diag.active_slots.store(
            config
                .maximum_request_slots
                .saturating_sub(slots.free_count()) as u64,
            Ordering::Relaxed,
        );
        diag.kv_allocated_pages
            .store(kv_snap.allocated_pages as u64, Ordering::Relaxed);
        diag.kv_reserved_pages
            .store(kv_snap.reserved_pages as u64, Ordering::Relaxed);
        diag.kv_total_pages
            .store(kv_snap.total_pages as u64, Ordering::Relaxed);
        diag.radix_cached_pages
            .store(radix.snapshot().cached_pages as u64, Ordering::Relaxed);
        for regime in [
            crate::scheduler::DecodeRegime::ShortInteractive,
            crate::scheduler::DecodeRegime::LongLowBatch,
            crate::scheduler::DecodeRegime::LongHighBatch,
            crate::scheduler::DecodeRegime::LargeBatchShort,
        ] {
            let idx = regime as usize;
            diag.regime_scale_bits[idx].store(
                scheduler.online_latency_scale(regime).to_bits(),
                Ordering::Relaxed,
            );
            diag.regime_samples[idx].store(scheduler.regime_samples(regime), Ordering::Relaxed);
            diag.regime_mean_err_bits[idx].store(
                scheduler
                    .mean_prediction_error_ms(regime)
                    .unwrap_or(0.0)
                    .to_bits(),
                Ordering::Relaxed,
            );
        }
        for p_regime in [
            crate::scheduler::PrefillRegime::PurePrefill,
            crate::scheduler::PrefillRegime::MixedPrefillDecode,
        ] {
            let idx = p_regime as usize;
            diag.prefill_regime_scale_bits[idx].store(
                scheduler.online_prefill_latency_scale(p_regime).to_bits(),
                Ordering::Relaxed,
            );
            diag.prefill_regime_samples[idx].store(
                scheduler.prefill_regime_samples(p_regime),
                Ordering::Relaxed,
            );
            diag.prefill_regime_mean_err_bits[idx].store(
                scheduler
                    .mean_prefill_prediction_error_ms(p_regime)
                    .unwrap_or(0.0)
                    .to_bits(),
                Ordering::Relaxed,
            );
        }
        debug_assert!(slots.verify_invariants().is_ok());
        debug_assert!(cache.verify_allocator_invariants().is_ok());
        debug_assert!(radix.verify_invariants().is_ok());
    }

    slots.verify_invariants()?;
    cache.verify_allocator_invariants()?;
    radix.verify_invariants()?;

    let prefix = radix.snapshot();
    eprintln!(
        "radix cache: hits={} misses={} matched_tokens={} nodes={} cached_pages={} checkpoints={} evicted_pages={} evicted_checkpoints={} checkpoint_slots_used={}/{}",
        prefix.hits,
        prefix.misses,
        prefix.matched_tokens,
        prefix.nodes,
        prefix.cached_pages,
        prefix.checkpoints,
        prefix.evicted_pages,
        prefix.evicted_checkpoints,
        checkpoints
            .capacity()
            .saturating_sub(checkpoints.available()),
        checkpoints.capacity(),
    );

    let diag_snap = diag.snapshot();
    eprintln!(
        "admission diagnostics: admitted={} completed={} cancelled={} rejected_total={} (ttft_slo={} tpot_slo={} ctx_limit={} slots={} kv={} queue={} bad_req={} expired={} prefix={})",
        diag_snap.admitted_total,
        diag_snap.completed_total,
        diag_snap.cancelled_total,
        diag_snap.rejected_total,
        diag_snap.rejected_ttft_slo,
        diag_snap.rejected_tpot_slo,
        diag_snap.rejected_context_limit,
        diag_snap.rejected_slots_exhausted,
        diag_snap.rejected_kv_exhausted,
        diag_snap.rejected_queue_full,
        diag_snap.rejected_bad_request,
        diag_snap.rejected_expired_deadline,
        diag_snap.rejected_prefix_attach,
    );

    let transfers = cache.transfers();
    let kv = cache.kv_snapshot();
    let bf16 = engine.runtime.bf16_pool_stats();
    let fp8 = engine.runtime.fp8_pool_stats();
    let (free_vram_bytes_before_cache_drop, total_vram_bytes) = engine.runtime.memory_info()?;
    let attention_layers = engine
        .model
        .config()
        .layer_types
        .iter()
        .filter(|kind| kind.as_str() == "full_attention")
        .count();
    let kv_arena_bytes = kv.total_pages.saturating_mul(
        engine
            .config
            .kv_precision
            .bytes_per_page(
                attention_layers,
                engine.model.config().num_key_value_heads,
                engine.config.kv_page_size.value(),
                engine.model.config().head_dim(),
            )
            .unwrap_or(0),
    );
    Ok(ServingOwnerReport {
        wall_ms: owner_started.elapsed().as_secs_f64() * 1000.0,
        engine_steps,
        completed_requests,
        generated_tokens,
        model_input_tokens,
        maximum_active_requests,
        transfers,
        kv_total_pages: kv.total_pages,
        kv_peak_allocated_pages: kv.peak_allocated_pages,
        bf16_pool_hits: bf16.hits.saturating_sub(serving_bf16_pool_started.hits),
        bf16_pool_misses: bf16.misses.saturating_sub(serving_bf16_pool_started.misses),
        bf16_pool_available_elements: bf16.available_elements,
        bf16_pool_dropped_elements: bf16
            .dropped_elements
            .saturating_sub(serving_bf16_pool_started.dropped_elements),
        fp8_pool_hits: fp8.hits.saturating_sub(serving_fp8_pool_started.hits),
        fp8_pool_misses: fp8.misses.saturating_sub(serving_fp8_pool_started.misses),
        fp8_pool_available_elements: fp8.available_elements,
        fp8_pool_dropped_elements: fp8
            .dropped_elements
            .saturating_sub(serving_fp8_pool_started.dropped_elements),
        free_vram_bytes_before_cache_drop,
        total_vram_bytes,
        resident_weight_bytes: engine.model.resident_weight_bytes(),
        kv_arena_bytes,
        temp_pool_retained_bytes: bf16
            .available_elements
            .saturating_mul(std::mem::size_of::<bf16>())
            .saturating_add(fp8.available_elements),
        cublaslt_workspace_bytes: engine.runtime.blaslt().workspace_size(),
    })
}

fn enqueue_sampled_download(
    engine: &Engine,
    sampled: &crate::tensor::Tensor<u32>,
    destination: &mut cudarc::driver::PinnedHostSlice<u32>,
) -> Result<()> {
    ensure!(
        sampled.numel() <= destination.len(),
        "pinned output ring is too small"
    );
    let logical = sampled
        .storage()
        .try_slice(0..sampled.numel())
        .context("invalid logical u32 download range")?;
    let destination = destination
        .as_mut_slice()
        .context("failed to access pinned token output")?;
    engine
        .runtime
        .stream()
        .memcpy_dtoh(&logical, &mut destination[..sampled.numel()])
        .context("failed to enqueue sampled token download")
}

fn refresh_unscheduled_prefixes(
    engine: &Engine,
    cache: &mut crate::model::BatchModelCache,
    slots: &mut RequestSlots,
    responses: &mut [ResponseState],
    radix: &mut PageRadixCache,
    checkpoints: &ConvCheckpointPool,
    matched_pages: &mut Vec<u32>,
) -> Result<()> {
    let page_size = engine.config.kv_page_size.value();
    let slot_count = slots.entries().len();
    for (index, response) in responses.iter_mut().enumerate().take(slot_count) {
        if response.first_scheduled.is_some() {
            continue;
        }
        let slot = RequestSlotId(u32::try_from(index)?);
        let (phase, current_prefix, reusable_limit, hit) = {
            let request = slots.get(slot)?;
            if request.phase != RequestPhase::QueuedPrefill {
                continue;
            }
            let reusable_limit = request
                .prompt_len
                .saturating_sub(1)
                .checked_div(page_size)
                .unwrap_or(0)
                .saturating_mul(page_size);
            if reusable_limit <= request.prefilled {
                continue;
            }
            let hit = radix.probe_checkpoint_in_namespace(
                response.cache_namespace,
                request.tokens(),
                reusable_limit,
                matched_pages,
            );
            (request.phase, request.prefilled, reusable_limit, hit)
        };
        if phase != RequestPhase::QueuedPrefill || reusable_limit <= current_prefix {
            continue;
        }
        let Some(hit) = hit else {
            continue;
        };
        if hit.token_len <= current_prefix {
            continue;
        }

        let released = cache.extend_attached_prefix(
            &engine.runtime,
            index,
            current_prefix..hit.token_len,
            matched_pages,
            checkpoints,
            hit.checkpoint_slot,
        )?;
        let request = slots.get_mut(slot)?;
        request.prefilled = hit.token_len;
        request.reduce_reservation(released)?;
        response.cached_prefix_tokens = hit.token_len;
    }
    Ok(())
}

fn reap_disconnected_requests(
    engine: &Engine,
    cache: &mut crate::model::BatchModelCache,
    slots: &mut RequestSlots,
    responses: &mut [ResponseState],
    finished: &mut Vec<(RequestSlotId, &'static str)>,
    completed_requests: &mut u64,
) -> Result<()> {
    finished.clear();
    let slot_count = slots.entries().len();
    for (index, response) in responses.iter().enumerate().take(slot_count) {
        let slot = RequestSlotId(u32::try_from(index)?);
        let phase = slots.get(slot)?.phase;
        if !matches!(phase, RequestPhase::QueuedPrefill | RequestPhase::Decoding) {
            continue;
        }
        let response_closed = response.response.as_ref().is_some_and(|r| r.is_closed());
        let stream_closed = response
            .token_stream
            .as_ref()
            .is_some_and(|s| s.is_closed());
        if response_closed || stream_closed {
            finished.push((slot, "abort"));
        }
    }
    for (slot, reason) in finished.drain(..) {
        finish_request(engine, cache, slots, responses, slot, reason)?;
        *completed_requests = completed_requests.saturating_add(1);
    }
    Ok(())
}

fn split_prefill_at_reusable_boundary(
    work: &mut [ScheduledWork],
    slots: &RequestSlots,
    page_size: usize,
) -> Result<bool> {
    let mut truncated = false;
    for item in work {
        let ScheduledWork::Prefill { slot, tokens } = item else {
            continue;
        };
        let request = slots.get(*slot)?;
        let reusable_limit = request
            .prompt_len
            .saturating_sub(1)
            .checked_div(page_size)
            .unwrap_or(0)
            .saturating_mul(page_size);
        if request.prefilled >= reusable_limit || reusable_limit == 0 {
            continue;
        }
        let scheduled_end = request.prefilled.saturating_add(*tokens);
        if scheduled_end > reusable_limit {
            *tokens = reusable_limit - request.prefilled;
            truncated = true;
        }
    }
    Ok(truncated)
}

fn reject_request(request: PreparedRequest, error: ServingError) {
    if let Some(admitted) = request.admitted {
        let _ = admitted.send(Err(error.clone()));
    }
    let _ = request.response.send(Err(error));
}

#[allow(clippy::too_many_arguments)]
fn admit_request_radix(
    engine: &Engine,
    config: &ContinuousEngineConfig,
    scheduler: &Scheduler,
    diag: &super::AdmissionDiagnostics,
    cache: &mut crate::model::BatchModelCache,
    slots: &mut RequestSlots,
    responses: &mut [ResponseState],
    prefix_reuse: PrefixReuse<'_>,
    request: PreparedRequest,
) -> Result<()> {
    let PrefixReuse {
        radix,
        checkpoints,
        matched_pages,
    } = prefix_reuse;

    // Drop already-disconnected clients before touching scheduler, radix, or KV state.
    if request.response.is_closed()
        || request
            .token_stream
            .as_ref()
            .is_some_and(|stream| stream.is_closed())
    {
        diag.cancelled_total.fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }

    if let Err(error) = request.sampling.validate() {
        diag.rejected_bad_request.fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::bad_request(format!("invalid sampling configuration: {error}")),
        );
        return Ok(());
    }
    if request.token_ids.is_empty() {
        diag.rejected_bad_request.fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::bad_request("prompt must contain at least one token"),
        );
        return Ok(());
    }
    if request.maximum_new_tokens == 0 {
        diag.rejected_bad_request.fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::bad_request("max_new_tokens must be greater than zero"),
        );
        return Ok(());
    }
    let vocab_size = engine.model.config().vocab_size;
    if let Some(&bad_token) = request
        .token_ids
        .iter()
        .find(|&&id| (id as usize) >= vocab_size)
    {
        diag.rejected_bad_request.fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::bad_request(format!(
                "prompt contains out-of-range token id {bad_token} (vocab_size={vocab_size})"
            )),
        );
        return Ok(());
    }
    let Some(total) = request
        .token_ids
        .len()
        .checked_add(request.maximum_new_tokens)
    else {
        diag.rejected_bad_request.fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::bad_request("request token length overflow"),
        );
        return Ok(());
    };
    if total > config.maximum_sequence_tokens
        || total > engine.model.config().max_position_embeddings
    {
        diag.rejected_context_limit.fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::bad_request("request exceeds configured sequence capacity"),
        );
        return Ok(());
    }
    if request.token_ids.len() > config.cost_model.interactive_prompt_limit {
        let prompt_len = request.token_ids.len();
        diag.rejected_context_limit.fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::overloaded(format!(
                "prompt has {prompt_len} tokens; interactive limit for this hardware profile is {} and no long-context queue is configured",
                config.cost_model.interactive_prompt_limit,
            )),
        );
        return Ok(());
    }

    let elapsed_ms = request.arrived.elapsed().as_secs_f64() * 1000.0;
    if elapsed_ms >= config.cost_model.ttft_slo_ms {
        diag.rejected_expired_deadline
            .fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::overloaded(format!(
                "admission rejected: request queue wait {elapsed_ms:.3} ms already exceeded {:.3} ms TTFT SLO",
                config.cost_model.ttft_slo_ms,
            )),
        );
        return Ok(());
    }

    let page_size = engine.config.kv_page_size.value();
    let reusable_limit = request
        .token_ids
        .len()
        .saturating_sub(1)
        .checked_div(page_size)
        .unwrap_or(0)
        .saturating_mul(page_size);
    // Probe without recording admission hit/miss until the request is actually admitted.
    let prefix_hit = if config.prefix_cache_enabled {
        radix.probe_checkpoint_in_namespace(
            request.cache_namespace,
            &request.token_ids,
            reusable_limit,
            matched_pages,
        )
    } else {
        matched_pages.clear();
        None
    };
    let prefix_tokens = prefix_hit.map_or(0, |hit| hit.token_len);
    let remaining_prompt = request.token_ids.len().saturating_sub(prefix_tokens);

    let mut decode_count = 1usize;
    let mut active_decodes_now = 0usize;
    let mut active_decode_ctx_sum = 0usize;
    let mut maximum_context = total;
    let mut total_attended_tokens = total;
    for state in slots.entries() {
        if state.phase == RequestPhase::Decoding {
            let len = state.tokens().len();
            decode_count = decode_count.saturating_add(1);
            active_decodes_now = active_decodes_now.saturating_add(1);
            active_decode_ctx_sum = active_decode_ctx_sum.saturating_add(len);
            maximum_context = maximum_context.max(len);
            total_attended_tokens = total_attended_tokens.saturating_add(len);
        }
    }
    let avg_active_decode_ctx = active_decode_ctx_sum
        .checked_div(active_decodes_now)
        .unwrap_or(0);
    let prefill_regime_for_admission = if active_decodes_now > 0 {
        crate::scheduler::PrefillRegime::MixedPrefillDecode
    } else {
        crate::scheduler::PrefillRegime::PurePrefill
    };
    let prefill_online_scale = scheduler.online_prefill_latency_scale(prefill_regime_for_admission);
    // Account for per-request non-GEMM serving overhead (reusable-boundary checkpoint tail +
    // host/HTTP scheduling jitter) so admitted bursts do not narrowly breach the TTFT SLO.
    let per_request_tail_overhead_ms =
        if config.prefix_cache_enabled && remaining_prompt > page_size {
            10.0
        } else {
            2.0
        };
    let mut predicted_prefill_queue_ms = config.cost_model.predict_request_prefill_ms_with_w4(
        prefix_tokens,
        remaining_prompt,
        config.scheduler.maximum_prefill_tokens,
        active_decodes_now,
        avg_active_decode_ctx,
        config.scheduler.prefill_precision,
        config.scheduler.w4_cost,
    ) * prefill_online_scale
        + per_request_tail_overhead_ms;
    for state in slots.entries() {
        if state.phase == RequestPhase::QueuedPrefill {
            let remaining = state.prompt_len.saturating_sub(state.prefilled);
            let queued_tail = if config.prefix_cache_enabled && remaining > page_size {
                10.0
            } else {
                2.0
            };
            predicted_prefill_queue_ms += config.cost_model.predict_request_prefill_ms_with_w4(
                state.prefilled,
                remaining,
                config.scheduler.maximum_prefill_tokens,
                active_decodes_now,
                avg_active_decode_ctx,
                config.scheduler.prefill_precision,
                config.scheduler.w4_cost,
            ) * prefill_online_scale
                + queued_tail;
        }
    }
    let effective_context =
        Scheduler::effective_decode_context(decode_count, total_attended_tokens, maximum_context);
    let regime = crate::scheduler::DecodeRegime::classify(decode_count, effective_context);
    let predicted_decode_ms = config.cost_model.predict_decode_ms_with_w4(
        decode_count,
        effective_context,
        config.scheduler.fp8_decode,
        config.scheduler.w4_cost,
    ) * scheduler.online_latency_scale(regime);
    if predicted_decode_ms >= config.scheduler.step_budget_ms
        || predicted_decode_ms * 1000.0 >= config.scheduler.tpot_slo_us as f64
    {
        diag.rejected_tpot_slo.fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::overloaded(format!(
                "admission rejected: predicted decode p95 {predicted_decode_ms:.3} ms exceeds latency budget"
            )),
        );
        return Ok(());
    }
    if elapsed_ms + predicted_prefill_queue_ms >= config.cost_model.ttft_slo_ms {
        diag.rejected_ttft_slo.fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::overloaded(format!(
                "admission rejected: predicted TTFT {:.3} ms exceeds {:.3} ms SLO",
                elapsed_ms + predicted_prefill_queue_ms,
                config.cost_model.ttft_slo_ms,
            )),
        );
        return Ok(());
    }

    // Begin transactional slot acquisition; dropping `slot_guard` rolls back the slot automatically.
    let Some(mut slot_guard) = slots.begin_admission() else {
        diag.rejected_slots_exhausted
            .fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::overloaded("engine request slots exhausted"),
        );
        return Ok(());
    };
    let slot = slot_guard.slot();

    let total_pages = total.div_ceil(page_size);
    let shared_pages = prefix_tokens / page_size;
    let private_pages = total_pages.saturating_sub(shared_pages);

    // Memory-pressure-driven eviction: if KV capacity is tight, reclaim unreferenced
    // radix leaves (protecting the prefix matched by this request) before rejecting.
    let deficit = cache.reservation_deficit(private_pages);
    if deficit > 0
        && let Err(err) = cache.evict_radix_entries(radix, checkpoints, deficit, 0, matched_pages)
    {
        eprintln!("warning: radix eviction during admission failed: {err:#}");
    }

    if let Err(error) = cache.reserve_private_pages(slot.0 as usize, private_pages) {
        diag.rejected_kv_exhausted.fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::overloaded(format!("KV admission rejected: {error}")),
        );
        return Ok(());
    }

    if let Err(error) = slot_guard.initialize(RequestInit::new(
        request.request_id,
        &request.token_ids,
        total,
        monotonic_us(),
        config.scheduler.ttft_slo_us,
        config.scheduler.tpot_slo_us,
        private_pages,
    )) {
        if let Err(release_err) = cache.release(&engine.runtime, slot.0 as usize) {
            eprintln!(
                "warning: KV rollback release failed for slot {}: {release_err:#}",
                slot.0
            );
        }
        diag.rejected_bad_request.fetch_add(1, Ordering::Relaxed);
        reject_request(
            request,
            ServingError::bad_request(format!("request initialization rejected: {error}")),
        );
        return Ok(());
    }

    if let Some(hit) = prefix_hit {
        if let Err(error) = cache.attach_prefix(
            &engine.runtime,
            slot.0 as usize,
            hit.token_len,
            matched_pages,
            checkpoints,
            hit.checkpoint_slot,
        ) {
            if let Err(release_err) = cache.release(&engine.runtime, slot.0 as usize) {
                eprintln!(
                    "warning: KV rollback release failed after prefix attach error for slot {}: {release_err:#}",
                    slot.0
                );
            }
            diag.rejected_prefix_attach.fetch_add(1, Ordering::Relaxed);
            reject_request(
                request,
                ServingError::overloaded(format!("prefix cache attach failed: {error}")),
            );
            return Ok(());
        }
        slot_guard.request_mut()?.prefilled = hit.token_len;
    }

    let slot = slot_guard.commit();
    diag.admitted_total.fetch_add(1, Ordering::Relaxed);
    if config.prefix_cache_enabled {
        radix.record_admission_lookup(prefix_hit);
    }
    if let Some(admitted) = request.admitted {
        let _ = admitted.send(Ok(()));
    }

    let state = &mut responses[slot.0 as usize];
    state.response = Some(request.response);
    state.token_stream = request.token_stream;
    state.sampling = request.sampling;
    state.rng_state = if request.sampling.seed == 0 {
        0x9e37_79b9_7f4a_7c15
    } else {
        request.sampling.seed
    };
    state.grammar = request
        .structured_json
        .map(crate::generation::JsonGrammarState::with_root);
    state.cache_namespace = request.cache_namespace;
    state.arrived = request.arrived;
    state.first_token_ready = None;
    state.last_token_ready = None;
    state.inter_token_ms.clear();
    state.prompt_tokens = request.token_ids.len();
    state.cached_prefix_tokens = prefix_tokens;
    state.maximum_new_tokens = request.maximum_new_tokens;
    state.generated_tokens = 0;
    state.stop_on_eos = request.stop_on_eos;
    state.first_scheduled = None;
    state.prefill_step_ms = 0.0;
    state.decode_step_ms = 0.0;
    state.prefill_submit_cpu_ms = 0.0;
    state.prefill_d2h_ms = 0.0;
    state.decode_submit_cpu_ms = 0.0;
    state.decode_d2h_ms = 0.0;
    state.bf16_pool_hits = 0;
    state.bf16_pool_misses = 0;
    state.fp8_pool_hits = 0;
    state.fp8_pool_misses = 0;
    state.scheduler_cpu_ms = 0.0;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use tokio::sync::oneshot;

    use crate::{
        engine::{EngineConfig, ServingHandle},
        generation::SamplingConfig,
        scheduler::{CostCurve, CostPoint, HardwareCostModel, SchedulerConfig},
    };

    use super::*;

    fn test_cost_model(gpu_name: String) -> HardwareCostModel {
        HardwareCostModel {
            schema_version: 1,
            gpu_name,
            page_size: 16,
            decode_bf16: CostCurve::new(vec![CostPoint {
                batch: 64,
                tokens: 1,
                context: 4096,
                milliseconds: 5.0,
            }])
            .unwrap(),
            decode_fp8: CostCurve::new(vec![CostPoint {
                batch: 64,
                tokens: 1,
                context: 4096,
                milliseconds: 5.0,
            }])
            .unwrap(),
            prefill_bf16: CostCurve::new(vec![CostPoint {
                batch: 1,
                tokens: 2048,
                context: 2048,
                milliseconds: 20.0,
            }])
            .unwrap(),
            prefill_model: None,
            interactive_prompt_limit: 2048,
            ttft_slo_ms: 10_000.0,
            tpot_slo_ms: 100.0,
        }
    }

    fn test_engine() -> Result<Option<Engine>> {
        let model_dir = Path::new("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(None);
        }
        let engine = Engine::load(model_dir, 0, EngineConfig::default())?;
        Ok(Some(engine))
    }

    #[test]
    fn admission_validation_kv_exhaustion_cancellation_and_cache_eviction_parity() -> Result<()> {
        let Some(engine) = test_engine()? else {
            return Ok(());
        };
        let gpu_name = engine.runtime.device_name()?;
        let tokenizer = engine.tokenizer_clone();
        let cost_model = test_cost_model(gpu_name);
        // Intentionally small KV pool (24 pages = 384 tokens) and tiny checkpoint pool (2 slots)
        // to exercise KV exhaustion rollback, prefix eviction, and checkpoint churn on real GPU.
        let (handle, receiver) = ServingHandle::channel(32);
        let config = ContinuousEngineConfig {
            maximum_request_slots: 4,
            maximum_sequence_tokens: 512,
            maximum_batch_tokens: 68,
            physical_kv_pages: 24,
            conv_checkpoint_capacity: 2,
            queue_capacity: 32,
            scheduler: SchedulerConfig {
                step_budget_ms: 40.0,
                ttft_slo_us: 10_000_000,
                tpot_slo_us: 100_000,
                fp8_decode: false,
                prefill_precision: crate::precision::PrefillPrecisionMode::Bf16,
                w4_cost: crate::precision::W4CostProfile::disabled(),
                maximum_prefill_tokens: 64,
            },
            cost_model,
            memory_budget: None,
            prefix_cache_enabled: true,
            trace_steps: false,
            diagnostics: Some(handle.diagnostics_arc()),
        };
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);

        let driver_thread = std::thread::spawn(move || -> Result<()> {
            ready_rx.recv().context("GPU owner failed to start")?;

            let submit_sync = |req_id: u64,
                               tokens: Vec<u32>,
                               max_new: usize,
                               sampling: SamplingConfig,
                               structured_json: bool| {
                let (tx, rx) = oneshot::channel();
                handle
                    .try_submit(PreparedRequest {
                        request_id: req_id,
                        token_ids: tokens,
                        maximum_new_tokens: max_new,
                        stop_on_eos: true,
                        sampling,
                        structured_json: structured_json
                            .then_some(crate::generation::JsonRootKind::Object),
                        cache_namespace: crate::cache::DEFAULT_CACHE_NAMESPACE,
                        arrived: Instant::now(),
                        admitted: None,
                        response: tx,
                        token_stream: None,
                    })
                    .ok()
                    .expect("queue has room");
                rx.blocking_recv().expect("owner replied")
            };

            // 1. Malformed inputs MUST return 400 without killing the GPU owner.
            let err = submit_sync(1, vec![], 4, SamplingConfig::default(), false).unwrap_err();
            assert_eq!(err.status, "400 Bad Request");
            let err = submit_sync(2, vec![1, 2], 0, SamplingConfig::default(), false).unwrap_err();
            assert_eq!(err.status, "400 Bad Request");
            let err =
                submit_sync(3, vec![999_999], 4, SamplingConfig::default(), false).unwrap_err();
            assert_eq!(err.status, "400 Bad Request");
            let err = submit_sync(4, vec![1, 2], usize::MAX, SamplingConfig::default(), false)
                .unwrap_err();
            assert_eq!(err.status, "400 Bad Request");
            let err = submit_sync(
                5,
                vec![1, 2],
                4,
                SamplingConfig {
                    temperature: -1.0,
                    ..Default::default()
                },
                false,
            )
            .unwrap_err();
            assert_eq!(err.status, "400 Bad Request");

            // 2. KV reservation exhaustion after slot acquisition MUST roll back cleanly (regression
            //    for the RequestSlots::acquire/release phase bug) and return 503.
            let huge_req_tokens = vec![42u32; 400]; // 400 + 8 = 408 tokens = 26 pages > 24 physical pages
            let err =
                submit_sync(6, huge_req_tokens, 8, SamplingConfig::default(), false).unwrap_err();
            assert_eq!(err.status, "503 Service Unavailable");

            // 3. Pre-cancelled request (receiver dropped immediately) MUST be skipped cleanly.
            {
                let (tx, rx) = oneshot::channel();
                drop(rx);
                handle
                    .try_submit(PreparedRequest {
                        request_id: 7,
                        token_ids: vec![1, 42, 43],
                        maximum_new_tokens: 4,
                        stop_on_eos: true,
                        sampling: SamplingConfig::default(),
                        structured_json: None,
                        cache_namespace: crate::cache::DEFAULT_CACHE_NAMESPACE,
                        arrived: Instant::now(),
                        admitted: None,
                        response: tx,
                        token_stream: None,
                    })
                    .ok()
                    .expect("queue has room");
            }

            // 4. Cold-cache vs warm-cache exact token parity + checkpoint/radix eviction churn!
            let prompt_a = tokenizer.encode_user_prompt(
                "Explain the architectural difference between L1 cache and L2 cache in modern CPUs.",
            )?;
            let prompt_b = tokenizer.encode_user_prompt(
                "List four key benefits of memory safety in systems programming languages like Rust.",
            )?;
            let prompt_c = tokenizer.encode_user_prompt(
                "Describe how paged virtual memory prevents external fragmentation in operating systems.",
            )?;
            assert!(prompt_a.len() > 20 && prompt_b.len() > 20 && prompt_c.len() > 20);

            let cold_a = submit_sync(10, prompt_a.clone(), 16, SamplingConfig::default(), false)
                .expect("cold prompt A succeeds");
            let warm_a = submit_sync(11, prompt_a.clone(), 16, SamplingConfig::default(), false)
                .expect("warm prompt A succeeds");
            assert_eq!(
                cold_a.token_ids, warm_a.token_ids,
                "warm prefix cache must produce bit-identical greedy tokens to cold cache"
            );

            // Force checkpoint & radix eviction by publishing B and C (capacity = 2 checkpoints).
            let _cold_b = submit_sync(12, prompt_b.clone(), 8, SamplingConfig::default(), false)
                .expect("prompt B succeeds after eviction");
            let _cold_c = submit_sync(13, prompt_c.clone(), 8, SamplingConfig::default(), false)
                .expect("prompt C succeeds after eviction");
            // Re-run A (evicted and re-cached) and verify exact parity again!
            let rerun_a = submit_sync(14, prompt_a.clone(), 16, SamplingConfig::default(), false)
                .expect("rerun A succeeds after eviction");
            assert_eq!(cold_a.token_ids, rerun_a.token_ids);

            // 5. GPU-native stochastic sampling: seeded reproducibility!
            let stochastic_cfg = SamplingConfig {
                temperature: 0.8,
                top_k: 40,
                top_p: 0.9,
                repetition_penalty: 1.1,
                seed: 7777,
            };
            let s1 = submit_sync(17, prompt_a.clone(), 12, stochastic_cfg, false)
                .expect("stochastic run 1 succeeds");
            let s2 = submit_sync(18, prompt_a, 12, stochastic_cfg, false)
                .expect("stochastic run 2 succeeds");
            assert_eq!(s1.token_ids, s2.token_ids, "same seed must be reproducible");

            // 6. Level-3 GPU logit-masked JSON constrained decoding produces parseable JSON object!
            let json_prompt = tokenizer.encode_user_prompt(
                r#"Return a JSON object with keys "city" (string) and "ok" (boolean) for Tokyo."#,
            )?;
            let json_res = submit_sync(19, json_prompt, 48, SamplingConfig::default(), true)
                .expect("grammar-constrained JSON request succeeds");
            let decoded_json = tokenizer.decode(&json_res.token_ids)?;
            let parsed_val: serde_json::Value = serde_json::from_str(decoded_json.trim())
                .with_context(|| {
                    format!("grammar-constrained output was not valid JSON: {decoded_json:?}")
                })?;
            assert!(
                parsed_val.is_object(),
                "expected JSON object, got {parsed_val}"
            );

            // 7. Cancellation mid-stream drops receiver after first token -> owner reclaims slot.
            {
                let (tx, rx) = oneshot::channel();
                let (admit_tx, admit_rx) = oneshot::channel();
                let (tok_tx, mut tok_rx) = mpsc::channel(16);
                handle
                    .try_submit(PreparedRequest {
                        request_id: 15,
                        token_ids: prompt_b,
                        maximum_new_tokens: 64,
                        stop_on_eos: false,
                        sampling: SamplingConfig::default(),
                        structured_json: None,
                        cache_namespace: crate::cache::DEFAULT_CACHE_NAMESPACE,
                        arrived: Instant::now(),
                        admitted: Some(admit_tx),
                        response: tx,
                        token_stream: Some(tok_tx),
                    })
                    .ok()
                    .expect("queue has room");
                assert!(admit_rx.blocking_recv().expect("admit ack").is_ok());
                let first = tok_rx.blocking_recv();
                assert!(first.is_some(), "should receive first token before cancel");
                drop(tok_rx);
                drop(rx);
            }

            // Verify owner recovers and serves another request cleanly after mid-decode cancel!
            let recovery = submit_sync(16, prompt_c, 8, SamplingConfig::default(), false)
                .expect("recovery request succeeds");
            assert_eq!(recovery.token_ids.len(), 8);

            drop(handle);
            Ok(())
        });

        let report = engine.run_continuous_owner_radix(config, receiver, ready_tx)?;
        driver_thread
            .join()
            .map_err(|_| anyhow::anyhow!("driver thread panicked"))??;
        assert!(report.completed_requests >= 6);
        Ok(())
    }
}
