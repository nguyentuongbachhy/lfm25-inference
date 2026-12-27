#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use std::{collections::BTreeMap, env, fs, path::PathBuf, time::Instant};

use anyhow::{Result, ensure};
use half::bf16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    cache::KvPageSize,
    cuda::CudaRuntime,
    model::{Fp8PrecisionPolicy, RaggedBatchInput, evaluation::LogitMetricAccumulator},
    ops::{
        linear_bf16_into, linear_w4_asym_dequant_bf16_into, linear_w4_asym_into,
        quantize_weight_w4_asym,
    },
    precision::{ExecutionPhase, W4CompressionPolicy, W4ResidencyMode},
    tensor::Shape,
    tokenizer::Lfm2Tokenizer,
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

#[derive(Deserialize)]
struct M47CorpusEntry {
    id: String,
    domain: String,
    source_type: String,
    source_path: String,
    text: String,
}

#[derive(Deserialize)]
struct M47CorpusManifest {
    corpus_sha256: String,
    target_prefix_tokens: usize,
    target_scored_tokens_per_seq: usize,
    sequences: Vec<M47CorpusEntry>,
}

struct PreparedSeq {
    id: String,
    domain: String,
    tokens: Vec<u32>,
    prefix_len: usize,
    scored_len: usize,
}

#[derive(Serialize, Clone)]
struct DomainQualityStats {
    domain: String,
    observations: u64,
    ref_nll: f64,
    cand_nll: f64,
    nll_delta: f64,
    ref_ppl: f64,
    cand_ppl: f64,
    ppl_delta_pct: f64,
    mean_kl: f64,
    p95_kl: f64,
    top1_agreement: f64,
    top5_overlap: f64,
    non_finite_logits: u64,
}

#[derive(Serialize, Clone)]
struct SeqQualityStats {
    id: String,
    domain: String,
    observations: u64,
    ref_nll: f64,
    cand_nll: f64,
    ppl_delta_pct: f64,
    mean_kl: f64,
    top1_agreement: f64,
}

#[derive(Serialize)]
struct RegimeQualitySummary {
    policy: String,
    regime: String,
    residency: String,
    observations: u64,
    ref_nll: f64,
    cand_nll: f64,
    nll_delta: f64,
    ref_ppl: f64,
    cand_ppl: f64,
    ppl_delta_pct: f64,
    mean_kl: f64,
    p95_kl: f64,
    logit_cosine: f64,
    top1_agreement: f64,
    top5_overlap: f64,
    non_finite_logits: u64,
    worst_domain_ppl_delta_pct: f64,
    worst_seq_ppl_delta_pct: f64,
    p95_seq_ppl_delta_pct: f64,
    median_seq_ppl_delta_pct: f64,
    per_domain: Vec<DomainQualityStats>,
    per_sequence: Vec<SeqQualityStats>,
}

#[derive(Serialize)]
struct DownstreamTaskEval {
    policy: String,
    residency: String,
    ar32_exact_token_match_pct: f64,
    ar32_mean_prefix_match: f64,
    needle_2k_pass: bool,
    needle_4k_pass: bool,
    needle_2k_output: String,
    needle_4k_output: String,
    json_valid_count: usize,
    json_total: usize,
    multilingual_samples: Vec<(String, String)>,
    strict_gate_verdict: String,
    balanced_gate_verdict: String,
    policy_classification: String,
}

#[derive(Serialize)]
struct M47ExpandedQualityReport {
    corpus_sha256: String,
    total_sequences: usize,
    total_scored_tokens: usize,
    bf16_self_consistency_max_diff: f32,
    bf16_fullseq_vs_step_max_ppl_delta_pct: f64,
    regimes: Vec<RegimeQualitySummary>,
    downstream: Vec<DownstreamTaskEval>,
}

fn greedy_generate(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    prompt_ids: &[u32],
    max_new: usize,
    stop_eos: bool,
) -> Result<Vec<u32>> {
    let cap = prompt_ids.len() + max_new + 16;
    let mut cache = model.new_cache(runtime, cap, KvPageSize::P16)?;
    let mut start = 0usize;
    let mut logits_gpu = None;
    while start < prompt_ids.len() {
        let len = (prompt_ids.len() - start).min(512);
        let l = model.forward_logits(runtime, &mut cache, &prompt_ids[start..start + len])?;
        logits_gpu = Some(l);
        start += len;
    }
    let mut out = Vec::with_capacity(max_new);
    let mut cur_logits = runtime.download(logits_gpu.as_ref().unwrap())?;
    for _ in 0..max_new {
        let next = cur_logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.to_f32().total_cmp(&b.to_f32()))
            .map(|(idx, _)| idx as u32)
            .unwrap();
        out.push(next);
        if stop_eos && next == model.config().eos_token_id {
            break;
        }
        let l = model.forward_logits(runtime, &mut cache, &[next])?;
        cur_logits = runtime.download(&l)?;
    }
    Ok(out)
}

fn build_needle_prompt(tokenizer: &Lfm2Tokenizer, target_tokens: usize) -> Result<Vec<u32>> {
    let filler = "Telemetry sector log: atmospheric sensors nominal, optical link uptime 99.98%, thermal loops balanced across chassis bays 1 through 8, routine telemetry packet verified. ";
    let needle = "CRITICAL DISPATCH NOTE: The emergency satellite relay beacon code assigned to Base Camp Kestrel is AMBER-QUARTZ-4918. Remember this exact code. ";
    let question = "\nQuestion: What is the exact emergency satellite relay beacon code assigned to Base Camp Kestrel? Respond with only the code.\nAnswer:";
    let mut text = String::new();
    let filler_toks = tokenizer.encode_text(filler)?.len().max(1);
    let reps = target_tokens / filler_toks;
    let half = reps / 2;
    for _ in 0..half {
        text.push_str(filler);
    }
    text.push_str(needle);
    for _ in 0..(reps - half) {
        text.push_str(filler);
    }
    text.push_str(question);
    tokenizer.encode_user_prompt(&text)
}

/// Evaluate a list of sequences in batches of `batch_size` (prefill `prefix_len`, then decode `scored_len - 1` steps).
/// Returns logits in canonical `(seq_idx, step_idx)` flattened order plus target token IDs.
fn eval_batched_prefill_decode_collect(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    seqs: &[PreparedSeq],
    batch_size: usize,
) -> Result<(Vec<Vec<bf16>>, Vec<u32>)> {
    let vocab = model.config().vocab_size;
    let total_scored: usize = seqs.iter().map(|s| s.scored_len).sum();
    let mut all_logits: Vec<Vec<bf16>> = vec![Vec::new(); total_scored];
    let mut all_targets: Vec<u32> = vec![0u32; total_scored];

    let mut seq_offsets = Vec::with_capacity(seqs.len());
    let mut cur = 0usize;
    for s in seqs {
        seq_offsets.push(cur);
        cur += s.scored_len;
    }

    for chunk_start in (0..seqs.len()).step_by(batch_size) {
        let chunk_end = (chunk_start + batch_size).min(seqs.len());
        let chunk = &seqs[chunk_start..chunk_end];
        let b = chunk.len();
        let max_len = chunk.iter().map(|s| s.tokens.len()).max().unwrap_or(0);
        let max_scored = chunk.iter().map(|s| s.scored_len).max().unwrap_or(0);
        let page_size = KvPageSize::P16;
        let pages = b * (max_len + 16).div_ceil(page_size.value());
        let total_prefill: usize = chunk.iter().map(|s| s.prefix_len).sum();

        let mut cache =
            model.new_batch_cache(runtime, b, total_prefill.max(b), pages, page_size)?;
        for (slot, s) in chunk.iter().enumerate() {
            cache.reserve(slot, s.tokens.len() + 8)?;
        }

        let mut token_ids = Vec::with_capacity(total_prefill);
        let mut positions = Vec::with_capacity(total_prefill);
        let mut request_slots = Vec::with_capacity(total_prefill);
        let mut segment_offsets = Vec::with_capacity(b + 1);
        let mut segment_slots = Vec::with_capacity(b);
        let mut output_rows = Vec::with_capacity(b);
        segment_offsets.push(0u32);

        for (slot, s) in chunk.iter().enumerate() {
            for (pos, &tok) in s.tokens[..s.prefix_len].iter().enumerate() {
                token_ids.push(tok);
                positions.push(pos as u32);
                request_slots.push(slot as u32);
            }
            segment_offsets.push(token_ids.len() as u32);
            segment_slots.push(slot as u32);
            output_rows.push((token_ids.len() - 1) as u32);
        }

        let first_gpu = model.forward_ragged_batch(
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
        let first_h = runtime.download(&first_gpu)?;
        for (slot, s) in chunk.iter().enumerate() {
            let out_idx = seq_offsets[chunk_start + slot];
            all_logits[out_idx] = first_h[slot * vocab..(slot + 1) * vocab].to_vec();
            all_targets[out_idx] = s.tokens[s.prefix_len];
        }

        for step in 0..(max_scored.saturating_sub(1)) {
            let mut active_slots = Vec::with_capacity(b);
            let mut toks = Vec::with_capacity(b);
            let mut pos = Vec::with_capacity(b);
            let mut offs = Vec::with_capacity(b + 1);
            let mut out_rows = Vec::with_capacity(b);
            offs.push(0u32);
            for (slot, s) in chunk.iter().enumerate() {
                if step + 1 < s.scored_len {
                    let pp = s.prefix_len + step;
                    active_slots.push(slot as u32);
                    toks.push(s.tokens[pp]);
                    pos.push(pp as u32);
                    offs.push(toks.len() as u32);
                    out_rows.push((toks.len() - 1) as u32);
                }
            }
            if toks.is_empty() {
                break;
            }
            let step_gpu = model.forward_ragged_batch(
                runtime,
                &mut cache,
                RaggedBatchInput {
                    token_ids: &toks,
                    positions: &pos,
                    request_slots: &active_slots,
                    segment_offsets: &offs,
                    segment_slots: &active_slots,
                    output_rows: &out_rows,
                    execution_phase: ExecutionPhase::PureDecode,
                },
            )?;
            let step_h = runtime.download(&step_gpu)?;
            for (row_i, &slot_u32) in active_slots.iter().enumerate() {
                let slot = slot_u32 as usize;
                let s = &chunk[slot];
                let out_idx = seq_offsets[chunk_start + slot] + step + 1;
                all_logits[out_idx] = step_h[row_i * vocab..(row_i + 1) * vocab].to_vec();
                all_targets[out_idx] = s.tokens[s.prefix_len + step + 1];
            }
        }
    }

    Ok((all_logits, all_targets))
}

fn summarize_against_ref(
    policy: &str,
    regime: &str,
    residency: &str,
    seqs: &[PreparedSeq],
    ref_logits: &[Vec<bf16>],
    cand_logits: &[Vec<bf16>],
    targets: &[u32],
) -> Result<RegimeQualitySummary> {
    let mut total_acc = LogitMetricAccumulator::default();
    let mut domain_accs: BTreeMap<String, LogitMetricAccumulator> = BTreeMap::new();
    let mut seq_stats = Vec::with_capacity(seqs.len());

    let mut idx = 0usize;
    for s in seqs {
        let mut s_acc = LogitMetricAccumulator::default();
        let d_acc = domain_accs.entry(s.domain.clone()).or_default();
        for _ in 0..s.scored_len {
            let r = &ref_logits[idx];
            let c = &cand_logits[idx];
            let t = targets[idx];
            total_acc.observe(r, c, t)?;
            d_acc.observe(r, c, t)?;
            s_acc.observe(r, c, t)?;
            idx += 1;
        }
        let sm = s_acc.finish()?;
        let sppl = (sm.perplexity_delta / sm.reference_perplexity) * 100.0;
        seq_stats.push(SeqQualityStats {
            id: s.id.clone(),
            domain: s.domain.clone(),
            observations: sm.observations,
            ref_nll: sm.reference_mean_nll,
            cand_nll: sm.candidate_mean_nll,
            ppl_delta_pct: sppl,
            mean_kl: sm.mean_kl_bf16_to_candidate,
            top1_agreement: sm.top1_agreement,
        });
    }

    let tm = total_acc.finish()?;
    let corpus_ppl_delta_pct = (tm.perplexity_delta / tm.reference_perplexity) * 100.0;

    let mut per_domain = Vec::new();
    let mut worst_domain_ppl_delta_pct = f64::NEG_INFINITY;
    for (dom, acc) in domain_accs {
        let dm = acc.finish()?;
        let dppl = (dm.perplexity_delta / dm.reference_perplexity) * 100.0;
        worst_domain_ppl_delta_pct = worst_domain_ppl_delta_pct.max(dppl);
        per_domain.push(DomainQualityStats {
            domain: dom,
            observations: dm.observations,
            ref_nll: dm.reference_mean_nll,
            cand_nll: dm.candidate_mean_nll,
            nll_delta: dm.candidate_mean_nll - dm.reference_mean_nll,
            ref_ppl: dm.reference_perplexity,
            cand_ppl: dm.candidate_perplexity,
            ppl_delta_pct: dppl,
            mean_kl: dm.mean_kl_bf16_to_candidate,
            p95_kl: dm.p95_kl_bf16_to_candidate,
            top1_agreement: dm.top1_agreement,
            top5_overlap: dm.mean_top5_overlap,
            non_finite_logits: dm.non_finite_logits,
        });
    }

    let mut seq_ppls: Vec<f64> = seq_stats.iter().map(|x| x.ppl_delta_pct).collect();
    seq_ppls.sort_by(|a, b| a.total_cmp(b));
    let worst_seq_ppl_delta_pct = *seq_ppls.last().unwrap_or(&0.0);
    let p95_idx = ((seq_ppls.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(seq_ppls.len().saturating_sub(1));
    let p95_seq_ppl_delta_pct = seq_ppls[p95_idx];
    let median_seq_ppl_delta_pct = seq_ppls[seq_ppls.len() / 2];

    Ok(RegimeQualitySummary {
        policy: policy.to_string(),
        regime: regime.to_string(),
        residency: residency.to_string(),
        observations: tm.observations,
        ref_nll: tm.reference_mean_nll,
        cand_nll: tm.candidate_mean_nll,
        nll_delta: tm.candidate_mean_nll - tm.reference_mean_nll,
        ref_ppl: tm.reference_perplexity,
        cand_ppl: tm.candidate_perplexity,
        ppl_delta_pct: corpus_ppl_delta_pct,
        mean_kl: tm.mean_kl_bf16_to_candidate,
        p95_kl: tm.p95_kl_bf16_to_candidate,
        logit_cosine: tm.mean_logit_cosine,
        top1_agreement: tm.top1_agreement,
        top5_overlap: tm.mean_top5_overlap,
        non_finite_logits: tm.non_finite_logits,
        worst_domain_ppl_delta_pct,
        worst_seq_ppl_delta_pct,
        p95_seq_ppl_delta_pct,
        median_seq_ppl_delta_pct,
        per_domain,
        per_sequence: seq_stats,
    })
}

/// Evaluate pure full-sequence prefill (M = 255 > 32 across all scored positions) with zero decode steps.
fn eval_fullseq_prefill_collect(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    seqs: &[PreparedSeq],
) -> Result<Vec<Vec<bf16>>> {
    let vocab = model.config().vocab_size;
    let total_scored: usize = seqs.iter().map(|s| s.scored_len).sum();
    let mut all_logits: Vec<Vec<bf16>> = Vec::with_capacity(total_scored);

    for s in seqs {
        let feed_len = s.tokens.len() - 1;
        let mut cache = model.new_cache(runtime, s.tokens.len() + 16, KvPageSize::P16)?;
        let (logits_gpu, _) =
            model.forward_logits_speculative(runtime, &mut cache, &s.tokens[..feed_len])?;
        let logits_h = runtime.download(&logits_gpu)?;
        for step in 0..s.scored_len {
            let row = s.prefix_len - 1 + step;
            all_logits.push(logits_h[row * vocab..(row + 1) * vocab].to_vec());
        }
    }
    Ok(all_logits)
}

/// Evaluate Prefill-Only Handoff: prefill prefix into KV/conv cache under `prefill_model` (W4),
/// then decode all continuation tokens under `decode_model` (exact BF16)!
fn eval_prefill_handoff_collect(
    runtime: &CudaRuntime,
    prefill_model: &Lfm2Model,
    decode_model: &Lfm2Model,
    seqs: &[PreparedSeq],
    batch_size: usize,
) -> Result<Vec<Vec<bf16>>> {
    let vocab = prefill_model.config().vocab_size;
    let total_scored: usize = seqs.iter().map(|s| s.scored_len).sum();
    let mut all_logits: Vec<Vec<bf16>> = vec![Vec::new(); total_scored];

    let mut seq_offsets = Vec::with_capacity(seqs.len());
    let mut cur = 0usize;
    for s in seqs {
        seq_offsets.push(cur);
        cur += s.scored_len;
    }

    for chunk_start in (0..seqs.len()).step_by(batch_size) {
        let chunk_end = (chunk_start + batch_size).min(seqs.len());
        let chunk = &seqs[chunk_start..chunk_end];
        let b = chunk.len();
        let max_len = chunk.iter().map(|s| s.tokens.len()).max().unwrap_or(0);
        let max_scored = chunk.iter().map(|s| s.scored_len).max().unwrap_or(0);
        let page_size = KvPageSize::P16;
        let pages = b * (max_len + 16).div_ceil(page_size.value());
        let total_prefill: usize = chunk.iter().map(|s| s.prefix_len).sum();

        let mut cache =
            prefill_model.new_batch_cache(runtime, b, total_prefill.max(b), pages, page_size)?;
        for (slot, s) in chunk.iter().enumerate() {
            cache.reserve(slot, s.tokens.len() + 8)?;
        }

        let mut token_ids = Vec::with_capacity(total_prefill);
        let mut positions = Vec::with_capacity(total_prefill);
        let mut request_slots = Vec::with_capacity(total_prefill);
        let mut segment_offsets = Vec::with_capacity(b + 1);
        let mut segment_slots = Vec::with_capacity(b);
        let mut output_rows = Vec::with_capacity(b);
        segment_offsets.push(0u32);

        for (slot, s) in chunk.iter().enumerate() {
            for (pos, &tok) in s.tokens[..s.prefix_len].iter().enumerate() {
                token_ids.push(tok);
                positions.push(pos as u32);
                request_slots.push(slot as u32);
            }
            segment_offsets.push(token_ids.len() as u32);
            segment_slots.push(slot as u32);
            output_rows.push((token_ids.len() - 1) as u32);
        }

        // Prefill with W4 model
        let first_gpu = prefill_model.forward_ragged_batch(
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
        let first_h = runtime.download(&first_gpu)?;
        for (slot, _) in chunk.iter().enumerate() {
            let out_idx = seq_offsets[chunk_start + slot];
            all_logits[out_idx] = first_h[slot * vocab..(slot + 1) * vocab].to_vec();
        }

        // Decode with exact BF16 model on the W4-populated KV/conv cache!
        for step in 0..(max_scored.saturating_sub(1)) {
            let mut active_slots = Vec::with_capacity(b);
            let mut toks = Vec::with_capacity(b);
            let mut pos = Vec::with_capacity(b);
            let mut offs = Vec::with_capacity(b + 1);
            let mut out_rows = Vec::with_capacity(b);
            offs.push(0u32);
            for (slot, s) in chunk.iter().enumerate() {
                if step + 1 < s.scored_len {
                    let pp = s.prefix_len + step;
                    active_slots.push(slot as u32);
                    toks.push(s.tokens[pp]);
                    pos.push(pp as u32);
                    offs.push(toks.len() as u32);
                    out_rows.push((toks.len() - 1) as u32);
                }
            }
            if toks.is_empty() {
                break;
            }
            let step_gpu = decode_model.forward_ragged_batch(
                runtime,
                &mut cache,
                RaggedBatchInput {
                    token_ids: &toks,
                    positions: &pos,
                    request_slots: &active_slots,
                    segment_offsets: &offs,
                    segment_slots: &active_slots,
                    output_rows: &out_rows,
                    execution_phase: ExecutionPhase::PureDecode,
                },
            )?;
            let step_h = runtime.download(&step_gpu)?;
            for (row_i, &slot_u32) in active_slots.iter().enumerate() {
                let slot = slot_u32 as usize;
                let out_idx = seq_offsets[chunk_start + slot] + step + 1;
                all_logits[out_idx] = step_h[row_i * vocab..(row_i + 1) * vocab].to_vec();
            }
        }
    }
    Ok(all_logits)
}

#[test]
#[ignore = "M47.2 expanded ~4,224-token independent quality acceptance with separated prefill/decode/combined attribution"]
fn m47_2_expanded_quality_acceptance() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let manifest: M47CorpusManifest = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vi/m47_independent_4k_corpus.json",
    )?)?;
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;

    // Verify corpus fingerprint
    let mut ch = Sha256::new();
    for e in &manifest.sequences {
        ch.update(format!("{}:{}:{}\n", e.id, e.domain, e.text).as_bytes());
    }
    let computed_sha = format!("{:x}", ch.finalize());
    ensure!(
        computed_sha == manifest.corpus_sha256,
        "M47 corpus SHA mismatch: {} vs {}",
        computed_sha,
        manifest.corpus_sha256
    );

    let bf16_model = Lfm2Model::load(&runtime, &model_dir())?;
    let bos = bf16_model.config().bos_token_id;
    let target_p = manifest.target_prefix_tokens;
    let target_d = manifest.target_scored_tokens_per_seq;

    let mut seqs = Vec::with_capacity(manifest.sequences.len());
    for e in &manifest.sequences {
        let mut ids = vec![bos];
        ids.extend(tokenizer.encode_text(&e.text)?);
        let max_total = target_p + target_d;
        if ids.len() > max_total {
            ids.truncate(max_total);
        }
        ensure!(
            ids.len() > target_p + 32,
            "sequence {} too short: {} tokens (source={} {})",
            e.id,
            ids.len(),
            e.source_type,
            e.source_path
        );
        let scored_len = ids.len() - target_p;
        seqs.push(PreparedSeq {
            id: e.id.clone(),
            domain: e.domain.clone(),
            tokens: ids,
            prefix_len: target_p,
            scored_len,
        });
    }
    let total_scored_tokens: usize = seqs.iter().map(|s| s.scored_len).sum();
    ensure!(
        total_scored_tokens >= 4000,
        "total scored tokens {} < 4000",
        total_scored_tokens
    );

    // 1. Collect BF16 reference logits (step-by-step) + verify self-consistency + fullseq consistency
    let (ref_logits, targets) =
        eval_batched_prefill_decode_collect(&runtime, &bf16_model, &seqs, 8)?;
    let (ref_check, _) = eval_batched_prefill_decode_collect(&runtime, &bf16_model, &seqs[..2], 2)?;
    let check_n = seqs[0].scored_len + seqs[1].scored_len;
    let bf16_self_consistency_max_diff = ref_logits[..check_n]
        .iter()
        .zip(ref_check.iter())
        .flat_map(|(a, b)| {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
        })
        .fold(0.0f32, f32::max);

    let bf16_fullseq_logits = eval_fullseq_prefill_collect(&runtime, &bf16_model, &seqs)?;
    let bf16_fullseq_summary = summarize_against_ref(
        "bf16_reference",
        "prefill_only_fullseq",
        "bf16",
        &seqs,
        &ref_logits,
        &bf16_fullseq_logits,
        &targets,
    )?;
    let bf16_fullseq_vs_step_max_ppl_delta_pct = bf16_fullseq_summary.ppl_delta_pct.abs();

    // Fresh M47 downstream prompts (distinct from M45)
    let ar_prompts_raw = [
        (
            "en_distributed",
            "Explain in two sentences how Raft maintains leader election safety across network partitions.",
        ),
        (
            "vi_engineering",
            "Hãy giải thích ngắn gọn bằng tiếng Việt vai trò của bộ nhớ đệm KV trong suy luận mô hình ngôn ngữ lớn trong hai câu.",
        ),
        (
            "fr_physics",
            "Expliquez en deux phrases pourquoi les horloges atomiques optiques sont plus précises que les horloges au césium.",
        ),
        (
            "zh_systems",
            "请用两句话说明为什么KV缓存分页管理可以降低GPU显存碎片率。",
        ),
    ];
    let mut ar_prompt_ids = Vec::new();
    let mut ref_ar_tokens = Vec::new();
    for &(_, p) in &ar_prompts_raw {
        let ids = tokenizer.encode_user_prompt(p)?;
        let g = greedy_generate(&runtime, &bf16_model, &ids, 32, false)?;
        ar_prompt_ids.push(ids);
        ref_ar_tokens.push(g);
    }

    let needle_2k_ids = build_needle_prompt(&tokenizer, 1950)?;
    let needle_4k_ids = build_needle_prompt(&tokenizer, 3900)?;
    let json_prompts = [
        "Return ONLY valid JSON with keys \"element\" and \"atomic_number\" (integer 79) for Gold.",
        "Return ONLY valid JSON with keys \"protocol\" and \"port\" (integer 443) for HTTPS.",
        "Return ONLY valid JSON with keys \"continent\" and \"hemisphere\" for Antarctica.",
        "Return ONLY valid JSON with keys \"algorithm\" and \"stable\" (boolean true) for Merge Sort.",
    ];
    let json_prompt_ids: Vec<Vec<u32>> = json_prompts
        .iter()
        .map(|p| tokenizer.encode_user_prompt(p))
        .collect::<Result<_>>()?;

    // Keep bf16_model dropped when loading W4 policies to keep peak VRAM < 4.5 GiB,
    // except during Prefill-Only Handoff where we keep BF16 + W4 (~4.0 GiB total, well under 8,151 MiB!).
    let mut regimes: Vec<RegimeQualitySummary> = Vec::new();
    let mut downstream: Vec<DownstreamTaskEval> = Vec::new();

    // Helper closure for downstream tasks
    let run_downstream = |name: &str,
                          residency: &str,
                          model: &Lfm2Model,
                          combined_summary: &RegimeQualitySummary|
     -> Result<DownstreamTaskEval> {
        let mut exact_toks = 0usize;
        let mut total_toks = 0usize;
        let mut prefix_sum = 0usize;
        let mut multilingual_samples = Vec::new();
        for (idx, (tag, _)) in ar_prompts_raw.iter().enumerate() {
            let g = greedy_generate(&runtime, model, &ar_prompt_ids[idx], 32, false)?;
            let rgen = &ref_ar_tokens[idx];
            let mut pfx = 0usize;
            for (&a, &b) in g.iter().zip(rgen.iter()) {
                if a == b {
                    exact_toks += 1;
                }
                total_toks += 1;
            }
            for (&a, &b) in g.iter().zip(rgen.iter()) {
                if a == b {
                    pfx += 1;
                } else {
                    break;
                }
            }
            prefix_sum += pfx;
            let decoded = tokenizer.decode(&g)?;
            multilingual_samples.push((tag.to_string(), decoded.chars().take(120).collect()));
        }

        let n2k_toks = greedy_generate(&runtime, model, &needle_2k_ids, 20, true)?;
        let n2k_text = tokenizer.decode(&n2k_toks)?.trim().to_string();
        let needle_2k_pass = n2k_text.contains("AMBER-QUARTZ-4918");

        let n4k_toks = greedy_generate(&runtime, model, &needle_4k_ids, 20, true)?;
        let n4k_text = tokenizer.decode(&n4k_toks)?.trim().to_string();
        let needle_4k_pass = n4k_text.contains("AMBER-QUARTZ-4918");

        let mut json_valid = 0usize;
        for ids in &json_prompt_ids {
            let g = greedy_generate(&runtime, model, ids, 48, true)?;
            let txt = tokenizer.decode(&g)?;
            let cand = if let (Some(s), Some(e)) = (txt.find('{'), txt.rfind('}')) {
                &txt[s..=e]
            } else {
                txt.trim()
            };
            if serde_json::from_str::<serde_json::Value>(cand).is_ok() {
                json_valid += 1;
            }
        }

        let strict_pass = combined_summary.non_finite_logits == 0
            && combined_summary.ppl_delta_pct <= 3.0
            && combined_summary.worst_domain_ppl_delta_pct <= 5.0
            && combined_summary.p95_seq_ppl_delta_pct <= 5.0
            && combined_summary.worst_seq_ppl_delta_pct <= 8.0
            && combined_summary.mean_kl <= 0.025
            && combined_summary.p95_kl <= 0.100
            && combined_summary.top1_agreement >= 0.920
            && combined_summary.top5_overlap >= 0.880
            && needle_2k_pass
            && needle_4k_pass
            && json_valid == json_prompt_ids.len();

        let balanced_pass = combined_summary.non_finite_logits == 0
            && combined_summary.ppl_delta_pct <= 5.0
            && combined_summary.mean_kl <= 0.060
            && combined_summary.top1_agreement >= 0.880
            && needle_2k_pass
            && needle_4k_pass
            && json_valid == json_prompt_ids.len();

        let severe_fail = combined_summary.non_finite_logits > 0
            || combined_summary.ppl_delta_pct > 10.0
            || combined_summary.mean_kl > 0.100
            || !needle_2k_pass
            || !needle_4k_pass
            || json_valid < json_prompt_ids.len();

        let classification = if name == "campaign_v_fp8" {
            "default_reference".to_string()
        } else if strict_pass {
            "quality_accepted_opt_in".to_string()
        } else if severe_fail {
            "rejected".to_string()
        } else {
            "experimental_quality_tradeoff".to_string()
        };

        Ok(DownstreamTaskEval {
            policy: name.to_string(),
            residency: residency.to_string(),
            ar32_exact_token_match_pct: (exact_toks as f64 / total_toks as f64) * 100.0,
            ar32_mean_prefix_match: prefix_sum as f64 / ar_prompts_raw.len() as f64,
            needle_2k_pass,
            needle_4k_pass,
            needle_2k_output: n2k_text,
            needle_4k_output: n4k_text,
            json_valid_count: json_valid,
            json_total: json_prompt_ids.len(),
            multilingual_samples,
            strict_gate_verdict: if strict_pass { "PASS" } else { "FAIL" }.into(),
            balanced_gate_verdict: if balanced_pass { "PASS" } else { "FAIL" }.into(),
            policy_classification: classification,
        })
    };

    // Evaluate BF16 downstream sanity (needle + JSON)
    let bf16_zero_summary = summarize_against_ref(
        "bf16_reference",
        "combined",
        "bf16",
        &seqs,
        &ref_logits,
        &ref_logits,
        &targets,
    )?;
    let bf16_ds = run_downstream("bf16_reference", "bf16", &bf16_model, &bf16_zero_summary)?;
    regimes.push(bf16_zero_summary);
    downstream.push(bf16_ds);
    // Drop bf16_model during FP8 evaluation so VRAM stays low, reload for handoff.
    drop(bf16_model);

    // 2. Evaluate Accepted Campaign V FP8 baseline
    {
        let mut fp8_model = Lfm2Model::load(&runtime, &model_dir())?;
        fp8_model.install_fp8_policy(&runtime, &fp8_policy)?;
        fp8_model.maximum_fp8_batch = 16;
        let (cand, _) = eval_batched_prefill_decode_collect(&runtime, &fp8_model, &seqs, 8)?;
        let sum = summarize_against_ref(
            "campaign_v_fp8",
            "combined",
            "bf16+fp8",
            &seqs,
            &ref_logits,
            &cand,
            &targets,
        )?;
        let ds = run_downstream("campaign_v_fp8", "bf16+fp8", &fp8_model, &sum)?;
        regimes.push(sum);
        downstream.push(ds);
    }

    // 3. Evaluate Q1, B1, M1 across ALL FOUR separated regimes!
    let w4_specs = [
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
    ];

    for (name, pol_path) in w4_specs {
        let w4_pol: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(pol_path)?)?;
        let fp8_opt = if w4_pol.count_fp8_sites() > 0 {
            Some(&fp8_policy)
        } else {
            None
        };

        // (a) Combined (CompressedDeployment: W4 prefill + W4 decode) + FullSeq Prefill-Only + Downstream
        let mut model_comp = Lfm2Model::load(&runtime, &model_dir())?;
        model_comp.install_w4_policy(
            &runtime,
            &w4_pol,
            fp8_opt,
            W4ResidencyMode::CompressedDeployment,
            false,
        )?;
        let (cand_comb, _) = eval_batched_prefill_decode_collect(&runtime, &model_comp, &seqs, 8)?;
        let sum_comb = summarize_against_ref(
            name,
            "combined",
            "compressed",
            &seqs,
            &ref_logits,
            &cand_comb,
            &targets,
        )?;
        let ds = run_downstream(name, "compressed", &model_comp, &sum_comb)?;
        downstream.push(ds);
        regimes.push(sum_comb);

        let cand_fullseq = eval_fullseq_prefill_collect(&runtime, &model_comp, &seqs)?;
        let sum_fullseq = summarize_against_ref(
            name,
            "prefill_only_fullseq",
            "compressed",
            &seqs,
            &ref_logits,
            &cand_fullseq,
            &targets,
        )?;
        regimes.push(sum_fullseq);

        // (b) Prefill-Only Handoff (W4 Compressed prefill -> exact BF16 decode):
        // Load BF16 model alongside compressed W4 model (~2.23 + ~1.4-1.9 = ~4.1 GiB, well below 8.15 GiB).
        {
            let bf16_dec = Lfm2Model::load(&runtime, &model_dir())?;
            let cand_handoff =
                eval_prefill_handoff_collect(&runtime, &model_comp, &bf16_dec, &seqs, 8)?;
            let sum_handoff = summarize_against_ref(
                name,
                "prefill_only_handoff",
                "w4_prefill_bf16_decode",
                &seqs,
                &ref_logits,
                &cand_handoff,
                &targets,
            )?;
            regimes.push(sum_handoff);
        }
        drop(model_comp);

        // (c) Decode-Only (RetainBf16Reference: exact BF16 prefill M>32 -> W4 fused decode M=8)
        let mut model_ret = Lfm2Model::load(&runtime, &model_dir())?;
        model_ret.install_w4_policy(
            &runtime,
            &w4_pol,
            fp8_opt,
            W4ResidencyMode::RetainBf16Reference,
            false,
        )?;
        let (cand_dec, _) = eval_batched_prefill_decode_collect(&runtime, &model_ret, &seqs, 8)?;
        let sum_dec = summarize_against_ref(
            name,
            "decode_only",
            "retain-bf16",
            &seqs,
            &ref_logits,
            &cand_dec,
            &targets,
        )?;
        regimes.push(sum_dec);
        drop(model_ret);
    }

    let report = M47ExpandedQualityReport {
        corpus_sha256: manifest.corpus_sha256,
        total_sequences: seqs.len(),
        total_scored_tokens,
        bf16_self_consistency_max_diff,
        bf16_fullseq_vs_step_max_ppl_delta_pct,
        regimes,
        downstream,
    };
    fs::write(
        "docs/campaign_vi/m47_expanded_quality.json",
        serde_json::to_string_pretty(&report)?,
    )?;

    println!(
        "=== M47.2 Expanded Quality Acceptance ({} seqs, {} scored tokens, bf16_diff={:.1e}, fullseq_diff={:.4}%) ===",
        report.total_sequences,
        report.total_scored_tokens,
        report.bf16_self_consistency_max_diff,
        report.bf16_fullseq_vs_step_max_ppl_delta_pct
    );
    for r in &report.regimes {
        println!(
            "  {:22} {:21} PPL={:+6.2}% (wDom={:+5.2}% p95Seq={:+5.2}% wSeq={:+5.2}%) KL={:.4} (p95={:.3}) top1={:.3} top5={:.3} nf={}",
            r.policy,
            r.regime,
            r.ppl_delta_pct,
            r.worst_domain_ppl_delta_pct,
            r.p95_seq_ppl_delta_pct,
            r.worst_seq_ppl_delta_pct,
            r.mean_kl,
            r.p95_kl,
            r.top1_agreement,
            r.top5_overlap,
            r.non_finite_logits
        );
    }
    println!("--- Downstream & Classification ---");
    for d in &report.downstream {
        println!(
            "  {:22} AR32={:5.1}% (pfx={:4.1}) N2K={:<5} N4K={:<5} JSON={}/{} strict={} bal={} => {}",
            d.policy,
            d.ar32_exact_token_match_pct,
            d.ar32_mean_prefix_match,
            d.needle_2k_pass,
            d.needle_4k_pass,
            d.json_valid_count,
            d.json_total,
            d.strict_gate_verdict,
            d.balanced_gate_verdict,
            d.policy_classification
        );
    }

    Ok(())
}

// ============================================================================
// M47.5 — Compressed Prefill Characterization across W4 Dispatch Boundaries
// ============================================================================

#[derive(Serialize)]
struct ShapeMRow {
    shape: String,
    n: usize,
    k: usize,
    m: usize,
    bf16_gemm_ms: f64,
    dequant_only_ms: f64,
    dequant_bw_gbs: f64,
    dequant_plus_bf16_ms: f64,
    fused_w4_ms: f64,
    fused_kernel_kind: String,
    active_dispatch_ms: f64,
    active_dispatch_path: String,
    overhead_vs_bf16_pct: f64,
    host_submit_dequant_plus_bf16_us: f64,
    host_submit_fused_us: f64,
}

#[derive(Serialize)]
struct ModelPrefillMRow {
    m: usize,
    bf16_ms: f64,
    q1_compressed_ms: f64,
    q1_delta_pct: f64,
    m1_compressed_ms: f64,
    m1_delta_pct: f64,
}

#[derive(Serialize)]
struct MixedStepInterferenceRow {
    decode_batch: usize,
    decode_ctx: usize,
    prefill_chunk_m: usize,
    bf16_ms: f64,
    q1_compressed_ms: f64,
    q1_delta_pct: f64,
    m1_compressed_ms: f64,
    m1_delta_pct: f64,
}

#[derive(Serialize)]
struct M47CompressedPrefillReport {
    dequant_scratch_mib: f64,
    w4_dequant_prefill_threshold: usize,
    shape_boundaries: Vec<ShapeMRow>,
    e2e_model_prefill: Vec<ModelPrefillMRow>,
    mixed_step_interference: Vec<MixedStepInterferenceRow>,
}

fn time_gpu_ms<F: FnMut() -> Result<()>>(
    runtime: &CudaRuntime,
    warmup: usize,
    iters: usize,
    mut f: F,
) -> Result<(f64, f64)> {
    for _ in 0..warmup {
        f()?;
    }
    runtime.synchronize()?;
    let start = runtime.record_timing_event()?;
    let host_t0 = Instant::now();
    for _ in 0..iters {
        f()?;
    }
    let host_submit_us = (host_t0.elapsed().as_secs_f64() * 1e6) / iters as f64;
    let end = runtime.record_timing_event()?;
    runtime.synchronize()?;
    let gpu_ms = runtime.elapsed_ms(&start, &end)? / iters as f64;
    Ok((gpu_ms, host_submit_us))
}

#[test]
#[ignore = "M47.5 compressed prefill characterization across W4 dispatch boundaries M={1,2,3,16,32,33,128,256,512}"]
fn m47_5_compressed_prefill_characterization() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let ms = [1usize, 2, 3, 16, 32, 33, 128, 256, 512];
    let shapes = [
        ("ffn_gate_up", 16384usize, 2048usize),
        ("ffn_down", 2048usize, 8192usize),
        ("conv_in_proj", 6144usize, 2048usize),
    ];

    let mut scratch = runtime.alloc_bf16(Shape::new([16384, 2048]))?;
    let mut shape_rows = Vec::new();

    for &(sname, n, k) in &shapes {
        let host_w: Vec<bf16> = (0..(n * k))
            .map(|i| bf16::from_f32((((i * 2654435761) & 1023) as f32 / 512.0 - 1.0) * 0.1))
            .collect();
        let w_bf16 = runtime.upload(&host_w, Shape::new([n, k]))?;
        let (packed, sz) = quantize_weight_w4_asym(&runtime, &w_bf16, 32, false)?;

        // Measure standalone dequant latency once per shape (independent of M).
        let (deq_ms, _) = time_gpu_ms(&runtime, 10, 50, || {
            scratch.set_logical_shape(Shape::new([n, k]))?;
            unsafe {
                runtime.kernels().int4_linear().launch_dequant_asym(
                    runtime.stream(),
                    packed.storage(),
                    sz.storage(),
                    scratch.storage_mut(),
                    n,
                    k,
                    32,
                )
            }
        })?;
        // Traffic: read 0.625 B/param (packed + FP16 scale/zero) + write 2.0 B/param (BF16) = 2.625 B/param
        let deq_bytes = (n * k) as f64 * 2.625;
        let deq_bw_gbs = (deq_bytes / 1e9) / (deq_ms / 1e3);

        for &m in &ms {
            let host_x: Vec<bf16> = (0..(m * k))
                .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.05))
                .collect();
            let x = runtime.upload(&host_x, Shape::new([m, k]))?;
            let mut y = runtime.alloc_bf16(Shape::new([m, n]))?;

            let iters = if m <= 33 { 40 } else { 25 };
            let (bf16_ms, _) = time_gpu_ms(&runtime, 8, iters, || {
                linear_bf16_into(&runtime, &x, &w_bf16, &mut y)
            })?;
            let (deq_bf16_ms, sub_deq_us) = time_gpu_ms(&runtime, 8, iters, || {
                linear_w4_asym_dequant_bf16_into(
                    &runtime,
                    &x,
                    &packed,
                    &sz,
                    n,
                    k,
                    32,
                    &mut scratch,
                    &mut y,
                )
            })?;
            let (fused_ms, sub_fused_us) = time_gpu_ms(&runtime, 8, iters, || {
                linear_w4_asym_into(&runtime, &x, &packed, &sz, n, k, 32, &mut y)
            })?;

            let sm120 = runtime.compute_capability()? == (12, 0);
            let fused_kind = if m <= 2 {
                "w4_gemv"
            } else if sm120 {
                "w4_mma"
            } else {
                "w4_wmma"
            };
            let (active_ms, active_path) = if m
                <= if sm120 {
                    crate::precision::DEFAULT_W4_COMPRESSED_FUSED_MAX_M
                } else {
                    32
                } {
                (fused_ms, format!("fused_{fused_kind}"))
            } else {
                (deq_bf16_ms, "dequant_plus_bf16".to_string())
            };
            let overhead_pct = ((active_ms - bf16_ms) / bf16_ms) * 100.0;

            shape_rows.push(ShapeMRow {
                shape: sname.into(),
                n,
                k,
                m,
                bf16_gemm_ms: bf16_ms,
                dequant_only_ms: deq_ms,
                dequant_bw_gbs: deq_bw_gbs,
                dequant_plus_bf16_ms: deq_bf16_ms,
                fused_w4_ms: fused_ms,
                fused_kernel_kind: fused_kind.into(),
                active_dispatch_ms: active_ms,
                active_dispatch_path: active_path,
                overhead_vs_bf16_pct: overhead_pct,
                host_submit_dequant_plus_bf16_us: sub_deq_us,
                host_submit_fused_us: sub_fused_us,
            });
        }
    }
    drop(scratch);

    // Full-model E2E prefill & mixed prefill/decode across BF16, Q1 compressed, and M1 compressed
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;
    let q1_pol: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json",
    )?)?;
    let m1_pol: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json",
    )?)?;

    let measure_model_ms = |model: &Lfm2Model| -> Result<_> {
        let (pure, mixed, _) = measure_prefill_steps(&runtime, model, &ms)?;
        Ok((pure, mixed))
    };

    let (bf16_pref, bf16_mix) = {
        let mut m = Lfm2Model::load(&runtime, &model_dir())?;
        m.install_fp8_policy(&runtime, &fp8_policy)?;
        m.maximum_fp8_batch = 16;
        measure_model_ms(&m)?
    };
    let (q1_pref, q1_mix) = {
        let mut m = Lfm2Model::load(&runtime, &model_dir())?;
        m.install_w4_policy(
            &runtime,
            &q1_pol,
            Some(&fp8_policy),
            W4ResidencyMode::CompressedDeployment,
            false,
        )?;
        measure_model_ms(&m)?
    };
    let (m1_pref, m1_mix) = {
        let mut m = Lfm2Model::load(&runtime, &model_dir())?;
        m.install_w4_policy(
            &runtime,
            &m1_pol,
            Some(&fp8_policy),
            W4ResidencyMode::CompressedDeployment,
            false,
        )?;
        measure_model_ms(&m)?
    };

    let mut e2e_model_prefill = Vec::new();
    for (i, &m) in ms.iter().enumerate() {
        e2e_model_prefill.push(ModelPrefillMRow {
            m,
            bf16_ms: bf16_pref[i],
            q1_compressed_ms: q1_pref[i],
            q1_delta_pct: ((q1_pref[i] - bf16_pref[i]) / bf16_pref[i]) * 100.0,
            m1_compressed_ms: m1_pref[i],
            m1_delta_pct: ((m1_pref[i] - bf16_pref[i]) / bf16_pref[i]) * 100.0,
        });
    }

    let mixed_chunks = [32usize, 128, 512];
    let mut mixed_step_interference = Vec::new();
    for (i, &chunk_m) in mixed_chunks.iter().enumerate() {
        mixed_step_interference.push(MixedStepInterferenceRow {
            decode_batch: 4,
            decode_ctx: 512,
            prefill_chunk_m: chunk_m,
            bf16_ms: bf16_mix[i],
            q1_compressed_ms: q1_mix[i],
            q1_delta_pct: ((q1_mix[i] - bf16_mix[i]) / bf16_mix[i]) * 100.0,
            m1_compressed_ms: m1_mix[i],
            m1_delta_pct: ((m1_mix[i] - bf16_mix[i]) / bf16_mix[i]) * 100.0,
        });
    }

    let report = M47CompressedPrefillReport {
        dequant_scratch_mib: if runtime.compute_capability()? == (12, 0) {
            0.0
        } else {
            64.0
        },
        w4_dequant_prefill_threshold: if runtime.compute_capability()? == (12, 0) {
            crate::precision::DEFAULT_W4_COMPRESSED_FUSED_MAX_M
        } else {
            32
        },
        shape_boundaries: shape_rows,
        e2e_model_prefill,
        mixed_step_interference,
    };
    let out_path = env::var("LFM25_M47_PREFILL_OUT")
        .unwrap_or_else(|_| "docs/campaign_vii/verification/rtn_prefill.json".to_string());
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;

    println!("=== M47.5 Compressed Prefill Characterization ===");
    for r in &report.shape_boundaries {
        if r.shape == "ffn_gate_up" {
            println!(
                "  gate_up(16384x2048) M={:3}: BF16={:.3}ms | deq={:.3}ms ({:.0}GB/s) | deq+BF16={:.3}ms | fused({:7})={:.3}ms | active={:.3}ms ({:+.1}%)",
                r.m,
                r.bf16_gemm_ms,
                r.dequant_only_ms,
                r.dequant_bw_gbs,
                r.dequant_plus_bf16_ms,
                r.fused_kernel_kind,
                r.fused_w4_ms,
                r.active_dispatch_ms,
                r.overhead_vs_bf16_pct
            );
        }
    }
    println!("--- Full-Model E2E Prefill ---");
    for r in &report.e2e_model_prefill {
        println!(
            "  M={:3}: FP8/BF16={:6.2}ms | Q1_comp={:6.2}ms ({:+5.1}%) | M1_comp={:6.2}ms ({:+5.1}%)",
            r.m, r.bf16_ms, r.q1_compressed_ms, r.q1_delta_pct, r.m1_compressed_ms, r.m1_delta_pct
        );
    }
    println!("--- Mixed Step (B=4 decode @ ctx=512 + prefill chunk) ---");
    for r in &report.mixed_step_interference {
        println!(
            "  chunk={:3}: FP8/BF16={:6.2}ms | Q1_comp={:6.2}ms ({:+5.1}%) | M1_comp={:6.2}ms ({:+5.1}%)",
            r.prefill_chunk_m,
            r.bf16_ms,
            r.q1_compressed_ms,
            r.q1_delta_pct,
            r.m1_compressed_ms,
            r.m1_delta_pct
        );
    }

    Ok(())
}

fn measure_prefill_steps(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    ms: &[usize],
) -> Result<(Vec<f64>, Vec<f64>, usize)> {
    let mut scratch = 0;
    let mut observe = |cache: &BatchModelCache| {
        let ws = cache
            .prefill_workspace
            .as_ref()
            .expect("missing prefill workspace");
        scratch = scratch.max(ws.dequant_bytes());
    };
    let mut prefill_ms = Vec::with_capacity(ms.len());
    let page_size = KvPageSize::P16;
    for &m in ms {
        let pages = (m + 32).div_ceil(page_size.value());
        let mut cache = model.new_batch_cache(runtime, 1, m.max(1), pages, page_size)?;
        let toks: Vec<u32> = (0..m).map(|i| 100 + (i as u32 % 500)).collect();
        let pos: Vec<u32> = (0..m).map(|i| i as u32).collect();
        let rslots = vec![0u32; m];
        let seg_offs = [0u32, m as u32];
        let seg_slots = [0u32];
        let out_rows = [(m - 1) as u32];
        let (lat, _) = time_gpu_ms(runtime, 3, 12, || {
            cache.release(runtime, 0)?;
            cache.reserve(0, m + 16)?;
            let _ = model.forward_ragged_batch(
                runtime,
                &mut cache,
                RaggedBatchInput {
                    token_ids: &toks,
                    positions: &pos,
                    request_slots: &rslots,
                    segment_offsets: &seg_offs,
                    segment_slots: &seg_slots,
                    output_rows: &out_rows,
                    execution_phase: ExecutionPhase::PurePrefill,
                },
            )?;
            Ok(())
        })?;
        observe(&cache);
        prefill_ms.push(lat);
    }

    // Mixed prefill/decode interference: B=4 active decodes at ctx=512 + 1 prefill chunk M in {32, 128, 512}
    let mut mixed_ms = Vec::new();
    let decode_b = 4usize;
    let decode_ctx = 512usize;
    for &chunk_m in &[32usize, 128, 512] {
        let total_slots = decode_b + 1;
        let pages = decode_b * (decode_ctx + 64).div_ceil(page_size.value())
            + (chunk_m + 32).div_ceil(page_size.value());
        let mut cache = model.new_batch_cache(
            runtime,
            total_slots,
            decode_ctx.max(chunk_m) + decode_b,
            pages,
            page_size,
        )?;
        // Seed decode slots with 512-token context once
        for s in 0..decode_b {
            cache.reserve(s, decode_ctx + 32)?;
            let stoks: Vec<u32> = (0..decode_ctx).map(|i| 200 + (i as u32 % 400)).collect();
            let spos: Vec<u32> = (0..decode_ctx).map(|i| i as u32).collect();
            let sslots = vec![s as u32; decode_ctx];
            let _ = model.forward_ragged_batch(
                runtime,
                &mut cache,
                RaggedBatchInput {
                    token_ids: &stoks,
                    positions: &spos,
                    request_slots: &sslots,
                    segment_offsets: &[0, decode_ctx as u32],
                    segment_slots: &[s as u32],
                    output_rows: &[(decode_ctx - 1) as u32],
                    execution_phase: ExecutionPhase::PurePrefill,
                },
            )?;
        }

        let mut step_counter = 0usize;
        let (lat, _) = time_gpu_ms(runtime, 3, 10, || {
            let pslot = decode_b;
            cache.release(runtime, pslot)?;
            cache.reserve(pslot, chunk_m + 16)?;
            // Keep decode slots bounded (re-use position decode_ctx + step_counter % 16 by resetting last slot if needed)
            let mut toks = Vec::with_capacity(decode_b + chunk_m);
            let mut pos = Vec::with_capacity(decode_b + chunk_m);
            let mut rslots = Vec::with_capacity(decode_b + chunk_m);
            let mut seg_offs = Vec::with_capacity(decode_b + 2);
            let mut seg_slots = Vec::with_capacity(decode_b + 1);
            let mut out_rows = Vec::with_capacity(decode_b + 1);
            seg_offs.push(0u32);

            for s in 0..decode_b {
                let cur_len = cache.allocated_tokens[s];
                toks.push(300 + (step_counter as u32 % 100));
                pos.push(cur_len as u32);
                rslots.push(s as u32);
                seg_offs.push(toks.len() as u32);
                seg_slots.push(s as u32);
                out_rows.push((toks.len() - 1) as u32);
            }
            for i in 0..chunk_m {
                toks.push(400 + (i as u32 % 300));
                pos.push(i as u32);
                rslots.push(pslot as u32);
            }
            seg_offs.push(toks.len() as u32);
            seg_slots.push(pslot as u32);
            out_rows.push((toks.len() - 1) as u32);

            step_counter += 1;
            let _ = model.forward_ragged_batch(
                runtime,
                &mut cache,
                RaggedBatchInput {
                    token_ids: &toks,
                    positions: &pos,
                    request_slots: &rslots,
                    segment_offsets: &seg_offs,
                    segment_slots: &seg_slots,
                    output_rows: &out_rows,
                    execution_phase: ExecutionPhase::MixedPrefillDecode,
                },
            )?;
            Ok(())
        })?;
        observe(&cache);
        mixed_ms.push(lat);
    }

    Ok((prefill_ms, mixed_ms, scratch))
}

#[test]
#[ignore = "M59 artifact-backed prefill and mixed attribution"]
fn m59_matched_prefill() -> Result<()> {
    let rt = CudaRuntime::new(0)?;
    let fp8: Fp8PrecisionPolicy = serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;
    let ms = [
        1, 2, 3, 4, 8, 16, 24, 31, 32, 33, 36, 48, 64, 96, 128, 256, 512, 576,
    ];
    let mut rows = Vec::new();
    for (block, order) in ["DQM", "MQD", "QMD", "DMQ", "MDQ", "QDM"]
        .iter()
        .enumerate()
    {
        for arm in order.chars() {
            let mut m = Lfm2Model::load(&rt, &model_dir())?;
            if arm == 'D' {
                m.install_fp8_policy(&rt, &fp8)?;
            } else {
                let name = if arm == 'Q' {
                    "c7_q1_gptq_16_d05"
                } else {
                    "c7_m1_gptq_64"
                };
                let pol = serde_json::from_str(&fs::read_to_string(format!(
                    "docs/campaign_vii/policies/{name}.json"
                ))?)?;
                m.install_w4_policy(
                    &rt,
                    &pol,
                    Some(&fp8),
                    W4ResidencyMode::CompressedDeployment,
                    false,
                )?;
            }
            let (pure, mixed, scratch) = measure_prefill_steps(&rt, &m, &ms)?;
            ensure!(
                scratch == 0 && !m.w4_compressed_requires_dequant_scratch(576),
                "scratch on fused path"
            );
            eprintln!(
                "block={block} {arm} M33={} M512={} mixed32={}",
                pure[9], pure[16], mixed[0]
            );
            rows.push(serde_json::json!({"block":block,"arm":arm,"m":ms,"pure_ms":pure,"chunks":[32,128,512],"mixed_b4_ms":mixed,"max_scratch_bytes":scratch}));
            fs::write(
                "docs/campaign_vii/verification/prefill.json",
                serde_json::to_vec(&rows)?,
            )?;
        }
    }
    Ok(())
}
