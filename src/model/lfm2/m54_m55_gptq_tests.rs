#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use std::{collections::BTreeMap, env, fs, path::PathBuf, sync::Arc};

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{CudaSlice, sys};
use half::bf16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    cache::KvPageSize,
    cuda::CudaRuntime,
    model::{
        Fp8PrecisionPolicy, GptqCalibrationConfig, RaggedBatchInput,
        evaluation::LogitMetricAccumulator, quantization::W4AsymLinearWeight,
    },
    ops,
    precision::{
        ExecutionPhase, W4_GPTQ_QUANTIZATION_RECIPE, W4CompressionPolicy, W4ResidencyMode,
        W4SitePrecision,
    },
    tensor::Shape,
    tokenizer::Lfm2Tokenizer,
};

use super::{
    weights::{LinearWeight, OperatorWeights},
    *,
};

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
struct CorpusEntry {
    id: String,
    domain: String,
    text: String,
}

#[derive(Deserialize)]
struct CalibrationManifest {
    corpus_sha256: String,
    sequences: Vec<CorpusEntry>,
}

#[derive(Deserialize)]
struct Eval4kManifest {
    corpus_sha256: String,
    target_prefix_tokens: usize,
    target_scored_tokens_per_seq: usize,
    sequences: Vec<CorpusEntry>,
}

#[derive(Deserialize)]
struct M41Datasets {
    dev_validation_split: Vec<CorpusEntry>,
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
struct CandidateScreenResult {
    name: String,
    recipe: String,
    w4_sites: usize,
    fp8_sites: usize,
    bf16_sites: usize,
    active_m1_mb: f64,
    resident_mb: f64,
    decode_b1_c128_ms: f64,
    decode_b16_c128_ms: f64,
    decode_b16_tok_s: f64,
    calibration_secs: f64,
    artifact_path: Option<String>,
    artifact_sha256: Option<String>,
    combined: RegimeQualitySummary,
    needle_2k_pass: bool,
    needle_4k_pass: bool,
    json_valid: usize,
    json_total: usize,
    strict_gate_pass: bool,
    balanced_gate_pass: bool,
    strict_failures: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone)]
struct SiteSensitivityEntry {
    site: String,
    n: usize,
    k: usize,
    bf16_bytes: usize,
    w4_g32_bytes: usize,
    bytes_saved_vs_bf16: usize,
    rtn_g32_dev_kl: f64,
    rtn_g32_dev_ppl_delta_pct: f64,
    gptq_g32_dev_kl: f64,
    gptq_g32_dev_ppl_delta_pct: f64,
    kl_reduction_ratio: f64,
    gptq_kl_per_mb_saved: f64,
}

fn load_calibration_sequences(
    tokenizer: &Lfm2Tokenizer,
    bos: u32,
    max_tokens: usize,
) -> Result<(String, Vec<Vec<u32>>)> {
    let manifest: CalibrationManifest = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vii/m54_calibration_corpus.json",
    )?)?;
    let mut seqs = Vec::with_capacity(manifest.sequences.len());
    for e in &manifest.sequences {
        let mut ids = vec![bos];
        ids.extend(tokenizer.encode_text(&e.text)?);
        if ids.len() > max_tokens {
            ids.truncate(max_tokens);
        }
        if ids.len() >= 32 {
            seqs.push(ids);
        }
    }
    Ok((manifest.corpus_sha256, seqs))
}

fn load_4k_corpus(
    path: &str,
    tokenizer: &Lfm2Tokenizer,
    bos: u32,
) -> Result<(String, Vec<PreparedSeq>)> {
    let manifest: Eval4kManifest = serde_json::from_str(&fs::read_to_string(path)?)?;
    let mut ch = Sha256::new();
    for e in &manifest.sequences {
        ch.update(format!("{}:{}:{}\n", e.id, e.domain, e.text).as_bytes());
    }
    let computed_sha = format!("{:x}", ch.finalize());
    ensure!(
        computed_sha == manifest.corpus_sha256,
        "corpus SHA mismatch for {path}: {computed_sha} vs {}",
        manifest.corpus_sha256
    );
    let mut seqs = Vec::with_capacity(manifest.sequences.len());
    for e in &manifest.sequences {
        let mut ids = vec![bos];
        ids.extend(tokenizer.encode_text(&e.text)?);
        let max_total = manifest.target_prefix_tokens + manifest.target_scored_tokens_per_seq;
        if ids.len() > max_total {
            ids.truncate(max_total);
        }
        let scored_len = ids.len() - manifest.target_prefix_tokens;
        seqs.push(PreparedSeq {
            id: e.id.clone(),
            domain: e.domain.clone(),
            tokens: ids,
            prefix_len: manifest.target_prefix_tokens,
            scored_len,
        });
    }
    Ok((manifest.corpus_sha256, seqs))
}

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

fn build_needle_prompt(
    tokenizer: &Lfm2Tokenizer,
    target_tokens: usize,
    code: &str,
) -> Result<Vec<u32>> {
    let filler = "Telemetry sector log: atmospheric sensors nominal, optical link uptime 99.98%, thermal loops balanced across chassis bays 1 through 8, routine telemetry packet verified. ";
    let needle = format!(
        "CRITICAL DISPATCH NOTE: The emergency satellite relay beacon code assigned to Base Camp Kestrel is {code}. Remember this exact code. "
    );
    let question = "\nQuestion: What is the exact emergency satellite relay beacon code assigned to Base Camp Kestrel? Respond with only the code.\nAnswer:";
    let mut text = String::new();
    let filler_toks = tokenizer.encode_text(filler)?.len().max(1);
    let reps = target_tokens / filler_toks;
    let half = reps / 2;
    for _ in 0..half {
        text.push_str(filler);
    }
    text.push_str(&needle);
    for _ in 0..(reps - half) {
        text.push_str(filler);
    }
    text.push_str(question);
    tokenizer.encode_user_prompt(&text)
}

fn check_strict_gate(
    s: &RegimeQualitySummary,
    needle_2k_pass: bool,
    needle_4k_pass: bool,
    json_valid: usize,
    json_total: usize,
) -> (bool, bool, Vec<String>) {
    let mut fails = Vec::new();
    if ![
        s.ppl_delta_pct,
        s.worst_domain_ppl_delta_pct,
        s.p95_seq_ppl_delta_pct,
        s.worst_seq_ppl_delta_pct,
        s.mean_kl,
        s.p95_kl,
        s.logit_cosine,
        s.top1_agreement,
        s.top5_overlap,
    ]
    .iter()
    .all(|x| x.is_finite())
    {
        fails.push("nonfinite metric".into());
    }
    if s.non_finite_logits != 0 {
        fails.push(format!("non_finite={}", s.non_finite_logits));
    }
    if s.ppl_delta_pct > 3.0 {
        fails.push(format!("ppl_delta={:+.2}%>3.0%", s.ppl_delta_pct));
    }
    if s.worst_domain_ppl_delta_pct > 5.0 {
        fails.push(format!(
            "worst_domain={:+.2}%>5.0%",
            s.worst_domain_ppl_delta_pct
        ));
    }
    if s.p95_seq_ppl_delta_pct > 5.0 {
        fails.push(format!("p95_seq={:+.2}%>5.0%", s.p95_seq_ppl_delta_pct));
    }
    if s.worst_seq_ppl_delta_pct > 8.0 {
        fails.push(format!("worst_seq={:+.2}%>8.0%", s.worst_seq_ppl_delta_pct));
    }
    if s.mean_kl > 0.025 {
        fails.push(format!("mean_kl={:.4}>0.025", s.mean_kl));
    }
    if s.p95_kl > 0.100 {
        fails.push(format!("p95_kl={:.4}>0.100", s.p95_kl));
    }
    if s.top1_agreement < 0.920 {
        fails.push(format!("top1={:.4}<0.920", s.top1_agreement));
    }
    if s.top5_overlap < 0.880 {
        fails.push(format!("top5={:.4}<0.880", s.top5_overlap));
    }
    if !needle_2k_pass {
        fails.push("needle_2k=FAIL".into());
    }
    if !needle_4k_pass {
        fails.push("needle_4k=FAIL".into());
    }
    if json_valid != json_total {
        fails.push(format!("json={json_valid}/{json_total}"));
    }
    let strict_pass = fails.is_empty();
    let balanced_pass = s.non_finite_logits == 0
        && s.ppl_delta_pct <= 5.0
        && s.mean_kl <= 0.060
        && s.top1_agreement >= 0.880
        && needle_2k_pass
        && needle_4k_pass
        && json_valid == json_total;
    (strict_pass, balanced_pass, fails)
}

fn bench_graphed_decode_ms(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    batch_size: usize,
    context_len: usize,
) -> Result<f64> {
    let page_size = KvPageSize::P16;
    let pages_per_seq = (context_len + 64).div_ceil(page_size.value());
    let mut cache = model.new_batch_cache(
        runtime,
        batch_size,
        batch_size * context_len.clamp(1, 128),
        batch_size * pages_per_seq,
        page_size,
    )?;
    for slot in 0..batch_size {
        cache.reserve(slot, context_len + 48)?;
    }
    // Prefill context_len tokens per slot in chunks of 128
    let mut pos_cur = 0usize;
    while pos_cur < context_len {
        let len = (context_len - pos_cur).min(128);
        let mut token_ids = Vec::with_capacity(batch_size * len);
        let mut positions = Vec::with_capacity(batch_size * len);
        let mut request_slots = Vec::with_capacity(batch_size * len);
        let mut segment_offsets = Vec::with_capacity(batch_size + 1);
        let mut segment_slots = Vec::with_capacity(batch_size);
        let mut output_rows = Vec::with_capacity(batch_size);
        segment_offsets.push(0u32);
        for slot in 0..batch_size {
            for p in pos_cur..(pos_cur + len) {
                token_ids.push(((p * 17 + slot * 31 + 5) % 30000) as u32 + 10);
                positions.push(p as u32);
                request_slots.push(slot as u32);
            }
            segment_offsets.push(token_ids.len() as u32);
            segment_slots.push(slot as u32);
            output_rows.push((token_ids.len() - 1) as u32);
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
                execution_phase: ExecutionPhase::PurePrefill,
            },
        )?;
        pos_cur += len;
    }

    let mut executor = model.new_decode_executor(runtime, batch_size)?;
    let req_slots: Vec<u32> = (0..batch_size as u32).collect();
    let seg_slots = req_slots.clone();
    let seg_offsets: Vec<u32> = (0..=batch_size as u32).collect();
    let out_rows: Vec<u32> = (0..batch_size as u32).collect();
    let mut graph = None;
    let mut times = Vec::with_capacity(24);
    for step in 1..=30usize {
        let toks: Vec<u32> = (0..batch_size)
            .map(|i| 42 + (step * 7 + i) as u32)
            .collect();
        let pos = vec![(context_len + step - 1) as u32; batch_size];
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
            times.push(runtime.elapsed_ms(&s, &e)?);
        }
    }
    times.sort_by(|a, b| a.total_cmp(b));
    Ok(times[times.len() / 2])
}

/// M54.1: Measure per-site single-site RTN vs GPTQ sensitivity across all 77 sites
/// using Calibration Corpus A (Hessians) and Dev Split B (KL sensitivity).
#[test]
#[ignore = "M54.1 per-site GPTQ vs RTN sensitivity sweep on Calibration A + Dev B"]
fn m54_1_gptq_site_sensitivity() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let mut model = Lfm2Model::load(&runtime, &model_dir())?;
    let bos = model.config().bos_token_id;

    let (_cal_sha, cal_seqs) = load_calibration_sequences(&tokenizer, bos, 512)?;
    let total_cal_tokens: usize = cal_seqs.iter().map(Vec::len).sum();

    // Prepare Dev Split B sequences (64 prefix + 64 scored = 320 scored tokens across 5 domains)
    let m41: M41Datasets =
        serde_json::from_str(&fs::read_to_string("docs/campaign_vi/m41_datasets.json")?)?;
    let mut dev_seqs = Vec::new();
    for e in &m41.dev_validation_split {
        let mut ids = vec![bos];
        ids.extend(tokenizer.encode_text(&e.text)?);
        let prefix = (ids.len() / 2).clamp(16, 48);
        let scored = (ids.len() - prefix).min(64);
        dev_seqs.push(PreparedSeq {
            id: e.id.clone(),
            domain: e.domain.clone(),
            tokens: ids,
            prefix_len: prefix,
            scored_len: scored,
        });
    }
    let (ref_dev_logits, dev_targets) =
        eval_batched_prefill_decode_collect(&runtime, &model, &dev_seqs, dev_seqs.len())?;

    // Helper to evaluate single-site W4 perturbation on Dev Split B
    let eval_dev_kl = |m: &Lfm2Model| -> Result<(f64, f64)> {
        let (cand, _) =
            eval_batched_prefill_decode_collect(&runtime, m, &dev_seqs, dev_seqs.len())?;
        let mut acc = LogitMetricAccumulator::default();
        for i in 0..dev_targets.len() {
            acc.observe(&ref_dev_logits[i], &cand[i], dev_targets[i])?;
        }
        let met = acc.finish()?;
        let ppl_pct = (met.perplexity_delta / met.reference_perplexity) * 100.0;
        Ok((met.mean_kl_bf16_to_candidate, ppl_pct))
    };

    // Enable W4 dispatch mode on model (non-W4 sites stay BF16)
    model.w4_enabled = true;
    let w4_cfg = crate::precision::DomainPrecisionConfig {
        weight_precision: crate::precision::WeightPrecision::SelectiveW4A16Asym,
        activation_quantization: crate::precision::ActivationQuantization::Bf16,
        min_batch_tokens: 1,
        max_batch_tokens: None,
        gemm_algorithm: crate::precision::GemmAlgorithmPolicy::DefaultHeuristic,
    };
    model.precision_policy.decode = w4_cfg;
    model.precision_policy.prefill = w4_cfg;
    model.precision_policy.mixed = w4_cfg;

    // Run exact BF16 forward layer-by-layer on Calibration A to collect Hessians & test each site
    let hidden_size = model.config.hidden_size;
    let inter_size = model.config.effective_intermediate_size();
    let mut hidden_host: Vec<(usize, Vec<bf16>)> = Vec::with_capacity(cal_seqs.len());
    let mut pos_cache: BTreeMap<usize, Tensor<u32>> = BTreeMap::new();
    for seq in &cal_seqs {
        let t = seq.len();
        let tok_gpu = runtime.upload(seq, Shape::new([t]))?;
        let emb_gpu = ops::embedding_bf16(&runtime, &tok_gpu, &model.weights.embedding)?;
        hidden_host.push((t, runtime.download(&emb_gpu)?));
        if let std::collections::btree_map::Entry::Vacant(e) = pos_cache.entry(t) {
            let pos_vec: Vec<u32> = (0..t).map(|p| p as u32).collect();
            e.insert(runtime.upload(&pos_vec, Shape::new([t]))?);
        }
    }

    let mut entries: Vec<SiteSensitivityEntry> = Vec::new();
    let test_site = |model: &mut Lfm2Model,
                     site: String,
                     get_w: &dyn Fn(&mut Lfm2Model) -> &mut LinearWeight,
                     prep: &ops::PreparedGptqHessian,
                     entries: &mut Vec<SiteSensitivityEntry>|
     -> Result<()> {
        let (n, k, rtn_p, rtn_sz, gptq_p, gptq_sz) = {
            let w = get_w(model);
            let bf16_w = w.bf16_ref()?;
            let (rp, rsz) = ops::quantize_weight_w4_asym(&runtime, bf16_w, 32, true)?;
            let (gp, gsz) = ops::gptq_quantize_weight_w4_asym(&runtime, bf16_w, prep, 32, 16)?;
            (w.n, w.k, rp, rsz, gp, gsz)
        };
        // Evaluate RTN
        {
            let w = get_w(model);
            w.w4_asym = Some(W4AsymLinearWeight {
                packed: Arc::new(rtn_p),
                scale_zeros: Arc::new(rtn_sz),
                n,
                k,
                group_size: 32,
            });
        }
        let (rtn_kl, rtn_ppl) = eval_dev_kl(model)?;
        // Evaluate GPTQ
        {
            let w = get_w(model);
            w.w4_asym = Some(W4AsymLinearWeight {
                packed: Arc::new(gptq_p),
                scale_zeros: Arc::new(gptq_sz),
                n,
                k,
                group_size: 32,
            });
        }
        let (gptq_kl, gptq_ppl) = eval_dev_kl(model)?;
        // Restore exact BF16
        get_w(model).w4_asym = None;

        let bf16_bytes = n * k * 2;
        let w4_bytes = n * (k / 2) + n * (k / 32) * 4;
        let saved = bf16_bytes.saturating_sub(w4_bytes);
        let kl_per_mb = gptq_kl / (saved as f64 / (1024.0 * 1024.0));
        let ratio = if gptq_kl > 1e-9 {
            rtn_kl / gptq_kl
        } else {
            1.0
        };
        eprintln!(
            "  {site:32} RTN_KL={rtn_kl:.5} GPTQ_KL={gptq_kl:.5} ({ratio:5.2}x) KL/MB={kl_per_mb:.6}"
        );
        entries.push(SiteSensitivityEntry {
            site,
            n,
            k,
            bf16_bytes,
            w4_g32_bytes: w4_bytes,
            bytes_saved_vs_bf16: saved,
            rtn_g32_dev_kl: rtn_kl,
            rtn_g32_dev_ppl_delta_pct: rtn_ppl,
            gptq_g32_dev_kl: gptq_kl,
            gptq_g32_dev_ppl_delta_pct: gptq_ppl,
            kl_reduction_ratio: ratio,
            gptq_kl_per_mb_saved: kl_per_mb,
        });
        Ok(())
    };

    for layer_idx in 0..model.config.num_hidden_layers {
        let is_conv = matches!(
            model.weights.layers[layer_idx].operator,
            OperatorWeights::Conv(_)
        );

        // 1. Operator input Hessian
        let mut h_op_in: CudaSlice<f32> =
            runtime.stream().alloc_zeros(hidden_size * hidden_size)?;
        let mut h_op_out: CudaSlice<f32> =
            runtime.stream().alloc_zeros(hidden_size * hidden_size)?;
        let mut post_op_host: Vec<(usize, Vec<bf16>)> = Vec::with_capacity(hidden_host.len());

        for (t, h_vec) in &hidden_host {
            let t_len = *t;
            let h_gpu = runtime.upload(h_vec, Shape::new([t_len, hidden_size]))?;
            let norm = ops::rms_norm_bf16(
                &runtime,
                &h_gpu,
                &model.weights.layers[layer_idx].operator_norm,
                model.config.norm_eps,
            )?;
            ops::gptq_accumulate_hessian(&runtime, &norm, &mut h_op_in)?;
            let op_mid = match &model.weights.layers[layer_idx].operator {
                OperatorWeights::Conv(c) => {
                    let proj = ops::linear_bf16(&runtime, &norm, c.input.bf16_ref()?)?;
                    let mut state = runtime.zeros::<bf16>(Shape::new([
                        hidden_size,
                        model.config.conv_l_cache.saturating_sub(1),
                    ]))?;
                    ops::short_conv_lfm2_bf16(&runtime, &proj, &c.convolution, &mut state)?
                }
                OperatorWeights::Attention(a) => {
                    let mut q = ops::linear_bf16(&runtime, &norm, a.query.bf16_ref()?)?
                        .reshape(Shape::new([t_len, 32, 64]))?;
                    let mut k = ops::linear_bf16(&runtime, &norm, a.key.bf16_ref()?)?
                        .reshape(Shape::new([t_len, 8, 64]))?;
                    let v = ops::linear_bf16(&runtime, &norm, a.value.bf16_ref()?)?
                        .reshape(Shape::new([t_len, 8, 64]))?;
                    q = ops::rms_norm_bf16(&runtime, &q, &a.query_norm, model.config.norm_eps)?;
                    k = ops::rms_norm_bf16(&runtime, &k, &a.key_norm, model.config.norm_eps)?;
                    ops::rope_qk_bf16_inplace(
                        &runtime,
                        &mut q,
                        &mut k,
                        &model.inv_freq,
                        &pos_cache[&t_len],
                    )?;
                    ops::prefill_attention_lfm2_bf16(&runtime, &q, &k, &v)?
                        .reshape(Shape::new([t_len, hidden_size]))?
                }
            };
            ops::gptq_accumulate_hessian(&runtime, &op_mid, &mut h_op_out)?;
            let op_out = match &model.weights.layers[layer_idx].operator {
                OperatorWeights::Conv(c) => {
                    ops::linear_bf16(&runtime, &op_mid, c.output.bf16_ref()?)?
                }
                OperatorWeights::Attention(a) => {
                    ops::linear_bf16(&runtime, &op_mid, a.output.bf16_ref()?)?
                }
            };
            let (h_post_op, _) = ops::residual_rms_norm_bf16(
                &runtime,
                &h_gpu,
                &op_out,
                &model.weights.layers[layer_idx].ffn_norm,
                model.config.norm_eps,
            )?;
            post_op_host.push((t_len, runtime.download(&h_post_op)?));
        }

        let prep_in = ops::gptq_prepare_hessian_inverse_chol(
            &runtime,
            &h_op_in,
            hidden_size,
            total_cal_tokens,
            0.01,
        )?;
        drop(h_op_in);
        if is_conv {
            test_site(
                &mut model,
                format!("layers.{layer_idx}.conv.input"),
                &|m| match &mut m.weights.layers[layer_idx].operator {
                    OperatorWeights::Conv(c) => &mut c.input,
                    _ => unreachable!(),
                },
                &prep_in,
                &mut entries,
            )?;
        } else {
            test_site(
                &mut model,
                format!("layers.{layer_idx}.attention.query"),
                &|m| match &mut m.weights.layers[layer_idx].operator {
                    OperatorWeights::Attention(a) => &mut a.query,
                    _ => unreachable!(),
                },
                &prep_in,
                &mut entries,
            )?;
            test_site(
                &mut model,
                format!("layers.{layer_idx}.attention.key"),
                &|m| match &mut m.weights.layers[layer_idx].operator {
                    OperatorWeights::Attention(a) => &mut a.key,
                    _ => unreachable!(),
                },
                &prep_in,
                &mut entries,
            )?;
            test_site(
                &mut model,
                format!("layers.{layer_idx}.attention.value"),
                &|m| match &mut m.weights.layers[layer_idx].operator {
                    OperatorWeights::Attention(a) => &mut a.value,
                    _ => unreachable!(),
                },
                &prep_in,
                &mut entries,
            )?;
        }
        drop(prep_in);

        let prep_out = ops::gptq_prepare_hessian_inverse_chol(
            &runtime,
            &h_op_out,
            hidden_size,
            total_cal_tokens,
            0.01,
        )?;
        drop(h_op_out);
        if is_conv {
            test_site(
                &mut model,
                format!("layers.{layer_idx}.conv.output"),
                &|m| match &mut m.weights.layers[layer_idx].operator {
                    OperatorWeights::Conv(c) => &mut c.output,
                    _ => unreachable!(),
                },
                &prep_out,
                &mut entries,
            )?;
        } else {
            test_site(
                &mut model,
                format!("layers.{layer_idx}.attention.output"),
                &|m| match &mut m.weights.layers[layer_idx].operator {
                    OperatorWeights::Attention(a) => &mut a.output,
                    _ => unreachable!(),
                },
                &prep_out,
                &mut entries,
            )?;
        }
        drop(prep_out);

        // 2. MLP Hessians (gate_up + down) and advance hidden_host
        let mut h_gu: CudaSlice<f32> = runtime.stream().alloc_zeros(hidden_size * hidden_size)?;
        let mut h_down: CudaSlice<f32> = runtime.stream().alloc_zeros(inter_size * inter_size)?;
        let next_norm_ref = if layer_idx + 1 < model.config.num_hidden_layers {
            &model.weights.layers[layer_idx + 1].operator_norm
        } else {
            &model.weights.final_norm
        };
        let mut next_hidden_host = Vec::with_capacity(post_op_host.len());
        for (t, h_vec) in &post_op_host {
            let h_gpu = runtime.upload(h_vec, Shape::new([*t, hidden_size]))?;
            let norm = ops::rms_norm_bf16(
                &runtime,
                &h_gpu,
                &model.weights.layers[layer_idx].ffn_norm,
                model.config.norm_eps,
            )?;
            ops::gptq_accumulate_hessian(&runtime, &norm, &mut h_gu)?;
            let gu = ops::linear_bf16(
                &runtime,
                &norm,
                model.weights.layers[layer_idx]
                    .feed_forward
                    .gate_up
                    .bf16_ref()?,
            )?;
            let act = ops::silu_mul_packed_bf16(&runtime, &gu)?;
            ops::gptq_accumulate_hessian(&runtime, &act, &mut h_down)?;
            let down = ops::linear_bf16(
                &runtime,
                &act,
                model.weights.layers[layer_idx]
                    .feed_forward
                    .down
                    .bf16_ref()?,
            )?;
            let (h_next, _) = ops::residual_rms_norm_bf16(
                &runtime,
                &h_gpu,
                &down,
                next_norm_ref,
                model.config.norm_eps,
            )?;
            next_hidden_host.push((*t, runtime.download(&h_next)?));
        }

        let prep_gu = ops::gptq_prepare_hessian_inverse_chol(
            &runtime,
            &h_gu,
            hidden_size,
            total_cal_tokens,
            0.01,
        )?;
        drop(h_gu);
        test_site(
            &mut model,
            format!("layers.{layer_idx}.mlp.gate_up"),
            &|m| &mut m.weights.layers[layer_idx].feed_forward.gate_up,
            &prep_gu,
            &mut entries,
        )?;
        drop(prep_gu);

        let prep_down = ops::gptq_prepare_hessian_inverse_chol(
            &runtime,
            &h_down,
            inter_size,
            total_cal_tokens,
            0.01,
        )?;
        drop(h_down);
        test_site(
            &mut model,
            format!("layers.{layer_idx}.mlp.down"),
            &|m| &mut m.weights.layers[layer_idx].feed_forward.down,
            &prep_down,
            &mut entries,
        )?;
        drop(prep_down);

        hidden_host = next_hidden_host;
    }

    // 3. LM Head
    {
        let mut h_lm: CudaSlice<f32> = runtime.stream().alloc_zeros(hidden_size * hidden_size)?;
        for (t, h_vec) in &hidden_host {
            let h_gpu = runtime.upload(h_vec, Shape::new([*t, hidden_size]))?;
            let norm = ops::rms_norm_bf16(
                &runtime,
                &h_gpu,
                &model.weights.final_norm,
                model.config.norm_eps,
            )?;
            ops::gptq_accumulate_hessian(&runtime, &norm, &mut h_lm)?;
        }
        let prep_lm = ops::gptq_prepare_hessian_inverse_chol(
            &runtime,
            &h_lm,
            hidden_size,
            total_cal_tokens,
            0.01,
        )?;
        drop(h_lm);
        let n = model.weights.embedding.dims()[0];
        let k = model.weights.embedding.dims()[1];
        let (rp, rsz) = ops::quantize_weight_w4_asym(&runtime, &model.weights.embedding, 32, true)?;
        let (gp, gsz) = ops::gptq_quantize_weight_w4_asym(
            &runtime,
            &model.weights.embedding,
            &prep_lm,
            32,
            16,
        )?;
        model.weights.lm_head_w4_asym = Some(W4AsymLinearWeight {
            packed: Arc::new(rp),
            scale_zeros: Arc::new(rsz),
            n,
            k,
            group_size: 32,
        });
        let (rtn_kl, rtn_ppl) = eval_dev_kl(&model)?;
        model.weights.lm_head_w4_asym = Some(W4AsymLinearWeight {
            packed: Arc::new(gp),
            scale_zeros: Arc::new(gsz),
            n,
            k,
            group_size: 32,
        });
        let (gptq_kl, gptq_ppl) = eval_dev_kl(&model)?;
        model.weights.lm_head_w4_asym = None;
        let bf16_bytes = n * k * 2;
        let w4_bytes = n * (k / 2) + n * (k / 32) * 4;
        let saved = bf16_bytes.saturating_sub(w4_bytes);
        let kl_per_mb = gptq_kl / (saved as f64 / (1024.0 * 1024.0));
        let ratio = if gptq_kl > 1e-9 {
            rtn_kl / gptq_kl
        } else {
            1.0
        };
        eprintln!(
            "  {:32} RTN_KL={rtn_kl:.5} GPTQ_KL={gptq_kl:.5} ({ratio:5.2}x) KL/MB={kl_per_mb:.6}",
            "lm_head"
        );
        entries.push(SiteSensitivityEntry {
            site: "lm_head".to_string(),
            n,
            k,
            bf16_bytes,
            w4_g32_bytes: w4_bytes,
            bytes_saved_vs_bf16: saved,
            rtn_g32_dev_kl: rtn_kl,
            rtn_g32_dev_ppl_delta_pct: rtn_ppl,
            gptq_g32_dev_kl: gptq_kl,
            gptq_g32_dev_ppl_delta_pct: gptq_ppl,
            kl_reduction_ratio: ratio,
            gptq_kl_per_mb_saved: kl_per_mb,
        });
    }

    entries.sort_by(|a, b| a.gptq_kl_per_mb_saved.total_cmp(&b.gptq_kl_per_mb_saved));
    fs::write(
        "docs/campaign_vii/m54_gptq_site_sensitivity.json",
        serde_json::to_string_pretty(&entries)?,
    )?;
    eprintln!(
        "Wrote {} sites to docs/campaign_vii/m54_gptq_site_sensitivity.json",
        entries.len()
    );
    Ok(())
}

fn build_gptq_ranked_policy(
    name: &str,
    ranking: &[SiteSensitivityEntry],
    top_k_w4: usize,
    fp8_policy: &Fp8PrecisionPolicy,
    cal_sha: &str,
    base_template: &W4CompressionPolicy,
) -> W4CompressionPolicy {
    let mut fp8_enabled_sites = std::collections::HashSet::new();
    for s in &fp8_policy.sites {
        if s.enabled {
            fp8_enabled_sites.insert(s.site.clone());
        }
    }
    let mut selected_w4 = std::collections::HashSet::new();
    for entry in ranking {
        if selected_w4.len() >= top_k_w4 {
            break;
        }
        // Protect lm_head from W4 (keep Campaign V FP8 on lm_head — 134 MB -> 67 MB with ~0 KL)
        // and protect layer 0-1 norms/early layers unless budget requires it.
        if entry.site == "lm_head" {
            continue;
        }
        selected_w4.insert(entry.site.clone());
    }
    let mut assignments = BTreeMap::new();
    for entry in ranking {
        let prec = if selected_w4.contains(&entry.site) {
            W4SitePrecision::W4AsymG32
        } else if fp8_enabled_sites.contains(&entry.site) {
            W4SitePrecision::Fp8E4m3
        } else {
            W4SitePrecision::Bf16
        };
        assignments.insert(entry.site.clone(), prec);
    }
    W4CompressionPolicy {
        schema_version: 1,
        name: name.to_string(),
        policy_class: "campaign_vii_gptq_candidate".to_string(),
        acceptance_tier: Some("pending_holdout_d_qualification".to_string()),
        quality_tradeoff_note: Some(format!(
            "Campaign VII GPTQ sensitivity-ranked candidate ({top_k_w4} W4 g=32 sites + Campaign V FP8 on remaining eligible sites)"
        )),
        model_id: base_template.model_id.clone(),
        model_weights_sha256_prefix: base_template.model_weights_sha256_prefix.clone(),
        config_sha256_prefix: base_template.config_sha256_prefix.clone(),
        tokenizer_sha256_prefix: base_template.tokenizer_sha256_prefix.clone(),
        hardware_target: base_template.hardware_target.clone(),
        quantization_recipe: W4_GPTQ_QUANTIZATION_RECIPE.to_string(),
        mse_clip_grid: 16,
        dev_validation_split_sha256: base_template.dev_validation_split_sha256.clone(),
        calibration_corpus_sha256: Some(cal_sha.to_string()),
        weights_artifact: None,
        weights_artifact_sha256: None,
        supported_execution_regimes: vec![
            "pure_decode".into(),
            "mixed_prefill_decode".into(),
            "pure_prefill_adaptive".into(),
        ],
        site_assignments: assignments,
    }
}

/// M54.2: Calibrate and screen candidate GPTQ policies on M47 Regression Split C (4,224 tokens)
/// plus graphed B=1 / B=16 decode speed. NEVER touches Final Holdout Corpus D!
#[test]
#[ignore = "M54.2 GPTQ candidate calibration and M47 regression screening"]
fn m54_2_screen_gptq_candidates_m47_reg() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;
    let q1_template: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json",
    )?)?;
    let q2_template: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vi/policies/q2_prot_top24_g32_cvfp8.json",
    )?)?;
    let b1_template: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vi/policies/b1_prot_top40_g32_cvfp8.json",
    )?)?;
    let m1_template: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json",
    )?)?;

    let ranking: Vec<SiteSensitivityEntry> = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vii/m54_gptq_site_sensitivity.json",
    )?)?;

    let bf16_model = Lfm2Model::load(&runtime, &model_dir())?;
    let bos = bf16_model.config().bos_token_id;
    let (cal_sha, cal_seqs) = load_calibration_sequences(&tokenizer, bos, 512)?;
    let (_m47_sha, m47_seqs) = load_4k_corpus(
        "docs/campaign_vi/m47_independent_4k_corpus.json",
        &tokenizer,
        bos,
    )?;

    let (ref_logits, targets) =
        eval_batched_prefill_decode_collect(&runtime, &bf16_model, &m47_seqs, 8)?;
    drop(bf16_model);

    let needle_2k_ids = build_needle_prompt(&tokenizer, 1950, "AMBER-QUARTZ-4918")?;
    let needle_4k_ids = build_needle_prompt(&tokenizer, 3900, "AMBER-QUARTZ-4918")?;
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

    let as_gptq = |mut pol: W4CompressionPolicy, new_name: &str| {
        pol.name = new_name.to_string();
        pol.quantization_recipe = W4_GPTQ_QUANTIZATION_RECIPE.to_string();
        pol.mse_clip_grid = 16;
        pol.calibration_corpus_sha256 = Some(cal_sha.clone());
        pol
    };

    let candidates: Vec<(W4CompressionPolicy, bool)> = vec![
        // (policy, run_gptq)
        (as_gptq(q1_template.clone(), "c7_q1_gptq_16"), true),
        (
            build_gptq_ranked_policy(
                "c7_gptq_sens20_g32",
                &ranking,
                20,
                &fp8_policy,
                &cal_sha,
                &q1_template,
            ),
            true,
        ),
        (
            build_gptq_ranked_policy(
                "c7_gptq_sens24_g32",
                &ranking,
                24,
                &fp8_policy,
                &cal_sha,
                &q1_template,
            ),
            true,
        ),
        (as_gptq(q2_template, "c7_q2_gptq_24"), true),
        (
            build_gptq_ranked_policy(
                "c7_gptq_sens32_g32",
                &ranking,
                32,
                &fp8_policy,
                &cal_sha,
                &q1_template,
            ),
            true,
        ),
        (
            build_gptq_ranked_policy(
                "c7_gptq_sens40_g32",
                &ranking,
                40,
                &fp8_policy,
                &cal_sha,
                &q1_template,
            ),
            true,
        ),
        (as_gptq(b1_template, "c7_b1_gptq_40"), true),
        (as_gptq(m1_template, "c7_m1_gptq_64"), true),
    ];

    fs::create_dir_all("target/w4_artifacts")?;
    let mut results = Vec::new();

    for (mut pol, run_gptq) in candidates {
        let art_path = PathBuf::from(format!("target/w4_artifacts/{}.w4bin", pol.name));
        let mut model = Lfm2Model::load(&runtime, &model_dir())?;
        let (cal_secs, art_sha) = if run_gptq {
            let cal_cfg = GptqCalibrationConfig {
                damp_percent: 0.01,
                clip_steps: 16,
                calibration_corpus_sha256: cal_sha.clone(),
            };
            let csum = model.calibrate_w4_gptq(&runtime, &pol, &cal_seqs, &cal_cfg, &art_path)?;
            (csum.elapsed_secs, Some(csum.artifact_sha256))
        } else {
            (0.0, None)
        };
        pol.weights_artifact_sha256 = art_sha.clone();
        // Reload fresh model and install from saved .w4bin artifact (verifying full load path!)
        drop(model);
        let mut eval_model = Lfm2Model::load(&runtime, &model_dir())?;
        let fp8_opt = (pol.count_fp8_sites() > 0).then_some(&fp8_policy);
        let install_sum = eval_model.install_w4_policy_with_artifact(
            &runtime,
            &pol,
            fp8_opt,
            W4ResidencyMode::CompressedDeployment,
            false,
            run_gptq.then_some(art_path.as_path()),
        )?;

        let (cand_logits, _) =
            eval_batched_prefill_decode_collect(&runtime, &eval_model, &m47_seqs, 8)?;
        let combined = summarize_against_ref(
            &pol.name,
            "combined",
            "compressed",
            &m47_seqs,
            &ref_logits,
            &cand_logits,
            &targets,
        )?;

        let n2k = tokenizer.decode(&greedy_generate(
            &runtime,
            &eval_model,
            &needle_2k_ids,
            20,
            true,
        )?)?;
        let n4k = tokenizer.decode(&greedy_generate(
            &runtime,
            &eval_model,
            &needle_4k_ids,
            20,
            true,
        )?)?;
        let needle_2k_pass = n2k.contains("AMBER-QUARTZ-4918");
        let needle_4k_pass = n4k.contains("AMBER-QUARTZ-4918");

        let mut json_valid = 0usize;
        for ids in &json_prompt_ids {
            let txt = tokenizer.decode(&greedy_generate(&runtime, &eval_model, ids, 48, true)?)?;
            let cand = if let (Some(s), Some(e)) = (txt.find('{'), txt.rfind('}')) {
                &txt[s..=e]
            } else {
                txt.trim()
            };
            if serde_json::from_str::<serde_json::Value>(cand).is_ok() {
                json_valid += 1;
            }
        }

        let (strict_pass, balanced_pass, strict_fails) = check_strict_gate(
            &combined,
            needle_2k_pass,
            needle_4k_pass,
            json_valid,
            json_prompt_ids.len(),
        );

        let b1_ms = bench_graphed_decode_ms(&runtime, &eval_model, 1, 128)?;
        let b16_ms = bench_graphed_decode_ms(&runtime, &eval_model, 16, 128)?;
        let active_mb = eval_model.w4_cost_profile().decode_traffic_ratio * 1820.33;

        eprintln!(
            "[M54 SCREEN] {:22} W4={:2} FP8={:2} MB={:6.1} B1={:.2}ms B16={:.0}tok/s | PPL={:+.2}% KL={:.4} p95KL={:.4} top1={:.4} worstDom={:+.2}% worstSeq={:+.2}% N2K={} N4K={} JSON={}/4 | STRICT={} {:?}",
            pol.name,
            install_sum.w4_sites,
            install_sum.fp8_sites,
            active_mb,
            b1_ms,
            16000.0 / b16_ms,
            combined.ppl_delta_pct,
            combined.mean_kl,
            combined.p95_kl,
            combined.top1_agreement,
            combined.worst_domain_ppl_delta_pct,
            combined.worst_seq_ppl_delta_pct,
            needle_2k_pass,
            needle_4k_pass,
            json_valid,
            if strict_pass { "PASS" } else { "FAIL" },
            strict_fails
        );

        // Also save the policy JSON under target/w4_artifacts/ for inspection & M55 selection
        let mut pol_out = pol.clone();
        pol_out.weights_artifact = Some(art_path.to_string_lossy().into_owned());
        pol_out.weights_artifact_sha256 = art_sha.clone();
        fs::write(
            format!("target/w4_artifacts/{}.json", pol.name),
            serde_json::to_string_pretty(&pol_out)?,
        )?;

        results.push(CandidateScreenResult {
            name: pol.name,
            recipe: pol.quantization_recipe,
            w4_sites: install_sum.w4_sites,
            fp8_sites: install_sum.fp8_sites,
            bf16_sites: install_sum.bf16_sites,
            active_m1_mb: active_mb,
            resident_mb: install_sum.resident_weight_bytes as f64 / (1024.0 * 1024.0),
            decode_b1_c128_ms: b1_ms,
            decode_b16_c128_ms: b16_ms,
            decode_b16_tok_s: 16000.0 / b16_ms,
            calibration_secs: cal_secs,
            artifact_path: Some(art_path.to_string_lossy().into_owned()),
            artifact_sha256: art_sha,
            combined,
            needle_2k_pass,
            needle_4k_pass,
            json_valid,
            json_total: json_prompt_ids.len(),
            strict_gate_pass: strict_pass,
            balanced_gate_pass: balanced_pass,
            strict_failures: strict_fails,
        });
    }

    fs::write(
        "docs/campaign_vii/m54_candidate_screening_m47_reg.json",
        serde_json::to_string_pretty(&results)?,
    )?;
    Ok(())
}

fn build_gptq_custom_policy(
    name: &str,
    ranking: &[SiteSensitivityEntry],
    top_k_body_w4: usize,
    include_lm_head_w4: bool,
    fp8_policy: &Fp8PrecisionPolicy,
    cal_sha: &str,
    base_template: &W4CompressionPolicy,
) -> W4CompressionPolicy {
    let mut fp8_enabled_sites = std::collections::HashSet::new();
    for s in &fp8_policy.sites {
        if s.enabled {
            fp8_enabled_sites.insert(s.site.clone());
        }
    }
    let mut selected_w4 = std::collections::HashSet::new();
    if include_lm_head_w4 {
        selected_w4.insert("lm_head".to_string());
    }
    let mut body_added = 0usize;
    for entry in ranking {
        if body_added >= top_k_body_w4 {
            break;
        }
        if entry.site == "lm_head"
            || entry.site.starts_with("layers.0.")
            || entry.site.starts_with("layers.1.")
        {
            continue;
        }
        selected_w4.insert(entry.site.clone());
        body_added += 1;
    }
    let mut assignments = BTreeMap::new();
    for entry in ranking {
        let prec = if selected_w4.contains(&entry.site) {
            W4SitePrecision::W4AsymG32
        } else if fp8_enabled_sites.contains(&entry.site) {
            W4SitePrecision::Fp8E4m3
        } else {
            W4SitePrecision::Bf16
        };
        assignments.insert(entry.site.clone(), prec);
    }
    W4CompressionPolicy {
        schema_version: 1,
        name: name.to_string(),
        policy_class: "campaign_vii_gptq_strict_candidate".to_string(),
        acceptance_tier: Some("pending_holdout_d_qualification".to_string()),
        quality_tradeoff_note: Some(format!(
            "Campaign VII GPTQ strict candidate ({} W4 g=32 sites, lm_head_w4={})",
            selected_w4.len(),
            include_lm_head_w4
        )),
        model_id: base_template.model_id.clone(),
        model_weights_sha256_prefix: base_template.model_weights_sha256_prefix.clone(),
        config_sha256_prefix: base_template.config_sha256_prefix.clone(),
        tokenizer_sha256_prefix: base_template.tokenizer_sha256_prefix.clone(),
        hardware_target: base_template.hardware_target.clone(),
        quantization_recipe: W4_GPTQ_QUANTIZATION_RECIPE.to_string(),
        mse_clip_grid: 16,
        dev_validation_split_sha256: base_template.dev_validation_split_sha256.clone(),
        calibration_corpus_sha256: Some(cal_sha.to_string()),
        weights_artifact: None,
        weights_artifact_sha256: None,
        supported_execution_regimes: vec![
            "pure_decode".into(),
            "mixed_prefill_decode".into(),
            "pure_prefill_adaptive".into(),
        ],
        site_assignments: assignments,
    }
}

/// M54.3: Targeted refinement of strict-gate GPTQ candidates (damping ablation +
/// GPTQ-ranked 12..18 body sites + lm_head W4 GPTQ) screened ONLY on M47 Regression C.
/// NEVER touches Final Holdout D!
#[test]
#[ignore = "M54.3 refined strict-gate GPTQ candidate screening on M47 Regression C"]
fn m54_3_refine_gptq_strict_candidates() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;
    let q1_template: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json",
    )?)?;
    let ranking: Vec<SiteSensitivityEntry> = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vii/m54_gptq_site_sensitivity.json",
    )?)?;

    let bf16_model = Lfm2Model::load(&runtime, &model_dir())?;
    let bos = bf16_model.config().bos_token_id;
    let (cal_sha, cal_seqs) = load_calibration_sequences(&tokenizer, bos, 512)?;
    let (_m47_sha, m47_seqs) = load_4k_corpus(
        "docs/campaign_vi/m47_independent_4k_corpus.json",
        &tokenizer,
        bos,
    )?;
    let (ref_logits, targets) =
        eval_batched_prefill_decode_collect(&runtime, &bf16_model, &m47_seqs, 8)?;
    drop(bf16_model);

    let needle_2k_ids = build_needle_prompt(&tokenizer, 1950, "AMBER-QUARTZ-4918")?;
    let needle_4k_ids = build_needle_prompt(&tokenizer, 3900, "AMBER-QUARTZ-4918")?;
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

    let mut q1_d05 = q1_template.clone();
    q1_d05.name = "c7_q1_gptq_16_d05".into();
    q1_d05.quantization_recipe = W4_GPTQ_QUANTIZATION_RECIPE.into();
    q1_d05.mse_clip_grid = 16;
    q1_d05.calibration_corpus_sha256 = Some(cal_sha.clone());

    let specs: Vec<(W4CompressionPolicy, f32)> = vec![
        (q1_d05, 0.05),
        (
            build_gptq_custom_policy(
                "c7_sens14_gptq_d05",
                &ranking,
                14,
                false,
                &fp8_policy,
                &cal_sha,
                &q1_template,
            ),
            0.05,
        ),
        (
            build_gptq_custom_policy(
                "c7_sens16_gptq_d01",
                &ranking,
                16,
                false,
                &fp8_policy,
                &cal_sha,
                &q1_template,
            ),
            0.01,
        ),
        (
            build_gptq_custom_policy(
                "c7_sens16_gptq_d05",
                &ranking,
                16,
                false,
                &fp8_policy,
                &cal_sha,
                &q1_template,
            ),
            0.05,
        ),
        (
            build_gptq_custom_policy(
                "c7_sens12_lmw4_d05",
                &ranking,
                12,
                true,
                &fp8_policy,
                &cal_sha,
                &q1_template,
            ),
            0.05,
        ),
        (
            build_gptq_custom_policy(
                "c7_sens15_lmw4_d05",
                &ranking,
                15,
                true,
                &fp8_policy,
                &cal_sha,
                &q1_template,
            ),
            0.05,
        ),
        (
            build_gptq_custom_policy(
                "c7_sens18_gptq_d05",
                &ranking,
                18,
                false,
                &fp8_policy,
                &cal_sha,
                &q1_template,
            ),
            0.05,
        ),
    ];

    fs::create_dir_all("target/w4_artifacts")?;
    let mut results = Vec::new();
    for (mut pol, damp) in specs {
        let art_path = PathBuf::from(format!("target/w4_artifacts/{}.w4bin", pol.name));
        let mut model = Lfm2Model::load(&runtime, &model_dir())?;
        let cal_cfg = GptqCalibrationConfig {
            damp_percent: damp,
            clip_steps: 16,
            calibration_corpus_sha256: cal_sha.clone(),
        };
        let csum = model.calibrate_w4_gptq(&runtime, &pol, &cal_seqs, &cal_cfg, &art_path)?;
        pol.weights_artifact_sha256 = Some(csum.artifact_sha256.clone());
        drop(model);

        let mut eval_model = Lfm2Model::load(&runtime, &model_dir())?;
        let fp8_opt = (pol.count_fp8_sites() > 0).then_some(&fp8_policy);
        let install_sum = eval_model.install_w4_policy_with_artifact(
            &runtime,
            &pol,
            fp8_opt,
            W4ResidencyMode::CompressedDeployment,
            false,
            Some(art_path.as_path()),
        )?;

        let (cand_logits, _) =
            eval_batched_prefill_decode_collect(&runtime, &eval_model, &m47_seqs, 8)?;
        let combined = summarize_against_ref(
            &pol.name,
            "combined",
            "compressed",
            &m47_seqs,
            &ref_logits,
            &cand_logits,
            &targets,
        )?;

        let n2k = tokenizer.decode(&greedy_generate(
            &runtime,
            &eval_model,
            &needle_2k_ids,
            20,
            true,
        )?)?;
        let n4k = tokenizer.decode(&greedy_generate(
            &runtime,
            &eval_model,
            &needle_4k_ids,
            20,
            true,
        )?)?;
        let needle_2k_pass = n2k.contains("AMBER-QUARTZ-4918");
        let needle_4k_pass = n4k.contains("AMBER-QUARTZ-4918");

        let mut json_valid = 0usize;
        for ids in &json_prompt_ids {
            let txt = tokenizer.decode(&greedy_generate(&runtime, &eval_model, ids, 48, true)?)?;
            let cand = if let (Some(s), Some(e)) = (txt.find('{'), txt.rfind('}')) {
                &txt[s..=e]
            } else {
                txt.trim()
            };
            if serde_json::from_str::<serde_json::Value>(cand).is_ok() {
                json_valid += 1;
            }
        }

        let (strict_pass, balanced_pass, strict_fails) = check_strict_gate(
            &combined,
            needle_2k_pass,
            needle_4k_pass,
            json_valid,
            json_prompt_ids.len(),
        );
        let b1_ms = bench_graphed_decode_ms(&runtime, &eval_model, 1, 128)?;
        let b16_ms = bench_graphed_decode_ms(&runtime, &eval_model, 16, 128)?;
        let active_mb = eval_model.w4_cost_profile().decode_traffic_ratio * 1820.33;

        eprintln!(
            "[M54.3] {:22} damp={:.2} W4={:2} FP8={:2} MB={:6.1} B1={:.2}ms B16={:.0} | PPL={:+.2}% KL={:.4} p95KL={:.4} top1={:.4} top5={:.4} wDom={:+.2}% p95S={:+.2}% wSeq={:+.2}% N2K={} N4K={} JSON={}/4 | STRICT={} {:?}",
            pol.name,
            damp,
            install_sum.w4_sites,
            install_sum.fp8_sites,
            active_mb,
            b1_ms,
            16000.0 / b16_ms,
            combined.ppl_delta_pct,
            combined.mean_kl,
            combined.p95_kl,
            combined.top1_agreement,
            combined.top5_overlap,
            combined.worst_domain_ppl_delta_pct,
            combined.p95_seq_ppl_delta_pct,
            combined.worst_seq_ppl_delta_pct,
            needle_2k_pass,
            needle_4k_pass,
            json_valid,
            if strict_pass { "PASS" } else { "FAIL" },
            strict_fails
        );

        let mut pol_out = pol.clone();
        pol_out.weights_artifact = Some(art_path.to_string_lossy().into_owned());
        pol_out.weights_artifact_sha256 = Some(csum.artifact_sha256.clone());
        fs::write(
            format!("target/w4_artifacts/{}.json", pol.name),
            serde_json::to_string_pretty(&pol_out)?,
        )?;

        results.push(CandidateScreenResult {
            name: pol.name,
            recipe: pol.quantization_recipe,
            w4_sites: install_sum.w4_sites,
            fp8_sites: install_sum.fp8_sites,
            bf16_sites: install_sum.bf16_sites,
            active_m1_mb: active_mb,
            resident_mb: install_sum.resident_weight_bytes as f64 / (1024.0 * 1024.0),
            decode_b1_c128_ms: b1_ms,
            decode_b16_c128_ms: b16_ms,
            decode_b16_tok_s: 16000.0 / b16_ms,
            calibration_secs: csum.elapsed_secs,
            artifact_path: Some(art_path.to_string_lossy().into_owned()),
            artifact_sha256: Some(csum.artifact_sha256),
            combined,
            needle_2k_pass,
            needle_4k_pass,
            json_valid,
            json_total: json_prompt_ids.len(),
            strict_gate_pass: strict_pass,
            balanced_gate_pass: balanced_pass,
            strict_failures: strict_fails,
        });
    }
    fs::write(
        "docs/campaign_vii/m54_3_refined_screening_m47_reg.json",
        serde_json::to_string_pretty(&results)?,
    )?;
    Ok(())
}

#[test]
#[ignore = "Recheck inspected Holdout D against the tracked policies"]
fn m55_final_holdout_d_qualification() -> Result<()> {
    qualify(false)
}

#[test]
#[ignore = "M59 independent confirmation. See m59_preregistration.md"]
fn m59_confirm_frozen_e() -> Result<()> {
    qualify(true)
}

fn qualify(confirm: bool) -> Result<()> {
    use super::m41_m42_sensitivity_and_policy_tests::{capture_final_hidden, hidden_nrmse_and_cos};
    let mut cand_names = vec!["c7_q1_gptq_16_d05", "c7_sens16_gptq_d05"];
    if !confirm {
        cand_names.extend(["c7_sens15_lmw4_d05", "c7_m1_gptq_64"]);
    }
    let corpus = if confirm {
        "docs/campaign_vii/m59_holdout_e.json"
    } else {
        "docs/campaign_vii/m54_final_holdout_4k_corpus.json"
    };
    let out = if confirm {
        "m59_confirmation_e"
    } else {
        "m55_recheck_d"
    };
    let report_path = format!("docs/campaign_vii/verification/{out}.json");
    let needle = if confirm {
        "ORCHID-PEBBLE-5813"
    } else {
        "COBALT-FALCON-7392"
    };
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;

    let bf16_model = Lfm2Model::load(&runtime, &model_dir())?;
    let bos = bf16_model.config().bos_token_id;
    let (holdout_sha, seqs) = load_4k_corpus(corpus, &tokenizer, bos)?;
    let total_scored: usize = seqs.iter().map(|s| s.scored_len).sum();
    ensure!(total_scored >= 4000, "Holdout scored tokens < 4000");

    // 1. Exact BF16 reference logits on Holdout D
    let (ref_logits, targets) =
        eval_batched_prefill_decode_collect(&runtime, &bf16_model, &seqs, 8)?;
    let bf16_fullseq_logits = eval_fullseq_prefill_collect(&runtime, &bf16_model, &seqs)?;
    let bf16_fullseq_sum = summarize_against_ref(
        "bf16_reference",
        "prefill_only_fullseq",
        "bf16",
        &seqs,
        &ref_logits,
        &bf16_fullseq_logits,
        &targets,
    )?;

    let prompts: Vec<_> = seqs.iter().map(|s| s.tokens.clone()).collect();
    let hidden_ref = capture_final_hidden(&runtime, &bf16_model, &prompts, 3)?;
    let hidden_cos = |model: &Lfm2Model| -> Result<f64> {
        let h = capture_final_hidden(&runtime, model, &prompts, 3)?;
        ensure!(
            h.len() == hidden_ref.len()
                && h.iter().zip(&hidden_ref).all(|(a, b)| !a.is_empty()
                    && a.len() == b.len()
                    && a.iter().chain(b).all(|x| x.is_finite())),
            "invalid hidden capture"
        );
        Ok(hidden_nrmse_and_cos(&hidden_ref, &h).1)
    };
    let needle_2k_ids = build_needle_prompt(&tokenizer, 1950, needle)?;
    let needle_4k_ids = build_needle_prompt(&tokenizer, 3900, needle)?;
    let json_prompts = if confirm {
        [
            "Return only valid JSON with keys substance and freezing_c for water at standard pressure.",
            "Return only valid JSON with keys polygon and sides for a hexagon.",
            "Return only valid JSON with keys element and symbol for copper.",
            "Return only valid JSON with keys python_type and mutable (boolean) for a list.",
        ]
    } else {
        [
            "Return ONLY valid JSON with keys \"planet\" and \"moons\" (integer 2) for Mars.",
            "Return ONLY valid JSON with keys \"language\" and \"typed\" (boolean true) for Rust.",
            "Return ONLY valid JSON with keys \"unit\" and \"si_symbol\" (string \"Hz\") for Hertz.",
            "Return ONLY valid JSON with keys \"structure\" and \"lifo\" (boolean true) for Stack.",
        ]
    };
    let json_prompt_ids: Vec<Vec<u32>> = json_prompts
        .iter()
        .map(|p| tokenizer.encode_user_prompt(p))
        .collect::<Result<_>>()?;

    let eval_downstream = |model: &Lfm2Model| -> Result<(bool, bool, usize)> {
        let n2k = tokenizer.decode(&greedy_generate(&runtime, model, &needle_2k_ids, 20, true)?)?;
        let n4k = tokenizer.decode(&greedy_generate(&runtime, model, &needle_4k_ids, 20, true)?)?;
        let mut jv = 0usize;
        for ids in &json_prompt_ids {
            let txt = tokenizer.decode(&greedy_generate(&runtime, model, ids, 48, true)?)?;
            let cand = if let (Some(s), Some(e)) = (txt.find('{'), txt.rfind('}')) {
                &txt[s..=e]
            } else {
                txt.trim()
            };
            if serde_json::from_str::<serde_json::Value>(cand).is_ok() {
                jv += 1;
            }
        }
        Ok((n2k.contains(needle), n4k.contains(needle), jv))
    };

    #[derive(Serialize)]
    struct HoldoutEntry {
        name: String,
        residency: String,
        combined: RegimeQualitySummary,
        final_hidden_cosine: f64,
        prefill_fullseq: Option<RegimeQualitySummary>,
        prefill_handoff: Option<RegimeQualitySummary>,
        needle_2k_pass: bool,
        needle_4k_pass: bool,
        json_valid: usize,
        json_total: usize,
        strict_gate_pass: bool,
        balanced_gate_pass: bool,
        strict_failures: Vec<String>,
        classification: String,
    }

    let mut entries = Vec::new();

    // 2. Default Campaign V FP8 reference on Holdout D
    {
        drop(bf16_model);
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
        let (n2k, n4k, jv) = eval_downstream(&fp8_model)?;
        let (sp, bp, sf) = check_strict_gate(&sum, n2k, n4k, jv, json_prompt_ids.len());
        eprintln!(
            "[{out}] campaign_v_fp8 | PPL={:+.2}% KL={:.4} p95KL={:.4} top1={:.4} worstDom={:+.2}% worstSeq={:+.2}% N2K={} N4K={} JSON={}/4 | STRICT={}",
            sum.ppl_delta_pct,
            sum.mean_kl,
            sum.p95_kl,
            sum.top1_agreement,
            sum.worst_domain_ppl_delta_pct,
            sum.worst_seq_ppl_delta_pct,
            n2k,
            n4k,
            jv,
            if sp { "PASS" } else { "FAIL" }
        );
        entries.push(HoldoutEntry {
            name: "campaign_v_fp8".into(),
            residency: "bf16+fp8".into(),
            combined: sum,
            final_hidden_cosine: hidden_cos(&fp8_model)?,
            prefill_fullseq: None,
            prefill_handoff: None,
            needle_2k_pass: n2k,
            needle_4k_pass: n4k,
            json_valid: jv,
            json_total: json_prompt_ids.len(),
            strict_gate_pass: sp,
            balanced_gate_pass: bp,
            strict_failures: sf,
            classification: "default_reference".into(),
        });
    }

    // 3. Evaluate RTN Q1 baseline + locked GPTQ candidates on Holdout D
    let mut eval_specs: Vec<(String, PathBuf, Option<PathBuf>)> = vec![(
        "rtn_q1_baseline".into(),
        PathBuf::from("docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json"),
        None,
    )];
    for cname in cand_names {
        let pjson = PathBuf::from(format!("docs/campaign_vii/policies/{cname}.json"));
        let pw4 = PathBuf::from(format!("target/w4_artifacts/{cname}.w4bin"));
        ensure!(
            pjson.exists() && pw4.exists(),
            "missing frozen candidate {cname}"
        );
        eval_specs.push((cname.to_string(), pjson, Some(pw4)));
    }

    for (label, pol_path, art_opt) in eval_specs {
        let pol: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(&pol_path)?)?;
        let fp8_opt = (pol.count_fp8_sites() > 0).then_some(&fp8_policy);

        // CompressedDeployment residency (primary production W4 mode)
        let mut m_comp = Lfm2Model::load(&runtime, &model_dir())?;
        m_comp.install_w4_policy_with_artifact(
            &runtime,
            &pol,
            fp8_opt,
            W4ResidencyMode::CompressedDeployment,
            false,
            art_opt.as_deref(),
        )?;
        let (cand_comp, _) = eval_batched_prefill_decode_collect(&runtime, &m_comp, &seqs, 8)?;
        let sum_comp = summarize_against_ref(
            &label,
            "combined",
            "compressed",
            &seqs,
            &ref_logits,
            &cand_comp,
            &targets,
        )?;
        let fullseq_logits = eval_fullseq_prefill_collect(&runtime, &m_comp, &seqs)?;
        let sum_fullseq = summarize_against_ref(
            &label,
            "prefill_only_fullseq",
            "compressed",
            &seqs,
            &ref_logits,
            &fullseq_logits,
            &targets,
        )?;
        let (n2k, n4k, jv) = eval_downstream(&m_comp)?;
        let (mut sp, bp, mut sf) =
            check_strict_gate(&sum_comp, n2k, n4k, jv, json_prompt_ids.len());

        // Prefill-only handoff (W4 prefill -> exact BF16 decode)
        let bf16_decode = Lfm2Model::load(&runtime, &model_dir())?;
        let handoff_logits =
            eval_prefill_handoff_collect(&runtime, &m_comp, &bf16_decode, &seqs, 8)?;
        let sum_handoff = summarize_against_ref(
            &label,
            "prefill_only_handoff",
            "compressed",
            &seqs,
            &ref_logits,
            &handoff_logits,
            &targets,
        )?;
        drop(bf16_decode);
        let final_hidden_cosine = hidden_cos(&m_comp)?;
        drop(m_comp);
        for regime in [&sum_fullseq, &sum_handoff] {
            let (pass, _, failures) =
                check_strict_gate(regime, n2k, n4k, jv, json_prompt_ids.len());
            sp &= pass;
            sf.extend(
                failures
                    .into_iter()
                    .map(|f| format!("{}: {f}", regime.regime)),
            );
        }

        let class = if sp {
            "passed_this_corpus_only"
        } else if bp {
            "experimental_quality_tradeoff"
        } else {
            "experimental_aggressive"
        };

        eprintln!(
            "[{out}] {:22} | PPL={:+.2}% (fullseq={:+.2}%, handoff={:+.2}%) KL={:.4} p95KL={:.4} top1={:.4} top5={:.4} worstDom={:+.2}% p95Seq={:+.2}% worstSeq={:+.2}% N2K={} N4K={} JSON={}/4 | STRICT={} -> {} {:?}",
            label,
            sum_comp.ppl_delta_pct,
            sum_fullseq.ppl_delta_pct,
            sum_handoff.ppl_delta_pct,
            sum_comp.mean_kl,
            sum_comp.p95_kl,
            sum_comp.top1_agreement,
            sum_comp.top5_overlap,
            sum_comp.worst_domain_ppl_delta_pct,
            sum_comp.p95_seq_ppl_delta_pct,
            sum_comp.worst_seq_ppl_delta_pct,
            n2k,
            n4k,
            jv,
            if sp { "PASS" } else { "FAIL" },
            class,
            sf
        );

        entries.push(HoldoutEntry {
            name: label,
            residency: "compressed".into(),
            combined: sum_comp,
            final_hidden_cosine,
            prefill_fullseq: Some(sum_fullseq),
            prefill_handoff: Some(sum_handoff),
            needle_2k_pass: n2k,
            needle_4k_pass: n4k,
            json_valid: jv,
            json_total: json_prompt_ids.len(),
            strict_gate_pass: sp,
            balanced_gate_pass: bp,
            strict_failures: sf,
            classification: class.into(),
        });
    }

    #[derive(Serialize)]
    struct HoldoutReport {
        corpus_path: String,
        corpus_sha256: String,
        total_sequences: usize,
        total_scored_tokens: usize,
        bf16_fullseq_vs_step_ppl_delta_pct: f64,
        entries: Vec<HoldoutEntry>,
    }

    let report = HoldoutReport {
        corpus_path: corpus.into(),
        corpus_sha256: holdout_sha,
        total_sequences: seqs.len(),
        total_scored_tokens: total_scored,
        bf16_fullseq_vs_step_ppl_delta_pct: bf16_fullseq_sum.ppl_delta_pct.abs(),
        entries,
    };
    fs::write(report_path, serde_json::to_string_pretty(&report)?)?;
    Ok(())
}

/// M60.5: Exact first-token logit & EOS investigation for raw completion prompts across
/// BF16, Default FP8, RTN Q1, c7_q1_gptq_16_d05, c7_sens16_gptq_d05, and c7_m1_gptq_64,
/// comparing `no_bos` (current /api/generate & /v1/completions path) vs `with_bos` (`id=1`).
#[test]
#[ignore = "M60.5 raw completion EOS logit audit across all precision policies"]
fn m60_raw_completion_eos_audit() -> Result<()> {
    #[derive(Deserialize)]
    struct RawItem {
        id: String,
        domain: String,
        prompt: String,
    }
    #[derive(Deserialize)]
    struct RawFile {
        samples: Vec<RawItem>,
    }
    #[derive(Serialize)]
    struct TopToken {
        id: u32,
        text: String,
        logit: f32,
        prob: f64,
    }
    #[derive(Serialize)]
    struct PromptAuditRow {
        policy: String,
        bos_mode: String,
        id: String,
        domain: String,
        prompt: String,
        prompt_token_ids: Vec<u32>,
        eos_logit: f32,
        eos_rank: usize,
        eos_prob: f64,
        top5: Vec<TopToken>,
        first_greedy_token: u32,
        immediate_eos: bool,
        greedy_tokens: Vec<u32>,
        greedy_text: String,
        prefill_vs_step_max_diff: Option<f32>,
    }

    let raw_file: RawFile = serde_json::from_str(&fs::read_to_string(
        "target/m60_datasets/raw_completion_25.json",
    )?)?;
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;
    let bos_id = 1u32;
    let eos_id = 7u32;

    let mut all_rows: Vec<PromptAuditRow> = Vec::new();
    let specs: Vec<(&str, Option<&str>, Option<&str>)> = vec![
        ("exact_bf16", None, None),
        ("default_fp8", None, None),
        (
            "rtn_q1_baseline",
            Some("docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json"),
            None,
        ),
        (
            "c7_q1_gptq_16_d05",
            Some("docs/campaign_vii/policies/c7_q1_gptq_16_d05.json"),
            Some("target/w4_artifacts/c7_q1_gptq_16_d05.w4bin"),
        ),
        (
            "c7_sens16_gptq_d05",
            Some("docs/campaign_vii/policies/c7_sens16_gptq_d05.json"),
            Some("target/w4_artifacts/c7_sens16_gptq_d05.w4bin"),
        ),
        (
            "c7_m1_gptq_64",
            Some("docs/campaign_vii/policies/c7_m1_gptq_64.json"),
            Some("target/w4_artifacts/c7_m1_gptq_64.w4bin"),
        ),
    ];

    for (label, pol_path_opt, art_path_opt) in specs {
        let mut model = Lfm2Model::load(&runtime, &model_dir())?;
        if label == "default_fp8" {
            model.install_fp8_policy(&runtime, &fp8_policy)?;
        } else if let Some(pol_path) = pol_path_opt {
            let pol: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(pol_path)?)?;
            let fp8_opt = (pol.count_fp8_sites() > 0).then_some(&fp8_policy);
            model.install_w4_policy_with_artifact(
                &runtime,
                &pol,
                fp8_opt,
                W4ResidencyMode::CompressedDeployment,
                false,
                art_path_opt.map(std::path::Path::new),
            )?;
        }
        let mut cache = model.new_batch_cache(&runtime, 1, 256, 64, KvPageSize::P16)?;
        let vocab = model.config().vocab_size;

        for bos_mode in ["no_bos", "with_bos"] {
            let mut imm_eos_count = 0usize;
            for item in &raw_file.samples {
                let mut toks = tokenizer.encode_text(&item.prompt)?;
                if bos_mode == "with_bos" {
                    toks.insert(0, bos_id);
                }
                cache.release(&runtime, 0)?;
                cache.reserve(0, toks.len() + 24)?;
                let pos: Vec<u32> = (0..toks.len() as u32).collect();
                let slots = vec![0u32; toks.len()];
                let seg_offs = vec![0u32, toks.len() as u32];
                let seg_slots = vec![0u32];
                let out_rows = vec![(toks.len() - 1) as u32];
                let logits_t = model.forward_ragged_batch(
                    &runtime,
                    &mut cache,
                    RaggedBatchInput {
                        token_ids: &toks,
                        positions: &pos,
                        request_slots: &slots,
                        segment_offsets: &seg_offs,
                        segment_slots: &seg_slots,
                        output_rows: &out_rows,
                        execution_phase: ExecutionPhase::PurePrefill,
                    },
                )?;
                let logits_bf16 = runtime.download(&logits_t)?;
                ensure!(logits_bf16.len() == vocab);
                let logits_f32: Vec<f32> = logits_bf16.iter().map(|v| f32::from(*v)).collect();

                // Softmax & EOS rank
                let max_l = logits_f32.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_exp = 0.0f64;
                for &v in &logits_f32 {
                    sum_exp += ((v - max_l) as f64).exp();
                }
                let eos_logit = logits_f32[eos_id as usize];
                let eos_prob = ((eos_logit - max_l) as f64).exp() / sum_exp;
                let eos_rank = 1 + logits_f32.iter().filter(|&&v| v > eos_logit).count();

                // Top-5 tokens
                let mut idx_vals: Vec<(u32, f32)> = logits_f32
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i as u32, v))
                    .collect();
                idx_vals.select_nth_unstable_by(5, |a, b| b.1.total_cmp(&a.1));
                let mut top5_raw = idx_vals[..5].to_vec();
                top5_raw.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top5: Vec<TopToken> = top5_raw
                    .iter()
                    .map(|&(id, logit)| TopToken {
                        id,
                        text: tokenizer
                            .decode(&[id])
                            .unwrap_or_else(|_| format!("<id:{id}>")),
                        logit,
                        prob: ((logit - max_l) as f64).exp() / sum_exp,
                    })
                    .collect();

                let first_tok = top5[0].id;
                let immediate_eos = first_tok == eos_id;
                if immediate_eos {
                    imm_eos_count += 1;
                }

                // Greedy decode up to 16 tokens from the prefilled cache
                let mut generated: Vec<u32> = Vec::new();
                let mut cur_tok = first_tok;
                for cur_pos in (toks.len() as u32..).take(16) {
                    if cur_tok == eos_id {
                        break;
                    }
                    generated.push(cur_tok);
                    let dec_logits = model.forward_decode_batch(
                        &runtime,
                        &mut cache,
                        &[cur_tok],
                        &[cur_pos],
                        &[0],
                    )?;
                    let dec_host = runtime.download(&dec_logits)?;
                    cur_tok = dec_host
                        .iter()
                        .enumerate()
                        .max_by(|a, b| f32::from(*a.1).total_cmp(&f32::from(*b.1)))
                        .map(|(i, _)| i as u32)
                        .unwrap_or(eos_id);
                }
                let greedy_text = tokenizer.decode(&generated).unwrap_or_default();

                // For the reproduction prompt, also verify token-by-token decode matches prefill logits
                let prefill_vs_step_max_diff = if item.id == "raw_00_m58_repro" {
                    cache.release(&runtime, 0)?;
                    cache.reserve(0, toks.len() + 2)?;
                    let mut step_logits_f32 = Vec::new();
                    for (p_idx, &tid) in toks.iter().enumerate() {
                        let out_t = model.forward_decode_batch(
                            &runtime,
                            &mut cache,
                            &[tid],
                            &[p_idx as u32],
                            &[0],
                        )?;
                        if p_idx + 1 == toks.len() {
                            let h = runtime.download(&out_t)?;
                            step_logits_f32 = h.iter().map(|v| f32::from(*v)).collect();
                        }
                    }
                    let max_d = logits_f32
                        .iter()
                        .zip(step_logits_f32.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    Some(max_d)
                } else {
                    None
                };

                if item.id == "raw_00_m58_repro" {
                    eprintln!(
                        "[M60.5] {:20} {:8} | toks={:?} | eos_rank={} eos_p={:.4} eos_l={:.2} | top1=({}:'{}' p={:.4}) | imm_eos={} | prefill_vs_step={:?} | gen='{}'",
                        label,
                        bos_mode,
                        toks,
                        eos_rank,
                        eos_prob,
                        eos_logit,
                        top5[0].id,
                        top5[0].text,
                        top5[0].prob,
                        immediate_eos,
                        prefill_vs_step_max_diff,
                        greedy_text.replace('\n', "\\n")
                    );
                }

                all_rows.push(PromptAuditRow {
                    policy: label.into(),
                    bos_mode: bos_mode.into(),
                    id: item.id.clone(),
                    domain: item.domain.clone(),
                    prompt: item.prompt.clone(),
                    prompt_token_ids: toks,
                    eos_logit,
                    eos_rank,
                    eos_prob,
                    top5,
                    first_greedy_token: first_tok,
                    immediate_eos,
                    greedy_tokens: generated,
                    greedy_text,
                    prefill_vs_step_max_diff,
                });
            }
            eprintln!(
                "[M60.5 SUMMARY] {:20} {:8} | immediate_eos = {}/{}",
                label,
                bos_mode,
                imm_eos_count,
                raw_file.samples.len()
            );
        }
        drop(cache);
        drop(model);
    }

    fs::create_dir_all("docs/campaign_vii/m60")?;
    fs::write(
        "docs/campaign_vii/m60/m60_raw_completion_logits.json",
        serde_json::to_string_pretty(&all_rows)?,
    )?;
    Ok(())
}

/// M60.4: Official WikiText-2-raw-v1 test subset teacher-forced NLL/PPL + KL evaluation.
#[test]
#[ignore = "M60.4 WikiText-2 test subset exact teacher-forced perplexity and KL evaluation"]
fn m60_wikitext2_ppl_eval() -> Result<()> {
    #[derive(Deserialize)]
    struct WtSeq {
        id: String,
        domain: String,
        text: String,
    }
    #[derive(Deserialize)]
    struct WtFile {
        sequences: Vec<WtSeq>,
    }

    let wt: WtFile = serde_json::from_str(&fs::read_to_string(
        "target/m60_datasets/wikitext2_subset.json",
    )?)?;
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;
    let bos = 1u32;

    let mut seqs: Vec<PreparedSeq> = Vec::new();
    let mut total_scored = 0usize;
    for entry in &wt.sequences {
        let mut ids = vec![bos];
        ids.extend(tokenizer.encode_text(&entry.text)?);
        let prefix_len = 64usize;
        let max_total = prefix_len + 256 + 1;
        if ids.len() > max_total {
            ids.truncate(max_total);
        }
        if ids.len() <= prefix_len + 16 {
            continue;
        }
        let scored_len = ids.len() - prefix_len - 1;
        total_scored += scored_len;
        seqs.push(PreparedSeq {
            id: entry.id.clone(),
            domain: entry.domain.clone(),
            tokens: ids,
            prefix_len,
            scored_len,
        });
    }
    eprintln!(
        "[M60.4 WikiText-2] Prepared {} passages, {} total scored tokens",
        seqs.len(),
        total_scored
    );

    let bf16 = Lfm2Model::load(&runtime, &model_dir())?;
    let (ref_logits, targets) = eval_batched_prefill_decode_collect(&runtime, &bf16, &seqs, 8)?;
    drop(bf16);

    let mut summaries = Vec::new();
    let specs: Vec<(&str, Option<&str>, Option<&str>)> = vec![
        ("default_fp8", None, None),
        (
            "rtn_q1_baseline",
            Some("docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json"),
            None,
        ),
        (
            "c7_q1_gptq_16_d05",
            Some("docs/campaign_vii/policies/c7_q1_gptq_16_d05.json"),
            Some("target/w4_artifacts/c7_q1_gptq_16_d05.w4bin"),
        ),
        (
            "c7_sens16_gptq_d05",
            Some("docs/campaign_vii/policies/c7_sens16_gptq_d05.json"),
            Some("target/w4_artifacts/c7_sens16_gptq_d05.w4bin"),
        ),
        (
            "c7_m1_gptq_64",
            Some("docs/campaign_vii/policies/c7_m1_gptq_64.json"),
            Some("target/w4_artifacts/c7_m1_gptq_64.w4bin"),
        ),
    ];

    for (label, pol_path_opt, art_path_opt) in specs {
        let mut model = Lfm2Model::load(&runtime, &model_dir())?;
        if label == "default_fp8" {
            model.install_fp8_policy(&runtime, &fp8_policy)?;
        } else if let Some(pol_path) = pol_path_opt {
            let pol: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(pol_path)?)?;
            let fp8_opt = (pol.count_fp8_sites() > 0).then_some(&fp8_policy);
            model.install_w4_policy_with_artifact(
                &runtime,
                &pol,
                fp8_opt,
                W4ResidencyMode::CompressedDeployment,
                false,
                art_path_opt.map(std::path::Path::new),
            )?;
        }
        let (cand_logits, _) = eval_batched_prefill_decode_collect(&runtime, &model, &seqs, 8)?;
        let summary = summarize_against_ref(
            label,
            "wikitext2_test",
            if label == "default_fp8" {
                "fp8_default"
            } else {
                "compressed"
            },
            &seqs,
            &ref_logits,
            &cand_logits,
            &targets,
        )?;
        eprintln!(
            "[M60.4 WikiText-2] {:20} | ref_ppl={:.3} cand_ppl={:.3} delta={:+.2}% | KL={:.4} p95KL={:.4} | top1={:.4} top5={:.4} | p95Seq={:+.2}% wSeq={:+.2}%",
            label,
            summary.ref_ppl,
            summary.cand_ppl,
            summary.ppl_delta_pct,
            summary.mean_kl,
            summary.p95_kl,
            summary.top1_agreement,
            summary.top5_overlap,
            summary.p95_seq_ppl_delta_pct,
            summary.worst_seq_ppl_delta_pct
        );
        summaries.push(summary);
        drop(model);
    }

    fs::create_dir_all("docs/campaign_vii/m60")?;
    fs::write(
        "docs/campaign_vii/m60/m60_wikitext2_ppl.json",
        serde_json::to_string_pretty(&summaries)?,
    )?;
    Ok(())
}

/// M60.7: Boundary & fallback audit (dispatch thresholds, M=1025 dequant fallback, unaligned K,
/// scratch budgeting, RetainBf16Reference vs CompressedDeployment, and CUDA Graph parity).
#[test]
#[ignore = "M60.7 W4 dispatch boundary, fallback scratch budgeting, and graph/eager parity audit"]
fn m60_dispatch_and_fallback_audit() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;
    let pol: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vii/policies/c7_q1_gptq_16_d05.json",
    )?)?;
    let art = std::path::Path::new("target/w4_artifacts/c7_q1_gptq_16_d05.w4bin");

    // 1. CompressedDeployment scratch budgeting & M=1025 fallback verification
    let mut m_comp = Lfm2Model::load(&runtime, &model_dir())?;
    m_comp.install_w4_policy_with_artifact(
        &runtime,
        &pol,
        Some(&fp8_policy),
        W4ResidencyMode::CompressedDeployment,
        false,
        Some(art),
    )?;
    assert!(!m_comp.w4_compressed_requires_dequant_scratch(576));
    assert!(!m_comp.w4_compressed_requires_dequant_scratch(1024));
    assert!(m_comp.w4_compressed_requires_dequant_scratch(1025));

    // Exercise M=32, 33, 64, 576 (must use 0 MiB dequant scratch) and M=1025 (must fallback cleanly)
    let mut cache = m_comp.new_batch_cache(&runtime, 1, 2048, 1025, KvPageSize::P16)?;
    for m in [32usize, 33, 64, 576] {
        cache.release(&runtime, 0)?;
        cache.reserve(0, m)?;
        let toks: Vec<u32> = (0..m).map(|i| if i == 0 { 1 } else { 42 }).collect();
        let pos: Vec<u32> = (0..m as u32).collect();
        let slots = vec![0u32; m];
        let logits = m_comp.forward_ragged_batch(
            &runtime,
            &mut cache,
            RaggedBatchInput {
                token_ids: &toks,
                positions: &pos,
                request_slots: &slots,
                segment_offsets: &[0, m as u32],
                segment_slots: &[0],
                output_rows: &[(m - 1) as u32],
                execution_phase: ExecutionPhase::PurePrefill,
            },
        )?;
        let host = runtime.download(&logits)?;
        assert!(host.iter().all(|v| f32::from(*v).is_finite()));
        let scratch_bytes = cache
            .prefill_workspace
            .as_ref()
            .map_or(0, |ws| ws.dequant_bytes());
        assert_eq!(
            scratch_bytes, 0,
            "M={m} unexpectedly allocated dequant scratch"
        );
    }
    // Now M=1025 > DEFAULT_W4_COMPRESSED_FUSED_MAX_M=1024 -> exercises dequant+cuBLASLt fallback
    cache.release(&runtime, 0)?;
    cache.reserve(0, 1025)?;
    let toks: Vec<u32> = (0..1025).map(|i| if i == 0 { 1 } else { 42 }).collect();
    let pos: Vec<u32> = (0..1025u32).collect();
    let slots = vec![0u32; 1025];
    let logits_1025 = m_comp.forward_ragged_batch(
        &runtime,
        &mut cache,
        RaggedBatchInput {
            token_ids: &toks,
            positions: &pos,
            request_slots: &slots,
            segment_offsets: &[0, 1025],
            segment_slots: &[0],
            output_rows: &[1024],
            execution_phase: ExecutionPhase::PurePrefill,
        },
    )?;
    let host_1025 = runtime.download(&logits_1025)?;
    assert!(host_1025.iter().all(|v| f32::from(*v).is_finite()));
    let fallback_scratch = cache
        .prefill_workspace
        .as_ref()
        .map_or(0, |ws| ws.dequant_bytes());
    assert_eq!(
        fallback_scratch,
        PrefillWorkspace::w4_dequant_scratch_bytes(m_comp.config()),
        "M=1025 fallback scratch size must match budgeted w4_dequant_scratch_bytes"
    );
    eprintln!(
        "[M60.7 FALLBACK] M=32/33/64/576 scratch=0 B | M=1025 fallback scratch={} B ({} MiB) finite=OK",
        fallback_scratch,
        fallback_scratch / (1024 * 1024)
    );
    drop(cache);
    drop(m_comp);

    // 2. RetainBf16Reference residency & CUDA Graph vs eager parity (B=1, 8, 16)
    let mut m_ret = Lfm2Model::load(&runtime, &model_dir())?;
    m_ret.install_w4_policy_with_artifact(
        &runtime,
        &pol,
        Some(&fp8_policy),
        W4ResidencyMode::RetainBf16Reference,
        false,
        Some(art),
    )?;
    assert!(!m_ret.w4_compressed_requires_dequant_scratch(1025));
    for b in [1usize, 8, 16] {
        let mut c_eager = m_ret.new_batch_cache(&runtime, b, 256, b * 12, KvPageSize::P16)?;
        let mut c_graph = m_ret.new_batch_cache(&runtime, b, 256, b * 12, KvPageSize::P16)?;
        let mut ex_eager = m_ret.new_decode_executor(&runtime, b)?;
        ex_eager.set_cuda_graphs_enabled_for_test(false);
        let mut ex_graph = m_ret.new_decode_executor(&runtime, b)?;
        ex_graph.set_cuda_graphs_enabled_for_test(true);
        let toks: Vec<u32> = (0..b).map(|i| 10 + i as u32).collect();
        let slots: Vec<u32> = (0..b as u32).collect();
        let seg_offs: Vec<u32> = (0..=b as u32).collect();
        for s in 0..b {
            c_eager.reserve(s, 140)?;
            c_graph.reserve(s, 140)?;
        }
        c_eager.prime_context(&runtime, b, 128)?;
        c_graph.prime_context(&runtime, b, 128)?;
        let pos_128 = vec![128u32; b];
        let inp = RaggedBatchInput {
            token_ids: &toks,
            positions: &pos_128,
            request_slots: &slots,
            segment_offsets: &seg_offs,
            segment_slots: &slots,
            output_rows: &slots,
            execution_phase: ExecutionPhase::PureDecode,
        };
        let t_e = runtime.download(
            m_ret
                .try_forward_ragged_decode(&runtime, &mut c_eager, &mut ex_eager, &inp)?
                .context("expected eager decode")?,
        )?;
        let t_g = runtime.download(
            m_ret
                .try_forward_ragged_decode(&runtime, &mut c_graph, &mut ex_graph, &inp)?
                .context("expected graph decode")?,
        )?;
        assert_eq!(t_e, t_g, "B={b} graph vs eager token mismatch");
        let (entries, _clock) = ex_graph.graph_stats();
        assert!(entries >= 1, "B={b} expected cached CUDA graph");
    }
    eprintln!(
        "[M60.7 GRAPH PARITY] RetainBf16Reference B=1,8,16 graphed vs eager exact token parity PASS"
    );
    Ok(())
}
