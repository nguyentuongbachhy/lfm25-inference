#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use std::{
    env, fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result};
use half::bf16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    cache::KvPageSize,
    cuda::CudaRuntime,
    model::{
        Fp8PrecisionPolicy, HiddenCapture, RaggedBatchInput, evaluation::LogitMetricAccumulator,
    },
    precision::{ExecutionPhase, W4CompressionPolicy, W4ResidencyMode},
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
struct DatasetEntry {
    id: String,
    domain: String,
    text: String,
}

#[derive(Deserialize)]
struct DatasetManifest {
    heldout_acceptance_split: Vec<DatasetEntry>,
}

fn split_fingerprint(entries: &[DatasetEntry]) -> String {
    let mut h = Sha256::new();
    for e in entries {
        h.update(e.id.as_bytes());
        h.update(b":");
        h.update(e.domain.as_bytes());
        h.update(b":");
        h.update(e.text.as_bytes());
        h.update(b"\n");
    }
    format!("{:x}", h.finalize())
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
    // Chunk prefill by 512 for 2K/4K needle tests so peak activation memory stays small.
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

fn run_heldout_teacher_forced(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    prompts: &[Vec<u32>],
    decode_steps: usize,
) -> Result<(Vec<Vec<bf16>>, Vec<u32>, Vec<Vec<bf16>>)> {
    let batch = prompts.len();
    let max_len = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
    let page_size = KvPageSize::P16;
    let pages = batch * (max_len + 16).div_ceil(page_size.value());
    let total_prefill: usize = prompts.iter().map(|p| p.len() - decode_steps).sum();
    let mut cache =
        model.new_batch_cache(runtime, batch, total_prefill.max(batch), pages, page_size)?;
    for (slot, p) in prompts.iter().enumerate() {
        cache.reserve(slot, p.len() + 8)?;
    }

    let mut token_ids = Vec::with_capacity(total_prefill);
    let mut positions = Vec::with_capacity(total_prefill);
    let mut request_slots = Vec::with_capacity(total_prefill);
    let mut segment_offsets = Vec::with_capacity(batch + 1);
    let mut segment_slots = Vec::with_capacity(batch);
    let mut output_rows = Vec::with_capacity(batch);
    segment_offsets.push(0u32);
    let mut prefix_lens = Vec::with_capacity(batch);

    for (slot, p) in prompts.iter().enumerate() {
        let plen = p.len() - decode_steps;
        prefix_lens.push(plen);
        for (pos, &tok) in p[..plen].iter().enumerate() {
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

    let vocab = model.config().vocab_size;
    let mut all_logits = Vec::with_capacity(batch * decode_steps);
    let mut all_targets = Vec::with_capacity(batch * decode_steps);
    let first_h = runtime.download(&first_gpu)?;
    for (slot, p) in prompts.iter().enumerate() {
        all_logits.push(first_h[slot * vocab..(slot + 1) * vocab].to_vec());
        all_targets.push(p[prefix_lens[slot]]);
    }

    let d_slots: Vec<u32> = (0..batch).map(|s| s as u32).collect();
    let d_offs: Vec<u32> = (0..=batch).map(|s| s as u32).collect();
    for step in 0..(decode_steps - 1) {
        let mut toks = Vec::with_capacity(batch);
        let mut pos = Vec::with_capacity(batch);
        for (slot, p) in prompts.iter().enumerate() {
            let pp = prefix_lens[slot] + step;
            toks.push(p[pp]);
            pos.push(pp as u32);
        }
        let step_gpu = model.forward_ragged_batch(
            runtime,
            &mut cache,
            RaggedBatchInput {
                token_ids: &toks,
                positions: &pos,
                request_slots: &d_slots,
                segment_offsets: &d_offs,
                segment_slots: &d_slots,
                output_rows: &d_slots,
                execution_phase: ExecutionPhase::PureDecode,
            },
        )?;
        let step_h = runtime.download(&step_gpu)?;
        for (slot, p) in prompts.iter().enumerate() {
            all_logits.push(step_h[slot * vocab..(slot + 1) * vocab].to_vec());
            all_targets.push(p[prefix_lens[slot] + step + 1]);
        }
    }

    let mut final_hiddens = Vec::with_capacity(batch);
    for p in prompts {
        let mut c = model.new_cache(runtime, p.len() + 8, KvPageSize::P16)?;
        let plen = p.len() - decode_steps;
        let _ = model.forward_logits(runtime, &mut c, &p[..plen])?;
        for &tok in &p[plen..p.len() - 2] {
            let _ = model.forward_logits(runtime, &mut c, &[tok])?;
        }
        let mut cap = HiddenCapture::default();
        let _ = model.forward_logits_captured(runtime, &mut c, &[p[p.len() - 2]], &mut cap)?;
        final_hiddens.push(
            cap.into_points()
                .remove("final_rms_norm")
                .context("missing norm")?,
        );
    }

    Ok((all_logits, all_targets, final_hiddens))
}

fn nrmse_cos(refs: &[Vec<bf16>], cands: &[Vec<bf16>]) -> (f64, f64) {
    let (mut err2, mut ref2, mut tst2, mut dot) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (rv, cv) in refs.iter().zip(cands.iter()) {
        for (&r, &c) in rv.iter().zip(cv.iter()) {
            let rf = f64::from(r.to_f32());
            let cf = f64::from(c.to_f32());
            let d = cf - rf;
            err2 += d * d;
            ref2 += rf * rf;
            tst2 += cf * cf;
            dot += rf * cf;
        }
    }
    let nrmse = if ref2 > 0.0 {
        (err2 / ref2).sqrt()
    } else {
        0.0
    };
    let cos = if ref2 > 0.0 && tst2 > 0.0 {
        dot / (ref2.sqrt() * tst2.sqrt())
    } else {
        1.0
    };
    (nrmse, cos)
}

#[derive(Serialize)]
struct HeldoutPolicyQuality {
    policy: String,
    residency: String,
    observations: u64,
    ref_nll: f64,
    cand_nll: f64,
    ppl_delta_pct: f64,
    mean_kl: f64,
    p95_kl: f64,
    logit_nrmse: f64,
    logit_cosine: f64,
    hidden_nrmse: f64,
    hidden_cosine: f64,
    top1_agreement: f64,
    top5_overlap: f64,
    non_finite_logits: u64,
    ar32_exact_token_match_pct: f64,
    ar32_mean_prefix_match: f64,
    needle_2k_pass: bool,
    needle_4k_pass: bool,
    needle_2k_output: String,
    needle_4k_output: String,
    json_valid_count: usize,
    json_total: usize,
    multilingual_samples: Vec<(String, String)>,
    gate_verdict: String,
}

#[derive(Serialize)]
struct M45QualityReport {
    heldout_split_sha256: String,
    bf16_reference_preserved_exact: bool,
    policies: Vec<HeldoutPolicyQuality>,
}

fn build_needle_prompt(tokenizer: &Lfm2Tokenizer, target_tokens: usize) -> Result<Vec<u32>> {
    let filler = "Telemetry sector log: atmospheric sensors nominal, optical link uptime 99.98%, thermal loops balanced across chassis bays 1 through 8, routine telemetry packet verified. ";
    let needle = "CRITICAL DISPATCH NOTE: The emergency satellite relay beacon code assigned to Base Camp Kestrel is COBALT-ORCHID-7362. Remember this exact code. ";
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

#[test]
#[ignore = "Campaign VI M45 held-out numerical, AR-32, 2K/4K needle, JSON, and multilingual quality acceptance"]
fn m45_run_heldout_quality_acceptance() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let manifest: DatasetManifest =
        serde_json::from_str(&fs::read_to_string("docs/campaign_vi/m41_datasets.json")?)?;
    let holdout_sha = split_fingerprint(&manifest.heldout_acceptance_split);
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;

    // 1. Load BF16 reference model and collect ground-truth held-out logits, hiddens, and 32-tok AR traces.
    let bf16_model = Lfm2Model::load(&runtime, &model_dir())?;
    let decode_steps = 24usize;
    let mut holdout_prompts = Vec::new();
    for e in &manifest.heldout_acceptance_split {
        let mut ids = vec![bf16_model.config().bos_token_id];
        ids.extend(tokenizer.encode_text(&e.text)?);
        holdout_prompts.push(ids);
    }
    let (ref_logits, targets, ref_hiddens) =
        run_heldout_teacher_forced(&runtime, &bf16_model, &holdout_prompts, decode_steps)?;

    // 32-token cumulative AR prompts (EN, VI, FR, ZH + code/reasoning).
    let ar_prompts_raw = [
        (
            "en_tech",
            "Explain in two sentences why weight compression accelerates single-stream LLM decoding on GPUs.",
        ),
        (
            "vi_culture",
            "Hãy giới thiệu ngắn gọn bằng tiếng Việt về thành phố Đà Nẵng trong hai câu.",
        ),
        (
            "fr_science",
            "Expliquez en deux phrases comment fonctionne un télescope interférométrique.",
        ),
        (
            "zh_systems",
            "请用两句话解释为什么量化可以减少大语言模型的显存占用。",
        ),
    ];
    let mut ar_prompt_ids = Vec::new();
    let mut ref_ar_tokens = Vec::new();
    for &(_, p) in &ar_prompts_raw {
        let ids = tokenizer.encode_user_prompt(p)?;
        let generated = greedy_generate(&runtime, &bf16_model, &ids, 32, false)?;
        ar_prompt_ids.push(ids);
        ref_ar_tokens.push(generated);
    }

    // 2K & 4K needle prompts
    let needle_2k_ids = build_needle_prompt(&tokenizer, 1950)?;
    let needle_4k_ids = build_needle_prompt(&tokenizer, 3900)?;

    // 4 structured JSON prompts
    let json_prompts = [
        "Return ONLY valid JSON with keys \"city\" and \"country\" for Tokyo, Japan.",
        "Return ONLY valid JSON with keys \"language\" and \"compiled\" (boolean) for Rust.",
        "Return ONLY valid JSON with keys \"planet\" and \"moons\" (integer 2) for Mars.",
        "Return ONLY valid JSON with keys \"currency\" and \"code\" for Euro (EUR).",
    ];
    let json_prompt_ids: Vec<Vec<u32>> = json_prompts
        .iter()
        .map(|p| tokenizer.encode_user_prompt(p))
        .collect::<Result<_>>()?;

    // Verify BF16 reference exact self-consistency before dropping bf16_model.
    let (ref_logits_2, _, _) =
        run_heldout_teacher_forced(&runtime, &bf16_model, &holdout_prompts, decode_steps)?;
    let max_bf16_diff = ref_logits
        .iter()
        .zip(ref_logits_2.iter())
        .flat_map(|(a, b)| {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
        })
        .fold(0.0f32, f32::max);
    let bf16_reference_preserved_exact = max_bf16_diff == 0.0;
    drop(bf16_model);

    // 2. Evaluate Campaign V FP8 + our 4 promoted W4A16 Pareto policies on the strictly held-out suite!
    let eval_specs: Vec<(&str, Option<&str>, W4ResidencyMode)> = vec![
        ("campaign_v_fp8", None, W4ResidencyMode::RetainBf16Reference),
        (
            "q1_quality_first_16w4",
            Some("docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json"),
            W4ResidencyMode::CompressedDeployment,
        ),
        (
            "b1_balanced_40w4",
            Some("docs/campaign_vi/policies/b1_prot_top40_g32_cvfp8.json"),
            W4ResidencyMode::CompressedDeployment,
        ),
        (
            "m1_memory_speed_64w4",
            Some("docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json"),
            W4ResidencyMode::CompressedDeployment,
        ),
        (
            "m2_max_memory_68w4_0fp8",
            Some("docs/campaign_vi/policies/m2_prot_top68_g32_lmbf16.json"),
            W4ResidencyMode::CompressedDeployment,
        ),
    ];

    let mut results = Vec::new();
    for (name, w4_path_opt, residency) in eval_specs {
        let mut model = Lfm2Model::load(&runtime, &model_dir())?;
        if let Some(w4_path) = w4_path_opt {
            let w4_pol: W4CompressionPolicy = serde_json::from_str(&fs::read_to_string(w4_path)?)?;
            let fp8_opt = if w4_pol.count_fp8_sites() > 0 {
                Some(&fp8_policy)
            } else {
                None
            };
            model.install_w4_policy(&runtime, &w4_pol, fp8_opt, residency, false)?;
        } else {
            model.install_fp8_policy(&runtime, &fp8_policy)?;
            model.maximum_fp8_batch = 16;
        }

        let (cand_logits, _, cand_hiddens) =
            run_heldout_teacher_forced(&runtime, &model, &holdout_prompts, decode_steps)?;
        let mut acc = LogitMetricAccumulator::default();
        for ((r, c), &t) in ref_logits
            .iter()
            .zip(cand_logits.iter())
            .zip(targets.iter())
        {
            acc.observe(r, c, t)?;
        }
        let lm = acc.finish()?;
        let (logit_nrmse, _) = nrmse_cos(&ref_logits, &cand_logits);
        let (hidden_nrmse, hidden_cosine) = nrmse_cos(&ref_hiddens, &cand_hiddens);
        let ppl_delta_pct = (lm.perplexity_delta / lm.reference_perplexity) * 100.0;

        // 32-token cumulative AR comparison + multilingual samples
        let mut exact_toks = 0usize;
        let mut total_toks = 0usize;
        let mut prefix_sum = 0usize;
        let mut multilingual_samples = Vec::new();
        for (idx, (tag, _)) in ar_prompts_raw.iter().enumerate() {
            let generated = greedy_generate(&runtime, &model, &ar_prompt_ids[idx], 32, false)?;
            let rgen = &ref_ar_tokens[idx];
            let mut pfx = 0usize;
            for (&a, &b) in generated.iter().zip(rgen.iter()) {
                if a == b {
                    exact_toks += 1;
                }
                total_toks += 1;
            }
            for (&a, &b) in generated.iter().zip(rgen.iter()) {
                if a == b {
                    pfx += 1;
                } else {
                    break;
                }
            }
            prefix_sum += pfx;
            let decoded = tokenizer.decode(&generated)?;
            multilingual_samples.push((tag.to_string(), decoded.chars().take(120).collect()));
        }

        // 2K & 4K Needle retrieval
        let n2k_toks = greedy_generate(&runtime, &model, &needle_2k_ids, 20, true)?;
        let n2k_text = tokenizer.decode(&n2k_toks)?.trim().to_string();
        let needle_2k_pass = n2k_text.contains("COBALT-ORCHID-7362");

        let n4k_toks = greedy_generate(&runtime, &model, &needle_4k_ids, 20, true)?;
        let n4k_text = tokenizer.decode(&n4k_toks)?.trim().to_string();
        let needle_4k_pass = n4k_text.contains("COBALT-ORCHID-7362");

        // Structured JSON validity
        let mut json_valid = 0usize;
        for ids in &json_prompt_ids {
            let g = greedy_generate(&runtime, &model, ids, 48, true)?;
            let txt = tokenizer.decode(&g)?;
            // Extract first {...} block if wrapped in markdown fences
            let candidate = if let (Some(s), Some(e)) = (txt.find('{'), txt.rfind('}')) {
                &txt[s..=e]
            } else {
                txt.trim()
            };
            if serde_json::from_str::<serde_json::Value>(candidate).is_ok() {
                json_valid += 1;
            }
        }

        let is_qf = name.starts_with("q1_") || name == "campaign_v_fp8";
        let gate_ok = lm.non_finite_logits == 0
            && needle_2k_pass
            && needle_4k_pass
            && json_valid == json_prompt_ids.len()
            && if is_qf {
                lm.mean_kl_bf16_to_candidate <= 0.030
                    && lm.top1_agreement >= 0.90
                    && lm.mean_logit_cosine >= 0.985
                    && hidden_cosine >= 0.975
                    && ppl_delta_pct <= 3.0
            } else {
                lm.mean_kl_bf16_to_candidate <= 0.060
                    && lm.top1_agreement >= 0.88
                    && lm.mean_logit_cosine >= 0.970
                    && hidden_cosine >= 0.950
                    && ppl_delta_pct <= 5.0
            };

        results.push(HeldoutPolicyQuality {
            policy: name.to_string(),
            residency: if w4_path_opt.is_some() {
                residency.as_str().into()
            } else {
                "bf16+fp8".into()
            },
            observations: lm.observations,
            ref_nll: lm.reference_mean_nll,
            cand_nll: lm.candidate_mean_nll,
            ppl_delta_pct,
            mean_kl: lm.mean_kl_bf16_to_candidate,
            p95_kl: lm.p95_kl_bf16_to_candidate,
            logit_nrmse,
            logit_cosine: lm.mean_logit_cosine,
            hidden_nrmse,
            hidden_cosine,
            top1_agreement: lm.top1_agreement,
            top5_overlap: lm.mean_top5_overlap,
            non_finite_logits: lm.non_finite_logits,
            ar32_exact_token_match_pct: (exact_toks as f64 / total_toks as f64) * 100.0,
            ar32_mean_prefix_match: prefix_sum as f64 / ar_prompts_raw.len() as f64,
            needle_2k_pass,
            needle_4k_pass,
            needle_2k_output: n2k_text,
            needle_4k_output: n4k_text,
            json_valid_count: json_valid,
            json_total: json_prompt_ids.len(),
            multilingual_samples,
            gate_verdict: if gate_ok {
                "PASS".into()
            } else {
                "FAIL".into()
            },
        });
    }

    let report = M45QualityReport {
        heldout_split_sha256: holdout_sha,
        bf16_reference_preserved_exact,
        policies: results,
    };
    fs::write(
        "docs/campaign_vi/m45_heldout_quality.json",
        serde_json::to_string_pretty(&report)?,
    )?;

    println!(
        "=== M45 Held-Out Numerical & Task-Level Acceptance (obs=120, BF16_exact={}) ===",
        bf16_reference_preserved_exact
    );
    for r in &report.policies {
        println!(
            "  {:24} KL={:.4} p95={:.3} top1={:.3} top5={:.3} lCos={:.4} hCos={:.4} ppl={:+.2}% | AR32={:4.1}% (pfx={:.1}) N2K={} N4K={} JSON={}/{} [{}]",
            r.policy,
            r.mean_kl,
            r.p95_kl,
            r.top1_agreement,
            r.top5_overlap,
            r.logit_cosine,
            r.hidden_cosine,
            r.ppl_delta_pct,
            r.ar32_exact_token_match_pct,
            r.ar32_mean_prefix_match,
            r.needle_2k_pass,
            r.needle_4k_pass,
            r.json_valid_count,
            r.json_total,
            r.gate_verdict
        );
    }
    let _ = Path::new("docs/campaign_vi/m45_heldout_quality.json");
    Ok(())
}
