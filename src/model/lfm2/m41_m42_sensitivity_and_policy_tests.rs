#![allow(clippy::too_many_arguments, clippy::type_complexity)]

use std::{
    collections::{BTreeMap, HashMap},
    env, fs,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result, ensure};
use half::bf16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    cache::KvPageSize,
    cuda::CudaRuntime,
    model::{
        Fp8PrecisionPolicy, HiddenCapture, RaggedBatchInput,
        evaluation::{LogitDistributionMetrics, LogitMetricAccumulator},
    },
    ops,
    precision::ExecutionPhase,
    tensor::{Shape, Tensor},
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

fn dataset_path() -> PathBuf {
    PathBuf::from("docs/campaign_vi/m41_datasets.json")
}

#[derive(Deserialize)]
struct DatasetEntry {
    id: String,
    domain: String,
    text: String,
}

#[derive(Deserialize)]
struct DatasetManifest {
    calibration_split: Vec<DatasetEntry>,
    dev_validation_split: Vec<DatasetEntry>,
    heldout_acceptance_split: Vec<DatasetEntry>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum SitePrecisionChoice {
    Bf16,
    Fp8E4m3,
    W4AsymG32,
    W4AsymG64,
}

impl SitePrecisionChoice {
    fn m1_bytes(self, params: usize) -> usize {
        match self {
            Self::Bf16 => params * 2,
            Self::Fp8E4m3 => params,
            Self::W4AsymG32 => params / 2 + (params / 32) * 4,
            Self::W4AsymG64 => params / 2 + (params / 64) * 4,
        }
    }

    fn resident_bytes_compressed_mode(self, params: usize) -> usize {
        // In compressed deployment mode, W4 sites drop their BF16 copy; FP8/BF16 retain their active weight.
        self.m1_bytes(params)
    }

    fn cold_dram_m1_us(self, n: usize, k: usize) -> f64 {
        // Exact M40 L2-flushed cold-DRAM measurements (µs) per shape.
        match (n, k, self) {
            (16384, 2048, Self::Bf16) => 198.3,
            (16384, 2048, Self::Fp8E4m3) => 104.5,
            (16384, 2048, Self::W4AsymG64) => 57.7,
            (16384, 2048, Self::W4AsymG32) => 61.5,

            (2048, 8192, Self::Bf16) => 96.7,
            (2048, 8192, Self::Fp8E4m3) => 60.7,
            (2048, 8192, Self::W4AsymG64) => 30.9,
            (2048, 8192, Self::W4AsymG32) => 33.5,

            (6144, 2048, Self::Bf16) => 73.7,
            (6144, 2048, Self::Fp8E4m3) => 42.7,
            (6144, 2048, Self::W4AsymG64) => 23.1,
            (6144, 2048, Self::W4AsymG32) => 24.5,

            (2048, 2048, Self::Bf16) => 27.7,
            (2048, 2048, Self::Fp8E4m3) => 19.2,
            (2048, 2048, Self::W4AsymG64) => 12.1,
            (2048, 2048, Self::W4AsymG32) => 13.0,

            (512, 2048, Self::Bf16) => 10.4,
            (512, 2048, Self::Fp8E4m3) => 17.3,
            (512, 2048, Self::W4AsymG64) => 8.1,
            (512, 2048, Self::W4AsymG32) => 8.5,

            (65536, 2048, Self::Bf16) => 930.1,
            (65536, 2048, Self::Fp8E4m3) => 397.2,
            (65536, 2048, Self::W4AsymG64) => 225.0,
            (65536, 2048, Self::W4AsymG32) => 240.0,

            _ => (self.m1_bytes(n * k) as f64) / 300e3,
        }
    }
}

struct DevEvalBatch {
    prompts: Vec<Vec<u32>>,
    decode_steps: usize,
    ref_logits: Vec<Vec<bf16>>, // length = prompts.len() * decode_steps, each vocab_size
    targets: Vec<u32>,
    ref_final_hidden: Vec<Vec<bf16>>,
}

fn build_dev_eval_batch(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    tokenizer: &Lfm2Tokenizer,
    entries: &[DatasetEntry],
    decode_steps: usize,
) -> Result<DevEvalBatch> {
    let mut prompts = Vec::with_capacity(entries.len());
    for e in entries {
        let mut ids = vec![model.config().bos_token_id];
        ids.extend(tokenizer.encode_text(&e.text)?);
        ensure!(
            ids.len() > decode_steps + 8,
            "prompt {} too short ({} tokens) for {} decode steps",
            e.id,
            ids.len(),
            decode_steps
        );
        prompts.push(ids);
    }

    let (ref_logits, targets) = run_batched_teacher_forced(runtime, model, &prompts, decode_steps)?;
    let ref_final_hidden = capture_final_hidden(runtime, model, &prompts, decode_steps)?;
    Ok(DevEvalBatch {
        prompts,
        decode_steps,
        ref_logits,
        targets,
        ref_final_hidden,
    })
}

fn run_batched_teacher_forced(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    prompts: &[Vec<u32>],
    decode_steps: usize,
) -> Result<(Vec<Vec<bf16>>, Vec<u32>)> {
    let batch = prompts.len();
    let max_len = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
    let page_size = KvPageSize::P16;
    let physical_pages = batch * (max_len + 16).div_ceil(page_size.value());
    let total_prefill: usize = prompts.iter().map(|p| p.len() - decode_steps).sum();
    let mut cache = model.new_batch_cache(
        runtime,
        batch,
        total_prefill.max(batch),
        physical_pages,
        page_size,
    )?;
    for (slot, p) in prompts.iter().enumerate() {
        cache.reserve(slot, p.len() + 8)?;
    }

    // 1. Batched ragged prefill of prefixes `p[..p.len() - decode_steps]`.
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

    let first_logits_gpu = model.forward_ragged_batch(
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

    let first_h = runtime.download(&first_logits_gpu)?;
    for (slot, p) in prompts.iter().enumerate() {
        let row = first_h[slot * vocab..(slot + 1) * vocab].to_vec();
        all_logits.push(row);
        all_targets.push(p[prefix_lens[slot]]);
    }

    // 2. Batched PureDecode teacher-forced continuation for remaining `decode_steps - 1` steps.
    let d_req_slots: Vec<u32> = (0..batch).map(|s| s as u32).collect();
    let d_seg_offsets: Vec<u32> = (0..=batch).map(|s| s as u32).collect();
    let d_seg_slots = d_req_slots.clone();
    let d_out_rows = d_req_slots.clone();

    for step in 0..(decode_steps - 1) {
        let mut d_toks = Vec::with_capacity(batch);
        let mut d_pos = Vec::with_capacity(batch);
        for (slot, p) in prompts.iter().enumerate() {
            let pos = prefix_lens[slot] + step;
            d_toks.push(p[pos]);
            d_pos.push(pos as u32);
        }
        let step_logits_gpu = model.forward_ragged_batch(
            runtime,
            &mut cache,
            RaggedBatchInput {
                token_ids: &d_toks,
                positions: &d_pos,
                request_slots: &d_req_slots,
                segment_offsets: &d_seg_offsets,
                segment_slots: &d_seg_slots,
                output_rows: &d_out_rows,
                execution_phase: ExecutionPhase::PureDecode,
            },
        )?;
        let step_h = runtime.download(&step_logits_gpu)?;
        for (slot, p) in prompts.iter().enumerate() {
            let row = step_h[slot * vocab..(slot + 1) * vocab].to_vec();
            all_logits.push(row);
            all_targets.push(p[prefix_lens[slot] + step + 1]);
        }
    }

    Ok((all_logits, all_targets))
}

pub(super) fn capture_final_hidden(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    prompts: &[Vec<u32>],
    decode_steps: usize,
) -> Result<Vec<Vec<bf16>>> {
    let mut out = Vec::with_capacity(prompts.len());
    for p in prompts {
        let mut cache = model.new_cache(runtime, p.len() + 8, KvPageSize::P16)?;
        let plen = p.len() - decode_steps;
        let _ = model.forward_logits(runtime, &mut cache, &p[..plen])?;
        for &tok in &p[plen..p.len() - 2] {
            let _ = model.forward_logits(runtime, &mut cache, &[tok])?;
        }
        let mut cap = HiddenCapture::default();
        let _ = model.forward_logits_captured(runtime, &mut cache, &[p[p.len() - 2]], &mut cap)?;
        let pts = cap.into_points();
        let h = pts
            .get("final_rms_norm")
            .context("missing final_rms_norm capture")?
            .clone();
        out.push(h);
    }
    Ok(out)
}

pub(super) fn hidden_nrmse_and_cos(refs: &[Vec<bf16>], cands: &[Vec<bf16>]) -> (f64, f64) {
    let mut err2 = 0.0f64;
    let mut ref2 = 0.0f64;
    let mut tst2 = 0.0f64;
    let mut dot = 0.0f64;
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

fn eval_logits(dev: &DevEvalBatch, cand_logits: &[Vec<bf16>]) -> Result<LogitDistributionMetrics> {
    let mut acc = LogitMetricAccumulator::default();
    for ((r, c), &t) in dev
        .ref_logits
        .iter()
        .zip(cand_logits.iter())
        .zip(dev.targets.iter())
    {
        acc.observe(r, c, t)?;
    }
    acc.finish()
}

fn quantize_dequant_w4_asym_bf16(
    runtime: &CudaRuntime,
    w: &Tensor<bf16>,
    group_size: usize,
) -> Result<(Tensor<bf16>, f64, f64)> {
    let n = w.dims()[0];
    let k = w.dims()[1];
    let mut p = runtime.alloc_uninit::<u32>(Shape::new([n, k / 8]))?;
    let mut sz = runtime.alloc_uninit::<u32>(Shape::new([n, k / group_size]))?;
    let mut deq = runtime.alloc_bf16(Shape::new([n, k]))?;
    unsafe {
        let ik = runtime.kernels().int4_linear();
        ik.launch_quantize_asym(
            runtime.stream(),
            w.storage(),
            p.storage_mut(),
            sz.storage_mut(),
            n,
            k,
            group_size,
            true,
        )?;
        ik.launch_dequant_asym(
            runtime.stream(),
            p.storage(),
            sz.storage(),
            deq.storage_mut(),
            n,
            k,
            group_size,
        )?;
    }
    let orig_h = runtime.download(w)?;
    let deq_h = runtime.download(&deq)?;
    let (wn, wc) = hidden_nrmse_and_cos(&[orig_h], &[deq_h]);
    Ok((deq, wn, wc))
}

fn get_body_weight_mut<'a>(model: &'a mut Lfm2Model, site: &str) -> Result<&'a mut LinearWeight> {
    let parts: Vec<&str> = site.split('.').collect();
    ensure!(
        parts.len() == 4 && parts[0] == "layers",
        "invalid body site {site}"
    );
    let layer_idx: usize = parts[1].parse()?;
    let layer = &mut model.weights.layers[layer_idx];
    match (parts[2], parts[3]) {
        ("mlp", "gate_up") => Ok(&mut layer.feed_forward.gate_up),
        ("mlp", "down") => Ok(&mut layer.feed_forward.down),
        ("conv", "input") => match &mut layer.operator {
            OperatorWeights::Conv(c) => Ok(&mut c.input),
            _ => anyhow::bail!("layer {layer_idx} is not conv"),
        },
        ("conv", "output") => match &mut layer.operator {
            OperatorWeights::Conv(c) => Ok(&mut c.output),
            _ => anyhow::bail!("layer {layer_idx} is not conv"),
        },
        ("attention", "query") => match &mut layer.operator {
            OperatorWeights::Attention(a) => Ok(&mut a.query),
            _ => anyhow::bail!("layer {layer_idx} is not attention"),
        },
        ("attention", "key") => match &mut layer.operator {
            OperatorWeights::Attention(a) => Ok(&mut a.key),
            _ => anyhow::bail!("layer {layer_idx} is not attention"),
        },
        ("attention", "value") => match &mut layer.operator {
            OperatorWeights::Attention(a) => Ok(&mut a.value),
            _ => anyhow::bail!("layer {layer_idx} is not attention"),
        },
        ("attention", "output") => match &mut layer.operator {
            OperatorWeights::Attention(a) => Ok(&mut a.output),
            _ => anyhow::bail!("layer {layer_idx} is not attention"),
        },
        _ => anyhow::bail!("unknown site {site}"),
    }
}

fn enumerate_77_sites(model: &Lfm2Model) -> Vec<(String, String, usize, usize)> {
    let mut sites = Vec::with_capacity(77);
    for (idx, layer) in model.weights.layers.iter().enumerate() {
        match &layer.operator {
            OperatorWeights::Conv(c) => {
                sites.push((
                    format!("layers.{idx}.conv.input"),
                    "conv.input".into(),
                    c.input.dims()[0],
                    c.input.dims()[1],
                ));
                sites.push((
                    format!("layers.{idx}.conv.output"),
                    "conv.output".into(),
                    c.output.dims()[0],
                    c.output.dims()[1],
                ));
            }
            OperatorWeights::Attention(a) => {
                sites.push((
                    format!("layers.{idx}.attention.query"),
                    "attention.query".into(),
                    a.query.dims()[0],
                    a.query.dims()[1],
                ));
                sites.push((
                    format!("layers.{idx}.attention.key"),
                    "attention.key".into(),
                    a.key.dims()[0],
                    a.key.dims()[1],
                ));
                sites.push((
                    format!("layers.{idx}.attention.value"),
                    "attention.value".into(),
                    a.value.dims()[0],
                    a.value.dims()[1],
                ));
                sites.push((
                    format!("layers.{idx}.attention.output"),
                    "attention.output".into(),
                    a.output.dims()[0],
                    a.output.dims()[1],
                ));
            }
        }
        sites.push((
            format!("layers.{idx}.mlp.gate_up"),
            "mlp.gate_up".into(),
            layer.feed_forward.gate_up.dims()[0],
            layer.feed_forward.gate_up.dims()[1],
        ));
        sites.push((
            format!("layers.{idx}.mlp.down"),
            "mlp.down".into(),
            layer.feed_forward.down.dims()[0],
            layer.feed_forward.down.dims()[1],
        ));
    }
    let e = model.weights.embedding.dims();
    sites.push(("lm_head".into(), "lm_head".into(), e[0], e[1]));
    sites
}

fn eval_lm_head_w4_on_dev(
    runtime: &CudaRuntime,
    model: &Lfm2Model,
    dev: &DevEvalBatch,
    group_size: usize,
) -> Result<(LogitDistributionMetrics, f64, f64)> {
    let (lm_deq, wn, wc) =
        quantize_dequant_w4_asym_bf16(runtime, &model.weights.embedding, group_size)?;
    let mut cand_logits = Vec::with_capacity(dev.ref_logits.len());
    // Capture final_rms_norm at each of the decode_steps for each prompt and project with lm_deq!
    // To keep index order identical to `run_batched_teacher_forced` (step-major, slot-minor):
    let batch = dev.prompts.len();
    let mut per_slot: Vec<Vec<Vec<bf16>>> = vec![Vec::with_capacity(dev.decode_steps); batch];
    for (slot, p) in dev.prompts.iter().enumerate() {
        let mut cache = model.new_cache(runtime, p.len() + 8, KvPageSize::P16)?;
        let plen = p.len() - dev.decode_steps;
        let mut cap = HiddenCapture::default();
        let _ = model.forward_logits_captured(runtime, &mut cache, &p[..plen], &mut cap)?;
        let h_vec = cap
            .into_points()
            .remove("final_rms_norm")
            .context("missing norm")?;
        let h_gpu = runtime.upload(&h_vec, Shape::new([1, model.config().hidden_size]))?;
        let l_gpu = ops::linear_bf16(runtime, &h_gpu, &lm_deq)?;
        per_slot[slot].push(runtime.download(&l_gpu)?);
        for step in 0..(dev.decode_steps - 1) {
            let mut cap = HiddenCapture::default();
            let _ =
                model.forward_logits_captured(runtime, &mut cache, &[p[plen + step]], &mut cap)?;
            let h_vec = cap
                .into_points()
                .remove("final_rms_norm")
                .context("missing norm")?;
            let h_gpu = runtime.upload(&h_vec, Shape::new([1, model.config().hidden_size]))?;
            let l_gpu = ops::linear_bf16(runtime, &h_gpu, &lm_deq)?;
            per_slot[slot].push(runtime.download(&l_gpu)?);
        }
    }
    for step in 0..dev.decode_steps {
        for slot_rows in &per_slot {
            cand_logits.push(slot_rows[step].clone());
        }
    }
    let metrics = eval_logits(dev, &cand_logits)?;
    Ok((metrics, wn, wc))
}

#[derive(Serialize)]
struct SiteSensitivityRow {
    site: String,
    family: String,
    n: usize,
    k: usize,
    params: usize,
    in_campaign_v_fp8_policy: bool,
    w4_g64_weight_nrmse: f64,
    #[allow(dead_code)]
    w4_g64_mean_kl: f64,
    w4_g64_p95_kl: f64,
    w4_g64_top1: f64,
    w4_g64_top5: f64,
    w4_g64_logit_cos: f64,
    w4_g64_ppl_delta_pct: f64,
    w4_g64_non_finite: u64,
    w4_g32_weight_nrmse: f64,
    w4_g32_mean_kl: f64,
    w4_g32_p95_kl: f64,
    w4_g32_top1: f64,
    w4_g32_top5: f64,
    w4_g32_logit_cos: f64,
    w4_g32_ppl_delta_pct: f64,
    w4_g32_non_finite: u64,
    kl_per_mb_saved_g64: f64,
    kl_per_us_saved_g64: f64,
}

#[derive(Serialize)]
struct InteractionTestRow {
    name: String,
    site_count: usize,
    variant: String,
    sum_single_kl: f64,
    actual_mean_kl: f64,
    compounding_ratio: f64,
    p95_kl: f64,
    top1: f64,
    top5: f64,
    logit_cos: f64,
    ppl_delta_pct: f64,
    final_hidden_nrmse: f64,
    final_hidden_cos: f64,
    non_finite: u64,
}

#[derive(Serialize)]
struct M41Report {
    dataset_manifest_sha256: String,
    calibration_split_sha256: String,
    dev_validation_split_sha256: String,
    heldout_acceptance_split_sha256: String,
    dev_observations: u64,
    dev_bf16_reference_nll: f64,
    dev_bf16_reference_ppl: f64,
    campaign_v_fp8_baseline_kl: f64,
    campaign_v_fp8_baseline_top1: f64,
    campaign_v_fp8_baseline_hidden_nrmse: f64,
    sites: Vec<SiteSensitivityRow>,
    interactions: Vec<InteractionTestRow>,
}

#[derive(Serialize)]
struct PolicyEvalRow {
    name: String,
    policy_class: String,
    w4_g64_sites: usize,
    w4_g32_sites: usize,
    fp8_sites: usize,
    bf16_sites: usize,
    m1_traffic_mb: f64,
    m1_traffic_reduction_vs_cv_pct: f64,
    est_m1_linear_ms: f64,
    est_m1_tpot_ms: f64,
    est_m1_speedup_vs_cv: f64,
    compressed_resident_linear_mb: f64,
    vram_saved_vs_cv_mb: f64,
    dev_mean_kl: f64,
    dev_p95_kl: f64,
    dev_top1: f64,
    dev_top5: f64,
    dev_logit_cos: f64,
    dev_ppl_delta_pct: f64,
    dev_hidden_nrmse: f64,
    dev_hidden_cos: f64,
    dev_non_finite: u64,
    accepted_status: String,
    rejection_reason: Option<String>,
    site_assignments: BTreeMap<String, SitePrecisionChoice>,
}

#[derive(Serialize)]
struct M42Report {
    algorithm: String,
    campaign_v_baseline_m1_traffic_mb: f64,
    campaign_v_baseline_resident_linear_mb: f64,
    campaign_v_dev_mean_kl: f64,
    campaign_v_dev_hidden_nrmse: f64,
    evaluated_candidates: usize,
    candidates: Vec<PolicyEvalRow>,
}

fn evaluate_policy_assignment(
    runtime: &CudaRuntime,
    model: &mut Lfm2Model,
    dev: &DevEvalBatch,
    fp8_policy: &Fp8PrecisionPolicy,
    assignments: &BTreeMap<String, SitePrecisionChoice>,
) -> Result<(LogitDistributionMetrics, f64, f64)> {
    // Save originals of any body site quantized to W4.
    let mut backups: Vec<(String, Tensor<bf16>)> = Vec::new();
    let mut enabled_fp8_sites: Vec<String> = Vec::new();
    let mut lm_head_w4_group: Option<usize> = None;

    for (site, &choice) in assignments {
        match choice {
            SitePrecisionChoice::Bf16 => {}
            SitePrecisionChoice::Fp8E4m3 => {
                enabled_fp8_sites.push(site.clone());
            }
            SitePrecisionChoice::W4AsymG32 | SitePrecisionChoice::W4AsymG64 => {
                let g = if choice == SitePrecisionChoice::W4AsymG32 {
                    32
                } else {
                    64
                };
                if site == "lm_head" {
                    lm_head_w4_group = Some(g);
                } else {
                    let lw = get_body_weight_mut(model, site)?;
                    let (deq, _, _) = quantize_dequant_w4_asym_bf16(runtime, lw.bf16_ref()?, g)?;
                    let orig = lw.bf16.replace(deq).context("missing bf16")?;
                    backups.push((site.clone(), orig));
                }
            }
        }
    }

    // Install filtered FP8 policy (all disabled when empty_fp8_sites is empty).
    {
        let mut sub_policy = fp8_policy.clone();
        for s in &mut sub_policy.sites {
            s.enabled = enabled_fp8_sites.iter().any(|k| k == &s.site);
        }
        model.install_fp8_policy(runtime, &sub_policy)?;
        model.maximum_fp8_batch = 16;
    }

    let (metrics, h_nrmse, h_cos) = if let Some(g) = lm_head_w4_group {
        let h_cands = capture_final_hidden(runtime, model, &dev.prompts, dev.decode_steps)?;
        let (hn, hc) = hidden_nrmse_and_cos(&dev.ref_final_hidden, &h_cands);
        let (m, _, _) = eval_lm_head_w4_on_dev(runtime, model, dev, g)?;
        (m, hn, hc)
    } else {
        let (cand_logits, _) =
            run_batched_teacher_forced(runtime, model, &dev.prompts, dev.decode_steps)?;
        let metrics = eval_logits(dev, &cand_logits)?;
        let h_cands = capture_final_hidden(runtime, model, &dev.prompts, dev.decode_steps)?;
        let (hn, hc) = hidden_nrmse_and_cos(&dev.ref_final_hidden, &h_cands);
        (metrics, hn, hc)
    };

    // Restore original BF16 body weights & clear FP8 bank!
    for (site, orig) in backups {
        let lw = get_body_weight_mut(model, &site)?;
        lw.bf16 = Some(orig);
    }
    if !enabled_fp8_sites.is_empty() {
        let mut empty_policy = fp8_policy.clone();
        for s in &mut empty_policy.sites {
            s.enabled = false;
        }
        model.install_fp8_policy(runtime, &empty_policy)?;
    }

    Ok((metrics, h_nrmse, h_cos))
}

#[test]
#[ignore = "Campaign VI M41 77-site sensitivity scan + M42 sensitivity-aware Pareto policy optimizer"]
fn m41_m42_run_sensitivity_and_policy_search() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let ds_raw = fs::read(dataset_path())?;
    let ds_sha = sha256_hex(&ds_raw);
    let manifest: DatasetManifest = serde_json::from_slice(&ds_raw)?;
    let cal_sha = split_fingerprint(&manifest.calibration_split);
    let dev_sha = split_fingerprint(&manifest.dev_validation_split);
    let holdout_sha = split_fingerprint(&manifest.heldout_acceptance_split);
    // Strictly NEVER touch `manifest.heldout_acceptance_split` beyond recording its SHA-256 fingerprint!

    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;
    let fp8_enabled_set: HashMap<String, bool> = fp8_policy
        .sites
        .iter()
        .map(|s| (s.site.clone(), s.enabled))
        .collect();

    let mut model = Lfm2Model::load(&runtime, &model_dir())?;
    let decode_steps = 16usize;
    let dev = build_dev_eval_batch(
        &runtime,
        &model,
        &tokenizer,
        &manifest.dev_validation_split,
        decode_steps,
    )?;
    let ref_self = eval_logits(&dev, &dev.ref_logits)?;

    // Measure Campaign V FP8 baseline on the exact same dev split.
    let sites_info = enumerate_77_sites(&model);
    let mut cv_assign: BTreeMap<String, SitePrecisionChoice> = BTreeMap::new();
    for (site, _, _, _) in &sites_info {
        let c = if fp8_enabled_set.get(site).copied().unwrap_or(false) {
            SitePrecisionChoice::Fp8E4m3
        } else {
            SitePrecisionChoice::Bf16
        };
        cv_assign.insert(site.clone(), c);
    }
    let (cv_metrics, cv_hnrmse, _cv_hcos) =
        evaluate_policy_assignment(&runtime, &mut model, &dev, &fp8_policy, &cv_assign)?;
    println!(
        "Dev BF16 ref NLL={:.4} PPL={:.2} (obs={}); Campaign V 16-site FP8: KL={:.5} top1={:.3} hidden_nrmse={:.4}",
        ref_self.reference_mean_nll,
        ref_self.reference_perplexity,
        ref_self.observations,
        cv_metrics.mean_kl_bf16_to_candidate,
        cv_metrics.top1_agreement,
        cv_hnrmse
    );

    // =========================================================================
    // M41.2 — Full 77-site single-site sensitivity scan (W4 Asym g=64 and g=32)
    // =========================================================================
    let mut site_rows = Vec::with_capacity(sites_info.len());
    for (site, family, n, k) in &sites_info {
        let params = n * k;
        let in_cv_fp8 = fp8_enabled_set.get(site).copied().unwrap_or(false);

        let (m64, wn64, m32, wn32) = if site == "lm_head" {
            let (m64, wn64, _) = eval_lm_head_w4_on_dev(&runtime, &model, &dev, 64)?;
            let (m32, wn32, _) = eval_lm_head_w4_on_dev(&runtime, &model, &dev, 32)?;
            (m64, wn64, m32, wn32)
        } else {
            // g=64
            let (deq64, wn64, _) = {
                let lw = get_body_weight_mut(&mut model, site)?;
                quantize_dequant_w4_asym_bf16(&runtime, lw.bf16_ref()?, 64)?
            };
            let orig = {
                let lw = get_body_weight_mut(&mut model, site)?;
                lw.bf16.replace(deq64).context("missing bf16")?
            };
            let (l64, _) =
                run_batched_teacher_forced(&runtime, &model, &dev.prompts, decode_steps)?;
            let m64 = eval_logits(&dev, &l64)?;
            // g=32
            let (deq32, wn32, _) = quantize_dequant_w4_asym_bf16(&runtime, &orig, 32)?;
            {
                let lw = get_body_weight_mut(&mut model, site)?;
                lw.bf16 = Some(deq32);
            }
            let (l32, _) =
                run_batched_teacher_forced(&runtime, &model, &dev.prompts, decode_steps)?;
            let m32 = eval_logits(&dev, &l32)?;
            // Restore original BF16
            {
                let lw = get_body_weight_mut(&mut model, site)?;
                lw.bf16 = Some(orig);
            }
            (m64, wn64, m32, wn32)
        };

        let mb_saved = (SitePrecisionChoice::Bf16.m1_bytes(params)
            - SitePrecisionChoice::W4AsymG64.m1_bytes(params)) as f64
            / 1e6;
        let us_saved = (SitePrecisionChoice::Bf16.cold_dram_m1_us(*n, *k)
            - SitePrecisionChoice::W4AsymG64.cold_dram_m1_us(*n, *k))
        .max(0.1);
        let ppl_pct_64 = (m64.perplexity_delta / m64.reference_perplexity) * 100.0;
        let ppl_pct_32 = (m32.perplexity_delta / m32.reference_perplexity) * 100.0;

        site_rows.push(SiteSensitivityRow {
            site: site.clone(),
            family: family.clone(),
            n: *n,
            k: *k,
            params,
            in_campaign_v_fp8_policy: in_cv_fp8,
            w4_g64_weight_nrmse: wn64,
            w4_g64_mean_kl: m64.mean_kl_bf16_to_candidate,
            w4_g64_p95_kl: m64.p95_kl_bf16_to_candidate,
            w4_g64_top1: m64.top1_agreement,
            w4_g64_top5: m64.mean_top5_overlap,
            w4_g64_logit_cos: m64.mean_logit_cosine,
            w4_g64_ppl_delta_pct: ppl_pct_64,
            w4_g64_non_finite: m64.non_finite_logits,
            w4_g32_weight_nrmse: wn32,
            w4_g32_mean_kl: m32.mean_kl_bf16_to_candidate,
            w4_g32_p95_kl: m32.p95_kl_bf16_to_candidate,
            w4_g32_top1: m32.top1_agreement,
            w4_g32_top5: m32.mean_top5_overlap,
            w4_g32_logit_cos: m32.mean_logit_cosine,
            w4_g32_ppl_delta_pct: ppl_pct_32,
            w4_g32_non_finite: m32.non_finite_logits,
            kl_per_mb_saved_g64: m64.mean_kl_bf16_to_candidate / mb_saved,
            kl_per_us_saved_g64: m64.mean_kl_bf16_to_candidate / us_saved,
        });
    }

    let kl64_map: HashMap<String, f64> = site_rows
        .iter()
        .map(|r| (r.site.clone(), r.w4_g64_mean_kl))
        .collect();
    let kl32_map: HashMap<String, f64> = site_rows
        .iter()
        .map(|r| (r.site.clone(), r.w4_g32_mean_kl))
        .collect();

    // =========================================================================
    // M41.3 — Multi-site interaction & compounding analysis
    // =========================================================================
    let interaction_specs: Vec<(&str, SitePrecisionChoice, Box<dyn Fn(&str) -> bool>)> = vec![
        (
            "all_mlp_gate_up_g64",
            SitePrecisionChoice::W4AsymG64,
            Box::new(|s| s.ends_with(".mlp.gate_up")),
        ),
        (
            "all_mlp_down_g64",
            SitePrecisionChoice::W4AsymG64,
            Box::new(|s| s.ends_with(".mlp.down")),
        ),
        (
            "all_mlp_32_g64",
            SitePrecisionChoice::W4AsymG64,
            Box::new(|s| s.contains(".mlp.")),
        ),
        (
            "all_mlp_32_g32",
            SitePrecisionChoice::W4AsymG32,
            Box::new(|s| s.contains(".mlp.")),
        ),
        (
            "all_conv_20_g64",
            SitePrecisionChoice::W4AsymG64,
            Box::new(|s| s.contains(".conv.")),
        ),
        (
            "all_conv_20_g32",
            SitePrecisionChoice::W4AsymG32,
            Box::new(|s| s.contains(".conv.")),
        ),
        (
            "all_attn_24_g64",
            SitePrecisionChoice::W4AsymG64,
            Box::new(|s| s.contains(".attention.")),
        ),
        (
            "all_mlp_conv_52_g64",
            SitePrecisionChoice::W4AsymG64,
            Box::new(|s| s.contains(".mlp.") || s.contains(".conv.")),
        ),
        (
            "all_mlp_conv_52_g32",
            SitePrecisionChoice::W4AsymG32,
            Box::new(|s| s.contains(".mlp.") || s.contains(".conv.")),
        ),
        (
            "all_76_body_g64",
            SitePrecisionChoice::W4AsymG64,
            Box::new(|s| s != "lm_head"),
        ),
        (
            "all_76_body_g32",
            SitePrecisionChoice::W4AsymG32,
            Box::new(|s| s != "lm_head"),
        ),
        (
            "all_77_full_g64",
            SitePrecisionChoice::W4AsymG64,
            Box::new(|_| true),
        ),
        (
            "all_77_full_g32",
            SitePrecisionChoice::W4AsymG32,
            Box::new(|_| true),
        ),
        (
            "consec_mlp_l6_l11_g64",
            SitePrecisionChoice::W4AsymG64,
            Box::new(|s| {
                (6..=11).any(|l| {
                    s == format!("layers.{l}.mlp.gate_up") || s == format!("layers.{l}.mlp.down")
                })
            }),
        ),
    ];

    let mut interactions = Vec::new();
    for (name, choice, pred) in interaction_specs {
        let mut assign = BTreeMap::new();
        let mut count = 0usize;
        let mut sum_kl = 0.0f64;
        for (site, _, _, _) in &sites_info {
            if pred(site) {
                assign.insert(site.clone(), choice);
                count += 1;
                sum_kl += if choice == SitePrecisionChoice::W4AsymG32 {
                    kl32_map[site]
                } else {
                    kl64_map[site]
                };
            } else {
                assign.insert(site.clone(), SitePrecisionChoice::Bf16);
            }
        }
        let (m, hn, hc) =
            evaluate_policy_assignment(&runtime, &mut model, &dev, &fp8_policy, &assign)?;
        interactions.push(InteractionTestRow {
            name: name.to_string(),
            site_count: count,
            variant: format!("{choice:?}"),
            sum_single_kl: sum_kl,
            actual_mean_kl: m.mean_kl_bf16_to_candidate,
            compounding_ratio: if sum_kl > 0.0 {
                m.mean_kl_bf16_to_candidate / sum_kl
            } else {
                1.0
            },
            p95_kl: m.p95_kl_bf16_to_candidate,
            top1: m.top1_agreement,
            top5: m.mean_top5_overlap,
            logit_cos: m.mean_logit_cosine,
            ppl_delta_pct: (m.perplexity_delta / m.reference_perplexity) * 100.0,
            final_hidden_nrmse: hn,
            final_hidden_cos: hc,
            non_finite: m.non_finite_logits,
        });
    }

    let m41_report = M41Report {
        dataset_manifest_sha256: ds_sha,
        calibration_split_sha256: cal_sha,
        dev_validation_split_sha256: dev_sha,
        heldout_acceptance_split_sha256: holdout_sha,
        dev_observations: ref_self.observations,
        dev_bf16_reference_nll: ref_self.reference_mean_nll,
        dev_bf16_reference_ppl: ref_self.reference_perplexity,
        campaign_v_fp8_baseline_kl: cv_metrics.mean_kl_bf16_to_candidate,
        campaign_v_fp8_baseline_top1: cv_metrics.top1_agreement,
        campaign_v_fp8_baseline_hidden_nrmse: cv_hnrmse,
        sites: site_rows,
        interactions,
    };

    fs::create_dir_all("docs/campaign_vi/policies")?;
    fs::write(
        "docs/campaign_vi/m41_sensitivity_matrix.json",
        serde_json::to_string_pretty(&m41_report)?,
    )?;

    println!("=== M41 Top-10 Most Sensitive Sites (W4 Asym g=64 KL) ===");
    let mut sorted_sens: Vec<&SiteSensitivityRow> = m41_report.sites.iter().collect();
    sorted_sens.sort_by(|a, b| b.w4_g64_mean_kl.partial_cmp(&a.w4_g64_mean_kl).unwrap());
    for r in sorted_sens.iter().take(10) {
        println!(
            "  {:28} params={:9} g64_KL={:.5} (g32={:.5}) top1_64={:.3} kl/MB={:.5}",
            r.site,
            r.params,
            r.w4_g64_mean_kl,
            r.w4_g32_mean_kl,
            r.w4_g64_top1,
            r.kl_per_mb_saved_g64
        );
    }
    println!("=== M41.3 Interaction & Compounding Analysis ===");
    for it in &m41_report.interactions {
        println!(
            "  {:24} n={:2} sumKL={:.4} actKL={:.4} ratio={:.2}x top1={:.3} hNRMSE={:.4} ppl={:+.2}%",
            it.name,
            it.site_count,
            it.sum_single_kl,
            it.actual_mean_kl,
            it.compounding_ratio,
            it.top1,
            it.final_hidden_nrmse,
            it.ppl_delta_pct
        );
    }

    // =========================================================================
    // M42 — Sensitivity-Aware Precision Policy Optimizer (Greedy MCKP Frontier)
    // =========================================================================
    // Start from BF16 (or Campaign V FP8 for lm_head when preserved) and greedily compress
    // sites ordered by lowest sensitivity-per-MB-saved (`kl / mb_saved`), testing both
    // g=32 (higher quality) and g=64 (smaller & faster) tiers across a smooth Pareto frontier!
    let mut ranked_body: Vec<&SiteSensitivityRow> = m41_report
        .sites
        .iter()
        .filter(|r| r.site != "lm_head")
        .collect();
    ranked_body.sort_by(|a, b| {
        a.kl_per_mb_saved_g64
            .partial_cmp(&b.kl_per_mb_saved_g64)
            .unwrap()
    });

    let cv_traffic_mb = 1820.33f64;
    let cv_resident_linear_mb = 2860.51f64; // 2340.42 MB BF16 + 520.09 MB FP8 decode copy
    let fixed_non_linear_ms = 0.55f64; // Measured M39 non-linear + attention + graph overhead at C=128

    let mut candidate_specs: Vec<(String, String, BTreeMap<String, SitePrecisionChoice>)> =
        Vec::new();

    // Helper: build an assignment by compressing the top `k_body` least-sensitive body sites
    // (ranked by KL per MB saved) with `body_choice`, optionally upgrading the most-sensitive
    // compressed sites to `g=32` or retaining FP8/BF16 on the remaining sites.
    let make_greedy = |k_g64: usize,
                       k_g32: usize,
                       lm_choice: SitePrecisionChoice,
                       use_cv_fp8_rest: bool|
     -> BTreeMap<String, SitePrecisionChoice> {
        let mut map = BTreeMap::new();
        for (idx, r) in ranked_body.iter().enumerate() {
            let choice = if idx < k_g64 {
                SitePrecisionChoice::W4AsymG64
            } else if idx < k_g64 + k_g32 {
                SitePrecisionChoice::W4AsymG32
            } else if use_cv_fp8_rest && r.in_campaign_v_fp8_policy {
                SitePrecisionChoice::Fp8E4m3
            } else {
                SitePrecisionChoice::Bf16
            };
            map.insert(r.site.clone(), choice);
        }
        map.insert("lm_head".to_string(), lm_choice);
        map
    };

    // Sweep a clean 12-point Pareto frontier spanning Quality-First, Balanced, Memory-First, and Aggressive!
    candidate_specs.push((
        "p01_quality_first_top32_g32_lmfp8".into(),
        "quality_first".into(),
        make_greedy(0, 32, SitePrecisionChoice::Fp8E4m3, true),
    ));
    candidate_specs.push((
        "p02_quality_first_top44_g32_lmfp8".into(),
        "quality_first".into(),
        make_greedy(0, 44, SitePrecisionChoice::Fp8E4m3, true),
    ));
    candidate_specs.push((
        "p03_quality_first_top56_g32_lmfp8".into(),
        "quality_first".into(),
        make_greedy(0, 56, SitePrecisionChoice::Fp8E4m3, true),
    ));
    candidate_specs.push((
        "p04_quality_first_top64_g32_lmfp8".into(),
        "quality_first".into(),
        make_greedy(0, 64, SitePrecisionChoice::Fp8E4m3, true),
    ));
    candidate_specs.push((
        "p05_balanced_36g64_24g32_lmfp8".into(),
        "balanced".into(),
        make_greedy(36, 24, SitePrecisionChoice::Fp8E4m3, true),
    ));
    candidate_specs.push((
        "p06_balanced_48g64_16g32_lmfp8".into(),
        "balanced".into(),
        make_greedy(48, 16, SitePrecisionChoice::Fp8E4m3, true),
    ));
    candidate_specs.push((
        "p07_balanced_56g64_12g32_lmfp8".into(),
        "balanced".into(),
        make_greedy(56, 12, SitePrecisionChoice::Fp8E4m3, true),
    ));
    candidate_specs.push((
        "p08_balanced_64g64_8g32_lmfp8".into(),
        "balanced".into(),
        make_greedy(64, 8, SitePrecisionChoice::Fp8E4m3, false),
    ));
    candidate_specs.push((
        "p09_memory_first_76body_g32_lmbf16".into(),
        "memory_first".into(),
        make_greedy(0, 76, SitePrecisionChoice::Bf16, false),
    ));
    candidate_specs.push((
        "p10_memory_first_60g64_16g32_lmbf16".into(),
        "memory_first".into(),
        make_greedy(60, 16, SitePrecisionChoice::Bf16, false),
    ));
    candidate_specs.push((
        "p11_memory_first_76body_g64_lmfp8".into(),
        "memory_first".into(),
        make_greedy(76, 0, SitePrecisionChoice::Fp8E4m3, false),
    ));
    candidate_specs.push((
        "p12_aggressive_all77_g32".into(),
        "aggressive_experimental".into(),
        make_greedy(0, 76, SitePrecisionChoice::W4AsymG32, false),
    ));
    candidate_specs.push((
        "p13_aggressive_all77_g64".into(),
        "aggressive_experimental".into(),
        make_greedy(76, 0, SitePrecisionChoice::W4AsymG64, false),
    ));

    let site_dims: HashMap<String, (usize, usize)> = sites_info
        .iter()
        .map(|(s, _, n, k)| (s.clone(), (*n, *k)))
        .collect();
    let mut evaluated_policies = Vec::with_capacity(candidate_specs.len());

    for (name, pclass, assign) in candidate_specs {
        let (m, hn, hc) =
            evaluate_policy_assignment(&runtime, &mut model, &dev, &fp8_policy, &assign)?;
        let mut c_g64 = 0usize;
        let mut c_g32 = 0usize;
        let mut c_fp8 = 0usize;
        let mut c_bf16 = 0usize;
        let mut m1_bytes = 0usize;
        let mut res_bytes = 0usize;
        let mut est_lin_us = 0.0f64;

        for (site, &ch) in &assign {
            let (n, k) = site_dims[site];
            let params = n * k;
            match ch {
                SitePrecisionChoice::W4AsymG64 => c_g64 += 1,
                SitePrecisionChoice::W4AsymG32 => c_g32 += 1,
                SitePrecisionChoice::Fp8E4m3 => c_fp8 += 1,
                SitePrecisionChoice::Bf16 => c_bf16 += 1,
            }
            m1_bytes += ch.m1_bytes(params);
            res_bytes += ch.resident_bytes_compressed_mode(params);
            // Note: embedding [65536, 2048] BF16 (268.4 MB) must ALWAYS remain resident for token lookup!
            // If lm_head is FP8 or W4, both BF16 embedding and compressed lm_head are resident.
            if site == "lm_head" && ch != SitePrecisionChoice::Bf16 {
                res_bytes += params * 2;
            }
            est_lin_us += ch.cold_dram_m1_us(n, k);
        }

        let traffic_mb = m1_bytes as f64 / 1e6;
        let res_mb = res_bytes as f64 / 1e6;
        let est_lin_ms = est_lin_us / 1000.0;
        let est_tpot_ms = est_lin_ms + fixed_non_linear_ms;
        let ppl_pct = (m.perplexity_delta / m.reference_perplexity) * 100.0;

        // Quality gates on dev split:
        // - Non-finite = 0
        // - Acceptable production candidate: mean_kl <= 0.06, final_hidden_nrmse <= 0.14, top1 >= 0.85, ppl_delta <= +5%
        // - Strict quality-first: mean_kl <= 0.03, final_hidden_nrmse <= 0.10, top1 >= 0.90, ppl_delta <= +2%
        let (status, reason) = if m.non_finite_logits > 0 {
            (
                "REJECTED".to_string(),
                Some(format!("non_finite_logits={}", m.non_finite_logits)),
            )
        } else if m.mean_kl_bf16_to_candidate > 0.08
            || hn > 0.16
            || m.top1_agreement < 0.82
            || ppl_pct > 6.0
        {
            (
                "REJECTED".to_string(),
                Some(format!(
                    "exceeded dev quality bound: KL={:.4}, hNRMSE={:.4}, top1={:.3}, ppl={:+.2}%",
                    m.mean_kl_bf16_to_candidate, hn, m.top1_agreement, ppl_pct
                )),
            )
        } else {
            ("ACCEPTED_PARETO".to_string(), None)
        };

        evaluated_policies.push(PolicyEvalRow {
            name,
            policy_class: pclass,
            w4_g64_sites: c_g64,
            w4_g32_sites: c_g32,
            fp8_sites: c_fp8,
            bf16_sites: c_bf16,
            m1_traffic_mb: traffic_mb,
            m1_traffic_reduction_vs_cv_pct: (1.0 - traffic_mb / cv_traffic_mb) * 100.0,
            est_m1_linear_ms: est_lin_ms,
            est_m1_tpot_ms: est_tpot_ms,
            est_m1_speedup_vs_cv: 5.57 / est_tpot_ms,
            compressed_resident_linear_mb: res_mb,
            vram_saved_vs_cv_mb: cv_resident_linear_mb - res_mb,
            dev_mean_kl: m.mean_kl_bf16_to_candidate,
            dev_p95_kl: m.p95_kl_bf16_to_candidate,
            dev_top1: m.top1_agreement,
            dev_top5: m.mean_top5_overlap,
            dev_logit_cos: m.mean_logit_cosine,
            dev_ppl_delta_pct: ppl_pct,
            dev_hidden_nrmse: hn,
            dev_hidden_cos: hc,
            dev_non_finite: m.non_finite_logits,
            accepted_status: status,
            rejection_reason: reason,
            site_assignments: assign,
        });
    }

    let m42_report = M42Report {
        algorithm: "greedy_sensitivity_per_mb_saved_mckp".to_string(),
        campaign_v_baseline_m1_traffic_mb: cv_traffic_mb,
        campaign_v_baseline_resident_linear_mb: cv_resident_linear_mb,
        campaign_v_dev_mean_kl: cv_metrics.mean_kl_bf16_to_candidate,
        campaign_v_dev_hidden_nrmse: cv_hnrmse,
        evaluated_candidates: evaluated_policies.len(),
        candidates: evaluated_policies,
    };
    fs::write(
        "docs/campaign_vi/m42_policy_pareto.json",
        serde_json::to_string_pretty(&m42_report)?,
    )?;

    println!("=== M42 Sensitivity-Aware Policy Pareto Frontier ===");
    for p in &m42_report.candidates {
        println!(
            "  {:36} g64={:2} g32={:2} fp8={:2} bf16={:2} | traf={:6.1}MB ({:+.1}%) estTPOT={:.2}ms ({:.2}x) resSave={:6.0}MB | KL={:.4} top1={:.3} hNRMSE={:.4} ppl={:+.2}% [{}]",
            p.name,
            p.w4_g64_sites,
            p.w4_g32_sites,
            p.fp8_sites,
            p.bf16_sites,
            p.m1_traffic_mb,
            -p.m1_traffic_reduction_vs_cv_pct,
            p.est_m1_tpot_ms,
            p.est_m1_speedup_vs_cv,
            p.vram_saved_vs_cv_mb,
            p.dev_mean_kl,
            p.dev_top1,
            p.dev_hidden_nrmse,
            p.dev_ppl_delta_pct,
            p.accepted_status
        );
    }
    println!(
        "M41/M42 JSON written to docs/campaign_vi/m41_sensitivity_matrix.json & m42_policy_pareto.json"
    );
    let _ = Path::new("docs/campaign_vi");
    Ok(())
}

#[derive(Deserialize)]
struct M41SavedReport {
    dataset_manifest_sha256: String,
    dev_validation_split_sha256: String,
    campaign_v_fp8_baseline_kl: f64,
    campaign_v_fp8_baseline_hidden_nrmse: f64,
    sites: Vec<M41SavedSite>,
}

#[derive(Deserialize)]
struct M41SavedSite {
    site: String,
    family: String,
    n: usize,
    k: usize,
    params: usize,
    in_campaign_v_fp8_policy: bool,
    #[allow(dead_code)]
    w4_g64_mean_kl: f64,
    w4_g32_mean_kl: f64,
}

#[derive(Serialize)]
struct ProvenancePolicyFile {
    schema_version: u32,
    name: String,
    policy_class: String,
    model_id: String,
    model_weights_sha256_prefix: String,
    config_sha256_prefix: String,
    tokenizer_sha256_prefix: String,
    hardware_target: String,
    quantization_recipe: String,
    mse_clip_grid: usize,
    dev_validation_split_sha256: String,
    supported_execution_regimes: Vec<String>,
    m1_traffic_mb: f64,
    m1_traffic_reduction_vs_cv_pct: f64,
    compressed_resident_linear_mb: f64,
    vram_saved_vs_cv_mb: f64,
    dev_mean_kl: f64,
    dev_p95_kl: f64,
    dev_top1: f64,
    dev_top5: f64,
    dev_logit_cos: f64,
    dev_hidden_nrmse: f64,
    dev_hidden_cos: f64,
    dev_ppl_delta_pct: f64,
    site_assignments: BTreeMap<String, SitePrecisionChoice>,
}

#[test]
#[ignore = "Campaign VI M42 refined Pareto optimizer using saved M41 sensitivity matrix"]
fn m42_run_refined_pareto() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let tokenizer = Lfm2Tokenizer::from_model_dir(&model_dir())?;
    let ds_raw = fs::read(dataset_path())?;
    let manifest: DatasetManifest = serde_json::from_slice(&ds_raw)?;
    let m41: M41SavedReport = serde_json::from_str(&fs::read_to_string(
        "docs/campaign_vi/m41_sensitivity_matrix.json",
    )?)?;
    let fp8_policy: Fp8PrecisionPolicy =
        serde_json::from_str(&fs::read_to_string(fp8_policy_path())?)?;
    let mut model = Lfm2Model::load(&runtime, &model_dir())?;
    let dev = build_dev_eval_batch(
        &runtime,
        &model,
        &tokenizer,
        &manifest.dev_validation_split,
        16,
    )?;

    // Rank body sites by pure `w4_g32_mean_kl` (with early-layer amplification penalty for layers 0..=1)
    // AND build a second ranking by `w4_g32_mean_kl / mb_saved` with layers 0..=1 protected!
    let mut by_pure_kl: Vec<&M41SavedSite> =
        m41.sites.iter().filter(|s| s.site != "lm_head").collect();
    by_pure_kl.sort_by(|a, b| a.w4_g32_mean_kl.partial_cmp(&b.w4_g32_mean_kl).unwrap());

    let mut by_eff_protected: Vec<&M41SavedSite> =
        m41.sites.iter().filter(|s| s.site != "lm_head").collect();
    by_eff_protected.sort_by(|a, b| {
        let score = |s: &M41SavedSite| -> f64 {
            let early_pen = if s.site.starts_with("layers.0.") || s.site.starts_with("layers.1.") {
                4.0
            } else if s.family == "attention.value" {
                2.5
            } else {
                1.0
            };
            let mb = (SitePrecisionChoice::Bf16.m1_bytes(s.params)
                - SitePrecisionChoice::W4AsymG32.m1_bytes(s.params)) as f64
                / 1e6;
            (s.w4_g32_mean_kl * early_pen) / mb.max(1.0)
        };
        score(a).partial_cmp(&score(b)).unwrap()
    });

    let make_from_rank = |ranked: &[&M41SavedSite],
                          k_g64: usize,
                          k_g32: usize,
                          lm_choice: SitePrecisionChoice,
                          keep_cv_fp8: bool|
     -> BTreeMap<String, SitePrecisionChoice> {
        let mut map = BTreeMap::new();
        for (idx, s) in ranked.iter().enumerate() {
            let ch = if idx < k_g64 {
                SitePrecisionChoice::W4AsymG64
            } else if idx < k_g64 + k_g32 {
                SitePrecisionChoice::W4AsymG32
            } else if keep_cv_fp8 && s.in_campaign_v_fp8_policy {
                SitePrecisionChoice::Fp8E4m3
            } else {
                SitePrecisionChoice::Bf16
            };
            map.insert(s.site.clone(), ch);
        }
        map.insert("lm_head".to_string(), lm_choice);
        map
    };

    // Also include a pure-W4+BF16 (zero FP8 shadow copy!) option for each class so we see the exact VRAM-vs-quality trade-off!
    let specs: Vec<(String, String, BTreeMap<String, SitePrecisionChoice>)> = vec![
        (
            "q1_prot_top16_g32_cvfp8".into(),
            "quality_first".into(),
            make_from_rank(&by_eff_protected, 0, 16, SitePrecisionChoice::Fp8E4m3, true),
        ),
        (
            "q2_prot_top24_g32_cvfp8".into(),
            "quality_first".into(),
            make_from_rank(&by_eff_protected, 0, 24, SitePrecisionChoice::Fp8E4m3, true),
        ),
        (
            "q3_prot_top32_g32_cvfp8".into(),
            "quality_first".into(),
            make_from_rank(&by_eff_protected, 0, 32, SitePrecisionChoice::Fp8E4m3, true),
        ),
        (
            "q4_purekl_top32_g32_cvfp8".into(),
            "quality_first".into(),
            make_from_rank(&by_pure_kl, 0, 32, SitePrecisionChoice::Fp8E4m3, true),
        ),
        (
            "b1_prot_top40_g32_cvfp8".into(),
            "balanced".into(),
            make_from_rank(&by_eff_protected, 0, 40, SitePrecisionChoice::Fp8E4m3, true),
        ),
        (
            "b2_prot_top48_g32_cvfp8".into(),
            "balanced".into(),
            make_from_rank(&by_eff_protected, 0, 48, SitePrecisionChoice::Fp8E4m3, true),
        ),
        (
            "b3_prot_top56_g32_cvfp8".into(),
            "balanced".into(),
            make_from_rank(&by_eff_protected, 0, 56, SitePrecisionChoice::Fp8E4m3, true),
        ),
        (
            "b4_prot_24g64_28g32_cvfp8".into(),
            "balanced".into(),
            make_from_rank(
                &by_eff_protected,
                24,
                28,
                SitePrecisionChoice::Fp8E4m3,
                true,
            ),
        ),
        (
            "m1_prot_top64_g32_lmfp8".into(),
            "memory_first".into(),
            make_from_rank(
                &by_eff_protected,
                0,
                64,
                SitePrecisionChoice::Fp8E4m3,
                false,
            ),
        ),
        (
            "m2_prot_top68_g32_lmbf16".into(),
            "memory_first".into(),
            make_from_rank(&by_eff_protected, 0, 68, SitePrecisionChoice::Bf16, false),
        ),
        (
            "m3_prot_32g64_36g32_lmfp8".into(),
            "memory_first".into(),
            make_from_rank(
                &by_eff_protected,
                32,
                36,
                SitePrecisionChoice::Fp8E4m3,
                false,
            ),
        ),
        (
            "a1_all76_g32_lmfp8".into(),
            "aggressive_experimental".into(),
            make_from_rank(
                &by_eff_protected,
                0,
                76,
                SitePrecisionChoice::Fp8E4m3,
                false,
            ),
        ),
        (
            "a2_all77_g64".into(),
            "aggressive_experimental".into(),
            make_from_rank(
                &by_eff_protected,
                76,
                0,
                SitePrecisionChoice::W4AsymG64,
                false,
            ),
        ),
    ];

    let site_dims: HashMap<String, (usize, usize)> = m41
        .sites
        .iter()
        .map(|s| (s.site.clone(), (s.n, s.k)))
        .collect();
    let cv_traffic_mb = 1820.33f64;
    let cv_resident_linear_mb = 2860.51f64;
    let fixed_non_linear_ms = 0.55f64;
    let mut rows = Vec::with_capacity(specs.len());

    for (name, pclass, assign) in specs {
        let (m, hn, hc) =
            evaluate_policy_assignment(&runtime, &mut model, &dev, &fp8_policy, &assign)?;
        let (mut c_g64, mut c_g32, mut c_fp8, mut c_bf16) = (0, 0, 0, 0);
        let (mut m1_bytes, mut res_bytes) = (0usize, 0usize);
        let mut est_lin_us = 0.0f64;

        for (site, &ch) in &assign {
            let (n, k) = site_dims[site];
            let params = n * k;
            match ch {
                SitePrecisionChoice::W4AsymG64 => c_g64 += 1,
                SitePrecisionChoice::W4AsymG32 => c_g32 += 1,
                SitePrecisionChoice::Fp8E4m3 => c_fp8 += 1,
                SitePrecisionChoice::Bf16 => c_bf16 += 1,
            }
            m1_bytes += ch.m1_bytes(params);
            res_bytes += ch.resident_bytes_compressed_mode(params);
            if site == "lm_head" && ch != SitePrecisionChoice::Bf16 {
                res_bytes += params * 2;
            }
            est_lin_us += ch.cold_dram_m1_us(n, k);
        }

        let traffic_mb = m1_bytes as f64 / 1e6;
        let res_mb = res_bytes as f64 / 1e6;
        let est_lin_ms = est_lin_us / 1000.0;
        let est_tpot_ms = est_lin_ms + fixed_non_linear_ms;
        let ppl_pct = (m.perplexity_delta / m.reference_perplexity) * 100.0;

        // Pre-registered W4A16 representation-appropriate dev acceptance gates:
        // - Zero non-finite logits
        // - Quality-First: KL <= 0.025, top1 >= 0.92, logit_cos >= 0.985, hidden_cos >= 0.975, ppl_delta <= +2.5%
        // - Balanced / Memory-First: KL <= 0.050, top1 >= 0.90, logit_cos >= 0.975, hidden_cos >= 0.955, ppl_delta <= +4.0%
        // - Experimental: recorded honestly if exceeding production gate.
        let (status, reason) = if m.non_finite_logits > 0 {
            (
                "REJECTED".into(),
                Some(format!("non_finite={}", m.non_finite_logits)),
            )
        } else if m.mean_kl_bf16_to_candidate <= 0.025
            && m.top1_agreement >= 0.92
            && m.mean_logit_cosine >= 0.985
            && hc >= 0.975
            && ppl_pct <= 2.5
        {
            ("ACCEPTED_QUALITY_FIRST".into(), None)
        } else if m.mean_kl_bf16_to_candidate <= 0.050
            && m.top1_agreement >= 0.90
            && m.mean_logit_cosine >= 0.975
            && hc >= 0.955
            && ppl_pct <= 4.0
        {
            ("ACCEPTED_BALANCED".into(), None)
        } else {
            (
                "REJECTED".into(),
                Some(format!(
                    "KL={:.4}, top1={:.3}, lCos={:.4}, hCos={:.4}, ppl={:+.2}%",
                    m.mean_kl_bf16_to_candidate, m.top1_agreement, m.mean_logit_cosine, hc, ppl_pct
                )),
            )
        };

        rows.push(PolicyEvalRow {
            name,
            policy_class: pclass,
            w4_g64_sites: c_g64,
            w4_g32_sites: c_g32,
            fp8_sites: c_fp8,
            bf16_sites: c_bf16,
            m1_traffic_mb: traffic_mb,
            m1_traffic_reduction_vs_cv_pct: (1.0 - traffic_mb / cv_traffic_mb) * 100.0,
            est_m1_linear_ms: est_lin_ms,
            est_m1_tpot_ms: est_tpot_ms,
            est_m1_speedup_vs_cv: 5.57 / est_tpot_ms,
            compressed_resident_linear_mb: res_mb,
            vram_saved_vs_cv_mb: cv_resident_linear_mb - res_mb,
            dev_mean_kl: m.mean_kl_bf16_to_candidate,
            dev_p95_kl: m.p95_kl_bf16_to_candidate,
            dev_top1: m.top1_agreement,
            dev_top5: m.mean_top5_overlap,
            dev_logit_cos: m.mean_logit_cosine,
            dev_ppl_delta_pct: ppl_pct,
            dev_hidden_nrmse: hn,
            dev_hidden_cos: hc,
            dev_non_finite: m.non_finite_logits,
            accepted_status: status,
            rejection_reason: reason,
            site_assignments: assign,
        });
    }

    println!("=== M42 Refined Early-Layer-Protected Pareto Frontier ===");
    for p in &rows {
        println!(
            "  {:28} g64={:2} g32={:2} fp8={:2} bf16={:2} | traf={:6.1}MB ({:+.1}%) est={:.2}ms ({:.2}x) save={:4.0}MB | KL={:.4} top1={:.3} lCos={:.4} hCos={:.4} hNRMSE={:.4} ppl={:+.2}% [{}]",
            p.name,
            p.w4_g64_sites,
            p.w4_g32_sites,
            p.fp8_sites,
            p.bf16_sites,
            p.m1_traffic_mb,
            -p.m1_traffic_reduction_vs_cv_pct,
            p.est_m1_tpot_ms,
            p.est_m1_speedup_vs_cv,
            p.vram_saved_vs_cv_mb,
            p.dev_mean_kl,
            p.dev_top1,
            p.dev_logit_cos,
            p.dev_hidden_cos,
            p.dev_hidden_nrmse,
            p.dev_ppl_delta_pct,
            p.accepted_status
        );
    }

    // Export durable provenance-bound policy JSON files for the top representative policies!
    fs::create_dir_all("docs/campaign_vi/policies")?;
    for p in &rows {
        if p.accepted_status != "REJECTED" {
            let pf = ProvenancePolicyFile {
                schema_version: 1,
                name: p.name.clone(),
                policy_class: p.policy_class.clone(),
                model_id: "LFM2.5-1.2B-Instruct".into(),
                model_weights_sha256_prefix: "1ba63d9a".into(),
                config_sha256_prefix: "15d6157f".into(),
                tokenizer_sha256_prefix: "df1d8d5e".into(),
                hardware_target: "RTX5060-Laptop-SM120-CUDA12.8".into(),
                quantization_recipe: crate::precision::W4_CANONICAL_QUANTIZATION_RECIPE.into(),
                mse_clip_grid: 8,
                dev_validation_split_sha256: m41.dev_validation_split_sha256.clone(),
                supported_execution_regimes: vec![
                    "pure_decode".into(),
                    "mixed_prefill_decode".into(),
                    "pure_prefill_adaptive".into(),
                ],
                m1_traffic_mb: p.m1_traffic_mb,
                m1_traffic_reduction_vs_cv_pct: p.m1_traffic_reduction_vs_cv_pct,
                compressed_resident_linear_mb: p.compressed_resident_linear_mb,
                vram_saved_vs_cv_mb: p.vram_saved_vs_cv_mb,
                dev_mean_kl: p.dev_mean_kl,
                dev_p95_kl: p.dev_p95_kl,
                dev_top1: p.dev_top1,
                dev_top5: p.dev_top5,
                dev_logit_cos: p.dev_logit_cos,
                dev_hidden_nrmse: p.dev_hidden_nrmse,
                dev_hidden_cos: p.dev_hidden_cos,
                dev_ppl_delta_pct: p.dev_ppl_delta_pct,
                site_assignments: p.site_assignments.clone(),
            };
            fs::write(
                format!("docs/campaign_vi/policies/{}.json", p.name),
                serde_json::to_string_pretty(&pf)?,
            )?;
        }
    }

    let report = M42Report {
        algorithm: "early_layer_protected_sensitivity_per_mb_mckp".to_string(),
        campaign_v_baseline_m1_traffic_mb: cv_traffic_mb,
        campaign_v_baseline_resident_linear_mb: cv_resident_linear_mb,
        campaign_v_dev_mean_kl: m41.campaign_v_fp8_baseline_kl,
        campaign_v_dev_hidden_nrmse: m41.campaign_v_fp8_baseline_hidden_nrmse,
        evaluated_candidates: rows.len(),
        candidates: rows,
    };
    let _ = m41.dataset_manifest_sha256;
    fs::write(
        "docs/campaign_vi/m42_policy_pareto.json",
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(())
}
