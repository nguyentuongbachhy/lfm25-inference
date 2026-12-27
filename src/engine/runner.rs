use std::{
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context as _, Result, ensure};
use serde::Serialize;

use crate::{
    cache::{KvPageSize, KvPrecision},
    cuda::CudaRuntime,
    generation::{NgramDrafter, Sampler, SamplingConfig},
    model::{
        DecodeProfileMode, DecodeProfileReport, Fp8PrecisionPolicy, Lfm2Model,
        ModelProfileRecorder, ProfileRegion,
    },
    ops,
    tokenizer::Lfm2Tokenizer,
};

#[derive(Debug, Clone, Copy)]
pub struct GenerationOptions {
    pub max_new_tokens: usize,
    pub sampling: SamplingConfig,
    pub speculative_draft: usize,
}

impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 64,
            sampling: SamplingConfig::default(),
            speculative_draft: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EngineConfig {
    pub kv_page_size: KvPageSize,
    pub kv_precision: KvPrecision,
    pub decode_profile: DecodeProfileMode,
    pub decode_profile_warmup_steps: usize,
    pub decode_profile_steps: usize,
    pub fused_rms_fp8: bool,
    pub fused_swiglu_fp8: bool,
    pub metadata_scratch: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            kv_page_size: KvPageSize::P16,
            kv_precision: KvPrecision::Bf16,
            decode_profile: DecodeProfileMode::Off,
            decode_profile_warmup_steps: 4,
            decode_profile_steps: 128,
            fused_rms_fp8: false,
            fused_swiglu_fp8: false,
            metadata_scratch: false,
        }
    }
}

#[derive(Debug)]
pub struct GenerationResult {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: &'static str,
    pub metrics: GenerationMetrics,
    pub profile: Option<DecodeProfileReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerationMetrics {
    pub tokenization_ms: f64,
    pub queue_delay_ms: f64,
    pub scheduler_cpu_ms: f64,
    pub cache_allocation_cpu_ms: f64,
    pub cache_initialization_gpu_ms: f64,
    pub prefill_gpu_ms: f64,
    pub prefill_submit_cpu_ms: f64,
    pub prefill_d2h_ms: f64,
    pub first_token_gpu_wait_and_sampling_ms: f64,
    pub ttft_ms: f64,
    pub decode_gpu_ms: f64,
    pub decode_submit_cpu_ms: f64,
    pub decode_d2h_ms: f64,
    pub decode_total_ms: f64,
    pub tpot_mean_ms: Option<f64>,
    pub tpot_p50_ms: Option<f64>,
    pub tpot_p95_ms: Option<f64>,
    pub decode_tokens_per_second: Option<f64>,
    pub gpu_wait_and_sampling_total_ms: f64,
    pub bf16_pool_hits: u64,
    pub bf16_pool_misses: u64,
    pub fp8_pool_hits: u64,
    pub fp8_pool_misses: u64,
    pub decode_bf16_pool_hits: u64,
    pub decode_bf16_pool_misses: u64,
    pub decode_fp8_pool_hits: u64,
    pub decode_fp8_pool_misses: u64,
    pub bf16_pool_available_elements: usize,
    pub bf16_pool_dropped_elements: u64,
    pub fp8_pool_available_elements: usize,
    pub fp8_pool_dropped_elements: u64,
    pub bf16_pool_internal_fragment_elements: u64,
    pub fp8_pool_internal_fragment_elements: u64,
    pub detokenization_ms: f64,
    pub total_ms: f64,
    pub speculative_draft_tokens: usize,
    pub speculative_accepted_tokens: usize,
}

pub struct Engine {
    pub(super) runtime: CudaRuntime,
    pub(super) model: Lfm2Model,
    pub(super) tokenizer: Lfm2Tokenizer,
    pub(super) config: EngineConfig,
    pub(super) model_dir: PathBuf,
    pub(super) prefill_precision: crate::precision::PrefillPrecisionMode,
}

impl Engine {
    pub(crate) fn page_size(&self) -> usize {
        self.config.kv_page_size.value()
    }

    pub fn load(model_dir: &Path, device: usize, config: EngineConfig) -> Result<Self> {
        let runtime = CudaRuntime::new(device)?;
        let tokenizer = Lfm2Tokenizer::from_model_dir(model_dir)?;
        let mut model = Lfm2Model::load(&runtime, model_dir)?;
        model.set_fused_rms_fp8_enabled(config.fused_rms_fp8);
        model.set_fused_swiglu_fp8_enabled(config.fused_swiglu_fp8);
        model.set_metadata_scratch_enabled(config.metadata_scratch);
        Ok(Self {
            runtime,
            model,
            tokenizer,
            config,
            model_dir: model_dir.to_path_buf(),
            prefill_precision: crate::precision::PrefillPrecisionMode::Bf16,
        })
    }

    pub fn install_fp8_policy(&mut self, policy_path: &Path) -> Result<usize> {
        let policy = load_fp8_policy(policy_path)?;
        let enabled = self.model.install_fp8_policy(&self.runtime, &policy)?;
        ensure!(enabled > 0, "FP8 policy enables no runtime sites");
        Ok(enabled)
    }

    pub fn install_default_fp8_policy(&mut self, policy_path: &Path) -> Result<usize> {
        let policy = load_fp8_policy(policy_path)?;
        let enabled =
            self.model
                .install_fp8_policy_with_provenance_gate(&self.runtime, &policy, true)?;
        ensure!(enabled > 0, "FP8 policy enables no runtime sites");
        Ok(enabled)
    }

    /// Configures an opt-in M33-validated prefill precision mode (`bf16` default).
    pub fn install_prefill_precision(
        &mut self,
        mode: crate::precision::PrefillPrecisionMode,
    ) -> Result<usize> {
        use crate::precision::PrefillPrecisionMode;
        if self.model.uses_compressed_w4_residency() {
            ensure!(
                mode == PrefillPrecisionMode::Bf16,
                "compressed W4 needs BF16 activation prefill"
            );
            return Ok(0);
        }
        let enabled = match mode {
            PrefillPrecisionMode::Bf16 => {
                self.model.clear_prefill_precision();
                0
            }
            PrefillPrecisionMode::Fp8Frontier => self
                .model
                .enable_prefill_fp8_frontier_from_decode(32, true)?,
            PrefillPrecisionMode::Mxfp8Mlp => {
                self.model
                    .install_prefill_mxfp8(&self.runtime, 32, true, |site| site.contains(".mlp."))?
            }
            PrefillPrecisionMode::Mxfp8All => {
                self.model
                    .install_prefill_mxfp8(&self.runtime, 32, true, |_| true)?
            }
        };
        self.prefill_precision = mode;
        Ok(enabled)
    }

    pub fn prefill_precision_mode(&self) -> crate::precision::PrefillPrecisionMode {
        self.prefill_precision
    }

    pub fn install_w4_policy(
        &mut self,
        w4_policy_path: &Path,
        fp8_policy_path: Option<&Path>,
        residency_mode: crate::precision::W4ResidencyMode,
        require_fp8_v2_provenance: bool,
    ) -> Result<crate::model::W4InstallSummary> {
        self.install_w4_policy_with_artifact(
            w4_policy_path,
            fp8_policy_path,
            residency_mode,
            require_fp8_v2_provenance,
            None,
        )
    }

    pub fn install_w4_policy_with_artifact(
        &mut self,
        w4_policy_path: &Path,
        fp8_policy_path: Option<&Path>,
        residency_mode: crate::precision::W4ResidencyMode,
        require_fp8_v2_provenance: bool,
        w4_weights_override: Option<&Path>,
    ) -> Result<crate::model::W4InstallSummary> {
        ensure!(
            residency_mode != crate::precision::W4ResidencyMode::CompressedDeployment
                || self.prefill_precision == crate::precision::PrefillPrecisionMode::Bf16,
            "compressed W4 needs BF16 activation prefill"
        );
        let raw = std::fs::read_to_string(w4_policy_path).with_context(|| {
            format!(
                "failed to read W4 compression policy {}",
                w4_policy_path.display()
            )
        })?;
        let w4_policy: crate::precision::W4CompressionPolicy = serde_json::from_str(&raw)
            .with_context(|| {
                format!(
                    "failed to parse W4 compression policy {}",
                    w4_policy_path.display()
                )
            })?;
        let fp8_policy = if w4_policy.count_fp8_sites() > 0 {
            match fp8_policy_path {
                Some(path) => Some(load_fp8_policy(path)?),
                None => None,
            }
        } else {
            // If user explicitly passed a non-auto --fp8-policy path that does not exist, fail fast!
            if !require_fp8_v2_provenance && let Some(path) = fp8_policy_path {
                let _ = load_fp8_policy(path)?;
            }
            None
        };
        let summary = self.model.install_w4_policy_with_artifact(
            &self.runtime,
            &w4_policy,
            fp8_policy.as_ref(),
            residency_mode,
            require_fp8_v2_provenance,
            w4_weights_override,
        )?;
        Ok(summary)
    }

    pub fn calibrate_w4_gptq(
        &mut self,
        w4_policy_path: &Path,
        corpus_json_path: &Path,
        output_path: &Path,
        damp_percent: f32,
        clip_steps: usize,
    ) -> Result<crate::model::GptqCalibrationSummary> {
        #[derive(serde::Deserialize)]
        struct CalEntry {
            id: String,
            domain: String,
            text: String,
        }
        #[derive(serde::Deserialize)]
        struct CalCorpus {
            corpus_sha256: String,
            #[serde(default = "default_cal_tokens")]
            target_tokens_per_seq: usize,
            sequences: Vec<CalEntry>,
        }
        const fn default_cal_tokens() -> usize {
            512
        }
        let policy_raw = std::fs::read_to_string(w4_policy_path).with_context(|| {
            format!(
                "failed to read W4 policy for calibration {}",
                w4_policy_path.display()
            )
        })?;
        let w4_policy: crate::precision::W4CompressionPolicy = serde_json::from_str(&policy_raw)
            .with_context(|| {
                format!(
                    "failed to parse W4 policy for calibration {}",
                    w4_policy_path.display()
                )
            })?;
        let corpus_raw = std::fs::read_to_string(corpus_json_path).with_context(|| {
            format!(
                "failed to read W4 calibration corpus {}",
                corpus_json_path.display()
            )
        })?;
        let corpus: CalCorpus = serde_json::from_str(&corpus_raw)
            .context("failed to parse W4 calibration corpus JSON")?;
        let bos = self.model.config().bos_token_id;
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for e in &corpus.sequences {
            hash.update(format!("{}:{}:{}\n", e.id, e.domain, e.text));
        }
        ensure!(
            format!("{:x}", hash.finalize()) == corpus.corpus_sha256,
            "calibration content digest mismatch"
        );
        let mut tokenized = Vec::with_capacity(corpus.sequences.len());
        for entry in &corpus.sequences {
            let mut ids = vec![bos];
            ids.extend(self.tokenizer.encode_text(&entry.text)?);
            if ids.len() > corpus.target_tokens_per_seq {
                ids.truncate(corpus.target_tokens_per_seq);
            }
            if ids.len() >= 32 {
                tokenized.push(ids);
            }
        }
        let cfg = crate::model::GptqCalibrationConfig {
            damp_percent,
            clip_steps,
            calibration_corpus_sha256: corpus.corpus_sha256,
        };
        self.model
            .calibrate_w4_gptq(&self.runtime, &w4_policy, &tokenized, &cfg, output_path)
    }

    pub fn generate(&self, prompt: &str, options: GenerationOptions) -> Result<GenerationResult> {
        self.generate_impl(prompt, options, false)
    }

    pub(super) fn generate_fixed_steps(
        &self,
        prompt: &str,
        options: GenerationOptions,
    ) -> Result<GenerationResult> {
        self.generate_impl(prompt, options, true)
    }

    fn generate_impl(
        &self,
        prompt: &str,
        options: GenerationOptions,
        ignore_eos: bool,
    ) -> Result<GenerationResult> {
        let request_started = Instant::now();
        let pool_stats_started = self.runtime.bf16_pool_stats();
        let fp8_pool_stats_started = self.runtime.fp8_pool_stats();
        ensure!(
            options.max_new_tokens > 0,
            "max_new_tokens must be positive"
        );
        let mut sampler = Sampler::new(options.sampling)?;
        let mut decode_profile = ModelProfileRecorder::new(
            self.config.decode_profile,
            self.config.decode_profile_warmup_steps,
            self.config.decode_profile_steps,
        )?;

        let tokenization_started = Instant::now();
        let prompt_ids = self.tokenizer.encode_user_prompt(prompt)?;
        let tokenization_ms = elapsed_ms(tokenization_started);
        ensure!(!prompt_ids.is_empty(), "tokenized prompt is empty");
        let capacity = prompt_ids
            .len()
            .checked_add(options.max_new_tokens)
            .ok_or_else(|| anyhow::anyhow!("requested sequence length overflow"))?;
        ensure!(
            capacity <= self.model.config().max_position_embeddings,
            "requested sequence length {capacity} exceeds model limit {}",
            self.model.config().max_position_embeddings
        );
        let cache_gpu_started = self.runtime.record_timing_event()?;
        let cache_allocation_started = Instant::now();
        let mut cache = self.model.new_cache_with_precision(
            &self.runtime,
            capacity,
            self.config.kv_page_size,
            self.config.kv_precision,
        )?;
        let cache_allocation_cpu_ms = elapsed_ms(cache_allocation_started);
        let cache_gpu_finished = self.runtime.record_timing_event()?;

        let prefill_gpu_started = self.runtime.record_timing_event()?;
        let mut logits = self
            .model
            .forward_logits(&self.runtime, &mut cache, &prompt_ids)?;
        let prefill_gpu_finished = self.runtime.record_timing_event()?;

        let mut generated = Vec::with_capacity(options.max_new_tokens);
        let mut history = prompt_ids.clone();
        let mut finish_reason = "length";
        let mut gpu_wait_and_sampling_total_ms = 0.0f64;
        let mut decode_gpu_ms = 0.0f64;
        let mut inter_token_ms = Vec::with_capacity(options.max_new_tokens.saturating_sub(1));

        let first_sampling_started = Instant::now();
        let mut token = sampler.sample(&self.runtime, &logits, &history)?;
        let first_token_gpu_wait_and_sampling_ms = elapsed_ms(first_sampling_started);
        gpu_wait_and_sampling_total_ms += first_token_gpu_wait_and_sampling_ms;

        let first_token_ready = Instant::now();
        let ttft_ms = first_token_ready
            .duration_since(request_started)
            .as_secs_f64()
            * 1000.0;
        let cache_initialization_gpu_ms = self
            .runtime
            .elapsed_ms(&cache_gpu_started, &cache_gpu_finished)?;
        let prefill_gpu_ms = self
            .runtime
            .elapsed_ms(&prefill_gpu_started, &prefill_gpu_finished)?;
        let mut last_visible_token_ready = first_token_ready;
        let decode_bf16_pool_started = self.runtime.bf16_pool_stats();
        let decode_fp8_pool_started = self.runtime.fp8_pool_stats();

        let drafter = if options.speculative_draft > 0
            && options.sampling.temperature == 0.0
            && decode_profile.is_none()
        {
            Some(NgramDrafter::new(3, 5, options.speculative_draft))
        } else {
            None
        };
        let mut speculative_draft_tokens = 0usize;
        let mut speculative_accepted_tokens = 0usize;
        let mut consecutive_rejections = 0usize;
        let mut cooldown_steps = 0usize;

        while generated.len() < options.max_new_tokens {
            if token == self.model.config().eos_token_id && !ignore_eos {
                finish_reason = "stop";
                break;
            }
            generated.push(token);
            history.push(token);

            if generated.len() >= options.max_new_tokens {
                break;
            }

            let remaining = options.max_new_tokens.saturating_sub(generated.len());
            let mut draft = if cooldown_steps > 0 {
                cooldown_steps -= 1;
                Vec::new()
            } else if let Some(ref drafter) = drafter {
                drafter.draft(&history)
            } else {
                Vec::new()
            };

            let max_draft_allowed = remaining
                .saturating_sub(1)
                .min(cache.capacity().saturating_sub(cache.sequence_length() + 1));
            draft.truncate(max_draft_allowed);

            if !draft.is_empty() {
                let k = draft.len();
                speculative_draft_tokens += k;

                let mut verify_tokens = Vec::with_capacity(1 + k);
                verify_tokens.push(token);
                verify_tokens.extend_from_slice(&draft);

                let decode_gpu_started = self.runtime.record_timing_event()?;
                let (spec_logits, checkpoint) = self.model.forward_logits_speculative(
                    &self.runtime,
                    &mut cache,
                    &verify_tokens,
                )?;
                let decode_gpu_finished = self.runtime.record_timing_event()?;

                let sampling_started = Instant::now();
                let predictions_gpu = ops::argmax_rows_bf16(&self.runtime, &spec_logits)?;
                let predictions = self.runtime.download(&predictions_gpu)?;

                let mut num_draft_accepted = 0;
                while num_draft_accepted < k
                    && predictions[num_draft_accepted] == draft[num_draft_accepted]
                {
                    num_draft_accepted += 1;
                }
                speculative_accepted_tokens += num_draft_accepted;

                if num_draft_accepted == 0 {
                    consecutive_rejections += 1;
                    if consecutive_rejections >= 2 {
                        cooldown_steps = 3;
                    }
                } else {
                    consecutive_rejections = 0;
                    cooldown_steps = 0;
                }

                self.model.rollback_speculative(
                    &self.runtime,
                    &mut cache,
                    checkpoint,
                    num_draft_accepted,
                )?;

                gpu_wait_and_sampling_total_ms += elapsed_ms(sampling_started);
                decode_gpu_ms += self
                    .runtime
                    .elapsed_ms(&decode_gpu_started, &decode_gpu_finished)?;

                let batch_end_time = Instant::now();
                let total_emitted = num_draft_accepted + 1;
                let elapsed_batch_ms = batch_end_time
                    .duration_since(last_visible_token_ready)
                    .as_secs_f64()
                    * 1000.0;
                let per_token_step_ms = elapsed_batch_ms / (total_emitted as f64);

                let mut stopped = false;
                for &accepted in &draft[..num_draft_accepted] {
                    if accepted == self.model.config().eos_token_id && !ignore_eos {
                        finish_reason = "stop";
                        stopped = true;
                        break;
                    }
                    generated.push(accepted);
                    history.push(accepted);
                    inter_token_ms.push(per_token_step_ms);
                    if generated.len() >= options.max_new_tokens {
                        stopped = true;
                        break;
                    }
                }

                let next_token = predictions[num_draft_accepted];
                if stopped {
                    last_visible_token_ready = batch_end_time;
                    break;
                }

                if next_token != self.model.config().eos_token_id {
                    inter_token_ms.push(per_token_step_ms);
                }
                last_visible_token_ready = batch_end_time;
                token = next_token;
            } else {
                if let Some(profile) = decode_profile.as_mut() {
                    profile.start_step(&self.runtime)?;
                }
                let decode_gpu_started = self.runtime.record_timing_event()?;
                logits = self.model.forward_logits_profiled(
                    &self.runtime,
                    &mut cache,
                    &[token],
                    decode_profile.as_mut(),
                )?;
                let decode_gpu_finished = self.runtime.record_timing_event()?;

                let sampling_started = Instant::now();
                token = match decode_profile.as_mut() {
                    Some(profile) => {
                        profile.region(&self.runtime, ProfileRegion::Sampling, || {
                            sampler.sample(&self.runtime, &logits, &history)
                        })?
                    }
                    None => sampler.sample(&self.runtime, &logits, &history)?,
                };
                if let Some(profile) = decode_profile.as_mut() {
                    profile.finish_step(&self.runtime)?;
                }
                gpu_wait_and_sampling_total_ms += elapsed_ms(sampling_started);
                decode_gpu_ms += self
                    .runtime
                    .elapsed_ms(&decode_gpu_started, &decode_gpu_finished)?;

                let token_ready = Instant::now();
                if token != self.model.config().eos_token_id {
                    inter_token_ms.push(
                        token_ready
                            .duration_since(last_visible_token_ready)
                            .as_secs_f64()
                            * 1000.0,
                    );
                    last_visible_token_ready = token_ready;
                }
            }
        }

        let decode_total_ms = last_visible_token_ready
            .duration_since(first_token_ready)
            .as_secs_f64()
            * 1000.0;
        let tpot_mean_ms = mean(&inter_token_ms);
        let tpot_p50_ms = percentile(&inter_token_ms, 0.50);
        let tpot_p95_ms = percentile(&inter_token_ms, 0.95);
        let decode_tokens_per_second = tpot_mean_ms
            .filter(|value| *value > 0.0)
            .map(|value| 1000.0 / value);

        let detokenization_started = Instant::now();
        let text = self.tokenizer.decode(&generated)?;
        let detokenization_ms = elapsed_ms(detokenization_started);
        let total_ms = elapsed_ms(request_started);
        let pool_stats_finished = self.runtime.bf16_pool_stats();
        let fp8_pool_stats_finished = self.runtime.fp8_pool_stats();
        let profile = match decode_profile {
            Some(profile) if profile.has_steps() => Some(profile.report()?),
            _ => None,
        };
        let completion_tokens = generated.len();

        Ok(GenerationResult {
            text,
            token_ids: generated,
            prompt_tokens: prompt_ids.len(),
            completion_tokens,
            finish_reason,
            profile,
            metrics: GenerationMetrics {
                tokenization_ms,
                queue_delay_ms: 0.0,
                scheduler_cpu_ms: 0.0,
                cache_allocation_cpu_ms,
                cache_initialization_gpu_ms,
                prefill_gpu_ms,
                prefill_submit_cpu_ms: 0.0,
                prefill_d2h_ms: 0.0,
                first_token_gpu_wait_and_sampling_ms,
                ttft_ms,
                decode_gpu_ms,
                decode_submit_cpu_ms: 0.0,
                decode_d2h_ms: 0.0,
                decode_total_ms,
                tpot_mean_ms,
                tpot_p50_ms,
                tpot_p95_ms,
                decode_tokens_per_second,
                gpu_wait_and_sampling_total_ms,
                bf16_pool_hits: pool_stats_finished
                    .hits
                    .saturating_sub(pool_stats_started.hits),
                bf16_pool_misses: pool_stats_finished
                    .misses
                    .saturating_sub(pool_stats_started.misses),
                fp8_pool_hits: fp8_pool_stats_finished
                    .hits
                    .saturating_sub(fp8_pool_stats_started.hits),
                fp8_pool_misses: fp8_pool_stats_finished
                    .misses
                    .saturating_sub(fp8_pool_stats_started.misses),
                decode_bf16_pool_hits: pool_stats_finished
                    .hits
                    .saturating_sub(decode_bf16_pool_started.hits),
                decode_bf16_pool_misses: pool_stats_finished
                    .misses
                    .saturating_sub(decode_bf16_pool_started.misses),
                decode_fp8_pool_hits: fp8_pool_stats_finished
                    .hits
                    .saturating_sub(decode_fp8_pool_started.hits),
                decode_fp8_pool_misses: fp8_pool_stats_finished
                    .misses
                    .saturating_sub(decode_fp8_pool_started.misses),
                bf16_pool_available_elements: pool_stats_finished.available_elements,
                bf16_pool_dropped_elements: pool_stats_finished.dropped_elements,
                fp8_pool_available_elements: fp8_pool_stats_finished.available_elements,
                fp8_pool_dropped_elements: fp8_pool_stats_finished.dropped_elements,
                bf16_pool_internal_fragment_elements: pool_stats_finished
                    .internal_fragment_elements,
                fp8_pool_internal_fragment_elements: fp8_pool_stats_finished
                    .internal_fragment_elements,
                detokenization_ms,
                total_ms,
                speculative_draft_tokens,
                speculative_accepted_tokens,
            },
        })
    }
}

pub(super) fn load_fp8_policy(path: &Path) -> Result<Fp8PrecisionPolicy> {
    let file = File::open(path)
        .with_context(|| format!("failed to open FP8 policy {}", path.display()))?;
    serde_json::from_reader(BufReader::new(file))
        .with_context(|| format!("failed to parse FP8 policy {}", path.display()))
}

pub(super) fn elapsed_ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

pub(super) fn cpu_argmax_bf16(values: &[half::bf16]) -> Option<usize> {
    values
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.to_f32().total_cmp(&right.1.to_f32()))
        .map(|(index, _)| index)
}

pub(super) fn mean(samples: &[f64]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    Some(samples.iter().sum::<f64>() / samples.len() as f64)
}

pub(super) fn percentile(samples: &[f64], percentile: f64) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let index = ((sorted.len() - 1) as f64 * percentile).round() as usize;
    Some(sorted[index])
}

#[cfg(test)]
mod tests {
    use super::super::calibration_runner::calibration_text_from_line;
    use super::*;

    #[test]
    fn distribution_metrics_handle_empty_and_ordered_samples() {
        assert_eq!(mean(&[]), None);
        assert_eq!(percentile(&[], 0.95), None);

        let samples = [4.0, 1.0, 3.0, 2.0];
        assert_eq!(mean(&samples), Some(2.5));
        assert_eq!(percentile(&samples, 0.50), Some(3.0));
        assert_eq!(percentile(&samples, 0.95), Some(4.0));
    }

    #[test]
    fn calibration_corpus_supports_text_and_jsonl() -> Result<()> {
        assert_eq!(
            calibration_text_from_line("  hello  ")?,
            Some("hello".into())
        );
        assert_eq!(
            calibration_text_from_line(r#"{"text":"world"}"#)?,
            Some("world".into())
        );
        assert_eq!(calibration_text_from_line("  ")?, None);
        assert_eq!(
            calibration_text_from_line(r#""ordinary quoted prose without a closing JSON quote"#)?,
            Some(r#""ordinary quoted prose without a closing JSON quote"#.into())
        );
        assert!(calibration_text_from_line(r#"{"id":1}"#).is_err());
        Ok(())
    }
}
