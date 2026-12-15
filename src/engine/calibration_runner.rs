use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

use anyhow::{Context as _, Result, ensure};
use serde::Serialize;

use crate::{
    generation::{DEFAULT_SAMPLING_SEED, SamplingConfig},
    model::{
        CalibrationCollector, CalibrationPhase, Fp8CalibrationReport, Fp8GemmErrorReport,
        Fp8PrecisionPolicy, HiddenCapture, LogitDistributionMetrics, LogitMetricAccumulator,
        PrecisionClass, PropagationAccumulator, PropagationPointMetrics,
    },
    tokenizer::Lfm2Tokenizer,
};

use super::runner::{Engine, GenerationOptions, load_fp8_policy};

pub struct Fp8CalibrationArtifacts {
    pub calibration: Fp8CalibrationReport,
    pub gemm_error: Fp8GemmErrorReport,
    pub policies: Vec<Fp8PrecisionPolicy>,
    pub quality: Fp8QualityStudyReport,
    pub sensitivity: Fp8SensitivityReport,
    pub policy_search: Fp8PolicySearchReport,
    pub selected_policy: Option<Fp8PrecisionPolicy>,
}

#[derive(Debug, Serialize)]
pub struct Fp8FinalValidationReport {
    pub schema_version: u32,
    pub corpus_path: String,
    pub history_mode: &'static str,
    pub quality: Fp8PolicyQualityReport,
    pub greedy: Fp8GreedyDiagnostics,
}

#[derive(Debug, Serialize)]
pub struct Fp8PositionQuality {
    pub input_position: usize,
    pub metrics: LogitDistributionMetrics,
}

#[derive(Debug, Serialize)]
pub struct Fp8PolicyQualityReport {
    pub policy_name: String,
    pub enabled_sites: usize,
    pub evaluation_sequences: usize,
    pub evaluation_source_tokens: usize,
    pub metrics: LogitDistributionMetrics,
    pub per_position: Vec<Fp8PositionQuality>,
    pub propagation: Vec<PropagationPointMetrics>,
    pub passes_quality_gate: bool,
    pub gate: &'static str,
}

#[derive(Debug, Serialize)]
pub struct Fp8QualityStudyReport {
    pub schema_version: u32,
    pub corpus_path: String,
    pub history_mode: &'static str,
    pub policies: Vec<Fp8PolicyQualityReport>,
    pub selected_policy_name: Option<String>,
    pub verdict: &'static str,
    pub greedy: Option<Fp8GreedyDiagnostics>,
}

#[derive(Debug, Serialize)]
pub struct Fp8GreedyPromptDiagnostic {
    pub prompt: String,
    pub bf16_text: String,
    pub candidate_text: String,
    pub bf16_tokens: usize,
    pub candidate_tokens: usize,
    pub first_divergent_token: Option<usize>,
    pub agreement_before_divergence: usize,
    pub exact_sequence_agreement: bool,
    pub output_length_agreement: bool,
}

#[derive(Debug, Serialize)]
pub struct Fp8GreedyDiagnostics {
    pub policy_name: String,
    pub prompts: usize,
    pub exact_sequence_agreement_rate: f64,
    pub output_length_agreement_rate: f64,
    pub diagnostics: Vec<Fp8GreedyPromptDiagnostic>,
}

#[derive(Debug, Serialize)]
pub struct Fp8SensitivitySiteReport {
    pub site: String,
    pub expected_decode_saving_us: f64,
    pub local_nrmse: f64,
    pub local_cosine: f64,
    pub final_hidden_nrmse: f64,
    pub final_hidden_cosine: f64,
    pub mean_logit_kl: f64,
    pub relative_nll_delta: f64,
    pub sensitivity_score: f64,
}

#[derive(Debug, Serialize)]
pub struct Fp8SensitivityReport {
    pub schema_version: u32,
    pub evaluation_sequences: usize,
    pub decode_positions_per_sequence: usize,
    pub sites: Vec<Fp8SensitivitySiteReport>,
}

#[derive(Debug, Serialize)]
pub struct Fp8PolicySearchStep {
    pub site: String,
    pub expected_decode_saving_us: f64,
    pub risk_score: f64,
    pub accepted: bool,
    pub enabled_sites_after_step: usize,
    pub relative_nll_delta: f64,
    pub mean_logit_kl: f64,
    pub final_hidden_nrmse: f64,
    pub final_hidden_cosine: f64,
}

#[derive(Debug, Serialize)]
pub struct Fp8PolicySearchReport {
    pub schema_version: u32,
    pub ranking: &'static str,
    pub fast_gate: &'static str,
    pub steps: Vec<Fp8PolicySearchStep>,
    pub selected_policy: Fp8PrecisionPolicy,
}


impl Engine {
    pub fn validate_fp8_policy(
        &mut self,
        policy_path: &Path,
        corpus_path: &Path,
        sequences: usize,
        max_tokens: usize,
    ) -> Result<Fp8FinalValidationReport> {
        ensure!(sequences > 0, "FP8 validation requires sequences");
        ensure!(
            (64..=self.model.config().max_position_embeddings).contains(&max_tokens),
            "FP8 validation token limit must be in [64, {}]",
            self.model.config().max_position_embeddings
        );
        let policy = load_fp8_policy(policy_path)?;
        let file = File::open(corpus_path).with_context(|| {
            format!(
                "failed to open FP8 validation corpus {}",
                corpus_path.display()
            )
        })?;
        let token_sequences = calibration_sequences(
            BufReader::new(file),
            &self.tokenizer,
            self.model.config().bos_token_id,
            sequences,
            max_tokens,
        )?;
        ensure!(
            token_sequences.len() == sequences,
            "validation corpus yielded {} sequences, need {sequences}",
            token_sequences.len()
        );
        let quality = self.evaluate_fp8_policy(&policy, &token_sequences)?;
        let greedy = self.run_fp8_greedy_diagnostics(&policy)?;
        Ok(Fp8FinalValidationReport {
            schema_version: 1,
            corpus_path: corpus_path.display().to_string(),
            history_mode: "teacher_forced_identical_tokens_bf16_vs_candidate",
            quality,
            greedy,
        })
    }


    pub fn calibrate_fp8(
        &mut self,
        corpus_path: &Path,
        evaluation_corpus_path: &Path,
        max_sequences: usize,
        max_sequence_tokens: usize,
        evaluation_sequences: usize,
        evaluation_max_tokens: usize,
    ) -> Result<Fp8CalibrationArtifacts> {
        ensure!(
            max_sequences > 0,
            "calibration max sequences must be positive"
        );
        ensure!(
            max_sequence_tokens > 0,
            "calibration max sequence tokens must be positive"
        );
        ensure!(
            max_sequence_tokens <= self.model.config().max_position_embeddings,
            "calibration max sequence tokens {} exceeds model limit {}",
            max_sequence_tokens,
            self.model.config().max_position_embeddings
        );
        ensure!(
            evaluation_sequences > 0,
            "FP8 evaluation requires sequences"
        );
        ensure!(
            (64..=self.model.config().max_position_embeddings).contains(&evaluation_max_tokens),
            "FP8 evaluation token limit must be in [64, {}]",
            self.model.config().max_position_embeddings
        );

        let file = File::open(corpus_path).with_context(|| {
            format!(
                "failed to open calibration corpus {}",
                corpus_path.display()
            )
        })?;
        let reader = BufReader::new(file);
        let sequences = calibration_sequences(
            reader,
            &self.tokenizer,
            self.model.config().bos_token_id,
            max_sequences,
            max_sequence_tokens,
        )?;
        ensure!(
            sequences.len() == max_sequences,
            "calibration corpus yielded {} sequences, need {max_sequences}",
            sequences.len()
        );
        let mut collector = CalibrationCollector::new(64);

        eprintln!("collecting checkpoint weight statistics");
        self.model
            .collect_calibration_weights(&self.runtime, &mut collector)?;

        for token_ids in &sequences {
            collector.set_activation_phase(CalibrationPhase::Prefill)?;
            let mut prefill_cache =
                self.model
                    .new_cache(&self.runtime, token_ids.len(), self.config.kv_page_size)?;
            let _logits = self.model.forward_logits_calibrated(
                &self.runtime,
                &mut prefill_cache,
                token_ids,
                &mut collector,
            )?;
            collector.record_prefill_forward();

            let positions = decode_sample_positions(token_ids.len(), 8);
            let mut decode_cache =
                self.model
                    .new_cache(&self.runtime, token_ids.len(), self.config.kv_page_size)?;
            let mut cursor = 0usize;
            for position in positions {
                if cursor < position {
                    let _logits = self.model.forward_logits(
                        &self.runtime,
                        &mut decode_cache,
                        &token_ids[cursor..position],
                    )?;
                }
                collector.set_activation_phase(CalibrationPhase::Decode)?;
                let _logits = self.model.forward_logits_calibrated(
                    &self.runtime,
                    &mut decode_cache,
                    &token_ids[position..position + 1],
                    &mut collector,
                )?;
                cursor = position + 1;
                collector.record_decode_forward(cursor)?;
            }
            collector.record_sequence(token_ids.len())?;
            eprintln!(
                "calibrated sequence {}/{} ({} tokens, {} decode M=1 samples)",
                collector.sequence_count(),
                max_sequences,
                token_ids.len(),
                decode_sample_positions(token_ids.len(), 8).len(),
            );
        }

        let gemm_error = self
            .model
            .characterize_calibration_gemms(&self.runtime, &collector)?;
        let calibration = collector.finish(
            self.model_dir.display().to_string(),
            corpus_path.display().to_string(),
            max_sequences,
            max_sequence_tokens,
            self.config.kv_page_size.value(),
        )?;
        let evaluation_file = File::open(evaluation_corpus_path).with_context(|| {
            format!(
                "failed to open FP8 evaluation corpus {}",
                evaluation_corpus_path.display()
            )
        })?;
        let evaluation_token_sequences = calibration_sequences(
            BufReader::new(evaluation_file),
            &self.tokenizer,
            self.model.config().bos_token_id,
            evaluation_sequences,
            evaluation_max_tokens,
        )?;
        ensure!(
            evaluation_token_sequences.len() == evaluation_sequences,
            "evaluation corpus yielded {} sequences, need {evaluation_sequences}",
            evaluation_token_sequences.len()
        );

        let base_policy =
            crate::model::quantization::policy_from_local_errors(&gemm_error, "local_safe_all");
        let sensitivity = self.run_fp8_sensitivity(&base_policy, &evaluation_token_sequences)?;
        let policy_search =
            self.search_fp8_policy(&base_policy, &sensitivity, &evaluation_token_sequences)?;
        let mut policies = Vec::with_capacity(13);
        for (name, class) in [
            ("policy_a_mlp", PrecisionClass::Mlp),
            ("policy_b_mlp_lm_head", PrecisionClass::MlpLmHead),
            ("policy_c_mlp_lm_head_conv", PrecisionClass::MlpLmHeadConv),
            ("policy_d_maximal_local_safe", PrecisionClass::All),
        ] {
            let mut policy = base_policy.clone();
            policy.name = name.to_string();
            crate::model::quantization::retain_policy_class(&mut policy, class);
            policies.push(policy);
        }
        let accepted_order: Vec<_> = policy_search
            .steps
            .iter()
            .filter(|step| step.accepted)
            .map(|step| step.site.as_str())
            .collect();
        for requested in [1usize, 2, 4, 8, 12, 16, 24, 32] {
            if requested > accepted_order.len() {
                continue;
            }
            let mut policy = policy_search.selected_policy.clone();
            policy.name = format!("policy_frontier_{requested}");
            for site in &mut policy.sites {
                site.enabled = accepted_order[..requested].contains(&site.site.as_str());
            }
            policies.push(policy);
        }
        policies.push(policy_search.selected_policy.clone());

        let mut quality_reports = Vec::with_capacity(policies.len());
        for policy in &policies {
            eprintln!("evaluating FP8 quality policy {}", policy.name);
            quality_reports.push(self.evaluate_fp8_policy(policy, &evaluation_token_sequences)?);
        }
        let selected_policy = quality_reports
            .iter()
            .filter(|report| report.passes_quality_gate)
            .filter_map(|report| {
                let policy = policies
                    .iter()
                    .find(|policy| policy.name == report.policy_name)?;
                let expected_saving = policy
                    .sites
                    .iter()
                    .filter(|site| site.enabled)
                    .map(|site| site.expected_decode_saving_us)
                    .sum::<f64>();
                Some((expected_saving, policy))
            })
            .max_by(|left, right| left.0.total_cmp(&right.0))
            .map(|(_, policy)| policy.clone());
        let greedy = match selected_policy.as_ref() {
            Some(policy) => Some(self.run_fp8_greedy_diagnostics(policy)?),
            None => None,
        };
        let quality = Fp8QualityStudyReport {
            schema_version: 1,
            corpus_path: evaluation_corpus_path.display().to_string(),
            history_mode: "teacher_forced_identical_tokens_bf16_vs_candidate",
            policies: quality_reports,
            selected_policy_name: selected_policy.as_ref().map(|policy| policy.name.clone()),
            verdict: if selected_policy.is_some() {
                "quality_gate_pass"
            } else {
                "quality_gate_reject_all"
            },
            greedy,
        };
        Ok(Fp8CalibrationArtifacts {
            calibration,
            gemm_error,
            policies,
            quality,
            sensitivity,
            policy_search,
            selected_policy,
        })
    }

    fn evaluate_fp8_policy(
        &mut self,
        policy: &Fp8PrecisionPolicy,
        sequences: &[Vec<u32>],
    ) -> Result<Fp8PolicyQualityReport> {
        let enabled_sites = self.model.install_fp8_policy(&self.runtime, policy)?;
        ensure!(enabled_sites > 0, "FP8 policy enables no sites");
        let mut logits = LogitMetricAccumulator::default();
        let mut per_position = BTreeMap::<usize, LogitMetricAccumulator>::new();
        let mut propagation = PropagationAccumulator::default();
        let mut evaluation_source_tokens = 0usize;

        for (sequence_index, tokens) in sequences.iter().enumerate() {
            ensure!(tokens.len() >= 2, "evaluation sequence is too short");
            evaluation_source_tokens = evaluation_source_tokens
                .checked_add(tokens.len())
                .context("evaluation token count overflow")?;
            let mut reference_cache =
                self.model
                    .new_cache(&self.runtime, tokens.len(), self.config.kv_page_size)?;
            let mut candidate_cache =
                self.model
                    .new_cache(&self.runtime, tokens.len(), self.config.kv_page_size)?;
            let capture_positions = decode_sample_positions(tokens.len() - 1, 8);

            for input_position in 0..tokens.len() - 1 {
                let capture = capture_positions.contains(&input_position);
                self.model.set_decode_fp8_enabled(false)?;
                let (reference_logits, reference_capture) = if capture {
                    let mut capture = HiddenCapture::default();
                    let logits = self.model.forward_logits_captured(
                        &self.runtime,
                        &mut reference_cache,
                        &tokens[input_position..input_position + 1],
                        &mut capture,
                    )?;
                    (logits, Some(capture))
                } else {
                    (
                        self.model.forward_logits(
                            &self.runtime,
                            &mut reference_cache,
                            &tokens[input_position..input_position + 1],
                        )?,
                        None,
                    )
                };

                self.model.set_decode_fp8_enabled(true)?;
                let (candidate_logits, candidate_capture) = if capture {
                    let mut capture = HiddenCapture::default();
                    let logits = self.model.forward_logits_captured(
                        &self.runtime,
                        &mut candidate_cache,
                        &tokens[input_position..input_position + 1],
                        &mut capture,
                    )?;
                    (logits, Some(capture))
                } else {
                    (
                        self.model.forward_logits(
                            &self.runtime,
                            &mut candidate_cache,
                            &tokens[input_position..input_position + 1],
                        )?,
                        None,
                    )
                };
                let reference_host = self.runtime.download(&reference_logits)?;
                let candidate_host = self.runtime.download(&candidate_logits)?;
                let target = tokens[input_position + 1];
                logits.observe(&reference_host, &candidate_host, target)?;
                per_position.entry(input_position).or_default().observe(
                    &reference_host,
                    &candidate_host,
                    target,
                )?;
                if let (Some(reference), Some(candidate)) =
                    (reference_capture.as_ref(), candidate_capture.as_ref())
                {
                    propagation.observe(reference, candidate)?;
                }
            }
            eprintln!(
                "evaluated {} sequence {}/{}",
                policy.name,
                sequence_index + 1,
                sequences.len()
            );
        }
        self.model.set_decode_fp8_enabled(false)?;
        let metrics = logits.finish()?;
        let per_position = per_position
            .into_iter()
            .map(|(input_position, accumulator)| {
                Ok(Fp8PositionQuality {
                    input_position,
                    metrics: accumulator.finish()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let propagation = propagation.finish();
        let catastrophic_hidden_drift = propagation
            .iter()
            .any(|point| point.non_finite_values > 0 || point.nrmse > 0.10 || point.cosine < 0.99);
        let passes_quality_gate = metrics.non_finite_logits == 0
            && metrics.relative_nll_delta <= 0.01
            && !catastrophic_hidden_drift;
        Ok(Fp8PolicyQualityReport {
            policy_name: policy.name.clone(),
            enabled_sites,
            evaluation_sequences: sequences.len(),
            evaluation_source_tokens,
            metrics,
            per_position,
            propagation,
            passes_quality_gate,
            gate: "relative_nll_delta<=1%_and_no_nonfinite_and_hidden_cosine>=0.99_and_hidden_nrmse<=0.10",
        })
    }

    fn evaluate_fp8_policy_sampled(
        &mut self,
        policy: &Fp8PrecisionPolicy,
        sequences: &[Vec<u32>],
        positions_per_sequence: usize,
    ) -> Result<Fp8PolicyQualityReport> {
        let enabled_sites = self.model.install_fp8_policy(&self.runtime, policy)?;
        ensure!(enabled_sites > 0, "sampled FP8 policy enables no sites");
        let mut logits = LogitMetricAccumulator::default();
        let mut per_position = BTreeMap::<usize, LogitMetricAccumulator>::new();
        let mut propagation = PropagationAccumulator::default();
        let mut evaluation_source_tokens = 0usize;

        for tokens in sequences {
            ensure!(
                tokens.len() >= 3,
                "sampled evaluation sequence is too short"
            );
            evaluation_source_tokens = evaluation_source_tokens
                .checked_add(tokens.len())
                .context("sampled evaluation token count overflow")?;
            let mut reference_cache =
                self.model
                    .new_cache(&self.runtime, tokens.len(), self.config.kv_page_size)?;
            let mut candidate_cache =
                self.model
                    .new_cache(&self.runtime, tokens.len(), self.config.kv_page_size)?;
            let positions = decode_sample_positions(tokens.len() - 1, positions_per_sequence);
            let mut cursor = 0usize;
            for position in positions {
                if cursor < position {
                    self.model.set_decode_fp8_enabled(false)?;
                    let _reference = self.model.forward_logits(
                        &self.runtime,
                        &mut reference_cache,
                        &tokens[cursor..position],
                    )?;
                    let _candidate = self.model.forward_logits(
                        &self.runtime,
                        &mut candidate_cache,
                        &tokens[cursor..position],
                    )?;
                }

                self.model.set_decode_fp8_enabled(false)?;
                let mut reference_capture = HiddenCapture::default();
                let reference_logits = self.model.forward_logits_captured(
                    &self.runtime,
                    &mut reference_cache,
                    &tokens[position..position + 1],
                    &mut reference_capture,
                )?;
                self.model.set_decode_fp8_enabled(true)?;
                let mut candidate_capture = HiddenCapture::default();
                let candidate_logits = self.model.forward_logits_captured(
                    &self.runtime,
                    &mut candidate_cache,
                    &tokens[position..position + 1],
                    &mut candidate_capture,
                )?;
                let reference_host = self.runtime.download(&reference_logits)?;
                let candidate_host = self.runtime.download(&candidate_logits)?;
                let target = tokens[position + 1];
                logits.observe(&reference_host, &candidate_host, target)?;
                per_position.entry(position).or_default().observe(
                    &reference_host,
                    &candidate_host,
                    target,
                )?;
                propagation.observe(&reference_capture, &candidate_capture)?;
                cursor = position + 1;
            }
        }
        self.model.set_decode_fp8_enabled(false)?;
        let metrics = logits.finish()?;
        let per_position = per_position
            .into_iter()
            .map(|(input_position, accumulator)| {
                Ok(Fp8PositionQuality {
                    input_position,
                    metrics: accumulator.finish()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let propagation = propagation.finish();
        let catastrophic_hidden_drift = propagation
            .iter()
            .any(|point| point.non_finite_values > 0 || point.nrmse > 0.10 || point.cosine < 0.99);
        let passes_quality_gate = metrics.non_finite_logits == 0
            && metrics.relative_nll_delta <= 0.01
            && !catastrophic_hidden_drift;
        Ok(Fp8PolicyQualityReport {
            policy_name: policy.name.clone(),
            enabled_sites,
            evaluation_sequences: sequences.len(),
            evaluation_source_tokens,
            metrics,
            per_position,
            propagation,
            passes_quality_gate,
            gate: "sampled_proxy_only_not_final_quality_gate",
        })
    }

    fn run_fp8_sensitivity(
        &mut self,
        base_policy: &Fp8PrecisionPolicy,
        sequences: &[Vec<u32>],
    ) -> Result<Fp8SensitivityReport> {
        let subset = &sequences[..sequences.len().min(4)];
        let mut sites = Vec::with_capacity(base_policy.sites.len());
        for index in 0..base_policy.sites.len() {
            let mut policy = base_policy.clone();
            policy.name = format!("single_site_{}", policy.sites[index].site);
            for site in &mut policy.sites {
                site.enabled = false;
            }
            policy.sites[index].enabled = true;
            let quality = self.evaluate_fp8_policy_sampled(&policy, subset, 4)?;
            let final_hidden = quality
                .propagation
                .iter()
                .find(|point| point.point == "final_rms_norm")
                .context("single-site propagation missing final RMSNorm")?;
            let source = &base_policy.sites[index];
            let sensitivity_score = final_hidden.nrmse
                + quality.metrics.mean_kl_bf16_to_candidate
                + quality.metrics.relative_nll_delta.max(0.0);
            eprintln!(
                "single-site sensitivity {} score={:.6}",
                source.site, sensitivity_score
            );
            sites.push(Fp8SensitivitySiteReport {
                site: source.site.clone(),
                expected_decode_saving_us: source.expected_decode_saving_us,
                local_nrmse: source.local_nrmse,
                local_cosine: source.local_cosine,
                final_hidden_nrmse: final_hidden.nrmse,
                final_hidden_cosine: final_hidden.cosine,
                mean_logit_kl: quality.metrics.mean_kl_bf16_to_candidate,
                relative_nll_delta: quality.metrics.relative_nll_delta,
                sensitivity_score,
            });
        }
        Ok(Fp8SensitivityReport {
            schema_version: 1,
            evaluation_sequences: subset.len(),
            decode_positions_per_sequence: 4,
            sites,
        })
    }

    fn search_fp8_policy(
        &mut self,
        base_policy: &Fp8PrecisionPolicy,
        sensitivity: &Fp8SensitivityReport,
        sequences: &[Vec<u32>],
    ) -> Result<Fp8PolicySearchReport> {
        let mut selected = base_policy.clone();
        selected.name = "policy_auto_selective".to_string();
        for site in &mut selected.sites {
            site.enabled = false;
        }
        let mut ranked: Vec<_> = sensitivity.sites.iter().collect();
        ranked.sort_by(|left, right| {
            let left_score = left.expected_decode_saving_us / (left.sensitivity_score + 1.0e-6);
            let right_score = right.expected_decode_saving_us / (right.sensitivity_score + 1.0e-6);
            right_score.total_cmp(&left_score)
        });
        let subset = &sequences[..sequences.len().min(2)];
        let mut steps = Vec::with_capacity(ranked.len());
        for candidate in ranked {
            let index = selected
                .sites
                .iter()
                .position(|site| site.site == candidate.site)
                .context("ranked sensitivity site missing from policy")?;
            selected.sites[index].enabled = true;
            let quality = self.evaluate_fp8_policy_sampled(&selected, subset, 4)?;
            let final_hidden = quality
                .propagation
                .iter()
                .find(|point| point.point == "final_rms_norm")
                .context("policy search propagation missing final RMSNorm")?;
            let accepted = quality.metrics.non_finite_logits == 0
                && quality.metrics.relative_nll_delta <= 0.005
                && quality.metrics.mean_kl_bf16_to_candidate <= 0.05
                && final_hidden.nrmse <= 0.12
                && final_hidden.cosine >= 0.985;
            if !accepted {
                selected.sites[index].enabled = false;
            }
            let enabled_sites_after_step =
                selected.sites.iter().filter(|site| site.enabled).count();
            eprintln!(
                "policy search {} {} (enabled={enabled_sites_after_step})",
                candidate.site,
                if accepted { "accepted" } else { "rejected" }
            );
            steps.push(Fp8PolicySearchStep {
                site: candidate.site.clone(),
                expected_decode_saving_us: candidate.expected_decode_saving_us,
                risk_score: candidate.sensitivity_score,
                accepted,
                enabled_sites_after_step,
                relative_nll_delta: quality.metrics.relative_nll_delta,
                mean_logit_kl: quality.metrics.mean_kl_bf16_to_candidate,
                final_hidden_nrmse: final_hidden.nrmse,
                final_hidden_cosine: final_hidden.cosine,
            });
        }
        ensure!(
            selected.sites.iter().any(|site| site.enabled),
            "automatic FP8 search rejected every site"
        );
        Ok(Fp8PolicySearchReport {
            schema_version: 1,
            ranking: "expected_decode_saving_us/(single_site_sensitivity_score+1e-6)",
            fast_gate: "relative_nll_delta<=0.5%,mean_KL<=0.05,final_hidden_nrmse<=0.12,final_hidden_cosine>=0.985,no_nonfinite",
            steps,
            selected_policy: selected,
        })
    }

    fn run_fp8_greedy_diagnostics(
        &mut self,
        policy: &Fp8PrecisionPolicy,
    ) -> Result<Fp8GreedyDiagnostics> {
        let enabled = self.model.install_fp8_policy(&self.runtime, policy)?;
        ensure!(enabled > 0, "greedy FP8 policy enables no sites");
        let prompts = [
            "Who are you?",
            "Explain why the sky appears blue.",
            "Write a short Rust function that adds two integers.",
            "What is the capital of France?",
            "Summarize the purpose of a GPU in one paragraph.",
            "List three benefits of regular exercise.",
            "Continue this sequence: 1, 1, 2, 3, 5,",
            "Describe a quiet evening by the sea.",
        ];
        let options = GenerationOptions {
            max_new_tokens: 32,
            sampling: SamplingConfig {
                temperature: 0.0,
                top_k: 50,
                top_p: 1.0,
                repetition_penalty: 1.0,
                seed: DEFAULT_SAMPLING_SEED,
            },
            speculative_draft: 0,
        };
        let mut diagnostics = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            self.model.set_decode_fp8_enabled(false)?;
            let reference = self.generate(prompt, options)?;
            self.model.set_decode_fp8_enabled(true)?;
            let candidate = self.generate(prompt, options)?;
            let common = reference.token_ids.len().min(candidate.token_ids.len());
            let first_divergent_token = reference
                .token_ids
                .iter()
                .zip(&candidate.token_ids)
                .position(|(reference, candidate)| reference != candidate)
                .or_else(|| {
                    (reference.token_ids.len() != candidate.token_ids.len()).then_some(common)
                });
            diagnostics.push(Fp8GreedyPromptDiagnostic {
                prompt: prompt.to_string(),
                bf16_text: reference.text,
                candidate_text: candidate.text,
                bf16_tokens: reference.token_ids.len(),
                candidate_tokens: candidate.token_ids.len(),
                first_divergent_token,
                agreement_before_divergence: first_divergent_token.unwrap_or(common),
                exact_sequence_agreement: reference.token_ids == candidate.token_ids,
                output_length_agreement: reference.token_ids.len() == candidate.token_ids.len(),
            });
        }
        self.model.set_decode_fp8_enabled(false)?;
        let count = diagnostics.len() as f64;
        let exact_sequence_agreement_rate = diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.exact_sequence_agreement)
            .count() as f64
            / count;
        let output_length_agreement_rate = diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.output_length_agreement)
            .count() as f64
            / count;
        Ok(Fp8GreedyDiagnostics {
            policy_name: policy.name.clone(),
            prompts: diagnostics.len(),
            exact_sequence_agreement_rate,
            output_length_agreement_rate,
            diagnostics,
        })
    }

}

pub(super) fn calibration_sequences(
    reader: impl BufRead,
    tokenizer: &Lfm2Tokenizer,
    bos_token_id: u32,
    max_sequences: usize,
    max_sequence_tokens: usize,
) -> Result<Vec<Vec<u32>>> {
    ensure!(
        max_sequence_tokens >= 64,
        "calibration sequences require at least 64 tokens"
    );
    let nominal_lengths = [96usize, 192, 384, 768];
    let mut token_stream = Vec::new();
    for (line_index, line) in reader.lines().enumerate() {
        let line = line.with_context(|| {
            format!("failed to read calibration corpus line {}", line_index + 1)
        })?;
        let Some(text) = calibration_text_from_line(&line)
            .with_context(|| format!("invalid calibration corpus line {}", line_index + 1))?
        else {
            continue;
        };
        token_stream.extend(tokenizer.encode_text(&text)?);
        if token_stream.len()
            >= max_sequences
                .checked_mul(max_sequence_tokens)
                .context("calibration token target overflow")?
        {
            break;
        }
    }

    let mut sequences = Vec::with_capacity(max_sequences);
    let mut offset = 0usize;
    while sequences.len() < max_sequences {
        let bucket = sequences.len() % 20;
        let nominal = match bucket {
            0..=4 => nominal_lengths[0],
            5..=11 => nominal_lengths[1],
            12..=16 => nominal_lengths[2],
            _ => nominal_lengths[3],
        };
        let length = nominal.min(max_sequence_tokens);
        let payload = length.saturating_sub(1);
        let end = offset
            .checked_add(payload)
            .context("calibration corpus offset overflow")?;
        if end > token_stream.len() {
            break;
        }
        let mut sequence = Vec::with_capacity(length);
        sequence.push(bos_token_id);
        sequence.extend_from_slice(&token_stream[offset..end]);
        sequences.push(sequence);
        offset = end;
    }
    Ok(sequences)
}

fn decode_sample_positions(sequence_tokens: usize, requested: usize) -> Vec<usize> {
    if sequence_tokens < 2 || requested == 0 {
        return Vec::new();
    }
    let first = 1usize.min(sequence_tokens - 1);
    let span = sequence_tokens - 1 - first;
    let count = requested.min(span + 1);
    let mut positions = Vec::with_capacity(count);
    for index in 0..count {
        let position = if count == 1 {
            sequence_tokens - 1
        } else {
            first + span * index / (count - 1)
        };
        if positions.last().copied() != Some(position) {
            positions.push(position);
        }
    }
    positions
}

pub(super) fn calibration_text_from_line(line: &str) -> Result<Option<String>> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.starts_with('{') {
        let value: serde_json::Value =
            serde_json::from_str(trimmed).context("failed to parse JSONL object")?;
        let text = value
            .get("text")
            .or_else(|| value.get("prompt"))
            .and_then(serde_json::Value::as_str)
            .context("JSONL calibration row requires string field `text` or `prompt`")?;
        return Ok(Some(text.to_string()));
    }
    if trimmed.starts_with('"')
        && let Ok(text) = serde_json::from_str::<String>(trimmed)
    {
        return Ok(Some(text));
    }

    Ok(Some(trimmed.to_string()))
}

