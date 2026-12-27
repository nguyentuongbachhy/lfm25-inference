use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use anyhow::{Context as _, Result, ensure};
use half::bf16;

use crate::{
    cache::{KvPageSize, KvPrecision, PagedKvCache},
    config::Lfm2Config,
    cuda::{CudaRuntime, Fp8ScaleMode},
    ops,
    precision::{
        ActiveFp8Bank, DomainPrecisionConfig, ExecutionPhase, ExecutionPrecisionPolicy,
        Fp8ExecutionDomain, GemmAlgorithmPolicy, ResolvedStepPrecision, W4CompressionPolicy,
        W4ResidencyMode, W4SitePrecision, WeightPrecision,
    },
    tensor::{Shape, Tensor},
    weights::WeightStore,
};

use super::{
    CalibrationCollector, CalibrationTensorKind, DecodeProfileMode, Fp8GemmErrorReport,
    HiddenCapture, ModelProfileRecorder, ProfileRegion, characterize_gemm_site, profiled,
    quantization::{Fp8LinearWeight, Fp8PrecisionPolicy},
};

mod cache;
mod decode_executor;
mod gptq_calibration;
mod operator_dispatch;
mod prefill_executor;
mod prefix_cache;
mod weights;

pub use gptq_calibration::{GptqCalibrationConfig, GptqCalibrationSummary};

pub(crate) use cache::RaggedBatchInput;
pub use cache::{BatchModelCache, ModelCache, SpeculativeCheckpoint};
pub(crate) use decode_executor::DecodeExecutor;
pub(crate) use prefill_executor::PrefillWorkspace;

#[derive(Debug, Clone)]
pub struct W4InstallSummary {
    pub policy_name: String,
    pub policy_class: String,
    pub acceptance_tier: String,
    pub quality_warning: String,
    pub w4_sites: usize,
    pub fp8_sites: usize,
    pub bf16_sites: usize,
    pub residency_mode: W4ResidencyMode,
    pub dropped_bf16_bytes: usize,
    pub resident_weight_bytes: usize,
}

use cache::{BatchLayerCache, LayerCache};
use operator_dispatch::{linear_dispatch, linear_dispatch_input};
use weights::{
    AttentionWeights, ConvWeights, LayerWeights, Lfm2Weights, LinearWeight, OperatorWeights,
    install_linear_fp8_bank, install_linear_mxfp8, install_linear_w4_asym,
    install_lm_head_fp8_bank, install_lm_head_w4_asym,
};

pub(super) struct LayerExecution<'a> {
    pub(super) profile: Option<&'a mut ModelProfileRecorder>,
    pub(super) calibration: Option<&'a mut CalibrationCollector>,
    pub(super) layer: usize,
    pub(super) precision: ResolvedStepPrecision,
}

struct AttentionStep<'a> {
    cache: &'a mut PagedKvCache,
    slots: &'a Tensor<i64>,
    positions: &'a Tensor<u32>,
    contiguous_prefill: bool,
    context_tokens: usize,
}

static NEXT_MODEL_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub struct Lfm2Model {
    id: u64,
    config: Lfm2Config,
    model_sha256: String,
    config_sha256: Option<String>,
    tokenizer_sha256: Option<String>,
    weights: Lfm2Weights,
    inv_freq: Tensor<f32>,
    precision_policy: ExecutionPrecisionPolicy,
    decode_fp8_enabled: bool,
    fp8_generation: u64,
    w4_enabled: bool,
    w4_sm120: bool,
    w4_compressed_residency: bool,
    w4_generation: u64,
    fused_rms_fp8_enabled: bool,
    fused_swiglu_fp8_enabled: bool,
    metadata_scratch_enabled: bool,
    maximum_fp8_batch: usize,
}

impl Lfm2Model {
    pub(crate) fn resident_weight_bytes(&self) -> usize {
        self.weights.resident_bytes(&self.inv_freq)
    }

    #[allow(dead_code)]
    pub(crate) fn execution_precision_policy(&self) -> &ExecutionPrecisionPolicy {
        &self.precision_policy
    }

    #[inline]
    pub(crate) fn resolve_step_precision(
        &self,
        phase: ExecutionPhase,
        token_count: usize,
    ) -> ResolvedStepPrecision {
        self.precision_policy.resolve(phase, token_count)
    }

    pub fn load(runtime: &CudaRuntime, model_dir: &Path) -> Result<Self> {
        let config = Lfm2Config::from_model_dir(model_dir)?;
        let head_dim = config.head_dim();
        let inv_freq_host: Vec<f32> = (0..head_dim / 2)
            .map(|index| {
                config
                    .rope_theta
                    .powf(-2.0 * index as f32 / head_dim as f32)
            })
            .collect();
        let inv_freq = runtime.upload(&inv_freq_host, Shape::new([head_dim / 2]))?;
        for (output, input) in [
            (6144, 2048),
            (2048, 2048),
            (8192, 2048),
            (16384, 2048),
            (2048, 8192),
            (512, 2048),
            (65536, 2048),
        ] {
            runtime.blaslt().prepare_linear_bf16(1, output, input)?;
        }
        let mut weight_store = WeightStore::load(runtime, model_dir)?;
        let model_sha256 = weight_store.model_sha256().to_string();
        let hash_file = |path: std::path::PathBuf| -> Option<String> {
            std::fs::read(path).ok().map(|bytes| {
                use sha2::{Digest as _, Sha256};
                let digest = Sha256::digest(&bytes);
                let mut hex = String::with_capacity(64);
                for byte in digest {
                    use std::fmt::Write as _;
                    let _ = write!(&mut hex, "{byte:02x}");
                }
                hex
            })
        };
        let config_sha256 = hash_file(model_dir.join("config.json"));
        let tokenizer_sha256 = hash_file(model_dir.join("tokenizer.json"));
        ensure!(
            weight_store.len() == 148,
            "expected 148 tensors, loaded {}",
            weight_store.len()
        );
        let weights = Lfm2Weights::from_store(runtime, &config, &mut weight_store)?;
        ensure!(
            weights.embedding.dims() == [config.vocab_size, config.hidden_size],
            "embedding weight does not match model config"
        );
        Ok(Self {
            id: NEXT_MODEL_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            config,
            model_sha256,
            config_sha256,
            tokenizer_sha256,
            weights,
            inv_freq,
            precision_policy: ExecutionPrecisionPolicy::bf16_reference(),
            decode_fp8_enabled: false,
            fp8_generation: 0,
            w4_enabled: false,
            w4_sm120: runtime.kernels().int4_linear().sm120,
            w4_compressed_residency: false,
            w4_generation: 0,
            fused_rms_fp8_enabled: std::env::var("LFM25_FUSED_RMS_FP8")
                .map(|v| v != "0" && v != "false")
                .unwrap_or(false),
            fused_swiglu_fp8_enabled: std::env::var("LFM25_FUSED_SWIGLU_FP8")
                .map(|v| v != "0" && v != "false")
                .unwrap_or(false),
            metadata_scratch_enabled: std::env::var("LFM25_METADATA_SCRATCH")
                .map(|v| v != "0" && v != "false")
                .unwrap_or(false),
            maximum_fp8_batch: 1,
        })
    }

    pub fn config(&self) -> &Lfm2Config {
        &self.config
    }

    pub(crate) fn decode_fp8_enabled(&self) -> bool {
        self.decode_fp8_enabled
    }

    pub(crate) fn w4_enabled(&self) -> bool {
        self.w4_enabled
    }

    pub(crate) fn uses_compressed_w4_residency(&self) -> bool {
        self.w4_compressed_residency
    }

    /// Computes the exact active W4A16 parameter fraction and M=1 traffic ratio
    /// for hardware-aware scheduler cost modeling (Campaign VII M53).
    pub(crate) fn w4_cost_profile(&self) -> crate::precision::W4CostProfile {
        if !self.w4_enabled || !self.w4_sm120 {
            return crate::precision::W4CostProfile::disabled();
        }
        let mut total_params = 0usize;
        let mut w4_params = 0usize;
        let mut active_bytes = 0usize;
        let mut account = |w: &LinearWeight| {
            let params = w.n.saturating_mul(w.k);
            total_params = total_params.saturating_add(params);
            if let Some(w4) = w.w4_asym.as_ref() {
                w4_params = w4_params.saturating_add(params);
                active_bytes = active_bytes.saturating_add(w4.resident_bytes());
            } else if w.decode_fp8.is_some() {
                active_bytes = active_bytes.saturating_add(params);
            } else {
                active_bytes = active_bytes.saturating_add(params.saturating_mul(2));
            }
        };
        for layer in &self.weights.layers {
            account(&layer.feed_forward.gate_up);
            account(&layer.feed_forward.down);
            match &layer.operator {
                OperatorWeights::Conv(c) => {
                    account(&c.input);
                    account(&c.output);
                }
                OperatorWeights::Attention(a) => {
                    account(&a.query);
                    account(&a.key);
                    account(&a.value);
                    account(&a.output);
                }
            }
        }
        let lm_params = self.weights.embedding.numel();
        total_params = total_params.saturating_add(lm_params);
        if let Some(w4) = self.weights.lm_head_w4_asym.as_ref() {
            w4_params = w4_params.saturating_add(lm_params);
            active_bytes = active_bytes.saturating_add(w4.resident_bytes());
        } else if self.weights.lm_head_decode_fp8.is_some() {
            active_bytes = active_bytes.saturating_add(lm_params);
        } else {
            active_bytes = active_bytes.saturating_add(lm_params.saturating_mul(2));
        }
        const CAMPAIGN_V_FP8_M1_BYTES: f64 = 1_820_330_000.0;
        crate::precision::W4CostProfile {
            param_fraction: if total_params > 0 {
                w4_params as f64 / total_params as f64
            } else {
                0.0
            },
            decode_traffic_ratio: active_bytes as f64 / CAMPAIGN_V_FP8_M1_BYTES,
            compressed_prefill: self.uses_compressed_w4_residency(),
        }
    }

    /// Reserve dequantization scratch if any serving step can select the fallback.
    pub(crate) fn w4_compressed_requires_dequant_scratch(
        &self,
        maximum_batch_tokens: usize,
    ) -> bool {
        if !self.w4_compressed_residency {
            return false;
        }
        if !self.w4_sm120 {
            return maximum_batch_tokens > self.precision_policy.w4_dequant_prefill_threshold;
        }
        let k_aligned = self.config.hidden_size.is_multiple_of(64)
            && self.config.effective_intermediate_size().is_multiple_of(64);
        let fused_max_m = self
            .precision_policy
            .w4_dequant_prefill_threshold
            .max(crate::precision::DEFAULT_W4_COMPRESSED_FUSED_MAX_M);
        !(k_aligned && maximum_batch_tokens <= fused_max_m)
    }

    #[allow(dead_code)]
    pub(crate) fn set_w4_dequant_prefill_threshold(&mut self, threshold: usize) {
        self.precision_policy.w4_dequant_prefill_threshold = threshold;
        self.w4_generation = self.w4_generation.wrapping_add(1);
    }

    #[allow(dead_code)]
    pub(crate) fn install_w4_policy(
        &mut self,
        runtime: &CudaRuntime,
        w4_policy: &W4CompressionPolicy,
        fp8_policy_opt: Option<&Fp8PrecisionPolicy>,
        residency_mode: W4ResidencyMode,
        require_fp8_v2_provenance: bool,
    ) -> Result<W4InstallSummary> {
        self.install_w4_policy_with_artifact(
            runtime,
            w4_policy,
            fp8_policy_opt,
            residency_mode,
            require_fp8_v2_provenance,
            None,
        )
    }

    pub(crate) fn install_w4_policy_with_artifact(
        &mut self,
        runtime: &CudaRuntime,
        w4_policy: &W4CompressionPolicy,
        fp8_policy_opt: Option<&Fp8PrecisionPolicy>,
        residency_mode: W4ResidencyMode,
        require_fp8_v2_provenance: bool,
        artifact_override: Option<&Path>,
    ) -> Result<W4InstallSummary> {
        let valid_sites = self.config.valid_fp8_site_names();
        w4_policy.validate(
            &valid_sites,
            Some(&self.model_sha256),
            self.config_sha256.as_deref(),
            self.tokenizer_sha256.as_deref(),
        )?;
        ensure!(
            !self.w4_compressed_residency,
            "reload BF16 weights before replacing a compressed policy"
        );
        let artifact_path_buf = artifact_override
            .map(Path::to_path_buf)
            .or_else(|| w4_policy.weights_artifact.as_ref().map(PathBuf::from));
        let precalibrated_artifact = if let Some(ref path) = artifact_path_buf {
            ensure!(
                w4_policy.uses_gptq_recipe(),
                "only GPTQ policies can use pre-calibrated weights"
            );
            let expected_sha = w4_policy
                .weights_artifact_sha256
                .as_deref()
                .context("GPTQ installation requires weights_artifact_sha256")?;
            let loaded =
                crate::model::w4_artifact::W4WeightArtifact::load(path, Some(expected_sha))?;
            loaded.validate_policy(w4_policy, &self.config)?;
            loaded.validate_provenance(
                Some(&self.model_sha256),
                self.config_sha256.as_deref(),
                self.tokenizer_sha256.as_deref(),
            )?;
            Some(loaded)
        } else {
            ensure!(
                !w4_policy.uses_gptq_recipe(),
                "W4 GPTQ policy '{}' requires a pre-calibrated .w4bin artifact (set weights_artifact in policy JSON or pass --w4-weights <PATH>)",
                w4_policy.name
            );
            None
        };
        let need_fp8 = w4_policy.count_fp8_sites();
        if need_fp8 > 0 {
            ensure!(
                fp8_policy_opt.is_some(),
                "W4 policy '{}' assigns {need_fp8} site(s) to fp8_e4m3, which requires a calibrated FP8 policy (--fp8-policy)",
                w4_policy.name
            );
        }

        if !self.w4_sm120 {
            self.precision_policy.w4_dequant_prefill_threshold = 32;
        }
        // Disable the previous decode policy before touching any of its banks.
        self.w4_enabled = false;
        self.decode_fp8_enabled = false;
        self.precision_policy.decode = DomainPrecisionConfig::bf16_reference();
        // Invalidate any cached CUDA Graphs before mutating weights.
        self.w4_generation = self.w4_generation.wrapping_add(1);

        // Only load/validate FP8 bank when the W4 policy explicitly assigns FP8 sites.
        let mut enabled_fp8 = 0usize;
        if need_fp8 > 0
            && let Some(fp8_base) = fp8_policy_opt
        {
            let mut filtered = fp8_base.clone();
            for site in &mut filtered.sites {
                let assigned = w4_policy
                    .site_assignments
                    .get(&site.site)
                    .copied()
                    .unwrap_or(W4SitePrecision::Bf16);
                site.enabled = assigned == W4SitePrecision::Fp8E4m3 && site.enabled;
            }
            enabled_fp8 = self.install_fp8_policy_for_bank(
                runtime,
                &filtered,
                ActiveFp8Bank::Decode,
                Fp8ExecutionDomain::DecodeOnly,
                require_fp8_v2_provenance,
                1,
            )?;
            ensure!(
                enabled_fp8 == need_fp8,
                "W4 policy '{}' requested {need_fp8} FP8 site(s) but supplied FP8 policy only enabled {enabled_fp8}",
                w4_policy.name
            );
        } else {
            // Clear any previously installed decode FP8 weights on 0-FP8 W4 policies.
            self.weights.lm_head_decode_fp8 = None;
            self.weights.for_each_body_linear(|w| w.decode_fp8 = None);
        }

        let drop_bf16 = residency_mode == W4ResidencyMode::CompressedDeployment;
        let use_mse_clip = w4_policy.mse_clip_grid > 1;
        let mut enabled_w4 = 0usize;
        let mut dropped_bf16_bytes = 0usize;

        let upload_result: Result<()> = (|| {
            for (layer_idx, layer) in self.weights.layers.iter_mut().enumerate() {
                let mut apply = |site_name: String, weight: &mut LinearWeight| -> Result<()> {
                    let g = w4_policy
                        .site_assignments
                        .get(&site_name)
                        .copied()
                        .and_then(W4SitePrecision::w4_group_size);
                    let pre = if g.is_some() {
                        if let Some(art) = precalibrated_artifact.as_ref() {
                            Some(art.sites.get(&site_name).with_context(|| {
                                format!(
                                    "W4 artifact is missing calibrated weights for site '{site_name}'"
                                )
                            })?)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    enabled_w4 += install_linear_w4_asym(runtime, weight, g, use_mse_clip, pre)?;
                    Ok(())
                };
                apply(
                    format!("layers.{layer_idx}.mlp.gate_up"),
                    &mut layer.feed_forward.gate_up,
                )?;
                apply(
                    format!("layers.{layer_idx}.mlp.down"),
                    &mut layer.feed_forward.down,
                )?;
                match &mut layer.operator {
                    OperatorWeights::Conv(c) => {
                        apply(format!("layers.{layer_idx}.conv.input"), &mut c.input)?;
                        apply(format!("layers.{layer_idx}.conv.output"), &mut c.output)?;
                    }
                    OperatorWeights::Attention(a) => {
                        apply(format!("layers.{layer_idx}.attention.query"), &mut a.query)?;
                        apply(format!("layers.{layer_idx}.attention.key"), &mut a.key)?;
                        apply(format!("layers.{layer_idx}.attention.value"), &mut a.value)?;
                        apply(
                            format!("layers.{layer_idx}.attention.output"),
                            &mut a.output,
                        )?;
                    }
                }
            }
            let lm_g = w4_policy
                .site_assignments
                .get("lm_head")
                .copied()
                .and_then(W4SitePrecision::w4_group_size);
            let lm_pre =
                if lm_g.is_some() {
                    if let Some(art) = precalibrated_artifact.as_ref() {
                        Some(art.sites.get("lm_head").context(
                            "W4 artifact is missing calibrated weights for site 'lm_head'",
                        )?)
                    } else {
                        None
                    }
                } else {
                    None
                };
            enabled_w4 +=
                install_lm_head_w4_asym(runtime, &mut self.weights, lm_g, use_mse_clip, lm_pre)?;
            runtime.synchronize()?;
            Ok(())
        })();
        if let Err(err) = upload_result {
            // Roll back any partially uploaded W4/decode-FP8 tensors so a failed
            // install leaves zero leaked VRAM and a clean BF16 reference model.
            self.weights.lm_head_w4_asym = None;
            self.weights.lm_head_decode_fp8 = None;
            self.weights.for_each_body_linear(|w| {
                w.w4_asym = None;
                w.decode_fp8 = None;
            });
            return Err(err);
        }

        // Only discard source tensors after every upload has completed. An error
        // during installation must leave the BF16 reference fully executable.
        if drop_bf16 {
            self.weights.for_each_body_linear(|w| {
                if w.w4_asym.is_some()
                    && let Some(source) = w.bf16.take()
                {
                    dropped_bf16_bytes += source.numel() * std::mem::size_of::<bf16>();
                }
            });
        }
        self.w4_enabled = enabled_w4 > 0;
        self.w4_compressed_residency = enabled_w4 > 0 && drop_bf16;
        self.w4_generation = self.w4_generation.wrapping_add(1);
        self.decode_fp8_enabled = enabled_fp8 > 0;
        self.maximum_fp8_batch = 16;

        let decode_act_q = if enabled_fp8 > 0 {
            fp8_policy_opt
                .map(Fp8PrecisionPolicy::effective_activation_quantization)
                .unwrap_or(crate::precision::ActivationQuantization::StaticTensorwideE4M3)
        } else {
            crate::precision::ActivationQuantization::Bf16
        };

        self.precision_policy.decode = DomainPrecisionConfig {
            weight_precision: WeightPrecision::SelectiveW4A16Asym,
            activation_quantization: decode_act_q,
            min_batch_tokens: 1,
            max_batch_tokens: None,
            gemm_algorithm: GemmAlgorithmPolicy::AutotunedWithHysteresis,
        };
        if drop_bf16 {
            // Compressed deployment drops BF16 body copies, so W4 sites execute
            // via adaptive fused-W4 / scratch-dequant+BF16 across all phases while
            // never leaking decode-calibrated static FP8 into prefill/mixed.
            let w4_bf16_act = DomainPrecisionConfig {
                weight_precision: WeightPrecision::SelectiveW4A16Asym,
                activation_quantization: crate::precision::ActivationQuantization::Bf16,
                min_batch_tokens: 1,
                max_batch_tokens: None,
                gemm_algorithm: GemmAlgorithmPolicy::DefaultHeuristic,
            };
            self.precision_policy.prefill = w4_bf16_act;
            self.precision_policy.mixed = w4_bf16_act;
            self.precision_policy.speculative_verify = w4_bf16_act;
        }

        Ok(W4InstallSummary {
            policy_name: w4_policy.name.clone(),
            policy_class: w4_policy.policy_class.clone(),
            acceptance_tier: w4_policy.effective_acceptance_tier().to_string(),
            quality_warning: w4_policy.startup_warning(),
            w4_sites: enabled_w4,
            fp8_sites: enabled_fp8,
            bf16_sites: valid_sites.len().saturating_sub(enabled_w4 + enabled_fp8),
            residency_mode,
            dropped_bf16_bytes,
            resident_weight_bytes: self.resident_weight_bytes(),
        })
    }

    pub(crate) fn set_fused_rms_fp8_enabled(&mut self, enabled: bool) {
        self.fused_rms_fp8_enabled = enabled;
    }

    pub(crate) fn set_fused_swiglu_fp8_enabled(&mut self, enabled: bool) {
        self.fused_swiglu_fp8_enabled = enabled;
    }

    pub(crate) fn set_metadata_scratch_enabled(&mut self, enabled: bool) {
        self.metadata_scratch_enabled = enabled;
    }

    pub(crate) fn maximum_fp8_batch(&self) -> usize {
        self.maximum_fp8_batch
    }

    pub(crate) fn install_fp8_policy(
        &mut self,
        runtime: &CudaRuntime,
        policy: &Fp8PrecisionPolicy,
    ) -> Result<usize> {
        self.install_fp8_policy_with_provenance_gate(runtime, policy, false)
    }

    pub(crate) fn install_fp8_policy_with_provenance_gate(
        &mut self,
        runtime: &CudaRuntime,
        policy: &Fp8PrecisionPolicy,
        require_v2_provenance: bool,
    ) -> Result<usize> {
        ensure!(
            !self.w4_enabled,
            "reload BF16 weights before replacing W4 with FP8"
        );
        let enabled = self.install_fp8_policy_for_bank(
            runtime,
            policy,
            ActiveFp8Bank::Decode,
            Fp8ExecutionDomain::DecodeOnly,
            require_v2_provenance,
            1,
        )?;
        self.decode_fp8_enabled = enabled > 0;
        self.maximum_fp8_batch = 1;
        self.precision_policy.decode = if enabled > 0 {
            DomainPrecisionConfig {
                weight_precision: WeightPrecision::SelectiveFp8E4M3,
                activation_quantization: policy.effective_activation_quantization(),
                min_batch_tokens: 1,
                max_batch_tokens: None,
                gemm_algorithm: GemmAlgorithmPolicy::AutotunedWithHysteresis,
            }
        } else {
            DomainPrecisionConfig::bf16_reference()
        };
        Ok(enabled)
    }

    #[allow(dead_code)]
    pub(crate) fn install_prefill_fp8_policy(
        &mut self,
        runtime: &CudaRuntime,
        policy: &Fp8PrecisionPolicy,
        require_v2_provenance: bool,
        min_prefill_tokens: usize,
        enable_mixed: bool,
    ) -> Result<usize> {
        let expected_domain = if enable_mixed {
            Fp8ExecutionDomain::PrefillAndMixed
        } else {
            Fp8ExecutionDomain::PrefillOnly
        };
        let enabled = self.install_fp8_policy_for_bank(
            runtime,
            policy,
            ActiveFp8Bank::Prefill,
            expected_domain,
            require_v2_provenance,
            min_prefill_tokens.max(128),
        )?;
        let cfg = if enabled > 0 {
            DomainPrecisionConfig {
                weight_precision: WeightPrecision::SelectiveFp8E4M3,
                activation_quantization: policy.effective_activation_quantization(),
                min_batch_tokens: min_prefill_tokens.max(1),
                max_batch_tokens: None,
                gemm_algorithm: GemmAlgorithmPolicy::AutotunedWithHysteresis,
            }
        } else {
            DomainPrecisionConfig::bf16_reference()
        };
        self.precision_policy.prefill = cfg;
        self.precision_policy.mixed = if enable_mixed {
            cfg
        } else {
            DomainPrecisionConfig::bf16_reference()
        };
        Ok(enabled)
    }

    /// Installs native Blackwell MXFP8 Block-32 (`VEC32_UE8M0`) weights for prefill
    /// (and optionally mixed execution) on sites matching `include_site`.
    /// Requires compute capability >= 12.0 (SM120 Blackwell).
    #[allow(dead_code)]
    pub(crate) fn install_prefill_mxfp8(
        &mut self,
        runtime: &CudaRuntime,
        min_prefill_tokens: usize,
        enable_mixed: bool,
        include_site: impl Fn(&str) -> bool,
    ) -> Result<usize> {
        let (major, _minor) = runtime.compute_capability()?;
        ensure!(
            major >= 12,
            "MXFP8 Block-32 requires Blackwell SM >= 12.0, active GPU major={major}"
        );
        self.fp8_generation = self.fp8_generation.wrapping_add(1);
        let mut enabled = 0usize;
        for (layer, weights) in self.weights.layers.iter_mut().enumerate() {
            weights.feed_forward.gate_up.prefill_fp8 = None;
            weights.feed_forward.down.prefill_fp8 = None;
            enabled += install_linear_mxfp8(
                runtime,
                &mut weights.feed_forward.gate_up,
                include_site(&format!("layers.{layer}.mlp.gate_up")),
            )?;
            enabled += install_linear_mxfp8(
                runtime,
                &mut weights.feed_forward.down,
                include_site(&format!("layers.{layer}.mlp.down")),
            )?;
            match &mut weights.operator {
                OperatorWeights::Conv(conv) => {
                    conv.input.prefill_fp8 = None;
                    conv.output.prefill_fp8 = None;
                    enabled += install_linear_mxfp8(
                        runtime,
                        &mut conv.input,
                        include_site(&format!("layers.{layer}.conv.input")),
                    )?;
                    enabled += install_linear_mxfp8(
                        runtime,
                        &mut conv.output,
                        include_site(&format!("layers.{layer}.conv.output")),
                    )?;
                }
                OperatorWeights::Attention(attention) => {
                    for (name, weight) in [
                        ("query", &mut attention.query),
                        ("key", &mut attention.key),
                        ("value", &mut attention.value),
                        ("output", &mut attention.output),
                    ] {
                        weight.prefill_fp8 = None;
                        enabled += install_linear_mxfp8(
                            runtime,
                            weight,
                            include_site(&format!("layers.{layer}.attention.{name}")),
                        )?;
                    }
                }
            }
        }
        self.weights.lm_head_prefill_fp8 = None;
        let cfg = if enabled > 0 {
            DomainPrecisionConfig {
                weight_precision: WeightPrecision::SelectiveMxfp8Block32,
                activation_quantization:
                    crate::precision::ActivationQuantization::DynamicMxfp8Block32,
                min_batch_tokens: min_prefill_tokens.max(1),
                max_batch_tokens: None,
                gemm_algorithm: GemmAlgorithmPolicy::AutotunedWithHysteresis,
            }
        } else {
            DomainPrecisionConfig::bf16_reference()
        };
        self.precision_policy.prefill = cfg;
        self.precision_policy.mixed = if enable_mixed {
            cfg
        } else {
            DomainPrecisionConfig::bf16_reference()
        };
        self.fp8_generation = self.fp8_generation.wrapping_add(1);
        Ok(enabled)
    }

    /// Shares the already-installed decode FP8 weights (`Arc<Tensor<u8>>`, +0 MiB VRAM)
    /// into the prefill/mixed bank using zero-sync dynamic tensorwide E4M3 activation scaling.
    pub(crate) fn enable_prefill_fp8_frontier_from_decode(
        &mut self,
        min_prefill_tokens: usize,
        enable_mixed: bool,
    ) -> Result<usize> {
        ensure!(
            self.weights.has_fp8_weights_for_bank(ActiveFp8Bank::Decode),
            "fp8-frontier prefill requires an installed decode FP8 policy"
        );
        self.fp8_generation = self.fp8_generation.wrapping_add(1);
        let mut enabled = 0usize;
        let mut copy_slot = |w: &mut LinearWeight| {
            w.prefill_mxfp8 = None;
            w.prefill_fp8 = w.decode_fp8.as_ref().map(|d| Fp8LinearWeight {
                data: std::sync::Arc::clone(&d.data),
                activation_scale: d.activation_scale,
                weight_scale: d.weight_scale,
            });
            if w.prefill_fp8.is_some() {
                enabled += 1;
            }
        };
        for layer in &mut self.weights.layers {
            copy_slot(&mut layer.feed_forward.gate_up);
            copy_slot(&mut layer.feed_forward.down);
            match &mut layer.operator {
                OperatorWeights::Conv(conv) => {
                    copy_slot(&mut conv.input);
                    copy_slot(&mut conv.output);
                }
                OperatorWeights::Attention(attn) => {
                    copy_slot(&mut attn.query);
                    copy_slot(&mut attn.key);
                    copy_slot(&mut attn.value);
                    copy_slot(&mut attn.output);
                }
            }
        }
        self.weights.lm_head_prefill_fp8 = None;
        let cfg = DomainPrecisionConfig {
            weight_precision: WeightPrecision::SelectiveFp8E4M3,
            activation_quantization:
                crate::precision::ActivationQuantization::DynamicTensorwideE4M3,
            min_batch_tokens: min_prefill_tokens.max(1),
            max_batch_tokens: None,
            gemm_algorithm: GemmAlgorithmPolicy::AutotunedWithHysteresis,
        };
        self.precision_policy.prefill = cfg;
        self.precision_policy.mixed = if enable_mixed {
            cfg
        } else {
            DomainPrecisionConfig::bf16_reference()
        };
        self.fp8_generation = self.fp8_generation.wrapping_add(1);
        Ok(enabled)
    }

    #[allow(dead_code)]
    pub(crate) fn clear_prefill_precision(&mut self) {
        self.fp8_generation = self.fp8_generation.wrapping_add(1);
        for layer in &mut self.weights.layers {
            layer.feed_forward.gate_up.prefill_fp8 = None;
            layer.feed_forward.gate_up.prefill_mxfp8 = None;
            layer.feed_forward.down.prefill_fp8 = None;
            layer.feed_forward.down.prefill_mxfp8 = None;
            match &mut layer.operator {
                OperatorWeights::Conv(conv) => {
                    conv.input.prefill_fp8 = None;
                    conv.input.prefill_mxfp8 = None;
                    conv.output.prefill_fp8 = None;
                    conv.output.prefill_mxfp8 = None;
                }
                OperatorWeights::Attention(attn) => {
                    for w in [
                        &mut attn.query,
                        &mut attn.key,
                        &mut attn.value,
                        &mut attn.output,
                    ] {
                        w.prefill_fp8 = None;
                        w.prefill_mxfp8 = None;
                    }
                }
            }
        }
        self.weights.lm_head_prefill_fp8 = None;
        self.precision_policy.prefill = DomainPrecisionConfig::bf16_reference();
        self.precision_policy.mixed = DomainPrecisionConfig::bf16_reference();
        self.fp8_generation = self.fp8_generation.wrapping_add(1);
    }

    #[allow(dead_code)]
    pub(crate) fn set_prefill_fp8_enabled(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled
                || self
                    .weights
                    .has_fp8_weights_for_bank(ActiveFp8Bank::Prefill),
            "cannot enable FP8 prefill before installing a prefill FP8 policy"
        );
        self.precision_policy.prefill.weight_precision = if enabled {
            WeightPrecision::SelectiveFp8E4M3
        } else {
            WeightPrecision::Bf16
        };
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn set_mixed_fp8_enabled(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled
                || self
                    .weights
                    .has_fp8_weights_for_bank(ActiveFp8Bank::Prefill),
            "cannot enable mixed FP8 before installing a prefill/mixed FP8 policy"
        );
        self.precision_policy.mixed.weight_precision = if enabled {
            WeightPrecision::SelectiveFp8E4M3
        } else {
            WeightPrecision::Bf16
        };
        Ok(())
    }

    fn install_fp8_policy_for_bank(
        &mut self,
        runtime: &CudaRuntime,
        policy: &Fp8PrecisionPolicy,
        bank: ActiveFp8Bank,
        expected_domain: Fp8ExecutionDomain,
        require_v2_provenance: bool,
        prepare_m: usize,
    ) -> Result<usize> {
        let (major, minor) = runtime.compute_capability()?;
        ensure!(
            major > 8 || (major == 8 && minor >= 9),
            "FP8 E4M3 requires GPU compute capability >= 8.9, active GPU is {major}.{minor}"
        );
        let cc_str = format!("{major}.{minor}");
        let valid_sites = self.config.valid_fp8_site_names();
        let expected_cfg_hash =
            (!self.config.config_sha256.is_empty()).then_some(self.config.config_sha256.as_str());
        policy.validate_for_domain(
            expected_domain,
            &valid_sites,
            crate::precision::Fp8ExpectedProvenance {
                model_sha256: (!self.model_sha256.is_empty()).then_some(self.model_sha256.as_str()),
                config_sha256: expected_cfg_hash,
                tokenizer_sha256: self.tokenizer_sha256.as_deref(),
                gpu_compute_capability: Some(&cc_str),
            },
            require_v2_provenance,
        )?;
        // Bump generation BEFORE mutating any layer weight buffer so a mid-way
        // allocation failure can never leave stale CUDA Graph bindings pointing
        // to freed/replaced FP8 device addresses.
        self.fp8_generation = self.fp8_generation.wrapping_add(1);
        if bank == ActiveFp8Bank::Decode {
            self.decode_fp8_enabled = false;
            self.precision_policy.decode = DomainPrecisionConfig::bf16_reference();
        } else {
            self.precision_policy.prefill = DomainPrecisionConfig::bf16_reference();
            self.precision_policy.mixed = DomainPrecisionConfig::bf16_reference();
        }
        let mut by_site = HashMap::with_capacity(policy.sites.len());
        for site in &policy.sites {
            by_site.insert(site.site.as_str(), site);
        }
        let mut enabled = 0usize;
        for (layer, weights) in self.weights.layers.iter_mut().enumerate() {
            enabled += install_linear_fp8_bank(
                runtime,
                &mut weights.feed_forward.gate_up,
                bank,
                by_site
                    .get(format!("layers.{layer}.mlp.gate_up").as_str())
                    .copied(),
                prepare_m,
            )?;
            enabled += install_linear_fp8_bank(
                runtime,
                &mut weights.feed_forward.down,
                bank,
                by_site
                    .get(format!("layers.{layer}.mlp.down").as_str())
                    .copied(),
                prepare_m,
            )?;
            match &mut weights.operator {
                OperatorWeights::Conv(conv) => {
                    enabled += install_linear_fp8_bank(
                        runtime,
                        &mut conv.input,
                        bank,
                        by_site
                            .get(format!("layers.{layer}.conv.input").as_str())
                            .copied(),
                        prepare_m,
                    )?;
                    enabled += install_linear_fp8_bank(
                        runtime,
                        &mut conv.output,
                        bank,
                        by_site
                            .get(format!("layers.{layer}.conv.output").as_str())
                            .copied(),
                        prepare_m,
                    )?;
                }
                OperatorWeights::Attention(attention) => {
                    for (name, weight) in [
                        ("query", &mut attention.query),
                        ("key", &mut attention.key),
                        ("value", &mut attention.value),
                        ("output", &mut attention.output),
                    ] {
                        enabled += install_linear_fp8_bank(
                            runtime,
                            weight,
                            bank,
                            by_site
                                .get(format!("layers.{layer}.attention.{name}").as_str())
                                .copied(),
                            prepare_m,
                        )?;
                    }
                }
            }
        }
        enabled += install_lm_head_fp8_bank(
            runtime,
            &mut self.weights,
            bank,
            by_site.get("lm_head").copied(),
            prepare_m.min(1),
        )?;
        self.fp8_generation = self.fp8_generation.wrapping_add(1);
        Ok(enabled)
    }

    pub(crate) fn prepare_batched_fp8(
        &mut self,
        runtime: &CudaRuntime,
        maximum_batch: usize,
    ) -> Result<()> {
        ensure!(maximum_batch > 0, "FP8 batch limit must be positive");
        ensure!(
            self.has_installed_fp8_weights(),
            "cannot prepare batched FP8 without installed weights"
        );
        for batch in 1..=maximum_batch {
            for layer in &self.weights.layers {
                for weight in [&layer.feed_forward.gate_up, &layer.feed_forward.down] {
                    if weight.decode_fp8.is_some() {
                        runtime.blaslt().prepare_linear_fp8(
                            batch,
                            weight.dims()[0],
                            weight.dims()[1],
                            Fp8ScaleMode::Tensorwide,
                        )?;
                    }
                }
                match &layer.operator {
                    OperatorWeights::Conv(conv) => {
                        for weight in [&conv.input, &conv.output] {
                            if weight.decode_fp8.is_some() {
                                runtime.blaslt().prepare_linear_fp8(
                                    batch,
                                    weight.dims()[0],
                                    weight.dims()[1],
                                    Fp8ScaleMode::Tensorwide,
                                )?;
                            }
                        }
                    }
                    OperatorWeights::Attention(attention) => {
                        for weight in [
                            &attention.query,
                            &attention.key,
                            &attention.value,
                            &attention.output,
                        ] {
                            if weight.decode_fp8.is_some() {
                                runtime.blaslt().prepare_linear_fp8(
                                    batch,
                                    weight.dims()[0],
                                    weight.dims()[1],
                                    Fp8ScaleMode::Tensorwide,
                                )?;
                            }
                        }
                    }
                }
            }
            if self.weights.lm_head_decode_fp8.is_some() {
                runtime.blaslt().prepare_linear_fp8(
                    batch,
                    self.weights.embedding.dims()[0],
                    self.weights.embedding.dims()[1],
                    Fp8ScaleMode::Tensorwide,
                )?;
            }
        }
        self.maximum_fp8_batch = maximum_batch;
        self.precision_policy.decode.max_batch_tokens = Some(maximum_batch);
        Ok(())
    }

    pub(crate) fn restrict_fp8_batch(&mut self, maximum_batch: usize) -> Result<()> {
        ensure!(maximum_batch > 0, "FP8 batch limit must be positive");
        ensure!(
            maximum_batch <= self.maximum_fp8_batch,
            "FP8 batch limit was not prepared"
        );
        self.maximum_fp8_batch = maximum_batch;
        self.precision_policy.decode.max_batch_tokens = Some(maximum_batch);
        Ok(())
    }

    pub(crate) fn set_decode_fp8_enabled(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || self.has_installed_fp8_weights(),
            "cannot enable FP8 decode before installing a policy"
        );
        self.decode_fp8_enabled = enabled;
        self.precision_policy.decode.weight_precision = if enabled {
            WeightPrecision::SelectiveFp8E4M3
        } else {
            WeightPrecision::Bf16
        };
        Ok(())
    }

    fn has_installed_fp8_weights(&self) -> bool {
        self.weights.has_fp8_weights_for_bank(ActiveFp8Bank::Decode)
    }

    pub fn new_cache(
        &self,
        runtime: &CudaRuntime,
        capacity: usize,
        page_size: KvPageSize,
    ) -> Result<ModelCache> {
        ModelCache::new(runtime, &self.config, capacity, page_size)
    }

    pub fn new_cache_with_precision(
        &self,
        runtime: &CudaRuntime,
        capacity: usize,
        page_size: KvPageSize,
        kv_precision: KvPrecision,
    ) -> Result<ModelCache> {
        ModelCache::new_with_precision(runtime, &self.config, capacity, page_size, kv_precision)
    }

    pub fn new_batch_cache(
        &self,
        runtime: &CudaRuntime,
        request_slots: usize,
        maximum_batch_tokens: usize,
        physical_pages: usize,
        page_size: KvPageSize,
    ) -> Result<BatchModelCache> {
        self.new_batch_cache_with_precision(
            runtime,
            request_slots,
            maximum_batch_tokens,
            physical_pages,
            page_size,
            KvPrecision::Bf16,
        )
    }

    pub fn new_batch_cache_with_precision(
        &self,
        runtime: &CudaRuntime,
        request_slots: usize,
        maximum_batch_tokens: usize,
        physical_pages: usize,
        page_size: KvPageSize,
        kv_precision: KvPrecision,
    ) -> Result<BatchModelCache> {
        let mut batches = Vec::with_capacity(request_slots.saturating_mul(12));
        batches.extend(1..=request_slots);
        let mut chunk = 1usize;
        while chunk <= maximum_batch_tokens {
            for decode in 0..=request_slots {
                let Some(batch) = decode.checked_add(chunk) else {
                    continue;
                };
                if batch <= maximum_batch_tokens {
                    batches.push(batch);
                }
            }
            let Some(next) = chunk.checked_mul(2) else {
                break;
            };
            chunk = next;
        }
        batches.sort_unstable();
        batches.dedup();
        for batch in batches {
            for (output, input) in [
                (6144, 2048),
                (2048, 2048),
                (8192, 2048),
                (16384, 2048),
                (2048, 8192),
                (512, 2048),
                (65536, 2048),
            ] {
                runtime.blaslt().prepare_linear_bf16(batch, output, input)?;
            }
        }
        BatchModelCache::new(
            runtime,
            &self.config,
            request_slots,
            maximum_batch_tokens,
            physical_pages,
            page_size,
            kv_precision,
        )
    }

    pub fn forward_logits(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
    ) -> Result<Tensor<bf16>> {
        self.forward_logits_instrumented(runtime, cache, token_ids, None, None, None)
    }

    pub(crate) fn forward_logits_profiled(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
        profile: Option<&mut ModelProfileRecorder>,
    ) -> Result<Tensor<bf16>> {
        self.forward_logits_instrumented(runtime, cache, token_ids, profile, None, None)
    }

    pub(crate) fn forward_logits_calibrated(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
        calibration: &mut CalibrationCollector,
    ) -> Result<Tensor<bf16>> {
        self.forward_logits_instrumented(runtime, cache, token_ids, None, Some(calibration), None)
    }

    pub(crate) fn forward_logits_captured(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
        capture: &mut HiddenCapture,
    ) -> Result<Tensor<bf16>> {
        self.forward_logits_instrumented(runtime, cache, token_ids, None, None, Some(capture))
    }

    pub(crate) fn forward_logits_speculative(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
    ) -> Result<(Tensor<bf16>, SpeculativeCheckpoint)> {
        ensure!(
            !token_ids.is_empty(),
            "model forward requires at least one token"
        );
        let num_tokens = token_ids.len();
        let start = cache.sequence_length;
        let next_sequence_length = start
            .checked_add(num_tokens)
            .context("model sequence length overflow")?;
        ensure!(
            next_sequence_length <= cache.capacity,
            "request needs {} cache slots but capacity is {}",
            next_sequence_length,
            cache.capacity
        );

        let precision = self.resolve_step_precision(ExecutionPhase::SpeculativeVerify, num_tokens);

        let fallback_metadata;
        let mut scratch = if self.metadata_scratch_enabled && num_tokens <= 16 {
            cache.metadata_scratch.take()
        } else {
            None
        };

        let (tokens, positions, slots) = if let Some(ref mut s) = scratch {
            s.positions_host.clear();
            s.slots_host.clear();
            for position in start..next_sequence_length {
                s.positions_host
                    .push(u32::try_from(position).context("position exceeds u32")?);
                s.slots_host
                    .push(i64::try_from(position).context("slot exceeds i64")?);
            }
            s.tokens.set_logical_shape(Shape::new([num_tokens]))?;
            s.positions.set_logical_shape(Shape::new([num_tokens]))?;
            s.slots.set_logical_shape(Shape::new([num_tokens]))?;
            runtime.upload_prefix(token_ids, &mut s.tokens)?;
            runtime.upload_prefix(&s.positions_host, &mut s.positions)?;
            runtime.upload_prefix(&s.slots_host, &mut s.slots)?;
            (&s.tokens, &s.positions, &s.slots)
        } else {
            let positions_host: Vec<u32> = (start..next_sequence_length)
                .map(|position| u32::try_from(position).context("position exceeds u32"))
                .collect::<Result<_>>()?;
            let slots_host: Vec<i64> = (start..next_sequence_length)
                .map(|slot| i64::try_from(slot).context("slot exceeds i64"))
                .collect::<Result<_>>()?;
            let t = runtime.upload(token_ids, Shape::new([num_tokens]))?;
            let p = runtime.upload(&positions_host, Shape::new([num_tokens]))?;
            let sl = runtime.upload(&slots_host, Shape::new([num_tokens]))?;
            fallback_metadata = (t, p, sl);
            (
                &fallback_metadata.0,
                &fallback_metadata.1,
                &fallback_metadata.2,
            )
        };

        let mut hidden = ops::embedding_bf16(runtime, tokens, &self.weights.embedding)?;
        let mut normalized = ops::rms_norm_bf16(
            runtime,
            &hidden,
            &self.weights.layers[0].operator_norm,
            self.config.norm_eps,
        )?;

        let mut conv_histories = Vec::new();
        let mut final_normalized_fp8 = None;

        for layer in 0..self.config.num_hidden_layers {
            let weights = &self.weights.layers[layer];
            let operator_output = match (&weights.operator, &mut cache.layers[layer]) {
                (OperatorWeights::Attention(operator), LayerCache::Attention(kv_cache)) => {
                    let (mut query, key, value) = (
                        linear_dispatch(runtime, &normalized, &operator.query, precision)?
                            .reshape(Shape::new([num_tokens, 32, 64]))?,
                        linear_dispatch(runtime, &normalized, &operator.key, precision)?
                            .reshape(Shape::new([num_tokens, 8, 64]))?,
                        linear_dispatch(runtime, &normalized, &operator.value, precision)?
                            .reshape(Shape::new([num_tokens, 8, 64]))?,
                    );

                    ops::qk_norm_rope_kv_write_decode_bf16(
                        runtime,
                        ops::QkPostprocessInput {
                            query: &mut query,
                            key: &key,
                            value: &value,
                            query_norm: &operator.query_norm,
                            key_norm: &operator.key_norm,
                            inv_freq: &self.inv_freq,
                            position_ids: positions,
                            slot_mapping: slots,
                            eps: self.config.norm_eps,
                        },
                        kv_cache,
                    )?;

                    let attended =
                        ops::paged_attention_fast_lfm2_bf16(runtime, &query, kv_cache, positions)?
                            .reshape(Shape::new([num_tokens, self.config.hidden_size]))?;
                    linear_dispatch(runtime, &attended, &operator.output, precision)?
                }
                (OperatorWeights::Conv(operator), LayerCache::Conv(state)) => {
                    let projected =
                        linear_dispatch(runtime, &normalized, &operator.input, precision)?;
                    let mut history = runtime.alloc_bf16(Shape::new([
                        num_tokens,
                        self.config.hidden_size,
                        self.config.conv_l_cache - 1,
                    ]))?;
                    let mixed = ops::short_conv_lfm2_bf16_with_history(
                        runtime,
                        &projected,
                        &operator.convolution,
                        state,
                        &mut history,
                    )?;
                    conv_histories.push((layer, history));
                    linear_dispatch(runtime, &mixed, &operator.output, precision)?
                }
                _ => anyhow::bail!("model/cache layer type mismatch at layer {layer}"),
            };

            let static_fp8 = precision.activation_quantization
                == crate::precision::ActivationQuantization::StaticTensorwideE4M3;
            let gate_up_fp8_opt = if self.fused_rms_fp8_enabled && static_fp8 {
                weights
                    .feed_forward
                    .gate_up
                    .fp8_for_bank(precision.fp8_bank)
            } else {
                None
            };

            let (post_operator, ffn_input_bf16, ffn_input_fp8) =
                if let Some(gate_up_fp8) = gate_up_fp8_opt {
                    let mut post_operator = runtime.alloc_bf16(hidden.shape().clone())?;
                    let mut ffn_input_fp8 = runtime.alloc_fp8(hidden.shape().clone())?;
                    ops::residual_rms_norm_bf16_to_e4m3_into(
                        runtime,
                        ops::FusedResidualRmsNormFp8Args {
                            residual: &hidden,
                            update: &operator_output,
                            weight: &weights.ffn_norm,
                            eps: self.config.norm_eps,
                            quant_scale: gate_up_fp8.activation_scale.quantize_multiplier,
                            residual_out: &mut post_operator,
                            normalized_fp8_out: &mut ffn_input_fp8,
                        },
                    )?;
                    (post_operator, None, Some(ffn_input_fp8))
                } else {
                    let (post_operator, ffn_input) = ops::residual_rms_norm_bf16(
                        runtime,
                        &hidden,
                        &operator_output,
                        &weights.ffn_norm,
                        self.config.norm_eps,
                    )?;
                    (post_operator, Some(ffn_input), None)
                };

            let ffn_output = self.feed_forward(
                runtime,
                weights,
                ffn_input_bf16.as_ref(),
                ffn_input_fp8.as_ref(),
                LayerExecution {
                    profile: None,
                    calibration: None,
                    layer,
                    precision,
                },
            )?;

            let is_last_layer = layer + 1 == self.config.num_hidden_layers;
            let next_norm = if !is_last_layer {
                &self.weights.layers[layer + 1].operator_norm
            } else {
                &self.weights.final_norm
            };

            let lm_fp8_opt = if is_last_layer && self.fused_rms_fp8_enabled && static_fp8 {
                self.weights.lm_head_fp8_for_bank(precision.fp8_bank)
            } else {
                None
            };

            if let Some(lm_fp8) = lm_fp8_opt {
                let mut next_hidden = runtime.alloc_bf16(post_operator.shape().clone())?;
                let mut final_fp8 = runtime.alloc_fp8(post_operator.shape().clone())?;
                ops::residual_rms_norm_bf16_to_e4m3_into(
                    runtime,
                    ops::FusedResidualRmsNormFp8Args {
                        residual: &post_operator,
                        update: &ffn_output,
                        weight: next_norm,
                        eps: self.config.norm_eps,
                        quant_scale: lm_fp8.activation_scale.quantize_multiplier,
                        residual_out: &mut next_hidden,
                        normalized_fp8_out: &mut final_fp8,
                    },
                )?;
                hidden = next_hidden;
                final_normalized_fp8 = Some(final_fp8);
            } else {
                (hidden, normalized) = ops::residual_rms_norm_bf16(
                    runtime,
                    &post_operator,
                    &ffn_output,
                    next_norm,
                    self.config.norm_eps,
                )?;
            }
        }

        let logits = if precision.w4_enabled
            && let Some(w4) = self.weights.lm_head_w4_asym.as_ref()
        {
            ops::linear_w4_asym(
                runtime,
                &normalized,
                &w4.packed,
                &w4.scale_zeros,
                w4.n,
                w4.k,
                w4.group_size,
            )
        } else {
            match (
                self.weights.lm_head_fp8_for_bank(precision.fp8_bank),
                final_normalized_fp8.as_ref(),
            ) {
                (Some(fp8), Some(final_fp8)) => ops::linear_fp8_e4m3_from_fp8(
                    runtime,
                    final_fp8,
                    &fp8.data,
                    fp8.activation_scale,
                    fp8.weight_scale,
                ),
                (Some(fp8), None) => ops::linear_fp8_e4m3(
                    runtime,
                    &normalized,
                    &fp8.data,
                    fp8.activation_scale,
                    fp8.weight_scale,
                ),
                _ => ops::linear_bf16(runtime, &normalized, &self.weights.embedding),
            }
        }?;

        cache.sequence_length = next_sequence_length;
        if let Some(s) = scratch {
            cache.metadata_scratch = Some(s);
        }
        let checkpoint = SpeculativeCheckpoint {
            start_sequence_length: start,
            num_tokens,
            conv_histories,
        };
        Ok((logits, checkpoint))
    }

    pub(crate) fn rollback_speculative(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        checkpoint: SpeculativeCheckpoint,
        num_draft_accepted: usize,
    ) -> Result<()> {
        let valid_tokens = 1 + num_draft_accepted;
        ensure!(
            valid_tokens <= checkpoint.num_tokens,
            "cannot accept more tokens than evaluated: valid_tokens={}, num_tokens={}",
            valid_tokens,
            checkpoint.num_tokens
        );
        cache.sequence_length = checkpoint
            .start_sequence_length
            .checked_add(valid_tokens)
            .context("sequence length overflow during speculative rollback")?;

        if valid_tokens < checkpoint.num_tokens {
            let token_idx = valid_tokens - 1;
            for (layer, history) in checkpoint.conv_histories {
                if let LayerCache::Conv(state) = &mut cache.layers[layer] {
                    let elements = state.numel();
                    let source_start = token_idx * elements;
                    runtime.copy_bf16_range(&history, source_start, state, 0, elements)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn collect_calibration_weights(
        &self,
        runtime: &CudaRuntime,
        calibration: &mut CalibrationCollector,
    ) -> Result<()> {
        calibration.observe(
            runtime,
            "lm_head.weight",
            CalibrationTensorKind::Weight,
            &self.weights.embedding,
        )?;

        for (layer, weights) in self.weights.layers.iter().enumerate() {
            calibration.observe(
                runtime,
                format!("layers.{layer}.mlp.gate_up.weight"),
                CalibrationTensorKind::Weight,
                weights.feed_forward.gate_up.bf16_ref()?,
            )?;
            calibration.observe(
                runtime,
                format!("layers.{layer}.mlp.down.weight"),
                CalibrationTensorKind::Weight,
                weights.feed_forward.down.bf16_ref()?,
            )?;

            match &weights.operator {
                OperatorWeights::Attention(attention) => {
                    for (name, weight) in [
                        ("query", attention.query.bf16_ref()?),
                        ("key", attention.key.bf16_ref()?),
                        ("value", attention.value.bf16_ref()?),
                        ("output", attention.output.bf16_ref()?),
                    ] {
                        calibration.observe(
                            runtime,
                            format!("layers.{layer}.attention.{name}.weight"),
                            CalibrationTensorKind::Weight,
                            weight,
                        )?;
                    }
                }
                OperatorWeights::Conv(conv) => {
                    calibration.observe(
                        runtime,
                        format!("layers.{layer}.conv.input.weight"),
                        CalibrationTensorKind::Weight,
                        conv.input.bf16_ref()?,
                    )?;
                    calibration.observe(
                        runtime,
                        format!("layers.{layer}.conv.output.weight"),
                        CalibrationTensorKind::Weight,
                        conv.output.bf16_ref()?,
                    )?;
                }
            }
        }

        Ok(())
    }

    pub(crate) fn characterize_calibration_gemms(
        &self,
        runtime: &CudaRuntime,
        calibration: &CalibrationCollector,
    ) -> Result<Fp8GemmErrorReport> {
        let mut reports = Vec::with_capacity(77);

        for (layer, weights) in self.weights.layers.iter().enumerate() {
            for (operation, activation, weight_name, weight) in [
                (
                    "mlp.gate_up",
                    format!("layers.{layer}.mlp.gate_up.input"),
                    format!("layers.{layer}.mlp.gate_up.weight"),
                    weights.feed_forward.gate_up.bf16_ref()?,
                ),
                (
                    "mlp.down",
                    format!("layers.{layer}.mlp.down.input"),
                    format!("layers.{layer}.mlp.down.weight"),
                    weights.feed_forward.down.bf16_ref()?,
                ),
            ] {
                let site = format!("layers.{layer}.{operation}");
                eprintln!("characterizing real-checkpoint FP8 GEMM {site}");
                reports.push(characterize_gemm_site(
                    runtime,
                    calibration,
                    site,
                    &activation,
                    &weight_name,
                    weight,
                )?);
            }
        }

        eprintln!("characterizing real-checkpoint FP8 GEMM lm_head");
        reports.push(characterize_gemm_site(
            runtime,
            calibration,
            "lm_head".to_string(),
            "lm_head.input",
            "lm_head.weight",
            &self.weights.embedding,
        )?);

        for (layer, weights) in self.weights.layers.iter().enumerate() {
            match &weights.operator {
                OperatorWeights::Conv(conv) => {
                    for (operation, activation, weight_name, weight) in [
                        (
                            "conv.input",
                            format!("layers.{layer}.conv.input.input"),
                            format!("layers.{layer}.conv.input.weight"),
                            conv.input.bf16_ref()?,
                        ),
                        (
                            "conv.output",
                            format!("layers.{layer}.conv.output.input"),
                            format!("layers.{layer}.conv.output.weight"),
                            conv.output.bf16_ref()?,
                        ),
                    ] {
                        let site = format!("layers.{layer}.{operation}");
                        eprintln!("characterizing real-checkpoint FP8 GEMM {site}");
                        reports.push(characterize_gemm_site(
                            runtime,
                            calibration,
                            site,
                            &activation,
                            &weight_name,
                            weight,
                        )?);
                    }
                }
                OperatorWeights::Attention(attention) => {
                    let activation = format!("layers.{layer}.attention.qkv.input");
                    for (operation, weight_name, weight) in [
                        ("query", "query", attention.query.bf16_ref()?),
                        ("key", "key", attention.key.bf16_ref()?),
                        ("value", "value", attention.value.bf16_ref()?),
                    ] {
                        let site = format!("layers.{layer}.attention.{operation}");
                        let weight_name = format!("layers.{layer}.attention.{weight_name}.weight");
                        eprintln!("characterizing real-checkpoint FP8 GEMM {site}");
                        reports.push(characterize_gemm_site(
                            runtime,
                            calibration,
                            site,
                            &activation,
                            &weight_name,
                            weight,
                        )?);
                    }
                    let site = format!("layers.{layer}.attention.output");
                    let output_activation = format!("layers.{layer}.attention.output.input");
                    let output_weight = format!("layers.{layer}.attention.output.weight");
                    eprintln!("characterizing real-checkpoint FP8 GEMM {site}");
                    reports.push(characterize_gemm_site(
                        runtime,
                        calibration,
                        site,
                        &output_activation,
                        &output_weight,
                        attention.output.bf16_ref()?,
                    )?);
                }
            }
        }

        ensure!(
            reports.len() == 77,
            "expected 77 characterized GEMM sites, got {}",
            reports.len()
        );
        Ok(Fp8GemmErrorReport::new(reports))
    }

    fn forward_logits_instrumented(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
        mut profile: Option<&mut ModelProfileRecorder>,
        mut calibration: Option<&mut CalibrationCollector>,
        mut capture: Option<&mut HiddenCapture>,
    ) -> Result<Tensor<bf16>> {
        ensure!(
            !token_ids.is_empty(),
            "model forward requires at least one token"
        );
        let next_sequence_length = cache
            .sequence_length
            .checked_add(token_ids.len())
            .context("model sequence length overflow")?;
        ensure!(
            next_sequence_length <= cache.capacity,
            "request needs {} cache slots but capacity is {}",
            next_sequence_length,
            cache.capacity
        );

        let num_tokens = token_ids.len();
        let start = cache.sequence_length;
        let contiguous_prefill = start == 0 && num_tokens > 1;
        let phase = if start > 0 && num_tokens == 1 {
            ExecutionPhase::PureDecode
        } else {
            ExecutionPhase::PurePrefill
        };
        let precision = self.resolve_step_precision(phase, num_tokens);
        let fallback_metadata;
        let mut scratch = if self.metadata_scratch_enabled && num_tokens <= 16 {
            cache.metadata_scratch.take()
        } else {
            None
        };

        let (tokens, positions, slots) = if let Some(ref mut s) = scratch {
            s.positions_host.clear();
            s.slots_host.clear();
            for position in start..next_sequence_length {
                s.positions_host
                    .push(u32::try_from(position).context("position exceeds u32")?);
                s.slots_host
                    .push(i64::try_from(position).context("slot exceeds i64")?);
            }
            s.tokens.set_logical_shape(Shape::new([num_tokens]))?;
            s.positions.set_logical_shape(Shape::new([num_tokens]))?;
            s.slots.set_logical_shape(Shape::new([num_tokens]))?;
            runtime.upload_prefix(token_ids, &mut s.tokens)?;
            runtime.upload_prefix(&s.positions_host, &mut s.positions)?;
            runtime.upload_prefix(&s.slots_host, &mut s.slots)?;
            (&s.tokens, &s.positions, &s.slots)
        } else {
            let positions_host: Vec<u32> = (start..next_sequence_length)
                .map(|position| u32::try_from(position).context("position exceeds u32"))
                .collect::<Result<_>>()?;
            let slots_host: Vec<i64> = (start..next_sequence_length)
                .map(|slot| i64::try_from(slot).context("slot exceeds i64"))
                .collect::<Result<_>>()?;
            let t = runtime.upload(token_ids, Shape::new([num_tokens]))?;
            let p = runtime.upload(&positions_host, Shape::new([num_tokens]))?;
            let sl = runtime.upload(&slots_host, Shape::new([num_tokens]))?;
            fallback_metadata = (t, p, sl);
            (
                &fallback_metadata.0,
                &fallback_metadata.1,
                &fallback_metadata.2,
            )
        };

        let mut hidden = ops::embedding_bf16(runtime, tokens, &self.weights.embedding)?;
        let mut normalized = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::ResidualNorm,
            || {
                ops::rms_norm_bf16(
                    runtime,
                    &hidden,
                    &self.weights.layers[0].operator_norm,
                    self.config.norm_eps,
                )
            },
        )?;

        let mut final_normalized_fp8 = None;

        for layer in 0..self.config.num_hidden_layers {
            let weights = &self.weights.layers[layer];

            if let Some(calibration) = calibration.as_deref_mut() {
                let name = match &weights.operator {
                    OperatorWeights::Attention(_) => {
                        format!("layers.{layer}.attention.qkv.input")
                    }
                    OperatorWeights::Conv(_) => format!("layers.{layer}.conv.input.input"),
                };
                calibration.observe(
                    runtime,
                    name,
                    CalibrationTensorKind::Activation,
                    &normalized,
                )?;
            }

            let coarse = profile
                .as_deref()
                .is_some_and(|profile| profile.mode() == DecodeProfileMode::Coarse);
            let operator_output = match (&weights.operator, &mut cache.layers[layer]) {
                (OperatorWeights::Attention(operator), LayerCache::Attention(kv_cache)) => {
                    let step = AttentionStep {
                        cache: kv_cache,
                        slots,
                        positions,
                        contiguous_prefill,
                        context_tokens: next_sequence_length,
                    };
                    if coarse {
                        profiled(
                            runtime,
                            profile.as_deref_mut(),
                            ProfileRegion::Attention,
                            || {
                                self.attention(
                                    runtime,
                                    operator,
                                    &normalized,
                                    step,
                                    LayerExecution {
                                        profile: None,
                                        calibration: calibration.as_deref_mut(),
                                        layer,
                                        precision,
                                    },
                                )
                            },
                        )?
                    } else {
                        self.attention(
                            runtime,
                            operator,
                            &normalized,
                            step,
                            LayerExecution {
                                profile: profile.as_deref_mut(),
                                calibration: calibration.as_deref_mut(),
                                layer,
                                precision,
                            },
                        )?
                    }
                }
                (OperatorWeights::Conv(operator), LayerCache::Conv(state)) => {
                    if coarse {
                        profiled(runtime, profile.as_deref_mut(), ProfileRegion::Conv, || {
                            self.short_conv(
                                runtime,
                                operator,
                                &normalized,
                                state,
                                LayerExecution {
                                    profile: None,
                                    calibration: calibration.as_deref_mut(),
                                    layer,
                                    precision,
                                },
                            )
                        })?
                    } else {
                        self.short_conv(
                            runtime,
                            operator,
                            &normalized,
                            state,
                            LayerExecution {
                                profile: profile.as_deref_mut(),
                                calibration: calibration.as_deref_mut(),
                                layer,
                                precision,
                            },
                        )?
                    }
                }
                _ => anyhow::bail!("model/cache layer type mismatch at layer {layer}"),
            };

            let static_fp8 = precision.activation_quantization
                == crate::precision::ActivationQuantization::StaticTensorwideE4M3;
            let gate_up_fp8_opt = if self.fused_rms_fp8_enabled
                && static_fp8
                && calibration.is_none()
                && capture.is_none()
            {
                weights
                    .feed_forward
                    .gate_up
                    .fp8_for_bank(precision.fp8_bank)
            } else {
                None
            };

            let (post_operator, ffn_input_bf16, ffn_input_fp8) =
                if let Some(gate_up_fp8) = gate_up_fp8_opt {
                    let mut post_operator = runtime.alloc_bf16(hidden.shape().clone())?;
                    let mut ffn_input_fp8 = runtime.alloc_fp8(hidden.shape().clone())?;
                    profiled(
                        runtime,
                        profile.as_deref_mut(),
                        ProfileRegion::ResidualNorm,
                        || {
                            ops::residual_rms_norm_bf16_to_e4m3_into(
                                runtime,
                                ops::FusedResidualRmsNormFp8Args {
                                    residual: &hidden,
                                    update: &operator_output,
                                    weight: &weights.ffn_norm,
                                    eps: self.config.norm_eps,
                                    quant_scale: gate_up_fp8.activation_scale.quantize_multiplier,
                                    residual_out: &mut post_operator,
                                    normalized_fp8_out: &mut ffn_input_fp8,
                                },
                            )
                        },
                    )?;
                    (post_operator, None, Some(ffn_input_fp8))
                } else {
                    let (post_operator, ffn_input) = profiled(
                        runtime,
                        profile.as_deref_mut(),
                        ProfileRegion::ResidualNorm,
                        || {
                            ops::residual_rms_norm_bf16(
                                runtime,
                                &hidden,
                                &operator_output,
                                &weights.ffn_norm,
                                self.config.norm_eps,
                            )
                        },
                    )?;
                    (post_operator, Some(ffn_input), None)
                };

            if let Some(capture) = capture.as_deref_mut() {
                capture.observe_last_row(
                    runtime,
                    format!("layers.{layer}.post_mixer_residual"),
                    &post_operator,
                )?;
            }
            let ffn_output = if coarse {
                profiled(runtime, profile.as_deref_mut(), ProfileRegion::Mlp, || {
                    self.feed_forward(
                        runtime,
                        weights,
                        ffn_input_bf16.as_ref(),
                        ffn_input_fp8.as_ref(),
                        LayerExecution {
                            profile: None,
                            calibration: calibration.as_deref_mut(),
                            layer,
                            precision,
                        },
                    )
                })?
            } else {
                self.feed_forward(
                    runtime,
                    weights,
                    ffn_input_bf16.as_ref(),
                    ffn_input_fp8.as_ref(),
                    LayerExecution {
                        profile: profile.as_deref_mut(),
                        calibration: calibration.as_deref_mut(),
                        layer,
                        precision,
                    },
                )?
            };
            let is_last_layer = layer + 1 == self.config.num_hidden_layers;
            let next_norm = if !is_last_layer {
                &self.weights.layers[layer + 1].operator_norm
            } else {
                &self.weights.final_norm
            };

            let lm_fp8_opt = if is_last_layer
                && self.fused_rms_fp8_enabled
                && static_fp8
                && capture.is_none()
                && calibration.is_none()
            {
                self.weights.lm_head_fp8_for_bank(precision.fp8_bank)
            } else {
                None
            };

            if let Some(lm_fp8) = lm_fp8_opt {
                let mut next_hidden = runtime.alloc_bf16(post_operator.shape().clone())?;
                let mut final_fp8 = runtime.alloc_fp8(post_operator.shape().clone())?;
                profiled(
                    runtime,
                    profile.as_deref_mut(),
                    ProfileRegion::ResidualNorm,
                    || {
                        ops::residual_rms_norm_bf16_to_e4m3_into(
                            runtime,
                            ops::FusedResidualRmsNormFp8Args {
                                residual: &post_operator,
                                update: &ffn_output,
                                weight: next_norm,
                                eps: self.config.norm_eps,
                                quant_scale: lm_fp8.activation_scale.quantize_multiplier,
                                residual_out: &mut next_hidden,
                                normalized_fp8_out: &mut final_fp8,
                            },
                        )
                    },
                )?;
                hidden = next_hidden;
                final_normalized_fp8 = Some(final_fp8);
            } else {
                (hidden, normalized) = profiled(
                    runtime,
                    profile.as_deref_mut(),
                    ProfileRegion::ResidualNorm,
                    || {
                        ops::residual_rms_norm_bf16(
                            runtime,
                            &post_operator,
                            &ffn_output,
                            next_norm,
                            self.config.norm_eps,
                        )
                    },
                )?;
            }
            if let Some(capture) = capture.as_deref_mut() {
                capture.observe_last_row(
                    runtime,
                    format!("layers.{layer}.post_ffn_residual"),
                    &hidden,
                )?;
            }
        }

        if let Some(capture) = capture {
            capture.observe_last_row(runtime, "final_rms_norm", &normalized)?;
        }

        if let Some(calibration) = calibration {
            calibration.observe_last_row(runtime, "lm_head.input", &normalized)?;
        }
        let logits = profiled(runtime, profile, ProfileRegion::LmHead, || {
            if precision.w4_enabled
                && let Some(w4) = self.weights.lm_head_w4_asym.as_ref()
            {
                return ops::linear_last_row_w4_asym(
                    runtime,
                    &normalized,
                    &w4.packed,
                    &w4.scale_zeros,
                    w4.n,
                    w4.k,
                    w4.group_size,
                );
            }
            match (
                self.weights.lm_head_fp8_for_bank(precision.fp8_bank),
                final_normalized_fp8.as_ref(),
            ) {
                (Some(fp8), Some(final_fp8)) => ops::linear_fp8_e4m3_from_fp8(
                    runtime,
                    final_fp8,
                    &fp8.data,
                    fp8.activation_scale,
                    fp8.weight_scale,
                ),
                (Some(fp8), None) => ops::linear_last_row_fp8_e4m3(
                    runtime,
                    &normalized,
                    &fp8.data,
                    fp8.activation_scale,
                    fp8.weight_scale,
                ),
                _ => ops::linear_last_row_bf16(runtime, &normalized, &self.weights.embedding),
            }
        })?;
        cache.sequence_length = next_sequence_length;
        if let Some(s) = scratch {
            cache.metadata_scratch = Some(s);
        }
        Ok(logits)
    }

    fn short_conv(
        &self,
        runtime: &CudaRuntime,
        weights: &ConvWeights,
        normalized: &Tensor<bf16>,
        state: &mut Tensor<bf16>,
        execution: LayerExecution<'_>,
    ) -> Result<Tensor<bf16>> {
        let LayerExecution {
            mut profile,
            calibration,
            layer,
            precision,
        } = execution;
        let projected = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::ConvInProj,
            || linear_dispatch(runtime, normalized, &weights.input, precision),
        )?;
        let mixed = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::ConvKernel,
            || ops::short_conv_lfm2_bf16(runtime, &projected, &weights.convolution, state),
        )?;
        if let Some(calibration) = calibration {
            calibration.observe(
                runtime,
                format!("layers.{layer}.conv.output.input"),
                CalibrationTensorKind::Activation,
                &mixed,
            )?;
        }
        profiled(runtime, profile, ProfileRegion::ConvOutProj, || {
            linear_dispatch(runtime, &mixed, &weights.output, precision)
        })
    }

    fn feed_forward(
        &self,
        runtime: &CudaRuntime,
        weights: &LayerWeights,
        input_bf16: Option<&Tensor<bf16>>,
        input_fp8: Option<&Tensor<u8>>,
        execution: LayerExecution<'_>,
    ) -> Result<Tensor<bf16>> {
        let LayerExecution {
            mut profile,
            mut calibration,
            layer,
            precision,
        } = execution;
        if let (Some(calibration), Some(input)) = (calibration.as_deref_mut(), input_bf16) {
            calibration.observe(
                runtime,
                format!("layers.{layer}.mlp.gate_up.input"),
                CalibrationTensorKind::Activation,
                input,
            )?;
        }
        let gate_up = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::MlpGateUpGemm,
            || {
                linear_dispatch_input(
                    runtime,
                    input_bf16,
                    input_fp8,
                    &weights.feed_forward.gate_up,
                    precision,
                )
            },
        )?;

        let ffn_down_weight = &weights.feed_forward.down;
        let down_fp8_opt = if self.fused_swiglu_fp8_enabled
            && precision.activation_quantization
                == crate::precision::ActivationQuantization::StaticTensorwideE4M3
            && calibration.is_none()
        {
            ffn_down_weight.fp8_for_bank(precision.fp8_bank)
        } else {
            None
        };

        if let Some(fp8) = down_fp8_opt {
            let activated_fp8 = profiled(
                runtime,
                profile.as_deref_mut(),
                ProfileRegion::MlpSilu,
                || {
                    ops::silu_mul_packed_bf16_to_e4m3(
                        runtime,
                        &gate_up,
                        fp8.activation_scale.quantize_multiplier,
                    )
                },
            )?;
            profiled(runtime, profile, ProfileRegion::MlpDownGemm, || {
                ops::linear_fp8_e4m3_from_fp8(
                    runtime,
                    &activated_fp8,
                    &fp8.data,
                    fp8.activation_scale,
                    fp8.weight_scale,
                )
            })
        } else {
            let activated = profiled(
                runtime,
                profile.as_deref_mut(),
                ProfileRegion::MlpSilu,
                || ops::silu_mul_packed_bf16(runtime, &gate_up),
            )?;
            if let Some(calibration) = calibration {
                calibration.observe(
                    runtime,
                    format!("layers.{layer}.mlp.down.input"),
                    CalibrationTensorKind::Activation,
                    &activated,
                )?;
            }
            profiled(runtime, profile, ProfileRegion::MlpDownGemm, || {
                linear_dispatch(runtime, &activated, ffn_down_weight, precision)
            })
        }
    }

    fn attention(
        &self,
        runtime: &CudaRuntime,
        weights: &AttentionWeights,
        normalized: &Tensor<bf16>,
        step: AttentionStep<'_>,
        execution: LayerExecution<'_>,
    ) -> Result<Tensor<bf16>> {
        let AttentionStep {
            cache,
            slots,
            positions,
            contiguous_prefill,
            context_tokens,
        } = step;
        let LayerExecution {
            mut profile,
            calibration,
            layer,
            precision,
        } = execution;
        let num_tokens = normalized.dims()[0];
        let (mut query, mut key, value) = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::AttnQkvProj,
            || {
                Ok((
                    linear_dispatch(runtime, normalized, &weights.query, precision)?
                        .reshape(Shape::new([num_tokens, 32, 64]))?,
                    linear_dispatch(runtime, normalized, &weights.key, precision)?
                        .reshape(Shape::new([num_tokens, 8, 64]))?,
                    linear_dispatch(runtime, normalized, &weights.value, precision)?
                        .reshape(Shape::new([num_tokens, 8, 64]))?,
                ))
            },
        )?;

        profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::AttnPostprocess,
            || {
                if contiguous_prefill {
                    query = ops::rms_norm_bf16(
                        runtime,
                        &query,
                        &weights.query_norm,
                        self.config.norm_eps,
                    )?;
                    key =
                        ops::rms_norm_bf16(runtime, &key, &weights.key_norm, self.config.norm_eps)?;
                    ops::rope_qk_bf16_inplace(
                        runtime,
                        &mut query,
                        &mut key,
                        &self.inv_freq,
                        positions,
                    )?;
                    cache.write_lfm2(runtime, &key, &value, slots)
                } else if !cache.precision().is_fp8()
                    && ops::should_use_mok_one_kernel(cache.page_size().value(), context_tokens, 1)
                {
                    Ok(())
                } else {
                    ops::qk_norm_rope_kv_write_decode_bf16(
                        runtime,
                        ops::QkPostprocessInput {
                            query: &mut query,
                            key: &key,
                            value: &value,
                            query_norm: &weights.query_norm,
                            key_norm: &weights.key_norm,
                            inv_freq: &self.inv_freq,
                            position_ids: positions,
                            slot_mapping: slots,
                            eps: self.config.norm_eps,
                        },
                        cache,
                    )
                }
            },
        )?;
        let attended = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::AttnXqa,
            || {
                if contiguous_prefill {
                    ops::prefill_attention_lfm2_bf16(runtime, &query, &key, &value)
                } else if !cache.precision().is_fp8()
                    && ops::should_use_mok_one_kernel(cache.page_size().value(), context_tokens, 1)
                {
                    ops::fused_paged_attention_decode_lfm2_bf16(
                        runtime,
                        ops::FusedPagedAttentionInput {
                            attention: ops::FusedAttentionInput {
                                query_raw: &query,
                                key_raw: &key,
                                value_raw: &value,
                                query_norm: &weights.query_norm,
                                key_norm: &weights.key_norm,
                                inv_freq: &self.inv_freq,
                                position_ids: positions,
                                slot_mapping: slots,
                                eps: self.config.norm_eps,
                            },
                            cache,
                        },
                    )
                } else {
                    let splits = if num_tokens == 1 {
                        ops::splitk_decode_splits(1, context_tokens, cache.page_size().value())
                    } else {
                        1
                    };
                    if splits > 1 {
                        ops::paged_attention_splitk_lfm2_bf16(
                            runtime, &query, cache, positions, splits,
                        )
                    } else {
                        ops::paged_attention_fast_lfm2_bf16(runtime, &query, cache, positions)
                    }
                }
            },
        )?
        .reshape(Shape::new([num_tokens, self.config.hidden_size]))?;
        if let Some(calibration) = calibration {
            calibration.observe(
                runtime,
                format!("layers.{layer}.attention.output.input"),
                CalibrationTensorKind::Activation,
                &attended,
            )?;
        }
        profiled(runtime, profile, ProfileRegion::AttnOutProj, || {
            linear_dispatch(runtime, &attended, &weights.output, precision)
        })
    }
}

#[cfg(test)]
mod cuda_graph_dispatch_tests;
#[cfg(test)]
mod cuda_graph_production_tests;
#[cfg(test)]
mod m31_prefill_baseline_tests;
#[cfg(test)]
mod m33_prefill_precision_tests;
#[cfg(test)]
mod m34_persistent_prefill_tests;
#[cfg(test)]
mod m39_weight_inventory_tests;
#[cfg(test)]
mod m40_primitive_screening_tests;
#[cfg(test)]
mod m41_m42_sensitivity_and_policy_tests;
#[cfg(test)]
mod m43_m44_runtime_and_adaptive_tests;
#[cfg(test)]
mod m45_heldout_quality_tests;
#[cfg(test)]
mod m47_acceptance_tests;
#[cfg(test)]
mod m54_m55_gptq_tests;
#[cfg(test)]
mod m56_attention_kv_tests;
#[cfg(test)]
mod m57_execution_plan_tests;
#[cfg(test)]
mod numerical_audit_tests;
#[cfg(test)]
mod prefill_flash_production_tests;
#[cfg(test)]
mod ragged_flash_production_tests;
