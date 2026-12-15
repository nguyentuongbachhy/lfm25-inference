use std::collections::HashSet;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

const E4M3_MAX_FINITE: f32 = 448.0;

/// Logical execution phase of a forward step, independent of physical kernel topology.
///
/// Numerical precision policies are bound to `ExecutionPhase` rather than inferred
/// from raw matrix row count (`M`), preventing decode-calibrated policies from
/// silently affecting small pure-prefill batches, 1-token prefill tails, or mixed steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPhase {
    PurePrefill,
    PureDecode,
    MixedPrefillDecode,
    SpeculativeVerify,
}

/// Physical kernel topology of a prepared batch (orthogonal to logical `ExecutionPhase`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelTopology {
    /// Every segment has length 1 (decode-shaped kernels / CUDA Graphs eligible).
    DecodeSingleTokenPerSeq,
    /// Single segment starting at position 0 with `len > 1`.
    ContiguousPrefill,
    /// Multiple segments all starting at position 0.
    SegmentedColdPrefill,
    /// General ragged batch (chunked continuations, cached-prefix extensions, or mixed).
    HybridRagged,
}

/// Weight storage representation for linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightPrecision {
    #[default]
    Bf16,
    SelectiveFp8E4M3,
    SelectiveMxfp8Block32,
}

/// Activation quantization representation for linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationQuantization {
    #[default]
    Bf16,
    StaticTensorwideE4M3,
    DynamicTensorwideE4M3,
    DynamicMxfp8Block32,
}

/// cuBLASLt GEMM algorithm selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GemmAlgorithmPolicy {
    #[default]
    DefaultHeuristic,
    AutotunedWithHysteresis,
}

/// Execution domain to which a calibrated `Fp8PrecisionPolicy` is bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fp8ExecutionDomain {
    #[default]
    DecodeOnly,
    PrefillOnly,
    PrefillAndMixed,
    AllDomains,
}

/// Concrete FP8 weight bank selected for a resolved execution step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActiveFp8Bank {
    None,
    Decode,
    Prefill,
}

/// Resolved precision configuration for a single forward execution step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResolvedStepPrecision {
    pub phase: ExecutionPhase,
    pub fp8_bank: ActiveFp8Bank,
    pub activation_quantization: ActivationQuantization,
    pub gemm_algorithm: GemmAlgorithmPolicy,
}

impl ResolvedStepPrecision {
    #[inline]
    pub const fn bf16(phase: ExecutionPhase) -> Self {
        Self {
            phase,
            fp8_bank: ActiveFp8Bank::None,
            activation_quantization: ActivationQuantization::Bf16,
            gemm_algorithm: GemmAlgorithmPolicy::DefaultHeuristic,
        }
    }

    #[inline]
    pub const fn uses_fp8(self) -> bool {
        !matches!(self.fp8_bank, ActiveFp8Bank::None)
    }
}

/// Per-domain precision configuration separating weights, activations, batch bounds,
/// and GEMM algorithm selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainPrecisionConfig {
    pub weight_precision: WeightPrecision,
    pub activation_quantization: ActivationQuantization,
    pub min_batch_tokens: usize,
    pub max_batch_tokens: Option<usize>,
    pub gemm_algorithm: GemmAlgorithmPolicy,
}

impl DomainPrecisionConfig {
    pub const fn bf16_reference() -> Self {
        Self {
            weight_precision: WeightPrecision::Bf16,
            activation_quantization: ActivationQuantization::Bf16,
            min_batch_tokens: 1,
            max_batch_tokens: None,
            gemm_algorithm: GemmAlgorithmPolicy::DefaultHeuristic,
        }
    }

    #[inline]
    pub fn fp8_active_for(&self, token_count: usize) -> bool {
        matches!(
            self.weight_precision,
            WeightPrecision::SelectiveFp8E4M3 | WeightPrecision::SelectiveMxfp8Block32
        ) && self.activation_quantization != ActivationQuantization::Bf16
            && token_count >= self.min_batch_tokens
            && self.max_batch_tokens.is_none_or(|max| token_count <= max)
    }
}

/// Full execution-precision policy separating decode, prefill, mixed, speculative,
/// and KV-cache precision domains with an explicit BF16 reference fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionPrecisionPolicy {
    pub decode: DomainPrecisionConfig,
    pub prefill: DomainPrecisionConfig,
    pub mixed: DomainPrecisionConfig,
    pub speculative_verify: DomainPrecisionConfig,
    pub kv_fp8_enabled: bool,
}

impl Default for ExecutionPrecisionPolicy {
    fn default() -> Self {
        Self::bf16_reference()
    }
}

impl ExecutionPrecisionPolicy {
    pub const fn bf16_reference() -> Self {
        Self {
            decode: DomainPrecisionConfig::bf16_reference(),
            prefill: DomainPrecisionConfig::bf16_reference(),
            mixed: DomainPrecisionConfig::bf16_reference(),
            speculative_verify: DomainPrecisionConfig::bf16_reference(),
            kv_fp8_enabled: false,
        }
    }

    /// Resolves exact linear precision and FP8 weight bank for a step from its
    /// explicit logical `ExecutionPhase` and token count. Decode policies never
    /// bleed into `PurePrefill`, `MixedPrefillDecode`, or `SpeculativeVerify`.
    #[inline]
    pub fn resolve(&self, phase: ExecutionPhase, token_count: usize) -> ResolvedStepPrecision {
        match phase {
            ExecutionPhase::PureDecode => {
                if self.decode.fp8_active_for(token_count) {
                    ResolvedStepPrecision {
                        phase,
                        fp8_bank: ActiveFp8Bank::Decode,
                        activation_quantization: self.decode.activation_quantization,
                        gemm_algorithm: self.decode.gemm_algorithm,
                    }
                } else {
                    ResolvedStepPrecision::bf16(phase)
                }
            }
            ExecutionPhase::PurePrefill => {
                if self.prefill.fp8_active_for(token_count) {
                    ResolvedStepPrecision {
                        phase,
                        fp8_bank: ActiveFp8Bank::Prefill,
                        activation_quantization: self.prefill.activation_quantization,
                        gemm_algorithm: self.prefill.gemm_algorithm,
                    }
                } else {
                    ResolvedStepPrecision::bf16(phase)
                }
            }
            ExecutionPhase::MixedPrefillDecode => {
                if self.mixed.fp8_active_for(token_count) {
                    ResolvedStepPrecision {
                        phase,
                        fp8_bank: ActiveFp8Bank::Prefill,
                        activation_quantization: self.mixed.activation_quantization,
                        gemm_algorithm: self.mixed.gemm_algorithm,
                    }
                } else {
                    ResolvedStepPrecision::bf16(phase)
                }
            }
            ExecutionPhase::SpeculativeVerify => {
                if self.speculative_verify.fp8_active_for(token_count) {
                    ResolvedStepPrecision {
                        phase,
                        fp8_bank: ActiveFp8Bank::Decode,
                        activation_quantization: self.speculative_verify.activation_quantization,
                        gemm_algorithm: self.speculative_verify.gemm_algorithm,
                    }
                } else {
                    ResolvedStepPrecision::bf16(phase)
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleStrategy {
    Amax,
    P99_99,
    P99_9,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ScalarScale {
    pub clip_amax: f32,
    pub quantize_multiplier: f32,
    pub dequantize_multiplier: f32,
}

impl ScalarScale {
    pub fn validate(self, label: &str) -> Result<()> {
        ensure!(
            self.clip_amax.is_finite() && self.clip_amax > 0.0,
            "{label} clip_amax must be finite and positive, got {}",
            self.clip_amax
        );
        ensure!(
            self.quantize_multiplier.is_finite() && self.quantize_multiplier > 0.0,
            "{label} quantize_multiplier must be finite and positive, got {}",
            self.quantize_multiplier
        );
        ensure!(
            self.dequantize_multiplier.is_finite() && self.dequantize_multiplier > 0.0,
            "{label} dequantize_multiplier must be finite and positive, got {}",
            self.dequantize_multiplier
        );
        let product = self.quantize_multiplier * self.dequantize_multiplier;
        ensure!(
            (product - 1.0).abs() <= 1e-3,
            "{label} scale inconsistency: quantize_multiplier * dequantize_multiplier = {product}"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TensorwideE4m3ScaleCandidates {
    pub max: ScalarScale,
    pub p99: ScalarScale,
    pub p99_9: ScalarScale,
    pub p99_99: ScalarScale,
}

impl TensorwideE4m3ScaleCandidates {
    pub fn get(self, strategy: ScaleStrategy) -> ScalarScale {
        match strategy {
            ScaleStrategy::Amax => self.max,
            ScaleStrategy::P99_99 => self.p99_99,
            ScaleStrategy::P99_9 => self.p99_9,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefillPrecisionMode {
    #[default]
    Bf16,
    Fp8Frontier,
    Mxfp8Mlp,
    Mxfp8All,
}

impl PrefillPrecisionMode {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "bf16" => Ok(Self::Bf16),
            "fp8-frontier" | "fp8_frontier" => Ok(Self::Fp8Frontier),
            "mxfp8-mlp" | "mxfp8_mlp" => Ok(Self::Mxfp8Mlp),
            "mxfp8-all" | "mxfp8_all" => Ok(Self::Mxfp8All),
            other => anyhow::bail!(
                "unsupported prefill precision {other:?}; expected bf16, fp8-frontier, mxfp8-mlp, or mxfp8-all"
            ),
        }
    }

    pub fn from_env() -> Result<Self> {
        match std::env::var("LFM25_PREFILL_PRECISION") {
            Ok(v) => Self::parse(&v),
            Err(_) => Ok(Self::Bf16),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8Frontier => "fp8-frontier",
            Self::Mxfp8Mlp => "mxfp8-mlp",
            Self::Mxfp8All => "mxfp8-all",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fp8SitePolicy {
    pub site: String,
    pub enabled: bool,
    pub activation_strategy: ScaleStrategy,
    pub weight_strategy: ScaleStrategy,
    pub activation_scale: ScalarScale,
    pub weight_scale: ScalarScale,
    pub local_nrmse: f64,
    pub local_cosine: f64,
    pub expected_decode_saving_us: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Fp8PolicyProvenance {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_compute_capability: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_corpus_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_corpus_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_version: Option<String>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Fp8ExpectedProvenance<'a> {
    pub model_sha256: Option<&'a str>,
    pub config_sha256: Option<&'a str>,
    pub tokenizer_sha256: Option<&'a str>,
    pub gpu_compute_capability: Option<&'a str>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fp8PrecisionPolicy {
    pub schema_version: u32,
    pub name: String,
    pub source: String,
    pub decode_only: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution_domain: Option<Fp8ExecutionDomain>,
    #[serde(default)]
    pub activation_quantization: ActivationQuantization,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Fp8PolicyProvenance>,
    pub sites: Vec<Fp8SitePolicy>,
}

impl Fp8PrecisionPolicy {
    /// Returns the explicit execution domain bound to this policy, preserving
    /// backward compatibility with schema v1/v2 decode-only policies.
    pub fn effective_execution_domain(&self) -> Fp8ExecutionDomain {
        if let Some(domain) = self.execution_domain {
            domain
        } else if self.decode_only {
            Fp8ExecutionDomain::DecodeOnly
        } else {
            Fp8ExecutionDomain::PrefillAndMixed
        }
    }

    /// Returns the effective activation quantization mode for this policy.
    /// Legacy v1/v2 decode policies omit `activation_quantization` and use
    /// static calibrated tensorwide E4M3 scaling.
    pub fn effective_activation_quantization(&self) -> ActivationQuantization {
        match self.activation_quantization {
            ActivationQuantization::Bf16 => ActivationQuantization::StaticTensorwideE4M3,
            other => other,
        }
    }

    pub fn validate_for_domain(
        &self,
        expected_domain: Fp8ExecutionDomain,
        valid_sites: &[String],
        expected: Fp8ExpectedProvenance<'_>,
        require_v2_provenance: bool,
    ) -> Result<()> {
        let actual = self.effective_execution_domain();
        let compatible = match expected_domain {
            Fp8ExecutionDomain::DecodeOnly => {
                matches!(
                    actual,
                    Fp8ExecutionDomain::DecodeOnly | Fp8ExecutionDomain::AllDomains
                )
            }
            Fp8ExecutionDomain::PrefillOnly => {
                matches!(
                    actual,
                    Fp8ExecutionDomain::PrefillOnly
                        | Fp8ExecutionDomain::PrefillAndMixed
                        | Fp8ExecutionDomain::AllDomains
                )
            }
            Fp8ExecutionDomain::PrefillAndMixed => {
                matches!(
                    actual,
                    Fp8ExecutionDomain::PrefillAndMixed | Fp8ExecutionDomain::AllDomains
                )
            }
            Fp8ExecutionDomain::AllDomains => actual == Fp8ExecutionDomain::AllDomains,
        };
        ensure!(
            compatible,
            "FP8 policy {:?} has execution_domain {:?}, incompatible with required domain {:?}",
            self.name,
            actual,
            expected_domain
        );
        self.validate(valid_sites, expected, require_v2_provenance)
    }
    /// Validates policy schema, site uniqueness, known site names, scale
    /// consistency, and model-weight/config/tokenizer/hardware provenance compatibility.
    pub fn validate(
        &self,
        valid_sites: &[String],
        expected: Fp8ExpectedProvenance<'_>,
        require_v2_provenance: bool,
    ) -> Result<()> {
        ensure!(
            matches!(self.schema_version, 1 | 2),
            "unsupported FP8 precision policy schema_version {}",
            self.schema_version
        );
        if require_v2_provenance {
            let prov = self
                .provenance
                .as_ref()
                .filter(|_| self.schema_version == 2);
            let Some(prov) = prov else {
                anyhow::bail!(
                    "auto-loaded default FP8 policy requires schema_version 2 with provenance metadata"
                );
            };
            ensure!(
                prov.model_sha256
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty()),
                "auto-loaded default FP8 policy requires non-empty provenance.model_sha256"
            );
            ensure!(
                prov.config_sha256
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty()),
                "auto-loaded default FP8 policy requires non-empty provenance.config_sha256"
            );
            ensure!(
                prov.tokenizer_sha256
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty()),
                "auto-loaded default FP8 policy requires non-empty provenance.tokenizer_sha256"
            );
            ensure!(
                prov.gpu_compute_capability
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty()),
                "auto-loaded default FP8 policy requires non-empty provenance.gpu_compute_capability"
            );
        }
        if let Some(prov) = &self.provenance {
            if let (Some(expected_model), Some(actual_model)) =
                (expected.model_sha256, prov.model_sha256.as_deref())
                && !expected_model.is_empty()
            {
                ensure!(
                    actual_model == expected_model,
                    "FP8 policy model_sha256 mismatch: policy={actual_model}, weights={expected_model}"
                );
            }
            if let (Some(expected_cfg), Some(actual_cfg)) =
                (expected.config_sha256, prov.config_sha256.as_deref())
                && !expected_cfg.is_empty()
            {
                ensure!(
                    actual_cfg == expected_cfg,
                    "FP8 policy config_sha256 mismatch: policy={actual_cfg}, model={expected_cfg}"
                );
            }
            if let (Some(expected_tok), Some(actual_tok)) =
                (expected.tokenizer_sha256, prov.tokenizer_sha256.as_deref())
                && !expected_tok.is_empty()
            {
                ensure!(
                    actual_tok == expected_tok,
                    "FP8 policy tokenizer_sha256 mismatch: policy={actual_tok}, tokenizer={expected_tok}"
                );
            }
            if let (Some(expected_cc), Some(policy_cc)) = (
                expected.gpu_compute_capability,
                prov.gpu_compute_capability.as_deref(),
            ) {
                ensure!(
                    policy_cc == expected_cc,
                    "FP8 policy GPU compute capability mismatch: policy={policy_cc}, active_gpu={expected_cc}"
                );
            }
        }
        let valid_set: HashSet<&str> = valid_sites.iter().map(String::as_str).collect();
        let mut seen = HashSet::with_capacity(self.sites.len());
        for site in &self.sites {
            ensure!(
                seen.insert(site.site.as_str()),
                "duplicate FP8 policy site {:?}",
                site.site
            );
            if !valid_set.is_empty() {
                ensure!(
                    valid_set.contains(site.site.as_str()),
                    "unknown FP8 policy site {:?}",
                    site.site
                );
            }
            if site.enabled {
                site.activation_scale
                    .validate(&format!("{} activation", site.site))?;
                site.weight_scale
                    .validate(&format!("{} weight", site.site))?;
            }
        }
        Ok(())
    }
}

pub fn tensorwide_e4m3_scale_candidates(
    amax: f32,
    p99: f32,
    p99_9: f32,
    p99_99: f32,
) -> TensorwideE4m3ScaleCandidates {
    TensorwideE4m3ScaleCandidates {
        max: scalar_scale(amax),
        p99: scalar_scale(p99),
        p99_9: scalar_scale(p99_9),
        p99_99: scalar_scale(p99_99),
    }
}

fn scalar_scale(clip_amax: f32) -> ScalarScale {
    if !clip_amax.is_finite() || clip_amax <= 0.0 {
        return ScalarScale {
            clip_amax: 0.0,
            quantize_multiplier: 1.0,
            dequantize_multiplier: 1.0,
        };
    }

    ScalarScale {
        clip_amax,
        quantize_multiplier: E4M3_MAX_FINITE / clip_amax,
        dequantize_multiplier: clip_amax / E4M3_MAX_FINITE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_policy() -> Fp8PrecisionPolicy {
        let scale = tensorwide_e4m3_scale_candidates(2.0, 1.0, 1.5, 1.75).max;
        Fp8PrecisionPolicy {
            schema_version: 2,
            name: "test".to_string(),
            source: "unit".to_string(),
            decode_only: true,
            execution_domain: Some(Fp8ExecutionDomain::DecodeOnly),
            activation_quantization: ActivationQuantization::StaticTensorwideE4M3,
            provenance: Some(Fp8PolicyProvenance {
                model_sha256: Some("weights123".to_string()),
                config_sha256: Some("abc123".to_string()),
                tokenizer_sha256: Some("tok123".to_string()),
                gpu_compute_capability: Some("12.0".to_string()),
                ..Default::default()
            }),
            sites: vec![Fp8SitePolicy {
                site: "lm_head".to_string(),
                enabled: true,
                activation_strategy: ScaleStrategy::Amax,
                weight_strategy: ScaleStrategy::Amax,
                activation_scale: scale,
                weight_scale: scale,
                local_nrmse: 0.02,
                local_cosine: 0.999,
                expected_decode_saving_us: 100.0,
            }],
        }
    }

    #[test]
    fn scalar_scale_round_trips() {
        let candidates = tensorwide_e4m3_scale_candidates(2.0, 1.0, 1.5, 1.75);
        assert!((candidates.max.quantize_multiplier - 224.0).abs() < f32::EPSILON);
        assert!(candidates.max.validate("test").is_ok());
    }

    #[test]
    fn zero_scale_is_identity_and_rejected_when_enabled() {
        let candidates = tensorwide_e4m3_scale_candidates(0.0, 0.0, 0.0, 0.0);
        assert_eq!(candidates.max.quantize_multiplier, 1.0);
        assert!(candidates.max.validate("zero").is_err());
    }

    #[test]
    fn policy_validation_catches_duplicates_unknown_sites_bad_scales_and_provenance_mismatch() {
        let valid_sites = vec!["lm_head".to_string()];
        let p = sample_policy();
        let ok_expected = Fp8ExpectedProvenance {
            model_sha256: Some("weights123"),
            config_sha256: Some("abc123"),
            tokenizer_sha256: Some("tok123"),
            gpu_compute_capability: Some("12.0"),
        };
        assert!(p.validate(&valid_sites, ok_expected, true).is_ok());

        // Mismatched model weights hash
        assert!(
            p.validate(
                &valid_sites,
                Fp8ExpectedProvenance {
                    model_sha256: Some("other-weights"),
                    ..ok_expected
                },
                true,
            )
            .is_err()
        );
        // Missing model_sha256 fails auto-load gate even if config & CC match
        let mut missing_model = p.clone();
        missing_model.provenance.as_mut().unwrap().model_sha256 = None;
        assert!(
            missing_model
                .validate(&valid_sites, ok_expected, true)
                .is_err()
        );
        // Missing tokenizer_sha256 fails auto-load gate even if weights, config, and CC match
        let mut missing_tok = p.clone();
        missing_tok.provenance.as_mut().unwrap().tokenizer_sha256 = None;
        assert!(
            missing_tok
                .validate(&valid_sites, ok_expected, true)
                .is_err()
        );
        // Mismatched tokenizer hash
        assert!(
            p.validate(
                &valid_sites,
                Fp8ExpectedProvenance {
                    tokenizer_sha256: Some("other-tok"),
                    ..ok_expected
                },
                true,
            )
            .is_err()
        );
        // Mismatched config hash
        assert!(
            p.validate(
                &valid_sites,
                Fp8ExpectedProvenance {
                    config_sha256: Some("wrong"),
                    ..ok_expected
                },
                true,
            )
            .is_err()
        );
        // Mismatched GPU CC
        assert!(
            p.validate(
                &valid_sites,
                Fp8ExpectedProvenance {
                    gpu_compute_capability: Some("8.9"),
                    ..ok_expected
                },
                true,
            )
            .is_err()
        );

        // Duplicate site
        let mut dup = p.clone();
        dup.sites.push(dup.sites[0].clone());
        assert!(dup.validate(&valid_sites, ok_expected, true).is_err());

        // Unknown site
        let mut unknown = p.clone();
        unknown.sites[0].site = "layers.99.mlp.down".to_string();
        assert!(unknown.validate(&valid_sites, ok_expected, true).is_err());

        // Inconsistent quant/dequant scale
        let mut bad_scale = p.clone();
        bad_scale.sites[0].activation_scale.dequantize_multiplier = 9.0;
        assert!(bad_scale.validate(&valid_sites, ok_expected, true).is_err());

        // v2 with empty provenance object must also fail auto-load gate
        let mut empty_prov = p.clone();
        empty_prov.provenance = Some(Fp8PolicyProvenance::default());
        assert!(
            empty_prov
                .validate(&valid_sites, ok_expected, true)
                .is_err()
        );

        // v1 without provenance fails auto-load gate but passes explicit load
        let mut v1 = p;
        v1.schema_version = 1;
        v1.provenance = None;
        assert!(v1.validate(&valid_sites, ok_expected, true).is_err());
        assert!(v1.validate(&valid_sites, ok_expected, false).is_ok());
    }

    #[test]
    fn execution_precision_policy_isolates_decode_prefill_mixed_and_speculative_domains() {
        let mut policy = ExecutionPrecisionPolicy::bf16_reference();
        policy.decode = DomainPrecisionConfig {
            weight_precision: WeightPrecision::SelectiveFp8E4M3,
            activation_quantization: ActivationQuantization::StaticTensorwideE4M3,
            min_batch_tokens: 1,
            max_batch_tokens: Some(64),
            gemm_algorithm: GemmAlgorithmPolicy::AutotunedWithHysteresis,
        };

        // Pure decode <= 64 uses decode FP8; > 64 falls back to BF16.
        let dec32 = policy.resolve(ExecutionPhase::PureDecode, 32);
        assert_eq!(dec32.fp8_bank, ActiveFp8Bank::Decode);
        assert!(dec32.uses_fp8());
        assert_eq!(
            policy.resolve(ExecutionPhase::PureDecode, 65).fp8_bank,
            ActiveFp8Bank::None
        );

        // Pure prefill, mixed, and speculative NEVER inherit decode FP8 even when M <= 64!
        for phase in [
            ExecutionPhase::PurePrefill,
            ExecutionPhase::MixedPrefillDecode,
            ExecutionPhase::SpeculativeVerify,
        ] {
            for m in [1usize, 16, 32, 40, 64, 512] {
                let r = policy.resolve(phase, m);
                assert_eq!(
                    r.fp8_bank,
                    ActiveFp8Bank::None,
                    "decode FP8 leaked into {phase:?} at M={m}"
                );
                assert!(!r.uses_fp8());
            }
        }

        // Enabling a prefill policy with min_batch_tokens=128 activates ONLY for PurePrefill >= 128.
        policy.prefill = DomainPrecisionConfig {
            weight_precision: WeightPrecision::SelectiveFp8E4M3,
            activation_quantization: ActivationQuantization::DynamicTensorwideE4M3,
            min_batch_tokens: 128,
            max_batch_tokens: None,
            gemm_algorithm: GemmAlgorithmPolicy::AutotunedWithHysteresis,
        };
        assert_eq!(
            policy.resolve(ExecutionPhase::PurePrefill, 64).fp8_bank,
            ActiveFp8Bank::None
        );
        let pref512 = policy.resolve(ExecutionPhase::PurePrefill, 512);
        assert_eq!(pref512.fp8_bank, ActiveFp8Bank::Prefill);
        assert_eq!(
            pref512.activation_quantization,
            ActivationQuantization::DynamicTensorwideE4M3
        );
        // Mixed remains BF16 until explicitly configured.
        assert_eq!(
            policy
                .resolve(ExecutionPhase::MixedPrefillDecode, 520)
                .fp8_bank,
            ActiveFp8Bank::None
        );
    }

    #[test]
    fn domain_validation_blocks_decode_policy_for_prefill_and_vice_versa() {
        let valid_sites = vec!["lm_head".to_string()];
        let expected = Fp8ExpectedProvenance {
            model_sha256: Some("weights123"),
            config_sha256: Some("abc123"),
            tokenizer_sha256: Some("tok123"),
            gpu_compute_capability: Some("12.0"),
        };
        let decode_pol = sample_policy();
        assert!(
            decode_pol
                .validate_for_domain(Fp8ExecutionDomain::DecodeOnly, &valid_sites, expected, true)
                .is_ok()
        );
        assert!(
            decode_pol
                .validate_for_domain(
                    Fp8ExecutionDomain::PrefillOnly,
                    &valid_sites,
                    expected,
                    true
                )
                .is_err()
        );
        assert!(
            decode_pol
                .validate_for_domain(
                    Fp8ExecutionDomain::PrefillAndMixed,
                    &valid_sites,
                    expected,
                    true
                )
                .is_err()
        );

        let mut prefill_pol = decode_pol;
        prefill_pol.decode_only = false;
        prefill_pol.execution_domain = Some(Fp8ExecutionDomain::PrefillOnly);
        assert!(
            prefill_pol
                .validate_for_domain(
                    Fp8ExecutionDomain::PrefillOnly,
                    &valid_sites,
                    expected,
                    true
                )
                .is_ok()
        );
        assert!(
            prefill_pol
                .validate_for_domain(Fp8ExecutionDomain::DecodeOnly, &valid_sites, expected, true)
                .is_err()
        );
    }
}
