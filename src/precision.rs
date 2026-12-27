use std::collections::{BTreeMap, HashSet};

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
    SelectiveW4A16Asym,
}

/// Per-site weight precision choice in a sensitivity-aware W4A16 mixed-precision policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum W4SitePrecision {
    Bf16,
    Fp8E4m3,
    W4AsymG32,
    W4AsymG64,
}

impl W4SitePrecision {
    #[inline]
    pub const fn w4_group_size(self) -> Option<usize> {
        match self {
            Self::W4AsymG32 => Some(32),
            Self::W4AsymG64 => Some(64),
            Self::Bf16 | Self::Fp8E4m3 => None,
        }
    }
}

/// Resident weight storage strategy when a W4A16 policy is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum W4ResidencyMode {
    /// Drop BF16 copies of W4-compressed body sites after startup quantization,
    /// reducing resident VRAM and expanding usable physical KV pages.
    #[default]
    CompressedDeployment,
    /// Keep original BF16 weights resident alongside W4 copies for instant
    /// BF16 prefill or reference comparison.
    RetainBf16Reference,
}

impl W4ResidencyMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "compressed" | "compressed_deployment" | "compressed-deployment" => {
                Ok(Self::CompressedDeployment)
            }
            "retain"
            | "retain-bf16"
            | "retain_bf16"
            | "retain_bf16_reference"
            | "retain-bf16-reference" => Ok(Self::RetainBf16Reference),
            other => anyhow::bail!(
                "invalid --w4-residency '{other}'; expected 'compressed' or 'retain-bf16'"
            ),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CompressedDeployment => "compressed",
            Self::RetainBf16Reference => "retain-bf16",
        }
    }
}

/// Provenance-bound sensitivity-aware mixed-precision W4A16 policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W4CompressionPolicy {
    pub schema_version: u32,
    pub name: String,
    pub policy_class: String,
    #[serde(default)]
    pub acceptance_tier: Option<String>,
    #[serde(default)]
    pub quality_tradeoff_note: Option<String>,
    pub model_id: String,
    pub model_weights_sha256_prefix: String,
    pub config_sha256_prefix: String,
    pub tokenizer_sha256_prefix: String,
    pub hardware_target: String,
    pub quantization_recipe: String,
    #[serde(default = "default_mse_clip_grid")]
    pub mse_clip_grid: usize,
    pub dev_validation_split_sha256: String,
    #[serde(default)]
    pub calibration_corpus_sha256: Option<String>,
    #[serde(default)]
    pub weights_artifact: Option<String>,
    #[serde(default)]
    pub weights_artifact_sha256: Option<String>,
    #[serde(default)]
    pub supported_execution_regimes: Vec<String>,
    pub site_assignments: BTreeMap<String, W4SitePrecision>,
}

const fn default_mse_clip_grid() -> usize {
    8
}

pub const W4_CANONICAL_QUANTIZATION_RECIPE: &str = "w4a16_asymmetric_fp16_scale_zero_mse_clip";
pub const W4_GPTQ_QUANTIZATION_RECIPE: &str = "w4a16_asymmetric_fp16_scale_zero_gptq";

impl W4CompressionPolicy {
    pub fn uses_gptq_recipe(&self) -> bool {
        self.quantization_recipe == W4_GPTQ_QUANTIZATION_RECIPE
    }

    pub fn validate(
        &self,
        valid_sites: &[String],
        expected_model_sha256: Option<&str>,
        expected_config_sha256: Option<&str>,
        expected_tokenizer_sha256: Option<&str>,
    ) -> Result<()> {
        ensure!(
            self.schema_version == 1,
            "unsupported W4 policy schema_version {} (expected 1)",
            self.schema_version
        );
        ensure!(
            !self.name.trim().is_empty(),
            "W4 policy name must be non-empty"
        );
        ensure!(
            self.quantization_recipe == W4_CANONICAL_QUANTIZATION_RECIPE
                || self.quantization_recipe == W4_GPTQ_QUANTIZATION_RECIPE,
            "unsupported W4 quantization_recipe '{}' (expected '{W4_CANONICAL_QUANTIZATION_RECIPE}' or '{W4_GPTQ_QUANTIZATION_RECIPE}')",
            self.quantization_recipe
        );
        let valid_clip = if self.uses_gptq_recipe() {
            matches!(self.mse_clip_grid, 0 | 1 | 8 | 16)
        } else {
            matches!(self.mse_clip_grid, 0 | 1 | 8)
        };
        ensure!(
            valid_clip,
            "unsupported W4 mse_clip_grid {} for recipe '{}'",
            self.mse_clip_grid,
            self.quantization_recipe
        );
        ensure!(
            !self.site_assignments.is_empty(),
            "W4 policy contains no site_assignments"
        );
        let check_prefix = |label: &str, prefix: &str, actual_opt: Option<&str>| -> Result<()> {
            ensure!(
                prefix.len() >= 8 && prefix.bytes().all(|b| b.is_ascii_hexdigit()),
                "W4 policy {label} prefix '{prefix}' must be a >=8-character hex SHA-256 prefix"
            );
            if let Some(actual) = actual_opt {
                ensure!(
                    actual.starts_with(prefix),
                    "W4 policy {label} provenance mismatch: policy expects prefix '{prefix}', loaded artifact is '{}'",
                    &actual[..actual.len().min(12)]
                );
            }
            Ok(())
        };
        check_prefix(
            "model_weights_sha256",
            &self.model_weights_sha256_prefix,
            expected_model_sha256,
        )?;
        check_prefix(
            "config_sha256",
            &self.config_sha256_prefix,
            expected_config_sha256,
        )?;
        check_prefix(
            "tokenizer_sha256",
            &self.tokenizer_sha256_prefix,
            expected_tokenizer_sha256,
        )?;
        let valid_set: HashSet<&str> = valid_sites.iter().map(String::as_str).collect();
        for site in self.site_assignments.keys() {
            ensure!(
                valid_set.contains(site.as_str()),
                "W4 policy references unknown projection site '{site}'"
            );
        }
        Ok(())
    }

    pub fn count_w4_sites(&self) -> usize {
        self.site_assignments
            .values()
            .filter(|p| p.w4_group_size().is_some())
            .count()
    }

    pub fn count_fp8_sites(&self) -> usize {
        self.site_assignments
            .values()
            .filter(|p| **p == W4SitePrecision::Fp8E4m3)
            .count()
    }

    pub fn effective_acceptance_tier(&self) -> &str {
        // Untrusted recipe metadata cannot certify a runtime configuration.
        "experimental_quality_tradeoff"
    }

    pub fn startup_warning(&self) -> String {
        let detail = match self.name.as_str() {
            "q1_prot_top16_g32_cvfp8" | "b1_prot_top40_g32_cvfp8" => {
                "The original Campaign VI policy missed the M47 strict gate."
            }
            "m1_prot_top64_g32_lmfp8" => "The original Campaign VI policy FAILED BOTH M47 gates.",
            _ => "This execution configuration has no production qualification.",
        };
        format!(
            "EXPERIMENTAL W4A16 policy '{}' [tier={}]. {detail} Omit --w4-policy for default FP8.",
            self.name,
            self.effective_acceptance_tier()
        )
    }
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

/// Hardware-calibrated M threshold above which W4A16 sites WITH resident BF16
/// (`RetainBf16Reference`) switch from fused SM120 W4A16 MMA to resident cuBLASLt BF16.
/// On SM120, fused W4A16 `mma.sync` beats resident BF16 through M=64.
pub const DEFAULT_W4_DEQUANT_PREFILL_THRESHOLD: usize = 64;

/// Maximum M for which compressed W4A16 sites WITHOUT resident BF16 (`CompressedDeployment`)
/// execute directly via the fused SM120 W4A16 MMA kernel (0 MiB global dequantization scratch)
/// before falling back to dequantize-to-BF16 + cuBLASLt. Covers all serving chunks (M <= 576)
/// and standard contiguous prefills up to M=1024 when K % 64 == 0.
pub const DEFAULT_W4_COMPRESSED_FUSED_MAX_M: usize = 1024;

/// Parameterized W4A16 workload cost profile for hardware-aware scheduler modeling
/// (Campaign VII M53). When `param_fraction == 0.0`, cost predictions match the
/// default BF16/FP8 curves identically.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct W4CostProfile {
    /// Fraction of total linear parameters executed in W4A16 (`0.0` = disabled, `0.33` ≈ Q1, `0.81` ≈ M1).
    pub param_fraction: f64,
    /// Active M=1 logical weight traffic ratio relative to Campaign V default FP8 (`1.0` = disabled).
    pub decode_traffic_ratio: f64,
    /// True when W4-compressed sites drop BF16 copies and execute fused SM120 W4 MMA during prefill/mixed.
    pub compressed_prefill: bool,
}

impl Default for W4CostProfile {
    fn default() -> Self {
        Self::disabled()
    }
}

impl W4CostProfile {
    #[inline]
    pub const fn disabled() -> Self {
        Self {
            param_fraction: 0.0,
            decode_traffic_ratio: 1.0,
            compressed_prefill: false,
        }
    }

    #[inline]
    pub fn is_active(self) -> bool {
        self.param_fraction > 0.0
    }
}

/// Resolved precision configuration for a single forward execution step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResolvedStepPrecision {
    pub phase: ExecutionPhase,
    pub fp8_bank: ActiveFp8Bank,
    pub activation_quantization: ActivationQuantization,
    pub gemm_algorithm: GemmAlgorithmPolicy,
    pub w4_enabled: bool,
    pub w4_dequant_prefill_threshold: usize,
}

impl ResolvedStepPrecision {
    #[inline]
    pub const fn bf16(phase: ExecutionPhase) -> Self {
        Self {
            phase,
            fp8_bank: ActiveFp8Bank::None,
            activation_quantization: ActivationQuantization::Bf16,
            gemm_algorithm: GemmAlgorithmPolicy::DefaultHeuristic,
            w4_enabled: false,
            w4_dequant_prefill_threshold: DEFAULT_W4_DEQUANT_PREFILL_THRESHOLD,
        }
    }

    #[inline]
    pub const fn uses_fp8(self) -> bool {
        !matches!(self.fp8_bank, ActiveFp8Bank::None)
    }

    #[inline]
    pub const fn uses_w4(self) -> bool {
        self.w4_enabled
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
    pub fn w4_active_for(&self, token_count: usize) -> bool {
        self.weight_precision == WeightPrecision::SelectiveW4A16Asym
            && token_count >= self.min_batch_tokens
            && self.max_batch_tokens.is_none_or(|max| token_count <= max)
    }

    #[inline]
    pub fn fp8_active_for(&self, token_count: usize) -> bool {
        matches!(
            self.weight_precision,
            WeightPrecision::SelectiveFp8E4M3
                | WeightPrecision::SelectiveMxfp8Block32
                | WeightPrecision::SelectiveW4A16Asym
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
    #[serde(default = "default_w4_threshold")]
    pub w4_dequant_prefill_threshold: usize,
}

const fn default_w4_threshold() -> usize {
    DEFAULT_W4_DEQUANT_PREFILL_THRESHOLD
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
            w4_dequant_prefill_threshold: DEFAULT_W4_DEQUANT_PREFILL_THRESHOLD,
        }
    }

    /// Resolves exact linear precision and FP8/W4 weight bank for a step from its
    /// explicit logical `ExecutionPhase` and token count. Decode policies never
    /// bleed into `PurePrefill`, `MixedPrefillDecode`, or `SpeculativeVerify`.
    #[inline]
    pub fn resolve(&self, phase: ExecutionPhase, token_count: usize) -> ResolvedStepPrecision {
        let (domain, bank_if_fp8) = match phase {
            ExecutionPhase::PureDecode => (&self.decode, ActiveFp8Bank::Decode),
            ExecutionPhase::PurePrefill => (&self.prefill, ActiveFp8Bank::Prefill),
            ExecutionPhase::MixedPrefillDecode => (&self.mixed, ActiveFp8Bank::Prefill),
            ExecutionPhase::SpeculativeVerify => (&self.speculative_verify, ActiveFp8Bank::Decode),
        };
        let fp8_on = domain.fp8_active_for(token_count);
        let w4_on = domain.w4_active_for(token_count);
        if fp8_on || w4_on {
            ResolvedStepPrecision {
                phase,
                fp8_bank: if fp8_on {
                    bank_if_fp8
                } else {
                    ActiveFp8Bank::None
                },
                activation_quantization: if fp8_on {
                    domain.activation_quantization
                } else {
                    ActivationQuantization::Bf16
                },
                gemm_algorithm: domain.gemm_algorithm,
                w4_enabled: w4_on,
                w4_dequant_prefill_threshold: self.w4_dequant_prefill_threshold,
            }
        } else {
            ResolvedStepPrecision {
                w4_dequant_prefill_threshold: self.w4_dequant_prefill_threshold,
                ..ResolvedStepPrecision::bf16(phase)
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

    #[test]
    fn w4_policy_provenance_and_residency_validation() {
        assert_eq!(
            W4ResidencyMode::parse("compressed").unwrap(),
            W4ResidencyMode::CompressedDeployment
        );
        assert_eq!(
            W4ResidencyMode::parse("retain-bf16").unwrap(),
            W4ResidencyMode::RetainBf16Reference
        );
        assert_eq!(
            W4ResidencyMode::parse("retain-bf16-reference").unwrap(),
            W4ResidencyMode::RetainBf16Reference
        );
        assert!(W4ResidencyMode::parse("invalid").is_err());

        let mut sites = BTreeMap::new();
        sites.insert(
            "layers.8.mlp.gate_up".to_string(),
            W4SitePrecision::W4AsymG32,
        );
        sites.insert("lm_head".to_string(), W4SitePrecision::Fp8E4m3);
        let pol = W4CompressionPolicy {
            schema_version: 1,
            name: "test_w4".into(),
            policy_class: "balanced_experimental_quality_tradeoff".into(),
            acceptance_tier: Some("experimental_quality_tradeoff".into()),
            quality_tradeoff_note: Some("experimental trade-off test note".into()),
            model_id: "LFM2.5-1.2B-Instruct".into(),
            model_weights_sha256_prefix: "1ba63d9a".into(),
            config_sha256_prefix: "15d6157f".into(),
            tokenizer_sha256_prefix: "df1d8d5e".into(),
            hardware_target: "RTX5060-Laptop-SM120-CUDA12.8".into(),
            quantization_recipe: W4_CANONICAL_QUANTIZATION_RECIPE.into(),
            mse_clip_grid: 8,
            dev_validation_split_sha256: "abc".into(),
            calibration_corpus_sha256: None,
            weights_artifact: None,
            weights_artifact_sha256: None,
            supported_execution_regimes: vec!["pure_decode".into()],
            site_assignments: sites,
        };
        let valid_sites = vec!["layers.8.mlp.gate_up".to_string(), "lm_head".to_string()];
        assert!(
            pol.validate(
                &valid_sites,
                Some("1ba63d9a999"),
                Some("15d6157faaa"),
                Some("df1d8d5e888")
            )
            .is_ok()
        );
        // Reject mismatched weights, config, or tokenizer hash, short prefix, or bad clip grid.
        assert!(
            pol.validate(
                &valid_sites,
                Some("deadbeef000"),
                Some("15d6157faaa"),
                Some("df1d8d5e888")
            )
            .is_err()
        );
        assert!(
            pol.validate(
                &valid_sites,
                Some("1ba63d9a999"),
                Some("00000000aaa"),
                Some("df1d8d5e888")
            )
            .is_err()
        );
        assert!(
            pol.validate(
                &valid_sites,
                Some("1ba63d9a999"),
                Some("15d6157faaa"),
                Some("badcafe000")
            )
            .is_err()
        );
        let mut bad_grid = pol.clone();
        bad_grid.mse_clip_grid = 16;
        assert!(
            bad_grid
                .validate(
                    &valid_sites,
                    Some("1ba63d9a999"),
                    Some("15d6157faaa"),
                    Some("df1d8d5e888")
                )
                .is_err()
        );
        let mut short_pfx = pol.clone();
        short_pfx.model_weights_sha256_prefix = "1b".into();
        assert!(
            short_pfx
                .validate(
                    &valid_sites,
                    Some("1ba63d9a999"),
                    Some("15d6157faaa"),
                    Some("df1d8d5e888")
                )
                .is_err()
        );
        // Reject unknown projection site.
        assert!(
            pol.validate(
                &["lm_head".to_string()],
                Some("1ba63d9a999"),
                Some("15d6157faaa"),
                None
            )
            .is_err()
        );
    }

    #[test]
    fn metadata_cannot_certify_a_w4_policy() {
        let raw =
            std::fs::read_to_string("docs/campaign_vii/policies/c7_q1_gptq_16_d05.json").unwrap();
        let mut policy: W4CompressionPolicy = serde_json::from_str(&raw).unwrap();
        policy.acceptance_tier = Some("strict_quality_accepted_opt_in".into());
        policy.quality_tradeoff_note = Some("QUALITY-ACCEPTED".into());
        assert_eq!(
            policy.effective_acceptance_tier(),
            "experimental_quality_tradeoff"
        );
        assert!(!policy.startup_warning().contains("QUALITY-ACCEPTED"));
    }

    #[test]
    fn shipped_w4_policies_declare_experimental_tradeoffs() {
        let cases = [
            (
                "docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json",
                "conservative_experimental_quality_tradeoff",
                "strict gate",
            ),
            (
                "docs/campaign_vi/policies/b1_prot_top40_g32_cvfp8.json",
                "balanced_experimental_quality_tradeoff",
                "strict gate",
            ),
            (
                "docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json",
                "aggressive_experimental_quality_tradeoff",
                "FAILED BOTH",
            ),
        ];
        for (path, expected_class, expected_warning_fragment) in cases {
            let raw = std::fs::read_to_string(path)
                .unwrap_or_else(|e| panic!("failed to read {path}: {e}"));
            let pol: W4CompressionPolicy = serde_json::from_str(&raw)
                .unwrap_or_else(|e| panic!("failed to parse {path}: {e}"));
            assert_eq!(pol.policy_class, expected_class, "wrong class in {path}");
            assert_eq!(
                pol.effective_acceptance_tier(),
                "experimental_quality_tradeoff",
                "wrong acceptance_tier in {path}"
            );
            let warn = pol.startup_warning();
            assert!(
                warn.contains("EXPERIMENTAL W4A16") && warn.contains(expected_warning_fragment),
                "startup warning missing expected disclaimer for {path}: {warn}"
            );
        }
    }
}
