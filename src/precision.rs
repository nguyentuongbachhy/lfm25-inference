use std::collections::HashSet;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

const E4M3_MAX_FINITE: f32 = 448.0;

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
    pub provenance: Option<Fp8PolicyProvenance>,
    pub sites: Vec<Fp8SitePolicy>,
}

impl Fp8PrecisionPolicy {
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
}
