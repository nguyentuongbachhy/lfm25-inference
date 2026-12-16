use std::sync::Arc;

use crate::tensor::Tensor;

pub use crate::precision::{
    ActivationQuantization, Fp8ExecutionDomain, Fp8PrecisionPolicy, Fp8SitePolicy, ScalarScale,
    ScaleStrategy, TensorwideE4m3ScaleCandidates, tensorwide_e4m3_scale_candidates,
};

use super::fp8_analysis::{Fp8GemmErrorReport, LocalPrecisionRecommendation};

pub(crate) struct Fp8LinearWeight {
    pub data: Arc<Tensor<u8>>,
    pub activation_scale: ScalarScale,
    pub weight_scale: ScalarScale,
}

pub(crate) struct Mxfp8LinearWeight {
    pub data: Arc<Tensor<u8>>,
    pub scales: Arc<Tensor<u8>>,
}

pub(crate) struct W4AsymLinearWeight {
    pub packed: Arc<Tensor<u32>>,
    pub scale_zeros: Arc<Tensor<u32>>,
    pub n: usize,
    pub k: usize,
    pub group_size: usize,
}

impl W4AsymLinearWeight {
    pub(crate) fn resident_bytes(&self) -> usize {
        self.packed
            .numel()
            .saturating_add(self.scale_zeros.numel())
            .saturating_mul(std::mem::size_of::<u32>())
    }
}

pub(crate) fn policy_from_local_errors(
    report: &Fp8GemmErrorReport,
    name: impl Into<String>,
) -> Fp8PrecisionPolicy {
    let sites = report
        .sites
        .iter()
        .filter_map(|site| {
            let selected = site.selected_trial?;
            let trial = &site.trials[selected];
            Some(Fp8SitePolicy {
                site: site.site.clone(),
                enabled: site.recommendation == LocalPrecisionRecommendation::Fp8Tensorwide,
                activation_strategy: trial.activation_strategy,
                weight_strategy: trial.weight_strategy,
                activation_scale: trial.activation_scale,
                weight_scale: trial.weight_scale,
                local_nrmse: trial.metrics.nrmse,
                local_cosine: trial.metrics.cosine,
                expected_decode_saving_us: expected_decode_saving_us(&site.site),
            })
        })
        .collect();
    Fp8PrecisionPolicy {
        schema_version: 2,
        name: name.into(),
        source: "real_checkpoint_teacher_forced_gemm_error".to_string(),
        decode_only: true,
        execution_domain: Some(Fp8ExecutionDomain::DecodeOnly),
        activation_quantization: ActivationQuantization::StaticTensorwideE4M3,
        provenance: None,
        sites,
    }
}

pub(crate) fn retain_policy_class(policy: &mut Fp8PrecisionPolicy, class: PrecisionClass) {
    for site in &mut policy.sites {
        site.enabled &= class.includes(&site.site);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrecisionClass {
    Mlp,
    MlpLmHead,
    MlpLmHeadConv,
    All,
}

impl PrecisionClass {
    fn includes(self, site: &str) -> bool {
        let mlp = site.contains(".mlp.");
        let lm_head = site == "lm_head";
        let conv = site.contains(".conv.");
        match self {
            Self::Mlp => mlp,
            Self::MlpLmHead => mlp || lm_head,
            Self::MlpLmHeadConv => mlp || lm_head || conv,
            Self::All => true,
        }
    }
}

fn expected_decode_saving_us(site: &str) -> f64 {
    if site.ends_with("mlp.gate_up") {
        (3415.0 - 3415.0 / 1.863) / 16.0
    } else if site.ends_with("mlp.down") {
        (1801.0 - 1801.0 / 1.546) / 16.0
    } else if site == "lm_head" {
        1007.0 - 1007.0 / 2.41
    } else if site.contains(".conv.") {
        (1018.0 + 442.0) * 0.20 / 20.0
    } else if site.contains(".attention.") {
        (396.0 + 195.0) * 0.18 / 24.0
    } else {
        0.0
    }
}
