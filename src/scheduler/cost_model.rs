use std::{fs, path::Path};

use anyhow::{Context as _, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::precision::PrefillPrecisionMode;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CostPoint {
    pub batch: usize,
    pub tokens: usize,
    pub context: usize,
    pub milliseconds: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CostCurve {
    pub points: Vec<CostPoint>,
}

impl CostCurve {
    pub fn new(points: Vec<CostPoint>) -> Result<Self> {
        ensure!(!points.is_empty(), "cost curve requires measured points");
        ensure!(
            points.iter().all(|point| point.batch > 0
                && point.tokens > 0
                && point.context > 0
                && point.milliseconds.is_finite()
                && point.milliseconds >= 0.0),
            "cost curve contains invalid point"
        );
        Ok(Self { points })
    }

    pub fn predict(&self, batch: usize, tokens: usize, context: usize) -> f64 {
        let batch = batch.max(1);
        let tokens = tokens.max(1);
        let context = context.max(1);
        if let Some(point) = self.points.iter().find(|point| {
            point.batch == batch && point.tokens == tokens && point.context == context
        }) {
            return point.milliseconds;
        }
        let mut dominating = None;
        let mut best_distance = f64::INFINITY;
        for point in &self.points {
            if point.batch < batch || point.tokens < tokens || point.context < context {
                continue;
            }
            let distance = (point.batch as f64 / batch as f64).ln()
                + (point.tokens as f64 / tokens as f64).ln()
                + (point.context as f64 / context as f64).ln();
            if distance < best_distance
                || (distance == best_distance
                    && dominating
                        .is_none_or(|best: CostPoint| point.milliseconds > best.milliseconds))
            {
                best_distance = distance;
                dominating = Some(*point);
            }
        }
        if let Some(point) = dominating {
            return point.milliseconds;
        }

        // Outside the measured envelope, extrapolate conservatively from the
        // nearest point. Multiplying each dimension's expansion ratio avoids
        // inventing target-specific scaling exponents in the scheduler.
        let mut nearest = self.points[0];
        best_distance = f64::INFINITY;
        for point in &self.points {
            let distance = (batch as f64 / point.batch as f64).ln().abs()
                + (tokens as f64 / point.tokens as f64).ln().abs()
                + (context as f64 / point.context as f64).ln().abs();
            if distance < best_distance {
                best_distance = distance;
                nearest = *point;
            }
        }
        let batch_scale = (batch as f64 / nearest.batch as f64).max(1.0);
        let token_scale = (tokens as f64 / nearest.tokens as f64).max(1.0);
        let context_scale = (context as f64 / nearest.context as f64).max(1.0);
        nearest.milliseconds * batch_scale * token_scale * context_scale
    }

    /// Decode profiles are measured on a dense batch/context grid. Interpolate
    /// inside that measured grid instead of jumping to the next dominating
    /// power-of-two point. This keeps exact measurements exact while avoiding
    /// artificial B32->B33 and context 2048->2049 latency cliffs in admission
    /// and scheduling. Outside the measured envelope we still extrapolate
    /// conservatively from the nearest measured boundary.
    pub fn predict_decode_interpolated(&self, batch: usize, context: usize) -> f64 {
        let batch = batch.max(1);
        let context = context.max(1);

        if let Some(point) = self
            .points
            .iter()
            .find(|point| point.tokens == 1 && point.batch == batch && point.context == context)
        {
            return point.milliseconds;
        }

        let mut lower_context = None;
        let mut upper_context = None;
        for point in &self.points {
            if point.tokens != 1 {
                continue;
            }
            if point.context <= context && lower_context.is_none_or(|value| point.context > value) {
                lower_context = Some(point.context);
            }
            if point.context >= context && upper_context.is_none_or(|value| point.context < value) {
                upper_context = Some(point.context);
            }
        }

        match (lower_context, upper_context) {
            (Some(lower), Some(upper)) if lower == upper => self
                .interpolate_decode_batch(batch, lower)
                .unwrap_or_else(|| self.predict(batch, 1, context)),
            (Some(lower), Some(upper)) => {
                let lower_ms = self
                    .interpolate_decode_batch(batch, lower)
                    .unwrap_or_else(|| self.predict(batch, 1, lower));
                let upper_ms = self
                    .interpolate_decode_batch(batch, upper)
                    .unwrap_or_else(|| self.predict(batch, 1, upper));
                let span = upper - lower;
                let offset = context - lower;
                let weight = offset as f64 / span as f64;
                lower_ms + (upper_ms - lower_ms) * weight
            }
            (Some(lower), None) => {
                let lower_ms = self
                    .interpolate_decode_batch(batch, lower)
                    .unwrap_or_else(|| self.predict(batch, 1, lower));
                lower_ms * (context as f64 / lower as f64).max(1.0)
            }
            (None, Some(upper)) => self
                .interpolate_decode_batch(batch, upper)
                .unwrap_or_else(|| self.predict(batch, 1, upper)),
            (None, None) => self.predict(batch, 1, context),
        }
    }

    fn interpolate_decode_batch(&self, batch: usize, context: usize) -> Option<f64> {
        let mut lower = None;
        let mut upper = None;
        for point in &self.points {
            if point.tokens != 1 || point.context != context {
                continue;
            }
            if point.batch == batch {
                return Some(point.milliseconds);
            }
            if point.batch < batch && lower.is_none_or(|best: CostPoint| point.batch > best.batch) {
                lower = Some(*point);
            }
            if point.batch > batch && upper.is_none_or(|best: CostPoint| point.batch < best.batch) {
                upper = Some(*point);
            }
        }

        match (lower, upper) {
            (Some(lower), Some(upper)) => {
                let span = upper.batch - lower.batch;
                let offset = batch - lower.batch;
                let weight = offset as f64 / span as f64;
                Some(lower.milliseconds + (upper.milliseconds - lower.milliseconds) * weight)
            }
            (Some(lower), None) => {
                Some(lower.milliseconds * (batch as f64 / lower.batch as f64).max(1.0))
            }
            (None, Some(upper)) => Some(upper.milliseconds),
            (None, None) => None,
        }
    }
}

/// Logical and physical features for a single prefill or mixed prefill/decode step.
#[derive(Debug, Clone, Copy)]
pub struct PrefillStepFeatures {
    pub total_new_tokens: usize,
    pub num_segments: usize,
    /// Exact logical causal query-key pairs: `sum_i (q_i * c_i + q_i * (q_i + 1) / 2)`.
    pub attention_pairs: u64,
    pub max_segment_tokens: usize,
    pub decode_count: usize,
    pub decode_context_sum: usize,
    pub emits_logits: bool,
    pub precision: PrefillPrecisionMode,
}

impl PrefillStepFeatures {
    /// Computes exact causal attention pairs for one segment of `new_tokens` (`q`)
    /// extending an existing prefix of `prefix_tokens` (`c`): `q * c + q * (q + 1) / 2`.
    #[inline]
    pub const fn segment_attention_pairs(prefix_tokens: usize, new_tokens: usize) -> u64 {
        let q = new_tokens as u64;
        let c = prefix_tokens as u64;
        q.saturating_mul(c)
            .saturating_add(q.saturating_mul(q.saturating_add(1)) / 2)
    }
}

/// Bounded interpretable per-precision cost coefficients fitted from measured GPU steps:
/// `ms = base_ms + (lm_head_ms if emits) + per_token_ms * Q + per_pad128_ms * pad128(Q)
///       + per_million_attention_pairs_ms * (A / 1e6) + per_segment_ms * (S - 1)
///       + per_million_decode_kv_ms * (decode_kv / 1e6)`
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PrefillCostCoeffs {
    pub base_ms: f64,
    pub lm_head_ms: f64,
    pub per_token_ms: f64,
    pub per_pad128_ms: f64,
    pub per_million_attention_pairs_ms: f64,
    pub per_segment_ms: f64,
    pub per_million_decode_kv_ms: f64,
}

impl PrefillCostCoeffs {
    pub fn predict_ms(&self, f: &PrefillStepFeatures) -> f64 {
        let q = f.total_new_tokens.max(1);
        let pad128 = if q.is_multiple_of(128) {
            0
        } else {
            128 - (q % 128)
        };
        let pairs_m = f.attention_pairs as f64 / 1_000_000.0;
        let extra_segs = f.num_segments.saturating_sub(1) as f64;
        let decode_kv_m = f.decode_context_sum as f64 / 1_000_000.0;
        let lm_head = if f.emits_logits { self.lm_head_ms } else { 0.0 };
        (self.base_ms
            + lm_head
            + self.per_token_ms * q as f64
            + self.per_pad128_ms * pad128 as f64
            + self.per_million_attention_pairs_ms * pairs_m
            + self.per_segment_ms * extra_segs
            + self.per_million_decode_kv_ms * decode_kv_m)
            .max(0.1)
    }
}

/// Per-precision workload-aware prefill cost table calibrated on SM120 (M34 measurements).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PrefillCostTable {
    pub bf16: PrefillCostCoeffs,
    pub fp8_frontier: PrefillCostCoeffs,
    pub mxfp8_mlp: PrefillCostCoeffs,
    pub mxfp8_all: PrefillCostCoeffs,
}

impl PrefillCostTable {
    /// Measured M34 coefficients for LFM2.5-1.2B-Instruct on NVIDIA GeForce RTX 5060 Laptop GPU.
    /// Fitted via non-negative OLS across contiguous (32..4096), prefix-extension, and mixed steps
    /// (MAE 0.60–1.54 ms; held-out 1825-token 4-chunk prefill error 0.5%–2.5%).
    pub fn rtx5060_laptop_m34_default() -> Self {
        Self {
            bf16: PrefillCostCoeffs {
                base_ms: 2.84,
                lm_head_ms: 1.13,
                per_token_ms: 0.06874,
                per_pad128_ms: 0.05265,
                per_million_attention_pairs_ms: 7.905,
                per_segment_ms: 0.05,
                per_million_decode_kv_ms: 12.0,
            },
            fp8_frontier: PrefillCostCoeffs {
                base_ms: 2.34,
                lm_head_ms: 1.13,
                per_token_ms: 0.05753,
                per_pad128_ms: 0.03521,
                per_million_attention_pairs_ms: 9.317,
                per_segment_ms: 0.05,
                per_million_decode_kv_ms: 12.0,
            },
            mxfp8_mlp: PrefillCostCoeffs {
                base_ms: 1.38,
                lm_head_ms: 1.13,
                per_token_ms: 0.03804,
                per_pad128_ms: 0.02259,
                per_million_attention_pairs_ms: 9.217,
                per_segment_ms: 0.05,
                per_million_decode_kv_ms: 12.0,
            },
            mxfp8_all: PrefillCostCoeffs {
                base_ms: 1.08,
                lm_head_ms: 1.13,
                per_token_ms: 0.02977,
                per_pad128_ms: 0.02307,
                per_million_attention_pairs_ms: 9.724,
                per_segment_ms: 0.05,
                per_million_decode_kv_ms: 12.0,
            },
        }
    }

    pub fn for_precision(&self, precision: PrefillPrecisionMode) -> &PrefillCostCoeffs {
        match precision {
            PrefillPrecisionMode::Bf16 => &self.bf16,
            PrefillPrecisionMode::Fp8Frontier => &self.fp8_frontier,
            PrefillPrecisionMode::Mxfp8Mlp => &self.mxfp8_mlp,
            PrefillPrecisionMode::Mxfp8All => &self.mxfp8_all,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareCostModel {
    pub schema_version: u32,
    pub gpu_name: String,
    pub page_size: usize,
    pub decode_bf16: CostCurve,
    pub decode_fp8: CostCurve,
    pub prefill_bf16: CostCurve,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_model: Option<PrefillCostTable>,
    pub interactive_prompt_limit: usize,
    pub ttft_slo_ms: f64,
    pub tpot_slo_ms: f64,
}

impl HardwareCostModel {
    pub fn from_path(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)
            .with_context(|| format!("failed to read hardware profile {}", path.display()))?;
        let profile: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("failed to parse hardware profile {}", path.display()))?;
        ensure!(
            profile.schema_version == 1,
            "unsupported hardware profile schema {}",
            profile.schema_version
        );
        ensure!(
            profile.ttft_slo_ms.is_finite()
                && profile.ttft_slo_ms > 0.0
                && profile.tpot_slo_ms.is_finite()
                && profile.tpot_slo_ms > 0.0,
            "hardware profile has invalid SLO values"
        );
        ensure!(
            matches!(profile.page_size, 16 | 32),
            "hardware profile has invalid page size {}",
            profile.page_size
        );
        Ok(profile)
    }

    pub fn predict_decode_ms(&self, batch: usize, maximum_context: usize, fp8: bool) -> f64 {
        let curve = if fp8 {
            &self.decode_fp8
        } else {
            &self.decode_bf16
        };
        curve.predict_decode_interpolated(batch, maximum_context)
    }

    pub fn predict_prefill_ms(&self, tokens: usize) -> f64 {
        let tokens = tokens.max(1);
        if let Some(table) = self.effective_prefill_table() {
            return table.bf16.predict_ms(&PrefillStepFeatures {
                total_new_tokens: tokens,
                num_segments: 1,
                attention_pairs: PrefillStepFeatures::segment_attention_pairs(0, tokens),
                max_segment_tokens: tokens,
                decode_count: 0,
                decode_context_sum: 0,
                emits_logits: true,
                precision: PrefillPrecisionMode::Bf16,
            });
        }
        self.prefill_bf16.predict(1, tokens, tokens)
    }

    pub fn effective_prefill_table(&self) -> Option<PrefillCostTable> {
        if let Some(table) = self.prefill_model {
            return Some(table);
        }
        if self.gpu_name.contains("RTX 5060") {
            return Some(PrefillCostTable::rtx5060_laptop_m34_default());
        }
        None
    }

    /// Predicts latency (ms) of a single pure-prefill or mixed prefill/decode step using
    /// workload-aware features (`total_new_tokens`, `attention_pairs`, `pad128`, `decode_count`,
    /// `emits_logits`, and `precision`).
    pub fn predict_prefill_step_ms(&self, features: &PrefillStepFeatures) -> f64 {
        if let Some(table) = self.effective_prefill_table() {
            // Opt-in approximate prefill modes have `min_batch_tokens = 32` and fall back
            // to exact BF16 below 32 tokens; mirror that exact execution boundary here so
            // small-M steps (e.g. 1-token prefix-checkpoint tails) do not bias online EWMA.
            let eff_precision = if features.total_new_tokens < 32 {
                PrefillPrecisionMode::Bf16
            } else {
                features.precision
            };
            return table.for_precision(eff_precision).predict_ms(features);
        }
        // Fallback for synthetic/uncalibrated curves (e.g. pure-CPU unit tests).
        let base_prefill = self.prefill_bf16.predict(
            1,
            features.total_new_tokens.max(1),
            features.total_new_tokens.max(1),
        );
        if features.decode_count == 0 {
            base_prefill
        } else {
            let avg_ctx = features.decode_context_sum / features.decode_count.max(1);
            let decode_part = self.predict_decode_ms(features.decode_count, avg_ctx.max(1), true);
            base_prefill + decode_part
        }
    }

    /// Predicts total GPU prefill time (ms) for a request with `prefix_tokens` already cached
    /// and `remaining_tokens` still to prefill, accounting for chunking (`max_chunk`), causal
    /// attention pairs per chunk, skipped `lm_head` on intermediate chunks, active decode
    /// co-execution, and active prefill precision mode.
    pub fn predict_request_prefill_ms(
        &self,
        prefix_tokens: usize,
        remaining_tokens: usize,
        max_chunk: usize,
        active_decodes: usize,
        avg_decode_context: usize,
        precision: PrefillPrecisionMode,
    ) -> f64 {
        if remaining_tokens == 0 {
            return 0.0;
        }
        let chunk_cap = max_chunk.max(1);
        let mut cursor = prefix_tokens;
        let mut left = remaining_tokens;
        let mut total_ms = 0.0;
        while left > 0 {
            // When decodes are active, leave room inside a 128-row wave if splitting.
            let q = if left <= chunk_cap {
                left
            } else if active_decodes > 0 && chunk_cap >= 64 {
                let target = chunk_cap.saturating_sub(active_decodes);
                let aligned = (target / self.page_size.max(1)) * self.page_size.max(1);
                aligned.max(self.page_size.max(1)).min(left)
            } else {
                chunk_cap
            };
            let is_final = q == left;
            let mut pairs = PrefillStepFeatures::segment_attention_pairs(cursor, q);
            if active_decodes > 0 {
                pairs = pairs.saturating_add(
                    (active_decodes as u64).saturating_mul(avg_decode_context.max(1) as u64),
                );
            }
            let features = PrefillStepFeatures {
                total_new_tokens: q.saturating_add(active_decodes),
                num_segments: 1usize.saturating_add(active_decodes),
                attention_pairs: pairs,
                max_segment_tokens: q,
                decode_count: active_decodes,
                decode_context_sum: active_decodes.saturating_mul(avg_decode_context),
                emits_logits: is_final || active_decodes > 0,
                precision,
            };
            total_ms += self.predict_prefill_step_ms(&features);
            cursor = cursor.saturating_add(q);
            left = left.saturating_sub(q);
        }
        total_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_points_are_exact_and_unmeasured_interior_is_conservative() -> Result<()> {
        let curve = CostCurve::new(vec![
            CostPoint {
                batch: 1,
                tokens: 1,
                context: 128,
                milliseconds: 7.0,
            },
            CostPoint {
                batch: 8,
                tokens: 1,
                context: 128,
                milliseconds: 8.0,
            },
        ])?;
        assert_eq!(curve.predict(1, 1, 128), 7.0);
        assert_eq!(curve.predict(4, 1, 128), 8.0);
        assert!(curve.predict(16, 1, 128) >= 16.0);
        Ok(())
    }

    #[test]
    fn decode_interpolation_preserves_measurements_and_removes_batch_cliffs() -> Result<()> {
        let curve = CostCurve::new(vec![
            CostPoint {
                batch: 16,
                tokens: 1,
                context: 2048,
                milliseconds: 11.0,
            },
            CostPoint {
                batch: 32,
                tokens: 1,
                context: 2048,
                milliseconds: 16.0,
            },
            CostPoint {
                batch: 64,
                tokens: 1,
                context: 2048,
                milliseconds: 24.0,
            },
            CostPoint {
                batch: 16,
                tokens: 1,
                context: 8192,
                milliseconds: 22.0,
            },
        ])?;
        assert_eq!(curve.predict_decode_interpolated(32, 2048), 16.0);
        let batch_33 = curve.predict_decode_interpolated(33, 2048);
        assert!(batch_33 > 16.0 && batch_33 < 24.0);
        let context_2049 = curve.predict_decode_interpolated(16, 2049);
        assert!(context_2049 > 11.0 && context_2049 < 22.0);
        Ok(())
    }

    #[test]
    fn decode_interpolation_extrapolates_conservatively_outside_grid() -> Result<()> {
        let curve = CostCurve::new(vec![CostPoint {
            batch: 16,
            tokens: 1,
            context: 2048,
            milliseconds: 12.0,
        }])?;
        assert!(curve.predict_decode_interpolated(32, 2048) >= 24.0);
        assert!(curve.predict_decode_interpolated(16, 4096) >= 24.0);
        Ok(())
    }

    #[test]
    fn m35_attention_pairs_and_prefill_cost_model_accuracy() -> Result<()> {
        // Exact causal pair count: q*c + q*(q+1)/2
        assert_eq!(
            PrefillStepFeatures::segment_attention_pairs(0, 512),
            512 * 513 / 2
        );
        assert_eq!(
            PrefillStepFeatures::segment_attention_pairs(1024, 512),
            512 * 1024 + 512 * 513 / 2
        );

        let table = PrefillCostTable::rtx5060_laptop_m34_default();
        let model = HardwareCostModel {
            schema_version: 1,
            gpu_name: "NVIDIA GeForce RTX 5060 Laptop GPU".into(),
            page_size: 16,
            decode_bf16: CostCurve::new(vec![CostPoint {
                batch: 1,
                tokens: 1,
                context: 128,
                milliseconds: 6.5,
            }])?,
            decode_fp8: CostCurve::new(vec![CostPoint {
                batch: 1,
                tokens: 1,
                context: 128,
                milliseconds: 5.5,
            }])?,
            prefill_bf16: CostCurve::new(vec![CostPoint {
                batch: 1,
                tokens: 512,
                context: 512,
                milliseconds: 39.76,
            }])?,
            prefill_model: Some(table),
            interactive_prompt_limit: 2048,
            ttft_slo_ms: 400.0,
            tpot_slo_ms: 50.0,
        };

        // Context-aware: extending c=1024 with q=512 must cost more than cold c=0 with q=512.
        let cold_512 =
            model.predict_request_prefill_ms(0, 512, 512, 0, 0, PrefillPrecisionMode::Bf16);
        let ext_c1024 =
            model.predict_request_prefill_ms(1024, 512, 512, 0, 0, PrefillPrecisionMode::Bf16);
        assert!(
            ext_c1024 > cold_512 + 3.0,
            "expected context-aware growth: cold={cold_512:.2} ext={ext_c1024:.2}"
        );

        // Held-out 1825-token 4-chunk prefill accuracy vs M34 measurements (160.11 ms BF16, 78.62 ms MXFP8-All).
        let pred_bf16 =
            model.predict_request_prefill_ms(0, 1825, 512, 0, 0, PrefillPrecisionMode::Bf16);
        let pred_mxfp8 =
            model.predict_request_prefill_ms(0, 1825, 512, 0, 0, PrefillPrecisionMode::Mxfp8All);
        assert!(
            (pred_bf16 - 160.11).abs() < 6.0,
            "BF16 1825-tok chunked prediction out of tolerance: {pred_bf16:.2}"
        );
        assert!(
            (pred_mxfp8 - 78.62).abs() < 4.0,
            "MXFP8-All 1825-tok chunked prediction out of tolerance: {pred_mxfp8:.2}"
        );
        assert!(pred_mxfp8 < pred_bf16 * 0.55);
        Ok(())
    }
}
