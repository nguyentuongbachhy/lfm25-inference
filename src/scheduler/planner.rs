use anyhow::{Result, ensure};

use crate::precision::{PrefillPrecisionMode, W4CostProfile};

use super::{HardwareCostModel, PrefillStepFeatures, RequestPhase, RequestSlotId, RequestSlots};

const DECODE_TAIL_CONTEXT_THRESHOLD: usize = 1536;
const DECODE_TAIL_QUEUE_THRESHOLD: usize = 24;

#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    pub step_budget_ms: f64,
    pub ttft_slo_us: u64,
    pub tpot_slo_us: u64,
    pub fp8_decode: bool,
    pub prefill_precision: PrefillPrecisionMode,
    pub w4_cost: W4CostProfile,
    pub maximum_prefill_tokens: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            step_budget_ms: 40.0,
            ttft_slo_us: 400_000,
            tpot_slo_us: 50_000,
            fp8_decode: true,
            prefill_precision: PrefillPrecisionMode::Bf16,
            w4_cost: W4CostProfile::disabled(),
            maximum_prefill_tokens: 512,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduledWork {
    Decode { slot: RequestSlotId },
    Prefill { slot: RequestSlotId, tokens: usize },
}

/// Physical decode execution regime for online EWMA latency calibration.
/// Separating calibration across regimes prevents workload transitions (e.g.,
/// short-context CUDA Graph bursts vs. long-context DRAM-bound batches) from
/// cross-contaminating step-budget predictions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeRegime {
    ShortInteractive = 0,
    LongLowBatch = 1,
    LongHighBatch = 2,
    LargeBatchShort = 3,
}

impl DecodeRegime {
    pub const COUNT: usize = 4;

    pub fn classify(decode_count: usize, effective_context: usize) -> Self {
        if effective_context < 1024 {
            if decode_count <= 16 {
                Self::ShortInteractive
            } else {
                Self::LargeBatchShort
            }
        } else if decode_count <= 8 {
            Self::LongLowBatch
        } else {
            Self::LongHighBatch
        }
    }
}

/// Separate online EWMA calibration regimes for prefill and mixed execution (M35.4).
/// Strictly isolated from `DecodeRegime` so pure decode calibration is never contaminated
/// by prefill or mixed-workload steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillRegime {
    PurePrefill = 0,
    MixedPrefillDecode = 1,
}

impl PrefillRegime {
    pub const COUNT: usize = 2;

    pub fn name(self) -> &'static str {
        match self {
            Self::PurePrefill => "pure_prefill",
            Self::MixedPrefillDecode => "mixed_prefill_decode",
        }
    }
}

#[derive(Debug)]
pub struct BatchPlan {
    work: Vec<ScheduledWork>,
    pub predicted_ms: f64,
    pub decode_count: usize,
    pub prefill_tokens: usize,
    pub decode_regime: DecodeRegime,
    pub prefill_regime: Option<PrefillRegime>,
}

impl BatchPlan {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            work: Vec::with_capacity(capacity),
            predicted_ms: 0.0,
            decode_count: 0,
            prefill_tokens: 0,
            decode_regime: DecodeRegime::ShortInteractive,
            prefill_regime: None,
        }
    }

    pub fn work(&self) -> &[ScheduledWork] {
        &self.work
    }
}

pub struct Scheduler {
    config: SchedulerConfig,
    cost: HardwareCostModel,
    plan: BatchPlan,
    prefill_order: Vec<(u64, RequestSlotId)>,
    regime_scales: [f64; DecodeRegime::COUNT],
    regime_samples: [u64; DecodeRegime::COUNT],
    regime_abs_err_ms: [f64; DecodeRegime::COUNT],
    prefill_regime_scales: [f64; PrefillRegime::COUNT],
    prefill_regime_samples: [u64; PrefillRegime::COUNT],
    prefill_regime_abs_err_ms: [f64; PrefillRegime::COUNT],
}

impl Scheduler {
    pub fn new(capacity: usize, config: SchedulerConfig, cost: HardwareCostModel) -> Result<Self> {
        ensure!(capacity > 0, "scheduler capacity must be positive");
        ensure!(
            config.step_budget_ms.is_finite() && config.step_budget_ms > 0.0,
            "scheduler step budget must be positive"
        );
        Ok(Self {
            config,
            cost,
            plan: BatchPlan::with_capacity(capacity.saturating_add(1)),
            prefill_order: Vec::with_capacity(capacity),
            regime_scales: [1.0; DecodeRegime::COUNT],
            regime_samples: [0; DecodeRegime::COUNT],
            regime_abs_err_ms: [0.0; DecodeRegime::COUNT],
            prefill_regime_scales: [1.0; PrefillRegime::COUNT],
            prefill_regime_samples: [0; PrefillRegime::COUNT],
            prefill_regime_abs_err_ms: [0.0; PrefillRegime::COUNT],
        })
    }

    /// Updates bounded online EWMA latency calibration for the active decode
    /// execution regime using a multiplicative update
    /// `scale' = scale * ((1 - alpha) + alpha * (observed / predicted))` so
    /// that when `predicted = scale * base`, the fixed point is `observed / base`.
    pub fn observe_step_latency(
        &mut self,
        regime: DecodeRegime,
        predicted_ms: f64,
        observed_gpu_ms: f64,
    ) {
        if !predicted_ms.is_finite()
            || !observed_gpu_ms.is_finite()
            || predicted_ms <= 0.1
            || observed_gpu_ms <= 0.0
        {
            return;
        }
        let idx = regime as usize;
        let ratio = (observed_gpu_ms / predicted_ms).clamp(0.5, 2.0);
        const ALPHA: f64 = 0.1;
        self.regime_scales[idx] =
            (self.regime_scales[idx] * ((1.0 - ALPHA) + ALPHA * ratio)).clamp(0.5, 2.0);
        self.regime_samples[idx] = self.regime_samples[idx].saturating_add(1);
        self.regime_abs_err_ms[idx] += (predicted_ms - observed_gpu_ms).abs();
    }

    /// Updates bounded online EWMA latency calibration for pure-prefill or mixed steps,
    /// kept strictly separate from pure-decode calibration (M35.4).
    pub fn observe_prefill_step_latency(
        &mut self,
        regime: PrefillRegime,
        predicted_ms: f64,
        observed_gpu_ms: f64,
    ) {
        if !predicted_ms.is_finite()
            || !observed_gpu_ms.is_finite()
            || predicted_ms <= 0.1
            || observed_gpu_ms <= 0.0
        {
            return;
        }
        let idx = regime as usize;
        let ratio = (observed_gpu_ms / predicted_ms).clamp(0.5, 2.0);
        const ALPHA: f64 = 0.12;
        self.prefill_regime_scales[idx] =
            (self.prefill_regime_scales[idx] * ((1.0 - ALPHA) + ALPHA * ratio)).clamp(0.5, 2.0);
        self.prefill_regime_samples[idx] = self.prefill_regime_samples[idx].saturating_add(1);
        self.prefill_regime_abs_err_ms[idx] += (predicted_ms - observed_gpu_ms).abs();
    }

    pub fn online_latency_scale(&self, regime: DecodeRegime) -> f64 {
        self.regime_scales[regime as usize]
    }

    pub fn online_prefill_latency_scale(&self, regime: PrefillRegime) -> f64 {
        self.prefill_regime_scales[regime as usize]
    }

    pub fn regime_samples(&self, regime: DecodeRegime) -> u64 {
        self.regime_samples[regime as usize]
    }

    pub fn prefill_regime_samples(&self, regime: PrefillRegime) -> u64 {
        self.prefill_regime_samples[regime as usize]
    }

    pub fn mean_prediction_error_ms(&self, regime: DecodeRegime) -> Option<f64> {
        let idx = regime as usize;
        (self.regime_samples[idx] > 0)
            .then(|| self.regime_abs_err_ms[idx] / self.regime_samples[idx] as f64)
    }

    pub fn mean_prefill_prediction_error_ms(&self, regime: PrefillRegime) -> Option<f64> {
        let idx = regime as usize;
        (self.prefill_regime_samples[idx] > 0)
            .then(|| self.prefill_regime_abs_err_ms[idx] / self.prefill_regime_samples[idx] as f64)
    }

    /// Computes effective context for heterogeneous decode batches (75% mean
    /// attended context + 25% straggler max context; identical to `max_context`
    /// for homogeneous batches).
    pub fn effective_decode_context(
        decode_count: usize,
        total_attended_tokens: usize,
        maximum_context: usize,
    ) -> usize {
        if decode_count <= 1 {
            return maximum_context.max(1);
        }
        let mean_ctx = total_attended_tokens / decode_count;
        ((mean_ctx.saturating_mul(3).saturating_add(maximum_context)) / 4).max(1)
    }

    pub fn schedule(&mut self, requests: &RequestSlots, now_us: u64) -> &BatchPlan {
        self.plan.work.clear();
        self.plan.predicted_ms = 0.0;
        self.plan.decode_count = 0;
        self.plan.prefill_tokens = 0;
        self.plan.prefill_regime = None;
        self.prefill_order.clear();

        let mut maximum_context = 1usize;
        let mut total_attended_tokens = 0usize;
        let mut tightest_decode_headroom_us = u64::MAX;
        for (index, request) in requests.entries().iter().enumerate() {
            if request.phase == RequestPhase::Decoding {
                self.plan.work.push(ScheduledWork::Decode {
                    slot: RequestSlotId(index as u32),
                });
                let len = request.tokens().len();
                maximum_context = maximum_context.max(len);
                total_attended_tokens = total_attended_tokens.saturating_add(len);
                tightest_decode_headroom_us = tightest_decode_headroom_us
                    .min(request.next_token_deadline_us.saturating_sub(now_us));
            }
        }
        self.plan.work.sort_unstable_by_key(|work| match work {
            ScheduledWork::Decode { slot } => requests
                .get(*slot)
                .map(|request| request.next_token_deadline_us.saturating_sub(now_us))
                .unwrap_or(u64::MAX),
            ScheduledWork::Prefill { .. } => u64::MAX,
        });
        self.plan.decode_count = self.plan.work.len();
        let effective_context = Self::effective_decode_context(
            self.plan.decode_count,
            total_attended_tokens,
            maximum_context,
        );
        let regime = DecodeRegime::classify(self.plan.decode_count, effective_context);
        self.plan.decode_regime = regime;
        let decode_ms = if self.plan.decode_count == 0 {
            0.0
        } else {
            self.cost.predict_decode_ms_with_w4(
                self.plan.decode_count,
                effective_context,
                self.config.fp8_decode,
                self.config.w4_cost,
            ) * self.regime_scales[regime as usize]
        };
        self.plan.predicted_ms = decode_ms;

        let remaining_budget = (self.config.step_budget_ms - decode_ms).max(0.0);
        if remaining_budget <= 0.0 || self.config.maximum_prefill_tokens == 0 {
            return &self.plan;
        }

        for (index, request) in requests.entries().iter().enumerate() {
            if request.phase != RequestPhase::QueuedPrefill
                || request.prefilled >= request.prompt_len
            {
                continue;
            }
            let urgency = request
                .first_token_deadline_us
                .saturating_sub(now_us)
                .saturating_sub(now_us.saturating_sub(request.arrival_us) / 4);
            self.prefill_order
                .push((urgency, RequestSlotId(index as u32)));
        }
        self.prefill_order.sort_unstable_by_key(|entry| entry.0);

        let page_size = self.cost.page_size;
        let tail_pressure = self.prefill_order.len() >= DECODE_TAIL_QUEUE_THRESHOLD
            && self.prefill_order.iter().any(|&(_, slot)| {
                requests.get(slot).is_ok_and(|request| {
                    let remaining = request.prompt_len.saturating_sub(request.prefilled);
                    request.prefilled >= DECODE_TAIL_CONTEXT_THRESHOLD
                        && remaining > 0
                        && remaining <= page_size
                })
            });

        if tail_pressure {
            // Keep this step decode-only. Any regular (>1-token) prefill segment
            // would make the whole ragged attention batch fall back to the
            // generic prefill path, defeating the purpose of singleton tails.
            let mut singleton_count = 0usize;
            let mut singleton_context = maximum_context;
            for &(_, slot) in &self.prefill_order {
                let Ok(request) = requests.get(slot) else {
                    continue;
                };
                let remaining = request.prompt_len.saturating_sub(request.prefilled);
                if request.prefilled == 0 || remaining == 0 || remaining > page_size {
                    continue;
                }

                let projected_count = self
                    .plan
                    .decode_count
                    .saturating_add(singleton_count)
                    .saturating_add(1);
                let projected_context = singleton_context.max(request.prefilled.saturating_add(1));
                let projected_regime = DecodeRegime::classify(projected_count, projected_context);
                let projected_ms = self.cost.predict_decode_ms_with_w4(
                    projected_count,
                    projected_context,
                    self.config.fp8_decode,
                    self.config.w4_cost,
                ) * self.regime_scales[projected_regime as usize];
                if projected_ms >= self.config.step_budget_ms
                    || projected_ms * 1000.0 >= self.config.tpot_slo_us as f64
                {
                    break;
                }

                self.plan
                    .work
                    .push(ScheduledWork::Prefill { slot, tokens: 1 });
                self.plan.prefill_tokens = self.plan.prefill_tokens.saturating_add(1);
                singleton_count = singleton_count.saturating_add(1);
                singleton_context = projected_context;
                self.plan.predicted_ms = projected_ms;
            }
            return &self.plan;
        }

        let decode_count = self.plan.decode_count;
        let prefill_regime = if decode_count == 0 {
            PrefillRegime::PurePrefill
        } else {
            PrefillRegime::MixedPrefillDecode
        };
        let prefill_scale = self.prefill_regime_scales[prefill_regime as usize];
        // Deadline-aware step budget:
        // - When active decodes are present, bound total mixed step latency by both
        //   `step_budget_ms` and the tightest decode deadline headroom (leaving 3 ms safety
        //   margin for D2H + host jitter) so TPOT SLO is never compromised.
        // - When no decodes are active, allow a single max-chunk prefill step (up to 55 ms,
        //   bounded by `maximum_prefill_tokens`) so deep chunks (e.g. c=1024+q=512 at 45.7 ms)
        //   are not artificially fragmented when no decode is waiting.
        let step_cap_ms = if decode_count > 0 {
            let tpot_cap = (self.config.tpot_slo_us as f64 / 1000.0 - 3.0).max(decode_ms);
            let deadline_cap = if tightest_decode_headroom_us < u64::MAX {
                (tightest_decode_headroom_us as f64 / 1000.0 - 3.0).max(decode_ms)
            } else {
                tpot_cap
            };
            self.config.step_budget_ms.min(tpot_cap).min(deadline_cap)
        } else {
            self.config.step_budget_ms
        };
        if decode_count > 0 && step_cap_ms <= decode_ms {
            return &self.plan;
        }
        let single_pure_prefill_cap_ms = if decode_count == 0 {
            self.config.step_budget_ms.max(55.0)
        } else {
            step_cap_ms
        };

        let mut scheduled_pairs: u64 = if decode_count > 0 {
            total_attended_tokens as u64
        } else {
            0
        };
        let mut scheduled_segments: usize = decode_count;
        let mut scheduled_max_seg: usize = usize::from(decode_count > 0);
        let mut scheduled_emits: bool = decode_count > 0;
        let mut scheduled_predicted_ms = decode_ms;

        let eval_step_ms = |cand_q: usize,
                            cand_prefix: usize,
                            cand_emits: bool,
                            cur_prefill: usize,
                            cur_pairs: u64,
                            cur_segs: usize,
                            cur_max_seg: usize,
                            cur_emits: bool|
         -> f64 {
            let new_pairs = cur_pairs.saturating_add(PrefillStepFeatures::segment_attention_pairs(
                cand_prefix,
                cand_q,
            ));
            let features = PrefillStepFeatures {
                total_new_tokens: decode_count
                    .saturating_add(cur_prefill)
                    .saturating_add(cand_q),
                num_segments: cur_segs.saturating_add(1),
                attention_pairs: new_pairs,
                max_segment_tokens: cur_max_seg.max(cand_q),
                decode_count,
                decode_context_sum: total_attended_tokens,
                emits_logits: cur_emits || cand_emits,
                precision: self.config.prefill_precision,
            };
            (self
                .cost
                .predict_prefill_step_ms_with_w4(&features, self.config.w4_cost)
                * prefill_scale)
                .max(decode_ms)
        };

        for &(_, slot) in &self.prefill_order {
            if self.plan.prefill_tokens >= self.config.maximum_prefill_tokens {
                break;
            }
            let Ok(request) = requests.get(slot) else {
                continue;
            };
            let full_remaining = request.prompt_len.saturating_sub(request.prefilled);
            let remaining = full_remaining.min(
                self.config
                    .maximum_prefill_tokens
                    .saturating_sub(self.plan.prefill_tokens),
            );
            if remaining == 0 {
                continue;
            }
            let budget_for_this = if self.plan.prefill_tokens == 0 && decode_count == 0 {
                single_pure_prefill_cap_ms
            } else {
                step_cap_ms
            };

            // Adaptive non-pow2 chunk selection (M35.3):
            // 1. Try exact `remaining` first (no forced power-of-2 fragmentation!).
            // 2. When splitting (`q < full_remaining`), align to `page_size` (16-tok) boundaries
            //    to preserve radix prefix-cache checkpoints, and when `decode_count > 0` check
            //    128-row Tensor Core GEMM wave alignment so a small spill (e.g. 512+8=520) does
            //    not pay a +5.5..11.5 ms wave-quantization cliff.
            let mut chosen_chunk = 0usize;
            let mut chosen_ms = 0.0f64;

            let fits_budget = |cand_q: usize| -> Option<f64> {
                if cand_q == 0 || cand_q > remaining {
                    return None;
                }
                let cand_emits = cand_q == full_remaining;
                let pred = eval_step_ms(
                    cand_q,
                    request.prefilled,
                    cand_emits,
                    self.plan.prefill_tokens,
                    scheduled_pairs,
                    scheduled_segments,
                    scheduled_max_seg,
                    scheduled_emits,
                );
                (pred <= budget_for_this).then_some(pred)
            };

            let total_if_remaining = decode_count
                .saturating_add(self.plan.prefill_tokens)
                .saturating_add(remaining);
            let wave_rem = total_if_remaining % 128;
            // In mixed steps, if splitting a long prompt and `total_if_remaining` barely spills
            // over a 128-row GEMM tile, try the page-aligned wave-fitting chunk first!
            let prefer_wave_aligned = decode_count > 0
                && remaining < full_remaining
                && total_if_remaining > 128
                && wave_rem > 0
                && wave_rem <= 32;
            if prefer_wave_aligned {
                let target = remaining.saturating_sub(wave_rem);
                let aligned = (target / page_size.max(1)) * page_size.max(1);
                if let Some(pred) = fits_budget(aligned) {
                    chosen_chunk = aligned;
                    chosen_ms = pred;
                }
            }
            if chosen_chunk == 0 {
                if let Some(pred) = fits_budget(remaining) {
                    chosen_chunk = remaining;
                    chosen_ms = pred;
                } else {
                    // Step down by `page_size` multiples from `remaining` to find the largest
                    // page-aligned chunk fitting inside `budget_for_this`.
                    let mut q = (remaining / page_size.max(1)) * page_size.max(1);
                    if q == remaining {
                        q = q.saturating_sub(page_size.max(1));
                    }
                    while q >= page_size.max(1) {
                        if let Some(pred) = fits_budget(q) {
                            chosen_chunk = q;
                            chosen_ms = pred;
                            break;
                        }
                        q = q.saturating_sub(page_size.max(1));
                    }
                    // Only consider sub-page chunks if the entire remaining prompt is < page_size
                    // (or if there are no active decodes and we must make forward progress).
                    if chosen_chunk == 0 && (remaining < page_size || decode_count == 0) {
                        for &small in &[8usize, 4, 2, 1] {
                            if small < remaining
                                && let Some(pred) = fits_budget(small)
                            {
                                chosen_chunk = small;
                                chosen_ms = pred;
                                break;
                            }
                        }
                    }
                }
            }

            if chosen_chunk == 0 {
                // If no decode is active and no prefill has been scheduled yet, always make
                // forward progress with at least 1 page (or `remaining`) to guarantee
                // starvation freedom even if online scale is temporarily inflated.
                if decode_count == 0 && self.plan.prefill_tokens == 0 {
                    let fallback_q = remaining.min(page_size.max(1));
                    let cand_emits = fallback_q == full_remaining;
                    chosen_chunk = fallback_q;
                    chosen_ms = eval_step_ms(
                        fallback_q,
                        request.prefilled,
                        cand_emits,
                        0,
                        scheduled_pairs,
                        scheduled_segments,
                        scheduled_max_seg,
                        scheduled_emits,
                    );
                } else {
                    break;
                }
            }

            self.plan.work.push(ScheduledWork::Prefill {
                slot,
                tokens: chosen_chunk,
            });
            self.plan.prefill_tokens = self.plan.prefill_tokens.saturating_add(chosen_chunk);
            scheduled_pairs = scheduled_pairs.saturating_add(
                PrefillStepFeatures::segment_attention_pairs(request.prefilled, chosen_chunk),
            );
            scheduled_segments = scheduled_segments.saturating_add(1);
            scheduled_max_seg = scheduled_max_seg.max(chosen_chunk);
            scheduled_emits = scheduled_emits || (chosen_chunk == full_remaining);
            scheduled_predicted_ms = chosen_ms;
        }

        if self.plan.prefill_tokens > 0 {
            self.plan.predicted_ms = scheduled_predicted_ms;
            self.plan.prefill_regime = Some(prefill_regime);
        }
        &self.plan
    }
}

#[cfg(test)]
mod tests {
    use crate::scheduler::{CostCurve, CostPoint, RequestInit};

    use super::*;

    fn cost_model() -> Result<HardwareCostModel> {
        let decode_points = vec![
            CostPoint {
                batch: 1,
                tokens: 1,
                context: 128,
                milliseconds: 6.0,
            },
            CostPoint {
                batch: 64,
                tokens: 1,
                context: 2048,
                milliseconds: 20.0,
            },
        ];
        Ok(HardwareCostModel {
            schema_version: 1,
            gpu_name: "test".into(),
            page_size: 16,
            decode_bf16: CostCurve::new(decode_points.clone())?,
            decode_fp8: CostCurve::new(decode_points)?,
            prefill_bf16: CostCurve::new(vec![CostPoint {
                batch: 1,
                tokens: 128,
                context: 128,
                milliseconds: 10.0,
            }])?,
            prefill_model: None,
            interactive_prompt_limit: 2048,
            ttft_slo_ms: 400.0,
            tpot_slo_ms: 50.0,
        })
    }

    #[test]
    fn decode_is_scheduled_before_aged_prefill_without_reallocation() -> Result<()> {
        let mut slots = RequestSlots::new(3, 1024)?;
        let decode = slots.acquire().expect("decode slot");
        slots.get_mut(decode)?.initialize(RequestInit::new(
            1,
            &[1],
            512,
            0,
            400_000,
            50_000,
            32,
        ))?;
        slots.get_mut(decode)?.phase = RequestPhase::Decoding;
        let prefill = slots.acquire().expect("prefill slot");
        slots
            .get_mut(prefill)?
            .initialize(RequestInit::new(2, &[2; 256], 512, 0, 400_000, 50_000, 32))?;
        let mut scheduler = Scheduler::new(3, SchedulerConfig::default(), cost_model()?)?;
        let capacity = scheduler.plan.work.capacity();
        let prefill_capacity = scheduler.prefill_order.capacity();
        let plan = scheduler.schedule(&slots, 10_000);
        assert!(matches!(plan.work()[0], ScheduledWork::Decode { .. }));
        assert!(plan.prefill_tokens > 0);
        assert_eq!(scheduler.plan.work.capacity(), capacity);
        assert_eq!(scheduler.prefill_order.capacity(), prefill_capacity);
        Ok(())
    }

    #[test]
    fn packs_multiple_short_prefills_into_one_step() -> Result<()> {
        let mut slots = RequestSlots::new(4, 1024)?;
        for request_id in 1..=3u64 {
            let slot = slots.acquire().expect("prefill slot");
            slots.get_mut(slot)?.initialize(RequestInit::new(
                request_id, &[2; 32], 128, 0, 400_000, 50_000, 8,
            ))?;
        }
        let mut scheduler = Scheduler::new(4, SchedulerConfig::default(), cost_model()?)?;
        let plan = scheduler.schedule(&slots, 10_000);
        let prefills = plan
            .work()
            .iter()
            .filter(|work| matches!(work, ScheduledWork::Prefill { .. }))
            .count();
        assert_eq!(prefills, 3);
        assert_eq!(plan.prefill_tokens, 96);
        assert!(plan.predicted_ms <= SchedulerConfig::default().step_budget_ms);
        Ok(())
    }

    #[test]
    fn large_long_context_tail_burst_is_decode_only() -> Result<()> {
        let request_count = DECODE_TAIL_QUEUE_THRESHOLD;
        let mut slots = RequestSlots::new(request_count, 4096)?;
        for request_id in 0..request_count {
            let slot = slots.acquire().expect("tail slot");
            slots.get_mut(slot)?.initialize(RequestInit::new(
                request_id as u64,
                &[2; 2048],
                2176,
                0,
                400_000,
                50_000,
                136,
            ))?;
            slots.get_mut(slot)?.prefilled = 2032;
        }
        let mut scheduler =
            Scheduler::new(request_count, SchedulerConfig::default(), cost_model()?)?;
        let plan = scheduler.schedule(&slots, 10_000);
        let tail_prefills = plan
            .work()
            .iter()
            .filter_map(|work| match work {
                ScheduledWork::Prefill { tokens, .. } => Some(*tokens),
                ScheduledWork::Decode { .. } => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(tail_prefills.len(), request_count);
        assert!(tail_prefills.iter().all(|tokens| *tokens == 1));
        assert_eq!(plan.prefill_tokens, request_count);
        assert!(plan.predicted_ms < SchedulerConfig::default().step_budget_ms);
        Ok(())
    }

    #[test]
    fn long_tail_pressure_forces_short_cached_tails_to_singletons_too() -> Result<()> {
        let request_count = DECODE_TAIL_QUEUE_THRESHOLD;
        let long_count = 4usize;
        let mut slots = RequestSlots::new(request_count, 4096)?;
        for request_id in 0..request_count {
            let slot = slots.acquire().expect("mixed tail slot");
            if request_id < long_count {
                slots.get_mut(slot)?.initialize(RequestInit::new(
                    request_id as u64,
                    &[2; 2048],
                    2176,
                    0,
                    400_000,
                    50_000,
                    136,
                ))?;
                slots.get_mut(slot)?.prefilled = 2032;
            } else {
                slots.get_mut(slot)?.initialize(RequestInit::new(
                    request_id as u64,
                    &[2; 128],
                    256,
                    0,
                    400_000,
                    50_000,
                    16,
                ))?;
                slots.get_mut(slot)?.prefilled = 112;
            }
        }
        let mut scheduler =
            Scheduler::new(request_count, SchedulerConfig::default(), cost_model()?)?;
        let plan = scheduler.schedule(&slots, 10_000);
        let prefills = plan
            .work()
            .iter()
            .filter_map(|work| match work {
                ScheduledWork::Prefill { tokens, .. } => Some(*tokens),
                ScheduledWork::Decode { .. } => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(prefills.len(), request_count);
        assert!(prefills.iter().all(|tokens| *tokens == 1));
        Ok(())
    }

    #[test]
    fn small_long_context_tail_batch_keeps_chunked_prefill() -> Result<()> {
        let request_count = 8usize;
        let mut slots = RequestSlots::new(request_count, 4096)?;
        for request_id in 0..request_count {
            let slot = slots.acquire().expect("tail slot");
            slots.get_mut(slot)?.initialize(RequestInit::new(
                request_id as u64,
                &[2; 2048],
                2176,
                0,
                400_000,
                50_000,
                136,
            ))?;
            slots.get_mut(slot)?.prefilled = 2032;
        }
        let mut scheduler =
            Scheduler::new(request_count, SchedulerConfig::default(), cost_model()?)?;
        let plan = scheduler.schedule(&slots, 10_000);
        let tail_prefills = plan
            .work()
            .iter()
            .filter_map(|work| match work {
                ScheduledWork::Prefill { tokens, .. } => Some(*tokens),
                ScheduledWork::Decode { .. } => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(tail_prefills.len(), request_count);
        assert!(tail_prefills.iter().all(|tokens| *tokens == 16));
        Ok(())
    }

    #[test]
    fn adaptive_effective_context_and_online_ewma_calibration() -> Result<()> {
        // Homogeneous batch: effective == max
        assert_eq!(Scheduler::effective_decode_context(8, 8 * 1024, 1024), 1024);
        // Heterogeneous batch (1x 2048 + 7x 64 = 2496 total, mean=312):
        // effective = (3*312 + 2048)/4 = 746 (avoids 6.6x max-only overestimate)
        let eff = Scheduler::effective_decode_context(8, 2048 + 7 * 64, 2048);
        assert!(
            eff > 312 && eff < 1000,
            "unexpected effective context {eff}"
        );

        let mut scheduler = Scheduler::new(8, SchedulerConfig::default(), cost_model()?)?;
        assert!(
            (scheduler.online_latency_scale(DecodeRegime::ShortInteractive) - 1.0).abs() < 1e-9
        );
        assert!((scheduler.online_latency_scale(DecodeRegime::LongHighBatch) - 1.0).abs() < 1e-9);
        // Simulate interleaved workload shifts across two distinct regimes:
        // ShortInteractive runs at 0.80x base, LongHighBatch runs at 1.30x base.
        // Regime separation must converge BOTH scales independently without cross-contamination.
        let base_ms = 10.0;
        for _ in 0..45 {
            let p_short = base_ms * scheduler.online_latency_scale(DecodeRegime::ShortInteractive);
            scheduler.observe_step_latency(DecodeRegime::ShortInteractive, p_short, 8.0);
            let p_long = base_ms * scheduler.online_latency_scale(DecodeRegime::LongHighBatch);
            scheduler.observe_step_latency(DecodeRegime::LongHighBatch, p_long, 13.0);
        }
        assert!(
            (scheduler.online_latency_scale(DecodeRegime::ShortInteractive) - 0.8).abs() < 0.01,
            "short regime did not converge to 0.80: {}",
            scheduler.online_latency_scale(DecodeRegime::ShortInteractive)
        );
        assert!(
            (scheduler.online_latency_scale(DecodeRegime::LongHighBatch) - 1.3).abs() < 0.01,
            "long regime did not converge to 1.30: {}",
            scheduler.online_latency_scale(DecodeRegime::LongHighBatch)
        );
        // Unobserved regime stays cleanly at 1.0
        assert!((scheduler.online_latency_scale(DecodeRegime::LongLowBatch) - 1.0).abs() < 1e-9);
        assert!(
            scheduler
                .mean_prediction_error_ms(DecodeRegime::ShortInteractive)
                .unwrap()
                > 0.0
        );
        Ok(())
    }

    #[test]
    fn m35_adaptive_non_pow2_chunking_wave_alignment_and_isolated_prefill_ewma() -> Result<()> {
        let rtx_decode = CostCurve::new(vec![
            CostPoint {
                batch: 1,
                tokens: 1,
                context: 128,
                milliseconds: 5.5,
            },
            CostPoint {
                batch: 16,
                tokens: 1,
                context: 128,
                milliseconds: 7.5,
            },
            CostPoint {
                batch: 1,
                tokens: 1,
                context: 2048,
                milliseconds: 6.5,
            },
            CostPoint {
                batch: 16,
                tokens: 1,
                context: 2048,
                milliseconds: 11.5,
            },
        ])?;
        let mut rtx_cost = cost_model()?;
        rtx_cost.gpu_name = "NVIDIA GeForce RTX 5060 Laptop GPU".into();
        rtx_cost.decode_bf16 = rtx_decode.clone();
        rtx_cost.decode_fp8 = rtx_decode;
        rtx_cost.prefill_model =
            Some(crate::scheduler::PrefillCostTable::rtx5060_laptop_m34_default());

        // 1. Non-pow2 final chunk: 289 remaining tokens runs in ONE step (not 256+32+1!).
        let mut slots = RequestSlots::new(16, 4096)?;
        let slot = slots.acquire().expect("slot");
        slots.get_mut(slot)?.initialize(RequestInit::new(
            1, &[7; 1825], 2048, 0, 400_000, 50_000, 128,
        ))?;
        slots.get_mut(slot)?.prefilled = 1536;
        let mut scheduler = Scheduler::new(16, SchedulerConfig::default(), rtx_cost.clone())?;
        let plan = scheduler.schedule(&slots, 10_000);
        assert_eq!(
            plan.prefill_tokens, 289,
            "expected exact 289-token final chunk"
        );
        assert_eq!(plan.prefill_regime, Some(PrefillRegime::PurePrefill));

        // 2. Mixed wave-alignment: 8 active decodes + 1024-token queued prefill.
        // Instead of spilling 512+8=520 into a 5th 128-row Tensor Core wave, scheduler packs
        // page-aligned <= 496 (total <= 504) or fits cleanly inside the 40ms budget.
        let mut mixed_slots = RequestSlots::new(16, 4096)?;
        for id in 0..8u64 {
            let d = mixed_slots.acquire().expect("decode slot");
            mixed_slots.get_mut(d)?.initialize(RequestInit::new(
                id + 10,
                &[3; 512],
                640,
                0,
                400_000,
                50_000,
                40,
            ))?;
            mixed_slots.get_mut(d)?.phase = RequestPhase::Decoding;
        }
        let p = mixed_slots.acquire().expect("prefill slot");
        mixed_slots.get_mut(p)?.initialize(RequestInit::new(
            99, &[5; 1024], 1152, 0, 400_000, 50_000, 72,
        ))?;
        let mut mixed_sched = Scheduler::new(
            16,
            SchedulerConfig {
                prefill_precision: PrefillPrecisionMode::Mxfp8All,
                ..SchedulerConfig::default()
            },
            rtx_cost,
        )?;
        let mixed_plan = mixed_sched.schedule(&mixed_slots, 10_000);
        assert_eq!(mixed_plan.decode_count, 8);
        assert_eq!(
            mixed_plan.prefill_regime,
            Some(PrefillRegime::MixedPrefillDecode)
        );
        // Must pick wave-aligned 496 (total 504 <= 512, page-aligned) instead of 512 (total 520 spill)!
        assert_eq!(
            mixed_plan.prefill_tokens, 496,
            "expected wave-aligned 496-token chunk under 8 decodes, got {}",
            mixed_plan.prefill_tokens
        );
        assert!(mixed_plan.predicted_ms <= 40.0);

        // 3. Separate online EWMA calibration: prefill & mixed converge independently and
        // never perturb pure decode scales.
        for _ in 0..45 {
            let p_pure =
                40.0 * mixed_sched.online_prefill_latency_scale(PrefillRegime::PurePrefill);
            mixed_sched.observe_prefill_step_latency(PrefillRegime::PurePrefill, p_pure, 48.0);
            let p_mix =
                25.0 * mixed_sched.online_prefill_latency_scale(PrefillRegime::MixedPrefillDecode);
            mixed_sched.observe_prefill_step_latency(
                PrefillRegime::MixedPrefillDecode,
                p_mix,
                20.0,
            );
        }
        assert!(
            (mixed_sched.online_prefill_latency_scale(PrefillRegime::PurePrefill) - 1.2).abs()
                < 0.02
        );
        assert!(
            (mixed_sched.online_prefill_latency_scale(PrefillRegime::MixedPrefillDecode) - 0.8)
                .abs()
                < 0.02
        );
        assert!(
            (mixed_sched.online_latency_scale(DecodeRegime::ShortInteractive) - 1.0).abs() < 1e-9
        );
        Ok(())
    }
}
