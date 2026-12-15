use anyhow::{Result, ensure};

use super::{HardwareCostModel, RequestPhase, RequestSlotId, RequestSlots};

const DECODE_TAIL_CONTEXT_THRESHOLD: usize = 1536;
const DECODE_TAIL_QUEUE_THRESHOLD: usize = 24;

#[derive(Debug, Clone, Copy)]
pub struct SchedulerConfig {
    pub step_budget_ms: f64,
    pub ttft_slo_us: u64,
    pub tpot_slo_us: u64,
    pub fp8_decode: bool,
    pub maximum_prefill_tokens: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            step_budget_ms: 40.0,
            ttft_slo_us: 400_000,
            tpot_slo_us: 50_000,
            fp8_decode: true,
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

#[derive(Debug)]
pub struct BatchPlan {
    work: Vec<ScheduledWork>,
    pub predicted_ms: f64,
    pub decode_count: usize,
    pub prefill_tokens: usize,
    pub decode_regime: DecodeRegime,
}

impl BatchPlan {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            work: Vec::with_capacity(capacity),
            predicted_ms: 0.0,
            decode_count: 0,
            prefill_tokens: 0,
            decode_regime: DecodeRegime::ShortInteractive,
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

    pub fn online_latency_scale(&self, regime: DecodeRegime) -> f64 {
        self.regime_scales[regime as usize]
    }

    pub fn regime_samples(&self, regime: DecodeRegime) -> u64 {
        self.regime_samples[regime as usize]
    }

    pub fn mean_prediction_error_ms(&self, regime: DecodeRegime) -> Option<f64> {
        let idx = regime as usize;
        (self.regime_samples[idx] > 0)
            .then(|| self.regime_abs_err_ms[idx] / self.regime_samples[idx] as f64)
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
        self.prefill_order.clear();

        let mut maximum_context = 1usize;
        let mut total_attended_tokens = 0usize;
        for (index, request) in requests.entries().iter().enumerate() {
            if request.phase == RequestPhase::Decoding {
                self.plan.work.push(ScheduledWork::Decode {
                    slot: RequestSlotId(index as u32),
                });
                let len = request.tokens().len();
                maximum_context = maximum_context.max(len);
                total_attended_tokens = total_attended_tokens.saturating_add(len);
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
            self.cost.predict_decode_ms(
                self.plan.decode_count,
                effective_context,
                self.config.fp8_decode,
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
                let projected_ms = self.cost.predict_decode_ms(
                    projected_count,
                    projected_context,
                    self.config.fp8_decode,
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

        for &(_, slot) in &self.prefill_order {
            if self.plan.prefill_tokens >= self.config.maximum_prefill_tokens {
                break;
            }
            let Ok(request) = requests.get(slot) else {
                continue;
            };
            let remaining = request.prompt_len.saturating_sub(request.prefilled).min(
                self.config
                    .maximum_prefill_tokens
                    .saturating_sub(self.plan.prefill_tokens),
            );
            if remaining == 0 {
                continue;
            }

            let mut chunk = 0usize;
            for candidate in [512usize, 256, 128, 64, 32, 16, 8, 4, 2, 1] {
                if candidate > remaining {
                    continue;
                }
                let total_prefill = self.plan.prefill_tokens.saturating_add(candidate);
                if self.cost.predict_prefill_ms(total_prefill) <= remaining_budget {
                    chunk = candidate;
                    break;
                }
            }
            if chunk == 0 {
                break;
            }

            self.plan.work.push(ScheduledWork::Prefill {
                slot,
                tokens: chunk,
            });
            self.plan.prefill_tokens = self.plan.prefill_tokens.saturating_add(chunk);
        }

        if self.plan.prefill_tokens > 0 {
            self.plan.predicted_ms =
                decode_ms + self.cost.predict_prefill_ms(self.plan.prefill_tokens);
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
}
