use anyhow::{Result, ensure};
#[cfg(feature = "cuda")]
use half::bf16;

#[cfg(feature = "cuda")]
use crate::{
    cuda::CudaRuntime,
    ops,
    tensor::{Shape, Tensor},
};

pub const DEFAULT_SAMPLING_SEED: u64 = 0x4c46_4d32;

#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: DEFAULT_SAMPLING_SEED,
        }
    }
}

impl SamplingConfig {
    pub fn validate(self) -> Result<Self> {
        ensure!(
            self.temperature.is_finite() && self.temperature >= 0.0,
            "temperature must be finite and non-negative"
        );
        ensure!(self.top_k > 0, "top_k must be positive");
        ensure!(
            self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0,
            "top_p must be finite and in (0, 1]"
        );
        ensure!(
            self.repetition_penalty.is_finite() && self.repetition_penalty >= 1.0,
            "repetition_penalty must be finite and >= 1"
        );
        Ok(self)
    }

    pub fn is_greedy(self) -> bool {
        self.temperature == 0.0 && self.repetition_penalty == 1.0
    }
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub struct Sampler {
    config: SamplingConfig,
    random_state: u64,
}

impl Sampler {
    pub fn new(config: SamplingConfig) -> Result<Self> {
        let config = config.validate()?;
        let random_state = if config.seed == 0 {
            0x9e3779b97f4a7c15
        } else {
            config.seed
        };
        Ok(Self {
            config,
            random_state,
        })
    }

    #[cfg(feature = "cuda")]
    pub fn sample(
        &mut self,
        runtime: &CudaRuntime,
        logits: &Tensor<bf16>,
        history: &[u32],
    ) -> Result<u32> {
        ensure!(
            logits.rank() == 2 && logits.dims()[0] == 1,
            "sampler expects logits [1,vocab], got {:?}",
            logits.dims()
        );

        if self.config.is_greedy() {
            let token = ops::argmax_bf16(runtime, logits)?;
            return Ok(runtime.download(&token)?[0]);
        }

        let mut output = runtime.alloc_u32(Shape::new([1]))?;
        let mut rng_states = [self.random_state];
        let top_k = u32::try_from(self.config.top_k.min(logits.dims()[1])).unwrap_or(u32::MAX);
        let offsets = [0u32, u32::try_from(history.len()).unwrap_or(u32::MAX)];
        let hist_len = offsets[1] as usize;
        ops::sample_rows_bf16_into(
            runtime,
            logits,
            ops::BatchedSamplingParams {
                temperatures: &[self.config.temperature],
                top_ks: &[top_k],
                top_ps: &[self.config.top_p],
                repetition_penalties: &[self.config.repetition_penalty],
                history_tokens: &history[..hist_len],
                history_offsets: &offsets,
                rng_states: &mut rng_states,
            },
            &mut output,
        )?;
        self.random_state = rng_states[0];
        Ok(runtime.download(&output)?[0])
    }

    #[cfg(test)]
    fn next_unit_f64(&mut self) -> f64 {
        let mut value = self.random_state;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.random_state = value;
        (value >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_config_rejects_invalid_values() {
        assert!(
            SamplingConfig {
                temperature: -1.0,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            SamplingConfig {
                top_k: 0,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            SamplingConfig {
                top_p: 0.0,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            SamplingConfig {
                top_p: 1.5,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            SamplingConfig {
                repetition_penalty: 0.9,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn xorshift_is_deterministic_for_a_seed() -> Result<()> {
        let config = SamplingConfig {
            seed: 42,
            ..Default::default()
        };
        let mut left = Sampler::new(config)?;
        let mut right = Sampler::new(config)?;
        for _ in 0..16 {
            assert_eq!(left.next_unit_f64(), right.next_unit_f64());
        }
        Ok(())
    }
}
