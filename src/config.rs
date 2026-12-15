use std::{fs, path::Path};

use anyhow::{Context as _, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Deserialize)]
pub struct Lfm2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    #[serde(rename = "conv_L_cache")]
    pub conv_l_cache: usize,
    pub layer_types: Vec<String>,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub block_auto_adjust_ff_dim: bool,
    pub block_ffn_dim_multiplier: f32,
    pub block_multiple_of: usize,
    #[serde(skip)]
    pub config_sha256: String,
}

impl Lfm2Config {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let data = fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
        let digest = Sha256::digest(&data);
        let mut config_sha256 = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(config_sha256, "{byte:02x}");
        }
        let mut config: Self = serde_json::from_slice(&data)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        config.config_sha256 = config_sha256;
        config.validate()?;
        Ok(config)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn effective_intermediate_size(&self) -> usize {
        if !self.block_auto_adjust_ff_dim {
            return self.intermediate_size;
        }
        if self.block_multiple_of == 0 {
            return 0;
        }
        let adjusted = (2 * self.intermediate_size / 3) as f32 * self.block_ffn_dim_multiplier;
        let adjusted = adjusted as usize;
        adjusted.div_ceil(self.block_multiple_of) * self.block_multiple_of
    }

    pub fn is_attention_layer(&self, layer: usize) -> bool {
        self.layer_types[layer] == "full_attention"
    }

    pub fn valid_fp8_site_names(&self) -> Vec<String> {
        let mut sites = Vec::with_capacity(self.num_hidden_layers * 6 + 1);
        for layer in 0..self.num_hidden_layers {
            sites.push(format!("layers.{layer}.mlp.gate_up"));
            sites.push(format!("layers.{layer}.mlp.down"));
            if self.is_attention_layer(layer) {
                sites.push(format!("layers.{layer}.attention.query"));
                sites.push(format!("layers.{layer}.attention.key"));
                sites.push(format!("layers.{layer}.attention.value"));
                sites.push(format!("layers.{layer}.attention.output"));
            } else {
                sites.push(format!("layers.{layer}.conv.input"));
                sites.push(format!("layers.{layer}.conv.output"));
            }
        }
        sites.push("lm_head".to_string());
        sites
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.num_hidden_layers > 0,
            "num_hidden_layers must be positive"
        );
        ensure!(
            self.hidden_size == 2048,
            "runtime currently supports LFM2 hidden_size=2048"
        );
        ensure!(
            self.num_attention_heads == 32,
            "runtime currently supports 32 Q heads"
        );
        ensure!(
            self.num_key_value_heads == 8,
            "runtime currently supports 8 KV heads"
        );
        ensure!(
            self.vocab_size == 65536,
            "runtime currently supports vocab_size=65536"
        );
        ensure!(
            self.max_position_embeddings > 0,
            "max_position_embeddings must be positive"
        );
        ensure!(
            self.rope_theta.is_finite() && self.rope_theta > 0.0,
            "invalid rope_theta: {}",
            self.rope_theta
        );
        ensure!(
            (self.bos_token_id as usize) < self.vocab_size
                && (self.eos_token_id as usize) < self.vocab_size
                && (self.pad_token_id as usize) < self.vocab_size,
            "special token IDs must be strictly less than vocab_size"
        );
        ensure!(self.bos_token_id == 1, "unexpected LFM2 BOS token id");
        ensure!(self.pad_token_id == 0, "unexpected LFM2 padding token id");
        ensure!(
            self.head_dim() == 64,
            "runtime currently supports head_dim=64"
        );
        ensure!(
            self.conv_l_cache == 3,
            "runtime currently supports convolution width 3"
        );
        ensure!(
            self.layer_types.len() == self.num_hidden_layers,
            "layer_types length does not match num_hidden_layers"
        );
        for (idx, kind) in self.layer_types.iter().enumerate() {
            ensure!(
                matches!(kind.as_str(), "full_attention" | "conv"),
                "unsupported layer type {kind:?} at layer {idx}; expected 'full_attention' or 'conv'"
            );
        }
        ensure!(
            self.layer_types.iter().any(|k| k == "full_attention"),
            "model must contain at least one full_attention layer"
        );
        ensure!(
            !self.block_auto_adjust_ff_dim
                || (self.block_multiple_of > 0
                    && self.block_ffn_dim_multiplier.is_finite()
                    && self.block_ffn_dim_multiplier > 0.0),
            "invalid FFN auto-adjust parameters"
        );
        ensure!(
            self.effective_intermediate_size() == 8192,
            "runtime expected effective FFN width 8192, got {}",
            self.effective_intermediate_size()
        );
        ensure!(
            self.norm_eps.is_finite() && self.norm_eps > 0.0,
            "invalid norm epsilon"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_config() -> Lfm2Config {
        Lfm2Config {
            hidden_size: 2048,
            intermediate_size: 12288,
            num_hidden_layers: 2,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            vocab_size: 65536,
            max_position_embeddings: 32768,
            rope_theta: 1_000_000.0,
            norm_eps: 1e-5,
            conv_l_cache: 3,
            layer_types: vec!["conv".to_string(), "full_attention".to_string()],
            bos_token_id: 1,
            eos_token_id: 7,
            pad_token_id: 0,
            block_auto_adjust_ff_dim: true,
            block_ffn_dim_multiplier: 1.0,
            block_multiple_of: 256,
            config_sha256: String::new(),
        }
    }

    #[test]
    fn config_validation_accepts_valid_and_rejects_malformed() {
        assert!(valid_config().validate().is_ok());

        let mut bad = valid_config();
        bad.layer_types[0] = "mamba_unknown".to_string();
        assert!(bad.validate().is_err());

        let mut bad = valid_config();
        bad.rope_theta = f32::NAN;
        assert!(bad.validate().is_err());

        let mut bad = valid_config();
        bad.block_multiple_of = 0;
        assert!(bad.validate().is_err());

        let mut bad = valid_config();
        bad.eos_token_id = 70_000;
        assert!(bad.validate().is_err());

        let mut bad = valid_config();
        bad.max_position_embeddings = 0;
        assert!(bad.validate().is_err());
    }
}
