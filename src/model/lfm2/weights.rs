use std::{collections::HashSet, sync::Arc};

use anyhow::{Context as _, Result, ensure};
use half::bf16;

use crate::{
    config::Lfm2Config,
    cuda::{CudaRuntime, Fp8ScaleMode},
    ops,
    precision::{ActiveFp8Bank, Fp8SitePolicy, ScalarScale},
    tensor::Tensor,
    weights::WeightStore,
};

use super::super::quantization::{Fp8LinearWeight, Mxfp8LinearWeight};

pub(super) struct FeedForwardWeights {
    pub(super) gate_up: LinearWeight,
    pub(super) down: LinearWeight,
}

pub(super) struct ConvWeights {
    pub(super) input: LinearWeight,
    pub(super) convolution: Tensor<bf16>,
    pub(super) output: LinearWeight,
}

pub(super) struct AttentionWeights {
    pub(super) query: LinearWeight,
    pub(super) key: LinearWeight,
    pub(super) value: LinearWeight,
    pub(super) output: LinearWeight,
    pub(super) query_norm: Tensor<bf16>,
    pub(super) key_norm: Tensor<bf16>,
}

pub(super) struct LinearWeight {
    pub(super) bf16: Tensor<bf16>,
    pub(super) decode_fp8: Option<Fp8LinearWeight>,
    pub(super) prefill_fp8: Option<Fp8LinearWeight>,
    pub(super) prefill_mxfp8: Option<Mxfp8LinearWeight>,
}

impl LinearWeight {
    pub(super) fn bf16(weight: Tensor<bf16>) -> Self {
        Self {
            bf16: weight,
            decode_fp8: None,
            prefill_fp8: None,
            prefill_mxfp8: None,
        }
    }

    #[inline]
    pub(super) fn fp8_for_bank(&self, bank: ActiveFp8Bank) -> Option<&Fp8LinearWeight> {
        match bank {
            ActiveFp8Bank::None => None,
            ActiveFp8Bank::Decode => self.decode_fp8.as_ref(),
            ActiveFp8Bank::Prefill => self.prefill_fp8.as_ref(),
        }
    }
}

pub(super) enum OperatorWeights {
    Conv(Box<ConvWeights>),
    Attention(Box<AttentionWeights>),
}

pub(super) struct LayerWeights {
    pub(super) operator_norm: Tensor<bf16>,
    pub(super) operator: OperatorWeights,
    pub(super) ffn_norm: Tensor<bf16>,
    pub(super) feed_forward: FeedForwardWeights,
}

pub(super) struct Lfm2Weights {
    pub(super) embedding: Tensor<bf16>,
    pub(super) lm_head_decode_fp8: Option<Fp8LinearWeight>,
    pub(super) lm_head_prefill_fp8: Option<Fp8LinearWeight>,
    pub(super) layers: Vec<LayerWeights>,
    pub(super) final_norm: Tensor<bf16>,
}

impl Lfm2Weights {
    #[inline]
    pub(super) fn lm_head_fp8_for_bank(&self, bank: ActiveFp8Bank) -> Option<&Fp8LinearWeight> {
        match bank {
            ActiveFp8Bank::None => None,
            ActiveFp8Bank::Decode => self.lm_head_decode_fp8.as_ref(),
            ActiveFp8Bank::Prefill => self.lm_head_prefill_fp8.as_ref(),
        }
    }

    pub(super) fn from_store(
        runtime: &CudaRuntime,
        config: &Lfm2Config,
        store: &mut WeightStore,
    ) -> Result<Self> {
        let embedding = store.take("model.embed_tokens.weight")?;
        let final_norm = store.take("model.embedding_norm.weight")?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);

        for layer in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{layer}");
            let operator_norm = store.take(&format!("{prefix}.operator_norm.weight"))?;
            let ffn_norm = store.take(&format!("{prefix}.ffn_norm.weight"))?;
            let gate = store.take(&format!("{prefix}.feed_forward.w1.weight"))?;
            let up = store.take(&format!("{prefix}.feed_forward.w3.weight"))?;
            let feed_forward = FeedForwardWeights {
                gate_up: LinearWeight::bf16(runtime.pack_rows_bf16(&gate, &up).with_context(
                    || format!("failed to pack gate/up weights for layer {layer}"),
                )?),
                down: LinearWeight::bf16(store.take(&format!("{prefix}.feed_forward.w2.weight"))?),
            };
            let operator = if config.is_attention_layer(layer) {
                OperatorWeights::Attention(Box::new(AttentionWeights {
                    query: LinearWeight::bf16(
                        store.take(&format!("{prefix}.self_attn.q_proj.weight"))?,
                    ),
                    key: LinearWeight::bf16(
                        store.take(&format!("{prefix}.self_attn.k_proj.weight"))?,
                    ),
                    value: LinearWeight::bf16(
                        store.take(&format!("{prefix}.self_attn.v_proj.weight"))?,
                    ),
                    output: LinearWeight::bf16(
                        store.take(&format!("{prefix}.self_attn.out_proj.weight"))?,
                    ),
                    query_norm: store.take(&format!("{prefix}.self_attn.q_layernorm.weight"))?,
                    key_norm: store.take(&format!("{prefix}.self_attn.k_layernorm.weight"))?,
                }))
            } else {
                OperatorWeights::Conv(Box::new(ConvWeights {
                    input: LinearWeight::bf16(
                        store.take(&format!("{prefix}.conv.in_proj.weight"))?,
                    ),
                    convolution: store.take(&format!("{prefix}.conv.conv.weight"))?,
                    output: LinearWeight::bf16(
                        store.take(&format!("{prefix}.conv.out_proj.weight"))?,
                    ),
                }))
            };
            layers.push(LayerWeights {
                operator_norm,
                operator,
                ffn_norm,
                feed_forward,
            });
        }

        ensure!(
            store.is_empty(),
            "checkpoint contains {} unconsumed tensors",
            store.len()
        );
        Ok(Self {
            embedding,
            lm_head_decode_fp8: None,
            lm_head_prefill_fp8: None,
            layers,
            final_norm,
        })
    }

    pub(super) fn resident_bytes(&self, inv_freq: &Tensor<f32>) -> usize {
        fn tensor_bf16_bytes(tensor: &Tensor<bf16>) -> usize {
            tensor.numel().saturating_mul(std::mem::size_of::<bf16>())
        }
        fn add_fp8(seen: &mut HashSet<usize>, opt: Option<&Fp8LinearWeight>) -> usize {
            let Some(fp8) = opt else {
                return 0;
            };
            let ptr = Arc::as_ptr(&fp8.data) as usize;
            if seen.insert(ptr) {
                fp8.data.numel().saturating_mul(std::mem::size_of::<u8>())
            } else {
                0
            }
        }
        fn add_mxfp8(seen: &mut HashSet<usize>, opt: Option<&Mxfp8LinearWeight>) -> usize {
            let Some(mx) = opt else {
                return 0;
            };
            let mut total = 0usize;
            let p_d = Arc::as_ptr(&mx.data) as usize;
            if seen.insert(p_d) {
                total = total.saturating_add(mx.data.numel());
            }
            let p_s = Arc::as_ptr(&mx.scales) as usize;
            if seen.insert(p_s) {
                total = total.saturating_add(mx.scales.numel());
            }
            total
        }
        fn linear_bytes(seen: &mut HashSet<usize>, weight: &LinearWeight) -> usize {
            tensor_bf16_bytes(&weight.bf16)
                .saturating_add(add_fp8(seen, weight.decode_fp8.as_ref()))
                .saturating_add(add_fp8(seen, weight.prefill_fp8.as_ref()))
                .saturating_add(add_mxfp8(seen, weight.prefill_mxfp8.as_ref()))
        }
        let mut seen = HashSet::new();
        let mut bytes = tensor_bf16_bytes(&self.embedding)
            .saturating_add(tensor_bf16_bytes(&self.final_norm))
            .saturating_add(inv_freq.numel().saturating_mul(std::mem::size_of::<f32>()))
            .saturating_add(add_fp8(&mut seen, self.lm_head_decode_fp8.as_ref()))
            .saturating_add(add_fp8(&mut seen, self.lm_head_prefill_fp8.as_ref()));
        for layer in &self.layers {
            bytes = bytes
                .saturating_add(tensor_bf16_bytes(&layer.operator_norm))
                .saturating_add(tensor_bf16_bytes(&layer.ffn_norm))
                .saturating_add(linear_bytes(&mut seen, &layer.feed_forward.gate_up))
                .saturating_add(linear_bytes(&mut seen, &layer.feed_forward.down));
            bytes = match &layer.operator {
                OperatorWeights::Conv(conv) => bytes
                    .saturating_add(linear_bytes(&mut seen, &conv.input))
                    .saturating_add(tensor_bf16_bytes(&conv.convolution))
                    .saturating_add(linear_bytes(&mut seen, &conv.output)),
                OperatorWeights::Attention(attention) => bytes
                    .saturating_add(linear_bytes(&mut seen, &attention.query))
                    .saturating_add(linear_bytes(&mut seen, &attention.key))
                    .saturating_add(linear_bytes(&mut seen, &attention.value))
                    .saturating_add(linear_bytes(&mut seen, &attention.output))
                    .saturating_add(tensor_bf16_bytes(&attention.query_norm))
                    .saturating_add(tensor_bf16_bytes(&attention.key_norm)),
            };
        }
        bytes
    }

    pub(super) fn has_fp8_weights_for_bank(&self, bank: ActiveFp8Bank) -> bool {
        self.lm_head_fp8_for_bank(bank).is_some()
            || self.layers.iter().any(|layer| {
                layer.feed_forward.gate_up.fp8_for_bank(bank).is_some()
                    || layer.feed_forward.down.fp8_for_bank(bank).is_some()
                    || match &layer.operator {
                        OperatorWeights::Conv(conv) => {
                            conv.input.fp8_for_bank(bank).is_some()
                                || conv.output.fp8_for_bank(bank).is_some()
                        }
                        OperatorWeights::Attention(attention) => {
                            attention.query.fp8_for_bank(bank).is_some()
                                || attention.key.fp8_for_bank(bank).is_some()
                                || attention.value.fp8_for_bank(bank).is_some()
                                || attention.output.fp8_for_bank(bank).is_some()
                        }
                    }
            })
    }
}

fn scales_match(a: ScalarScale, b: ScalarScale) -> bool {
    (a.quantize_multiplier - b.quantize_multiplier).abs()
        <= 1e-6 * a.quantize_multiplier.abs().max(1.0)
        && (a.dequantize_multiplier - b.dequantize_multiplier).abs()
            <= 1e-6 * a.dequantize_multiplier.abs().max(1.0)
}

pub(super) fn install_linear_mxfp8(
    runtime: &CudaRuntime,
    weight: &mut LinearWeight,
    enabled: bool,
) -> Result<usize> {
    weight.prefill_mxfp8 = None;
    if !enabled {
        return Ok(0);
    }
    let (data, scales) = ops::quantize_weight_mxfp8_block32(runtime, &weight.bf16)?;
    weight.prefill_mxfp8 = Some(Mxfp8LinearWeight {
        data: Arc::new(data),
        scales: Arc::new(scales),
    });
    Ok(1)
}

pub(super) fn install_linear_fp8_bank(
    runtime: &CudaRuntime,
    weight: &mut LinearWeight,
    bank: ActiveFp8Bank,
    site: Option<&Fp8SitePolicy>,
    prepare_m: usize,
) -> Result<usize> {
    let target_slot = match bank {
        ActiveFp8Bank::Decode => &mut weight.decode_fp8,
        ActiveFp8Bank::Prefill => &mut weight.prefill_fp8,
        ActiveFp8Bank::None => anyhow::bail!("cannot install FP8 weights into ActiveFp8Bank::None"),
    };
    *target_slot = None;
    let Some(site) = site.filter(|site| site.enabled) else {
        return Ok(0);
    };
    ensure!(weight.bf16.rank() == 2, "FP8 weight must be rank 2");
    let n = weight.bf16.dims()[0];
    let k = weight.bf16.dims()[1];
    runtime
        .blaslt()
        .prepare_linear_fp8(prepare_m, n, k, Fp8ScaleMode::Tensorwide)?;

    // Reuse already-quantized E4M3 weight storage from the sibling bank when the
    // weight scale is identical, avoiding duplicate VRAM while preserving distinct
    // per-domain activation scales.
    let sibling_data = match bank {
        ActiveFp8Bank::Decode => weight
            .prefill_fp8
            .as_ref()
            .filter(|other| scales_match(other.weight_scale, site.weight_scale))
            .map(|other| Arc::clone(&other.data)),
        ActiveFp8Bank::Prefill => weight
            .decode_fp8
            .as_ref()
            .filter(|other| scales_match(other.weight_scale, site.weight_scale))
            .map(|other| Arc::clone(&other.data)),
        ActiveFp8Bank::None => None,
    };
    let data = match sibling_data {
        Some(shared) => shared,
        None => Arc::new(ops::quantize_weight_e4m3(
            runtime,
            &weight.bf16,
            site.weight_scale,
        )?),
    };
    let installed = Fp8LinearWeight {
        data,
        activation_scale: site.activation_scale,
        weight_scale: site.weight_scale,
    };
    match bank {
        ActiveFp8Bank::Decode => weight.decode_fp8 = Some(installed),
        ActiveFp8Bank::Prefill => weight.prefill_fp8 = Some(installed),
        ActiveFp8Bank::None => unreachable!(),
    }
    Ok(1)
}

pub(super) fn install_lm_head_fp8_bank(
    runtime: &CudaRuntime,
    weights: &mut Lfm2Weights,
    bank: ActiveFp8Bank,
    site: Option<&Fp8SitePolicy>,
    prepare_m: usize,
) -> Result<usize> {
    match bank {
        ActiveFp8Bank::Decode => weights.lm_head_decode_fp8 = None,
        ActiveFp8Bank::Prefill => weights.lm_head_prefill_fp8 = None,
        ActiveFp8Bank::None => anyhow::bail!("cannot install LM head FP8 into None bank"),
    }
    let Some(site) = site.filter(|s| s.enabled) else {
        return Ok(0);
    };
    runtime.blaslt().prepare_linear_fp8(
        prepare_m,
        weights.embedding.dims()[0],
        weights.embedding.dims()[1],
        Fp8ScaleMode::Tensorwide,
    )?;
    let sibling_data = match bank {
        ActiveFp8Bank::Decode => weights
            .lm_head_prefill_fp8
            .as_ref()
            .filter(|other| scales_match(other.weight_scale, site.weight_scale))
            .map(|other| Arc::clone(&other.data)),
        ActiveFp8Bank::Prefill => weights
            .lm_head_decode_fp8
            .as_ref()
            .filter(|other| scales_match(other.weight_scale, site.weight_scale))
            .map(|other| Arc::clone(&other.data)),
        ActiveFp8Bank::None => None,
    };
    let data = match sibling_data {
        Some(shared) => shared,
        None => Arc::new(ops::quantize_weight_e4m3(
            runtime,
            &weights.embedding,
            site.weight_scale,
        )?),
    };
    let installed = Fp8LinearWeight {
        data,
        activation_scale: site.activation_scale,
        weight_scale: site.weight_scale,
    };
    match bank {
        ActiveFp8Bank::Decode => weights.lm_head_decode_fp8 = Some(installed),
        ActiveFp8Bank::Prefill => weights.lm_head_prefill_fp8 = Some(installed),
        ActiveFp8Bank::None => unreachable!(),
    }
    Ok(1)
}
