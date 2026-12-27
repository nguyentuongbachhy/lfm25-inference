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

use super::super::quantization::{Fp8LinearWeight, Mxfp8LinearWeight, W4AsymLinearWeight};
use super::super::w4_artifact::W4PrecalibratedSite;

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
    pub(super) bf16: Option<Tensor<bf16>>,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) decode_fp8: Option<Fp8LinearWeight>,
    pub(super) prefill_fp8: Option<Fp8LinearWeight>,
    pub(super) prefill_mxfp8: Option<Mxfp8LinearWeight>,
    pub(super) w4_asym: Option<W4AsymLinearWeight>,
}

impl LinearWeight {
    pub(super) fn bf16(weight: Tensor<bf16>) -> Self {
        let dims = weight.dims();
        let (n, k) = if dims.len() == 2 {
            (dims[0], dims[1])
        } else {
            (0, 0)
        };
        Self {
            bf16: Some(weight),
            n,
            k,
            decode_fp8: None,
            prefill_fp8: None,
            prefill_mxfp8: None,
            w4_asym: None,
        }
    }

    #[inline]
    pub(super) fn dims(&self) -> [usize; 2] {
        [self.n, self.k]
    }

    #[inline]
    pub(super) fn bf16_ref(&self) -> Result<&Tensor<bf16>> {
        self.bf16
            .as_ref()
            .context("BF16 weight tensor was released under compressed W4 deployment residency")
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
    pub(super) lm_head_w4_asym: Option<W4AsymLinearWeight>,
    pub(super) layers: Vec<LayerWeights>,
    pub(super) final_norm: Tensor<bf16>,
}

impl Lfm2Weights {
    pub(super) fn for_each_body_linear(&mut self, mut f: impl FnMut(&mut LinearWeight)) {
        for layer in &mut self.layers {
            f(&mut layer.feed_forward.gate_up);
            f(&mut layer.feed_forward.down);
            match &mut layer.operator {
                OperatorWeights::Conv(c) => {
                    f(&mut c.input);
                    f(&mut c.output);
                }
                OperatorWeights::Attention(a) => {
                    f(&mut a.query);
                    f(&mut a.key);
                    f(&mut a.value);
                    f(&mut a.output);
                }
            }
        }
    }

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
            lm_head_w4_asym: None,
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
        fn add_w4(seen: &mut HashSet<usize>, opt: Option<&W4AsymLinearWeight>) -> usize {
            let Some(w4) = opt else {
                return 0;
            };
            let ptr = Arc::as_ptr(&w4.packed) as usize;
            if seen.insert(ptr) {
                w4.resident_bytes()
            } else {
                0
            }
        }
        fn linear_bytes(seen: &mut HashSet<usize>, weight: &LinearWeight) -> usize {
            weight
                .bf16
                .as_ref()
                .map_or(0, tensor_bf16_bytes)
                .saturating_add(add_fp8(seen, weight.decode_fp8.as_ref()))
                .saturating_add(add_fp8(seen, weight.prefill_fp8.as_ref()))
                .saturating_add(add_mxfp8(seen, weight.prefill_mxfp8.as_ref()))
                .saturating_add(add_w4(seen, weight.w4_asym.as_ref()))
        }
        let mut seen = HashSet::new();
        let mut bytes = tensor_bf16_bytes(&self.embedding)
            .saturating_add(tensor_bf16_bytes(&self.final_norm))
            .saturating_add(inv_freq.numel().saturating_mul(std::mem::size_of::<f32>()))
            .saturating_add(add_fp8(&mut seen, self.lm_head_decode_fp8.as_ref()))
            .saturating_add(add_fp8(&mut seen, self.lm_head_prefill_fp8.as_ref()))
            .saturating_add(add_w4(&mut seen, self.lm_head_w4_asym.as_ref()));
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
    let bf16_w = weight.bf16_ref()?;
    let (data, scales) = ops::quantize_weight_mxfp8_block32(runtime, bf16_w)?;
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
    let bf16_w = weight.bf16_ref()?;
    ensure!(bf16_w.rank() == 2, "FP8 weight must be rank 2");
    let n = bf16_w.dims()[0];
    let k = bf16_w.dims()[1];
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
            bf16_w,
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

pub(super) fn install_linear_w4_asym(
    runtime: &CudaRuntime,
    weight: &mut LinearWeight,
    group_size: Option<usize>,
    use_mse_clip: bool,
    precalibrated: Option<&W4PrecalibratedSite>,
) -> Result<usize> {
    let Some(g) = group_size else {
        weight.w4_asym = None;
        return Ok(0);
    };
    let (n, k, packed, scale_zeros) = if let Some(pre) = precalibrated {
        ensure!(
            pre.n == weight.n && pre.k == weight.k && pre.group_size == g,
            "precalibrated W4 artifact mismatch: got {}x{} g={}, expected {}x{} g={}",
            pre.n,
            pre.k,
            pre.group_size,
            weight.n,
            weight.k,
            g
        );
        let packed = runtime.upload(&pre.packed, crate::tensor::Shape::new([pre.n, pre.k / 8]))?;
        let scale_zeros = runtime.upload(
            &pre.scale_zeros,
            crate::tensor::Shape::new([pre.n, pre.k / pre.group_size]),
        )?;
        (pre.n, pre.k, packed, scale_zeros)
    } else {
        let bf16_w = weight.bf16_ref()?;
        let n = bf16_w.dims()[0];
        let k = bf16_w.dims()[1];
        let (packed, scale_zeros) = ops::quantize_weight_w4_asym(runtime, bf16_w, g, use_mse_clip)?;
        (n, k, packed, scale_zeros)
    };
    weight.w4_asym = Some(W4AsymLinearWeight {
        packed: Arc::new(packed),
        scale_zeros: Arc::new(scale_zeros),
        n,
        k,
        group_size: g,
    });
    // Clear any stale decode FP8 shadow copy on a W4-assigned site so it doesn't waste VRAM.
    weight.decode_fp8 = None;
    Ok(1)
}

pub(super) fn install_lm_head_w4_asym(
    runtime: &CudaRuntime,
    weights: &mut Lfm2Weights,
    group_size: Option<usize>,
    use_mse_clip: bool,
    precalibrated: Option<&W4PrecalibratedSite>,
) -> Result<usize> {
    weights.lm_head_w4_asym = None;
    let Some(g) = group_size else {
        return Ok(0);
    };
    let n = weights.embedding.dims()[0];
    let k = weights.embedding.dims()[1];
    let (packed, scale_zeros) = if let Some(pre) = precalibrated {
        ensure!(
            pre.n == n && pre.k == k && pre.group_size == g,
            "precalibrated W4 lm_head artifact mismatch: got {}x{} g={}, expected {}x{} g={}",
            pre.n,
            pre.k,
            pre.group_size,
            n,
            k,
            g
        );
        let packed = runtime.upload(&pre.packed, crate::tensor::Shape::new([n, k / 8]))?;
        let scale_zeros =
            runtime.upload(&pre.scale_zeros, crate::tensor::Shape::new([n, k / g]))?;
        (packed, scale_zeros)
    } else {
        ops::quantize_weight_w4_asym(runtime, &weights.embedding, g, use_mse_clip)?
    };
    weights.lm_head_w4_asym = Some(W4AsymLinearWeight {
        packed: Arc::new(packed),
        scale_zeros: Arc::new(scale_zeros),
        n,
        k,
        group_size: g,
    });
    weights.lm_head_decode_fp8 = None;
    Ok(1)
}
