use std::{collections::BTreeMap, path::Path, sync::Arc, time::Instant};

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::CudaSlice;
use half::bf16;

use crate::{
    cuda::CudaRuntime,
    model::{
        quantization::W4AsymLinearWeight,
        w4_artifact::{W4ArtifactHeader, W4SiteBlob, W4WeightArtifact},
    },
    ops,
    precision::{W4_GPTQ_QUANTIZATION_RECIPE, W4CompressionPolicy, W4SitePrecision},
    tensor::{Shape, Tensor},
};

use super::{
    Lfm2Model,
    weights::{LinearWeight, OperatorWeights},
};

#[derive(Debug, Clone)]
pub struct GptqCalibrationConfig {
    pub damp_percent: f32,
    pub clip_steps: usize,
    pub calibration_corpus_sha256: String,
}

impl Default for GptqCalibrationConfig {
    fn default() -> Self {
        Self {
            damp_percent: 0.01,
            clip_steps: 16,
            calibration_corpus_sha256: String::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GptqCalibrationSummary {
    pub artifact_sha256: String,
    pub sites_calibrated: usize,
    pub calibration_sequences: usize,
    pub calibration_tokens: usize,
    pub elapsed_secs: f64,
}

fn linear_bf16_or_w4(
    runtime: &CudaRuntime,
    input: &Tensor<bf16>,
    weight: &LinearWeight,
) -> Result<Tensor<bf16>> {
    if let Some(w4) = weight.w4_asym.as_ref() {
        ops::linear_w4_asym(
            runtime,
            input,
            &w4.packed,
            &w4.scale_zeros,
            w4.n,
            w4.k,
            w4.group_size,
        )
    } else {
        ops::linear_bf16(runtime, input, weight.bf16_ref()?)
    }
}

impl Lfm2Model {
    /// Runs exact sequential layer-by-layer GPU GPTQ calibration on pre-tokenized
    /// calibration sequences, installing quantized weights sequentially so downstream
    /// layers observe quantized upstream activations, and writes a provenance-bound
    /// `.w4bin` artifact to `output_path`.
    pub fn calibrate_w4_gptq(
        &mut self,
        runtime: &CudaRuntime,
        w4_policy: &W4CompressionPolicy,
        sequences: &[Vec<u32>],
        cfg: &GptqCalibrationConfig,
        output_path: &Path,
    ) -> Result<GptqCalibrationSummary> {
        ensure!(
            !self.w4_enabled && !self.has_installed_fp8_weights() && !self.w4_compressed_residency,
            "GPTQ requires a fresh BF16 model"
        );
        ensure!(
            !output_path.try_exists()?,
            "refusing to overwrite an existing calibration artifact"
        );
        let result = self.calibrate_sequential(runtime, w4_policy, sequences, cfg, output_path);
        // Temporary upstream weights belong only to the offline calibration pass.
        // Always release them, including after a failed CUDA operation or write.
        self.weights.lm_head_w4_asym = None;
        for layer in &mut self.weights.layers {
            layer.feed_forward.gate_up.w4_asym = None;
            layer.feed_forward.down.w4_asym = None;
            match &mut layer.operator {
                OperatorWeights::Conv(c) => {
                    c.input.w4_asym = None;
                    c.output.w4_asym = None;
                }
                OperatorWeights::Attention(a) => {
                    a.query.w4_asym = None;
                    a.key.w4_asym = None;
                    a.value.w4_asym = None;
                    a.output.w4_asym = None;
                }
            }
        }

        result
    }

    fn calibrate_sequential(
        &mut self,
        runtime: &CudaRuntime,
        w4_policy: &W4CompressionPolicy,
        sequences: &[Vec<u32>],
        cfg: &GptqCalibrationConfig,
        output_path: &Path,
    ) -> Result<GptqCalibrationSummary> {
        let start_time = Instant::now();
        ensure!(
            !sequences.is_empty(),
            "GPTQ calibration requires at least one calibration sequence"
        );
        let valid_sites = self.config.valid_fp8_site_names();
        w4_policy.validate(
            &valid_sites,
            Some(&self.model_sha256),
            self.config_sha256.as_deref(),
            self.tokenizer_sha256.as_deref(),
        )?;

        let total_tokens: usize = sequences.iter().map(Vec::len).sum();
        ensure!(total_tokens > 0, "GPTQ calibration sequences are empty");

        ensure!(
            w4_policy.uses_gptq_recipe()
                && w4_policy.count_w4_sites() > 0
                && cfg.clip_steps == w4_policy.mse_clip_grid
                && cfg.damp_percent > 0.0
                && cfg.damp_percent <= 1.0,
            "invalid GPTQ recipe, clipping or damping"
        );
        ensure!(
            w4_policy.calibration_corpus_sha256.as_ref() == Some(&cfg.calibration_corpus_sha256),
            "GPTQ calibration corpus mismatch"
        );
        ensure!(
            sequences.iter().all(|seq| !seq.is_empty()
                && seq.len() <= self.config.max_position_embeddings
                && seq.iter().all(|&t| (t as usize) < self.config.vocab_size)),
            "invalid calibration tokens"
        );
        self.w4_generation = self.w4_generation.wrapping_add(1);

        let hidden_size = self.config.hidden_size;
        let inter_size = self.config.effective_intermediate_size();

        // Embed all calibration sequences once and keep hidden states in host RAM (~64 MiB for 16K tok).
        let mut hidden_host: Vec<(usize, Vec<bf16>)> = Vec::with_capacity(sequences.len());
        let mut pos_cache: BTreeMap<usize, Tensor<u32>> = BTreeMap::new();
        for seq in sequences {
            let t = seq.len();
            let tok_gpu = runtime.upload(seq, Shape::new([t]))?;
            let emb_gpu = ops::embedding_bf16(runtime, &tok_gpu, &self.weights.embedding)?;
            hidden_host.push((t, runtime.download(&emb_gpu)?));
            if let std::collections::btree_map::Entry::Vacant(e) = pos_cache.entry(t) {
                let pos_vec: Vec<u32> = (0..t).map(|p| p as u32).collect();
                e.insert(runtime.upload(&pos_vec, Shape::new([t]))?);
            }
        }

        let mut artifact_blobs: BTreeMap<String, W4SiteBlob> = BTreeMap::new();

        let site_group = |name: &str| -> Option<usize> {
            w4_policy
                .site_assignments
                .get(name)
                .copied()
                .and_then(W4SitePrecision::w4_group_size)
        };

        for layer_idx in 0..self.config.num_hidden_layers {
            let is_conv = matches!(
                self.weights.layers[layer_idx].operator,
                OperatorWeights::Conv(_)
            );

            // ---------------------------------------------------------------
            // Phase 1: Operator input projections (conv.input OR attn.q/k/v)
            // ---------------------------------------------------------------
            let need_op_in = if is_conv {
                site_group(&format!("layers.{layer_idx}.conv.input")).is_some()
            } else {
                site_group(&format!("layers.{layer_idx}.attention.query")).is_some()
                    || site_group(&format!("layers.{layer_idx}.attention.key")).is_some()
                    || site_group(&format!("layers.{layer_idx}.attention.value")).is_some()
            };

            if need_op_in {
                let mut h_raw: CudaSlice<f32> = runtime
                    .stream()
                    .alloc_zeros(hidden_size * hidden_size)
                    .context("failed to allocate GPTQ H_op_in")?;
                for (t, h_vec) in &hidden_host {
                    let h_gpu = runtime.upload(h_vec, Shape::new([*t, hidden_size]))?;
                    let norm = ops::rms_norm_bf16(
                        runtime,
                        &h_gpu,
                        &self.weights.layers[layer_idx].operator_norm,
                        self.config.norm_eps,
                    )?;
                    ops::gptq_accumulate_hessian(runtime, &norm, &mut h_raw)?;
                }
                let prep = ops::gptq_prepare_hessian_inverse_chol(
                    runtime,
                    &h_raw,
                    hidden_size,
                    total_tokens,
                    cfg.damp_percent,
                )?;
                drop(h_raw);

                let quant_site = |site_name: String,
                                  weight: &mut LinearWeight,
                                  blobs: &mut BTreeMap<_, _>|
                 -> Result<()> {
                    let Some(g) = site_group(&site_name) else {
                        return Ok(());
                    };
                    let (packed, sz) = ops::gptq_quantize_weight_w4_asym(
                        runtime,
                        weight.bf16_ref()?,
                        &prep,
                        g,
                        cfg.clip_steps,
                    )?;
                    let p_host = runtime.download(&packed)?;
                    let sz_host = runtime.download(&sz)?;
                    blobs.insert(
                        site_name,
                        W4SiteBlob {
                            n: weight.n,
                            k: weight.k,
                            group_size: g,
                            applied_damp_percent: prep.applied_damp_percent,
                            packed: p_host,
                            scale_zeros: sz_host,
                        },
                    );
                    weight.w4_asym = Some(W4AsymLinearWeight {
                        packed: Arc::new(packed),
                        scale_zeros: Arc::new(sz),
                        n: weight.n,
                        k: weight.k,
                        group_size: g,
                    });
                    Ok(())
                };

                match &mut self.weights.layers[layer_idx].operator {
                    OperatorWeights::Conv(c) => {
                        quant_site(
                            format!("layers.{layer_idx}.conv.input"),
                            &mut c.input,
                            &mut artifact_blobs,
                        )?;
                    }
                    OperatorWeights::Attention(a) => {
                        quant_site(
                            format!("layers.{layer_idx}.attention.query"),
                            &mut a.query,
                            &mut artifact_blobs,
                        )?;
                        quant_site(
                            format!("layers.{layer_idx}.attention.key"),
                            &mut a.key,
                            &mut artifact_blobs,
                        )?;
                        quant_site(
                            format!("layers.{layer_idx}.attention.value"),
                            &mut a.value,
                            &mut artifact_blobs,
                        )?;
                    }
                }
            }

            // ---------------------------------------------------------------
            // Phase 2: Run operator body -> optional GPTQ on conv.output / attn.output
            //          -> produce post-operator residual hidden states
            // ---------------------------------------------------------------
            let op_out_site = if is_conv {
                format!("layers.{layer_idx}.conv.output")
            } else {
                format!("layers.{layer_idx}.attention.output")
            };
            let need_op_out = site_group(&op_out_site).is_some();

            let mut op_mid_host: Vec<(usize, Vec<bf16>)> = if need_op_out {
                Vec::with_capacity(hidden_host.len())
            } else {
                Vec::new()
            };
            let mut h_op_out: Option<CudaSlice<f32>> = if need_op_out {
                Some(
                    runtime
                        .stream()
                        .alloc_zeros(hidden_size * hidden_size)
                        .context("failed to allocate GPTQ H_op_out")?,
                )
            } else {
                None
            };

            for (seq_i, (t, h_vec)) in hidden_host.iter_mut().enumerate() {
                let t_len = *t;
                let h_gpu = runtime.upload(h_vec, Shape::new([t_len, hidden_size]))?;
                let norm = ops::rms_norm_bf16(
                    runtime,
                    &h_gpu,
                    &self.weights.layers[layer_idx].operator_norm,
                    self.config.norm_eps,
                )?;
                let op_mid = match &self.weights.layers[layer_idx].operator {
                    OperatorWeights::Conv(c) => {
                        let projected = linear_bf16_or_w4(runtime, &norm, &c.input)?;
                        let mut state = runtime.zeros::<bf16>(Shape::new([
                            hidden_size,
                            self.config.conv_l_cache.saturating_sub(1),
                        ]))?;
                        ops::short_conv_lfm2_bf16(runtime, &projected, &c.convolution, &mut state)?
                    }
                    OperatorWeights::Attention(a) => {
                        let mut q = linear_bf16_or_w4(runtime, &norm, &a.query)?
                            .reshape(Shape::new([t_len, 32, 64]))?;
                        let mut k = linear_bf16_or_w4(runtime, &norm, &a.key)?
                            .reshape(Shape::new([t_len, 8, 64]))?;
                        let v = linear_bf16_or_w4(runtime, &norm, &a.value)?
                            .reshape(Shape::new([t_len, 8, 64]))?;
                        q = ops::rms_norm_bf16(runtime, &q, &a.query_norm, self.config.norm_eps)?;
                        k = ops::rms_norm_bf16(runtime, &k, &a.key_norm, self.config.norm_eps)?;
                        let pos = &pos_cache[&t_len];
                        ops::rope_qk_bf16_inplace(runtime, &mut q, &mut k, &self.inv_freq, pos)?;
                        ops::prefill_attention_lfm2_bf16(runtime, &q, &k, &v)?
                            .reshape(Shape::new([t_len, hidden_size]))?
                    }
                };

                if let Some(h_raw) = h_op_out.as_mut() {
                    ops::gptq_accumulate_hessian(runtime, &op_mid, h_raw)?;
                    op_mid_host.push((t_len, runtime.download(&op_mid)?));
                } else {
                    // Output projection is not W4; apply immediately and add residual.
                    let op_out = match &self.weights.layers[layer_idx].operator {
                        OperatorWeights::Conv(c) => linear_bf16_or_w4(runtime, &op_mid, &c.output)?,
                        OperatorWeights::Attention(a) => {
                            linear_bf16_or_w4(runtime, &op_mid, &a.output)?
                        }
                    };
                    let (h_next, _) = ops::residual_rms_norm_bf16(
                        runtime,
                        &h_gpu,
                        &op_out,
                        &self.weights.layers[layer_idx].ffn_norm,
                        self.config.norm_eps,
                    )?;
                    *h_vec = runtime.download(&h_next)?;
                }
                let _ = seq_i;
            }

            if let Some(h_raw) = h_op_out {
                let g = site_group(&op_out_site).unwrap();
                let prep = ops::gptq_prepare_hessian_inverse_chol(
                    runtime,
                    &h_raw,
                    hidden_size,
                    total_tokens,
                    cfg.damp_percent,
                )?;
                drop(h_raw);

                let out_weight = match &mut self.weights.layers[layer_idx].operator {
                    OperatorWeights::Conv(c) => &mut c.output,
                    OperatorWeights::Attention(a) => &mut a.output,
                };
                let (packed, sz) = ops::gptq_quantize_weight_w4_asym(
                    runtime,
                    out_weight.bf16_ref()?,
                    &prep,
                    g,
                    cfg.clip_steps,
                )?;
                let p_host = runtime.download(&packed)?;
                let sz_host = runtime.download(&sz)?;
                artifact_blobs.insert(
                    op_out_site,
                    W4SiteBlob {
                        n: out_weight.n,
                        k: out_weight.k,
                        group_size: g,
                        applied_damp_percent: prep.applied_damp_percent,
                        packed: p_host,
                        scale_zeros: sz_host,
                    },
                );
                out_weight.w4_asym = Some(W4AsymLinearWeight {
                    packed: Arc::new(packed),
                    scale_zeros: Arc::new(sz),
                    n: out_weight.n,
                    k: out_weight.k,
                    group_size: g,
                });

                // Now apply freshly quantized output projection + residual to hidden_host.
                for ((t, h_vec), (_, mid_vec)) in hidden_host.iter_mut().zip(op_mid_host.iter()) {
                    let t_len = *t;
                    let h_gpu = runtime.upload(h_vec, Shape::new([t_len, hidden_size]))?;
                    let mid_gpu = runtime.upload(mid_vec, Shape::new([t_len, hidden_size]))?;
                    let op_out = match &self.weights.layers[layer_idx].operator {
                        OperatorWeights::Conv(c) => {
                            linear_bf16_or_w4(runtime, &mid_gpu, &c.output)?
                        }
                        OperatorWeights::Attention(a) => {
                            linear_bf16_or_w4(runtime, &mid_gpu, &a.output)?
                        }
                    };
                    let (h_next, _) = ops::residual_rms_norm_bf16(
                        runtime,
                        &h_gpu,
                        &op_out,
                        &self.weights.layers[layer_idx].ffn_norm,
                        self.config.norm_eps,
                    )?;
                    *h_vec = runtime.download(&h_next)?;
                }
            }

            // ---------------------------------------------------------------
            // Phase 3: MLP gate_up GPTQ
            // ---------------------------------------------------------------
            let gate_up_site = format!("layers.{layer_idx}.mlp.gate_up");
            if let Some(g) = site_group(&gate_up_site) {
                let mut h_raw: CudaSlice<f32> = runtime
                    .stream()
                    .alloc_zeros(hidden_size * hidden_size)
                    .context("failed to allocate GPTQ H_gate_up")?;
                for (t, h_vec) in &hidden_host {
                    let h_gpu = runtime.upload(h_vec, Shape::new([*t, hidden_size]))?;
                    let norm = ops::rms_norm_bf16(
                        runtime,
                        &h_gpu,
                        &self.weights.layers[layer_idx].ffn_norm,
                        self.config.norm_eps,
                    )?;
                    ops::gptq_accumulate_hessian(runtime, &norm, &mut h_raw)?;
                }
                let prep = ops::gptq_prepare_hessian_inverse_chol(
                    runtime,
                    &h_raw,
                    hidden_size,
                    total_tokens,
                    cfg.damp_percent,
                )?;
                drop(h_raw);

                let gu = &mut self.weights.layers[layer_idx].feed_forward.gate_up;
                let (packed, sz) = ops::gptq_quantize_weight_w4_asym(
                    runtime,
                    gu.bf16_ref()?,
                    &prep,
                    g,
                    cfg.clip_steps,
                )?;
                let p_host = runtime.download(&packed)?;
                let sz_host = runtime.download(&sz)?;
                artifact_blobs.insert(
                    gate_up_site,
                    W4SiteBlob {
                        n: gu.n,
                        k: gu.k,
                        group_size: g,
                        applied_damp_percent: prep.applied_damp_percent,
                        packed: p_host,
                        scale_zeros: sz_host,
                    },
                );
                gu.w4_asym = Some(W4AsymLinearWeight {
                    packed: Arc::new(packed),
                    scale_zeros: Arc::new(sz),
                    n: gu.n,
                    k: gu.k,
                    group_size: g,
                });
            }

            // ---------------------------------------------------------------
            // Phase 4: MLP down GPTQ (K=8192) -> advance hidden_host to layer+1
            // ---------------------------------------------------------------
            let down_site = format!("layers.{layer_idx}.mlp.down");
            if let Some(g) = site_group(&down_site) {
                let mut h_raw: CudaSlice<f32> = runtime
                    .stream()
                    .alloc_zeros(inter_size * inter_size)
                    .context("failed to allocate GPTQ H_mlp_down")?;
                for (t, h_vec) in &hidden_host {
                    let h_gpu = runtime.upload(h_vec, Shape::new([*t, hidden_size]))?;
                    let norm = ops::rms_norm_bf16(
                        runtime,
                        &h_gpu,
                        &self.weights.layers[layer_idx].ffn_norm,
                        self.config.norm_eps,
                    )?;
                    let gu_out = linear_bf16_or_w4(
                        runtime,
                        &norm,
                        &self.weights.layers[layer_idx].feed_forward.gate_up,
                    )?;
                    let act = ops::silu_mul_packed_bf16(runtime, &gu_out)?;
                    ops::gptq_accumulate_hessian(runtime, &act, &mut h_raw)?;
                }
                let prep = ops::gptq_prepare_hessian_inverse_chol(
                    runtime,
                    &h_raw,
                    inter_size,
                    total_tokens,
                    cfg.damp_percent,
                )?;
                drop(h_raw);

                let down = &mut self.weights.layers[layer_idx].feed_forward.down;
                let (packed, sz) = ops::gptq_quantize_weight_w4_asym(
                    runtime,
                    down.bf16_ref()?,
                    &prep,
                    g,
                    cfg.clip_steps,
                )?;
                let p_host = runtime.download(&packed)?;
                let sz_host = runtime.download(&sz)?;
                artifact_blobs.insert(
                    down_site,
                    W4SiteBlob {
                        n: down.n,
                        k: down.k,
                        group_size: g,
                        applied_damp_percent: prep.applied_damp_percent,
                        packed: p_host,
                        scale_zeros: sz_host,
                    },
                );
                down.w4_asym = Some(W4AsymLinearWeight {
                    packed: Arc::new(packed),
                    scale_zeros: Arc::new(sz),
                    n: down.n,
                    k: down.k,
                    group_size: g,
                });
            }

            // Advance hidden_host through MLP + residual for next layer (skip after last layer if lm_head not W4).
            let need_next =
                layer_idx + 1 < self.config.num_hidden_layers || site_group("lm_head").is_some();
            if need_next {
                let next_norm = if layer_idx + 1 < self.config.num_hidden_layers {
                    &self.weights.layers[layer_idx + 1].operator_norm
                } else {
                    &self.weights.final_norm
                };
                for (t, h_vec) in &mut hidden_host {
                    let h_gpu = runtime.upload(h_vec, Shape::new([*t, hidden_size]))?;
                    let norm = ops::rms_norm_bf16(
                        runtime,
                        &h_gpu,
                        &self.weights.layers[layer_idx].ffn_norm,
                        self.config.norm_eps,
                    )?;
                    let gu_out = linear_bf16_or_w4(
                        runtime,
                        &norm,
                        &self.weights.layers[layer_idx].feed_forward.gate_up,
                    )?;
                    let act = ops::silu_mul_packed_bf16(runtime, &gu_out)?;
                    let down_out = linear_bf16_or_w4(
                        runtime,
                        &act,
                        &self.weights.layers[layer_idx].feed_forward.down,
                    )?;
                    let (h_next, _) = ops::residual_rms_norm_bf16(
                        runtime,
                        &h_gpu,
                        &down_out,
                        next_norm,
                        self.config.norm_eps,
                    )?;
                    *h_vec = runtime.download(&h_next)?;
                }
            }
        }

        // ---------------------------------------------------------------
        // Phase 5: Optional LM head GPTQ
        // ---------------------------------------------------------------
        if let Some(g) = site_group("lm_head") {
            let mut h_raw: CudaSlice<f32> = runtime
                .stream()
                .alloc_zeros(hidden_size * hidden_size)
                .context("failed to allocate GPTQ H_lm_head")?;
            for (t, h_vec) in &hidden_host {
                let h_gpu = runtime.upload(h_vec, Shape::new([*t, hidden_size]))?;
                let norm = ops::rms_norm_bf16(
                    runtime,
                    &h_gpu,
                    &self.weights.final_norm,
                    self.config.norm_eps,
                )?;
                ops::gptq_accumulate_hessian(runtime, &norm, &mut h_raw)?;
            }
            let prep = ops::gptq_prepare_hessian_inverse_chol(
                runtime,
                &h_raw,
                hidden_size,
                total_tokens,
                cfg.damp_percent,
            )?;
            drop(h_raw);

            let (packed, sz) = ops::gptq_quantize_weight_w4_asym(
                runtime,
                &self.weights.embedding,
                &prep,
                g,
                cfg.clip_steps,
            )?;
            let p_host = runtime.download(&packed)?;
            let sz_host = runtime.download(&sz)?;
            let n = self.weights.embedding.dims()[0];
            let k = self.weights.embedding.dims()[1];
            artifact_blobs.insert(
                "lm_head".to_string(),
                W4SiteBlob {
                    n,
                    k,
                    group_size: g,
                    applied_damp_percent: prep.applied_damp_percent,
                    packed: p_host,
                    scale_zeros: sz_host,
                },
            );
            self.weights.lm_head_w4_asym = Some(W4AsymLinearWeight {
                packed: Arc::new(packed),
                scale_zeros: Arc::new(sz),
                n,
                k,
                group_size: g,
            });
        }

        let header = W4ArtifactHeader {
            schema_version: 1,
            policy_name: w4_policy.name.clone(),
            quantization_recipe: W4_GPTQ_QUANTIZATION_RECIPE.to_string(),
            model_weights_sha256_prefix: w4_policy.model_weights_sha256_prefix.clone(),
            config_sha256_prefix: w4_policy.config_sha256_prefix.clone(),
            tokenizer_sha256_prefix: w4_policy.tokenizer_sha256_prefix.clone(),
            calibration_corpus_sha256: cfg.calibration_corpus_sha256.clone(),
            calibration_sequences: sequences.len(),
            calibration_tokens: total_tokens,
            damp_percent: cfg.damp_percent,
            clip_steps: cfg.clip_steps,
            sites: Vec::new(),
        };
        let artifact_sha256 = W4WeightArtifact::save(output_path, header, &artifact_blobs)?;

        Ok(GptqCalibrationSummary {
            artifact_sha256,
            sites_calibrated: artifact_blobs.len(),
            calibration_sequences: sequences.len(),
            calibration_tokens: total_tokens,
            elapsed_secs: start_time.elapsed().as_secs_f64(),
        })
    }
}
