use anyhow::{Context as _, Result, ensure};
use half::bf16;

use crate::{
    cache::PagedKvArena,
    config::Lfm2Config,
    cuda::CudaRuntime,
    ops,
    precision::{ActivationQuantization, ActiveFp8Bank, KernelTopology, ResolvedStepPrecision},
    scheduler::GpuBatch,
    tensor::{Shape, Tensor},
};

use super::{
    Lfm2Model,
    cache::{BatchLayerCache, BatchModelCache, RaggedBatchInput},
    operator_dispatch::{
        LinearWorkspaceScratch, linear_dispatch_into, lm_head_dispatch, lm_head_last_row_dispatch,
    },
    weights::{AttentionWeights, ConvWeights, LayerWeights, OperatorWeights},
};

/// Bounded, persistent liveness-reused GPU workspace for prefill and mixed ragged batches.
/// Eliminates per-layer `BufferPool` misses, temporary allocations, and power-of-two internal
/// fragmentation across all 16 layers.
pub(crate) struct PrefillWorkspace {
    capacity_tokens: usize,
    hidden: Tensor<bf16>,
    normalized: Tensor<bf16>,
    post_operator: Tensor<bf16>,
    operator_output: Tensor<bf16>,
    wide: Tensor<bf16>,
    activated: Tensor<bf16>,
    query: Tensor<bf16>,
    key: Tensor<bf16>,
    value: Tensor<bf16>,
    fp8_act: Tensor<u8>,
    mxfp8_scales: Tensor<u8>,
    amax_scratch: Tensor<u32>,
    dyn_scale: Tensor<f32>,
    w4_dequant_scratch: Option<Tensor<bf16>>,
}

impl PrefillWorkspace {
    pub(crate) fn new(
        runtime: &CudaRuntime,
        config: &Lfm2Config,
        capacity_tokens: usize,
    ) -> Result<Self> {
        ensure!(
            capacity_tokens > 0,
            "prefill workspace requires positive token capacity"
        );
        let hidden_size = config.hidden_size;
        let intermediate = config.effective_intermediate_size();
        let wide_width = (intermediate * 2).max(hidden_size * 3);
        let q_width = config.num_attention_heads * config.head_dim();
        let kv_width = config.num_key_value_heads * config.head_dim();
        let max_linear_k = intermediate.max(hidden_size);
        let scale_len = crate::cuda::mxfp8_scale_storage_len(capacity_tokens, max_linear_k)?;
        Ok(Self {
            capacity_tokens,
            hidden: runtime.alloc_uninit::<bf16>(Shape::new([capacity_tokens, hidden_size]))?,
            normalized: runtime.alloc_uninit::<bf16>(Shape::new([capacity_tokens, hidden_size]))?,
            post_operator: runtime
                .alloc_uninit::<bf16>(Shape::new([capacity_tokens, hidden_size]))?,
            operator_output: runtime
                .alloc_uninit::<bf16>(Shape::new([capacity_tokens, hidden_size]))?,
            wide: runtime.alloc_uninit::<bf16>(Shape::new([capacity_tokens, wide_width]))?,
            activated: runtime.alloc_uninit::<bf16>(Shape::new([capacity_tokens, max_linear_k]))?,
            query: runtime.alloc_uninit::<bf16>(Shape::new([capacity_tokens, q_width]))?,
            key: runtime.alloc_uninit::<bf16>(Shape::new([capacity_tokens, kv_width]))?,
            value: runtime.alloc_uninit::<bf16>(Shape::new([capacity_tokens, kv_width]))?,
            fp8_act: runtime.alloc_uninit::<u8>(Shape::new([capacity_tokens, max_linear_k]))?,
            mxfp8_scales: runtime.alloc_uninit::<u8>(Shape::new([scale_len]))?,
            amax_scratch: runtime.alloc_uninit::<u32>(Shape::new([1]))?,
            dyn_scale: runtime.alloc_uninit::<f32>(Shape::new([1]))?,
            w4_dequant_scratch: None,
        })
    }

    #[cfg(test)]
    pub(super) fn dequant_bytes(&self) -> usize {
        self.w4_dequant_scratch
            .as_ref()
            .map_or(0, |x| x.storage_capacity() * 2)
    }

    pub(crate) fn capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    pub(crate) fn w4_dequant_scratch_elems(config: &Lfm2Config) -> usize {
        let hidden = config.hidden_size;
        let inter = config.effective_intermediate_size();
        let max_n = (inter * 2).max(hidden * 3);
        let max_k = inter.max(hidden);
        (max_n * hidden).max(hidden * max_k)
    }

    pub(crate) fn w4_dequant_scratch_bytes(config: &Lfm2Config) -> usize {
        Self::w4_dequant_scratch_elems(config).saturating_mul(std::mem::size_of::<bf16>())
    }

    pub(crate) fn required_bytes(config: &Lfm2Config, capacity_tokens: usize) -> Result<usize> {
        let hidden_size = config.hidden_size;
        let intermediate = config.effective_intermediate_size();
        let wide_width = (intermediate * 2).max(hidden_size * 3);
        let q_width = config.num_attention_heads * config.head_dim();
        let kv_width = config.num_key_value_heads * config.head_dim();
        let max_linear_k = intermediate.max(hidden_size);
        let scale_len = crate::cuda::mxfp8_scale_storage_len(capacity_tokens, max_linear_k)?;
        let bf16_elems_per_tok = hidden_size
            .checked_mul(4)
            .and_then(|v| v.checked_add(wide_width))
            .and_then(|v| v.checked_add(max_linear_k))
            .and_then(|v| v.checked_add(q_width))
            .and_then(|v| v.checked_add(kv_width * 2))
            .context("prefill workspace bf16 element count overflow")?;
        let bf16_bytes = capacity_tokens
            .checked_mul(bf16_elems_per_tok)
            .and_then(|v| v.checked_mul(std::mem::size_of::<bf16>()))
            .context("prefill workspace bf16 byte size overflow")?;
        let u8_bytes = capacity_tokens
            .checked_mul(max_linear_k)
            .and_then(|v| v.checked_add(scale_len))
            .context("prefill workspace u8 byte size overflow")?;
        Ok(bf16_bytes.saturating_add(u8_bytes).saturating_add(8))
    }
}

struct AttentionBatchArgs<'a> {
    weights: &'a AttentionWeights,
    arena: &'a mut PagedKvArena,
    metadata: &'a GpuBatch,
    topology: KernelTopology,
    max_segment_tokens: usize,
    precision: ResolvedStepPrecision,
}

impl Lfm2Model {
    pub fn forward_decode_batch(
        &self,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
        token_ids: &[u32],
        positions: &[u32],
        request_slots: &[u32],
    ) -> Result<Tensor<bf16>> {
        ensure!(!token_ids.is_empty(), "decode batch is empty");
        cache.prepare_decode(runtime, token_ids, positions, request_slots)?;
        self.forward_prepared_batch(runtime, cache)
    }

    pub(crate) fn forward_ragged_batch(
        &self,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
        input: RaggedBatchInput<'_>,
    ) -> Result<Tensor<bf16>> {
        ensure!(!input.token_ids.is_empty(), "ragged batch is empty");
        cache.prepare_ragged(runtime, &input)?;
        self.forward_prepared_batch(runtime, cache)
    }

    /// Executes a ragged prefill batch without computing `lm_head` logits (used for intermediate
    /// chunked-prefill steps where no sequence emits a token on this step).
    pub(crate) fn forward_ragged_batch_no_logits(
        &self,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
        input: RaggedBatchInput<'_>,
    ) -> Result<()> {
        ensure!(!input.token_ids.is_empty(), "ragged batch is empty");
        cache.prepare_ragged(runtime, &input)?;
        let _ = self.forward_prepared_batch_inner(runtime, cache, false)?;
        Ok(())
    }

    pub(super) fn forward_prepared_batch(
        &self,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
    ) -> Result<Tensor<bf16>> {
        self.forward_prepared_batch_inner(runtime, cache, true)?
            .context("forward_prepared_batch requested logits but returned None")
    }

    fn forward_prepared_batch_inner(
        &self,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
        emit_logits: bool,
    ) -> Result<Option<Tensor<bf16>>> {
        let token_count = cache.gpu_batch.token_ids().numel();
        let precision = self.resolve_step_precision(cache.execution_phase, token_count);
        let topology = cache.kernel_topology;
        let max_segment_tokens = cache.max_segment_tokens;
        let single_last_row_output = cache.single_last_row_output;
        cache.ensure_prefill_workspace(runtime, &self.config, token_count)?;

        let ws = cache
            .prefill_workspace
            .as_mut()
            .expect("prefill workspace initialized above");
        let metadata = &cache.gpu_batch;

        ops::embedding_bf16_into(
            runtime,
            metadata.token_ids(),
            &self.weights.embedding,
            &mut ws.hidden,
        )?;
        ops::rms_norm_bf16_into(
            runtime,
            &ws.hidden,
            &self.weights.layers[0].operator_norm,
            self.config.norm_eps,
            &mut ws.normalized,
        )?;

        for layer in 0..self.config.num_hidden_layers {
            let weights = &self.weights.layers[layer];
            match (&weights.operator, &mut cache.layers[layer]) {
                (OperatorWeights::Attention(operator), BatchLayerCache::Attention(arena)) => {
                    self.attention_batch_into(
                        runtime,
                        ws,
                        AttentionBatchArgs {
                            weights: operator,
                            arena,
                            metadata,
                            topology,
                            max_segment_tokens,
                            precision,
                        },
                    )?;
                }
                (OperatorWeights::Conv(operator), BatchLayerCache::Conv(states)) => {
                    self.short_conv_batch_into(runtime, ws, operator, states, metadata, precision)?;
                }
                _ => anyhow::bail!("model/batch cache layer type mismatch at layer {layer}"),
            }
            ops::residual_rms_norm_bf16_into(
                runtime,
                &ws.hidden,
                &ws.operator_output,
                &weights.ffn_norm,
                self.config.norm_eps,
                &mut ws.post_operator,
                &mut ws.normalized,
            )?;
            self.feed_forward_prefill_into(runtime, ws, weights, precision)?;
            let next_norm = if layer + 1 < self.config.num_hidden_layers {
                &self.weights.layers[layer + 1].operator_norm
            } else {
                &self.weights.final_norm
            };
            ops::residual_rms_norm_bf16_into(
                runtime,
                &ws.post_operator,
                &ws.operator_output,
                next_norm,
                self.config.norm_eps,
                &mut ws.hidden,
                &mut ws.normalized,
            )?;
        }

        if !emit_logits {
            return Ok(None);
        }

        let logits = if single_last_row_output {
            lm_head_last_row_dispatch(runtime, &ws.normalized, &self.weights, precision)?
        } else {
            ops::gather_rows_bf16_into(
                runtime,
                &ws.normalized,
                metadata.output_rows(),
                &mut ws.operator_output,
            )?;
            lm_head_dispatch(runtime, &ws.operator_output, &self.weights, precision)?
        };
        Ok(Some(logits))
    }

    fn feed_forward_prefill_into(
        &self,
        runtime: &CudaRuntime,
        ws: &mut PrefillWorkspace,
        weights: &LayerWeights,
        precision: ResolvedStepPrecision,
    ) -> Result<()> {
        {
            let mut scratch = LinearWorkspaceScratch {
                fp8_act: &mut ws.fp8_act,
                mxfp8_scales: &mut ws.mxfp8_scales,
                amax_scratch: &mut ws.amax_scratch,
                dyn_scale: &mut ws.dyn_scale,
                w4_dequant_scratch: &mut ws.w4_dequant_scratch,
            };
            linear_dispatch_into(
                runtime,
                &ws.normalized,
                &weights.feed_forward.gate_up,
                precision,
                &mut scratch,
                &mut ws.wide,
            )?;
        }

        if precision.fp8_bank == ActiveFp8Bank::Prefill
            && precision.activation_quantization == ActivationQuantization::DynamicMxfp8Block32
            && let Some(mx) = weights.feed_forward.down.prefill_mxfp8.as_ref()
        {
            ops::silu_mul_packed_bf16_to_mxfp8_vec32_into(
                runtime,
                &ws.wide,
                &mut ws.fp8_act,
                &mut ws.mxfp8_scales,
            )?;
            return ops::linear_mxfp8_prequantized_into(
                runtime,
                &ws.fp8_act,
                &ws.mxfp8_scales,
                &mx.data,
                &mx.scales,
                &mut ws.operator_output,
            );
        }

        if self.fused_swiglu_fp8_enabled
            && precision.activation_quantization == ActivationQuantization::StaticTensorwideE4M3
            && let Some(down_fp8) = weights.feed_forward.down.fp8_for_bank(precision.fp8_bank)
        {
            ops::silu_mul_packed_bf16_to_e4m3_into(
                runtime,
                &ws.wide,
                &mut ws.fp8_act,
                down_fp8.activation_scale.quantize_multiplier,
            )?;
            return ops::linear_fp8_e4m3_from_fp8_into(
                runtime,
                &ws.fp8_act,
                &down_fp8.data,
                down_fp8.activation_scale,
                down_fp8.weight_scale,
                &mut ws.operator_output,
            );
        }

        ops::silu_mul_packed_bf16_into(runtime, &ws.wide, &mut ws.activated)?;
        let mut scratch = LinearWorkspaceScratch {
            fp8_act: &mut ws.fp8_act,
            mxfp8_scales: &mut ws.mxfp8_scales,
            amax_scratch: &mut ws.amax_scratch,
            dyn_scale: &mut ws.dyn_scale,
            w4_dequant_scratch: &mut ws.w4_dequant_scratch,
        };
        linear_dispatch_into(
            runtime,
            &ws.activated,
            &weights.feed_forward.down,
            precision,
            &mut scratch,
            &mut ws.operator_output,
        )
    }

    fn short_conv_batch_into(
        &self,
        runtime: &CudaRuntime,
        ws: &mut PrefillWorkspace,
        weights: &ConvWeights,
        states: &mut Tensor<bf16>,
        metadata: &GpuBatch,
        precision: ResolvedStepPrecision,
    ) -> Result<()> {
        {
            let mut scratch = LinearWorkspaceScratch {
                fp8_act: &mut ws.fp8_act,
                mxfp8_scales: &mut ws.mxfp8_scales,
                amax_scratch: &mut ws.amax_scratch,
                dyn_scale: &mut ws.dyn_scale,
                w4_dequant_scratch: &mut ws.w4_dequant_scratch,
            };
            linear_dispatch_into(
                runtime,
                &ws.normalized,
                &weights.input,
                precision,
                &mut scratch,
                &mut ws.wide,
            )?;
        }
        ops::short_conv_segmented_lfm2_bf16_into(
            runtime,
            &ws.wide,
            &weights.convolution,
            states,
            metadata.segment_offsets(),
            metadata.segment_slots(),
            &mut ws.activated,
        )?;
        let mut scratch = LinearWorkspaceScratch {
            fp8_act: &mut ws.fp8_act,
            mxfp8_scales: &mut ws.mxfp8_scales,
            amax_scratch: &mut ws.amax_scratch,
            dyn_scale: &mut ws.dyn_scale,
            w4_dequant_scratch: &mut ws.w4_dequant_scratch,
        };
        linear_dispatch_into(
            runtime,
            &ws.activated,
            &weights.output,
            precision,
            &mut scratch,
            &mut ws.operator_output,
        )
    }

    fn attention_batch_into(
        &self,
        runtime: &CudaRuntime,
        ws: &mut PrefillWorkspace,
        args: AttentionBatchArgs<'_>,
    ) -> Result<()> {
        let AttentionBatchArgs {
            weights,
            arena,
            metadata,
            topology,
            max_segment_tokens,
            precision,
        } = args;
        let num_tokens = ws.normalized.dims()[0];
        {
            let mut scratch = LinearWorkspaceScratch {
                fp8_act: &mut ws.fp8_act,
                mxfp8_scales: &mut ws.mxfp8_scales,
                amax_scratch: &mut ws.amax_scratch,
                dyn_scale: &mut ws.dyn_scale,
                w4_dequant_scratch: &mut ws.w4_dequant_scratch,
            };
            linear_dispatch_into(
                runtime,
                &ws.normalized,
                &weights.query,
                precision,
                &mut scratch,
                &mut ws.query,
            )?;
            linear_dispatch_into(
                runtime,
                &ws.normalized,
                &weights.key,
                precision,
                &mut scratch,
                &mut ws.key,
            )?;
            linear_dispatch_into(
                runtime,
                &ws.normalized,
                &weights.value,
                precision,
                &mut scratch,
                &mut ws.value,
            )?;
        }
        ws.query
            .set_logical_shape(Shape::new([num_tokens, 32, 64]))?;
        ws.key.set_logical_shape(Shape::new([num_tokens, 8, 64]))?;
        ws.value
            .set_logical_shape(Shape::new([num_tokens, 8, 64]))?;

        let decode_shaped = topology == KernelTopology::DecodeSingleTokenPerSeq;
        let one_kernel_decode = decode_shaped
            && !arena.precision().is_fp8()
            && ops::should_use_mok_one_kernel(
                arena.page_size().value(),
                metadata.max_context_tokens(),
                num_tokens,
            );
        if one_kernel_decode {
            ops::fused_ragged_paged_attention_decode_lfm2_bf16_into(
                runtime,
                ops::FusedRaggedAttentionInput {
                    attention: ops::FusedAttentionInput {
                        query_raw: &ws.query,
                        key_raw: &ws.key,
                        value_raw: &ws.value,
                        query_norm: &weights.query_norm,
                        key_norm: &weights.key_norm,
                        inv_freq: &self.inv_freq,
                        position_ids: metadata.positions(),
                        slot_mapping: metadata.physical_slots(),
                        eps: self.config.norm_eps,
                    },
                    arena,
                    block_tables: metadata.block_tables(),
                    block_table_stride: metadata.block_table_stride(),
                    request_slots: metadata.request_slots(),
                },
                &mut ws.activated,
            )?;
        } else if decode_shaped {
            ops::qk_norm_rope_kv_write_arena_decode_bf16(
                runtime,
                ops::QkPostprocessInput {
                    query: &mut ws.query,
                    key: &ws.key,
                    value: &ws.value,
                    query_norm: &weights.query_norm,
                    key_norm: &weights.key_norm,
                    inv_freq: &self.inv_freq,
                    position_ids: metadata.positions(),
                    slot_mapping: metadata.physical_slots(),
                    eps: self.config.norm_eps,
                },
                arena,
            )?;
            let splits = ops::splitk_decode_splits(
                num_tokens,
                metadata.max_context_tokens(),
                arena.page_size().value(),
            );
            let fast_input = ops::FastRaggedAttentionInput {
                query: &ws.query,
                arena,
                block_tables: metadata.block_tables(),
                block_table_stride: metadata.block_table_stride(),
                request_slots: metadata.request_slots(),
                position_ids: metadata.positions(),
            };
            if splits > 1 {
                let mut partials =
                    runtime.alloc_uninit::<f32>(Shape::new([num_tokens, 32, splits, 66]))?;
                ops::paged_ragged_attention_splitk_lfm2_bf16_into(
                    runtime,
                    fast_input,
                    &mut partials,
                    splits,
                    &mut ws.activated,
                )?;
            } else {
                ops::paged_ragged_attention_fast_lfm2_bf16_into(
                    runtime,
                    fast_input,
                    &mut ws.activated,
                )?;
            }
        } else if ops::prefill_dispatch::flash_prefill_enabled() {
            ops::qk_norm_rope_kv_write_arena_decode_bf16(
                runtime,
                ops::QkPostprocessInput {
                    query: &mut ws.query,
                    key: &ws.key,
                    value: &ws.value,
                    query_norm: &weights.query_norm,
                    key_norm: &weights.key_norm,
                    inv_freq: &self.inv_freq,
                    position_ids: metadata.positions(),
                    slot_mapping: metadata.physical_slots(),
                    eps: self.config.norm_eps,
                },
                arena,
            )?;
            ops::paged_hybrid_ragged_flash_attention_lfm2_bf16_into(
                runtime,
                ops::PagedHybridFlashAttentionInput {
                    query: &ws.query,
                    arena,
                    block_tables: metadata.block_tables(),
                    block_table_stride: metadata.block_table_stride(),
                    request_slots: metadata.request_slots(),
                    position_ids: metadata.positions(),
                    segment_offsets: metadata.segment_offsets(),
                    max_segment_tokens,
                },
                &mut ws.activated,
            )?;
        } else {
            let mut query = ops::rms_norm_bf16(
                runtime,
                &ws.query,
                &weights.query_norm,
                self.config.norm_eps,
            )?;
            let mut key =
                ops::rms_norm_bf16(runtime, &ws.key, &weights.key_norm, self.config.norm_eps)?;
            ops::rope_qk_bf16_inplace(
                runtime,
                &mut query,
                &mut key,
                &self.inv_freq,
                metadata.positions(),
            )?;
            arena.write_lfm2(runtime, &key, &ws.value, metadata.physical_slots())?;
            let attended = if topology == KernelTopology::ContiguousPrefill {
                ops::prefill_attention_lfm2_bf16(runtime, &query, &key, &ws.value)?
            } else {
                ops::hybrid_ragged_attention_lfm2_bf16(
                    runtime,
                    ops::HybridRaggedAttentionInput {
                        query: &query,
                        current_key: &key,
                        current_value: &ws.value,
                        arena,
                        block_tables: metadata.block_tables(),
                        block_table_stride: metadata.block_table_stride(),
                        request_slots: metadata.request_slots(),
                        position_ids: metadata.positions(),
                        segment_offsets: metadata.segment_offsets(),
                    },
                )?
            };
            let attended = attended.reshape(Shape::new([num_tokens, self.config.hidden_size]))?;
            let mut scratch = LinearWorkspaceScratch {
                fp8_act: &mut ws.fp8_act,
                mxfp8_scales: &mut ws.mxfp8_scales,
                amax_scratch: &mut ws.amax_scratch,
                dyn_scale: &mut ws.dyn_scale,
                w4_dequant_scratch: &mut ws.w4_dequant_scratch,
            };
            return linear_dispatch_into(
                runtime,
                &attended,
                &weights.output,
                precision,
                &mut scratch,
                &mut ws.operator_output,
            );
        }

        ws.activated
            .set_logical_shape(Shape::new([num_tokens, self.config.hidden_size]))?;
        let mut scratch = LinearWorkspaceScratch {
            fp8_act: &mut ws.fp8_act,
            mxfp8_scales: &mut ws.mxfp8_scales,
            amax_scratch: &mut ws.amax_scratch,
            dyn_scale: &mut ws.dyn_scale,
            w4_dequant_scratch: &mut ws.w4_dequant_scratch,
        };
        linear_dispatch_into(
            runtime,
            &ws.activated,
            &weights.output,
            precision,
            &mut scratch,
            &mut ws.operator_output,
        )
    }
}
