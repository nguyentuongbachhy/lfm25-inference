use anyhow::{Result, ensure};
use half::bf16;

use crate::{
    cache::PagedKvArena,
    cuda::CudaRuntime,
    ops,
    precision::{KernelTopology, ResolvedStepPrecision},
    scheduler::GpuBatch,
    tensor::{Shape, Tensor},
};

use super::{
    Lfm2Model, LayerExecution,
    cache::{BatchLayerCache, BatchModelCache, RaggedBatchInput},
    operator_dispatch::{linear_dispatch, lm_head_dispatch},
    weights::{AttentionWeights, ConvWeights, OperatorWeights},
};

struct AttentionBatchArgs<'a> {
    weights: &'a AttentionWeights,
    normalized: Tensor<bf16>,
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

    pub(super) fn forward_prepared_batch(
        &self,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
    ) -> Result<Tensor<bf16>> {
        let token_count = cache.gpu_batch.token_ids().numel();
        let precision = self.resolve_step_precision(cache.execution_phase, token_count);
        let topology = cache.kernel_topology;
        let metadata = &cache.gpu_batch;
        let mut hidden =
            ops::embedding_bf16(runtime, metadata.token_ids(), &self.weights.embedding)?;
        let mut normalized = ops::rms_norm_bf16(
            runtime,
            &hidden,
            &self.weights.layers[0].operator_norm,
            self.config.norm_eps,
        )?;

        for layer in 0..self.config.num_hidden_layers {
            let weights = &self.weights.layers[layer];
            let operator_output = match (&weights.operator, &mut cache.layers[layer]) {
                (OperatorWeights::Attention(operator), BatchLayerCache::Attention(arena)) => self
                    .attention_batch(
                    runtime,
                    AttentionBatchArgs {
                        weights: operator,
                        normalized,
                        arena,
                        metadata,
                        topology,
                        max_segment_tokens: cache.max_segment_tokens,
                        precision,
                    },
                )?,
                (OperatorWeights::Conv(operator), BatchLayerCache::Conv(states)) => self
                    .short_conv_batch(runtime, operator, &normalized, states, metadata, precision)?,
                _ => anyhow::bail!("model/batch cache layer type mismatch at layer {layer}"),
            };
            let (post_operator, ffn_input) = ops::residual_rms_norm_bf16(
                runtime,
                &hidden,
                &operator_output,
                &weights.ffn_norm,
                self.config.norm_eps,
            )?;
            let ffn_output = self.feed_forward(
                runtime,
                weights,
                Some(&ffn_input),
                None,
                LayerExecution {
                    profile: None,
                    calibration: None,
                    layer,
                    precision,
                },
            )?;
            let next_norm = if layer + 1 < self.config.num_hidden_layers {
                &self.weights.layers[layer + 1].operator_norm
            } else {
                &self.weights.final_norm
            };
            (hidden, normalized) = ops::residual_rms_norm_bf16(
                runtime,
                &post_operator,
                &ffn_output,
                next_norm,
                self.config.norm_eps,
            )?;
        }

        let logits_input = ops::gather_rows_bf16(runtime, &normalized, metadata.output_rows())?;
        lm_head_dispatch(runtime, &logits_input, &self.weights, precision.fp8_bank)
    }

    fn short_conv_batch(
        &self,
        runtime: &CudaRuntime,
        weights: &ConvWeights,
        normalized: &Tensor<bf16>,
        states: &mut Tensor<bf16>,
        metadata: &GpuBatch,
        precision: ResolvedStepPrecision,
    ) -> Result<Tensor<bf16>> {
        let projected = linear_dispatch(runtime, normalized, &weights.input, precision)?;
        let mixed = ops::short_conv_segmented_lfm2_bf16(
            runtime,
            &projected,
            &weights.convolution,
            states,
            metadata.segment_offsets(),
            metadata.segment_slots(),
        )?;
        linear_dispatch(runtime, &mixed, &weights.output, precision)
    }

    fn attention_batch(
        &self,
        runtime: &CudaRuntime,
        args: AttentionBatchArgs<'_>,
    ) -> Result<Tensor<bf16>> {
        let AttentionBatchArgs {
            weights,
            normalized,
            arena,
            metadata,
            topology,
            max_segment_tokens,
            precision,
        } = args;
        let num_tokens = normalized.dims()[0];
        let mut query = linear_dispatch(runtime, &normalized, &weights.query, precision)?
            .reshape(Shape::new([num_tokens, 32, 64]))?;
        let mut key = linear_dispatch(runtime, &normalized, &weights.key, precision)?
            .reshape(Shape::new([num_tokens, 8, 64]))?;
        let value = linear_dispatch(runtime, &normalized, &weights.value, precision)?
            .reshape(Shape::new([num_tokens, 8, 64]))?;

        let decode_shaped = topology == KernelTopology::DecodeSingleTokenPerSeq;
        let one_kernel_decode = decode_shaped
            && !arena.precision().is_fp8()
            && ops::should_use_mok_one_kernel(
                arena.page_size().value(),
                metadata.max_context_tokens(),
                num_tokens,
            );
        let attended = if one_kernel_decode {
            ops::fused_ragged_paged_attention_decode_lfm2_bf16(
                runtime,
                ops::FusedRaggedAttentionInput {
                    attention: ops::FusedAttentionInput {
                        query_raw: &query,
                        key_raw: &key,
                        value_raw: &value,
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
            )?
        } else if decode_shaped {
            ops::qk_norm_rope_kv_write_arena_decode_bf16(
                runtime,
                ops::QkPostprocessInput {
                    query: &mut query,
                    key: &key,
                    value: &value,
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
                query: &query,
                arena,
                block_tables: metadata.block_tables(),
                block_table_stride: metadata.block_table_stride(),
                request_slots: metadata.request_slots(),
                position_ids: metadata.positions(),
            };
            if splits > 1 {
                let mut partials =
                    runtime.alloc_uninit::<f32>(Shape::new([num_tokens, 32, splits, 66]))?;
                let mut out = runtime.alloc_bf16(Shape::new([num_tokens, 32, 64]))?;
                ops::paged_ragged_attention_splitk_lfm2_bf16_into(
                    runtime,
                    fast_input,
                    &mut partials,
                    splits,
                    &mut out,
                )?;
                out
            } else {
                ops::paged_ragged_attention_fast_lfm2_bf16(runtime, fast_input)?
            }
        } else {
            query = ops::rms_norm_bf16(runtime, &query, &weights.query_norm, self.config.norm_eps)?;
            key = ops::rms_norm_bf16(runtime, &key, &weights.key_norm, self.config.norm_eps)?;
            ops::rope_qk_bf16_inplace(
                runtime,
                &mut query,
                &mut key,
                &self.inv_freq,
                metadata.positions(),
            )?;
            arena.write_lfm2(runtime, &key, &value, metadata.physical_slots())?;
            if topology == KernelTopology::ContiguousPrefill {
                ops::prefill_attention_lfm2_bf16(runtime, &query, &key, &value)?
            } else if topology == KernelTopology::SegmentedColdPrefill
                && ops::prefill_dispatch::flash_prefill_enabled()
            {
                ops::segmented_prefill_attention_lfm2_bf16(
                    runtime,
                    &query,
                    &key,
                    &value,
                    metadata.segment_offsets(),
                    metadata.segment_offsets().numel() - 1,
                    max_segment_tokens,
                )?
            } else {
                ops::hybrid_ragged_attention_lfm2_bf16(
                    runtime,
                    ops::HybridRaggedAttentionInput {
                        query: &query,
                        current_key: &key,
                        current_value: &value,
                        arena,
                        block_tables: metadata.block_tables(),
                        block_table_stride: metadata.block_table_stride(),
                        request_slots: metadata.request_slots(),
                        position_ids: metadata.positions(),
                        segment_offsets: metadata.segment_offsets(),
                    },
                )?
            }
        }
        .reshape(Shape::new([num_tokens, self.config.hidden_size]))?;
        linear_dispatch(runtime, &attended, &weights.output, precision)
    }
}
