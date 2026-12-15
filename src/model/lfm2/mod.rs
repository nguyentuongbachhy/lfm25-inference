use std::{collections::HashMap, path::Path};

use anyhow::{Context as _, Result, ensure};
use half::bf16;

use crate::{
    cache::{
        FixedBlockTables, KvPageAllocator, KvPageSize, KvPoolSnapshot, KvPrecision, PagedKvArena,
        PagedKvCache,
    },
    config::Lfm2Config,
    cuda::{CudaRuntime, Fp8ScaleMode},
    ops,
    scheduler::{GpuBatch, TransferCounters},
    tensor::{Shape, Tensor},
    weights::WeightStore,
};

use super::{
    CalibrationCollector, CalibrationTensorKind, DecodeProfileMode, Fp8GemmErrorReport,
    HiddenCapture, ModelProfileRecorder, ProfileRegion, characterize_gemm_site, profiled,
    quantization::{Fp8LinearWeight, Fp8PrecisionPolicy, Fp8SitePolicy},
};

#[allow(clippy::large_enum_variant)]
enum LayerCache {
    Conv(Tensor<bf16>),
    Attention(PagedKvCache),
}

struct FeedForwardWeights {
    gate_up: LinearWeight,
    down: LinearWeight,
}

struct ConvWeights {
    input: LinearWeight,
    convolution: Tensor<bf16>,
    output: LinearWeight,
}

struct AttentionWeights {
    query: LinearWeight,
    key: LinearWeight,
    value: LinearWeight,
    output: LinearWeight,
    query_norm: Tensor<bf16>,
    key_norm: Tensor<bf16>,
}

struct LinearWeight {
    bf16: Tensor<bf16>,
    fp8: Option<Fp8LinearWeight>,
}

impl LinearWeight {
    fn bf16(weight: Tensor<bf16>) -> Self {
        Self {
            bf16: weight,
            fp8: None,
        }
    }
}

enum OperatorWeights {
    Conv(Box<ConvWeights>),
    Attention(Box<AttentionWeights>),
}

struct LayerWeights {
    operator_norm: Tensor<bf16>,
    operator: OperatorWeights,
    ffn_norm: Tensor<bf16>,
    feed_forward: FeedForwardWeights,
}

struct Lfm2Weights {
    embedding: Tensor<bf16>,
    lm_head_fp8: Option<Fp8LinearWeight>,
    layers: Vec<LayerWeights>,
    final_norm: Tensor<bf16>,
}

impl Lfm2Weights {
    fn from_store(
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
            lm_head_fp8: None,
            layers,
            final_norm,
        })
    }
}

pub struct SpeculativeCheckpoint {
    pub(crate) start_sequence_length: usize,
    pub(crate) num_tokens: usize,
    pub(crate) conv_histories: Vec<(usize, Tensor<bf16>)>,
}

pub(crate) struct StepMetadataScratch {
    pub(crate) tokens: Tensor<u32>,
    pub(crate) positions: Tensor<u32>,
    pub(crate) slots: Tensor<i64>,
    pub(crate) positions_host: Vec<u32>,
    pub(crate) slots_host: Vec<i64>,
}

pub struct ModelCache {
    layers: Vec<LayerCache>,
    sequence_length: usize,
    capacity: usize,
    metadata_scratch: Option<StepMetadataScratch>,
}

#[allow(clippy::large_enum_variant)]
enum BatchLayerCache {
    Conv(Tensor<bf16>),
    Attention(PagedKvArena),
}

pub(crate) struct RaggedBatchInput<'a> {
    pub(crate) token_ids: &'a [u32],
    pub(crate) positions: &'a [u32],
    pub(crate) request_slots: &'a [u32],
    pub(crate) segment_offsets: &'a [u32],
    pub(crate) segment_slots: &'a [u32],
    pub(crate) output_rows: &'a [u32],
}

struct LayerExecution<'a> {
    profile: Option<&'a mut ModelProfileRecorder>,
    calibration: Option<&'a mut CalibrationCollector>,
    layer: usize,
    use_fp8: bool,
}

struct AttentionStep<'a> {
    cache: &'a mut PagedKvCache,
    slots: &'a Tensor<i64>,
    positions: &'a Tensor<u32>,
    contiguous_prefill: bool,
    context_tokens: usize,
}

/// Shared serving cache. It owns one physical KV arena per attention layer,
/// while all layers use the same physical page IDs and logical block tables.
pub struct BatchModelCache {
    id: u64,
    layers: Vec<BatchLayerCache>,
    allocator: KvPageAllocator,
    block_tables: FixedBlockTables,
    gpu_batch: GpuBatch,
    slot_active: Vec<bool>,
    allocated_tokens: Vec<usize>,
    reservations: Vec<usize>,
    physical_slots_host: Vec<i64>,
    segment_offsets_host: Vec<u32>,
    segment_slots_host: Vec<u32>,
    output_rows_host: Vec<u32>,
    page_size: KvPageSize,
    kv_precision: KvPrecision,
    is_contiguous_prefill: bool,
    is_segmented_prefill: bool,
    max_segment_tokens: usize,
}

impl BatchModelCache {
    fn new(
        runtime: &CudaRuntime,
        config: &Lfm2Config,
        request_slots: usize,
        maximum_batch_tokens: usize,
        physical_pages: usize,
        page_size: KvPageSize,
        kv_precision: KvPrecision,
    ) -> Result<Self> {
        ensure!(request_slots > 0, "batch cache requires request slots");
        ensure!(
            maximum_batch_tokens > 0,
            "batch cache requires token capacity"
        );
        let pages_per_slot = config.max_position_embeddings.div_ceil(page_size.value());
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer in 0..config.num_hidden_layers {
            if config.is_attention_layer(layer) {
                layers.push(BatchLayerCache::Attention(
                    PagedKvArena::new_with_precision(
                        runtime,
                        physical_pages,
                        page_size,
                        kv_precision,
                    )?,
                ));
            } else {
                layers.push(BatchLayerCache::Conv(runtime.zeros::<bf16>(Shape::new(
                    [request_slots, config.hidden_size, config.conv_l_cache - 1],
                ))?));
            }
        }
        Ok(Self {
            id: NEXT_CACHE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            layers,
            allocator: KvPageAllocator::new(physical_pages, page_size)?,
            block_tables: FixedBlockTables::new(request_slots, pages_per_slot)?,
            gpu_batch: GpuBatch::new(runtime, maximum_batch_tokens, request_slots, pages_per_slot)?,
            slot_active: vec![false; request_slots],
            allocated_tokens: vec![0; request_slots],
            reservations: vec![0; request_slots],
            physical_slots_host: Vec::with_capacity(maximum_batch_tokens),
            segment_offsets_host: Vec::with_capacity(request_slots + 1),
            segment_slots_host: Vec::with_capacity(request_slots),
            output_rows_host: Vec::with_capacity(request_slots),
            page_size,
            kv_precision,
            is_contiguous_prefill: false,
            is_segmented_prefill: false,
            max_segment_tokens: 0,
        })
    }

    pub fn kv_precision(&self) -> KvPrecision {
        self.kv_precision
    }

    pub fn reserve(&mut self, request_slot: usize, maximum_tokens: usize) -> Result<()> {
        ensure!(
            request_slot < self.reservations.len(),
            "request slot out of range"
        );
        ensure!(
            !self.slot_active[request_slot],
            "request slot is already active"
        );
        let pages = self
            .allocator
            .try_reserve_tokens(maximum_tokens)
            .map_err(anyhow::Error::new)?;
        self.reservations[request_slot] = pages;
        self.slot_active[request_slot] = true;
        Ok(())
    }

    pub fn release(&mut self, runtime: &CudaRuntime, request_slot: usize) -> Result<()> {
        ensure!(
            request_slot < self.reservations.len(),
            "request slot out of range"
        );
        let tokens = self.allocated_tokens[request_slot];
        let table = self.block_tables.slot_mut(request_slot)?;
        self.allocator.release_sequence(tokens, table);
        self.allocator
            .try_release_reservation(self.reservations[request_slot])
            .map_err(anyhow::Error::new)?;
        self.reservations[request_slot] = 0;
        self.allocated_tokens[request_slot] = 0;
        self.slot_active[request_slot] = false;
        for layer in &mut self.layers {
            if let BatchLayerCache::Conv(states) = layer {
                let elements = states.dims()[1]
                    .checked_mul(states.dims()[2])
                    .context("convolution state slot overflow")?;
                let start = request_slot
                    .checked_mul(elements)
                    .context("convolution state offset overflow")?;
                runtime.zero_bf16_range(states, start, elements)?;
            }
        }
        Ok(())
    }

    pub(crate) fn prime_context(
        &mut self,
        runtime: &CudaRuntime,
        request_slots: usize,
        context_tokens: usize,
    ) -> Result<()> {
        ensure!(context_tokens > 0, "primed context must be positive");
        ensure!(
            request_slots <= self.allocated_tokens.len(),
            "primed request count exceeds cache slots"
        );
        for slot in 0..request_slots {
            ensure!(
                self.allocated_tokens[slot] == 0 && self.slot_active[slot],
                "primed slot must be active and empty"
            );
            let table = self.block_tables.slot_mut(slot)?;
            let allocated = self
                .allocator
                .grow_sequence(0, context_tokens, table, &mut self.reservations[slot])
                .map_err(anyhow::Error::new)?;
            let pages = context_tokens.div_ceil(self.page_size.value());
            ensure!(allocated == pages, "primed KV page count mismatch");
            self.gpu_batch
                .update_block_table_range(runtime, slot, 0, &table[..pages])?;
            self.allocated_tokens[slot] = context_tokens;
        }
        Ok(())
    }

    fn prepare_tokens(
        &mut self,
        runtime: &CudaRuntime,
        token_ids: &[u32],
        positions: &[u32],
        request_slots: &[u32],
    ) -> Result<()> {
        ensure!(
            token_ids.len() == positions.len(),
            "batch token/position mismatch"
        );
        ensure!(
            token_ids.len() == request_slots.len(),
            "batch token/slot mismatch"
        );
        self.physical_slots_host.clear();
        for (&position, &request_slot) in positions.iter().zip(request_slots) {
            let slot = usize::try_from(request_slot).context("request slot exceeds usize")?;
            ensure!(
                slot < self.allocated_tokens.len(),
                "request slot out of range"
            );
            ensure!(
                self.slot_active[slot],
                "request slot has no active KV reservation"
            );
            let target = usize::try_from(position)
                .context("position exceeds usize")?
                .checked_add(1)
                .context("position overflow")?;
            ensure!(
                target == self.allocated_tokens[slot].saturating_add(1),
                "decode positions for slot {slot} must be sequential"
            );
            let table = self.block_tables.slot_mut(slot)?;
            let old_pages = self.allocated_tokens[slot].div_ceil(self.page_size.value());
            let allocated = self
                .allocator
                .grow_sequence(
                    self.allocated_tokens[slot],
                    target,
                    table,
                    &mut self.reservations[slot],
                )
                .map_err(anyhow::Error::new)?;
            if allocated > 0 {
                let new_pages = target.div_ceil(self.page_size.value());
                self.gpu_batch.update_block_table_range(
                    runtime,
                    slot,
                    old_pages,
                    &table[old_pages..new_pages],
                )?;
            }
            let logical_page = usize::try_from(position)? / self.page_size.value();
            let offset = usize::try_from(position)? % self.page_size.value();
            let physical_page = usize::try_from(table[logical_page])?;
            let physical_slot = physical_page
                .checked_mul(self.page_size.value())
                .and_then(|value| value.checked_add(offset))
                .context("physical KV slot overflow")?;
            self.physical_slots_host.push(i64::try_from(physical_slot)?);
            self.allocated_tokens[slot] = target;
        }
        self.gpu_batch.update_step(
            runtime,
            token_ids,
            positions,
            request_slots,
            &self.physical_slots_host,
        )
    }

    fn prepare_decode(
        &mut self,
        runtime: &CudaRuntime,
        token_ids: &[u32],
        positions: &[u32],
        request_slots: &[u32],
    ) -> Result<()> {
        self.is_contiguous_prefill = false;
        self.is_segmented_prefill = false;
        self.max_segment_tokens = 0;
        self.prepare_tokens(runtime, token_ids, positions, request_slots)?;
        self.segment_offsets_host.clear();
        self.segment_slots_host.clear();
        self.output_rows_host.clear();
        self.segment_offsets_host.push(0);
        for (row, &slot) in request_slots.iter().enumerate() {
            self.segment_offsets_host.push(u32::try_from(row + 1)?);
            self.segment_slots_host.push(slot);
            self.output_rows_host.push(u32::try_from(row)?);
        }
        self.gpu_batch.update_segments(
            runtime,
            &self.segment_offsets_host,
            &self.segment_slots_host,
            &self.output_rows_host,
        )
    }

    fn prepare_ragged(
        &mut self,
        runtime: &CudaRuntime,
        input: &RaggedBatchInput<'_>,
    ) -> Result<()> {
        self.is_contiguous_prefill = input.segment_offsets.len() == 2
            && input.positions.first().copied() == Some(0)
            && input.token_ids.len() > 1;
        let all_start_at_zero = input.segment_offsets.windows(2).all(|w| {
            let start = w[0] as usize;
            start < input.positions.len() && input.positions[start] == 0
        });
        self.is_segmented_prefill =
            input.segment_offsets.len() > 2 && all_start_at_zero && input.token_ids.len() > 1;
        self.max_segment_tokens = if self.is_segmented_prefill {
            input
                .segment_offsets
                .windows(2)
                .map(|w| (w[1] - w[0]) as usize)
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        ensure!(
            input.segment_offsets.last().copied() == Some(u32::try_from(input.token_ids.len())?),
            "last segment offset must equal flattened token count"
        );
        for window in input.segment_offsets.windows(2) {
            ensure!(
                window[0] < window[1],
                "segments must be non-empty and ordered"
            );
        }
        for (&row, &slot) in input.output_rows.iter().zip(input.segment_slots) {
            let row = usize::try_from(row)?;
            ensure!(row < input.token_ids.len(), "output row out of range");
            ensure!(
                input.request_slots[row] == slot,
                "output row does not belong to segment slot"
            );
        }
        self.prepare_tokens(
            runtime,
            input.token_ids,
            input.positions,
            input.request_slots,
        )?;
        self.gpu_batch.update_segments(
            runtime,
            input.segment_offsets,
            input.segment_slots,
            input.output_rows,
        )
    }

    pub fn kv_snapshot(&self) -> KvPoolSnapshot {
        self.allocator.snapshot()
    }

    pub fn transfers(&self) -> TransferCounters {
        self.gpu_batch.transfers()
    }

    pub(crate) fn begin_serving_measurement(&mut self) {
        self.gpu_batch.reset_transfers();
        self.allocator.reset_peak();
    }
}

impl ModelCache {
    pub fn new(
        runtime: &CudaRuntime,
        config: &Lfm2Config,
        capacity: usize,
        page_size: KvPageSize,
    ) -> Result<Self> {
        Self::new_with_precision(runtime, config, capacity, page_size, KvPrecision::Bf16)
    }

    pub fn new_with_precision(
        runtime: &CudaRuntime,
        config: &Lfm2Config,
        capacity: usize,
        page_size: KvPageSize,
        kv_precision: KvPrecision,
    ) -> Result<Self> {
        ensure!(capacity > 0, "model cache capacity must be positive");
        ensure!(
            capacity <= config.max_position_embeddings,
            "cache capacity {capacity} exceeds model limit {}",
            config.max_position_embeddings
        );
        let mut layers = Vec::with_capacity(config.num_hidden_layers);

        for layer in 0..config.num_hidden_layers {
            if config.is_attention_layer(layer) {
                layers.push(LayerCache::Attention(PagedKvCache::new_with_precision(
                    runtime,
                    capacity,
                    page_size,
                    kv_precision,
                )?));
            } else {
                layers.push(LayerCache::Conv(runtime.zeros::<bf16>(Shape::new([
                    config.hidden_size,
                    config.conv_l_cache - 1,
                ]))?));
            }
        }
        let metadata_scratch = Some(StepMetadataScratch {
            tokens: runtime.alloc_uninit::<u32>(Shape::new([16]))?,
            positions: runtime.alloc_uninit::<u32>(Shape::new([16]))?,
            slots: runtime.alloc_uninit::<i64>(Shape::new([16]))?,
            positions_host: Vec::with_capacity(16),
            slots_host: Vec::with_capacity(16),
        });

        Ok(Self {
            layers,
            sequence_length: 0,
            capacity,
            metadata_scratch,
        })
    }

    #[cfg(test)]
    pub fn reset(&mut self, runtime: &CudaRuntime) -> Result<()> {
        self.sequence_length = 0;
        for layer in &mut self.layers {
            if let LayerCache::Conv(state) = layer {
                runtime.zero_bf16_range(state, 0, state.numel())?;
            }
        }
        Ok(())
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn sequence_length(&self) -> usize {
        self.sequence_length
    }
}

static NEXT_MODEL_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static NEXT_CACHE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub struct Lfm2Model {
    id: u64,
    config: Lfm2Config,
    model_sha256: String,
    tokenizer_sha256: Option<String>,
    weights: Lfm2Weights,
    inv_freq: Tensor<f32>,
    decode_fp8_enabled: bool,
    fp8_generation: u64,
    fused_rms_fp8_enabled: bool,
    fused_swiglu_fp8_enabled: bool,
    metadata_scratch_enabled: bool,
    maximum_fp8_batch: usize,
}

fn install_linear_fp8(
    runtime: &CudaRuntime,
    weight: &mut LinearWeight,
    site: Option<&Fp8SitePolicy>,
) -> Result<usize> {
    weight.fp8 = None;
    let Some(site) = site.filter(|site| site.enabled) else {
        return Ok(0);
    };
    ensure!(weight.bf16.rank() == 2, "FP8 weight must be rank 2");
    let n = weight.bf16.dims()[0];
    let k = weight.bf16.dims()[1];
    runtime
        .blaslt()
        .prepare_linear_fp8(1, n, k, Fp8ScaleMode::Tensorwide)?;
    weight.fp8 = Some(Fp8LinearWeight {
        data: ops::quantize_weight_e4m3(runtime, &weight.bf16, site.weight_scale)?,
        activation_scale: site.activation_scale,
        weight_scale: site.weight_scale,
    });
    Ok(1)
}

fn linear_dispatch(
    runtime: &CudaRuntime,
    input: &Tensor<bf16>,
    weight: &LinearWeight,
    use_fp8: bool,
) -> Result<Tensor<bf16>> {
    match (use_fp8, weight.fp8.as_ref()) {
        (true, Some(fp8)) => ops::linear_fp8_e4m3(
            runtime,
            input,
            &fp8.data,
            fp8.activation_scale,
            fp8.weight_scale,
        ),
        _ => ops::linear_bf16(runtime, input, &weight.bf16),
    }
}

fn linear_dispatch_input(
    runtime: &CudaRuntime,
    input_bf16: Option<&Tensor<bf16>>,
    input_fp8: Option<&Tensor<u8>>,
    weight: &LinearWeight,
    use_fp8: bool,
) -> Result<Tensor<bf16>> {
    match (use_fp8, weight.fp8.as_ref(), input_fp8) {
        (true, Some(fp8), Some(quantized)) => ops::linear_fp8_e4m3_from_fp8(
            runtime,
            quantized,
            &fp8.data,
            fp8.activation_scale,
            fp8.weight_scale,
        ),
        (true, Some(fp8), None) => {
            let input = input_bf16
                .context("linear_dispatch requires BF16 input when FP8 input is absent")?;
            ops::linear_fp8_e4m3(
                runtime,
                input,
                &fp8.data,
                fp8.activation_scale,
                fp8.weight_scale,
            )
        }
        _ => {
            let input =
                input_bf16.context("linear_dispatch requires BF16 input for non-FP8 GEMM")?;
            ops::linear_bf16(runtime, input, &weight.bf16)
        }
    }
}

struct AttentionBatchArgs<'a> {
    weights: &'a AttentionWeights,
    normalized: Tensor<bf16>,
    arena: &'a mut PagedKvArena,
    metadata: &'a GpuBatch,
    is_contiguous_prefill: bool,
    is_segmented_prefill: bool,
    max_segment_tokens: usize,
    use_fp8: bool,
}

impl Lfm2Model {
    pub(crate) fn resident_weight_bytes(&self) -> usize {
        fn tensor_bf16_bytes(tensor: &Tensor<bf16>) -> usize {
            tensor.numel().saturating_mul(std::mem::size_of::<bf16>())
        }
        fn linear_bytes(weight: &LinearWeight) -> usize {
            tensor_bf16_bytes(&weight.bf16).saturating_add(weight.fp8.as_ref().map_or(0, |fp8| {
                fp8.data.numel().saturating_mul(std::mem::size_of::<u8>())
            }))
        }
        let mut bytes = tensor_bf16_bytes(&self.weights.embedding)
            .saturating_add(tensor_bf16_bytes(&self.weights.final_norm))
            .saturating_add(
                self.inv_freq
                    .numel()
                    .saturating_mul(std::mem::size_of::<f32>()),
            )
            .saturating_add(
                self.weights
                    .lm_head_fp8
                    .as_ref()
                    .map_or(0, |fp8| fp8.data.numel()),
            );
        for layer in &self.weights.layers {
            bytes = bytes
                .saturating_add(tensor_bf16_bytes(&layer.operator_norm))
                .saturating_add(tensor_bf16_bytes(&layer.ffn_norm))
                .saturating_add(linear_bytes(&layer.feed_forward.gate_up))
                .saturating_add(linear_bytes(&layer.feed_forward.down));
            bytes = match &layer.operator {
                OperatorWeights::Conv(conv) => bytes
                    .saturating_add(linear_bytes(&conv.input))
                    .saturating_add(tensor_bf16_bytes(&conv.convolution))
                    .saturating_add(linear_bytes(&conv.output)),
                OperatorWeights::Attention(attention) => bytes
                    .saturating_add(linear_bytes(&attention.query))
                    .saturating_add(linear_bytes(&attention.key))
                    .saturating_add(linear_bytes(&attention.value))
                    .saturating_add(linear_bytes(&attention.output))
                    .saturating_add(tensor_bf16_bytes(&attention.query_norm))
                    .saturating_add(tensor_bf16_bytes(&attention.key_norm)),
            };
        }
        bytes
    }

    pub fn load(runtime: &CudaRuntime, model_dir: &Path) -> Result<Self> {
        let config = Lfm2Config::from_model_dir(model_dir)?;
        let head_dim = config.head_dim();
        let inv_freq_host: Vec<f32> = (0..head_dim / 2)
            .map(|index| {
                config
                    .rope_theta
                    .powf(-2.0 * index as f32 / head_dim as f32)
            })
            .collect();
        let inv_freq = runtime.upload(&inv_freq_host, Shape::new([head_dim / 2]))?;
        for (output, input) in [
            (6144, 2048),
            (2048, 2048),
            (8192, 2048),
            (16384, 2048),
            (2048, 8192),
            (512, 2048),
            (65536, 2048),
        ] {
            runtime.blaslt().prepare_linear_bf16(1, output, input)?;
        }
        let mut weight_store = WeightStore::load(runtime, model_dir)?;
        let model_sha256 = weight_store.model_sha256().to_string();
        let tokenizer_sha256 = std::fs::read(model_dir.join("tokenizer.json"))
            .ok()
            .map(|bytes| {
                use sha2::{Digest as _, Sha256};
                let digest = Sha256::digest(&bytes);
                let mut hex = String::with_capacity(64);
                for byte in digest {
                    use std::fmt::Write as _;
                    let _ = write!(&mut hex, "{byte:02x}");
                }
                hex
            });
        ensure!(
            weight_store.len() == 148,
            "expected 148 tensors, loaded {}",
            weight_store.len()
        );
        let weights = Lfm2Weights::from_store(runtime, &config, &mut weight_store)?;
        ensure!(
            weights.embedding.dims() == [config.vocab_size, config.hidden_size],
            "embedding weight does not match model config"
        );
        Ok(Self {
            id: NEXT_MODEL_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            config,
            model_sha256,
            tokenizer_sha256,
            weights,
            inv_freq,
            decode_fp8_enabled: false,
            fp8_generation: 0,
            fused_rms_fp8_enabled: std::env::var("LFM25_FUSED_RMS_FP8")
                .map(|v| v != "0" && v != "false")
                .unwrap_or(false),
            fused_swiglu_fp8_enabled: std::env::var("LFM25_FUSED_SWIGLU_FP8")
                .map(|v| v != "0" && v != "false")
                .unwrap_or(false),
            metadata_scratch_enabled: std::env::var("LFM25_METADATA_SCRATCH")
                .map(|v| v != "0" && v != "false")
                .unwrap_or(false),
            maximum_fp8_batch: 1,
        })
    }

    pub fn config(&self) -> &Lfm2Config {
        &self.config
    }

    pub(crate) fn decode_fp8_enabled(&self) -> bool {
        self.decode_fp8_enabled
    }

    pub(crate) fn set_fused_rms_fp8_enabled(&mut self, enabled: bool) {
        self.fused_rms_fp8_enabled = enabled;
    }

    pub(crate) fn set_fused_swiglu_fp8_enabled(&mut self, enabled: bool) {
        self.fused_swiglu_fp8_enabled = enabled;
    }

    pub(crate) fn set_metadata_scratch_enabled(&mut self, enabled: bool) {
        self.metadata_scratch_enabled = enabled;
    }

    pub(crate) fn maximum_fp8_batch(&self) -> usize {
        self.maximum_fp8_batch
    }

    pub(crate) fn install_fp8_policy(
        &mut self,
        runtime: &CudaRuntime,
        policy: &Fp8PrecisionPolicy,
    ) -> Result<usize> {
        self.install_fp8_policy_with_provenance_gate(runtime, policy, false)
    }

    pub(crate) fn install_fp8_policy_with_provenance_gate(
        &mut self,
        runtime: &CudaRuntime,
        policy: &Fp8PrecisionPolicy,
        require_v2_provenance: bool,
    ) -> Result<usize> {
        ensure!(
            policy.decode_only,
            "only decode-only FP8 policies are supported"
        );
        let (major, minor) = runtime.compute_capability()?;
        ensure!(
            major > 8 || (major == 8 && minor >= 9),
            "FP8 E4M3 requires GPU compute capability >= 8.9, active GPU is {major}.{minor}"
        );
        let cc_str = format!("{major}.{minor}");
        let valid_sites = self.config.valid_fp8_site_names();
        let expected_cfg_hash =
            (!self.config.config_sha256.is_empty()).then_some(self.config.config_sha256.as_str());
        policy.validate(
            &valid_sites,
            crate::precision::Fp8ExpectedProvenance {
                model_sha256: (!self.model_sha256.is_empty()).then_some(self.model_sha256.as_str()),
                config_sha256: expected_cfg_hash,
                tokenizer_sha256: self.tokenizer_sha256.as_deref(),
                gpu_compute_capability: Some(&cc_str),
            },
            require_v2_provenance,
        )?;
        // Bump generation BEFORE mutating any layer weight buffer so a mid-way
        // allocation failure can never leave stale CUDA Graph bindings pointing
        // to freed/replaced FP8 device addresses.
        self.fp8_generation = self.fp8_generation.wrapping_add(1);
        self.decode_fp8_enabled = false;
        let mut by_site = HashMap::with_capacity(policy.sites.len());
        for site in &policy.sites {
            by_site.insert(site.site.as_str(), site);
        }
        let mut enabled = 0usize;
        for (layer, weights) in self.weights.layers.iter_mut().enumerate() {
            enabled += install_linear_fp8(
                runtime,
                &mut weights.feed_forward.gate_up,
                by_site
                    .get(format!("layers.{layer}.mlp.gate_up").as_str())
                    .copied(),
            )?;
            enabled += install_linear_fp8(
                runtime,
                &mut weights.feed_forward.down,
                by_site
                    .get(format!("layers.{layer}.mlp.down").as_str())
                    .copied(),
            )?;
            match &mut weights.operator {
                OperatorWeights::Conv(conv) => {
                    enabled += install_linear_fp8(
                        runtime,
                        &mut conv.input,
                        by_site
                            .get(format!("layers.{layer}.conv.input").as_str())
                            .copied(),
                    )?;
                    enabled += install_linear_fp8(
                        runtime,
                        &mut conv.output,
                        by_site
                            .get(format!("layers.{layer}.conv.output").as_str())
                            .copied(),
                    )?;
                }
                OperatorWeights::Attention(attention) => {
                    for (name, weight) in [
                        ("query", &mut attention.query),
                        ("key", &mut attention.key),
                        ("value", &mut attention.value),
                        ("output", &mut attention.output),
                    ] {
                        enabled += install_linear_fp8(
                            runtime,
                            weight,
                            by_site
                                .get(format!("layers.{layer}.attention.{name}").as_str())
                                .copied(),
                        )?;
                    }
                }
            }
        }
        self.weights.lm_head_fp8 = match by_site.get("lm_head").copied() {
            Some(site) if site.enabled => {
                runtime.blaslt().prepare_linear_fp8(
                    1,
                    self.weights.embedding.dims()[0],
                    self.weights.embedding.dims()[1],
                    Fp8ScaleMode::Tensorwide,
                )?;
                enabled = enabled.saturating_add(1);
                Some(Fp8LinearWeight {
                    data: ops::quantize_weight_e4m3(
                        runtime,
                        &self.weights.embedding,
                        site.weight_scale,
                    )?,
                    activation_scale: site.activation_scale,
                    weight_scale: site.weight_scale,
                })
            }
            _ => None,
        };
        self.decode_fp8_enabled = enabled > 0;
        self.fp8_generation = self.fp8_generation.wrapping_add(1);
        self.maximum_fp8_batch = 1;
        Ok(enabled)
    }

    pub(crate) fn prepare_batched_fp8(
        &mut self,
        runtime: &CudaRuntime,
        maximum_batch: usize,
    ) -> Result<()> {
        ensure!(maximum_batch > 0, "FP8 batch limit must be positive");
        ensure!(
            self.has_installed_fp8_weights(),
            "cannot prepare batched FP8 without installed weights"
        );
        for batch in 1..=maximum_batch {
            for layer in &self.weights.layers {
                for weight in [&layer.feed_forward.gate_up, &layer.feed_forward.down] {
                    if weight.fp8.is_some() {
                        runtime.blaslt().prepare_linear_fp8(
                            batch,
                            weight.bf16.dims()[0],
                            weight.bf16.dims()[1],
                            Fp8ScaleMode::Tensorwide,
                        )?;
                    }
                }
                match &layer.operator {
                    OperatorWeights::Conv(conv) => {
                        for weight in [&conv.input, &conv.output] {
                            if weight.fp8.is_some() {
                                runtime.blaslt().prepare_linear_fp8(
                                    batch,
                                    weight.bf16.dims()[0],
                                    weight.bf16.dims()[1],
                                    Fp8ScaleMode::Tensorwide,
                                )?;
                            }
                        }
                    }
                    OperatorWeights::Attention(attention) => {
                        for weight in [
                            &attention.query,
                            &attention.key,
                            &attention.value,
                            &attention.output,
                        ] {
                            if weight.fp8.is_some() {
                                runtime.blaslt().prepare_linear_fp8(
                                    batch,
                                    weight.bf16.dims()[0],
                                    weight.bf16.dims()[1],
                                    Fp8ScaleMode::Tensorwide,
                                )?;
                            }
                        }
                    }
                }
            }
            if self.weights.lm_head_fp8.is_some() {
                runtime.blaslt().prepare_linear_fp8(
                    batch,
                    self.weights.embedding.dims()[0],
                    self.weights.embedding.dims()[1],
                    Fp8ScaleMode::Tensorwide,
                )?;
            }
        }
        self.maximum_fp8_batch = maximum_batch;
        Ok(())
    }

    pub(crate) fn restrict_fp8_batch(&mut self, maximum_batch: usize) -> Result<()> {
        ensure!(maximum_batch > 0, "FP8 batch limit must be positive");
        ensure!(
            maximum_batch <= self.maximum_fp8_batch,
            "FP8 batch limit was not prepared"
        );
        self.maximum_fp8_batch = maximum_batch;
        Ok(())
    }

    pub(crate) fn set_decode_fp8_enabled(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || self.has_installed_fp8_weights(),
            "cannot enable FP8 decode before installing a policy"
        );
        self.decode_fp8_enabled = enabled;
        Ok(())
    }

    fn has_installed_fp8_weights(&self) -> bool {
        self.weights.lm_head_fp8.is_some()
            || self.weights.layers.iter().any(|layer| {
                layer.feed_forward.gate_up.fp8.is_some()
                    || layer.feed_forward.down.fp8.is_some()
                    || match &layer.operator {
                        OperatorWeights::Conv(conv) => {
                            conv.input.fp8.is_some() || conv.output.fp8.is_some()
                        }
                        OperatorWeights::Attention(attention) => {
                            attention.query.fp8.is_some()
                                || attention.key.fp8.is_some()
                                || attention.value.fp8.is_some()
                                || attention.output.fp8.is_some()
                        }
                    }
            })
    }

    pub fn new_cache(
        &self,
        runtime: &CudaRuntime,
        capacity: usize,
        page_size: KvPageSize,
    ) -> Result<ModelCache> {
        ModelCache::new(runtime, &self.config, capacity, page_size)
    }

    pub fn new_cache_with_precision(
        &self,
        runtime: &CudaRuntime,
        capacity: usize,
        page_size: KvPageSize,
        kv_precision: KvPrecision,
    ) -> Result<ModelCache> {
        ModelCache::new_with_precision(runtime, &self.config, capacity, page_size, kv_precision)
    }

    pub fn new_batch_cache(
        &self,
        runtime: &CudaRuntime,
        request_slots: usize,
        maximum_batch_tokens: usize,
        physical_pages: usize,
        page_size: KvPageSize,
    ) -> Result<BatchModelCache> {
        self.new_batch_cache_with_precision(
            runtime,
            request_slots,
            maximum_batch_tokens,
            physical_pages,
            page_size,
            KvPrecision::Bf16,
        )
    }

    pub fn new_batch_cache_with_precision(
        &self,
        runtime: &CudaRuntime,
        request_slots: usize,
        maximum_batch_tokens: usize,
        physical_pages: usize,
        page_size: KvPageSize,
        kv_precision: KvPrecision,
    ) -> Result<BatchModelCache> {
        let mut batches = Vec::with_capacity(request_slots.saturating_mul(12));
        batches.extend(1..=request_slots);
        let mut chunk = 1usize;
        while chunk <= maximum_batch_tokens {
            for decode in 0..=request_slots {
                let Some(batch) = decode.checked_add(chunk) else {
                    continue;
                };
                if batch <= maximum_batch_tokens {
                    batches.push(batch);
                }
            }
            let Some(next) = chunk.checked_mul(2) else {
                break;
            };
            chunk = next;
        }
        batches.sort_unstable();
        batches.dedup();
        for batch in batches {
            for (output, input) in [
                (6144, 2048),
                (2048, 2048),
                (8192, 2048),
                (16384, 2048),
                (2048, 8192),
                (512, 2048),
                (65536, 2048),
            ] {
                runtime.blaslt().prepare_linear_bf16(batch, output, input)?;
            }
        }
        BatchModelCache::new(
            runtime,
            &self.config,
            request_slots,
            maximum_batch_tokens,
            physical_pages,
            page_size,
            kv_precision,
        )
    }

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

    fn forward_prepared_batch(
        &self,
        runtime: &CudaRuntime,
        cache: &mut BatchModelCache,
    ) -> Result<Tensor<bf16>> {
        let token_count = cache.gpu_batch.token_ids().numel();
        let use_fp8 = self.decode_fp8_enabled && token_count <= self.maximum_fp8_batch;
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
                        is_contiguous_prefill: cache.is_contiguous_prefill,
                        is_segmented_prefill: cache.is_segmented_prefill,
                        max_segment_tokens: cache.max_segment_tokens,
                        use_fp8,
                    },
                )?,
                (OperatorWeights::Conv(operator), BatchLayerCache::Conv(states)) => self
                    .short_conv_batch(runtime, operator, &normalized, states, metadata, use_fp8)?,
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
                    use_fp8,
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
        match (use_fp8, self.weights.lm_head_fp8.as_ref()) {
            (true, Some(fp8)) => ops::linear_fp8_e4m3(
                runtime,
                &logits_input,
                &fp8.data,
                fp8.activation_scale,
                fp8.weight_scale,
            ),
            _ => ops::linear_bf16(runtime, &logits_input, &self.weights.embedding),
        }
    }

    pub fn forward_logits(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
    ) -> Result<Tensor<bf16>> {
        self.forward_logits_instrumented(runtime, cache, token_ids, None, None, None)
    }

    pub(crate) fn forward_logits_profiled(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
        profile: Option<&mut ModelProfileRecorder>,
    ) -> Result<Tensor<bf16>> {
        self.forward_logits_instrumented(runtime, cache, token_ids, profile, None, None)
    }

    pub(crate) fn forward_logits_calibrated(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
        calibration: &mut CalibrationCollector,
    ) -> Result<Tensor<bf16>> {
        self.forward_logits_instrumented(runtime, cache, token_ids, None, Some(calibration), None)
    }

    pub(crate) fn forward_logits_captured(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
        capture: &mut HiddenCapture,
    ) -> Result<Tensor<bf16>> {
        self.forward_logits_instrumented(runtime, cache, token_ids, None, None, Some(capture))
    }

    pub(crate) fn forward_logits_speculative(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
    ) -> Result<(Tensor<bf16>, SpeculativeCheckpoint)> {
        ensure!(
            !token_ids.is_empty(),
            "model forward requires at least one token"
        );
        let num_tokens = token_ids.len();
        let start = cache.sequence_length;
        let next_sequence_length = start
            .checked_add(num_tokens)
            .context("model sequence length overflow")?;
        ensure!(
            next_sequence_length <= cache.capacity,
            "request needs {} cache slots but capacity is {}",
            next_sequence_length,
            cache.capacity
        );

        let use_fp8_decode =
            self.decode_fp8_enabled && start > 0 && num_tokens <= self.maximum_fp8_batch;

        let fallback_metadata;
        let mut scratch = if self.metadata_scratch_enabled && num_tokens <= 16 {
            cache.metadata_scratch.take()
        } else {
            None
        };

        let (tokens, positions, slots) = if let Some(ref mut s) = scratch {
            s.positions_host.clear();
            s.slots_host.clear();
            for position in start..next_sequence_length {
                s.positions_host
                    .push(u32::try_from(position).context("position exceeds u32")?);
                s.slots_host
                    .push(i64::try_from(position).context("slot exceeds i64")?);
            }
            s.tokens.set_logical_shape(Shape::new([num_tokens]))?;
            s.positions.set_logical_shape(Shape::new([num_tokens]))?;
            s.slots.set_logical_shape(Shape::new([num_tokens]))?;
            runtime.upload_prefix(token_ids, &mut s.tokens)?;
            runtime.upload_prefix(&s.positions_host, &mut s.positions)?;
            runtime.upload_prefix(&s.slots_host, &mut s.slots)?;
            (&s.tokens, &s.positions, &s.slots)
        } else {
            let positions_host: Vec<u32> = (start..next_sequence_length)
                .map(|position| u32::try_from(position).context("position exceeds u32"))
                .collect::<Result<_>>()?;
            let slots_host: Vec<i64> = (start..next_sequence_length)
                .map(|slot| i64::try_from(slot).context("slot exceeds i64"))
                .collect::<Result<_>>()?;
            let t = runtime.upload(token_ids, Shape::new([num_tokens]))?;
            let p = runtime.upload(&positions_host, Shape::new([num_tokens]))?;
            let sl = runtime.upload(&slots_host, Shape::new([num_tokens]))?;
            fallback_metadata = (t, p, sl);
            (
                &fallback_metadata.0,
                &fallback_metadata.1,
                &fallback_metadata.2,
            )
        };

        let mut hidden = ops::embedding_bf16(runtime, tokens, &self.weights.embedding)?;
        let mut normalized = ops::rms_norm_bf16(
            runtime,
            &hidden,
            &self.weights.layers[0].operator_norm,
            self.config.norm_eps,
        )?;

        let mut conv_histories = Vec::new();
        let mut final_normalized_fp8 = None;

        for layer in 0..self.config.num_hidden_layers {
            let weights = &self.weights.layers[layer];
            let operator_output = match (&weights.operator, &mut cache.layers[layer]) {
                (OperatorWeights::Attention(operator), LayerCache::Attention(kv_cache)) => {
                    let (mut query, key, value) = (
                        linear_dispatch(runtime, &normalized, &operator.query, use_fp8_decode)?
                            .reshape(Shape::new([num_tokens, 32, 64]))?,
                        linear_dispatch(runtime, &normalized, &operator.key, use_fp8_decode)?
                            .reshape(Shape::new([num_tokens, 8, 64]))?,
                        linear_dispatch(runtime, &normalized, &operator.value, use_fp8_decode)?
                            .reshape(Shape::new([num_tokens, 8, 64]))?,
                    );

                    ops::qk_norm_rope_kv_write_decode_bf16(
                        runtime,
                        ops::QkPostprocessInput {
                            query: &mut query,
                            key: &key,
                            value: &value,
                            query_norm: &operator.query_norm,
                            key_norm: &operator.key_norm,
                            inv_freq: &self.inv_freq,
                            position_ids: positions,
                            slot_mapping: slots,
                            eps: self.config.norm_eps,
                        },
                        kv_cache,
                    )?;

                    let attended =
                        ops::paged_attention_fast_lfm2_bf16(runtime, &query, kv_cache, positions)?
                            .reshape(Shape::new([num_tokens, self.config.hidden_size]))?;
                    linear_dispatch(runtime, &attended, &operator.output, use_fp8_decode)?
                }
                (OperatorWeights::Conv(operator), LayerCache::Conv(state)) => {
                    let projected =
                        linear_dispatch(runtime, &normalized, &operator.input, use_fp8_decode)?;
                    let mut history = runtime.alloc_bf16(Shape::new([
                        num_tokens,
                        self.config.hidden_size,
                        self.config.conv_l_cache - 1,
                    ]))?;
                    let mixed = ops::short_conv_lfm2_bf16_with_history(
                        runtime,
                        &projected,
                        &operator.convolution,
                        state,
                        &mut history,
                    )?;
                    conv_histories.push((layer, history));
                    linear_dispatch(runtime, &mixed, &operator.output, use_fp8_decode)?
                }
                _ => anyhow::bail!("model/cache layer type mismatch at layer {layer}"),
            };

            let use_fused_rms_fp8_ffn = self.fused_rms_fp8_enabled
                && use_fp8_decode
                && weights.feed_forward.gate_up.fp8.is_some();

            let (post_operator, ffn_input_bf16, ffn_input_fp8) = if use_fused_rms_fp8_ffn {
                let gate_up_fp8 = weights.feed_forward.gate_up.fp8.as_ref().unwrap();
                let mut post_operator = runtime.alloc_bf16(hidden.shape().clone())?;
                let mut ffn_input_fp8 = runtime.alloc_fp8(hidden.shape().clone())?;
                ops::residual_rms_norm_bf16_to_e4m3_into(
                    runtime,
                    ops::FusedResidualRmsNormFp8Args {
                        residual: &hidden,
                        update: &operator_output,
                        weight: &weights.ffn_norm,
                        eps: self.config.norm_eps,
                        quant_scale: gate_up_fp8.activation_scale.quantize_multiplier,
                        residual_out: &mut post_operator,
                        normalized_fp8_out: &mut ffn_input_fp8,
                    },
                )?;
                (post_operator, None, Some(ffn_input_fp8))
            } else {
                let (post_operator, ffn_input) = ops::residual_rms_norm_bf16(
                    runtime,
                    &hidden,
                    &operator_output,
                    &weights.ffn_norm,
                    self.config.norm_eps,
                )?;
                (post_operator, Some(ffn_input), None)
            };

            let ffn_output = self.feed_forward(
                runtime,
                weights,
                ffn_input_bf16.as_ref(),
                ffn_input_fp8.as_ref(),
                LayerExecution {
                    profile: None,
                    calibration: None,
                    layer,
                    use_fp8: use_fp8_decode,
                },
            )?;

            let is_last_layer = layer + 1 == self.config.num_hidden_layers;
            let next_norm = if !is_last_layer {
                &self.weights.layers[layer + 1].operator_norm
            } else {
                &self.weights.final_norm
            };

            let use_fused_rms_fp8_final = is_last_layer
                && self.fused_rms_fp8_enabled
                && use_fp8_decode
                && self.weights.lm_head_fp8.is_some();

            if use_fused_rms_fp8_final {
                let lm_fp8 = self.weights.lm_head_fp8.as_ref().unwrap();
                let mut next_hidden = runtime.alloc_bf16(post_operator.shape().clone())?;
                let mut final_fp8 = runtime.alloc_fp8(post_operator.shape().clone())?;
                ops::residual_rms_norm_bf16_to_e4m3_into(
                    runtime,
                    ops::FusedResidualRmsNormFp8Args {
                        residual: &post_operator,
                        update: &ffn_output,
                        weight: next_norm,
                        eps: self.config.norm_eps,
                        quant_scale: lm_fp8.activation_scale.quantize_multiplier,
                        residual_out: &mut next_hidden,
                        normalized_fp8_out: &mut final_fp8,
                    },
                )?;
                hidden = next_hidden;
                final_normalized_fp8 = Some(final_fp8);
            } else {
                (hidden, normalized) = ops::residual_rms_norm_bf16(
                    runtime,
                    &post_operator,
                    &ffn_output,
                    next_norm,
                    self.config.norm_eps,
                )?;
            }
        }

        let logits = match (
            use_fp8_decode,
            self.weights.lm_head_fp8.as_ref(),
            final_normalized_fp8.as_ref(),
        ) {
            (true, Some(fp8), Some(final_fp8)) => ops::linear_fp8_e4m3_from_fp8(
                runtime,
                final_fp8,
                &fp8.data,
                fp8.activation_scale,
                fp8.weight_scale,
            ),
            (true, Some(fp8), None) => ops::linear_fp8_e4m3(
                runtime,
                &normalized,
                &fp8.data,
                fp8.activation_scale,
                fp8.weight_scale,
            ),
            _ => ops::linear_bf16(runtime, &normalized, &self.weights.embedding),
        }?;

        cache.sequence_length = next_sequence_length;
        if let Some(s) = scratch {
            cache.metadata_scratch = Some(s);
        }
        let checkpoint = SpeculativeCheckpoint {
            start_sequence_length: start,
            num_tokens,
            conv_histories,
        };
        Ok((logits, checkpoint))
    }

    pub(crate) fn rollback_speculative(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        checkpoint: SpeculativeCheckpoint,
        num_draft_accepted: usize,
    ) -> Result<()> {
        let valid_tokens = 1 + num_draft_accepted;
        ensure!(
            valid_tokens <= checkpoint.num_tokens,
            "cannot accept more tokens than evaluated: valid_tokens={}, num_tokens={}",
            valid_tokens,
            checkpoint.num_tokens
        );
        cache.sequence_length = checkpoint
            .start_sequence_length
            .checked_add(valid_tokens)
            .context("sequence length overflow during speculative rollback")?;

        if valid_tokens < checkpoint.num_tokens {
            let token_idx = valid_tokens - 1;
            for (layer, history) in checkpoint.conv_histories {
                if let LayerCache::Conv(state) = &mut cache.layers[layer] {
                    let elements = state.numel();
                    let source_start = token_idx * elements;
                    runtime.copy_bf16_range(&history, source_start, state, 0, elements)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn collect_calibration_weights(
        &self,
        runtime: &CudaRuntime,
        calibration: &mut CalibrationCollector,
    ) -> Result<()> {
        calibration.observe(
            runtime,
            "lm_head.weight",
            CalibrationTensorKind::Weight,
            &self.weights.embedding,
        )?;

        for (layer, weights) in self.weights.layers.iter().enumerate() {
            calibration.observe(
                runtime,
                format!("layers.{layer}.mlp.gate_up.weight"),
                CalibrationTensorKind::Weight,
                &weights.feed_forward.gate_up.bf16,
            )?;
            calibration.observe(
                runtime,
                format!("layers.{layer}.mlp.down.weight"),
                CalibrationTensorKind::Weight,
                &weights.feed_forward.down.bf16,
            )?;

            match &weights.operator {
                OperatorWeights::Attention(attention) => {
                    for (name, weight) in [
                        ("query", &attention.query.bf16),
                        ("key", &attention.key.bf16),
                        ("value", &attention.value.bf16),
                        ("output", &attention.output.bf16),
                    ] {
                        calibration.observe(
                            runtime,
                            format!("layers.{layer}.attention.{name}.weight"),
                            CalibrationTensorKind::Weight,
                            weight,
                        )?;
                    }
                }
                OperatorWeights::Conv(conv) => {
                    calibration.observe(
                        runtime,
                        format!("layers.{layer}.conv.input.weight"),
                        CalibrationTensorKind::Weight,
                        &conv.input.bf16,
                    )?;
                    calibration.observe(
                        runtime,
                        format!("layers.{layer}.conv.output.weight"),
                        CalibrationTensorKind::Weight,
                        &conv.output.bf16,
                    )?;
                }
            }
        }

        Ok(())
    }

    pub(crate) fn characterize_calibration_gemms(
        &self,
        runtime: &CudaRuntime,
        calibration: &CalibrationCollector,
    ) -> Result<Fp8GemmErrorReport> {
        let mut reports = Vec::with_capacity(77);

        for (layer, weights) in self.weights.layers.iter().enumerate() {
            for (operation, activation, weight_name, weight) in [
                (
                    "mlp.gate_up",
                    format!("layers.{layer}.mlp.gate_up.input"),
                    format!("layers.{layer}.mlp.gate_up.weight"),
                    &weights.feed_forward.gate_up.bf16,
                ),
                (
                    "mlp.down",
                    format!("layers.{layer}.mlp.down.input"),
                    format!("layers.{layer}.mlp.down.weight"),
                    &weights.feed_forward.down.bf16,
                ),
            ] {
                let site = format!("layers.{layer}.{operation}");
                eprintln!("characterizing real-checkpoint FP8 GEMM {site}");
                reports.push(characterize_gemm_site(
                    runtime,
                    calibration,
                    site,
                    &activation,
                    &weight_name,
                    weight,
                )?);
            }
        }

        eprintln!("characterizing real-checkpoint FP8 GEMM lm_head");
        reports.push(characterize_gemm_site(
            runtime,
            calibration,
            "lm_head".to_string(),
            "lm_head.input",
            "lm_head.weight",
            &self.weights.embedding,
        )?);

        for (layer, weights) in self.weights.layers.iter().enumerate() {
            match &weights.operator {
                OperatorWeights::Conv(conv) => {
                    for (operation, activation, weight_name, weight) in [
                        (
                            "conv.input",
                            format!("layers.{layer}.conv.input.input"),
                            format!("layers.{layer}.conv.input.weight"),
                            &conv.input.bf16,
                        ),
                        (
                            "conv.output",
                            format!("layers.{layer}.conv.output.input"),
                            format!("layers.{layer}.conv.output.weight"),
                            &conv.output.bf16,
                        ),
                    ] {
                        let site = format!("layers.{layer}.{operation}");
                        eprintln!("characterizing real-checkpoint FP8 GEMM {site}");
                        reports.push(characterize_gemm_site(
                            runtime,
                            calibration,
                            site,
                            &activation,
                            &weight_name,
                            weight,
                        )?);
                    }
                }
                OperatorWeights::Attention(attention) => {
                    let activation = format!("layers.{layer}.attention.qkv.input");
                    for (operation, weight_name, weight) in [
                        ("query", "query", &attention.query.bf16),
                        ("key", "key", &attention.key.bf16),
                        ("value", "value", &attention.value.bf16),
                    ] {
                        let site = format!("layers.{layer}.attention.{operation}");
                        let weight_name = format!("layers.{layer}.attention.{weight_name}.weight");
                        eprintln!("characterizing real-checkpoint FP8 GEMM {site}");
                        reports.push(characterize_gemm_site(
                            runtime,
                            calibration,
                            site,
                            &activation,
                            &weight_name,
                            weight,
                        )?);
                    }
                    let site = format!("layers.{layer}.attention.output");
                    let output_activation = format!("layers.{layer}.attention.output.input");
                    let output_weight = format!("layers.{layer}.attention.output.weight");
                    eprintln!("characterizing real-checkpoint FP8 GEMM {site}");
                    reports.push(characterize_gemm_site(
                        runtime,
                        calibration,
                        site,
                        &output_activation,
                        &output_weight,
                        &attention.output.bf16,
                    )?);
                }
            }
        }

        ensure!(
            reports.len() == 77,
            "expected 77 characterized GEMM sites, got {}",
            reports.len()
        );
        Ok(Fp8GemmErrorReport::new(reports))
    }

    fn forward_logits_instrumented(
        &self,
        runtime: &CudaRuntime,
        cache: &mut ModelCache,
        token_ids: &[u32],
        mut profile: Option<&mut ModelProfileRecorder>,
        mut calibration: Option<&mut CalibrationCollector>,
        mut capture: Option<&mut HiddenCapture>,
    ) -> Result<Tensor<bf16>> {
        ensure!(
            !token_ids.is_empty(),
            "model forward requires at least one token"
        );
        let next_sequence_length = cache
            .sequence_length
            .checked_add(token_ids.len())
            .context("model sequence length overflow")?;
        ensure!(
            next_sequence_length <= cache.capacity,
            "request needs {} cache slots but capacity is {}",
            next_sequence_length,
            cache.capacity
        );

        let num_tokens = token_ids.len();
        let start = cache.sequence_length;
        let contiguous_prefill = start == 0 && num_tokens > 1;
        let use_fp8_decode = self.decode_fp8_enabled && start > 0 && num_tokens == 1;
        let fallback_metadata;
        let mut scratch = if self.metadata_scratch_enabled && num_tokens <= 16 {
            cache.metadata_scratch.take()
        } else {
            None
        };

        let (tokens, positions, slots) = if let Some(ref mut s) = scratch {
            s.positions_host.clear();
            s.slots_host.clear();
            for position in start..next_sequence_length {
                s.positions_host
                    .push(u32::try_from(position).context("position exceeds u32")?);
                s.slots_host
                    .push(i64::try_from(position).context("slot exceeds i64")?);
            }
            s.tokens.set_logical_shape(Shape::new([num_tokens]))?;
            s.positions.set_logical_shape(Shape::new([num_tokens]))?;
            s.slots.set_logical_shape(Shape::new([num_tokens]))?;
            runtime.upload_prefix(token_ids, &mut s.tokens)?;
            runtime.upload_prefix(&s.positions_host, &mut s.positions)?;
            runtime.upload_prefix(&s.slots_host, &mut s.slots)?;
            (&s.tokens, &s.positions, &s.slots)
        } else {
            let positions_host: Vec<u32> = (start..next_sequence_length)
                .map(|position| u32::try_from(position).context("position exceeds u32"))
                .collect::<Result<_>>()?;
            let slots_host: Vec<i64> = (start..next_sequence_length)
                .map(|slot| i64::try_from(slot).context("slot exceeds i64"))
                .collect::<Result<_>>()?;
            let t = runtime.upload(token_ids, Shape::new([num_tokens]))?;
            let p = runtime.upload(&positions_host, Shape::new([num_tokens]))?;
            let sl = runtime.upload(&slots_host, Shape::new([num_tokens]))?;
            fallback_metadata = (t, p, sl);
            (
                &fallback_metadata.0,
                &fallback_metadata.1,
                &fallback_metadata.2,
            )
        };

        let mut hidden = ops::embedding_bf16(runtime, tokens, &self.weights.embedding)?;
        let mut normalized = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::ResidualNorm,
            || {
                ops::rms_norm_bf16(
                    runtime,
                    &hidden,
                    &self.weights.layers[0].operator_norm,
                    self.config.norm_eps,
                )
            },
        )?;

        let mut final_normalized_fp8 = None;

        for layer in 0..self.config.num_hidden_layers {
            let weights = &self.weights.layers[layer];

            if let Some(calibration) = calibration.as_deref_mut() {
                let name = match &weights.operator {
                    OperatorWeights::Attention(_) => {
                        format!("layers.{layer}.attention.qkv.input")
                    }
                    OperatorWeights::Conv(_) => format!("layers.{layer}.conv.input.input"),
                };
                calibration.observe(
                    runtime,
                    name,
                    CalibrationTensorKind::Activation,
                    &normalized,
                )?;
            }

            let coarse = profile
                .as_deref()
                .is_some_and(|profile| profile.mode() == DecodeProfileMode::Coarse);
            let operator_output = match (&weights.operator, &mut cache.layers[layer]) {
                (OperatorWeights::Attention(operator), LayerCache::Attention(kv_cache)) => {
                    let step = AttentionStep {
                        cache: kv_cache,
                        slots,
                        positions,
                        contiguous_prefill,
                        context_tokens: next_sequence_length,
                    };
                    if coarse {
                        profiled(
                            runtime,
                            profile.as_deref_mut(),
                            ProfileRegion::Attention,
                            || {
                                self.attention(
                                    runtime,
                                    operator,
                                    &normalized,
                                    step,
                                    LayerExecution {
                                        profile: None,
                                        calibration: calibration.as_deref_mut(),
                                        layer,
                                        use_fp8: use_fp8_decode,
                                    },
                                )
                            },
                        )?
                    } else {
                        self.attention(
                            runtime,
                            operator,
                            &normalized,
                            step,
                            LayerExecution {
                                profile: profile.as_deref_mut(),
                                calibration: calibration.as_deref_mut(),
                                layer,
                                use_fp8: use_fp8_decode,
                            },
                        )?
                    }
                }
                (OperatorWeights::Conv(operator), LayerCache::Conv(state)) => {
                    if coarse {
                        profiled(runtime, profile.as_deref_mut(), ProfileRegion::Conv, || {
                            self.short_conv(
                                runtime,
                                operator,
                                &normalized,
                                state,
                                LayerExecution {
                                    profile: None,
                                    calibration: calibration.as_deref_mut(),
                                    layer,
                                    use_fp8: use_fp8_decode,
                                },
                            )
                        })?
                    } else {
                        self.short_conv(
                            runtime,
                            operator,
                            &normalized,
                            state,
                            LayerExecution {
                                profile: profile.as_deref_mut(),
                                calibration: calibration.as_deref_mut(),
                                layer,
                                use_fp8: use_fp8_decode,
                            },
                        )?
                    }
                }
                _ => anyhow::bail!("model/cache layer type mismatch at layer {layer}"),
            };

            let use_fused_rms_fp8_ffn = self.fused_rms_fp8_enabled
                && use_fp8_decode
                && weights.feed_forward.gate_up.fp8.is_some()
                && calibration.is_none()
                && capture.is_none();

            let (post_operator, ffn_input_bf16, ffn_input_fp8) = if use_fused_rms_fp8_ffn {
                let gate_up_fp8 = weights.feed_forward.gate_up.fp8.as_ref().unwrap();
                let mut post_operator = runtime.alloc_bf16(hidden.shape().clone())?;
                let mut ffn_input_fp8 = runtime.alloc_fp8(hidden.shape().clone())?;
                profiled(
                    runtime,
                    profile.as_deref_mut(),
                    ProfileRegion::ResidualNorm,
                    || {
                        ops::residual_rms_norm_bf16_to_e4m3_into(
                            runtime,
                            ops::FusedResidualRmsNormFp8Args {
                                residual: &hidden,
                                update: &operator_output,
                                weight: &weights.ffn_norm,
                                eps: self.config.norm_eps,
                                quant_scale: gate_up_fp8.activation_scale.quantize_multiplier,
                                residual_out: &mut post_operator,
                                normalized_fp8_out: &mut ffn_input_fp8,
                            },
                        )
                    },
                )?;
                (post_operator, None, Some(ffn_input_fp8))
            } else {
                let (post_operator, ffn_input) = profiled(
                    runtime,
                    profile.as_deref_mut(),
                    ProfileRegion::ResidualNorm,
                    || {
                        ops::residual_rms_norm_bf16(
                            runtime,
                            &hidden,
                            &operator_output,
                            &weights.ffn_norm,
                            self.config.norm_eps,
                        )
                    },
                )?;
                (post_operator, Some(ffn_input), None)
            };

            if let Some(capture) = capture.as_deref_mut() {
                capture.observe_last_row(
                    runtime,
                    format!("layers.{layer}.post_mixer_residual"),
                    &post_operator,
                )?;
            }
            let ffn_output = if coarse {
                profiled(runtime, profile.as_deref_mut(), ProfileRegion::Mlp, || {
                    self.feed_forward(
                        runtime,
                        weights,
                        ffn_input_bf16.as_ref(),
                        ffn_input_fp8.as_ref(),
                        LayerExecution {
                            profile: None,
                            calibration: calibration.as_deref_mut(),
                            layer,
                            use_fp8: use_fp8_decode,
                        },
                    )
                })?
            } else {
                self.feed_forward(
                    runtime,
                    weights,
                    ffn_input_bf16.as_ref(),
                    ffn_input_fp8.as_ref(),
                    LayerExecution {
                        profile: profile.as_deref_mut(),
                        calibration: calibration.as_deref_mut(),
                        layer,
                        use_fp8: use_fp8_decode,
                    },
                )?
            };
            let is_last_layer = layer + 1 == self.config.num_hidden_layers;
            let next_norm = if !is_last_layer {
                &self.weights.layers[layer + 1].operator_norm
            } else {
                &self.weights.final_norm
            };

            let use_fused_rms_fp8_final = is_last_layer
                && self.fused_rms_fp8_enabled
                && use_fp8_decode
                && self.weights.lm_head_fp8.is_some()
                && capture.is_none()
                && calibration.is_none();

            if use_fused_rms_fp8_final {
                let lm_fp8 = self.weights.lm_head_fp8.as_ref().unwrap();
                let mut next_hidden = runtime.alloc_bf16(post_operator.shape().clone())?;
                let mut final_fp8 = runtime.alloc_fp8(post_operator.shape().clone())?;
                profiled(
                    runtime,
                    profile.as_deref_mut(),
                    ProfileRegion::ResidualNorm,
                    || {
                        ops::residual_rms_norm_bf16_to_e4m3_into(
                            runtime,
                            ops::FusedResidualRmsNormFp8Args {
                                residual: &post_operator,
                                update: &ffn_output,
                                weight: next_norm,
                                eps: self.config.norm_eps,
                                quant_scale: lm_fp8.activation_scale.quantize_multiplier,
                                residual_out: &mut next_hidden,
                                normalized_fp8_out: &mut final_fp8,
                            },
                        )
                    },
                )?;
                hidden = next_hidden;
                final_normalized_fp8 = Some(final_fp8);
            } else {
                (hidden, normalized) = profiled(
                    runtime,
                    profile.as_deref_mut(),
                    ProfileRegion::ResidualNorm,
                    || {
                        ops::residual_rms_norm_bf16(
                            runtime,
                            &post_operator,
                            &ffn_output,
                            next_norm,
                            self.config.norm_eps,
                        )
                    },
                )?;
            }
            if let Some(capture) = capture.as_deref_mut() {
                capture.observe_last_row(
                    runtime,
                    format!("layers.{layer}.post_ffn_residual"),
                    &hidden,
                )?;
            }
        }

        if let Some(capture) = capture {
            capture.observe_last_row(runtime, "final_rms_norm", &normalized)?;
        }

        if let Some(calibration) = calibration {
            calibration.observe_last_row(runtime, "lm_head.input", &normalized)?;
        }
        let logits = profiled(runtime, profile, ProfileRegion::LmHead, || {
            match (
                use_fp8_decode,
                self.weights.lm_head_fp8.as_ref(),
                final_normalized_fp8.as_ref(),
            ) {
                (true, Some(fp8), Some(final_fp8)) => ops::linear_fp8_e4m3_from_fp8(
                    runtime,
                    final_fp8,
                    &fp8.data,
                    fp8.activation_scale,
                    fp8.weight_scale,
                ),
                (true, Some(fp8), None) => ops::linear_last_row_fp8_e4m3(
                    runtime,
                    &normalized,
                    &fp8.data,
                    fp8.activation_scale,
                    fp8.weight_scale,
                ),
                _ => ops::linear_last_row_bf16(runtime, &normalized, &self.weights.embedding),
            }
        })?;
        cache.sequence_length = next_sequence_length;
        if let Some(s) = scratch {
            cache.metadata_scratch = Some(s);
        }
        Ok(logits)
    }

    fn short_conv(
        &self,
        runtime: &CudaRuntime,
        weights: &ConvWeights,
        normalized: &Tensor<bf16>,
        state: &mut Tensor<bf16>,
        execution: LayerExecution<'_>,
    ) -> Result<Tensor<bf16>> {
        let LayerExecution {
            mut profile,
            calibration,
            layer,
            use_fp8,
        } = execution;
        let projected = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::ConvInProj,
            || linear_dispatch(runtime, normalized, &weights.input, use_fp8),
        )?;
        let mixed = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::ConvKernel,
            || ops::short_conv_lfm2_bf16(runtime, &projected, &weights.convolution, state),
        )?;
        if let Some(calibration) = calibration {
            calibration.observe(
                runtime,
                format!("layers.{layer}.conv.output.input"),
                CalibrationTensorKind::Activation,
                &mixed,
            )?;
        }
        profiled(runtime, profile, ProfileRegion::ConvOutProj, || {
            linear_dispatch(runtime, &mixed, &weights.output, use_fp8)
        })
    }

    fn short_conv_batch(
        &self,
        runtime: &CudaRuntime,
        weights: &ConvWeights,
        normalized: &Tensor<bf16>,
        states: &mut Tensor<bf16>,
        metadata: &GpuBatch,
        use_fp8: bool,
    ) -> Result<Tensor<bf16>> {
        let projected = linear_dispatch(runtime, normalized, &weights.input, use_fp8)?;
        let mixed = ops::short_conv_segmented_lfm2_bf16(
            runtime,
            &projected,
            &weights.convolution,
            states,
            metadata.segment_offsets(),
            metadata.segment_slots(),
        )?;
        linear_dispatch(runtime, &mixed, &weights.output, use_fp8)
    }

    fn feed_forward(
        &self,
        runtime: &CudaRuntime,
        weights: &LayerWeights,
        input_bf16: Option<&Tensor<bf16>>,
        input_fp8: Option<&Tensor<u8>>,
        execution: LayerExecution<'_>,
    ) -> Result<Tensor<bf16>> {
        let LayerExecution {
            mut profile,
            mut calibration,
            layer,
            use_fp8,
        } = execution;
        if let (Some(calibration), Some(input)) = (calibration.as_deref_mut(), input_bf16) {
            calibration.observe(
                runtime,
                format!("layers.{layer}.mlp.gate_up.input"),
                CalibrationTensorKind::Activation,
                input,
            )?;
        }
        let gate_up = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::MlpGateUpGemm,
            || {
                linear_dispatch_input(
                    runtime,
                    input_bf16,
                    input_fp8,
                    &weights.feed_forward.gate_up,
                    use_fp8,
                )
            },
        )?;

        let ffn_down_weight = &weights.feed_forward.down;
        let use_fused_swiglu_fp8 = self.fused_swiglu_fp8_enabled
            && use_fp8
            && ffn_down_weight.fp8.is_some()
            && calibration.is_none();

        if use_fused_swiglu_fp8 {
            let fp8 = ffn_down_weight.fp8.as_ref().unwrap();
            let activated_fp8 = profiled(
                runtime,
                profile.as_deref_mut(),
                ProfileRegion::MlpSilu,
                || {
                    ops::silu_mul_packed_bf16_to_e4m3(
                        runtime,
                        &gate_up,
                        fp8.activation_scale.quantize_multiplier,
                    )
                },
            )?;
            profiled(runtime, profile, ProfileRegion::MlpDownGemm, || {
                ops::linear_fp8_e4m3_from_fp8(
                    runtime,
                    &activated_fp8,
                    &fp8.data,
                    fp8.activation_scale,
                    fp8.weight_scale,
                )
            })
        } else {
            let activated = profiled(
                runtime,
                profile.as_deref_mut(),
                ProfileRegion::MlpSilu,
                || ops::silu_mul_packed_bf16(runtime, &gate_up),
            )?;
            if let Some(calibration) = calibration {
                calibration.observe(
                    runtime,
                    format!("layers.{layer}.mlp.down.input"),
                    CalibrationTensorKind::Activation,
                    &activated,
                )?;
            }
            profiled(runtime, profile, ProfileRegion::MlpDownGemm, || {
                linear_dispatch(runtime, &activated, ffn_down_weight, use_fp8)
            })
        }
    }

    fn attention(
        &self,
        runtime: &CudaRuntime,
        weights: &AttentionWeights,
        normalized: &Tensor<bf16>,
        step: AttentionStep<'_>,
        execution: LayerExecution<'_>,
    ) -> Result<Tensor<bf16>> {
        let AttentionStep {
            cache,
            slots,
            positions,
            contiguous_prefill,
            context_tokens,
        } = step;
        let LayerExecution {
            mut profile,
            calibration,
            layer,
            use_fp8,
        } = execution;
        let num_tokens = normalized.dims()[0];
        let (mut query, mut key, value) = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::AttnQkvProj,
            || {
                Ok((
                    linear_dispatch(runtime, normalized, &weights.query, use_fp8)?
                        .reshape(Shape::new([num_tokens, 32, 64]))?,
                    linear_dispatch(runtime, normalized, &weights.key, use_fp8)?
                        .reshape(Shape::new([num_tokens, 8, 64]))?,
                    linear_dispatch(runtime, normalized, &weights.value, use_fp8)?
                        .reshape(Shape::new([num_tokens, 8, 64]))?,
                ))
            },
        )?;

        profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::AttnPostprocess,
            || {
                if contiguous_prefill {
                    query = ops::rms_norm_bf16(
                        runtime,
                        &query,
                        &weights.query_norm,
                        self.config.norm_eps,
                    )?;
                    key =
                        ops::rms_norm_bf16(runtime, &key, &weights.key_norm, self.config.norm_eps)?;
                    ops::rope_qk_bf16_inplace(
                        runtime,
                        &mut query,
                        &mut key,
                        &self.inv_freq,
                        positions,
                    )?;
                    cache.write_lfm2(runtime, &key, &value, slots)
                } else if !cache.precision().is_fp8()
                    && ops::should_use_mok_one_kernel(cache.page_size().value(), context_tokens, 1)
                {
                    Ok(())
                } else {
                    ops::qk_norm_rope_kv_write_decode_bf16(
                        runtime,
                        ops::QkPostprocessInput {
                            query: &mut query,
                            key: &key,
                            value: &value,
                            query_norm: &weights.query_norm,
                            key_norm: &weights.key_norm,
                            inv_freq: &self.inv_freq,
                            position_ids: positions,
                            slot_mapping: slots,
                            eps: self.config.norm_eps,
                        },
                        cache,
                    )
                }
            },
        )?;
        let attended = profiled(
            runtime,
            profile.as_deref_mut(),
            ProfileRegion::AttnXqa,
            || {
                if contiguous_prefill {
                    ops::prefill_attention_lfm2_bf16(runtime, &query, &key, &value)
                } else if !cache.precision().is_fp8()
                    && ops::should_use_mok_one_kernel(cache.page_size().value(), context_tokens, 1)
                {
                    ops::fused_paged_attention_decode_lfm2_bf16(
                        runtime,
                        ops::FusedPagedAttentionInput {
                            attention: ops::FusedAttentionInput {
                                query_raw: &query,
                                key_raw: &key,
                                value_raw: &value,
                                query_norm: &weights.query_norm,
                                key_norm: &weights.key_norm,
                                inv_freq: &self.inv_freq,
                                position_ids: positions,
                                slot_mapping: slots,
                                eps: self.config.norm_eps,
                            },
                            cache,
                        },
                    )
                } else {
                    let splits = if num_tokens == 1 {
                        ops::splitk_decode_splits(1, context_tokens, cache.page_size().value())
                    } else {
                        1
                    };
                    if splits > 1 {
                        ops::paged_attention_splitk_lfm2_bf16(
                            runtime, &query, cache, positions, splits,
                        )
                    } else {
                        ops::paged_attention_fast_lfm2_bf16(runtime, &query, cache, positions)
                    }
                }
            },
        )?
        .reshape(Shape::new([num_tokens, self.config.hidden_size]))?;
        if let Some(calibration) = calibration {
            calibration.observe(
                runtime,
                format!("layers.{layer}.attention.output.input"),
                CalibrationTensorKind::Activation,
                &attended,
            )?;
        }
        profiled(runtime, profile, ProfileRegion::AttnOutProj, || {
            linear_dispatch(runtime, &attended, &weights.output, use_fp8)
        })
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
            is_contiguous_prefill,
            is_segmented_prefill,
            max_segment_tokens,
            use_fp8,
        } = args;
        let num_tokens = normalized.dims()[0];
        let mut query = linear_dispatch(runtime, &normalized, &weights.query, use_fp8)?
            .reshape(Shape::new([num_tokens, 32, 64]))?;
        let mut key = linear_dispatch(runtime, &normalized, &weights.key, use_fp8)?
            .reshape(Shape::new([num_tokens, 8, 64]))?;
        let value = linear_dispatch(runtime, &normalized, &weights.value, use_fp8)?
            .reshape(Shape::new([num_tokens, 8, 64]))?;

        let decode_only = metadata.segment_slots().numel() == num_tokens
            && metadata.segment_offsets().numel() == num_tokens + 1;
        let one_kernel_decode = decode_only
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
        } else if decode_only {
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
            if is_contiguous_prefill {
                ops::prefill_attention_lfm2_bf16(runtime, &query, &key, &value)?
            } else if is_segmented_prefill && ops::prefill_dispatch::flash_prefill_enabled() {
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
        linear_dispatch(runtime, &attended, &weights.output, use_fp8)
    }
}

mod decode_executor;
mod prefix_cache;

pub(crate) use decode_executor::DecodeExecutor;

#[cfg(test)]
mod cuda_graph_dispatch_tests;
#[cfg(test)]
mod cuda_graph_production_tests;
#[cfg(test)]
mod prefill_flash_production_tests;
#[cfg(test)]
mod ragged_flash_production_tests;

#[cfg(test)]
mod speculative_differential_tests {
    use super::*;
    use crate::cache::KvPageSize;
    use std::path::PathBuf;

    fn max_abs_diff_bf16(a: &[bf16], b: &[bf16]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn m14_speculative_layerwise_differential_trace_bf16() -> Result<()> {
        let model_dir = PathBuf::from("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(());
        }
        let runtime = CudaRuntime::new(0)?;
        let model = Lfm2Model::load(&runtime, &model_dir)?;
        let prompt: Vec<u32> = (100..132).collect();
        let verify_tokens: [u32; 4] = [200, 201, 202, 203];

        // Prefill two identical caches with the same prompt.
        let mut cache_m1 = ModelCache::new(&runtime, model.config(), 128, KvPageSize::P16)?;
        let mut cache_m4 = ModelCache::new(&runtime, model.config(), 128, KvPageSize::P16)?;
        let _ = model.forward_logits(&runtime, &mut cache_m1, &prompt)?;
        let _ = model.forward_logits(&runtime, &mut cache_m4, &prompt)?;

        // 1. Compare M=4 `forward_logits_speculative` vs 4 sequential M=1 `forward_logits` calls on BF16!
        let mut ref_rows_logits: Vec<Vec<bf16>> = Vec::with_capacity(4);
        let mut ref_conv_after_1: Vec<(usize, Vec<u16>)> = Vec::new();
        for (idx, &tok) in verify_tokens.iter().enumerate() {
            let logits = model.forward_logits(&runtime, &mut cache_m1, &[tok])?;
            ref_rows_logits.push(runtime.download(&logits)?);
            if idx == 0 {
                for (l, layer_cache) in cache_m1.layers.iter().enumerate() {
                    if let LayerCache::Conv(state) = layer_cache {
                        let bits = runtime
                            .download(state)?
                            .into_iter()
                            .map(bf16::to_bits)
                            .collect();
                        ref_conv_after_1.push((l, bits));
                    }
                }
            }
        }

        let (spec_logits_t, ckpt) =
            model.forward_logits_speculative(&runtime, &mut cache_m4, &verify_tokens)?;
        let spec_logits_all = runtime.download(&spec_logits_t)?;
        let vocab = model.config().vocab_size;

        for pos in 0..4 {
            let spec_row = &spec_logits_all[pos * vocab..(pos + 1) * vocab];
            let ref_row = &ref_rows_logits[pos];
            let diff = max_abs_diff_bf16(spec_row, ref_row);
            let mut ref_top: Vec<(usize, f32)> = ref_row
                .iter()
                .enumerate()
                .map(|(i, v)| (i, v.to_f32()))
                .collect();
            ref_top.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut spec_top: Vec<(usize, f32)> = spec_row
                .iter()
                .enumerate()
                .map(|(i, v)| (i, v.to_f32()))
                .collect();
            spec_top.sort_by(|a, b| b.1.total_cmp(&a.1));
            eprintln!(
                "M14_BF16_SPEC pos={pos} max_abs_logit_diff={diff:.6} ref_top1=({},{:.4}) spec_top1=({},{:.4}) ref_margin={:.4} agree={}",
                ref_top[0].0,
                ref_top[0].1,
                spec_top[0].0,
                spec_top[0].1,
                ref_top[0].1 - ref_top[1].1,
                ref_top[0].0 == spec_top[0].0,
            );
        }

        // 2. Test rollback_speculative conv state bit-equality after accepting 0 draft tokens (valid=1)!
        model.rollback_speculative(&runtime, &mut cache_m4, ckpt, 0)?;
        assert_eq!(cache_m4.sequence_length, prompt.len() + 1);
        for (l, ref_bits) in &ref_conv_after_1 {
            if let LayerCache::Conv(state) = &cache_m4.layers[*l] {
                let got_bits: Vec<u16> = runtime
                    .download(state)?
                    .into_iter()
                    .map(bf16::to_bits)
                    .collect();
                let bit_mismatches = got_bits
                    .iter()
                    .zip(ref_bits.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                let max_d = max_abs_diff_bf16(
                    &got_bits
                        .iter()
                        .copied()
                        .map(bf16::from_bits)
                        .collect::<Vec<_>>(),
                    &ref_bits
                        .iter()
                        .copied()
                        .map(bf16::from_bits)
                        .collect::<Vec<_>>(),
                );
                if bit_mismatches > 0 {
                    eprintln!(
                        "M14_CONV_ROLLBACK_DIFF layer={l} bit_mismatches={bit_mismatches}/{} max_abs_diff={max_d:.6}",
                        ref_bits.len()
                    );
                }
            }
        }

        // 3. Isolate Layer-0 GEMM (M=4 vs M=1) directly to prove whether cuBLASLt BF16 GEMM itself differs!
        let emb_m4 = ops::embedding_bf16(
            &runtime,
            &runtime.upload(&verify_tokens, Shape::new([4]))?,
            &model.weights.embedding,
        )?;
        let norm_m4 = ops::rms_norm_bf16(
            &runtime,
            &emb_m4,
            &model.weights.layers[0].operator_norm,
            model.config().norm_eps,
        )?;
        let emb_m1 = ops::embedding_bf16(
            &runtime,
            &runtime.upload(&[verify_tokens[0]], Shape::new([1]))?,
            &model.weights.embedding,
        )?;
        let norm_m1 = ops::rms_norm_bf16(
            &runtime,
            &emb_m1,
            &model.weights.layers[0].operator_norm,
            model.config().norm_eps,
        )?;
        let norm_m4_host = runtime.download(&norm_m4)?;
        let norm_m1_host = runtime.download(&norm_m1)?;
        let h = model.config().hidden_size;
        let rms_diff = max_abs_diff_bf16(&norm_m4_host[..h], &norm_m1_host);

        let OperatorWeights::Conv(conv0) = &model.weights.layers[0].operator else {
            anyhow::bail!("expected layer 0 to be conv");
        };
        let proj_m4 = ops::linear_bf16(&runtime, &norm_m4, &conv0.input.bf16)?;
        let proj_m1 = ops::linear_bf16(&runtime, &norm_m1, &conv0.input.bf16)?;
        let proj_m4_host = runtime.download(&proj_m4)?;
        let proj_m1_host = runtime.download(&proj_m1)?;
        let out_dim = conv0.input.bf16.dims()[0];
        let gemm_diff = max_abs_diff_bf16(&proj_m4_host[..out_dim], &proj_m1_host);
        let gemm_bit_diff = proj_m4_host[..out_dim]
            .iter()
            .zip(proj_m1_host.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "M14_LAYER0_ISOLATION rms_diff={rms_diff:.6} linear_bf16_m4_vs_m1_max_diff={gemm_diff:.6} bit_mismatches={gemm_bit_diff}/{out_dim}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "real-checkpoint M20 FP8 KV held-out numerical and long-context retrieval gate"]
    fn m20_fp8_kv_heldout_numerical_and_long_context_retrieval_gate() -> Result<()> {
        let model_dir = Path::new("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(());
        }
        let runtime = CudaRuntime::new(0)?;
        let model = Lfm2Model::load(&runtime, model_dir)?;
        let tokenizer = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?;

        let heldout_texts = [
            "In distributed systems, consensus protocols like Raft separate leader election from log replication so fault tolerance remains analyzable under network partitions and crash-recovery failures.",
            "fn binary_search(nums: &[i32], target: i32) -> Option<usize> { let (mut lo, mut hi) = (0, nums.len()); while lo < hi { let mid = lo + (hi - lo) / 2; if nums[mid] < target { lo = mid + 1; } else { hi = mid; } } (lo < nums.len() && nums[lo] == target).then_some(lo) }",
            "By Noether's theorem, every differentiable symmetry of the action of a physical system has a corresponding conservation law: time translation invariance implies energy conservation, and spatial translation invariance implies momentum conservation.",
            "Hà Nội là thủ đô của Việt Nam, nổi tiếng với Hồ Hoàn Kiếm, Văn Miếu - Quốc Tử Giám và ẩm thực truyền thống phong phú qua nhiều thế kỷ lịch sử.",
            "{\"service\":\"inference-engine\",\"metrics\":{\"ttft_ms\":17.4,\"tpot_ms\":5.8,\"kv_precision\":\"fp8_e4m3\",\"evicted_pages\":1764,\"status\":\"healthy\"}}",
        ];

        fn log_softmax_and_topk(logits: &[bf16]) -> (Vec<f64>, usize, [usize; 5], bool) {
            let mut max_v = f64::NEG_INFINITY;
            let mut any_nonfinite = false;
            for &x in logits {
                let f = f64::from(x.to_f32());
                if !f.is_finite() {
                    any_nonfinite = true;
                } else if f > max_v {
                    max_v = f;
                }
            }
            let mut sum_exp = 0.0f64;
            for &x in logits {
                sum_exp += (f64::from(x.to_f32()) - max_v).exp();
            }
            let log_z = max_v + sum_exp.ln();
            let mut log_probs = Vec::with_capacity(logits.len());
            let mut top5: [(usize, f64); 5] = [(0, f64::NEG_INFINITY); 5];
            for (idx, &x) in logits.iter().enumerate() {
                let lp = f64::from(x.to_f32()) - log_z;
                log_probs.push(lp);
                if lp > top5[4].1 {
                    top5[4] = (idx, lp);
                    for j in (0..4).rev() {
                        if top5[j + 1].1 > top5[j].1 {
                            top5.swap(j, j + 1);
                        }
                    }
                }
            }
            (
                log_probs,
                top5[0].0,
                [top5[0].0, top5[1].0, top5[2].0, top5[3].0, top5[4].0],
                any_nonfinite,
            )
        }

        let mut total_eval_tokens = 0usize;
        let mut nll_bf16 = 0.0f64;
        let mut nll_fp8 = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut kl_max = 0.0f64;
        let mut top1_matches = 0usize;
        let mut top5_matches = 0usize;
        let mut non_finite_count = 0usize;

        for text in &heldout_texts {
            let enc = tokenizer
                .encode(*text, true)
                .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?;
            let ids = enc.get_ids();
            ensure!(ids.len() >= 16, "held-out sequence too short");
            // Prefill prefix of half the sequence, then step token-by-token through the rest
            // so EVERY evaluated token actively reads from cached BF16 vs FP8 E4M3 KV pages!
            let split = (ids.len() / 2).max(8);
            let mut cache_bf16 = model.new_cache_with_precision(
                &runtime,
                ids.len() + 8,
                KvPageSize::P16,
                KvPrecision::Bf16,
            )?;
            let mut cache_fp8 = model.new_cache_with_precision(
                &runtime,
                ids.len() + 8,
                KvPageSize::P16,
                KvPrecision::Fp8E4M3,
            )?;

            let mut logits_bf16 = model.forward_logits(&runtime, &mut cache_bf16, &ids[..split])?;
            let mut logits_fp8 = model.forward_logits(&runtime, &mut cache_fp8, &ids[..split])?;

            for pos in split..ids.len() {
                let target = ids[pos] as usize;
                let lb = runtime.download(&logits_bf16)?;
                let lf = runtime.download(&logits_fp8)?;
                let (lp_b, top1_b, top5_b, nf_b) = log_softmax_and_topk(&lb);
                let (lp_f, top1_f, top5_f, nf_f) = log_softmax_and_topk(&lf);
                if nf_b || nf_f {
                    non_finite_count += 1;
                }
                nll_bf16 += -lp_b[target];
                nll_fp8 += -lp_f[target];
                let kl: f64 = lp_b
                    .iter()
                    .zip(&lp_f)
                    .map(|(&pb, &pf)| pb.exp() * (pb - pf))
                    .sum();
                kl_sum += kl;
                kl_max = kl_max.max(kl);
                if top1_b == top1_f {
                    top1_matches += 1;
                }
                if top5_b.contains(&top1_f) || top5_f.contains(&top1_b) {
                    top5_matches += 1;
                }
                total_eval_tokens += 1;

                if pos + 1 < ids.len() {
                    logits_bf16 = model.forward_logits(&runtime, &mut cache_bf16, &[ids[pos]])?;
                    logits_fp8 = model.forward_logits(&runtime, &mut cache_fp8, &[ids[pos]])?;
                }
            }
        }

        let mean_nll_bf16 = nll_bf16 / total_eval_tokens as f64;
        let mean_nll_fp8 = nll_fp8 / total_eval_tokens as f64;
        let nll_delta = mean_nll_fp8 - mean_nll_bf16;
        let ppl_bf16 = mean_nll_bf16.exp();
        let ppl_fp8 = mean_nll_fp8.exp();
        let ppl_delta_pct = 100.0 * (ppl_fp8 - ppl_bf16) / ppl_bf16;
        let mean_kl = kl_sum / total_eval_tokens as f64;
        let top1_pct = 100.0 * top1_matches as f64 / total_eval_tokens as f64;
        let top5_pct = 100.0 * top5_matches as f64 / total_eval_tokens as f64;

        eprintln!(
            "M20_HELDOUT_QUALITY tokens={total_eval_tokens} non_finite={non_finite_count} nll_bf16={mean_nll_bf16:.5} nll_fp8={mean_nll_fp8:.5} nll_delta={nll_delta:+.5} ppl_bf16={ppl_bf16:.4} ppl_fp8={ppl_fp8:.4} ppl_delta={ppl_delta_pct:+.3}% kl_mean={mean_kl:.6} kl_max={kl_max:.6} top1={top1_pct:.2}% top5={top5_pct:.2}%"
        );

        // Long-context (~4,096 tok) needle-in-a-haystack retrieval check (BF16 vs FP8 KV)
        let filler = "The regional climate archive records seasonal rainfall, barometric pressure, and coastal wind patterns across twenty observation stations every quarter. ";
        let needle = "CRITICAL PASSCODE: The vault authorization code is ZEBRA-7491-OMEGA. ";
        let mut long_prompt = String::new();
        for i in 0..165 {
            if i == 60 {
                long_prompt.push_str(needle);
            }
            long_prompt.push_str(filler);
        }
        long_prompt.push_str(
            "\nQuestion: What is the exact vault authorization code mentioned above? Answer with ONLY the code: ",
        );
        let long_ids = tokenizer
            .encode(long_prompt.as_str(), true)
            .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?
            .get_ids()
            .to_vec();

        let run_greedy = |precision: KvPrecision| -> Result<String> {
            let mut cache = model.new_cache_with_precision(
                &runtime,
                long_ids.len() + 24,
                KvPageSize::P16,
                precision,
            )?;
            let mut logits = model.forward_logits(&runtime, &mut cache, &long_ids)?;
            let mut out_ids = Vec::new();
            for _ in 0..16 {
                let host = runtime.download(&logits)?;
                let next = host
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                out_ids.push(next);
                if next == model.config().eos_token_id {
                    break;
                }
                logits = model.forward_logits(&runtime, &mut cache, &[next])?;
            }
            tokenizer
                .decode(&out_ids, true)
                .map_err(|e| anyhow::anyhow!("decode failed: {e}"))
        };

        let bf16_ans = run_greedy(KvPrecision::Bf16)?;
        let fp8_ans = run_greedy(KvPrecision::Fp8E4M3)?;
        eprintln!(
            "M20_LONG_CTX_RETRIEVAL prompt_tokens={} bf16_ans={bf16_ans:?} fp8_ans={fp8_ans:?} contains_needle_bf16={} contains_needle_fp8={}",
            long_ids.len(),
            bf16_ans.contains("ZEBRA-7491-OMEGA"),
            fp8_ans.contains("ZEBRA-7491-OMEGA")
        );

        // Verify CUDA Graph replay exact parity on BatchModelCache with KvPrecision::Fp8E4M3
        let mut graph_cache = model.new_batch_cache_with_precision(
            &runtime,
            2,
            128,
            32,
            KvPageSize::P16,
            KvPrecision::Fp8E4M3,
        )?;
        graph_cache.reserve(0, 64)?;
        let init_tokens = &long_ids[..40];
        let positions: Vec<u32> = (0..init_tokens.len() as u32).collect();
        let slots = vec![0u32; init_tokens.len()];
        let _ = model.forward_ragged_batch(
            &runtime,
            &mut graph_cache,
            RaggedBatchInput {
                token_ids: init_tokens,
                positions: &positions,
                request_slots: &slots,
                segment_offsets: &[0, init_tokens.len() as u32],
                segment_slots: &[0],
                output_rows: &[(init_tokens.len() - 1) as u32],
            },
        )?;
        let mut exec_graph = model.new_decode_executor(&runtime, 2)?;
        let mut exec_eager = model.new_decode_executor(&runtime, 2)?;
        exec_eager.set_cuda_graphs_enabled_for_test(false);
        let step_in = RaggedBatchInput {
            token_ids: &[long_ids[40]],
            positions: &[40],
            request_slots: &[0],
            segment_offsets: &[0, 1],
            segment_slots: &[0],
            output_rows: &[0],
        };
        let g_tok = runtime.download(
            model
                .try_forward_ragged_decode(&runtime, &mut graph_cache, &mut exec_graph, &step_in)?
                .context("FP8 KV decode executor should handle B=1 decode")?,
        )?[0];
        // Second cache copy for eager comparison
        let mut eager_cache = model.new_batch_cache_with_precision(
            &runtime,
            2,
            128,
            32,
            KvPageSize::P16,
            KvPrecision::Fp8E4M3,
        )?;
        eager_cache.reserve(0, 64)?;
        let _ = model.forward_ragged_batch(
            &runtime,
            &mut eager_cache,
            RaggedBatchInput {
                token_ids: init_tokens,
                positions: &positions,
                request_slots: &slots,
                segment_offsets: &[0, init_tokens.len() as u32],
                segment_slots: &[0],
                output_rows: &[(init_tokens.len() - 1) as u32],
            },
        )?;
        let e_tok = runtime.download(
            model
                .try_forward_ragged_decode(&runtime, &mut eager_cache, &mut exec_eager, &step_in)?
                .context("FP8 KV eager decode executor should handle B=1 decode")?,
        )?[0];
        assert_eq!(
            g_tok, e_tok,
            "FP8 KV CUDA Graph replay token mismatch vs eager"
        );
        eprintln!("M20_FP8_KV_CUDA_GRAPH_PARITY PASS (token={g_tok})");

        assert_eq!(non_finite_count, 0, "FP8 KV produced non-finite logits");
        Ok(())
    }

    #[test]
    #[ignore = "real-checkpoint M28 expanded independent FP8 KV quality, multi-depth retrieval, multilingual & autoregressive gate"]
    fn m28_fp8_kv_expanded_quality_and_retrieval_gate() -> Result<()> {
        let model_dir = Path::new("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(());
        }
        let runtime = CudaRuntime::new(0)?;
        let model = Lfm2Model::load(&runtime, model_dir)?;
        let tokenizer = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?;

        // Independent 10-domain held-out corpus (completely disjoint from M20 5-domain set),
        // sized to evaluate >= 600 autoregressive decode tokens reading from FP8 vs BF16 KV cache.
        let heldout_corpus = [
            (
                "systems_en",
                "Modern operating systems isolate virtual address spaces using multi-level page tables backed by translation lookaside buffers. When a page fault occurs on a copy-on-write mapping, the kernel allocates a fresh physical frame, copies the contents atomically, updates the page table entry with write permission, and invalidates stale TLB entries across sibling cores via inter-processor interrupts.",
            ),
            (
                "rust_cuda",
                "pub fn plan_chunked_prefill(budget_ms: f64, queued_tokens: usize, chunk_limit: usize) -> Vec<usize> { let mut out = Vec::new(); let mut rem = queued_tokens; while rem > 0 && budget_ms > 0.0 { let step = rem.min(chunk_limit.max(1)); out.push(step); rem -= step; } out }",
            ),
            (
                "python_num",
                "def online_softmax_merge(m_a, l_a, acc_a, m_b, l_b, acc_b): m_new = max(m_a, m_b); w_a = math.exp(m_a - m_new) * l_a; w_b = math.exp(m_b - m_new) * l_b; l_new = w_a + w_b; return m_new, l_new, [(w_a * x + w_b * y) / max(l_new, 1e-12) for x, y in zip(acc_a, acc_b)]",
            ),
            (
                "json_telemetry",
                "{\"cluster\":\"edge-sm120\",\"node_id\":7,\"scheduler\":{\"ttft_slo_ms\":400.0,\"tpot_slo_ms\":50.0,\"active_slots\":12,\"kv_pages\":{\"allocated\":1840,\"total\":25463,\"precision\":\"fp8_e4m3\"}},\"regimes\":[{\"name\":\"short_interactive\",\"scale\":0.968,\"mae_ms\":0.41},{\"name\":\"long_low_batch\",\"scale\":0.840,\"mae_ms\":0.50}]}",
            ),
            (
                "math_stats",
                "Consider an order-balanced ABBA paired experiment comparing latency vectors X and Y across N independent workloads. The paired difference D_i = Y_i - X_i eliminates linear thermal drift and slow clock-frequency trends, reducing variance whenever Cov(X, Y) > 0. Under approximate normality, the 95% confidence interval is mean(D) +/- t_{0.975, N-1} * s_D / sqrt(N).",
            ),
            (
                "vietnamese",
                "Thành phố Đà Nẵng nằm ở miền Trung Việt Nam, được biết đến với cầu Rồng bắc qua sông Hàn, bán đảo Sơn Trà xanh mát và bãi biển Mỹ Khê trải dài. Nhờ vị trí địa lý thuận lợi nối liền cố đô Huế và phố cổ Hội An, Đà Nẵng trở thành trung tâm kinh tế và du lịch năng động của khu vực.",
            ),
            (
                "japanese",
                "大規模言語モデルの推論エンジンでは、長文コンテキストにおけるKVキャッシュのメモリ帯域幅が主要なボトルネックになります。ページ化KVキャッシュとFP8量子化を組み合わせることで、精度低下を最小限に抑えながら同時実行可能なシーケンス数を大幅に増やすことができます。",
            ),
            (
                "french",
                "Dans un moteur d'inférence conçu pour les processeurs graphiques grand public, la gestion explicite de la mémoire vidéo évite les allocations dynamiques coûteuses pendant le décodage. La mise en cache des préfixes par arbre radix permet de réutiliser les états d'attention et de convolution entre plusieurs tours de conversation.",
            ),
            (
                "german",
                "Bei hybriden Sprachmodellen wechseln sich kurze Faltungsschichten mit globalen Aufmerksamkeitsköpfen ab, wodurch der Speicherbedarf für lange Sequenzen deutlich sinkt. Eine saubere Trennung zwischen Vorfüllung und schrittweiser Dekodierung ermöglicht sowohl niedrige Latenz als auch hohen Gesamtdurchsatz.",
            ),
            (
                "spanish",
                "La ingeniería de rendimiento empírica exige medir primero el techo de ancho de banda real de la memoria antes de diseñar nuevos núcleos de cómputo. Cuando una operación ya alcanza más del noventa por ciento del límite del hardware, las optimizaciones deben enfocarse en reducir el volumen de datos transferidos o eliminar pausas de sincronización.",
            ),
        ];

        fn log_softmax_and_topk(logits: &[bf16]) -> (Vec<f64>, usize, [usize; 5], bool) {
            let mut max_v = f64::NEG_INFINITY;
            let mut any_nonfinite = false;
            for &x in logits {
                let f = f64::from(x.to_f32());
                if !f.is_finite() {
                    any_nonfinite = true;
                } else if f > max_v {
                    max_v = f;
                }
            }
            let mut sum_exp = 0.0f64;
            for &x in logits {
                sum_exp += (f64::from(x.to_f32()) - max_v).exp();
            }
            let log_z = max_v + sum_exp.ln();
            let mut log_probs = Vec::with_capacity(logits.len());
            let mut top5: [(usize, f64); 5] = [(0, f64::NEG_INFINITY); 5];
            for (idx, &x) in logits.iter().enumerate() {
                let lp = f64::from(x.to_f32()) - log_z;
                log_probs.push(lp);
                if lp > top5[4].1 {
                    top5[4] = (idx, lp);
                    for j in (0..4).rev() {
                        if top5[j + 1].1 > top5[j].1 {
                            top5.swap(j, j + 1);
                        }
                    }
                }
            }
            (
                log_probs,
                top5[0].0,
                [top5[0].0, top5[1].0, top5[2].0, top5[3].0, top5[4].0],
                any_nonfinite,
            )
        }

        let mut total_eval_tokens = 0usize;
        let mut nll_bf16 = 0.0f64;
        let mut nll_fp8 = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut kl_max = 0.0f64;
        let mut top1_matches = 0usize;
        let mut top5_matches = 0usize;
        let mut non_finite_count = 0usize;

        for (domain, text) in &heldout_corpus {
            let enc = tokenizer
                .encode(*text, true)
                .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?;
            let ids = enc.get_ids();
            ensure!(ids.len() >= 24, "domain {domain} sequence too short");
            let split = (ids.len() / 3).max(8);
            let mut cache_bf16 = model.new_cache_with_precision(
                &runtime,
                ids.len() + 8,
                KvPageSize::P16,
                KvPrecision::Bf16,
            )?;
            let mut cache_fp8 = model.new_cache_with_precision(
                &runtime,
                ids.len() + 8,
                KvPageSize::P16,
                KvPrecision::Fp8E4M3,
            )?;
            let mut logits_bf16 = model.forward_logits(&runtime, &mut cache_bf16, &ids[..split])?;
            let mut logits_fp8 = model.forward_logits(&runtime, &mut cache_fp8, &ids[..split])?;
            let (mut d_tok, mut d_nll_b, mut d_nll_f, mut d_t1) = (0usize, 0.0f64, 0.0f64, 0usize);
            for pos in split..ids.len() {
                let target = ids[pos] as usize;
                let lb = runtime.download(&logits_bf16)?;
                let lf = runtime.download(&logits_fp8)?;
                let (lp_b, top1_b, top5_b, nf_b) = log_softmax_and_topk(&lb);
                let (lp_f, top1_f, top5_f, nf_f) = log_softmax_and_topk(&lf);
                if nf_b || nf_f {
                    non_finite_count += 1;
                }
                d_nll_b += -lp_b[target];
                d_nll_f += -lp_f[target];
                nll_bf16 += -lp_b[target];
                nll_fp8 += -lp_f[target];
                let kl: f64 = lp_b
                    .iter()
                    .zip(&lp_f)
                    .map(|(&pb, &pf)| pb.exp() * (pb - pf))
                    .sum();
                kl_sum += kl;
                kl_max = kl_max.max(kl);
                if top1_b == top1_f {
                    top1_matches += 1;
                    d_t1 += 1;
                }
                if top5_b.contains(&top1_f) || top5_f.contains(&top1_b) {
                    top5_matches += 1;
                }
                total_eval_tokens += 1;
                d_tok += 1;
                if pos + 1 < ids.len() {
                    logits_bf16 = model.forward_logits(&runtime, &mut cache_bf16, &[ids[pos]])?;
                    logits_fp8 = model.forward_logits(&runtime, &mut cache_fp8, &[ids[pos]])?;
                }
            }
            eprintln!(
                "M28_DOMAIN {domain:16} tok={d_tok:3} nll_delta={:+.5} top1={:.1}%",
                (d_nll_f - d_nll_b) / d_tok as f64,
                100.0 * d_t1 as f64 / d_tok as f64
            );
        }

        let mean_nll_bf16 = nll_bf16 / total_eval_tokens as f64;
        let mean_nll_fp8 = nll_fp8 / total_eval_tokens as f64;
        let nll_delta = mean_nll_fp8 - mean_nll_bf16;
        let ppl_bf16 = mean_nll_bf16.exp();
        let ppl_fp8 = mean_nll_fp8.exp();
        let ppl_delta_pct = 100.0 * (ppl_fp8 - ppl_bf16) / ppl_bf16;
        let mean_kl = kl_sum / total_eval_tokens as f64;
        let top1_pct = 100.0 * top1_matches as f64 / total_eval_tokens as f64;
        let top5_pct = 100.0 * top5_matches as f64 / total_eval_tokens as f64;
        eprintln!(
            "M28_EXPANDED_QUALITY tokens={total_eval_tokens} non_finite={non_finite_count} nll_bf16={mean_nll_bf16:.5} nll_fp8={mean_nll_fp8:.5} nll_delta={nll_delta:+.5} ppl_bf16={ppl_bf16:.4} ppl_fp8={ppl_fp8:.4} ppl_delta={ppl_delta_pct:+.3}% kl_mean={mean_kl:.6} kl_max={kl_max:.6} top1={top1_pct:.2}% top5={top5_pct:.2}%"
        );

        // Multi-length (2K, 4K, 8K) x Multi-depth (10%, 50%, 90%) needle retrieval matrix
        let filler = "The maritime meteorological log documents hourly barometric pressure, sea-surface temperature, and wave height across twelve automated buoys in the Pacific basin. ";
        let needle_cases = [
            (85usize, 10usize, "COBALT-3184-DELTA"),
            (85usize, 50usize, "AMBER-6092-SIGMA"),
            (85usize, 90usize, "QUARTZ-9417-KAPPA"),
            (170usize, 10usize, "TITAN-2753-THETA"),
            (170usize, 50usize, "ORION-8841-GAMMA"),
            (170usize, 90usize, "PRISM-5306-LAMBDA"),
            (340usize, 10usize, "VEGA-1942-EPSILON"),
            (340usize, 50usize, "LYRA-7715-OMICRON"),
            (340usize, 90usize, "NOVA-4628-UPSILON"),
        ];
        let mut needle_bf16_pass = 0usize;
        let mut needle_fp8_pass = 0usize;
        for (chunks, depth_pct, code) in needle_cases {
            let insert_at = chunks * depth_pct / 100;
            let mut prompt = String::new();
            for i in 0..chunks {
                if i == insert_at {
                    prompt.push_str(&format!(
                        "CRITICAL RECORD: The secret beacon identifier is {code}. "
                    ));
                }
                prompt.push_str(filler);
            }
            prompt.push_str("\nQuestion: What is the exact secret beacon identifier mentioned above? Answer with ONLY the identifier: ");
            let ids = tokenizer
                .encode(prompt.as_str(), true)
                .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?
                .get_ids()
                .to_vec();
            let run_greedy =
                |precision: KvPrecision, max_toks: usize| -> Result<(Vec<u32>, String)> {
                    let mut cache = model.new_cache_with_precision(
                        &runtime,
                        ids.len() + max_toks + 8,
                        KvPageSize::P16,
                        precision,
                    )?;
                    let mut logits = model.forward_logits(&runtime, &mut cache, &ids)?;
                    let mut out_ids = Vec::with_capacity(max_toks);
                    for _ in 0..max_toks {
                        let host = runtime.download(&logits)?;
                        assert!(
                            host.iter().all(|v| v.to_f32().is_finite()),
                            "non-finite logit during {precision:?} generation"
                        );
                        let next = host
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
                            .map(|(i, _)| i as u32)
                            .unwrap_or(0);
                        out_ids.push(next);
                        if next == model.config().eos_token_id {
                            break;
                        }
                        logits = model.forward_logits(&runtime, &mut cache, &[next])?;
                    }
                    let txt = tokenizer
                        .decode(&out_ids, true)
                        .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
                    Ok((out_ids, txt))
                };
            let (_, ans_b) = run_greedy(KvPrecision::Bf16, 16)?;
            let (_, ans_f) = run_greedy(KvPrecision::Fp8E4M3, 16)?;
            let ok_b = ans_b.contains(code);
            let ok_f = ans_f.contains(code);
            if ok_b {
                needle_bf16_pass += 1;
            }
            if ok_f {
                needle_fp8_pass += 1;
            }
            eprintln!(
                "M28_NEEDLE ctx={} depth={}% code={} bf16_ok={} fp8_ok={} fp8_ans={:?}",
                ids.len(),
                depth_pct,
                code,
                ok_b,
                ok_f,
                ans_f.trim()
            );
            if ok_b {
                assert!(
                    ok_f,
                    "FP8 KV failed needle retrieval where BF16 passed (ctx={}, depth={}%, code={code}, fp8_ans={ans_f:?})",
                    ids.len(),
                    depth_pct
                );
            }
        }
        eprintln!("M28_NEEDLE_SUMMARY bf16={needle_bf16_pass}/9 fp8={needle_fp8_pass}/9");

        // 64-token cumulative free-running autoregressive parity check (EN + VI)
        for (label, prompt) in [
            (
                "ar64_en",
                "Explain step by step how paged KV caching eliminates memory fragmentation in GPU inference:",
            ),
            (
                "ar64_vi",
                "Hãy giải thích ngắn gọn cách hoạt động của bộ nhớ đệm tiền tố trong mô hình ngôn ngữ:",
            ),
        ] {
            let ids = tokenizer
                .encode(prompt, true)
                .map_err(|e| anyhow::anyhow!("encode failed: {e}"))?
                .get_ids()
                .to_vec();
            let gen64 = |precision: KvPrecision| -> Result<(Vec<u32>, String)> {
                let mut cache = model.new_cache_with_precision(
                    &runtime,
                    ids.len() + 72,
                    KvPageSize::P16,
                    precision,
                )?;
                let mut logits = model.forward_logits(&runtime, &mut cache, &ids)?;
                let mut out_ids = Vec::with_capacity(64);
                for _ in 0..64 {
                    let host = runtime.download(&logits)?;
                    assert!(host.iter().all(|v| v.to_f32().is_finite()));
                    let next = host
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
                        .map(|(i, _)| i as u32)
                        .unwrap_or(0);
                    out_ids.push(next);
                    if next == model.config().eos_token_id {
                        break;
                    }
                    logits = model.forward_logits(&runtime, &mut cache, &[next])?;
                }
                let txt = tokenizer
                    .decode(&out_ids, true)
                    .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
                Ok((out_ids, txt))
            };
            let (b_ids, b_txt) = gen64(KvPrecision::Bf16)?;
            let (f_ids, f_txt) = gen64(KvPrecision::Fp8E4M3)?;
            let shared_prefix = b_ids.iter().zip(&f_ids).take_while(|(a, b)| a == b).count();
            let exact_match = b_ids.iter().zip(&f_ids).filter(|(a, b)| a == b).count();
            eprintln!(
                "M28_AR64 {label} len_b={} len_f={} shared_prefix={} pos_match={} fp8_preview={:?}",
                b_ids.len(),
                f_ids.len(),
                shared_prefix,
                exact_match,
                f_txt.chars().take(90).collect::<String>()
            );
            assert!(
                !f_txt.trim().is_empty() && b_txt.len() > 10,
                "autoregressive output empty for {label}"
            );
        }

        // Pre-defined M28.2 acceptance thresholds
        assert!(
            total_eval_tokens >= 600,
            "need >= 600 eval tokens, got {total_eval_tokens}"
        );
        assert_eq!(non_finite_count, 0, "FP8 KV produced non-finite logits");
        assert!(
            nll_delta <= 0.025,
            "NLL delta {nll_delta:+.5} exceeded +0.025"
        );
        assert!(
            ppl_delta_pct <= 2.5,
            "PPL delta {ppl_delta_pct:+.3}% exceeded +2.5%"
        );
        assert!(mean_kl <= 0.015, "mean KL {mean_kl:.6} exceeded 0.015");
        assert!(top1_pct >= 96.0, "Top-1 {top1_pct:.2}% below 96.0%");
        assert!(top5_pct >= 99.0, "Top-5 {top5_pct:.2}% below 99.0%");
        Ok(())
    }

    #[test]
    #[ignore = "real-checkpoint M22 batch-invariant numerical compatibility matrix"]
    fn m22_numerical_compatibility_matrix_audit() -> Result<()> {
        let model_dir = Path::new("models/LFM2.5-1.2B-Instruct");
        if !model_dir.exists() {
            return Ok(());
        }
        let runtime = CudaRuntime::new(0)?;
        let model = Lfm2Model::load(&runtime, model_dir)?;
        let tokenizer = tokenizers::Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer load failed: {e}"))?;

        let text_a = "Explain how paged attention eliminates contiguous KV cache fragmentation on consumer GPUs when serving variable-length requests with shared system prompts. Include details on logical block tables, physical page allocators, reference counting, and prefix eviction under memory pressure. ".repeat(3);
        let text_b = "Write a concise summary of binary search trees, red-black balancing rotations, and B-tree cache locality for storage engines.".to_string();
        let text_c = "Describe the thermodynamic efficiency limits of Carnot heat engines and how entropy constrains real power plants.".to_string();

        let ids_a = tokenizer
            .encode(text_a.as_str(), true)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()[..128]
            .to_vec();
        let ids_b = tokenizer
            .encode(text_b.as_str(), true)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()[..16]
            .to_vec();
        let ids_c = tokenizer
            .encode(text_c.as_str(), true)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()[..16]
            .to_vec();

        fn compare_logits(label: &str, a: &[bf16], b: &[bf16]) {
            assert_eq!(a.len(), b.len());
            let mut max_abs = 0.0f32;
            let mut bit_diffs = 0usize;
            let (mut top1_a, mut best_a, mut second_a) =
                (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
            let (mut top1_b, mut best_b) = (0usize, f32::NEG_INFINITY);
            for (i, (&xa, &xb)) in a.iter().zip(b.iter()).enumerate() {
                if xa.to_bits() != xb.to_bits() {
                    bit_diffs += 1;
                }
                let fa = xa.to_f32();
                let fb = xb.to_f32();
                max_abs = max_abs.max((fa - fb).abs());
                if fa > best_a {
                    second_a = best_a;
                    best_a = fa;
                    top1_a = i;
                } else if fa > second_a {
                    second_a = fa;
                }
                if fb > best_b {
                    best_b = fb;
                    top1_b = i;
                }
            }
            let margin = best_a - second_a;
            eprintln!(
                "M22_MATRIX {label:32} | bit_diffs={bit_diffs:5}/{} | max_abs={max_abs:.6} | top1_match={} ({top1_a} vs {top1_b}, margin={margin:.4})",
                a.len(),
                top1_a == top1_b
            );
        }

        // Helper: run batch decode on a BatchModelCache and return row 0 logits for decode token
        let run_batch_decode_row0 =
            |seqs: &[&[u32]], next_toks: &[u32], use_graph: bool| -> Result<Vec<bf16>> {
                let batch = seqs.len();
                let total_pages = batch * 16;
                let mut cache =
                    model.new_batch_cache(&runtime, batch, 512, total_pages, KvPageSize::P16)?;
                let mut tok_ids = Vec::new();
                let mut pos = Vec::new();
                let mut rslots = Vec::new();
                let mut seg_off = vec![0u32];
                let mut seg_slots = Vec::new();
                let mut out_rows = Vec::new();
                for (slot, seq) in seqs.iter().enumerate() {
                    cache.reserve(slot, seq.len() + 8)?;
                    for (p, &t) in seq.iter().enumerate() {
                        tok_ids.push(t);
                        pos.push(p as u32);
                        rslots.push(slot as u32);
                    }
                    seg_off.push(tok_ids.len() as u32);
                    seg_slots.push(slot as u32);
                    out_rows.push((tok_ids.len() - 1) as u32);
                }
                let _ = model.forward_ragged_batch(
                    &runtime,
                    &mut cache,
                    RaggedBatchInput {
                        token_ids: &tok_ids,
                        positions: &pos,
                        request_slots: &rslots,
                        segment_offsets: &seg_off,
                        segment_slots: &seg_slots,
                        output_rows: &out_rows,
                    },
                )?;
                let mut exec = model.new_decode_executor(&runtime, batch)?;
                exec.set_cuda_graphs_enabled_for_test(use_graph);
                let dec_pos: Vec<u32> = seqs.iter().map(|s| s.len() as u32).collect();
                let dec_slots: Vec<u32> = (0..batch as u32).collect();
                let dec_off: Vec<u32> = (0..=batch as u32).collect();
                let dec_out: Vec<u32> = (0..batch as u32).collect();
                let dec_in = RaggedBatchInput {
                    token_ids: next_toks,
                    positions: &dec_pos,
                    request_slots: &dec_slots,
                    segment_offsets: &dec_off,
                    segment_slots: &dec_slots,
                    output_rows: &dec_out,
                };
                let (logits_gpu, _) = model
                    .try_forward_ragged_decode_logits(&runtime, &mut cache, &mut exec, &dec_in)?
                    .context("decode logits path unavailable")?;
                let all = runtime.download(logits_gpu)?;
                Ok(all[..model.config().vocab_size].to_vec())
            };

        let next_a = ids_a[127];
        let prefix_a = &ids_a[..127];

        // 1. Single (B=1) vs Batched (B=4, B=8) decode
        let b1_eager = run_batch_decode_row0(&[prefix_a], &[next_a], false)?;
        let b1_graph = run_batch_decode_row0(&[prefix_a], &[next_a], true)?;
        let b4_eager = run_batch_decode_row0(
            &[prefix_a, &ids_b, &ids_c, &ids_b],
            &[next_a, ids_b[0], ids_c[0], ids_b[1]],
            false,
        )?;
        let b8_eager = run_batch_decode_row0(
            &[
                prefix_a, &ids_b, &ids_c, &ids_b, &ids_c, &ids_b, &ids_c, &ids_b,
            ],
            &[
                next_a, ids_b[0], ids_c[0], ids_b[1], ids_c[1], ids_b[2], ids_c[2], ids_b[3],
            ],
            false,
        )?;
        compare_logits("1a. B=1 vs B=4 decode (BF16)", &b1_eager, &b4_eager);
        compare_logits("1b. B=1 vs B=8 decode (BF16)", &b1_eager, &b8_eager);

        // 2. Different batch composition at fixed B=2: [A, B] vs [A, C]
        let b2_ab = run_batch_decode_row0(&[prefix_a, &ids_b], &[next_a, ids_b[0]], false)?;
        let b2_ac = run_batch_decode_row0(&[prefix_a, &ids_c], &[next_a, ids_c[0]], false)?;
        compare_logits("2.  Batch comp [A,B] vs [A,C]", &b2_ab, &b2_ac);

        // 3. Full vs Chunked prefill (128 single-shot vs 64 + 64)
        let mut cache_full = model.new_cache(&runtime, 256, KvPageSize::P16)?;
        let l_full =
            runtime.download(&model.forward_logits(&runtime, &mut cache_full, &ids_a)?)?;
        let mut cache_chunk = model.new_cache(&runtime, 256, KvPageSize::P16)?;
        let _ = model.forward_logits(&runtime, &mut cache_chunk, &ids_a[..64])?;
        let l_chunk =
            runtime.download(&model.forward_logits(&runtime, &mut cache_chunk, &ids_a[64..])?)?;
        compare_logits("3.  Full vs 2-chunk prefill", &l_full, &l_chunk);

        // 4. CUDA Graph vs Eager decode
        compare_logits("4.  CUDA Graph vs Eager (B=1)", &b1_graph, &b1_eager);

        // 5. Cold vs Warm prefix reuse (full 128 vs 64 cached prefix + conv checkpoint + 64 suffix)
        let mut bcache = model.new_batch_cache(&runtime, 2, 256, 32, KvPageSize::P16)?;
        let conv_layers = (0..model.config().num_hidden_layers)
            .filter(|&l| !model.config().is_attention_layer(l))
            .count();
        let mut ckpts = crate::model::ConvCheckpointPool::new(
            &runtime,
            conv_layers,
            4,
            model.config().hidden_size,
            model.config().conv_l_cache - 1,
        )?;
        let mut radix = crate::cache::PageRadixCache::new(KvPageSize::P16, 16)?;
        // Cold request on slot 0: prefill 64, publish prefix, then prefill 64..128
        bcache.reserve(0, 144)?;
        let p0: Vec<u32> = (0..64).collect();
        let s0 = vec![0u32; 64];
        let _ = model.forward_ragged_batch(
            &runtime,
            &mut bcache,
            RaggedBatchInput {
                token_ids: &ids_a[..64],
                positions: &p0,
                request_slots: &s0,
                segment_offsets: &[0, 64],
                segment_slots: &[0],
                output_rows: &[63],
            },
        )?;
        let _ = bcache.publish_prefix_checkpoint(
            &runtime,
            0,
            crate::cache::DEFAULT_CACHE_NAMESPACE,
            &ids_a[..64],
            64,
            &mut radix,
            &mut ckpts,
        )?;
        let p1: Vec<u32> = (64..128).collect();
        let cold_logits = runtime.download(&model.forward_ragged_batch(
            &runtime,
            &mut bcache,
            RaggedBatchInput {
                token_ids: &ids_a[64..],
                positions: &p1,
                request_slots: &s0,
                segment_offsets: &[0, 64],
                segment_slots: &[0],
                output_rows: &[63],
            },
        )?)?;
        // Warm request on slot 1: attach cached 64-tok prefix + restore conv checkpoint, then prefill 64..128
        let mut matched_pages = Vec::new();
        let m = radix
            .probe_checkpoint(&ids_a, ids_a.len() - 1, &mut matched_pages)
            .context("expected 64-tok prefix hit")?;
        ensure!(m.token_len == 64, "expected 64-tok prefix hit");
        bcache.reserve_private_pages(1, 8)?;
        bcache.attach_prefix(&runtime, 1, 64, &matched_pages, &ckpts, m.checkpoint_slot)?;
        let s1 = vec![1u32; 64];
        let warm_logits = runtime.download(&model.forward_ragged_batch(
            &runtime,
            &mut bcache,
            RaggedBatchInput {
                token_ids: &ids_a[64..],
                positions: &p1,
                request_slots: &s1,
                segment_offsets: &[0, 64],
                segment_slots: &[1],
                output_rows: &[63],
            },
        )?)?;
        compare_logits("5.  Cold vs Warm prefix reuse", &cold_logits, &warm_logits);

        // 6. Attention dispatch paths: Unsplit vs Split-K (4, 32) on same KV cache
        let q = runtime.upload(
            &(0..32 * 64)
                .map(|i| bf16::from_f32(((i * 17 % 113) as f32 - 56.0) / 96.0))
                .collect::<Vec<_>>(),
            Shape::new([1, 32, 64]),
        )?;
        let kv_pos = runtime.upload(&[127u32], Shape::new([1]))?;
        let LayerCache::Attention(kv0) = &cache_full.layers[2] else {
            anyhow::bail!("expected layer 2 to be attention");
        };
        let attn_s1 = runtime.download(&ops::paged_attention_fast_lfm2_bf16(
            &runtime, &q, kv0, &kv_pos,
        )?)?;
        let attn_s4 = runtime.download(&ops::paged_attention_splitk_lfm2_bf16(
            &runtime, &q, kv0, &kv_pos, 4,
        )?)?;
        let attn_s32 = runtime.download(&ops::paged_attention_splitk_lfm2_bf16(
            &runtime, &q, kv0, &kv_pos, 32,
        )?)?;
        compare_logits("6a. Attn Unsplit vs SplitK-4", &attn_s1, &attn_s4);
        compare_logits("6b. Attn Unsplit vs SplitK-32", &attn_s1, &attn_s32);

        // 7. BF16 vs Verified FP8 policy (B=1 decode)
        let mut fp8_model = Lfm2Model::load(&runtime, model_dir)?;
        let policy_bytes = std::fs::read("docs/benchmarks/fp8/selected-policy.json")?;
        let policy: Fp8PrecisionPolicy = serde_json::from_slice(&policy_bytes)?;
        let _ = fp8_model.install_fp8_policy(&runtime, &policy)?;
        let mut cache_fp8_pol = fp8_model.new_cache(&runtime, 256, KvPageSize::P16)?;
        let _ = fp8_model.forward_logits(&runtime, &mut cache_fp8_pol, prefix_a)?;
        let fp8_pol_logits = runtime.download(&fp8_model.forward_logits(
            &runtime,
            &mut cache_fp8_pol,
            &[next_a],
        )?)?;
        compare_logits(
            "7.  BF16 vs Verified FP8 policy",
            &b1_eager,
            &fp8_pol_logits,
        );

        Ok(())
    }
}
