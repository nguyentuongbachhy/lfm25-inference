use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context as _, Result, ensure};
use half::bf16;

use crate::{
    cache::{
        FixedBlockTables, KvPageAllocator, KvPageSize, KvPoolSnapshot, KvPrecision, PagedKvArena,
        PagedKvCache,
    },
    config::Lfm2Config,
    cuda::CudaRuntime,
    precision::{ExecutionPhase, KernelTopology},
    scheduler::{GpuBatch, TransferCounters},
    tensor::{Shape, Tensor},
};

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

#[allow(clippy::large_enum_variant)]
pub(super) enum LayerCache {
    Conv(Tensor<bf16>),
    Attention(PagedKvCache),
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
    pub(super) layers: Vec<LayerCache>,
    pub(super) sequence_length: usize,
    pub(super) capacity: usize,
    pub(super) metadata_scratch: Option<StepMetadataScratch>,
}

#[allow(clippy::large_enum_variant)]
pub(super) enum BatchLayerCache {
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
    pub(crate) execution_phase: ExecutionPhase,
}

impl<'a> RaggedBatchInput<'a> {
    /// Classifies physical kernel topology from segment offsets and positions,
    /// strictly orthogonal to logical `execution_phase`.
    pub(crate) fn kernel_topology(&self) -> KernelTopology {
        let num_tokens = self.token_ids.len();
        let num_segments = self.segment_slots.len();
        if num_tokens > 0
            && num_segments == num_tokens
            && self.segment_offsets.len() == num_tokens + 1
            && self
                .segment_offsets
                .iter()
                .enumerate()
                .all(|(i, &off)| off as usize == i)
        {
            return KernelTopology::DecodeSingleTokenPerSeq;
        }
        if self.segment_offsets.len() == 2
            && self.positions.first().copied() == Some(0)
            && num_tokens > 1
        {
            return KernelTopology::ContiguousPrefill;
        }
        let all_start_at_zero = self.segment_offsets.windows(2).all(|w| {
            let start = w[0] as usize;
            start < self.positions.len() && self.positions[start] == 0
        });
        if self.segment_offsets.len() > 2 && all_start_at_zero && num_tokens > 1 {
            return KernelTopology::SegmentedColdPrefill;
        }
        KernelTopology::HybridRagged
    }
}

/// Shared serving cache. It owns one physical KV arena per attention layer,
/// while all layers use the same physical page IDs and logical block tables.
pub struct BatchModelCache {
    pub(super) id: u64,
    pub(super) layers: Vec<BatchLayerCache>,
    pub(super) allocator: KvPageAllocator,
    pub(super) block_tables: FixedBlockTables,
    pub(super) gpu_batch: GpuBatch,
    pub(super) slot_active: Vec<bool>,
    pub(super) allocated_tokens: Vec<usize>,
    pub(super) reservations: Vec<usize>,
    pub(super) physical_slots_host: Vec<i64>,
    pub(super) segment_offsets_host: Vec<u32>,
    pub(super) segment_slots_host: Vec<u32>,
    pub(super) output_rows_host: Vec<u32>,
    pub(super) page_size: KvPageSize,
    pub(super) kv_precision: KvPrecision,
    pub(super) execution_phase: ExecutionPhase,
    pub(super) kernel_topology: KernelTopology,
    pub(super) is_contiguous_prefill: bool,
    pub(super) is_segmented_prefill: bool,
    pub(super) max_segment_tokens: usize,
    pub(super) maximum_batch_tokens: usize,
    pub(super) single_last_row_output: bool,
    pub(super) prefill_workspace: Option<super::prefill_executor::PrefillWorkspace>,
}

impl BatchModelCache {
    pub(super) fn new(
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
            id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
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
            execution_phase: ExecutionPhase::PureDecode,
            kernel_topology: KernelTopology::DecodeSingleTokenPerSeq,
            is_contiguous_prefill: false,
            is_segmented_prefill: false,
            max_segment_tokens: 0,
            maximum_batch_tokens,
            single_last_row_output: false,
            prefill_workspace: None,
        })
    }

    pub(super) fn ensure_prefill_workspace(
        &mut self,
        runtime: &CudaRuntime,
        config: &Lfm2Config,
        needed_tokens: usize,
    ) -> Result<()> {
        let needs_alloc = match self.prefill_workspace.as_ref() {
            Some(ws) => ws.capacity_tokens() < needed_tokens,
            None => true,
        };
        if needs_alloc {
            // Drop any smaller existing workspace first so peak VRAM never doubles.
            self.prefill_workspace = None;
            let default_floor = self.maximum_batch_tokens.min(576);
            let target_tokens = needed_tokens.max(default_floor);
            self.prefill_workspace = Some(super::prefill_executor::PrefillWorkspace::new(
                runtime,
                config,
                target_tokens,
            )?);
        }
        Ok(())
    }

    pub fn kv_precision(&self) -> KvPrecision {
        self.kv_precision
    }

    pub fn execution_phase(&self) -> ExecutionPhase {
        self.execution_phase
    }

    pub fn kernel_topology(&self) -> KernelTopology {
        self.kernel_topology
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
        // Batch per-slot block-table uploads: track [first_dirty_page, end_dirty_page)
        // per slot so a 2048-token prefill does 1 H2D copy instead of 128 tiny 4-byte copies.
        let mut dirty_ranges: Vec<(usize, usize, usize)> = Vec::new();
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
                if let Some(entry) = dirty_ranges.iter_mut().find(|e| e.0 == slot) {
                    entry.1 = entry.1.min(old_pages);
                    entry.2 = entry.2.max(new_pages);
                } else {
                    dirty_ranges.push((slot, old_pages, new_pages));
                }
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
        for (slot, start_page, end_page) in dirty_ranges {
            let table = self.block_tables.slot_mut(slot)?;
            self.gpu_batch.update_block_table_range(
                runtime,
                slot,
                start_page,
                &table[start_page..end_page],
            )?;
        }
        self.gpu_batch.update_step(
            runtime,
            token_ids,
            positions,
            request_slots,
            &self.physical_slots_host,
        )
    }

    pub(super) fn prepare_decode(
        &mut self,
        runtime: &CudaRuntime,
        token_ids: &[u32],
        positions: &[u32],
        request_slots: &[u32],
    ) -> Result<()> {
        self.execution_phase = ExecutionPhase::PureDecode;
        self.kernel_topology = KernelTopology::DecodeSingleTokenPerSeq;
        self.is_contiguous_prefill = false;
        self.is_segmented_prefill = false;
        self.max_segment_tokens = 0;
        self.single_last_row_output = token_ids.len() == 1;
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

    pub(super) fn prepare_ragged(
        &mut self,
        runtime: &CudaRuntime,
        input: &RaggedBatchInput<'_>,
    ) -> Result<()> {
        let topology = input.kernel_topology();
        if input.execution_phase == ExecutionPhase::PureDecode {
            ensure!(
                topology == KernelTopology::DecodeSingleTokenPerSeq,
                "PureDecode execution phase requires 1-token-per-segment DecodeSingleTokenPerSeq topology, got {topology:?}"
            );
        }
        self.execution_phase = input.execution_phase;
        self.kernel_topology = topology;
        self.is_contiguous_prefill = topology == KernelTopology::ContiguousPrefill;
        self.is_segmented_prefill = topology == KernelTopology::SegmentedColdPrefill;
        self.max_segment_tokens = input
            .segment_offsets
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(0);
        self.single_last_row_output = input.output_rows.len() == 1
            && input.output_rows[0] as usize + 1 == input.token_ids.len();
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
            "model cache capacity {capacity} exceeds max_position_embeddings {}",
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

    pub fn reset(&mut self, runtime: &CudaRuntime) -> Result<()> {
        for layer in &mut self.layers {
            if let LayerCache::Conv(state) = layer {
                *state = runtime.zeros::<bf16>(state.shape().clone())?;
            }
        }
        self.sequence_length = 0;
        Ok(())
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn sequence_length(&self) -> usize {
        self.sequence_length
    }
}
