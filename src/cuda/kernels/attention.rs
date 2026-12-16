use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{CudaModule, CudaSlice, CudaStream, PushKernelArg};
use half::bf16;

use crate::cuda::{launch::KernelLaunch, module::load_function};

use super::kernel_set::KernelSet;

const MAX_BLOCK_SIZE: u32 = 256;

pub(crate) struct PagedAttentionLaunch<'a> {
    pub(crate) page_size: usize,
    pub(crate) query: &'a CudaSlice<bf16>,
    pub(crate) key_cache: &'a CudaSlice<bf16>,
    pub(crate) value_cache: &'a CudaSlice<bf16>,
    pub(crate) block_table: &'a CudaSlice<u32>,
    pub(crate) position_ids: &'a CudaSlice<u32>,
    pub(crate) output: &'a mut CudaSlice<bf16>,
    pub(crate) num_tokens: usize,
    pub(crate) num_pages: usize,
}

#[cfg(test)]
pub(crate) struct RaggedAttentionLaunch<'a> {
    pub(crate) page_size: usize,
    pub(crate) query: &'a CudaSlice<bf16>,
    pub(crate) key_cache: &'a CudaSlice<bf16>,
    pub(crate) value_cache: &'a CudaSlice<bf16>,
    pub(crate) block_tables: &'a CudaSlice<u32>,
    pub(crate) request_slots: &'a CudaSlice<u32>,
    pub(crate) position_ids: &'a CudaSlice<u32>,
    pub(crate) output: &'a mut CudaSlice<bf16>,
    pub(crate) num_tokens: usize,
    pub(crate) num_pages: usize,
    pub(crate) block_table_length: usize,
    pub(crate) block_table_stride: usize,
}

pub(crate) struct HybridAttentionLaunch<'a> {
    pub(crate) page_size: usize,
    pub(crate) query: &'a CudaSlice<bf16>,
    pub(crate) current_key: &'a CudaSlice<bf16>,
    pub(crate) current_value: &'a CudaSlice<bf16>,
    pub(crate) key_cache: &'a CudaSlice<bf16>,
    pub(crate) value_cache: &'a CudaSlice<bf16>,
    pub(crate) block_tables: &'a CudaSlice<u32>,
    pub(crate) request_slots: &'a CudaSlice<u32>,
    pub(crate) position_ids: &'a CudaSlice<u32>,
    pub(crate) segment_offsets: &'a CudaSlice<u32>,
    pub(crate) output: &'a mut CudaSlice<bf16>,
    pub(crate) num_tokens: usize,
    pub(crate) num_pages: usize,
    pub(crate) block_table_stride: usize,
    pub(crate) num_segments: usize,
}

pub(crate) struct SegmentedFlashPrefillLaunch<'a> {
    pub(crate) stream: &'a CudaStream,
    pub(crate) query: &'a CudaSlice<bf16>,
    pub(crate) key: &'a CudaSlice<bf16>,
    pub(crate) value: &'a CudaSlice<bf16>,
    pub(crate) segment_offsets: &'a CudaSlice<u32>,
    pub(crate) output: &'a mut CudaSlice<bf16>,
    pub(crate) num_segments: usize,
    pub(crate) max_tokens_per_segment: usize,
    pub(crate) total_tokens: usize,
}

pub(crate) struct HybridAttentionFp8Launch<'a> {
    pub(crate) page_size: usize,
    pub(crate) query: &'a CudaSlice<bf16>,
    pub(crate) current_key: &'a CudaSlice<bf16>,
    pub(crate) current_value: &'a CudaSlice<bf16>,
    pub(crate) key_cache: &'a CudaSlice<u8>,
    pub(crate) value_cache: &'a CudaSlice<u8>,
    pub(crate) key_scales: &'a CudaSlice<f32>,
    pub(crate) value_scales: &'a CudaSlice<f32>,
    pub(crate) block_tables: &'a CudaSlice<u32>,
    pub(crate) request_slots: &'a CudaSlice<u32>,
    pub(crate) position_ids: &'a CudaSlice<u32>,
    pub(crate) segment_offsets: &'a CudaSlice<u32>,
    pub(crate) output: &'a mut CudaSlice<bf16>,
    pub(crate) num_tokens: usize,
    pub(crate) num_pages: usize,
    pub(crate) block_table_stride: usize,
    pub(crate) num_segments: usize,
}

pub(crate) struct PagedHybridFlashLaunch<'a> {
    pub(crate) page_size: usize,
    pub(crate) query: &'a CudaSlice<bf16>,
    pub(crate) key_cache: &'a CudaSlice<bf16>,
    pub(crate) value_cache: &'a CudaSlice<bf16>,
    pub(crate) block_tables: &'a CudaSlice<u32>,
    pub(crate) request_slots: &'a CudaSlice<u32>,
    pub(crate) position_ids: &'a CudaSlice<u32>,
    pub(crate) segment_offsets: &'a CudaSlice<u32>,
    pub(crate) output: &'a mut CudaSlice<bf16>,
    pub(crate) num_segments: usize,
    pub(crate) max_segment_tokens: usize,
    pub(crate) total_tokens: usize,
    pub(crate) num_pages: usize,
    pub(crate) block_table_stride: usize,
}

pub(crate) struct PagedHybridFlashFp8Launch<'a> {
    pub(crate) page_size: usize,
    pub(crate) query: &'a CudaSlice<bf16>,
    pub(crate) key_cache: &'a CudaSlice<u8>,
    pub(crate) value_cache: &'a CudaSlice<u8>,
    pub(crate) key_scales: &'a CudaSlice<f32>,
    pub(crate) value_scales: &'a CudaSlice<f32>,
    pub(crate) block_tables: &'a CudaSlice<u32>,
    pub(crate) request_slots: &'a CudaSlice<u32>,
    pub(crate) position_ids: &'a CudaSlice<u32>,
    pub(crate) segment_offsets: &'a CudaSlice<u32>,
    pub(crate) output: &'a mut CudaSlice<bf16>,
    pub(crate) num_segments: usize,
    pub(crate) max_segment_tokens: usize,
    pub(crate) total_tokens: usize,
    pub(crate) num_pages: usize,
    pub(crate) block_table_stride: usize,
}

pub(crate) struct AttentionKernels {
    prefill: KernelLaunch,
    prefill_flash: KernelLaunch,
    segmented_prefill_flash: KernelLaunch,
    paged_hybrid_flash_ps16: KernelLaunch,
    paged_hybrid_flash_ps32: KernelLaunch,
    paged_hybrid_fp8_flash_ps16: KernelLaunch,
    paged_hybrid_fp8_flash_ps32: KernelLaunch,
    #[cfg(test)]
    ps16: KernelLaunch,
    #[cfg(test)]
    ps32: KernelLaunch,
    #[cfg(test)]
    ragged_ps16: KernelLaunch,
    #[cfg(test)]
    ragged_ps32: KernelLaunch,
    hybrid_ragged_ps16: KernelLaunch,
    hybrid_ragged_ps32: KernelLaunch,
    hybrid_ragged_fp8_ps16: KernelLaunch,
    hybrid_ragged_fp8_ps32: KernelLaunch,
}

impl KernelSet for AttentionKernels {
    const MODULE_NAME: &'static str = "attention";
    const PTX: &'static str = include_str!(concat!(env!("OUT_DIR"), "/attention.ptx"));

    fn from_module(module: Arc<CudaModule>) -> Result<Self> {
        let prefill = load_function(&module, Self::MODULE_NAME, "prefill_gqa_lfm2_bf16")?;
        let prefill_flash =
            load_function(&module, Self::MODULE_NAME, "prefill_gqa_lfm2_bf16_flash")?;
        let segmented_prefill_flash = load_function(
            &module,
            Self::MODULE_NAME,
            "segmented_prefill_gqa_lfm2_bf16_flash",
        )?;
        let paged_hybrid_flash_ps16 = load_function(
            &module,
            Self::MODULE_NAME,
            "paged_hybrid_ragged_gqa_lfm2_bf16_flash_ps16",
        )?;
        let paged_hybrid_flash_ps32 = load_function(
            &module,
            Self::MODULE_NAME,
            "paged_hybrid_ragged_gqa_lfm2_bf16_flash_ps32",
        )?;
        let paged_hybrid_fp8_flash_ps16 = load_function(
            &module,
            Self::MODULE_NAME,
            "paged_hybrid_ragged_gqa_lfm2_fp8_e4m3_flash_ps16",
        )?;
        let paged_hybrid_fp8_flash_ps32 = load_function(
            &module,
            Self::MODULE_NAME,
            "paged_hybrid_ragged_gqa_lfm2_fp8_e4m3_flash_ps32",
        )?;
        #[cfg(test)]
        let ps16 = load_function(&module, Self::MODULE_NAME, "paged_gqa_lfm2_bf16_ps16")?;
        #[cfg(test)]
        let ps32 = load_function(&module, Self::MODULE_NAME, "paged_gqa_lfm2_bf16_ps32")?;
        #[cfg(test)]
        let ragged_ps16 = load_function(
            &module,
            Self::MODULE_NAME,
            "paged_ragged_gqa_lfm2_bf16_ps16",
        )?;
        #[cfg(test)]
        let ragged_ps32 = load_function(
            &module,
            Self::MODULE_NAME,
            "paged_ragged_gqa_lfm2_bf16_ps32",
        )?;
        let hybrid_ragged_ps16 = load_function(
            &module,
            Self::MODULE_NAME,
            "hybrid_ragged_gqa_lfm2_bf16_ps16",
        )?;
        let hybrid_ragged_ps32 = load_function(
            &module,
            Self::MODULE_NAME,
            "hybrid_ragged_gqa_lfm2_bf16_ps32",
        )?;
        let hybrid_ragged_fp8_ps16 = load_function(
            &module,
            Self::MODULE_NAME,
            "hybrid_ragged_gqa_lfm2_fp8_e4m3_ps16",
        )?;
        let hybrid_ragged_fp8_ps32 = load_function(
            &module,
            Self::MODULE_NAME,
            "hybrid_ragged_gqa_lfm2_fp8_e4m3_ps32",
        )?;

        Ok(Self {
            prefill: KernelLaunch::new_with_multiple(prefill, MAX_BLOCK_SIZE, 32)?,
            prefill_flash: KernelLaunch::new_with_multiple(prefill_flash, 128, 32)?,
            segmented_prefill_flash: KernelLaunch::new_with_multiple(
                segmented_prefill_flash,
                128,
                32,
            )?,
            paged_hybrid_flash_ps16: KernelLaunch::new_with_multiple(
                paged_hybrid_flash_ps16,
                128,
                32,
            )?,
            paged_hybrid_flash_ps32: KernelLaunch::new_with_multiple(
                paged_hybrid_flash_ps32,
                128,
                32,
            )?,
            paged_hybrid_fp8_flash_ps16: KernelLaunch::new_with_multiple(
                paged_hybrid_fp8_flash_ps16,
                128,
                32,
            )?,
            paged_hybrid_fp8_flash_ps32: KernelLaunch::new_with_multiple(
                paged_hybrid_fp8_flash_ps32,
                128,
                32,
            )?,
            #[cfg(test)]
            ps16: KernelLaunch::new_with_multiple(ps16, MAX_BLOCK_SIZE, 32)?,
            #[cfg(test)]
            ps32: KernelLaunch::new_with_multiple(ps32, MAX_BLOCK_SIZE, 32)?,
            #[cfg(test)]
            ragged_ps16: KernelLaunch::new_with_multiple(ragged_ps16, MAX_BLOCK_SIZE, 32)?,
            #[cfg(test)]
            ragged_ps32: KernelLaunch::new_with_multiple(ragged_ps32, MAX_BLOCK_SIZE, 32)?,
            hybrid_ragged_ps16: KernelLaunch::new_with_multiple(
                hybrid_ragged_ps16,
                MAX_BLOCK_SIZE,
                32,
            )?,
            hybrid_ragged_ps32: KernelLaunch::new_with_multiple(
                hybrid_ragged_ps32,
                MAX_BLOCK_SIZE,
                32,
            )?,
            hybrid_ragged_fp8_ps16: KernelLaunch::new_with_multiple(
                hybrid_ragged_fp8_ps16,
                MAX_BLOCK_SIZE,
                32,
            )?,
            hybrid_ragged_fp8_ps32: KernelLaunch::new_with_multiple(
                hybrid_ragged_fp8_ps32,
                MAX_BLOCK_SIZE,
                32,
            )?,
        })
    }
}

impl AttentionKernels {
    pub(crate) unsafe fn launch_paged_hybrid_ragged_flash_lfm2_bf16(
        &self,
        stream: &CudaStream,
        launch: PagedHybridFlashLaunch<'_>,
    ) -> Result<()> {
        let PagedHybridFlashLaunch {
            page_size,
            query,
            key_cache,
            value_cache,
            block_tables,
            request_slots,
            position_ids,
            segment_offsets,
            output,
            num_segments,
            max_segment_tokens,
            total_tokens,
            num_pages,
            block_table_stride,
        } = launch;
        ensure!(total_tokens > 0 && num_segments > 0 && max_segment_tokens > 0);
        ensure!(num_pages > 0 && block_table_stride > 0);
        let q_expected = total_tokens
            .checked_mul(32 * 64)
            .context("paged hybrid flash query size overflow")?;
        let kv_expected = num_pages
            .checked_mul(8)
            .and_then(|v| v.checked_mul(page_size))
            .and_then(|v| v.checked_mul(64))
            .context("paged hybrid flash KV arena size overflow")?;
        ensure!(
            query.len() >= q_expected,
            "paged hybrid flash query buffer too small"
        );
        ensure!(
            output.len() >= q_expected,
            "paged hybrid flash output buffer too small"
        );
        ensure!(
            key_cache.len() >= kv_expected,
            "paged hybrid flash key cache buffer too small"
        );
        ensure!(
            value_cache.len() >= kv_expected,
            "paged hybrid flash value cache buffer too small"
        );
        ensure!(
            block_tables.len() >= block_table_stride,
            "paged hybrid flash block tables too small"
        );
        ensure!(
            request_slots.len() >= total_tokens,
            "paged hybrid flash request slots too small"
        );
        ensure!(
            position_ids.len() >= total_tokens,
            "paged hybrid flash position_ids too small"
        );
        ensure!(
            segment_offsets.len() > num_segments,
            "paged hybrid flash segment_offsets too small"
        );
        let kernel = match page_size {
            16 => &self.paged_hybrid_flash_ps16,
            32 => &self.paged_hybrid_flash_ps32,
            other => anyhow::bail!("unsupported attention page size {other}"),
        };
        let q_tiles = max_segment_tokens.div_ceil(16);
        let grid_x = u32::try_from(q_tiles.checked_mul(8).context("grid_x overflow")?)?;
        let grid_y = u32::try_from(num_segments)?;
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(kernel.function());
        args.arg(query)
            .arg(key_cache)
            .arg(value_cache)
            .arg(block_tables)
            .arg(request_slots)
            .arg(position_ids)
            .arg(segment_offsets)
            .arg(output)
            .arg(&num_segments)
            .arg(&total_tokens)
            .arg(&num_pages)
            .arg(&block_table_stride);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_paged_hybrid_ragged_flash_lfm2_fp8_e4m3(
        &self,
        stream: &CudaStream,
        launch: PagedHybridFlashFp8Launch<'_>,
    ) -> Result<()> {
        let PagedHybridFlashFp8Launch {
            page_size,
            query,
            key_cache,
            value_cache,
            key_scales,
            value_scales,
            block_tables,
            request_slots,
            position_ids,
            segment_offsets,
            output,
            num_segments,
            max_segment_tokens,
            total_tokens,
            num_pages,
            block_table_stride,
        } = launch;
        ensure!(total_tokens > 0 && num_segments > 0 && max_segment_tokens > 0);
        ensure!(num_pages > 0 && block_table_stride > 0);
        let q_expected = total_tokens
            .checked_mul(32 * 64)
            .context("paged hybrid flash FP8 query size overflow")?;
        let scale_expected = num_pages
            .checked_mul(8)
            .and_then(|v| v.checked_mul(page_size))
            .context("paged hybrid flash FP8 scale size overflow")?;
        let kv_expected = scale_expected
            .checked_mul(64)
            .context("paged hybrid flash FP8 KV arena size overflow")?;
        ensure!(
            query.len() >= q_expected,
            "paged hybrid flash FP8 query buffer too small"
        );
        ensure!(
            output.len() >= q_expected,
            "paged hybrid flash FP8 output buffer too small"
        );
        ensure!(
            key_cache.len() >= kv_expected,
            "paged hybrid flash FP8 key cache buffer too small"
        );
        ensure!(
            value_cache.len() >= kv_expected,
            "paged hybrid flash FP8 value cache buffer too small"
        );
        ensure!(
            key_scales.len() >= scale_expected,
            "paged hybrid flash FP8 key scales too small"
        );
        ensure!(
            value_scales.len() >= scale_expected,
            "paged hybrid flash FP8 value scales too small"
        );
        ensure!(
            block_tables.len() >= block_table_stride,
            "paged hybrid flash FP8 block tables too small"
        );
        ensure!(
            request_slots.len() >= total_tokens,
            "paged hybrid flash FP8 request slots too small"
        );
        ensure!(
            position_ids.len() >= total_tokens,
            "paged hybrid flash FP8 position_ids too small"
        );
        ensure!(
            segment_offsets.len() > num_segments,
            "paged hybrid flash FP8 segment_offsets too small"
        );
        let kernel = match page_size {
            16 => &self.paged_hybrid_fp8_flash_ps16,
            32 => &self.paged_hybrid_fp8_flash_ps32,
            other => anyhow::bail!("unsupported attention page size {other}"),
        };
        let q_tiles = max_segment_tokens.div_ceil(16);
        let grid_x = u32::try_from(q_tiles.checked_mul(8).context("grid_x overflow")?)?;
        let grid_y = u32::try_from(num_segments)?;
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(kernel.function());
        args.arg(query)
            .arg(key_cache)
            .arg(value_cache)
            .arg(key_scales)
            .arg(value_scales)
            .arg(block_tables)
            .arg(request_slots)
            .arg(position_ids)
            .arg(segment_offsets)
            .arg(output)
            .arg(&num_segments)
            .arg(&total_tokens)
            .arg(&num_pages)
            .arg(&block_table_stride);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_hybrid_ragged_lfm2_bf16(
        &self,
        stream: &CudaStream,
        launch: HybridAttentionLaunch<'_>,
    ) -> Result<()> {
        let HybridAttentionLaunch {
            page_size,
            query,
            current_key,
            current_value,
            key_cache,
            value_cache,
            block_tables,
            request_slots,
            position_ids,
            segment_offsets,
            output,
            num_tokens,
            num_pages,
            block_table_stride,
            num_segments,
        } = launch;
        ensure!(num_tokens > 0, "hybrid ragged attention requires tokens");
        ensure!(
            num_segments > 0,
            "hybrid ragged attention requires segments"
        );
        ensure!(
            num_pages > 0,
            "hybrid ragged attention requires cache pages"
        );
        ensure!(block_table_stride > 0, "hybrid block table is empty");
        ensure!(request_slots.len() >= num_tokens, "request slots too small");
        ensure!(position_ids.len() >= num_tokens, "positions too small");
        ensure!(
            segment_offsets.len() > num_segments,
            "segment offsets too small"
        );
        let q_required = num_tokens
            .checked_mul(32 * 64)
            .context("hybrid query size overflow")?;
        let kv_required = num_tokens
            .checked_mul(8 * 64)
            .context("hybrid current KV size overflow")?;
        let cache_required = num_pages
            .checked_mul(8)
            .and_then(|value| value.checked_mul(page_size))
            .and_then(|value| value.checked_mul(64))
            .context("hybrid cache size overflow")?;
        ensure!(
            query.len() >= q_required && output.len() >= q_required,
            "hybrid Q/O storage too small"
        );
        ensure!(
            current_key.len() >= kv_required && current_value.len() >= kv_required,
            "hybrid contiguous KV storage too small"
        );
        ensure!(
            key_cache.len() >= cache_required && value_cache.len() >= cache_required,
            "hybrid paged KV storage too small"
        );
        let kernel = match page_size {
            16 => &self.hybrid_ragged_ps16,
            32 => &self.hybrid_ragged_ps32,
            other => anyhow::bail!("unsupported hybrid attention page size {other}"),
        };
        let blocks = num_tokens.checked_mul(8).context("hybrid grid overflow")?;
        let config = kernel.policy().exact_blocks(blocks)?;
        let mut args = stream.launch_builder(kernel.function());
        args.arg(query)
            .arg(current_key)
            .arg(current_value)
            .arg(key_cache)
            .arg(value_cache)
            .arg(block_tables)
            .arg(request_slots)
            .arg(position_ids)
            .arg(segment_offsets)
            .arg(output)
            .arg(&num_tokens)
            .arg(&num_pages)
            .arg(&block_table_stride)
            .arg(&num_segments);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_hybrid_ragged_lfm2_fp8_e4m3(
        &self,
        stream: &CudaStream,
        launch: HybridAttentionFp8Launch<'_>,
    ) -> Result<()> {
        let HybridAttentionFp8Launch {
            page_size,
            query,
            current_key,
            current_value,
            key_cache,
            value_cache,
            key_scales,
            value_scales,
            block_tables,
            request_slots,
            position_ids,
            segment_offsets,
            output,
            num_tokens,
            num_pages,
            block_table_stride,
            num_segments,
        } = launch;
        ensure!(
            num_tokens > 0,
            "FP8 hybrid ragged attention requires tokens"
        );
        ensure!(
            num_segments > 0,
            "FP8 hybrid ragged attention requires segments"
        );
        ensure!(num_pages > 0, "FP8 hybrid ragged attention requires pages");
        ensure!(
            block_table_stride > 0,
            "FP8 hybrid ragged block table stride must be positive"
        );
        let q_required = num_tokens
            .checked_mul(32 * 64)
            .context("FP8 hybrid query size overflow")?;
        let cur_kv_required = num_tokens
            .checked_mul(8 * 64)
            .context("FP8 hybrid current KV size overflow")?;
        let scale_required = num_pages
            .checked_mul(8)
            .and_then(|value| value.checked_mul(page_size))
            .context("FP8 hybrid scale size overflow")?;
        let cache_required = scale_required
            .checked_mul(64)
            .context("FP8 hybrid cache size overflow")?;
        ensure!(query.len() >= q_required, "FP8 hybrid query too small");
        ensure!(output.len() >= q_required, "FP8 hybrid output too small");
        ensure!(
            current_key.len() >= cur_kv_required && current_value.len() >= cur_kv_required,
            "FP8 hybrid current KV too small"
        );
        ensure!(
            key_cache.len() >= cache_required && value_cache.len() >= cache_required,
            "FP8 hybrid KV cache too small"
        );
        ensure!(
            key_scales.len() >= scale_required && value_scales.len() >= scale_required,
            "FP8 hybrid KV scales too small"
        );
        ensure!(
            request_slots.len() >= num_tokens && position_ids.len() >= num_tokens,
            "FP8 hybrid metadata too small"
        );
        ensure!(
            segment_offsets.len() > num_segments,
            "FP8 hybrid segment offsets too small"
        );
        let kernel = match page_size {
            16 => &self.hybrid_ragged_fp8_ps16,
            32 => &self.hybrid_ragged_fp8_ps32,
            other => anyhow::bail!("unsupported FP8 hybrid attention page size {other}"),
        };
        let blocks = num_tokens
            .checked_mul(8)
            .context("FP8 hybrid grid overflow")?;
        let config = kernel.policy().exact_blocks(blocks)?;
        let mut args = stream.launch_builder(kernel.function());
        args.arg(query)
            .arg(current_key)
            .arg(current_value)
            .arg(key_cache)
            .arg(value_cache)
            .arg(key_scales)
            .arg(value_scales)
            .arg(block_tables)
            .arg(request_slots)
            .arg(position_ids)
            .arg(segment_offsets)
            .arg(output)
            .arg(&num_tokens)
            .arg(&num_pages)
            .arg(&block_table_stride)
            .arg(&num_segments);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) unsafe fn launch_ragged_lfm2_bf16(
        &self,
        stream: &CudaStream,
        launch: RaggedAttentionLaunch<'_>,
    ) -> Result<()> {
        let RaggedAttentionLaunch {
            page_size,
            query,
            key_cache,
            value_cache,
            block_tables,
            request_slots,
            position_ids,
            output,
            num_tokens,
            num_pages,
            block_table_length,
            block_table_stride,
        } = launch;
        ensure!(num_tokens > 0, "ragged attention requires tokens");
        ensure!(num_pages > 0, "ragged attention requires cache pages");
        ensure!(
            block_table_length > 0,
            "ragged block table must not be empty"
        );
        ensure!(
            block_table_stride >= block_table_length,
            "invalid block table stride"
        );
        ensure!(
            request_slots.len() >= num_tokens,
            "request slot storage too small"
        );
        ensure!(
            position_ids.len() >= num_tokens,
            "position storage too small"
        );
        let q_required = num_tokens
            .checked_mul(32 * 64)
            .context("ragged attention query size overflow")?;
        let cache_required = num_pages
            .checked_mul(8)
            .and_then(|value| value.checked_mul(page_size))
            .and_then(|value| value.checked_mul(64))
            .context("ragged attention cache size overflow")?;
        ensure!(
            query.len() >= q_required && output.len() >= q_required,
            "ragged Q/O storage too small"
        );
        ensure!(
            key_cache.len() >= cache_required && value_cache.len() >= cache_required,
            "ragged cache storage too small"
        );
        ensure!(
            block_tables.len() >= block_table_stride,
            "ragged block table storage too small"
        );

        let kernel = match page_size {
            16 => &self.ragged_ps16,
            32 => &self.ragged_ps32,
            other => anyhow::bail!("unsupported ragged attention page size {other}"),
        };
        let blocks = num_tokens.checked_mul(8).context("ragged grid overflow")?;
        let config = kernel.policy().exact_blocks(blocks)?;
        let mut args = stream.launch_builder(kernel.function());
        args.arg(query)
            .arg(key_cache)
            .arg(value_cache)
            .arg(block_tables)
            .arg(request_slots)
            .arg(position_ids)
            .arg(output)
            .arg(&num_tokens)
            .arg(&num_pages)
            .arg(&block_table_length)
            .arg(&block_table_stride);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_prefill_lfm2_bf16(
        &self,
        stream: &CudaStream,
        query: &CudaSlice<bf16>,
        key: &CudaSlice<bf16>,
        value: &CudaSlice<bf16>,
        output: &mut CudaSlice<bf16>,
        num_tokens: usize,
    ) -> Result<()> {
        ensure!(
            num_tokens > 0,
            "prefill attention requires at least one token"
        );
        let query_required = num_tokens
            .checked_mul(32 * 64)
            .context("prefill query size overflow")?;
        let kv_required = num_tokens
            .checked_mul(8 * 64)
            .context("prefill KV size overflow")?;
        ensure!(
            query.len() >= query_required,
            "prefill query storage too small"
        );
        ensure!(key.len() >= kv_required, "prefill key storage too small");
        ensure!(
            value.len() >= kv_required,
            "prefill value storage too small"
        );
        ensure!(
            output.len() >= query_required,
            "prefill output storage too small"
        );
        let query_tiles = num_tokens.div_ceil(2);
        let blocks = query_tiles
            .checked_mul(8)
            .context("prefill attention grid size overflow")?;
        let config = self.prefill.policy().exact_blocks(blocks)?;
        let mut args = stream.launch_builder(self.prefill.function());
        args.arg(query)
            .arg(key)
            .arg(value)
            .arg(output)
            .arg(&num_tokens);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_prefill_flash_lfm2_bf16(
        &self,
        stream: &CudaStream,
        query: &CudaSlice<bf16>,
        key: &CudaSlice<bf16>,
        value: &CudaSlice<bf16>,
        output: &mut CudaSlice<bf16>,
        num_tokens: usize,
    ) -> Result<()> {
        ensure!(
            num_tokens > 0,
            "flash prefill attention requires at least one token"
        );
        let query_required = num_tokens
            .checked_mul(32 * 64)
            .context("flash prefill query size overflow")?;
        let kv_required = num_tokens
            .checked_mul(8 * 64)
            .context("flash prefill KV size overflow")?;
        ensure!(
            query.len() >= query_required,
            "flash prefill query storage too small"
        );
        ensure!(
            key.len() >= kv_required,
            "flash prefill key storage too small"
        );
        ensure!(
            value.len() >= kv_required,
            "flash prefill value storage too small"
        );
        ensure!(
            output.len() >= query_required,
            "flash prefill output storage too small"
        );
        let query_tiles = num_tokens.div_ceil(16);
        let blocks = query_tiles
            .checked_mul(8)
            .context("flash prefill attention grid size overflow")?;
        let config = self.prefill_flash.policy().exact_blocks(blocks)?;
        let mut args = stream.launch_builder(self.prefill_flash.function());
        args.arg(query)
            .arg(key)
            .arg(value)
            .arg(output)
            .arg(&num_tokens);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_segmented_prefill_flash_lfm2_bf16(
        &self,
        launch: SegmentedFlashPrefillLaunch<'_>,
    ) -> Result<()> {
        let SegmentedFlashPrefillLaunch {
            stream,
            query,
            key,
            value,
            segment_offsets,
            output,
            num_segments,
            max_tokens_per_segment,
            total_tokens,
        } = launch;
        ensure!(
            num_segments > 0,
            "segmented flash prefill requires at least one segment"
        );
        ensure!(
            total_tokens > 0,
            "segmented flash prefill requires at least one token"
        );
        let query_required = total_tokens
            .checked_mul(32 * 64)
            .context("segmented flash prefill query size overflow")?;
        let kv_required = total_tokens
            .checked_mul(8 * 64)
            .context("segmented flash prefill KV size overflow")?;
        ensure!(
            query.len() >= query_required,
            "segmented flash prefill query storage too small"
        );
        ensure!(
            key.len() >= kv_required,
            "segmented flash prefill key storage too small"
        );
        ensure!(
            value.len() >= kv_required,
            "segmented flash prefill value storage too small"
        );
        ensure!(
            output.len() >= query_required,
            "segmented flash prefill output storage too small"
        );
        ensure!(
            segment_offsets.len() > num_segments,
            "segmented flash prefill offsets too small"
        );
        let max_q_tiles = max_tokens_per_segment.div_ceil(16);
        let grid_x = u32::try_from(
            max_q_tiles
                .checked_mul(8)
                .context("segmented flash prefill grid_x overflow")?,
        )?;
        let grid_y =
            u32::try_from(num_segments).context("segmented flash prefill grid_y overflow")?;
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(self.segmented_prefill_flash.function());
        args.arg(query)
            .arg(key)
            .arg(value)
            .arg(segment_offsets)
            .arg(output)
            .arg(&num_segments)
            .arg(&total_tokens);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) unsafe fn launch_lfm2_bf16(
        &self,
        stream: &CudaStream,
        launch: PagedAttentionLaunch<'_>,
    ) -> Result<()> {
        let PagedAttentionLaunch {
            page_size,
            query,
            key_cache,
            value_cache,
            block_table,
            position_ids,
            output,
            num_tokens,
            num_pages,
        } = launch;
        ensure!(num_tokens > 0, "attention requires at least one token");
        ensure!(num_pages > 0, "attention requires at least one cache page");
        ensure!(
            !block_table.is_empty(),
            "attention block table must not be empty"
        );
        let q_required = num_tokens
            .checked_mul(32 * 64)
            .context("attention query size overflow")?;
        let cache_required = num_pages
            .checked_mul(8)
            .and_then(|value| value.checked_mul(page_size))
            .and_then(|value| value.checked_mul(64))
            .context("attention cache size overflow")?;
        ensure!(
            query.len() >= q_required,
            "attention query storage too small"
        );
        ensure!(
            output.len() >= q_required,
            "attention output storage too small"
        );
        ensure!(
            key_cache.len() >= cache_required,
            "attention K cache storage too small"
        );
        ensure!(
            value_cache.len() >= cache_required,
            "attention V cache storage too small"
        );
        ensure!(
            position_ids.len() >= num_tokens,
            "attention position storage too small"
        );

        let kernel = match page_size {
            16 => &self.ps16,
            32 => &self.ps32,
            other => anyhow::bail!("unsupported attention page size {other}"),
        };
        let blocks = num_tokens
            .checked_mul(8)
            .context("attention grid size overflow")?;
        let config = kernel.policy().exact_blocks(blocks)?;
        let mut args = stream.launch_builder(kernel.function());
        let block_table_length = block_table.len();
        args.arg(query)
            .arg(key_cache)
            .arg(value_cache)
            .arg(block_table)
            .arg(position_ids)
            .arg(output)
            .arg(&num_tokens)
            .arg(&num_pages)
            .arg(&block_table_length);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }
}
