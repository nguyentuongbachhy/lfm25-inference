use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{CudaModule, CudaSlice, CudaStream, PushKernelArg};
use half::bf16;

use crate::cuda::{launch::KernelLaunch, module::load_function};

use super::kernel_set::KernelSet;

const MAX_BLOCK_SIZE: u32 = 256;
const ARGMAX_ATOMIC_BLOCKS_PER_ROW: usize = 32;
const ARGMAX_ATOMIC_MAX_COLUMNS: usize = 65_536;

pub(crate) struct SamplingKernels {
    argmax: KernelLaunch,
    argmax_rows: KernelLaunch,
    argmax_rows_atomic_stage1: KernelLaunch,
    argmax_rows_atomic_decode: KernelLaunch,
    apply_logit_mask: KernelLaunch,
    sample_rows: KernelLaunch,
}

impl KernelSet for SamplingKernels {
    const MODULE_NAME: &'static str = "sampling";
    const PTX: &'static str = include_str!(concat!(env!("OUT_DIR"), "/sampling.ptx"));

    fn from_module(module: Arc<CudaModule>) -> Result<Self> {
        let argmax = load_function(&module, Self::MODULE_NAME, "argmax_bf16")?;
        let argmax_rows = load_function(&module, Self::MODULE_NAME, "argmax_rows_bf16")?;
        let argmax_rows_atomic_stage1 =
            load_function(&module, Self::MODULE_NAME, "argmax_rows_bf16_atomic_stage1")?;
        let argmax_rows_atomic_decode =
            load_function(&module, Self::MODULE_NAME, "argmax_rows_bf16_atomic_decode")?;
        let apply_logit_mask = load_function(&module, Self::MODULE_NAME, "apply_logit_mask_bf16")?;
        let sample_rows = load_function(&module, Self::MODULE_NAME, "sample_rows_bf16")?;

        Ok(Self {
            argmax: KernelLaunch::new(argmax, MAX_BLOCK_SIZE)?,
            argmax_rows: KernelLaunch::new(argmax_rows, MAX_BLOCK_SIZE)?,
            argmax_rows_atomic_stage1: KernelLaunch::new(
                argmax_rows_atomic_stage1,
                MAX_BLOCK_SIZE,
            )?,
            argmax_rows_atomic_decode: KernelLaunch::new(
                argmax_rows_atomic_decode,
                MAX_BLOCK_SIZE,
            )?,
            apply_logit_mask: KernelLaunch::new(apply_logit_mask, MAX_BLOCK_SIZE)?,
            sample_rows: KernelLaunch::new(sample_rows, MAX_BLOCK_SIZE)?,
        })
    }
}

impl SamplingKernels {
    pub(crate) unsafe fn launch_argmax_rows_bf16(
        &self,
        stream: &CudaStream,
        input: &CudaSlice<bf16>,
        output: &mut CudaSlice<u32>,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        ensure!(rows > 0 && columns > 0, "batched argmax shape is empty");
        let required = rows
            .checked_mul(columns)
            .ok_or_else(|| anyhow::anyhow!("batched argmax size overflow"))?;
        ensure!(input.len() >= required, "batched argmax input too small");
        ensure!(output.len() >= rows, "batched argmax output too small");
        let config = self.argmax_rows.policy().exact_blocks(rows)?;
        let mut args = stream.launch_builder(self.argmax_rows.function());
        args.arg(input).arg(output).arg(&rows).arg(&columns);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_argmax_rows_bf16_atomic(
        &self,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<bf16>,
        output: &mut CudaSlice<u32>,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        ensure!(rows > 0 && columns > 0, "atomic argmax shape is empty");
        ensure!(
            columns <= ARGMAX_ATOMIC_MAX_COLUMNS,
            "atomic argmax requires columns <= {ARGMAX_ATOMIC_MAX_COLUMNS}, got {columns}"
        );
        let required = rows
            .checked_mul(columns)
            .ok_or_else(|| anyhow::anyhow!("atomic argmax input size overflow"))?;
        ensure!(input.len() >= required, "atomic argmax input too small");
        ensure!(output.len() >= rows, "atomic argmax output too small");

        stream.memset_zeros(&mut *output)?;

        let stage1_blocks = rows
            .checked_mul(ARGMAX_ATOMIC_BLOCKS_PER_ROW)
            .ok_or_else(|| anyhow::anyhow!("atomic argmax grid size overflow"))?;
        let stage1_config = self
            .argmax_rows_atomic_stage1
            .policy()
            .exact_blocks(stage1_blocks)?;
        let mut stage1 = stream.launch_builder(self.argmax_rows_atomic_stage1.function());
        stage1.arg(input).arg(&mut *output).arg(&rows).arg(&columns);
        unsafe {
            stage1.launch(stage1_config)?;
        }

        let stage2_blocks = rows.div_ceil(MAX_BLOCK_SIZE as usize);
        let stage2_config = self
            .argmax_rows_atomic_decode
            .policy()
            .exact_blocks(stage2_blocks)?;
        let mut stage2 = stream.launch_builder(self.argmax_rows_atomic_decode.function());
        stage2.arg(&mut *output).arg(&rows);
        unsafe {
            stage2.launch(stage2_config)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_argmax_bf16(
        &self,
        stream: &CudaStream,
        input: &CudaSlice<bf16>,
        output: &mut CudaSlice<u32>,
        numel: usize,
    ) -> Result<()> {
        ensure!(numel > 0, "argmax requires a non-empty input");
        ensure!(
            numel <= u32::MAX as usize,
            "argmax input exceeds u32 index range"
        );
        ensure!(input.len() >= numel, "argmax input storage too small");
        ensure!(!output.is_empty(), "argmax output storage is empty");
        let config = self.argmax.policy().exact_blocks(1)?;
        let mut args = stream.launch_builder(self.argmax.function());
        args.arg(input).arg(output).arg(&numel);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_apply_logit_mask_bf16(
        &self,
        stream: &CudaStream,
        logits: &mut CudaSlice<bf16>,
        bitmasks: &CudaSlice<u32>,
        row_has_mask: &CudaSlice<u8>,
        rows: usize,
        columns: usize,
        mask_words_per_row: usize,
    ) -> Result<()> {
        ensure!(rows > 0 && columns > 0, "logit mask shape is empty");
        ensure!(
            mask_words_per_row >= columns.div_ceil(32),
            "logit mask words per row too small"
        );
        let expected_logits = rows
            .checked_mul(columns)
            .context("logit mask rows * columns overflow")?;
        let expected_masks = rows
            .checked_mul(mask_words_per_row)
            .context("logit mask rows * mask_words_per_row overflow")?;
        ensure!(
            logits.len() >= expected_logits,
            "logit mask logits too small"
        );
        ensure!(
            bitmasks.len() >= expected_masks,
            "logit mask bitmask buffer too small"
        );
        ensure!(row_has_mask.len() >= rows, "row_has_mask too small");
        let grid_x = u32::try_from(columns.div_ceil(MAX_BLOCK_SIZE as usize))?;
        let grid_y = u32::try_from(rows)?;
        let config = cudarc::driver::LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (MAX_BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(self.apply_logit_mask.function());
        args.arg(logits)
            .arg(bitmasks)
            .arg(row_has_mask)
            .arg(&rows)
            .arg(&columns)
            .arg(&mask_words_per_row);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_sample_rows_bf16(
        &self,
        stream: &CudaStream,
        logits: &CudaSlice<bf16>,
        temperatures: &CudaSlice<f32>,
        top_ks: &CudaSlice<u32>,
        top_ps: &CudaSlice<f32>,
        rep_penalties: &CudaSlice<f32>,
        history_tokens: &CudaSlice<u32>,
        history_offsets: &CudaSlice<u32>,
        rng_states: &mut CudaSlice<u64>,
        output: &mut CudaSlice<u32>,
        rows: usize,
        columns: usize,
    ) -> Result<()> {
        ensure!(rows > 0 && columns > 0, "batched sampling shape is empty");
        ensure!(
            columns <= ARGMAX_ATOMIC_MAX_COLUMNS,
            "GPU sampling requires vocab <= {ARGMAX_ATOMIC_MAX_COLUMNS}, got {columns}"
        );
        let expected_logits = rows
            .checked_mul(columns)
            .context("sampling rows * columns overflow")?;
        ensure!(logits.len() >= expected_logits, "sampling logits too small");
        ensure!(temperatures.len() >= rows, "temperatures too small");
        ensure!(top_ks.len() >= rows, "top_ks too small");
        ensure!(top_ps.len() >= rows, "top_ps too small");
        ensure!(rep_penalties.len() >= rows, "rep_penalties too small");
        ensure!(history_offsets.len() > rows, "history_offsets too small");
        ensure!(rng_states.len() >= rows, "rng_states too small");
        ensure!(output.len() >= rows, "sampling output too small");
        let config = self.sample_rows.policy().exact_blocks(rows)?;
        let mut args = stream.launch_builder(self.sample_rows.function());
        args.arg(logits)
            .arg(temperatures)
            .arg(top_ks)
            .arg(top_ps)
            .arg(rep_penalties)
            .arg(history_tokens)
            .arg(history_offsets)
            .arg(rng_states)
            .arg(output)
            .arg(&rows)
            .arg(&columns);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }
}
