use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{CudaModule, CudaSlice, CudaStream, CudaView, PushKernelArg};
use half::bf16;

use crate::cuda::{launch::KernelLaunch, module::load_function};

use super::kernel_set::KernelSet;

const MAX_BLOCK_SIZE: u32 = 256;

pub(crate) struct Fp8QuantizeKernels {
    quantize_bf16_e4m3: KernelLaunch,
    absmax_bf16_reduce: KernelLaunch,
    quantize_bf16_e4m3_dynamic: KernelLaunch,
    quantize_bf16_mxfp8_vec32: KernelLaunch,
}

impl KernelSet for Fp8QuantizeKernels {
    const MODULE_NAME: &'static str = "fp8_quantize";
    const PTX: &'static str = include_str!(concat!(env!("OUT_DIR"), "/fp8_quantize.ptx"));

    fn from_module(module: Arc<CudaModule>) -> Result<Self> {
        let q = load_function(&module, Self::MODULE_NAME, "quantize_bf16_e4m3")?;
        let amax = load_function(&module, Self::MODULE_NAME, "absmax_bf16_reduce")?;
        let q_dyn = load_function(&module, Self::MODULE_NAME, "quantize_bf16_e4m3_dynamic")?;
        let q_mx = load_function(&module, Self::MODULE_NAME, "quantize_bf16_mxfp8_vec32")?;

        Ok(Self {
            quantize_bf16_e4m3: KernelLaunch::new(q, MAX_BLOCK_SIZE)?,
            absmax_bf16_reduce: KernelLaunch::new(amax, MAX_BLOCK_SIZE)?,
            quantize_bf16_e4m3_dynamic: KernelLaunch::new(q_dyn, MAX_BLOCK_SIZE)?,
            quantize_bf16_mxfp8_vec32: KernelLaunch::new_with_multiple(q_mx, MAX_BLOCK_SIZE, 32)?,
        })
    }
}

pub(crate) fn mxfp8_scale_storage_len(outer: usize, inner: usize) -> Result<usize> {
    ensure!(outer > 0, "MXFP8 outer dimension must be positive");
    ensure!(
        inner > 0 && inner.is_multiple_of(32),
        "MXFP8 inner dimension must be divisible by 32, got {inner}"
    );
    let outer_tiles = outer.div_ceil(128);
    let inner_tiles = inner.div_ceil(128);
    outer_tiles
        .checked_mul(inner_tiles)
        .and_then(|tiles| tiles.checked_mul(512))
        .context("MXFP8 scale storage overflow")
}

impl Fp8QuantizeKernels {
    pub(crate) unsafe fn launch_bf16_e4m3(
        &self,
        stream: &CudaStream,
        input: &CudaSlice<bf16>,
        output: &mut CudaSlice<u8>,
        numel: usize,
        scale: f32,
    ) -> Result<()> {
        ensure!(numel > 0, "FP8 quantization requires at least one element");
        ensure!(
            input.len() >= numel,
            "FP8 quantization input storage too small"
        );
        ensure!(
            output.len() >= numel,
            "FP8 quantization output storage too small"
        );
        ensure!(
            scale.is_finite() && scale > 0.0,
            "invalid FP8 quantization scale"
        );

        let work_items = numel.div_ceil(8).max(1);
        let config = self
            .quantize_bf16_e4m3
            .policy()
            .for_work_items(work_items)?;
        let mut args = stream.launch_builder(self.quantize_bf16_e4m3.function());
        args.arg(input).arg(output).arg(&numel).arg(&scale);

        unsafe {
            args.launch(config)?;
        }

        Ok(())
    }

    pub(crate) unsafe fn launch_bf16_e4m3_view(
        &self,
        stream: &CudaStream,
        input: &CudaView<'_, bf16>,
        output: &mut CudaSlice<u8>,
        numel: usize,
        scale: f32,
    ) -> Result<()> {
        ensure!(numel > 0, "FP8 quantization requires at least one element");
        ensure!(input.len() >= numel, "FP8 input view is too small");
        ensure!(
            output.len() >= numel,
            "FP8 quantization output is too small"
        );
        ensure!(
            scale.is_finite() && scale > 0.0,
            "invalid FP8 quantization scale"
        );
        let work_items = numel.div_ceil(8).max(1);
        let config = self
            .quantize_bf16_e4m3
            .policy()
            .for_work_items(work_items)?;
        let mut args = stream.launch_builder(self.quantize_bf16_e4m3.function());
        args.arg(input).arg(output).arg(&numel).arg(&scale);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    /// Dynamic GPU-side tensorwide E4M3 quantization (zero CPU-GPU sync).
    /// Writes the computed dequantization multiplier (`amax / 448.0`) to `dequant_scale_out[0]`.
    pub(crate) unsafe fn launch_bf16_e4m3_dynamic(
        &self,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<bf16>,
        output: &mut CudaSlice<u8>,
        amax_scratch: &mut CudaSlice<u32>,
        dequant_scale_out: &mut CudaSlice<f32>,
        numel: usize,
    ) -> Result<()> {
        ensure!(numel > 0, "dynamic FP8 quantization requires numel > 0");
        ensure!(input.len() >= numel, "dynamic FP8 input too small");
        ensure!(output.len() >= numel, "dynamic FP8 output too small");
        ensure!(!amax_scratch.is_empty(), "dynamic FP8 amax scratch empty");
        ensure!(
            !dequant_scale_out.is_empty(),
            "dynamic FP8 dequant_scale_out empty"
        );

        {
            let mut amax_view = amax_scratch
                .try_slice_mut(0..1)
                .context("invalid amax scratch slice")?;
            stream
                .memset_zeros(&mut amax_view)
                .context("failed to zero dynamic FP8 amax scratch")?;
        }

        let work_items = numel.div_ceil(8).max(1);
        let red_cfg = self
            .absmax_bf16_reduce
            .policy()
            .for_work_items(work_items)?;
        {
            let mut args = stream.launch_builder(self.absmax_bf16_reduce.function());
            args.arg(input).arg(&mut *amax_scratch).arg(&numel);
            unsafe {
                args.launch(red_cfg)?;
            }
        }
        let quant_cfg = self
            .quantize_bf16_e4m3_dynamic
            .policy()
            .for_work_items(work_items)?;
        {
            let mut args = stream.launch_builder(self.quantize_bf16_e4m3_dynamic.function());
            args.arg(input)
                .arg(output)
                .arg(&*amax_scratch)
                .arg(dequant_scale_out)
                .arg(&numel);
            unsafe {
                args.launch(quant_cfg)?;
            }
        }
        Ok(())
    }

    /// Native Blackwell MXFP8 Block-32 quantization with 128x4 swizzled UE8M0 scale storage.
    #[allow(dead_code)]
    pub(crate) unsafe fn launch_bf16_mxfp8_vec32(
        &self,
        stream: &CudaStream,
        input: &CudaSlice<bf16>,
        output: &mut CudaSlice<u8>,
        scales: &mut CudaSlice<u8>,
        outer: usize,
        inner: usize,
    ) -> Result<()> {
        let elements = outer.checked_mul(inner).context("MXFP8 size overflow")?;
        let scale_len = mxfp8_scale_storage_len(outer, inner)?;
        ensure!(input.len() >= elements, "MXFP8 input storage too small");
        ensure!(output.len() >= elements, "MXFP8 output storage too small");
        ensure!(scales.len() >= scale_len, "MXFP8 scale storage too small");

        let logical_warps = outer
            .checked_mul(inner / 32)
            .context("MXFP8 warp count overflow")?;
        let warps_per_block = (self.quantize_bf16_mxfp8_vec32.policy().block_size() as usize) / 32;
        ensure!(warps_per_block > 0, "MXFP8 launch has no complete warp");
        let blocks = logical_warps.div_ceil(warps_per_block);
        let config = self
            .quantize_bf16_mxfp8_vec32
            .policy()
            .exact_blocks(blocks)?;
        let mut args = stream.launch_builder(self.quantize_bf16_mxfp8_vec32.function());
        args.arg(input)
            .arg(output)
            .arg(scales)
            .arg(&outer)
            .arg(&inner)
            .arg(&scale_len);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }
}
