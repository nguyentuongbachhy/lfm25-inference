use std::sync::Arc;

use anyhow::{Result, ensure};
use cudarc::driver::{CudaModule, CudaSlice, CudaStream, PushKernelArg};
use half::bf16;

use crate::cuda::{launch::KernelLaunch, module::load_function};

use super::kernel_set::KernelSet;

const MAX_BLOCK_SIZE: u32 = 256;
const VECTOR_WIDTH: usize = 2;

pub(crate) struct SiluMulKernels {
    silu_mul_packed_bf16: KernelLaunch,
    silu_mul_packed_bf16_to_e4m3: KernelLaunch,
    silu_mul_packed_bf16_to_mxfp8_vec32: KernelLaunch,
}

impl KernelSet for SiluMulKernels {
    const MODULE_NAME: &'static str = "silu_mul";
    const PTX: &'static str = include_str!(concat!(env!("OUT_DIR"), "/silu_mul.ptx"));

    fn from_module(module: Arc<CudaModule>) -> Result<Self> {
        let silu_mul_packed_bf16 =
            load_function(&module, Self::MODULE_NAME, "silu_mul_packed_bf16")?;
        let silu_mul_packed_bf16_to_e4m3 =
            load_function(&module, Self::MODULE_NAME, "silu_mul_packed_bf16_to_e4m3")?;
        let silu_mul_packed_bf16_to_mxfp8_vec32 = load_function(
            &module,
            Self::MODULE_NAME,
            "silu_mul_packed_bf16_to_mxfp8_vec32",
        )?;
        Ok(Self {
            silu_mul_packed_bf16: KernelLaunch::new(silu_mul_packed_bf16, MAX_BLOCK_SIZE)?,
            silu_mul_packed_bf16_to_e4m3: KernelLaunch::new(
                silu_mul_packed_bf16_to_e4m3,
                MAX_BLOCK_SIZE,
            )?,
            silu_mul_packed_bf16_to_mxfp8_vec32: KernelLaunch::new_with_multiple(
                silu_mul_packed_bf16_to_mxfp8_vec32,
                MAX_BLOCK_SIZE,
                32,
            )?,
        })
    }
}

impl SiluMulKernels {
    pub(crate) unsafe fn launch_packed_bf16(
        &self,
        stream: &CudaStream,
        packed: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        rows: usize,
        intermediate_size: usize,
    ) -> Result<()> {
        ensure!(
            rows > 0 && intermediate_size > 0,
            "packed silu_mul requires non-empty dimensions"
        );
        let output_elements = rows
            .checked_mul(intermediate_size)
            .ok_or_else(|| anyhow::anyhow!("packed silu_mul output size overflow"))?;
        let packed_elements = output_elements
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("packed silu_mul input size overflow"))?;
        ensure!(
            packed.len() >= packed_elements,
            "packed silu_mul input storage too small"
        );
        ensure!(
            out.len() >= output_elements,
            "packed silu_mul output storage too small"
        );
        let work_items = output_elements.div_ceil(VECTOR_WIDTH).max(1);
        let config = self
            .silu_mul_packed_bf16
            .policy()
            .for_work_items(work_items)?;
        let mut args = stream.launch_builder(self.silu_mul_packed_bf16.function());
        args.arg(packed).arg(out).arg(&rows).arg(&intermediate_size);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_packed_bf16_to_e4m3(
        &self,
        stream: &CudaStream,
        packed: &CudaSlice<bf16>,
        out: &mut CudaSlice<u8>,
        rows: usize,
        intermediate_size: usize,
        scale: f32,
    ) -> Result<()> {
        ensure!(
            rows > 0 && intermediate_size > 0,
            "packed silu_mul FP8 fusion requires non-empty dimensions"
        );
        ensure!(
            scale.is_finite() && scale > 0.0,
            "packed silu_mul FP8 fusion requires a finite positive scale"
        );
        let output_elements = rows
            .checked_mul(intermediate_size)
            .ok_or_else(|| anyhow::anyhow!("packed silu_mul FP8 output size overflow"))?;
        let packed_elements = output_elements
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("packed silu_mul FP8 input size overflow"))?;
        ensure!(
            packed.len() >= packed_elements,
            "packed silu_mul FP8 input storage too small"
        );
        ensure!(
            out.len() >= output_elements,
            "packed silu_mul FP8 output storage too small"
        );
        let work_items = output_elements.div_ceil(VECTOR_WIDTH).max(1);
        let config = self
            .silu_mul_packed_bf16_to_e4m3
            .policy()
            .for_work_items(work_items)?;
        let mut args = stream.launch_builder(self.silu_mul_packed_bf16_to_e4m3.function());
        args.arg(packed)
            .arg(out)
            .arg(&rows)
            .arg(&intermediate_size)
            .arg(&scale);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_packed_bf16_to_mxfp8_vec32(
        &self,
        stream: &CudaStream,
        packed: &CudaSlice<bf16>,
        out: &mut CudaSlice<u8>,
        scales: &mut CudaSlice<u8>,
        rows: usize,
        intermediate_size: usize,
    ) -> Result<()> {
        ensure!(
            rows > 0 && intermediate_size > 0 && intermediate_size.is_multiple_of(32),
            "packed silu_mul MXFP8 fusion requires intermediate_size divisible by 32"
        );
        let output_elements = rows
            .checked_mul(intermediate_size)
            .ok_or_else(|| anyhow::anyhow!("packed silu_mul MXFP8 output overflow"))?;
        let packed_elements = output_elements
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("packed silu_mul MXFP8 input overflow"))?;
        let scale_len = crate::cuda::mxfp8_scale_storage_len(rows, intermediate_size)?;
        ensure!(packed.len() >= packed_elements);
        ensure!(out.len() >= output_elements);
        ensure!(scales.len() >= scale_len);
        let logical_warps = rows
            .checked_mul(intermediate_size / 32)
            .ok_or_else(|| anyhow::anyhow!("packed silu_mul MXFP8 warp overflow"))?;
        let warps_per_block = (self
            .silu_mul_packed_bf16_to_mxfp8_vec32
            .policy()
            .block_size() as usize)
            / 32;
        let blocks = logical_warps.div_ceil(warps_per_block);
        let config = self
            .silu_mul_packed_bf16_to_mxfp8_vec32
            .policy()
            .exact_blocks(blocks)?;
        let mut args = stream.launch_builder(self.silu_mul_packed_bf16_to_mxfp8_vec32.function());
        args.arg(packed)
            .arg(out)
            .arg(scales)
            .arg(&rows)
            .arg(&intermediate_size)
            .arg(&scale_len);
        unsafe {
            args.launch(config)?;
        }
        Ok(())
    }
}
