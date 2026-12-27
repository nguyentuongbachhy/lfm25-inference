#![allow(dead_code)]

use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use half::bf16;

use crate::cuda::module::load_function;

use super::kernel_set::KernelSet;

pub(crate) struct GptqQuantizeKernels {
    accumulate_hessian: CudaFunction,
    extract_diag: CudaFunction,
    finalize_and_damp: CudaFunction,
    chol_diag_panel: CudaFunction,
    chol_trsm_panel: CudaFunction,
    chol_syrk_trailing: CudaFunction,
    invert_lower_tri: CudaFunction,
    form_hinv: CudaFunction,
    transpose_lower_to_upper: CudaFunction,
    bf16_to_f32: CudaFunction,
    quantize_block_128: CudaFunction,
    trailing_update: CudaFunction,
}

impl KernelSet for GptqQuantizeKernels {
    const MODULE_NAME: &'static str = "gptq_quantize";
    const PTX: &'static str = include_str!(concat!(env!("OUT_DIR"), "/gptq_quantize.ptx"));

    fn from_module(module: Arc<CudaModule>) -> Result<Self> {
        let m = Self::MODULE_NAME;
        Ok(Self {
            accumulate_hessian: load_function(&module, m, "gptq_accumulate_hessian_bf16_f32")?,
            extract_diag: load_function(&module, m, "gptq_extract_diag_f32")?,
            finalize_and_damp: load_function(&module, m, "gptq_finalize_and_damp_hessian")?,
            chol_diag_panel: load_function(&module, m, "gptq_chol_diag_panel")?,
            chol_trsm_panel: load_function(&module, m, "gptq_chol_trsm_panel")?,
            chol_syrk_trailing: load_function(&module, m, "gptq_chol_syrk_trailing")?,
            invert_lower_tri: load_function(&module, m, "gptq_invert_lower_tri_blocked")?,
            form_hinv: load_function(&module, m, "gptq_form_hinv_from_linv")?,
            transpose_lower_to_upper: load_function(&module, m, "gptq_transpose_lower_to_upper")?,
            bf16_to_f32: load_function(&module, m, "gptq_bf16_to_f32_matrix")?,
            quantize_block_128: load_function(&module, m, "gptq_quantize_block_128")?,
            trailing_update: load_function(&module, m, "gptq_trailing_update")?,
        })
    }
}

impl GptqQuantizeKernels {
    pub(crate) unsafe fn launch_accumulate_hessian(
        &self,
        stream: &CudaStream,
        x: &CudaSlice<bf16>,
        h: &mut CudaSlice<f32>,
        t_rows: usize,
        k_dim: usize,
    ) -> Result<()> {
        ensure!(
            t_rows > 0 && k_dim > 0,
            "GPTQ Hessian dims must be positive"
        );
        ensure!(x.len() >= t_rows * k_dim, "GPTQ X buffer too small");
        ensure!(h.len() >= k_dim * k_dim, "GPTQ H buffer too small");
        let t_i32 = i32::try_from(t_rows)?;
        let k_i32 = i32::try_from(k_dim)?;
        let tiles = u32::try_from(k_dim.div_ceil(32))?;
        let cfg = LaunchConfig {
            grid_dim: (tiles, tiles, 1),
            block_dim: (32, 32, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.accumulate_hessian);
        args.arg(x).arg(h).arg(&t_i32).arg(&k_i32);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_extract_diag(
        &self,
        stream: &CudaStream,
        h: &CudaSlice<f32>,
        diag_out: &mut CudaSlice<f32>,
        k_dim: usize,
    ) -> Result<()> {
        let k_i32 = i32::try_from(k_dim)?;
        let blocks = u32::try_from(k_dim.div_ceil(256))?;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.extract_diag);
        args.arg(h).arg(diag_out).arg(&k_i32);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_finalize_and_damp(
        &self,
        stream: &CudaStream,
        h_raw: &CudaSlice<f32>,
        h_out: &mut CudaSlice<f32>,
        h_diag_out: &mut CudaSlice<f32>,
        k_dim: usize,
        scale: f32,
        damp_add: f32,
    ) -> Result<()> {
        let k_i32 = i32::try_from(k_dim)?;
        let blocks = u32::try_from(k_dim.div_ceil(16))?;
        let cfg = LaunchConfig {
            grid_dim: (blocks, blocks, 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.finalize_and_damp);
        args.arg(h_raw)
            .arg(h_out)
            .arg(h_diag_out)
            .arg(&k_i32)
            .arg(&scale)
            .arg(&damp_add);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_cholesky_in_place(
        &self,
        stream: &CudaStream,
        a: &mut CudaSlice<f32>,
        k_dim: usize,
        status: &mut CudaSlice<i32>,
    ) -> Result<()> {
        const B: usize = 32;
        let n_i32 = i32::try_from(k_dim)?;
        let mut j0 = 0usize;
        while j0 < k_dim {
            let b = B.min(k_dim - j0);
            let j0_i32 = i32::try_from(j0)?;
            let b_i32 = i32::try_from(b)?;

            {
                let cfg = LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args = stream.launch_builder(&self.chol_diag_panel);
                args.arg(&mut *a)
                    .arg(&n_i32)
                    .arg(&j0_i32)
                    .arg(&b_i32)
                    .arg(&mut *status);
                unsafe {
                    args.launch(cfg)?;
                }
            }

            let rem = k_dim - (j0 + b);
            if rem > 0 {
                {
                    let cfg = LaunchConfig {
                        grid_dim: (u32::try_from(rem.div_ceil(256))?, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args = stream.launch_builder(&self.chol_trsm_panel);
                    args.arg(&mut *a).arg(&n_i32).arg(&j0_i32).arg(&b_i32);
                    unsafe {
                        args.launch(cfg)?;
                    }
                }
                {
                    let tiles = u32::try_from(rem.div_ceil(32))?;
                    let cfg = LaunchConfig {
                        grid_dim: (tiles, tiles, 1),
                        block_dim: (32, 32, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut args = stream.launch_builder(&self.chol_syrk_trailing);
                    args.arg(&mut *a).arg(&n_i32).arg(&j0_i32).arg(&b_i32);
                    unsafe {
                        args.launch(cfg)?;
                    }
                }
            }
            j0 += B;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_invert_lower_tri(
        &self,
        stream: &CudaStream,
        l: &CudaSlice<f32>,
        linv: &mut CudaSlice<f32>,
        k_dim: usize,
    ) -> Result<()> {
        let n_i32 = i32::try_from(k_dim)?;
        let blocks = u32::try_from(k_dim.div_ceil(128))?;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.invert_lower_tri);
        args.arg(l).arg(linv).arg(&n_i32);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_form_hinv(
        &self,
        stream: &CudaStream,
        linv: &CudaSlice<f32>,
        hinv: &mut CudaSlice<f32>,
        k_dim: usize,
    ) -> Result<()> {
        let n_i32 = i32::try_from(k_dim)?;
        let tiles = u32::try_from(k_dim.div_ceil(32))?;
        let cfg = LaunchConfig {
            grid_dim: (tiles, tiles, 1),
            block_dim: (32, 32, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.form_hinv);
        args.arg(linv).arg(hinv).arg(&n_i32);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_transpose_lower_to_upper(
        &self,
        stream: &CudaStream,
        l_in: &CudaSlice<f32>,
        u_out: &mut CudaSlice<f32>,
        k_dim: usize,
    ) -> Result<()> {
        let n_i32 = i32::try_from(k_dim)?;
        let blocks = u32::try_from(k_dim.div_ceil(16))?;
        let cfg = LaunchConfig {
            grid_dim: (blocks, blocks, 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.transpose_lower_to_upper);
        args.arg(l_in).arg(u_out).arg(&n_i32);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    pub(crate) unsafe fn launch_bf16_to_f32(
        &self,
        stream: &CudaStream,
        src: &CudaSlice<bf16>,
        dst: &mut CudaSlice<f32>,
        numel: usize,
    ) -> Result<()> {
        let blocks =
            u32::try_from(numel.div_ceil(256)).context("GPTQ bf16_to_f32 grid overflow")?;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.bf16_to_f32);
        args.arg(src).arg(dst).arg(&numel);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_quantize_gptq_w4_asym(
        &self,
        stream: &CudaStream,
        w_f32: &mut CudaSlice<f32>,
        u_hinv: &CudaSlice<f32>,
        h_diag: &CudaSlice<f32>,
        err_block: &mut CudaSlice<f32>,
        packed_out: &mut CudaSlice<u32>,
        sz_out: &mut CudaSlice<u32>,
        n_rows: usize,
        k_dim: usize,
        group_size: usize,
        clip_steps: usize,
    ) -> Result<()> {
        ensure!(
            matches!(group_size, 32 | 64 | 128),
            "GPTQ W4 group_size must be 32, 64, or 128, got {group_size}"
        );
        ensure!(
            k_dim > 0 && k_dim.is_multiple_of(128),
            "GPTQ W4 K={k_dim} must be a positive multiple of 128"
        );
        let n_i32 = i32::try_from(n_rows)?;
        let k_i32 = i32::try_from(k_dim)?;
        let g_i32 = i32::try_from(group_size)?;
        let clip_i32 = i32::try_from(clip_steps)?;
        let row_blocks = u32::try_from(n_rows.div_ceil(256))?;

        let mut j0 = 0usize;
        while j0 < k_dim {
            let b = 128usize.min(k_dim - j0);
            let j0_i32 = i32::try_from(j0)?;
            let b_i32 = i32::try_from(b)?;
            {
                let cfg = LaunchConfig {
                    grid_dim: (row_blocks, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args = stream.launch_builder(&self.quantize_block_128);
                args.arg(&mut *w_f32)
                    .arg(u_hinv)
                    .arg(h_diag)
                    .arg(&mut *err_block)
                    .arg(&mut *packed_out)
                    .arg(&mut *sz_out)
                    .arg(&n_i32)
                    .arg(&k_i32)
                    .arg(&j0_i32)
                    .arg(&b_i32)
                    .arg(&g_i32)
                    .arg(&clip_i32);
                unsafe {
                    args.launch(cfg)?;
                }
            }
            let rem = k_dim - (j0 + b);
            if rem > 0 {
                let cfg = LaunchConfig {
                    grid_dim: (
                        u32::try_from(rem.div_ceil(32))?,
                        u32::try_from(n_rows.div_ceil(32))?,
                        1,
                    ),
                    block_dim: (32, 32, 1),
                    shared_mem_bytes: 0,
                };
                let mut args = stream.launch_builder(&self.trailing_update);
                args.arg(&mut *w_f32)
                    .arg(&*err_block)
                    .arg(u_hinv)
                    .arg(&n_i32)
                    .arg(&k_i32)
                    .arg(&j0_i32)
                    .arg(&b_i32);
                unsafe {
                    args.launch(cfg)?;
                }
            }
            j0 += 128;
        }
        Ok(())
    }
}
