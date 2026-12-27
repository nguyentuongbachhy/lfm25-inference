#![allow(dead_code)]

use std::sync::Arc;

use anyhow::{Context as _, Result, ensure};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, LaunchConfig, PushKernelArg,
};
use half::bf16;

use crate::cuda::module::load_function;

use super::kernel_set::KernelSet;

const QUANT_BLOCK_THREADS: u32 = 256;
const GEMV_WARPS_PER_BLOCK: u32 = 8;
const GEMV_SMALL_N_WARPS_PER_BLOCK: u32 = 4;
const GEMV_BLOCK_THREADS: u32 = 32 * GEMV_WARPS_PER_BLOCK;
const GEMV_SMALL_N_BLOCK_THREADS: u32 = 32 * GEMV_SMALL_N_WARPS_PER_BLOCK;
const WMMA_BM: usize = 16;
const WMMA_BN: usize = 64;
const WMMA_BLOCK_THREADS: u32 = 128;
const MMA_BN: usize = 64;
const MMA_BLOCK_THREADS: u32 = 128;

pub(crate) struct Int4LinearKernels {
    pub(crate) sm120: bool,
    legacy_asym: [CudaFunction; 3],
    quantize_sym: CudaFunction,
    quantize_asym: CudaFunction,
    quantize_nf4: CudaFunction,
    dequant_sym: CudaFunction,
    dequant_asym: CudaFunction,
    dequant_nf4: CudaFunction,
    sym_m1: CudaFunction,
    sym_m2: CudaFunction,
    sym_m4: CudaFunction,
    sym_wmma: CudaFunction,
    asym_m1: CudaFunction,
    asym_m1_small_n: CudaFunction,
    asym_m2: CudaFunction,
    asym_m2_small_n: CudaFunction,
    asym_m4: CudaFunction,
    asym_wmma: CudaFunction,
    asym_mma_16x64: CudaFunction,
    asym_mma_32x64: CudaFunction,
    asym_mma_64x64: CudaFunction,
    nf4_m1: CudaFunction,
    nf4_m2: CudaFunction,
    nf4_m4: CudaFunction,
    nf4_wmma: CudaFunction,
}

impl KernelSet for Int4LinearKernels {
    const MODULE_NAME: &'static str = "int4_linear";
    const PTX: &'static str = include_str!(concat!(env!("OUT_DIR"), "/int4_linear.ptx"));

    fn from_module(module: Arc<CudaModule>) -> Result<Self> {
        let m = Self::MODULE_NAME;
        Ok(Self {
            sm120: false,
            legacy_asym: [
                load_function(&module, m, "w4_legacy_asym_m1")?,
                load_function(&module, m, "w4_legacy_asym_m2")?,
                load_function(&module, m, "w4_legacy_asym_m4")?,
            ],
            quantize_sym: load_function(&module, m, "quantize_bf16_w4_sym")?,
            quantize_asym: load_function(&module, m, "quantize_bf16_w4_asym")?,
            quantize_nf4: load_function(&module, m, "quantize_bf16_nf4")?,
            dequant_sym: load_function(&module, m, "dequant_w4_sym_to_bf16")?,
            dequant_asym: load_function(&module, m, "dequant_w4_asym_to_bf16")?,
            dequant_nf4: load_function(&module, m, "dequant_nf4_to_bf16")?,
            sym_m1: load_function(&module, m, "w4_sym_linear_m1")?,
            sym_m2: load_function(&module, m, "w4_sym_linear_m2")?,
            sym_m4: load_function(&module, m, "w4_sym_linear_m4")?,
            sym_wmma: load_function(&module, m, "w4_sym_linear_wmma")?,
            asym_m1: load_function(&module, m, "w4_asym_linear_m1")?,
            asym_m1_small_n: load_function(&module, m, "w4_asym_linear_m1_small_n")?,
            asym_m2: load_function(&module, m, "w4_asym_linear_m2")?,
            asym_m2_small_n: load_function(&module, m, "w4_asym_linear_m2_small_n")?,
            asym_m4: load_function(&module, m, "w4_asym_linear_m4")?,
            asym_wmma: load_function(&module, m, "w4_asym_linear_wmma")?,
            asym_mma_16x64: load_function(&module, m, "w4_asym_linear_mma_16x64")?,
            asym_mma_32x64: load_function(&module, m, "w4_asym_linear_mma_32x64")?,
            asym_mma_64x64: load_function(&module, m, "w4_asym_linear_mma_64x64")?,
            nf4_m1: load_function(&module, m, "w4_nf4_linear_m1")?,
            nf4_m2: load_function(&module, m, "w4_nf4_linear_m2")?,
            nf4_m4: load_function(&module, m, "w4_nf4_linear_m4")?,
            nf4_wmma: load_function(&module, m, "w4_nf4_linear_wmma")?,
        })
    }
}

fn validate_group_size(k: usize, group_size: usize) -> Result<i32> {
    let shift = match group_size {
        32 => 5,
        64 => 6,
        128 => 7,
        other => anyhow::bail!("unsupported INT4 group_size {other}; expected 32, 64, or 128"),
    };
    ensure!(
        k > 0 && k.is_multiple_of(32) && k.is_multiple_of(group_size),
        "INT4 linear K={k} must be positive and divisible by 32 and group_size={group_size}"
    );
    Ok(shift)
}

impl Int4LinearKernels {
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_quantize_sym(
        &self,
        stream: &CudaStream,
        weight: &CudaSlice<bf16>,
        packed_out: &mut CudaSlice<u32>,
        scales_out: &mut CudaSlice<bf16>,
        n: usize,
        k: usize,
        group_size: usize,
        use_mse_clip: bool,
    ) -> Result<()> {
        validate_group_size(k, group_size)?;
        ensure!(n > 0, "INT4 quantize N must be positive");
        let total_groups = n * (k / group_size);
        ensure!(weight.len() >= n * k, "INT4 quantize input too small");
        ensure!(
            packed_out.len() >= n * (k / 8),
            "INT4 quantize packed too small"
        );
        ensure!(
            scales_out.len() >= total_groups,
            "INT4 quantize scales too small"
        );

        let warps_per_block = (QUANT_BLOCK_THREADS / 32) as usize;
        let blocks = u32::try_from(total_groups.div_ceil(warps_per_block))
            .context("INT4 quantize grid exceeds u32")?;
        let n_i32 = i32::try_from(n)?;
        let k_i32 = i32::try_from(k)?;
        let g_i32 = i32::try_from(group_size)?;
        let mse_i32 = i32::from(use_mse_clip);

        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (QUANT_BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.quantize_sym);
        args.arg(weight)
            .arg(packed_out)
            .arg(scales_out)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&g_i32)
            .arg(&mse_i32);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_quantize_asym(
        &self,
        stream: &CudaStream,
        weight: &CudaSlice<bf16>,
        packed_out: &mut CudaSlice<u32>,
        scale_zeros_out: &mut CudaSlice<u32>,
        n: usize,
        k: usize,
        group_size: usize,
        use_mse_clip: bool,
    ) -> Result<()> {
        validate_group_size(k, group_size)?;
        ensure!(n > 0, "INT4 quantize N must be positive");
        let total_groups = n * (k / group_size);
        ensure!(weight.len() >= n * k, "INT4 quantize input too small");
        ensure!(
            packed_out.len() >= n * (k / 8),
            "INT4 quantize packed too small"
        );
        ensure!(
            scale_zeros_out.len() >= total_groups,
            "INT4 quantize sz too small"
        );

        let warps_per_block = (QUANT_BLOCK_THREADS / 32) as usize;
        let blocks = u32::try_from(total_groups.div_ceil(warps_per_block))?;
        let n_i32 = i32::try_from(n)?;
        let k_i32 = i32::try_from(k)?;
        let g_i32 = i32::try_from(group_size)?;
        let mse_i32 = i32::from(use_mse_clip);

        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (QUANT_BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.quantize_asym);
        args.arg(weight)
            .arg(packed_out)
            .arg(scale_zeros_out)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&g_i32)
            .arg(&mse_i32);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_quantize_nf4(
        &self,
        stream: &CudaStream,
        weight: &CudaSlice<bf16>,
        packed_out: &mut CudaSlice<u32>,
        scales_out: &mut CudaSlice<bf16>,
        n: usize,
        k: usize,
        group_size: usize,
        use_mse_clip: bool,
    ) -> Result<()> {
        validate_group_size(k, group_size)?;
        ensure!(n > 0, "NF4 quantize N must be positive");
        let total_groups = n * (k / group_size);
        ensure!(weight.len() >= n * k, "NF4 quantize input too small");
        ensure!(
            packed_out.len() >= n * (k / 8),
            "NF4 quantize packed too small"
        );
        ensure!(
            scales_out.len() >= total_groups,
            "NF4 quantize scales too small"
        );

        let warps_per_block = (QUANT_BLOCK_THREADS / 32) as usize;
        let blocks = u32::try_from(total_groups.div_ceil(warps_per_block))?;
        let n_i32 = i32::try_from(n)?;
        let k_i32 = i32::try_from(k)?;
        let g_i32 = i32::try_from(group_size)?;
        let mse_i32 = i32::from(use_mse_clip);

        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (QUANT_BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.quantize_nf4);
        args.arg(weight)
            .arg(packed_out)
            .arg(scales_out)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&g_i32)
            .arg(&mse_i32);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dequant_sym(
        &self,
        stream: &CudaStream,
        packed: &CudaSlice<u32>,
        scales: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        validate_group_size(k, group_size)?;
        ensure!(n > 0, "INT4 dequant N must be positive");
        let total_words = n * (k / 8);
        ensure!(packed.len() >= total_words, "INT4 dequant packed too small");
        ensure!(
            scales.len() >= n * (k / group_size),
            "INT4 dequant scales too small"
        );
        ensure!(out.len() >= n * k, "INT4 dequant out too small");
        let blocks = u32::try_from(
            total_words
                .div_ceil(QUANT_BLOCK_THREADS as usize)
                .min(65535),
        )?;
        let n_i32 = i32::try_from(n)?;
        let k_i32 = i32::try_from(k)?;
        let g_i32 = i32::try_from(group_size)?;
        let cfg = LaunchConfig {
            grid_dim: (blocks.max(1), 1, 1),
            block_dim: (QUANT_BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.dequant_sym);
        args.arg(packed)
            .arg(scales)
            .arg(out)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&g_i32);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dequant_asym(
        &self,
        stream: &CudaStream,
        packed: &CudaSlice<u32>,
        scale_zeros: &CudaSlice<u32>,
        out: &mut CudaSlice<bf16>,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        validate_group_size(k, group_size)?;
        ensure!(n > 0, "INT4 dequant N must be positive");
        let total_words = n * (k / 8);
        ensure!(packed.len() >= total_words, "INT4 dequant packed too small");
        ensure!(
            scale_zeros.len() >= n * (k / group_size),
            "INT4 dequant scale_zeros too small"
        );
        ensure!(out.len() >= n * k, "INT4 dequant out too small");
        let blocks = u32::try_from(
            total_words
                .div_ceil(QUANT_BLOCK_THREADS as usize)
                .min(65535),
        )?;
        let n_i32 = i32::try_from(n)?;
        let k_i32 = i32::try_from(k)?;
        let g_i32 = i32::try_from(group_size)?;
        let cfg = LaunchConfig {
            grid_dim: (blocks.max(1), 1, 1),
            block_dim: (QUANT_BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.dequant_asym);
        args.arg(packed)
            .arg(scale_zeros)
            .arg(out)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&g_i32);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_dequant_nf4(
        &self,
        stream: &CudaStream,
        packed: &CudaSlice<u32>,
        scales: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        validate_group_size(k, group_size)?;
        ensure!(n > 0, "NF4 dequant N must be positive");
        let total_words = n * (k / 8);
        ensure!(packed.len() >= total_words, "NF4 dequant packed too small");
        ensure!(
            scales.len() >= n * (k / group_size),
            "NF4 dequant scales too small"
        );
        ensure!(out.len() >= n * k, "NF4 dequant out too small");
        let blocks = u32::try_from(
            total_words
                .div_ceil(QUANT_BLOCK_THREADS as usize)
                .min(65535),
        )?;
        let n_i32 = i32::try_from(n)?;
        let k_i32 = i32::try_from(k)?;
        let g_i32 = i32::try_from(group_size)?;
        let cfg = LaunchConfig {
            grid_dim: (blocks.max(1), 1, 1),
            block_dim: (QUANT_BLOCK_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = stream.launch_builder(&self.dequant_nf4);
        args.arg(packed)
            .arg(scales)
            .arg(out)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&g_i32);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    fn select_dispatch<'a>(
        m: usize,
        m1: &'a CudaFunction,
        m2: &'a CudaFunction,
        m4: &'a CudaFunction,
        wmma: &'a CudaFunction,
        n: usize,
        k: usize,
    ) -> Result<(&'a CudaFunction, LaunchConfig)> {
        if m <= 2 || !k.is_multiple_of(128) {
            let (func, m_tile) = if m <= 1 {
                (m1, 1)
            } else if m <= 2 {
                (m2, 2)
            } else {
                (m4, 4)
            };
            let grid_x = u32::try_from(n.div_ceil(GEMV_WARPS_PER_BLOCK as usize))?;
            let grid_y = u32::try_from(m.div_ceil(m_tile))?;
            Ok((
                func,
                LaunchConfig {
                    grid_dim: (grid_x, grid_y, 1),
                    block_dim: (GEMV_BLOCK_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                },
            ))
        } else {
            let grid_x = u32::try_from(n.div_ceil(WMMA_BN))?;
            let grid_y = u32::try_from(m.div_ceil(WMMA_BM))?;
            Ok((
                wmma,
                LaunchConfig {
                    grid_dim: (grid_x, grid_y, 1),
                    block_dim: (WMMA_BLOCK_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                },
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_sym(
        &self,
        stream: &CudaStream,
        x: &CudaSlice<bf16>,
        packed: &CudaSlice<u32>,
        scales: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        let group_shift = validate_group_size(k, group_size)?;
        ensure!(m > 0 && n > 0, "INT4 linear M and N must be positive");
        ensure!(
            x.len() >= m * k
                && packed.len() >= n * (k / 8)
                && scales.len() >= n * (k / group_size)
                && out.len() >= m * n,
            "INT4 linear buffer size mismatch"
        );
        let (func, cfg) = Self::select_dispatch(
            m,
            &self.sym_m1,
            &self.sym_m2,
            &self.sym_m4,
            &self.sym_wmma,
            n,
            k,
        )?;
        let (m_i32, n_i32, k_i32) = (i32::try_from(m)?, i32::try_from(n)?, i32::try_from(k)?);
        let mut args = stream.launch_builder(func);
        args.arg(x)
            .arg(packed)
            .arg(scales)
            .arg(out)
            .arg(&m_i32)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&group_shift);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_sym_view(
        &self,
        stream: &CudaStream,
        x: &CudaView<'_, bf16>,
        packed: &CudaSlice<u32>,
        scales: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        let group_shift = validate_group_size(k, group_size)?;
        ensure!(m > 0 && n > 0, "INT4 linear M and N must be positive");
        ensure!(
            x.len() >= m * k
                && packed.len() >= n * (k / 8)
                && scales.len() >= n * (k / group_size)
                && out.len() >= m * n,
            "INT4 linear buffer size mismatch"
        );
        let (func, cfg) = Self::select_dispatch(
            m,
            &self.sym_m1,
            &self.sym_m2,
            &self.sym_m4,
            &self.sym_wmma,
            n,
            k,
        )?;
        let (m_i32, n_i32, k_i32) = (i32::try_from(m)?, i32::try_from(n)?, i32::try_from(k)?);
        let mut args = stream.launch_builder(func);
        args.arg(x)
            .arg(packed)
            .arg(scales)
            .arg(out)
            .arg(&m_i32)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&group_shift);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    /// Hardware-calibrated O(1) SM120 dispatch table for W4A16 Asymmetric linear
    /// projections (Campaign VII M51-M52), selecting between spill-free factored
    /// GEMV (M <= 2 and tiny-N M <= 4) and 3-stage cp.async mma.sync.m16n8k16
    /// tiles (16x64, 32x64, 64x64) with exact FP16 metadata dequantization.
    fn select_asym_dispatch(
        &self,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(&CudaFunction, LaunchConfig)> {
        if !self.sm120 {
            let [a, b, c] = &self.legacy_asym;
            return Self::select_dispatch(m, a, b, c, &self.asym_wmma, n, k);
        }
        if m <= 2 || !k.is_multiple_of(64) || (m <= 4 && n <= 512) {
            if m == 1 && n <= 2048 {
                let grid_x = u32::try_from(n.div_ceil(GEMV_SMALL_N_WARPS_PER_BLOCK as usize))?;
                return Ok((
                    &self.asym_m1_small_n,
                    LaunchConfig {
                        grid_dim: (grid_x, 1, 1),
                        block_dim: (GEMV_SMALL_N_BLOCK_THREADS, 1, 1),
                        shared_mem_bytes: 0,
                    },
                ));
            }
            if m == 2 && n <= 2048 {
                let grid_x = u32::try_from(n.div_ceil(GEMV_SMALL_N_WARPS_PER_BLOCK as usize))?;
                return Ok((
                    &self.asym_m2_small_n,
                    LaunchConfig {
                        grid_dim: (grid_x, 1, 1),
                        block_dim: (GEMV_SMALL_N_BLOCK_THREADS, 1, 1),
                        shared_mem_bytes: 0,
                    },
                ));
            }
            let (func, m_tile) = if m <= 1 {
                (&self.asym_m1, 1)
            } else if m <= 2 {
                (&self.asym_m2, 2)
            } else {
                (&self.asym_m4, 4)
            };
            let grid_x = u32::try_from(n.div_ceil(GEMV_WARPS_PER_BLOCK as usize))?;
            let grid_y = u32::try_from(m.div_ceil(m_tile))?;
            return Ok((
                func,
                LaunchConfig {
                    grid_dim: (grid_x, grid_y, 1),
                    block_dim: (GEMV_BLOCK_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                },
            ));
        }

        // Hardware-calibrated SM120 tile selection (M >= 3, K % 64 == 0):
        // - M <= 16: 16x64 saturates SMs with minimal padded M rows.
        // - 17 <= M <= 64: small-N (<= 2048) uses 16x64 for CTA wave balance on 26 SMs;
        //   large-N uses 32x64 for M <= 32 and 64x64 for 33 <= M <= 64.
        // - 65 <= M <= 112: 32x64 avoids 64-row wave tail (e.g. M=96).
        // - M >= 113: 64x64 maximizes weight reuse (except tiny N<=512, M<=256 -> 16x64).
        let (func, bm) = if m <= 16 {
            (&self.asym_mma_16x64, 16usize)
        } else if m <= 32 {
            if n <= 2048 {
                (&self.asym_mma_16x64, 16usize)
            } else {
                (&self.asym_mma_32x64, 32usize)
            }
        } else if m <= 64 {
            if n <= 2048 {
                (&self.asym_mma_16x64, 16usize)
            } else {
                (&self.asym_mma_64x64, 64usize)
            }
        } else if m <= 112 {
            (&self.asym_mma_32x64, 32usize)
        } else if n <= 512 && m <= 256 {
            (&self.asym_mma_16x64, 16usize)
        } else {
            (&self.asym_mma_64x64, 64usize)
        };
        let grid_x = u32::try_from(n.div_ceil(MMA_BN))?;
        let grid_y = u32::try_from(m.div_ceil(bm))?;
        Ok((
            func,
            LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (MMA_BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_asym(
        &self,
        stream: &CudaStream,
        x: &CudaSlice<bf16>,
        packed: &CudaSlice<u32>,
        scale_zeros: &CudaSlice<u32>,
        out: &mut CudaSlice<bf16>,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        let group_shift = validate_group_size(k, group_size)?;
        ensure!(m > 0 && n > 0, "INT4 linear M and N must be positive");
        ensure!(
            x.len() >= m * k
                && packed.len() >= n * (k / 8)
                && scale_zeros.len() >= n * (k / group_size)
                && out.len() >= m * n,
            "INT4 linear buffer size mismatch"
        );
        let (func, cfg) = self.select_asym_dispatch(m, n, k)?;
        let (m_i32, n_i32, k_i32) = (i32::try_from(m)?, i32::try_from(n)?, i32::try_from(k)?);
        let mut args = stream.launch_builder(func);
        args.arg(x)
            .arg(packed)
            .arg(scale_zeros)
            .arg(out)
            .arg(&m_i32)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&group_shift);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_asym_view(
        &self,
        stream: &CudaStream,
        x: &CudaView<'_, bf16>,
        packed: &CudaSlice<u32>,
        scale_zeros: &CudaSlice<u32>,
        out: &mut CudaSlice<bf16>,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        let group_shift = validate_group_size(k, group_size)?;
        ensure!(m > 0 && n > 0, "INT4 linear M and N must be positive");
        ensure!(
            x.len() >= m * k
                && packed.len() >= n * (k / 8)
                && scale_zeros.len() >= n * (k / group_size)
                && out.len() >= m * n,
            "INT4 linear buffer size mismatch"
        );
        let (func, cfg) = self.select_asym_dispatch(m, n, k)?;
        let (m_i32, n_i32, k_i32) = (i32::try_from(m)?, i32::try_from(n)?, i32::try_from(k)?);
        let mut args = stream.launch_builder(func);
        args.arg(x)
            .arg(packed)
            .arg(scale_zeros)
            .arg(out)
            .arg(&m_i32)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&group_shift);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_nf4(
        &self,
        stream: &CudaStream,
        x: &CudaSlice<bf16>,
        packed: &CudaSlice<u32>,
        scales: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        let group_shift = validate_group_size(k, group_size)?;
        ensure!(m > 0 && n > 0, "NF4 linear M and N must be positive");
        ensure!(
            x.len() >= m * k
                && packed.len() >= n * (k / 8)
                && scales.len() >= n * (k / group_size)
                && out.len() >= m * n,
            "NF4 linear buffer size mismatch"
        );
        let (func, cfg) = Self::select_dispatch(
            m,
            &self.nf4_m1,
            &self.nf4_m2,
            &self.nf4_m4,
            &self.nf4_wmma,
            n,
            k,
        )?;
        let (m_i32, n_i32, k_i32) = (i32::try_from(m)?, i32::try_from(n)?, i32::try_from(k)?);
        let mut args = stream.launch_builder(func);
        args.arg(x)
            .arg(packed)
            .arg(scales)
            .arg(out)
            .arg(&m_i32)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&group_shift);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_linear_nf4_view(
        &self,
        stream: &CudaStream,
        x: &CudaView<'_, bf16>,
        packed: &CudaSlice<u32>,
        scales: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        let group_shift = validate_group_size(k, group_size)?;
        ensure!(m > 0 && n > 0, "NF4 linear M and N must be positive");
        ensure!(
            x.len() >= m * k
                && packed.len() >= n * (k / 8)
                && scales.len() >= n * (k / group_size)
                && out.len() >= m * n,
            "NF4 linear buffer size mismatch"
        );
        let (func, cfg) = Self::select_dispatch(
            m,
            &self.nf4_m1,
            &self.nf4_m2,
            &self.nf4_m4,
            &self.nf4_wmma,
            n,
            k,
        )?;
        let (m_i32, n_i32, k_i32) = (i32::try_from(m)?, i32::try_from(n)?, i32::try_from(k)?);
        let mut args = stream.launch_builder(func);
        args.arg(x)
            .arg(packed)
            .arg(scales)
            .arg(out)
            .arg(&m_i32)
            .arg(&n_i32)
            .arg(&k_i32)
            .arg(&group_shift);
        unsafe {
            args.launch(cfg)?;
        }
        Ok(())
    }
}
