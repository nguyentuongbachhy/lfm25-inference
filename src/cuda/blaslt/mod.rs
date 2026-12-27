pub(crate) mod fp8;
mod plan;

use std::{
    collections::HashMap,
    ffi::c_void,
    mem,
    sync::{Arc, RwLock},
};

use anyhow::{Context as _, Result, anyhow, ensure};
use cudarc::{
    cublaslt::{result, sys},
    driver::{
        CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
        sys::{CUdevice_attribute, CUevent_flags, CUstreamCaptureStatus, cuStreamIsCapturing},
    },
};
use half::bf16;

use fp8::{Fp8MatmulKey, Fp8MatmulPlan, Fp8ScaleMode};
use plan::{MatmulKey, MatmulPlan};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Fp8LinearConfig {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) scale_mode: Fp8ScaleMode,
    pub(crate) output_scale: f32,
}

pub(crate) struct BlasLt {
    handle: sys::cublasLtHandle_t,
    stream: Arc<CudaStream>,
    workspace: CudaSlice<u8>,
    workspace_size: usize,
    autotune_enabled: bool,
    plans: RwLock<HashMap<MatmulKey, MatmulPlan>>,
    fp8_plans: RwLock<HashMap<Fp8MatmulKey, Fp8MatmulPlan>>,
}

fn stream_is_capturing(stream: &CudaStream) -> bool {
    let mut status = CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
    let res = unsafe { cuStreamIsCapturing(stream.cu_stream(), &mut status) };
    // Fail closed: treat driver query failure as capturing so autotuning never
    // runs synchronous events/synchronization under an indeterminate stream state.
    res != cudarc::driver::sys::cudaError_enum::CUDA_SUCCESS
        || status != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
}

fn autotune_enabled_from_env() -> bool {
    !matches!(
        std::env::var("LFM25_BLASLT_AUTOTUNE")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0" | "false" | "FALSE" | "off" | "OFF")
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn benchmark_best_algo(
    handle: sys::cublasLtHandle_t,
    stream: &Arc<CudaStream>,
    desc: sys::cublasLtMatmulDesc_t,
    a_layout: sys::cublasLtMatrixLayout_t,
    b_layout: sys::cublasLtMatrixLayout_t,
    c_layout: sys::cublasLtMatrixLayout_t,
    candidates: &[sys::cublasLtMatmulAlgo_t],
    alpha: f32,
    x_ptr: u64,
    weight_ptr: u64,
    out_ptr: u64,
    workspace_ptr: u64,
    workspace_size: usize,
) -> Option<sys::cublasLtMatmulAlgo_t> {
    let start = stream
        .context()
        .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
        .ok()?;
    let end = stream
        .context()
        .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
        .ok()?;
    let beta = 0.0f32;
    let mut h0_ms: Option<f32> = None;
    let mut best_ms = f32::INFINITY;
    let mut best_algo: Option<sys::cublasLtMatmulAlgo_t> = None;

    for (idx, algo) in candidates.iter().enumerate() {
        // Warmup & validate candidate
        let warm = unsafe {
            result::matmul(
                handle,
                desc,
                &alpha as *const f32 as *const c_void,
                &beta as *const f32 as *const c_void,
                x_ptr as *const c_void,
                a_layout,
                weight_ptr as *const c_void,
                b_layout,
                out_ptr as *const c_void,
                c_layout,
                out_ptr as *mut c_void,
                c_layout,
                algo as *const _,
                workspace_ptr as *mut c_void,
                workspace_size,
                stream.cu_stream() as *mut _,
            )
        };
        if warm.is_err() {
            continue;
        }
        if start.record(stream).is_err() {
            continue;
        }
        let mut ok = true;
        for _ in 0..8 {
            let run = unsafe {
                result::matmul(
                    handle,
                    desc,
                    &alpha as *const f32 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    x_ptr as *const c_void,
                    a_layout,
                    weight_ptr as *const c_void,
                    b_layout,
                    out_ptr as *const c_void,
                    c_layout,
                    out_ptr as *mut c_void,
                    c_layout,
                    algo as *const _,
                    workspace_ptr as *mut c_void,
                    workspace_size,
                    stream.cu_stream() as *mut _,
                )
            };
            if run.is_err() {
                ok = false;
                break;
            }
        }
        if !ok || end.record(stream).is_err() || end.synchronize().is_err() {
            continue;
        }
        if let Ok(ms) = start.elapsed_ms(&end)
            && ms.is_finite()
            && ms > 0.0
        {
            if idx == 0 {
                h0_ms = Some(ms);
            }
            if ms < best_ms {
                best_ms = ms;
                best_algo = Some(*algo);
            }
        }
    }
    // Only override cuBLASLt heuristic #0 when an alternative candidate wins by
    // >= 4% (or when heuristic #0 failed to execute) to avoid tuning noise while
    // fixing genuine SM120 heuristic collapses (e.g., attn_kv M=16/32, FP8 lm_head).
    match (h0_ms, best_algo) {
        (Some(h0), Some(algo)) if best_ms < h0 * 0.96 => Some(algo),
        (None, Some(algo)) => Some(algo),
        _ => None,
    }
}

impl BlasLt {
    pub(crate) fn workspace_size(&self) -> usize {
        self.workspace_size
    }

    pub(crate) fn new(stream: Arc<CudaStream>) -> Result<Self> {
        stream
            .context()
            .bind_to_thread()
            .context("failed to bind CUDA context for cuBLASLt")?;
        let major = stream
            .context()
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .context("failed to query GPU compute capability")?;
        let workspace_size = if major >= 9 {
            32 * 1024 * 1024
        } else {
            4 * 1024 * 1024
        };
        let workspace = unsafe { stream.alloc::<u8>(workspace_size) }
            .context("failed to allocate cuBLASLt workspace")?;
        let handle = result::create_handle().context("failed to create cuBLASLt handle")?;
        Ok(Self {
            handle,
            stream,
            workspace,
            workspace_size,
            autotune_enabled: autotune_enabled_from_env(),
            plans: RwLock::new(HashMap::new()),
            fp8_plans: RwLock::new(HashMap::new()),
        })
    }

    fn ensure_fp8_plan(&self, key: Fp8MatmulKey) -> Result<()> {
        {
            let plans = self
                .fp8_plans
                .read()
                .map_err(|_| anyhow!("cuBLASLt FP8 plan cache poisoned"))?;
            if plans.contains_key(&key) {
                return Ok(());
            }
        }
        let created = Fp8MatmulPlan::new(self.handle, &self.stream, key, self.workspace_size)?;
        let mut plans = self
            .fp8_plans
            .write()
            .map_err(|_| anyhow!("cuBLASLt FP8 plan cache poisoned"))?;
        plans.entry(key).or_insert(created);
        Ok(())
    }

    fn ensure_plan(&self, key: MatmulKey) -> Result<()> {
        {
            let plans = self
                .plans
                .read()
                .map_err(|_| anyhow!("cuBLASLt plan cache poisoned"))?;
            if plans.contains_key(&key) {
                return Ok(());
            }
        }
        let created = MatmulPlan::new(self.handle, key, self.workspace_size)?;
        let mut plans = self
            .plans
            .write()
            .map_err(|_| anyhow!("cuBLASLt plan cache poisoned"))?;
        plans.entry(key).or_insert(created);
        Ok(())
    }

    pub(crate) fn prepare_linear_bf16(&self, m: usize, n: usize, k: usize) -> Result<()> {
        self.ensure_plan(MatmulKey::new(m, n, k)?)
    }

    /// Pre-tunes a BF16 cuBLASLt plan before CUDA Graph stream capture so captured
    /// graphs permanently embed the fastest SM120 algorithm rather than untuned heuristic #0.
    pub(crate) unsafe fn tune_linear_bf16<X>(
        &self,
        x: &X,
        weight: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()>
    where
        X: DevicePtr<bf16>,
    {
        if !self.autotune_enabled || stream_is_capturing(&self.stream) {
            return Ok(());
        }
        let key = MatmulKey::new(m, n, k)?;
        self.ensure_plan(key)?;
        let needs_tune = {
            let plans = self
                .plans
                .read()
                .map_err(|_| anyhow!("cuBLASLt plan cache poisoned"))?;
            plans.get(&key).is_some_and(|plan| !plan.is_tuned())
        };
        if !needs_tune {
            return Ok(());
        }
        self.stream
            .context()
            .bind_to_thread()
            .context("failed to bind CUDA context for cuBLASLt pre-capture tune")?;
        let (x_ptr, _x_record) = x.device_ptr(&self.stream);
        let (weight_ptr, _weight_record) = weight.device_ptr(&self.stream);
        let (out_ptr, _out_record) = out.device_ptr_mut(&self.stream);
        let (workspace_ptr, _workspace_record) = self.workspace.device_ptr(&self.stream);
        if x_ptr == out_ptr {
            return Ok(());
        }
        let mut plans = self
            .plans
            .write()
            .map_err(|_| anyhow!("cuBLASLt plan cache poisoned"))?;
        if let Some(plan) = plans.get_mut(&key)
            && !plan.is_tuned()
        {
            let best = unsafe {
                benchmark_best_algo(
                    self.handle,
                    &self.stream,
                    plan.desc(),
                    plan.a_layout(),
                    plan.b_layout(),
                    plan.c_layout(),
                    plan.candidates(),
                    1.0f32,
                    x_ptr,
                    weight_ptr,
                    out_ptr,
                    workspace_ptr,
                    self.workspace_size,
                )
            };
            let chosen = best.unwrap_or(*plan.algo());
            plan.set_tuned_algo(chosen);
        }
        Ok(())
    }

    /// Pre-tunes an FP8 Tensorwide cuBLASLt plan before CUDA Graph stream capture.
    pub(crate) unsafe fn tune_linear_fp8<X>(
        &self,
        x: &X,
        weight: &CudaSlice<u8>,
        out: &mut CudaSlice<bf16>,
        config: Fp8LinearConfig,
    ) -> Result<()>
    where
        X: DevicePtr<u8>,
    {
        if !self.autotune_enabled || stream_is_capturing(&self.stream) {
            return Ok(());
        }
        let key = Fp8MatmulKey::new(config.m, config.n, config.k, config.scale_mode)?;
        self.ensure_fp8_plan(key)?;
        let needs_tune = {
            let plans = self
                .fp8_plans
                .read()
                .map_err(|_| anyhow!("cuBLASLt FP8 plan cache poisoned"))?;
            plans.get(&key).is_some_and(|plan| !plan.is_tuned())
        };
        if !needs_tune {
            return Ok(());
        }
        self.stream
            .context()
            .bind_to_thread()
            .context("failed to bind CUDA context for cuBLASLt FP8 pre-capture tune")?;
        let (x_ptr, _x_record) = x.device_ptr(&self.stream);
        let (weight_ptr, _weight_record) = weight.device_ptr(&self.stream);
        let (out_ptr, _out_record) = out.device_ptr_mut(&self.stream);
        let (workspace_ptr, _workspace_record) = self.workspace.device_ptr(&self.stream);
        if x_ptr == out_ptr {
            return Ok(());
        }
        let mut plans = self
            .fp8_plans
            .write()
            .map_err(|_| anyhow!("cuBLASLt FP8 plan cache poisoned"))?;
        if let Some(plan) = plans.get_mut(&key)
            && !plan.is_tuned()
        {
            let best = unsafe {
                benchmark_best_algo(
                    self.handle,
                    &self.stream,
                    plan.desc(),
                    plan.a_layout(),
                    plan.b_layout(),
                    plan.c_layout(),
                    plan.candidates(),
                    config.output_scale,
                    x_ptr,
                    weight_ptr,
                    out_ptr,
                    workspace_ptr,
                    self.workspace_size,
                )
            };
            let chosen = best.unwrap_or(*plan.algo());
            plan.set_tuned_algo(chosen);
        }
        Ok(())
    }

    pub(crate) unsafe fn linear_bf16<X>(
        &self,
        x: &X,
        weight: &CudaSlice<bf16>,
        out: &mut CudaSlice<bf16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()>
    where
        X: DevicePtr<bf16>,
    {
        let key = MatmulKey::new(m, n, k)?;
        let x_required = m.checked_mul(k).context("linear input size overflow")?;
        let weight_required = n.checked_mul(k).context("linear weight size overflow")?;
        let out_required = m.checked_mul(n).context("linear output size overflow")?;
        ensure!(
            x.len() >= x_required,
            "linear input storage too small: required={x_required}, actual={}",
            x.len()
        );
        ensure!(
            weight.len() >= weight_required,
            "linear weight storage too small: required={weight_required}, actual={}",
            weight.len()
        );
        ensure!(
            out.len() >= out_required,
            "linear output storage too small: required={out_required}, actual={}",
            out.len()
        );

        self.ensure_plan(key)?;
        self.stream
            .context()
            .bind_to_thread()
            .context("failed to bind CUDA context for cuBLASLt matmul")?;
        let (x_ptr, _x_record) = x.device_ptr(&self.stream);
        let (weight_ptr, _weight_record) = weight.device_ptr(&self.stream);
        let (out_ptr, _out_record) = out.device_ptr_mut(&self.stream);
        let (workspace_ptr, _workspace_record) = self.workspace.device_ptr(&self.stream);

        if self.autotune_enabled && x_ptr != out_ptr && !stream_is_capturing(&self.stream) {
            let needs_tune = {
                let plans = self
                    .plans
                    .read()
                    .map_err(|_| anyhow!("cuBLASLt plan cache poisoned"))?;
                plans.get(&key).is_some_and(|plan| !plan.is_tuned())
            };
            if needs_tune {
                let mut plans = self
                    .plans
                    .write()
                    .map_err(|_| anyhow!("cuBLASLt plan cache poisoned"))?;
                if let Some(plan) = plans.get_mut(&key)
                    && !plan.is_tuned()
                {
                    let best = unsafe {
                        benchmark_best_algo(
                            self.handle,
                            &self.stream,
                            plan.desc(),
                            plan.a_layout(),
                            plan.b_layout(),
                            plan.c_layout(),
                            plan.candidates(),
                            1.0f32,
                            x_ptr,
                            weight_ptr,
                            out_ptr,
                            workspace_ptr,
                            self.workspace_size,
                        )
                    };
                    let chosen = best.unwrap_or(*plan.algo());
                    plan.set_tuned_algo(chosen);
                }
            }
        }

        let plans = self
            .plans
            .read()
            .map_err(|_| anyhow!("cuBLASLt plan cache poisoned"))?;
        let plan = plans
            .get(&key)
            .ok_or_else(|| anyhow!("cuBLASLt plan missing after preparation"))?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        unsafe {
            result::matmul(
                self.handle,
                plan.desc(),
                &alpha as *const f32 as *const c_void,
                &beta as *const f32 as *const c_void,
                x_ptr as *const c_void,
                plan.a_layout(),
                weight_ptr as *const c_void,
                plan.b_layout(),
                out_ptr as *const c_void,
                plan.c_layout(),
                out_ptr as *mut c_void,
                plan.c_layout(),
                plan.algo() as *const _,
                workspace_ptr as *mut c_void,
                self.workspace_size,
                self.stream.cu_stream() as *mut _,
            )
            .context("cached cuBLASLt BF16 matmul failed")?;
        }
        Ok(())
    }

    pub(crate) fn prepare_linear_fp8(
        &self,
        m: usize,
        n: usize,
        k: usize,
        scale_mode: Fp8ScaleMode,
    ) -> Result<()> {
        self.ensure_fp8_plan(Fp8MatmulKey::new(m, n, k, scale_mode)?)
    }

    #[cfg(test)]
    pub(crate) unsafe fn linear_fp8<X>(
        &self,
        x: &X,
        weight: &CudaSlice<u8>,
        out: &mut CudaSlice<bf16>,
        config: Fp8LinearConfig,
    ) -> Result<()>
    where
        X: DevicePtr<u8>,
    {
        unsafe { self.linear_fp8_scaled(x, weight, out, config) }
    }

    pub(crate) unsafe fn linear_fp8_scaled<X>(
        &self,
        x: &X,
        weight: &CudaSlice<u8>,
        out: &mut CudaSlice<bf16>,
        config: Fp8LinearConfig,
    ) -> Result<()>
    where
        X: DevicePtr<u8>,
    {
        let Fp8LinearConfig {
            m,
            n,
            k,
            scale_mode,
            output_scale,
        } = config;
        let key = Fp8MatmulKey::new(m, n, k, scale_mode)?;
        ensure!(
            output_scale.is_finite() && output_scale > 0.0,
            "FP8 output scale must be finite and positive"
        );
        let x_required = m.checked_mul(k).context("FP8 linear input size overflow")?;
        let weight_required = n
            .checked_mul(k)
            .context("FP8 linear weight size overflow")?;
        let out_required = m
            .checked_mul(n)
            .context("FP8 linear output size overflow")?;
        ensure!(
            x.len() >= x_required,
            "FP8 linear input storage too small: required={x_required}, actual={}",
            x.len()
        );
        ensure!(
            weight.len() >= weight_required,
            "FP8 linear weight storage too small: required={weight_required}, actual={}",
            weight.len()
        );
        ensure!(
            out.len() >= out_required,
            "FP8 linear output storage too small: required={out_required}, actual={}",
            out.len()
        );

        self.ensure_fp8_plan(key)?;
        self.stream
            .context()
            .bind_to_thread()
            .context("failed to bind CUDA context for cuBLASLt FP8 matmul")?;
        let (x_ptr, _x_record) = x.device_ptr(&self.stream);
        let (weight_ptr, _weight_record) = weight.device_ptr(&self.stream);
        let (out_ptr, _out_record) = out.device_ptr_mut(&self.stream);
        let (workspace_ptr, _workspace_record) = self.workspace.device_ptr(&self.stream);

        if self.autotune_enabled && x_ptr != out_ptr && !stream_is_capturing(&self.stream) {
            let needs_tune = {
                let plans = self
                    .fp8_plans
                    .read()
                    .map_err(|_| anyhow!("cuBLASLt FP8 plan cache poisoned"))?;
                plans.get(&key).is_some_and(|plan| !plan.is_tuned())
            };
            if needs_tune {
                let mut plans = self
                    .fp8_plans
                    .write()
                    .map_err(|_| anyhow!("cuBLASLt FP8 plan cache poisoned"))?;
                if let Some(plan) = plans.get_mut(&key)
                    && !plan.is_tuned()
                {
                    let best = unsafe {
                        benchmark_best_algo(
                            self.handle,
                            &self.stream,
                            plan.desc(),
                            plan.a_layout(),
                            plan.b_layout(),
                            plan.c_layout(),
                            plan.candidates(),
                            output_scale,
                            x_ptr,
                            weight_ptr,
                            out_ptr,
                            workspace_ptr,
                            self.workspace_size,
                        )
                    };
                    let chosen = best.unwrap_or(*plan.algo());
                    plan.set_tuned_algo(chosen);
                }
            }
        }

        let plans = self
            .fp8_plans
            .read()
            .map_err(|_| anyhow!("cuBLASLt FP8 plan cache poisoned"))?;
        let plan = plans
            .get(&key)
            .ok_or_else(|| anyhow!("cuBLASLt FP8 plan missing after preparation"))?;
        let alpha = output_scale;
        let beta = 0.0f32;
        unsafe {
            result::matmul(
                self.handle,
                plan.desc(),
                &alpha as *const f32 as *const c_void,
                &beta as *const f32 as *const c_void,
                x_ptr as *const c_void,
                plan.a_layout(),
                weight_ptr as *const c_void,
                plan.b_layout(),
                out_ptr as *const c_void,
                plan.c_layout(),
                out_ptr as *mut c_void,
                plan.c_layout(),
                plan.algo() as *const _,
                workspace_ptr as *mut c_void,
                self.workspace_size,
                self.stream.cu_stream() as *mut _,
            )
            .context("cached cuBLASLt FP8 matmul failed")?;
        }
        Ok(())
    }

    /// Executes FP8 Tensorwide matmul using a GPU-resident `f32` activation dequantization scale
    /// (`a_scale_dev`) combined with host `weight_dequant_scale` (`alpha`) — zero CPU-GPU sync.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn linear_fp8_dynamic_a_scale<X>(
        &self,
        x: &X,
        a_scale_dev: &CudaSlice<f32>,
        weight: &CudaSlice<u8>,
        weight_dequant_scale: f32,
        out: &mut CudaSlice<bf16>,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()>
    where
        X: DevicePtr<u8>,
    {
        let key = Fp8MatmulKey::new(m, n, k, Fp8ScaleMode::Tensorwide)?;
        ensure!(
            weight_dequant_scale.is_finite() && weight_dequant_scale > 0.0,
            "FP8 weight dequant scale must be finite and positive"
        );
        ensure!(!a_scale_dev.is_empty(), "FP8 dynamic a_scale_dev is empty");
        self.ensure_fp8_plan(key)?;
        self.stream
            .context()
            .bind_to_thread()
            .context("failed to bind CUDA context for dynamic FP8 matmul")?;
        let (x_ptr, _x_rec) = x.device_ptr(&self.stream);
        let (a_scale_ptr, _as_rec) = a_scale_dev.device_ptr(&self.stream);
        let (weight_ptr, _w_rec) = weight.device_ptr(&self.stream);
        let (out_ptr, _o_rec) = out.device_ptr_mut(&self.stream);
        let (workspace_ptr, _ws_rec) = self.workspace.device_ptr(&self.stream);

        let mut plans = self
            .fp8_plans
            .write()
            .map_err(|_| anyhow!("cuBLASLt FP8 plan cache poisoned"))?;
        let plan = plans
            .get_mut(&key)
            .ok_or_else(|| anyhow!("cuBLASLt FP8 plan missing after preparation"))?;
        let b_scale_ptr = plan.unit_b_scale_ptr(&self.stream);
        plan.set_scale_pointers(a_scale_ptr, b_scale_ptr)?;
        let alpha = weight_dequant_scale;
        let beta = 0.0f32;
        let status = unsafe {
            result::matmul(
                self.handle,
                plan.desc(),
                &alpha as *const f32 as *const c_void,
                &beta as *const f32 as *const c_void,
                x_ptr as *const c_void,
                plan.a_layout(),
                weight_ptr as *const c_void,
                plan.b_layout(),
                out_ptr as *const c_void,
                plan.c_layout(),
                out_ptr as *mut c_void,
                plan.c_layout(),
                plan.algo() as *const _,
                workspace_ptr as *mut c_void,
                self.workspace_size,
                self.stream.cu_stream() as *mut _,
            )
        };
        let _ = plan.restore_default_scales(&self.stream);
        status.context("cached cuBLASLt dynamic-scale FP8 matmul failed")?;
        Ok(())
    }

    /// Executes native Blackwell MXFP8 Block-32 matmul using swizzled UE8M0 scale tensors.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) unsafe fn linear_mxfp8_block32<X>(
        &self,
        x: &X,
        a_scales: &CudaSlice<u8>,
        weight: &CudaSlice<u8>,
        b_scales: &CudaSlice<u8>,
        out: &mut CudaSlice<bf16>,
        m: usize,
        n: usize,
        k: usize,
        autotune: bool,
    ) -> Result<usize>
    where
        X: DevicePtr<u8>,
    {
        let key = Fp8MatmulKey::new(m, n, k, Fp8ScaleMode::Block32)?;
        self.stream
            .context()
            .bind_to_thread()
            .context("failed to bind CUDA context for MXFP8 matmul")?;
        let (x_ptr, _x_rec) = x.device_ptr(&self.stream);
        let (a_scale_ptr, _as_rec) = a_scales.device_ptr(&self.stream);
        let (weight_ptr, _w_rec) = weight.device_ptr(&self.stream);
        let (b_scale_ptr, _bs_rec) = b_scales.device_ptr(&self.stream);
        let (out_ptr, _o_rec) = out.device_ptr_mut(&self.stream);
        let (workspace_ptr, _ws_rec) = self.workspace.device_ptr(&self.stream);

        let mut plans = self
            .fp8_plans
            .write()
            .map_err(|_| anyhow!("cuBLASLt FP8 plan cache poisoned"))?;
        if let std::collections::hash_map::Entry::Vacant(entry) = plans.entry(key) {
            let plan = Fp8MatmulPlan::new_external_scales(
                self.handle,
                key,
                self.workspace_size,
                a_scale_ptr,
                b_scale_ptr,
            )?;
            entry.insert(plan);
        }
        let plan = plans
            .get_mut(&key)
            .ok_or_else(|| anyhow!("cuBLASLt MXFP8 plan missing after preparation"))?;

        // Only run inline autotuning when enabled AND for standard 128-row-aligned tile shapes
        // so live serving non-pow2 / mixed chunks never suffer synchronous autotune stalls.
        if autotune
            && self.autotune_enabled
            && m.is_multiple_of(128)
            && !plan.is_tuned()
            && x_ptr != out_ptr
            && !stream_is_capturing(&self.stream)
        {
            plan.set_scale_pointers(a_scale_ptr, b_scale_ptr)?;
            let best = unsafe {
                benchmark_best_algo(
                    self.handle,
                    &self.stream,
                    plan.desc(),
                    plan.a_layout(),
                    plan.b_layout(),
                    plan.c_layout(),
                    plan.candidates(),
                    1.0f32,
                    x_ptr,
                    weight_ptr,
                    out_ptr,
                    workspace_ptr,
                    self.workspace_size,
                )
            };
            let chosen = best.unwrap_or(*plan.algo());
            plan.set_tuned_algo(chosen);
        }

        let num_candidates = plan.candidates().len();
        plan.set_scale_pointers(a_scale_ptr, b_scale_ptr)?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let status = unsafe {
            result::matmul(
                self.handle,
                plan.desc(),
                &alpha as *const f32 as *const c_void,
                &beta as *const f32 as *const c_void,
                x_ptr as *const c_void,
                plan.a_layout(),
                weight_ptr as *const c_void,
                plan.b_layout(),
                out_ptr as *const c_void,
                plan.c_layout(),
                out_ptr as *mut c_void,
                plan.c_layout(),
                plan.algo() as *const _,
                workspace_ptr as *mut c_void,
                self.workspace_size,
                self.stream.cu_stream() as *mut _,
            )
        };
        let _ = plan.restore_default_scales(&self.stream);
        status.context("cached cuBLASLt MXFP8 Block32 matmul failed")?;
        Ok(num_candidates)
    }

    #[cfg(test)]
    pub(crate) fn cached_plan_count(&self) -> usize {
        match self.plans.read() {
            Ok(plans) => plans.len(),
            Err(poisoned) => poisoned.into_inner().len(),
        }
    }

    #[cfg(test)]
    pub(crate) fn cached_fp8_plan_count(&self) -> usize {
        match self.fp8_plans.read() {
            Ok(plans) => plans.len(),
            Err(poisoned) => poisoned.into_inner().len(),
        }
    }
}

impl Drop for BlasLt {
    fn drop(&mut self) {
        match self.plans.get_mut() {
            Ok(plans) => plans.clear(),
            Err(poisoned) => poisoned.into_inner().clear(),
        }
        match self.fp8_plans.get_mut() {
            Ok(plans) => plans.clear(),
            Err(poisoned) => poisoned.into_inner().clear(),
        }
        let handle = mem::replace(&mut self.handle, std::ptr::null_mut());
        if !handle.is_null() {
            unsafe {
                let _ = result::destroy_handle(handle);
            }
        }
    }
}
