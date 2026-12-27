use anyhow::{Context as _, Result};
use half::bf16;

use crate::{
    cuda::CudaRuntime,
    ops,
    precision::{
        ActivationQuantization, ActiveFp8Bank, DEFAULT_W4_COMPRESSED_FUSED_MAX_M,
        ResolvedStepPrecision,
    },
    tensor::{Shape, Tensor},
};

use super::{
    super::quantization::W4AsymLinearWeight,
    weights::{Lfm2Weights, LinearWeight},
};

fn ensure_w4_dequant_scratch<'a>(
    runtime: &CudaRuntime,
    slot: &'a mut Option<Tensor<bf16>>,
    needed_elems: usize,
) -> Result<&'a mut Tensor<bf16>> {
    let realloc = slot
        .as_ref()
        .is_none_or(|t| t.storage_capacity() < needed_elems);
    if realloc {
        // Allocate enough capacity for the requested linear weight (and reuse across layers).
        *slot = Some(runtime.alloc_uninit::<bf16>(Shape::new([needed_elems]))?);
    }
    Ok(slot.as_mut().expect("w4_dequant_scratch initialized"))
}

#[inline]
fn use_fused_w4_linear(
    sm120: bool,
    m: usize,
    k: usize,
    has_resident_bf16: bool,
    threshold: usize,
) -> bool {
    if !sm120 {
        return m <= threshold;
    }
    if has_resident_bf16 {
        m <= threshold
    } else if k.is_multiple_of(64) {
        // Compressed deployment (no resident BF16): SM120 fused cp.async+mma.sync
        // beats dequant+cuBLASLt across all serving M <= 1024 with 0 MiB scratch.
        m <= threshold.max(DEFAULT_W4_COMPRESSED_FUSED_MAX_M)
    } else {
        m <= threshold
    }
}

fn dispatch_w4_alloc(
    runtime: &CudaRuntime,
    input: &Tensor<bf16>,
    w4: &W4AsymLinearWeight,
    bf16_opt: Option<&Tensor<bf16>>,
    threshold: usize,
) -> Result<Tensor<bf16>> {
    let m = input.numel() / w4.k;
    if use_fused_w4_linear(
        runtime.kernels().int4_linear().sm120,
        m,
        w4.k,
        bf16_opt.is_some(),
        threshold,
    ) {
        ops::linear_w4_asym(
            runtime,
            input,
            &w4.packed,
            &w4.scale_zeros,
            w4.n,
            w4.k,
            w4.group_size,
        )
    } else if let Some(bf16_w) = bf16_opt {
        ops::linear_bf16(runtime, input, bf16_w)
    } else {
        let mut deq = runtime.alloc_uninit::<bf16>(Shape::new([w4.n, w4.k]))?;
        let mut out_dims = input.dims().to_vec();
        let last = out_dims.len() - 1;
        out_dims[last] = w4.n;
        let mut out = runtime.alloc_bf16(Shape::new(out_dims))?;
        ops::linear_w4_asym_dequant_bf16_into(
            runtime,
            input,
            &w4.packed,
            &w4.scale_zeros,
            w4.n,
            w4.k,
            w4.group_size,
            &mut deq,
            &mut out,
        )?;
        Ok(out)
    }
}

#[inline]
pub(super) fn linear_dispatch(
    runtime: &CudaRuntime,
    input: &Tensor<bf16>,
    weight: &LinearWeight,
    precision: ResolvedStepPrecision,
) -> Result<Tensor<bf16>> {
    if precision.fp8_bank == ActiveFp8Bank::Prefill
        && precision.activation_quantization == ActivationQuantization::DynamicMxfp8Block32
        && let Some(mx) = weight.prefill_mxfp8.as_ref()
    {
        return ops::linear_mxfp8_block32(runtime, input, &mx.data, &mx.scales);
    }
    if precision.w4_enabled
        && let Some(w4) = weight.w4_asym.as_ref()
    {
        return dispatch_w4_alloc(
            runtime,
            input,
            w4,
            weight.bf16.as_ref(),
            precision.w4_dequant_prefill_threshold,
        );
    }
    match weight.fp8_for_bank(precision.fp8_bank) {
        Some(fp8)
            if precision.activation_quantization
                == ActivationQuantization::DynamicTensorwideE4M3 =>
        {
            ops::linear_fp8_e4m3_dynamic(runtime, input, &fp8.data, fp8.weight_scale)
        }
        Some(fp8) => ops::linear_fp8_e4m3(
            runtime,
            input,
            &fp8.data,
            fp8.activation_scale,
            fp8.weight_scale,
        ),
        None => match (&weight.bf16, &weight.w4_asym) {
            (Some(bf16_w), _) => ops::linear_bf16(runtime, input, bf16_w),
            (None, Some(w4)) => dispatch_w4_alloc(
                runtime,
                input,
                w4,
                None,
                precision.w4_dequant_prefill_threshold,
            ),
            (None, None) => anyhow::bail!("LinearWeight has neither BF16 nor W4 storage"),
        },
    }
}

#[inline]
pub(super) fn linear_dispatch_input(
    runtime: &CudaRuntime,
    input_bf16: Option<&Tensor<bf16>>,
    input_fp8: Option<&Tensor<u8>>,
    weight: &LinearWeight,
    precision: ResolvedStepPrecision,
) -> Result<Tensor<bf16>> {
    if precision.fp8_bank == ActiveFp8Bank::Prefill
        && precision.activation_quantization == ActivationQuantization::DynamicMxfp8Block32
        && let Some(mx) = weight.prefill_mxfp8.as_ref()
    {
        let input =
            input_bf16.context("linear_dispatch requires BF16 input for MXFP8 Block32 GEMM")?;
        return ops::linear_mxfp8_block32(runtime, input, &mx.data, &mx.scales);
    }
    if precision.w4_enabled
        && let Some(w4) = weight.w4_asym.as_ref()
    {
        let input = input_bf16.context("linear_dispatch requires BF16 input for W4A16 linear")?;
        return dispatch_w4_alloc(
            runtime,
            input,
            w4,
            weight.bf16.as_ref(),
            precision.w4_dequant_prefill_threshold,
        );
    }
    match (weight.fp8_for_bank(precision.fp8_bank), input_fp8) {
        (Some(fp8), Some(quantized)) => ops::linear_fp8_e4m3_from_fp8(
            runtime,
            quantized,
            &fp8.data,
            fp8.activation_scale,
            fp8.weight_scale,
        ),
        (Some(fp8), None)
            if precision.activation_quantization
                == ActivationQuantization::DynamicTensorwideE4M3 =>
        {
            let input = input_bf16
                .context("linear_dispatch requires BF16 input when FP8 input is absent")?;
            ops::linear_fp8_e4m3_dynamic(runtime, input, &fp8.data, fp8.weight_scale)
        }
        (Some(fp8), None) => {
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
        (None, _) => {
            let input =
                input_bf16.context("linear_dispatch requires BF16 input for non-FP8 GEMM")?;
            match (&weight.bf16, &weight.w4_asym) {
                (Some(bf16_w), _) => ops::linear_bf16(runtime, input, bf16_w),
                (None, Some(w4)) => dispatch_w4_alloc(
                    runtime,
                    input,
                    w4,
                    None,
                    precision.w4_dequant_prefill_threshold,
                ),
                (None, None) => anyhow::bail!("LinearWeight has neither BF16 nor W4 storage"),
            }
        }
    }
}

pub(super) struct LinearWorkspaceScratch<'a> {
    pub(super) fp8_act: &'a mut Tensor<u8>,
    pub(super) mxfp8_scales: &'a mut Tensor<u8>,
    pub(super) amax_scratch: &'a mut Tensor<u32>,
    pub(super) dyn_scale: &'a mut Tensor<f32>,
    pub(super) w4_dequant_scratch: &'a mut Option<Tensor<bf16>>,
}

fn dispatch_w4_into(
    runtime: &CudaRuntime,
    input: &Tensor<bf16>,
    w4: &W4AsymLinearWeight,
    bf16_opt: Option<&Tensor<bf16>>,
    threshold: usize,
    scratch: &mut LinearWorkspaceScratch<'_>,
    output: &mut Tensor<bf16>,
) -> Result<()> {
    let m = input.numel() / w4.k;
    if use_fused_w4_linear(
        runtime.kernels().int4_linear().sm120,
        m,
        w4.k,
        bf16_opt.is_some(),
        threshold,
    ) {
        ops::linear_w4_asym_into(
            runtime,
            input,
            &w4.packed,
            &w4.scale_zeros,
            w4.n,
            w4.k,
            w4.group_size,
            output,
        )
    } else if let Some(bf16_w) = bf16_opt {
        ops::linear_bf16_into(runtime, input, bf16_w, output)
    } else {
        let deq = ensure_w4_dequant_scratch(runtime, scratch.w4_dequant_scratch, w4.n * w4.k)?;
        ops::linear_w4_asym_dequant_bf16_into(
            runtime,
            input,
            &w4.packed,
            &w4.scale_zeros,
            w4.n,
            w4.k,
            w4.group_size,
            deq,
            output,
        )
    }
}

#[inline]
pub(super) fn linear_dispatch_into(
    runtime: &CudaRuntime,
    input: &Tensor<bf16>,
    weight: &LinearWeight,
    precision: ResolvedStepPrecision,
    scratch: &mut LinearWorkspaceScratch<'_>,
    output: &mut Tensor<bf16>,
) -> Result<()> {
    if precision.fp8_bank == ActiveFp8Bank::Prefill
        && precision.activation_quantization == ActivationQuantization::DynamicMxfp8Block32
        && let Some(mx) = weight.prefill_mxfp8.as_ref()
    {
        return ops::linear_mxfp8_block32_into(
            runtime,
            input,
            &mx.data,
            &mx.scales,
            scratch.fp8_act,
            scratch.mxfp8_scales,
            output,
        );
    }
    if precision.w4_enabled
        && let Some(w4) = weight.w4_asym.as_ref()
    {
        return dispatch_w4_into(
            runtime,
            input,
            w4,
            weight.bf16.as_ref(),
            precision.w4_dequant_prefill_threshold,
            scratch,
            output,
        );
    }
    match weight.fp8_for_bank(precision.fp8_bank) {
        Some(fp8)
            if precision.activation_quantization
                == ActivationQuantization::DynamicTensorwideE4M3 =>
        {
            ops::linear_fp8_e4m3_dynamic_into(
                runtime,
                input,
                &fp8.data,
                fp8.weight_scale,
                scratch.fp8_act,
                scratch.amax_scratch,
                scratch.dyn_scale,
                output,
            )
        }
        Some(fp8) => ops::linear_fp8_e4m3_into(
            runtime,
            input,
            &fp8.data,
            fp8.activation_scale,
            fp8.weight_scale,
            scratch.fp8_act,
            output,
        ),
        None => match (&weight.bf16, &weight.w4_asym) {
            (Some(bf16_w), _) => ops::linear_bf16_into(runtime, input, bf16_w, output),
            (None, Some(w4)) => dispatch_w4_into(
                runtime,
                input,
                w4,
                None,
                precision.w4_dequant_prefill_threshold,
                scratch,
                output,
            ),
            (None, None) => anyhow::bail!("LinearWeight has neither BF16 nor W4 storage"),
        },
    }
}

#[inline]
pub(super) fn lm_head_dispatch(
    runtime: &CudaRuntime,
    logits_input: &Tensor<bf16>,
    weights: &Lfm2Weights,
    precision: ResolvedStepPrecision,
) -> Result<Tensor<bf16>> {
    if precision.w4_enabled
        && let Some(w4) = weights.lm_head_w4_asym.as_ref()
    {
        let m = logits_input.numel() / w4.k;
        if m <= precision.w4_dequant_prefill_threshold {
            return ops::linear_w4_asym(
                runtime,
                logits_input,
                &w4.packed,
                &w4.scale_zeros,
                w4.n,
                w4.k,
                w4.group_size,
            );
        }
    }
    match weights.lm_head_fp8_for_bank(precision.fp8_bank) {
        Some(fp8) => ops::linear_fp8_e4m3(
            runtime,
            logits_input,
            &fp8.data,
            fp8.activation_scale,
            fp8.weight_scale,
        ),
        None => ops::linear_bf16(runtime, logits_input, &weights.embedding),
    }
}

#[inline]
pub(super) fn lm_head_last_row_dispatch(
    runtime: &CudaRuntime,
    normalized: &Tensor<bf16>,
    weights: &Lfm2Weights,
    precision: ResolvedStepPrecision,
) -> Result<Tensor<bf16>> {
    if precision.w4_enabled
        && let Some(w4) = weights.lm_head_w4_asym.as_ref()
    {
        return ops::linear_last_row_w4_asym(
            runtime,
            normalized,
            &w4.packed,
            &w4.scale_zeros,
            w4.n,
            w4.k,
            w4.group_size,
        );
    }
    match weights.lm_head_fp8_for_bank(precision.fp8_bank) {
        Some(fp8) => ops::linear_last_row_fp8_e4m3(
            runtime,
            normalized,
            &fp8.data,
            fp8.activation_scale,
            fp8.weight_scale,
        ),
        None => ops::linear_last_row_bf16(runtime, normalized, &weights.embedding),
    }
}
