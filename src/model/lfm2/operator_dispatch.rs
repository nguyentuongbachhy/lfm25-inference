use anyhow::{Context as _, Result};
use half::bf16;

use crate::{
    cuda::CudaRuntime,
    ops,
    precision::{ActivationQuantization, ActiveFp8Bank, ResolvedStepPrecision},
    tensor::Tensor,
};

use super::weights::{Lfm2Weights, LinearWeight};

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
        None => ops::linear_bf16(runtime, input, &weight.bf16),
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
        let input = input_bf16
            .context("linear_dispatch requires BF16 input for MXFP8 Block32 GEMM")?;
        return ops::linear_mxfp8_block32(runtime, input, &mx.data, &mx.scales);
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
            ops::linear_bf16(runtime, input, &weight.bf16)
        }
    }
}

pub(super) struct LinearWorkspaceScratch<'a> {
    pub(super) fp8_act: &'a mut Tensor<u8>,
    pub(super) mxfp8_scales: &'a mut Tensor<u8>,
    pub(super) amax_scratch: &'a mut Tensor<u32>,
    pub(super) dyn_scale: &'a mut Tensor<f32>,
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
        None => ops::linear_bf16_into(runtime, input, &weight.bf16, output),
    }
}

#[inline]
pub(super) fn lm_head_dispatch(
    runtime: &CudaRuntime,
    logits_input: &Tensor<bf16>,
    weights: &Lfm2Weights,
    bank: ActiveFp8Bank,
) -> Result<Tensor<bf16>> {
    match weights.lm_head_fp8_for_bank(bank) {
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
    bank: ActiveFp8Bank,
) -> Result<Tensor<bf16>> {
    match weights.lm_head_fp8_for_bank(bank) {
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
