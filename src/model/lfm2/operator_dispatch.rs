use anyhow::{Context as _, Result};
use half::bf16;

use crate::{
    cuda::CudaRuntime,
    ops,
    precision::{ActiveFp8Bank, ResolvedStepPrecision},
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
    match weight.fp8_for_bank(precision.fp8_bank) {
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
    match (weight.fp8_for_bank(precision.fp8_bank), input_fp8) {
        (Some(fp8), Some(quantized)) => ops::linear_fp8_e4m3_from_fp8(
            runtime,
            quantized,
            &fp8.data,
            fp8.activation_scale,
            fp8.weight_scale,
        ),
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
