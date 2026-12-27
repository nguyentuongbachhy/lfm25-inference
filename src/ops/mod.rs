mod attention;
mod attention_async_fast;
#[cfg(test)]
mod attention_async_fast_tests;
mod attention_fused;
#[cfg(test)]
mod attention_regression_tests;
#[cfg(test)]
mod attention_splitk_bench_tests;
#[cfg(test)]
mod attention_splitk_tests;
mod embedding;
mod gather;
mod gptq;
mod linear;
mod mok_dispatch;
#[cfg(test)]
mod mok_dispatch_bench_tests;
#[cfg(test)]
mod mok_fast_exp_bench_tests;
#[cfg(test)]
mod mok_fused_bench_tests;
pub(crate) mod prefill_dispatch;
mod qk_postprocess;
mod rms_norm;
mod rope;
mod sampling;
mod sampling_dispatch;
mod short_conv;
mod silu_mul;
mod splitk_policy;

#[cfg(test)]
pub(crate) use attention::paged_attention_lfm2_bf16_sync;
pub(crate) use attention::{
    HybridRaggedAttentionInput, PagedHybridFlashAttentionInput, hybrid_ragged_attention_lfm2_bf16,
    paged_hybrid_ragged_flash_attention_lfm2_bf16_into,
};
pub use attention::{prefill_attention_lfm2_bf16, segmented_prefill_attention_lfm2_bf16};
#[cfg(test)]
pub(crate) use attention_async_fast::paged_ragged_attention_fast_lfm2_bf16;
pub(crate) use attention_async_fast::{
    FastRaggedAttentionInput, paged_attention_fast_lfm2_bf16, paged_attention_splitk_lfm2_bf16,
    paged_ragged_attention_fast_lfm2_bf16_into, paged_ragged_attention_splitk_lfm2_bf16_into,
    splitk_workspace_elements,
};
#[cfg(test)]
pub(crate) use attention_fused::fused_ragged_paged_attention_decode_lfm2_bf16;
pub(crate) use attention_fused::{
    FusedAttentionInput, FusedPagedAttentionInput, FusedRaggedAttentionInput,
    fused_paged_attention_decode_lfm2_bf16, fused_ragged_paged_attention_decode_lfm2_bf16_into,
};
pub use embedding::embedding_bf16;
pub(crate) use embedding::embedding_bf16_into;
pub use gather::gather_rows_bf16;
pub(crate) use gather::gather_rows_bf16_into;
#[cfg(test)]
pub(crate) use gptq::PreparedGptqHessian;
pub(crate) use gptq::{
    gptq_accumulate_hessian, gptq_prepare_hessian_inverse_chol, gptq_quantize_weight_w4_asym,
};
pub use linear::{linear_bf16, linear_last_row_bf16};
pub(crate) use linear::{
    linear_bf16_into, linear_fp8_e4m3, linear_fp8_e4m3_dynamic, linear_fp8_e4m3_dynamic_into,
    linear_fp8_e4m3_from_fp8, linear_fp8_e4m3_from_fp8_into, linear_fp8_e4m3_into,
    linear_last_row_fp8_e4m3, linear_last_row_w4_asym, linear_mxfp8_block32,
    linear_mxfp8_block32_into, linear_mxfp8_prequantized_into, linear_w4_asym,
    linear_w4_asym_dequant_bf16_into, linear_w4_asym_into, quantize_weight_e4m3,
    quantize_weight_mxfp8_block32, quantize_weight_w4_asym,
};
pub(crate) use mok_dispatch::should_use_mok_one_kernel;
pub(crate) use qk_postprocess::{
    QkPostprocessInput, qk_norm_rope_kv_write_arena_decode_bf16, qk_norm_rope_kv_write_decode_bf16,
};
pub(crate) use rms_norm::{
    FusedResidualRmsNormFp8Args, residual_rms_norm_bf16_into, residual_rms_norm_bf16_to_e4m3_into,
    rms_norm_bf16_into,
};
pub use rms_norm::{residual_rms_norm_bf16, rms_norm_bf16};
pub use rope::rope_qk_bf16_inplace;
pub(crate) use sampling::{BatchedSamplingParams, SamplingWorkspace, sample_rows_bf16_into};
pub(crate) use sampling_dispatch::argmax_rows_bf16_into;
#[cfg(test)]
pub(crate) use sampling_dispatch::set_atomic_argmax_test_override;
pub use sampling_dispatch::{argmax_bf16, argmax_rows_bf16};
pub(crate) use short_conv::short_conv_segmented_lfm2_bf16_into;
pub use short_conv::{
    short_conv_lfm2_bf16, short_conv_lfm2_bf16_with_history, short_conv_segmented_lfm2_bf16,
};
pub use silu_mul::silu_mul_packed_bf16;
pub(crate) use silu_mul::{
    silu_mul_packed_bf16_into, silu_mul_packed_bf16_to_e4m3, silu_mul_packed_bf16_to_e4m3_into,
    silu_mul_packed_bf16_to_mxfp8_vec32_into,
};
pub(crate) use splitk_policy::splitk_decode_splits;
