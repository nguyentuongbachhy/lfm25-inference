use anyhow::{Result, ensure};
use half::bf16;

use crate::{
    cuda::{CudaRuntime, Fp8LinearConfig, Fp8ScaleMode},
    precision::ScalarScale,
    tensor::{Shape, Tensor},
};

pub(crate) fn quantize_weight_e4m3(
    runtime: &CudaRuntime,
    weight: &Tensor<bf16>,
    scale: ScalarScale,
) -> Result<Tensor<u8>> {
    ensure!(weight.numel() > 0, "cannot quantize an empty weight");
    let mut output = runtime.alloc_uninit::<u8>(weight.shape().clone())?;
    unsafe {
        runtime.kernels().fp8_quantize().launch_bf16_e4m3(
            runtime.stream(),
            weight.storage(),
            output.storage_mut(),
            weight.numel(),
            scale.quantize_multiplier,
        )?;
    }
    Ok(output)
}

pub(crate) fn linear_fp8_e4m3_into(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    weight: &Tensor<u8>,
    activation_scale: ScalarScale,
    weight_scale: ScalarScale,
    quantized_input: &mut Tensor<u8>,
    output: &mut Tensor<bf16>,
) -> Result<()> {
    ensure!(x.rank() >= 1, "FP8 linear input must have rank >= 1");
    ensure!(weight.rank() == 2, "FP8 linear weight must have rank 2");
    ensure!(
        x.numel() > 0 && weight.numel() > 0,
        "FP8 linear does not support empty tensors"
    );
    let k = x.dims()[x.rank() - 1];
    let n = weight.dims()[0];
    ensure!(weight.dims()[1] == k, "FP8 linear K mismatch");
    let m = x.numel() / k;
    let mut output_dims = x.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;

    quantized_input.set_logical_shape(x.shape().clone())?;
    unsafe {
        runtime.kernels().fp8_quantize().launch_bf16_e4m3(
            runtime.stream(),
            x.storage(),
            quantized_input.storage_mut(),
            x.numel(),
            activation_scale.quantize_multiplier,
        )?;
    }
    output.set_logical_shape(Shape::new(output_dims))?;
    unsafe {
        runtime.blaslt().linear_fp8_scaled(
            quantized_input.storage(),
            weight.storage(),
            output.storage_mut(),
            Fp8LinearConfig {
                m,
                n,
                k,
                scale_mode: Fp8ScaleMode::Tensorwide,
                output_scale: activation_scale.dequantize_multiplier
                    * weight_scale.dequantize_multiplier,
            },
        )?;
    }
    Ok(())
}

pub(crate) fn linear_fp8_e4m3(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    weight: &Tensor<u8>,
    activation_scale: ScalarScale,
    weight_scale: ScalarScale,
) -> Result<Tensor<bf16>> {
    ensure!(x.rank() >= 1, "FP8 linear input must have rank >= 1");
    ensure!(weight.rank() == 2, "FP8 linear weight must have rank 2");
    let n = weight.dims()[0];
    let mut output_dims = x.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;
    let mut quantized_input = runtime.alloc_fp8(x.shape().clone())?;
    let mut output = runtime.alloc_bf16(Shape::new(output_dims))?;
    linear_fp8_e4m3_into(
        runtime,
        x,
        weight,
        activation_scale,
        weight_scale,
        &mut quantized_input,
        &mut output,
    )?;
    Ok(output)
}

pub(crate) fn quantize_weight_mxfp8_block32(
    runtime: &CudaRuntime,
    weight: &Tensor<bf16>,
) -> Result<(Tensor<u8>, Tensor<u8>)> {
    ensure!(weight.rank() == 2, "MXFP8 weight must have rank 2");
    let n = weight.dims()[0];
    let k = weight.dims()[1];
    ensure!(
        n > 0 && k > 0 && k.is_multiple_of(32),
        "invalid MXFP8 weight shape {:?}",
        weight.dims()
    );
    let scale_len = crate::cuda::mxfp8_scale_storage_len(n, k)?;
    let mut data = runtime.alloc_uninit::<u8>(weight.shape().clone())?;
    let mut scales = runtime.zeros::<u8>(Shape::new([scale_len]))?;
    unsafe {
        runtime.kernels().fp8_quantize().launch_bf16_mxfp8_vec32(
            runtime.stream(),
            weight.storage(),
            data.storage_mut(),
            scales.storage_mut(),
            n,
            k,
        )?;
    }
    Ok((data, scales))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_mxfp8_prequantized_into(
    runtime: &CudaRuntime,
    quantized_input: &Tensor<u8>,
    act_scales: &Tensor<u8>,
    weight_data: &Tensor<u8>,
    weight_scales: &Tensor<u8>,
    output: &mut Tensor<bf16>,
) -> Result<()> {
    ensure!(
        quantized_input.rank() >= 1,
        "MXFP8 linear input must have rank >= 1"
    );
    ensure!(
        weight_data.rank() == 2,
        "MXFP8 linear weight must have rank 2"
    );
    let k = quantized_input.dims()[quantized_input.rank() - 1];
    let n = weight_data.dims()[0];
    ensure!(weight_data.dims()[1] == k, "MXFP8 linear K mismatch");
    ensure!(k.is_multiple_of(32), "MXFP8 K must be divisible by 32");
    let m = quantized_input.numel() / k;
    let mut output_dims = quantized_input.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;
    output.set_logical_shape(Shape::new(output_dims))?;
    unsafe {
        let _ = runtime.blaslt().linear_mxfp8_block32(
            quantized_input.storage(),
            act_scales.storage(),
            weight_data.storage(),
            weight_scales.storage(),
            output.storage_mut(),
            m,
            n,
            k,
            true,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_mxfp8_block32_into(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    weight_data: &Tensor<u8>,
    weight_scales: &Tensor<u8>,
    quantized_input: &mut Tensor<u8>,
    act_scales: &mut Tensor<u8>,
    output: &mut Tensor<bf16>,
) -> Result<()> {
    ensure!(x.rank() >= 1, "MXFP8 linear input must have rank >= 1");
    ensure!(
        weight_data.rank() == 2,
        "MXFP8 linear weight must have rank 2"
    );
    let k = x.dims()[x.rank() - 1];
    ensure!(weight_data.dims()[1] == k, "MXFP8 linear K mismatch");
    ensure!(k.is_multiple_of(32), "MXFP8 K must be divisible by 32");
    let m = x.numel() / k;
    let act_scale_len = crate::cuda::mxfp8_scale_storage_len(m, k)?;
    quantized_input.set_logical_shape(x.shape().clone())?;
    act_scales.set_logical_shape(Shape::new([act_scale_len]))?;
    if !m.is_multiple_of(128) || !k.is_multiple_of(128) {
        let mut view = act_scales
            .storage_mut()
            .try_slice_mut(0..act_scale_len)
            .ok_or_else(|| anyhow::anyhow!("MXFP8 act scale slice invalid"))?;
        runtime.stream().memset_zeros(&mut view)?;
    }
    unsafe {
        runtime.kernels().fp8_quantize().launch_bf16_mxfp8_vec32(
            runtime.stream(),
            x.storage(),
            quantized_input.storage_mut(),
            act_scales.storage_mut(),
            m,
            k,
        )?;
    }
    linear_mxfp8_prequantized_into(
        runtime,
        quantized_input,
        act_scales,
        weight_data,
        weight_scales,
        output,
    )
}

pub(crate) fn linear_mxfp8_block32(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    weight_data: &Tensor<u8>,
    weight_scales: &Tensor<u8>,
) -> Result<Tensor<bf16>> {
    ensure!(x.rank() >= 1, "MXFP8 linear input must have rank >= 1");
    ensure!(
        weight_data.rank() == 2,
        "MXFP8 linear weight must have rank 2"
    );
    let k = x.dims()[x.rank() - 1];
    let n = weight_data.dims()[0];
    let m = x.numel() / k;
    let mut output_dims = x.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;
    let act_scale_len = crate::cuda::mxfp8_scale_storage_len(m, k)?;
    let mut quantized_input = runtime.alloc_fp8(x.shape().clone())?;
    let mut act_scales = runtime.alloc_fp8(Shape::new([act_scale_len]))?;
    let mut output = runtime.alloc_bf16(Shape::new(output_dims))?;
    linear_mxfp8_block32_into(
        runtime,
        x,
        weight_data,
        weight_scales,
        &mut quantized_input,
        &mut act_scales,
        &mut output,
    )?;
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_fp8_e4m3_dynamic_into(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    weight: &Tensor<u8>,
    weight_scale: ScalarScale,
    quantized_input: &mut Tensor<u8>,
    amax_scratch: &mut Tensor<u32>,
    act_dequant_scale: &mut Tensor<f32>,
    output: &mut Tensor<bf16>,
) -> Result<()> {
    ensure!(
        x.rank() >= 1,
        "dynamic FP8 linear input must have rank >= 1"
    );
    ensure!(
        weight.rank() == 2,
        "dynamic FP8 linear weight must have rank 2"
    );
    ensure!(
        x.numel() > 0 && weight.numel() > 0,
        "dynamic FP8 linear does not support empty tensors"
    );
    let k = x.dims()[x.rank() - 1];
    let n = weight.dims()[0];
    ensure!(weight.dims()[1] == k, "dynamic FP8 linear K mismatch");
    let m = x.numel() / k;
    let mut output_dims = x.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;

    quantized_input.set_logical_shape(x.shape().clone())?;
    unsafe {
        runtime.kernels().fp8_quantize().launch_bf16_e4m3_dynamic(
            runtime.stream(),
            x.storage(),
            quantized_input.storage_mut(),
            amax_scratch.storage_mut(),
            act_dequant_scale.storage_mut(),
            x.numel(),
        )?;
    }
    output.set_logical_shape(Shape::new(output_dims))?;
    unsafe {
        runtime.blaslt().linear_fp8_dynamic_a_scale(
            quantized_input.storage(),
            act_dequant_scale.storage(),
            weight.storage(),
            weight_scale.dequantize_multiplier,
            output.storage_mut(),
            m,
            n,
            k,
        )?;
    }
    Ok(())
}

pub(crate) fn linear_fp8_e4m3_dynamic(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    weight: &Tensor<u8>,
    weight_scale: ScalarScale,
) -> Result<Tensor<bf16>> {
    ensure!(
        x.rank() >= 1,
        "dynamic FP8 linear input must have rank >= 1"
    );
    ensure!(
        weight.rank() == 2,
        "dynamic FP8 linear weight must have rank 2"
    );
    let n = weight.dims()[0];
    let mut output_dims = x.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;
    let mut quantized_input = runtime.alloc_fp8(x.shape().clone())?;
    let mut amax_scratch = runtime.alloc_u32(Shape::new([1]))?;
    let mut act_dequant_scale = runtime.alloc_uninit::<f32>(Shape::new([1]))?;
    let mut output = runtime.alloc_bf16(Shape::new(output_dims))?;
    linear_fp8_e4m3_dynamic_into(
        runtime,
        x,
        weight,
        weight_scale,
        &mut quantized_input,
        &mut amax_scratch,
        &mut act_dequant_scale,
        &mut output,
    )?;
    Ok(output)
}

pub(crate) fn linear_fp8_e4m3_from_fp8_into(
    runtime: &CudaRuntime,
    quantized_input: &Tensor<u8>,
    weight: &Tensor<u8>,
    activation_scale: ScalarScale,
    weight_scale: ScalarScale,
    output: &mut Tensor<bf16>,
) -> Result<()> {
    ensure!(
        quantized_input.rank() >= 1,
        "FP8 linear input must have rank >= 1"
    );
    ensure!(weight.rank() == 2, "FP8 linear weight must have rank 2");
    ensure!(
        quantized_input.numel() > 0 && weight.numel() > 0,
        "FP8 linear does not support empty tensors"
    );
    let k = quantized_input.dims()[quantized_input.rank() - 1];
    let n = weight.dims()[0];
    ensure!(weight.dims()[1] == k, "FP8 linear K mismatch");
    let m = quantized_input.numel() / k;
    let mut output_dims = quantized_input.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;
    output.set_logical_shape(Shape::new(output_dims))?;
    unsafe {
        runtime.blaslt().linear_fp8_scaled(
            quantized_input.storage(),
            weight.storage(),
            output.storage_mut(),
            Fp8LinearConfig {
                m,
                n,
                k,
                scale_mode: Fp8ScaleMode::Tensorwide,
                output_scale: activation_scale.dequantize_multiplier
                    * weight_scale.dequantize_multiplier,
            },
        )?;
    }
    Ok(())
}

pub(crate) fn linear_fp8_e4m3_from_fp8(
    runtime: &CudaRuntime,
    quantized_input: &Tensor<u8>,
    weight: &Tensor<u8>,
    activation_scale: ScalarScale,
    weight_scale: ScalarScale,
) -> Result<Tensor<bf16>> {
    ensure!(
        quantized_input.rank() >= 1,
        "FP8 linear input must have rank >= 1"
    );
    ensure!(weight.rank() == 2, "FP8 linear weight must have rank 2");
    let n = weight.dims()[0];
    let mut output_dims = quantized_input.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;
    let mut output = runtime.alloc_bf16(Shape::new(output_dims))?;
    linear_fp8_e4m3_from_fp8_into(
        runtime,
        quantized_input,
        weight,
        activation_scale,
        weight_scale,
        &mut output,
    )?;
    Ok(output)
}

pub fn linear_bf16(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    weight: &Tensor<bf16>,
) -> Result<Tensor<bf16>> {
    ensure!(x.rank() >= 1, "linear input must have rank >= 1");
    ensure!(
        weight.rank() == 2,
        "linear weight must have rank 2, got {:?}",
        weight.dims()
    );
    let n = weight.dims()[0];
    let mut output_dims = x.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;
    let mut out = runtime.alloc_bf16(Shape::new(output_dims))?;
    linear_bf16_into(runtime, x, weight, &mut out)?;
    Ok(out)
}

pub(crate) fn linear_bf16_into(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    weight: &Tensor<bf16>,
    out: &mut Tensor<bf16>,
) -> Result<()> {
    ensure!(x.rank() >= 1, "linear input must have rank >= 1");
    ensure!(
        weight.rank() == 2,
        "linear weight must have rank 2, got {:?}",
        weight.dims()
    );
    ensure!(x.numel() > 0, "linear does not support empty input");
    ensure!(weight.numel() > 0, "linear does not support empty weight");
    let k = x.dims()[x.rank() - 1];
    let n = weight.dims()[0];
    let weight_k = weight.dims()[1];
    ensure!(
        k == weight_k,
        "linear dimension mismatch: input K={k}, weight={:?}",
        weight.dims()
    );
    let m = x.numel() / k;
    let mut output_dims = x.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;
    out.set_logical_shape(Shape::new(output_dims))?;
    unsafe {
        runtime
            .blaslt()
            .linear_bf16(x.storage(), weight.storage(), out.storage_mut(), m, n, k)?;
    }
    Ok(())
}

pub fn linear_last_row_bf16(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    weight: &Tensor<bf16>,
) -> Result<Tensor<bf16>> {
    ensure!(
        x.rank() == 2,
        "linear_last_row input must have rank 2, got {:?}",
        x.dims()
    );
    ensure!(
        weight.rank() == 2,
        "linear_last_row weight must have rank 2, got {:?}",
        weight.dims()
    );
    let rows = x.dims()[0];
    let k = x.dims()[1];
    let n = weight.dims()[0];
    ensure!(
        rows > 0 && k > 0 && n > 0,
        "linear_last_row does not support empty tensors"
    );
    ensure!(
        weight.dims()[1] == k,
        "linear_last_row dimension mismatch: input K={k}, weight={:?}",
        weight.dims()
    );
    let start = (rows - 1)
        .checked_mul(k)
        .ok_or_else(|| anyhow::anyhow!("linear_last_row offset overflow"))?;
    let end = start
        .checked_add(k)
        .ok_or_else(|| anyhow::anyhow!("linear_last_row range overflow"))?;
    let last_row = x
        .storage()
        .try_slice(start..end)
        .ok_or_else(|| anyhow::anyhow!("linear_last_row storage range is invalid"))?;
    let mut out = runtime.alloc_bf16(Shape::new([1, n]))?;
    unsafe {
        runtime
            .blaslt()
            .linear_bf16(&last_row, weight.storage(), out.storage_mut(), 1, n, k)?;
    }
    Ok(out)
}

pub(crate) fn linear_last_row_fp8_e4m3(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    weight: &Tensor<u8>,
    activation_scale: ScalarScale,
    weight_scale: ScalarScale,
) -> Result<Tensor<bf16>> {
    ensure!(x.rank() == 2, "FP8 last-row input must have rank 2");
    ensure!(weight.rank() == 2, "FP8 last-row weight must have rank 2");
    let rows = x.dims()[0];
    let k = x.dims()[1];
    let n = weight.dims()[0];
    ensure!(
        rows > 0 && k > 0 && weight.dims()[1] == k,
        "FP8 last-row shape mismatch"
    );
    let start = (rows - 1)
        .checked_mul(k)
        .ok_or_else(|| anyhow::anyhow!("FP8 last-row offset overflow"))?;
    let end = start
        .checked_add(k)
        .ok_or_else(|| anyhow::anyhow!("FP8 last-row range overflow"))?;
    let last_row = x
        .storage()
        .try_slice(start..end)
        .ok_or_else(|| anyhow::anyhow!("FP8 last-row storage range is invalid"))?;
    let mut quantized_input = runtime.alloc_fp8(Shape::new([1, k]))?;
    unsafe {
        runtime.kernels().fp8_quantize().launch_bf16_e4m3_view(
            runtime.stream(),
            &last_row,
            quantized_input.storage_mut(),
            k,
            activation_scale.quantize_multiplier,
        )?;
    }
    let mut output = runtime.alloc_bf16(Shape::new([1, n]))?;
    unsafe {
        runtime.blaslt().linear_fp8_scaled(
            quantized_input.storage(),
            weight.storage(),
            output.storage_mut(),
            Fp8LinearConfig {
                m: 1,
                n,
                k,
                scale_mode: Fp8ScaleMode::Tensorwide,
                output_scale: activation_scale.dequantize_multiplier
                    * weight_scale.dequantize_multiplier,
            },
        )?;
    }
    Ok(output)
}

pub(crate) fn quantize_weight_w4_asym(
    runtime: &CudaRuntime,
    weight: &Tensor<bf16>,
    group_size: usize,
    use_mse_clip: bool,
) -> Result<(Tensor<u32>, Tensor<u32>)> {
    ensure!(weight.rank() == 2, "W4A16 weight must have rank 2");
    let n = weight.dims()[0];
    let k = weight.dims()[1];
    ensure!(
        n > 0 && k > 0 && k.is_multiple_of(32) && k.is_multiple_of(group_size),
        "invalid W4A16 weight shape {:?} for group_size={group_size}",
        weight.dims()
    );
    let mut packed = runtime.alloc_uninit::<u32>(Shape::new([n, k / 8]))?;
    let mut scale_zeros = runtime.alloc_uninit::<u32>(Shape::new([n, k / group_size]))?;
    unsafe {
        runtime.kernels().int4_linear().launch_quantize_asym(
            runtime.stream(),
            weight.storage(),
            packed.storage_mut(),
            scale_zeros.storage_mut(),
            n,
            k,
            group_size,
            use_mse_clip,
        )?;
    }
    Ok((packed, scale_zeros))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_w4_asym_into(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    packed: &Tensor<u32>,
    scale_zeros: &Tensor<u32>,
    n: usize,
    k: usize,
    group_size: usize,
    output: &mut Tensor<bf16>,
) -> Result<()> {
    ensure!(x.rank() >= 1, "W4A16 linear input must have rank >= 1");
    let x_k = x.dims()[x.rank() - 1];
    ensure!(
        x_k == k,
        "W4A16 linear K mismatch: input {x_k} vs weight {k}"
    );
    let m = x.numel() / k;
    ensure!(
        m > 0 && n > 0,
        "W4A16 linear does not support empty tensors"
    );
    let mut output_dims = x.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;
    output.set_logical_shape(Shape::new(output_dims))?;
    unsafe {
        runtime.kernels().int4_linear().launch_linear_asym(
            runtime.stream(),
            x.storage(),
            packed.storage(),
            scale_zeros.storage(),
            output.storage_mut(),
            m,
            n,
            k,
            group_size,
        )?;
    }
    Ok(())
}

pub(crate) fn linear_w4_asym(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    packed: &Tensor<u32>,
    scale_zeros: &Tensor<u32>,
    n: usize,
    k: usize,
    group_size: usize,
) -> Result<Tensor<bf16>> {
    ensure!(x.rank() >= 1, "W4A16 linear input must have rank >= 1");
    let mut output_dims = x.dims().to_vec();
    let last = output_dims.len() - 1;
    output_dims[last] = n;
    let mut output = runtime.alloc_bf16(Shape::new(output_dims))?;
    linear_w4_asym_into(
        runtime,
        x,
        packed,
        scale_zeros,
        n,
        k,
        group_size,
        &mut output,
    )?;
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_w4_asym_dequant_bf16_into(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    packed: &Tensor<u32>,
    scale_zeros: &Tensor<u32>,
    n: usize,
    k: usize,
    group_size: usize,
    dequant_scratch: &mut Tensor<bf16>,
    output: &mut Tensor<bf16>,
) -> Result<()> {
    dequant_scratch.set_logical_shape(Shape::new([n, k]))?;
    unsafe {
        runtime.kernels().int4_linear().launch_dequant_asym(
            runtime.stream(),
            packed.storage(),
            scale_zeros.storage(),
            dequant_scratch.storage_mut(),
            n,
            k,
            group_size,
        )?;
    }
    linear_bf16_into(runtime, x, dequant_scratch, output)
}

pub(crate) fn linear_last_row_w4_asym(
    runtime: &CudaRuntime,
    x: &Tensor<bf16>,
    packed: &Tensor<u32>,
    scale_zeros: &Tensor<u32>,
    n: usize,
    k: usize,
    group_size: usize,
) -> Result<Tensor<bf16>> {
    ensure!(x.rank() == 2, "W4A16 last-row linear expects rank-2 input");
    let rows = x.dims()[0];
    let x_k = x.dims()[1];
    ensure!(rows > 0 && x_k == k, "W4A16 last-row linear shape mismatch");
    let offset = (rows - 1) * k;
    let last_row = x
        .storage()
        .try_slice(offset..offset + k)
        .ok_or_else(|| anyhow::anyhow!("W4A16 last-row slice out of bounds"))?;
    let mut output = runtime.alloc_bf16(Shape::new([1, n]))?;
    unsafe {
        runtime.kernels().int4_linear().launch_linear_asym_view(
            runtime.stream(),
            &last_row,
            packed.storage(),
            scale_zeros.storage(),
            output.storage_mut(),
            1,
            n,
            k,
            group_size,
        )?;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use half::bf16;

    use crate::{
        cuda::{
            CudaRuntime,
            testing::{assert_close_bf16, readback},
        },
        tensor::Shape,
    };

    use super::*;

    #[test]
    fn linear_bf16_preserves_prefix_shape() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let x_host = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].map(bf16::from_f32);
        let weight_host = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0].map(bf16::from_f32);
        let x = runtime.upload(&x_host, Shape::new([2, 2, 2]))?;
        let weight = runtime.upload(&weight_host, Shape::new([3, 2]))?;
        let out = linear_bf16(&runtime, &x, &weight)?;
        assert_eq!(out.dims(), &[2, 2, 3]);
        let expected =
            [1.0, 2.0, 3.0, 3.0, 4.0, 7.0, 5.0, 6.0, 11.0, 7.0, 8.0, 15.0].map(bf16::from_f32);
        assert_close_bf16(&readback(&runtime, &out)?, &expected, 0.01, 0.01);
        Ok(())
    }

    #[test]
    fn linear_rejects_k_mismatch() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let x = runtime.upload(&[bf16::from_f32(1.0); 8], Shape::new([2, 4]))?;
        let weight = runtime.upload(&[bf16::from_f32(1.0); 15], Shape::new([3, 5]))?;
        assert!(linear_bf16(&runtime, &x, &weight).is_err());
        Ok(())
    }

    #[test]
    fn linear_last_row_uses_input_storage_without_copy() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let x = runtime.upload(
            &[1.0, 2.0, 10.0, 20.0].map(bf16::from_f32),
            Shape::new([2, 2]),
        )?;
        let weight = runtime.upload(
            &[1.0, 0.0, 0.0, 1.0].map(bf16::from_f32),
            Shape::new([2, 2]),
        )?;
        let out = linear_last_row_bf16(&runtime, &x, &weight)?;
        assert_eq!(out.dims(), &[1, 2]);
        assert_close_bf16(
            &readback(&runtime, &out)?,
            &[10.0, 20.0].map(bf16::from_f32),
            0.01,
            0.01,
        );
        Ok(())
    }

    #[test]
    fn m51_sm120_w4_dispatch_boundaries_and_parity() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        // Cover odd N, unaligned N, small N (<=512, <=2048), large N (>2048),
        // K=32 fallback, K=64 (1 tile), K=128 (2 tiles), K=256 (3+ tiles), g=32 & g=64.
        let shapes = [
            (95usize, 64usize, 32usize),
            (96, 128, 64),
            (128, 32, 32),
            (512, 256, 32),
            (2048, 256, 32),
            (2560, 256, 64),
        ];
        let test_ms = [1usize, 2, 3, 4, 16, 17, 32, 33, 64, 65, 96, 112, 113, 128];
        for (n, k, g) in shapes {
            let w_host: Vec<bf16> = (0..n * k)
                .map(|i| bf16::from_f32((((i * 37) % 101) as f32 - 50.0) * 0.008))
                .collect();
            let w_bf16 = runtime.upload(&w_host, Shape::new([n, k]))?;
            let (packed, sz) = quantize_weight_w4_asym(&runtime, &w_bf16, g, true)?;
            let mut deq = runtime.alloc_uninit::<bf16>(Shape::new([n, k]))?;
            unsafe {
                runtime.kernels().int4_linear().launch_dequant_asym(
                    runtime.stream(),
                    packed.storage(),
                    sz.storage(),
                    deq.storage_mut(),
                    n,
                    k,
                    g,
                )?;
            }
            for &m in &test_ms {
                if n >= 2048 && ![1, 2, 3, 16, 17, 32, 33, 64, 96, 128].contains(&m) {
                    continue;
                }
                let x_host: Vec<bf16> = (0..m * k)
                    .map(|i| bf16::from_f32((((i * 19) % 89) as f32 - 44.0) * 0.012))
                    .collect();
                let x = runtime.upload(&x_host, Shape::new([m, k]))?;
                let out = linear_w4_asym(&runtime, &x, &packed, &sz, n, k, g)?;
                let ref_out = linear_bf16(&runtime, &x, &deq)?;
                let got = readback(&runtime, &out)?;
                let exp = readback(&runtime, &ref_out)?;
                let (mut e2, mut r2, mut g2, mut dot) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for (&gv, &ev) in got.iter().zip(exp.iter()) {
                    let gf = f64::from(gv.to_f32());
                    let ef = f64::from(ev.to_f32());
                    assert!(
                        gf.is_finite(),
                        "non-finite output for N={n} K={k} g={g} M={m}"
                    );
                    e2 += (gf - ef) * (gf - ef);
                    r2 += ef * ef;
                    g2 += gf * gf;
                    dot += gf * ef;
                }
                let nrmse = (e2 / r2.max(1e-12)).sqrt();
                let cos = dot / (r2 * g2).sqrt().max(1e-12);
                assert!(
                    cos > 0.9995 && nrmse < 0.025,
                    "W4 SM120 parity fail N={n} K={k} g={g} M={m}: nrmse={nrmse:.5} cos={cos:.6}"
                );
            }
        }
        Ok(())
    }
}
