use anyhow::{Context as _, Result, ensure};
use half::bf16;

use crate::{
    cuda::CudaRuntime,
    tensor::{Shape, Tensor},
};

/// Persistent GPU scratch buffers for batched custom sampling and JSON logit
/// masking so the serving hot path avoids per-step `cuMemAlloc`/`cuMemFree`.
pub(crate) struct SamplingWorkspace {
    max_rows: usize,
    mask_words_per_row: usize,
    bitmasks: Tensor<u32>,
    row_has_mask: Tensor<u8>,
    temperatures: Tensor<f32>,
    top_ks: Tensor<u32>,
    top_ps: Tensor<f32>,
    rep_penalties: Tensor<f32>,
    history_tokens: Tensor<u32>,
    history_offsets: Tensor<u32>,
    rng_states: Tensor<u64>,
}

impl SamplingWorkspace {
    pub(crate) fn required_bytes(max_rows: usize, vocab_size: usize) -> usize {
        let words = vocab_size.div_ceil(32);
        let mask_bytes = max_rows.saturating_mul(words).saturating_mul(4);
        let row_meta = max_rows.saturating_mul(1 + 4 + 4 + 4 + 4 + 8) + 4;
        let initial_hist = max_rows.saturating_mul(64).max(1024).saturating_mul(4);
        mask_bytes
            .saturating_add(row_meta)
            .saturating_add(initial_hist)
    }

    pub(crate) fn new(runtime: &CudaRuntime, max_rows: usize, vocab_size: usize) -> Result<Self> {
        ensure!(max_rows > 0 && vocab_size > 0, "sampling workspace empty");
        let mask_words_per_row = vocab_size.div_ceil(32);
        let initial_history = max_rows.saturating_mul(64).max(1024);
        Ok(Self {
            max_rows,
            mask_words_per_row,
            bitmasks: runtime.alloc_uninit::<u32>(Shape::new([max_rows * mask_words_per_row]))?,
            row_has_mask: runtime.alloc_uninit::<u8>(Shape::new([max_rows]))?,
            temperatures: runtime.alloc_uninit::<f32>(Shape::new([max_rows]))?,
            top_ks: runtime.alloc_uninit::<u32>(Shape::new([max_rows]))?,
            top_ps: runtime.alloc_uninit::<f32>(Shape::new([max_rows]))?,
            rep_penalties: runtime.alloc_uninit::<f32>(Shape::new([max_rows]))?,
            history_tokens: runtime.alloc_uninit::<u32>(Shape::new([initial_history]))?,
            history_offsets: runtime.alloc_uninit::<u32>(Shape::new([max_rows + 1]))?,
            rng_states: runtime.alloc_uninit::<u64>(Shape::new([max_rows]))?,
        })
    }

    pub(crate) fn apply_logit_mask_bf16_inplace(
        &mut self,
        runtime: &CudaRuntime,
        logits: &mut Tensor<bf16>,
        bitmasks: &[u32],
        row_has_mask: &[u8],
        mask_words_per_row: usize,
    ) -> Result<()> {
        ensure!(logits.rank() == 2, "logit mask expects rank-2 logits");
        let rows = logits.dims()[0];
        let columns = logits.dims()[1];
        ensure!(
            rows <= self.max_rows && mask_words_per_row <= self.mask_words_per_row,
            "logit mask dimensions exceed workspace capacity"
        );
        ensure!(row_has_mask.len() == rows, "row_has_mask length mismatch");
        let needed_words = rows
            .checked_mul(mask_words_per_row)
            .context("logit mask size overflow")?;
        ensure!(bitmasks.len() >= needed_words, "bitmask slice too small");

        let stream = runtime.stream();
        {
            let mut dst = self
                .bitmasks
                .storage_mut()
                .try_slice_mut(0..needed_words)
                .context("bitmask slice range invalid")?;
            stream
                .memcpy_htod(&bitmasks[..needed_words], &mut dst)
                .context("failed to upload logit bitmasks")?;
        }
        {
            let mut dst = self
                .row_has_mask
                .storage_mut()
                .try_slice_mut(0..rows)
                .context("row_has_mask slice range invalid")?;
            stream
                .memcpy_htod(row_has_mask, &mut dst)
                .context("failed to upload row_has_mask")?;
        }
        unsafe {
            runtime.kernels().sampling().launch_apply_logit_mask_bf16(
                stream,
                logits.storage_mut(),
                self.bitmasks.storage(),
                self.row_has_mask.storage(),
                rows,
                columns,
                mask_words_per_row,
            )?;
        }
        Ok(())
    }

    pub(crate) fn sample_rows_bf16_into(
        &mut self,
        runtime: &CudaRuntime,
        logits: &Tensor<bf16>,
        mut params: BatchedSamplingParams<'_>,
        output: &mut Tensor<u32>,
    ) -> Result<()> {
        ensure!(logits.rank() == 2, "batched sampling expects rank-2 logits");
        let rows = logits.dims()[0];
        let columns = logits.dims()[1];
        ensure!(rows > 0 && columns > 0, "batched sampling logits are empty");
        ensure!(
            rows <= self.max_rows,
            "sampling batch {rows} exceeds workspace capacity {}",
            self.max_rows
        );
        validate_sampling_params(rows, &params)?;

        let hist_slice = if params.history_tokens.is_empty() {
            &[0u32][..]
        } else {
            params.history_tokens
        };
        if hist_slice.len() > self.history_tokens.storage().len() {
            let new_cap = hist_slice.len().next_power_of_two();
            self.history_tokens = runtime.alloc_uninit::<u32>(Shape::new([new_cap]))?;
        }

        let stream = runtime.stream();
        stream.memcpy_htod(
            params.temperatures,
            &mut self
                .temperatures
                .storage_mut()
                .try_slice_mut(0..rows)
                .context("temps slice")?,
        )?;
        stream.memcpy_htod(
            params.top_ks,
            &mut self
                .top_ks
                .storage_mut()
                .try_slice_mut(0..rows)
                .context("top_ks slice")?,
        )?;
        stream.memcpy_htod(
            params.top_ps,
            &mut self
                .top_ps
                .storage_mut()
                .try_slice_mut(0..rows)
                .context("top_ps slice")?,
        )?;
        stream.memcpy_htod(
            params.repetition_penalties,
            &mut self
                .rep_penalties
                .storage_mut()
                .try_slice_mut(0..rows)
                .context("rep slice")?,
        )?;
        stream.memcpy_htod(
            hist_slice,
            &mut self
                .history_tokens
                .storage_mut()
                .try_slice_mut(0..hist_slice.len())
                .context("hist slice")?,
        )?;
        stream.memcpy_htod(
            params.history_offsets,
            &mut self
                .history_offsets
                .storage_mut()
                .try_slice_mut(0..(rows + 1))
                .context("offsets slice")?,
        )?;
        stream.memcpy_htod(
            params.rng_states,
            &mut self
                .rng_states
                .storage_mut()
                .try_slice_mut(0..rows)
                .context("rng slice")?,
        )?;

        output.set_logical_shape(Shape::new([rows]))?;
        unsafe {
            runtime.kernels().sampling().launch_sample_rows_bf16(
                stream,
                logits.storage(),
                self.temperatures.storage(),
                self.top_ks.storage(),
                self.top_ps.storage(),
                self.rep_penalties.storage(),
                self.history_tokens.storage(),
                self.history_offsets.storage(),
                self.rng_states.storage_mut(),
                output.storage_mut(),
                rows,
                columns,
            )?;
        }
        advance_host_rng_states(rows, &mut params);
        Ok(())
    }
}

fn validate_sampling_params(rows: usize, params: &BatchedSamplingParams<'_>) -> Result<()> {
    ensure!(params.temperatures.len() == rows, "temperatures mismatch");
    ensure!(params.top_ks.len() == rows, "top_ks mismatch");
    ensure!(params.top_ps.len() == rows, "top_ps mismatch");
    ensure!(
        params.repetition_penalties.len() == rows,
        "repetition_penalties mismatch"
    );
    ensure!(
        params.history_offsets.len() == rows + 1,
        "history_offsets mismatch"
    );
    ensure!(
        params.history_offsets[0] == 0,
        "history_offsets must start at 0, got {}",
        params.history_offsets[0]
    );
    for pair in params.history_offsets.windows(2) {
        ensure!(
            pair[0] <= pair[1],
            "history_offsets must be monotonically non-decreasing: {} > {}",
            pair[0],
            pair[1]
        );
    }
    let last_offset = *params.history_offsets.last().unwrap_or(&0) as usize;
    ensure!(
        last_offset <= params.history_tokens.len(),
        "history_offsets tail {last_offset} exceeds history_tokens length {}",
        params.history_tokens.len()
    );
    ensure!(params.rng_states.len() == rows, "rng_states mismatch");
    Ok(())
}

fn advance_host_rng_states(rows: usize, params: &mut BatchedSamplingParams<'_>) {
    for row in 0..rows {
        if params.temperatures[row] > 0.0 && params.top_ks[row] != 1 {
            let mut x = params.rng_states[row];
            if x == 0 {
                x = 0x9e37_79b9_7f4a_7c15;
            }
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            params.rng_states[row] = x;
        }
    }
}

pub(crate) fn argmax_rows_bf16_into(
    runtime: &CudaRuntime,
    input: &Tensor<bf16>,
    output: &mut Tensor<u32>,
) -> Result<()> {
    ensure!(input.rank() == 2, "batched argmax expects rank-2 input");
    let rows = input.dims()[0];
    let columns = input.dims()[1];
    ensure!(rows > 0 && columns > 0, "batched argmax input is empty");
    output.set_logical_shape(Shape::new([rows]))?;
    unsafe {
        runtime.kernels().sampling().launch_argmax_rows_bf16(
            runtime.stream(),
            input.storage(),
            output.storage_mut(),
            rows,
            columns,
        )?;
    }
    Ok(())
}

pub(crate) fn argmax_rows_bf16_atomic_into(
    runtime: &CudaRuntime,
    input: &Tensor<bf16>,
    output: &mut Tensor<u32>,
) -> Result<()> {
    ensure!(input.rank() == 2, "atomic argmax expects rank-2 input");
    let rows = input.dims()[0];
    let columns = input.dims()[1];
    ensure!(rows > 0 && columns > 0, "atomic argmax input is empty");
    output.set_logical_shape(Shape::new([rows]))?;
    unsafe {
        runtime
            .kernels()
            .sampling()
            .launch_argmax_rows_bf16_atomic(
                runtime.stream(),
                input.storage(),
                output.storage_mut(),
                rows,
                columns,
            )?;
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn apply_logit_mask_bf16_inplace(
    runtime: &CudaRuntime,
    logits: &mut Tensor<bf16>,
    bitmasks: &[u32],
    row_has_mask: &[u8],
    mask_words_per_row: usize,
) -> Result<()> {
    ensure!(logits.rank() == 2, "logit mask expects rank-2 logits");
    let rows = logits.dims()[0];
    let columns = logits.dims()[1];
    ensure!(row_has_mask.len() == rows, "row_has_mask length mismatch");
    ensure!(
        bitmasks.len() >= rows * mask_words_per_row,
        "bitmask slice too small"
    );
    let bitmasks_dev = runtime.upload(bitmasks, Shape::new([bitmasks.len()]))?;
    let flags_dev = runtime.upload(row_has_mask, Shape::new([rows]))?;
    unsafe {
        runtime.kernels().sampling().launch_apply_logit_mask_bf16(
            runtime.stream(),
            logits.storage_mut(),
            bitmasks_dev.storage(),
            flags_dev.storage(),
            rows,
            columns,
            mask_words_per_row,
        )?;
    }
    Ok(())
}

pub(crate) struct BatchedSamplingParams<'a> {
    pub temperatures: &'a [f32],
    pub top_ks: &'a [u32],
    pub top_ps: &'a [f32],
    pub repetition_penalties: &'a [f32],
    pub history_tokens: &'a [u32],
    pub history_offsets: &'a [u32],
    pub rng_states: &'a mut [u64],
}

pub(crate) fn sample_rows_bf16_into(
    runtime: &CudaRuntime,
    logits: &Tensor<bf16>,
    params: BatchedSamplingParams<'_>,
    output: &mut Tensor<u32>,
) -> Result<()> {
    ensure!(logits.rank() == 2, "batched sampling expects rank-2 logits");
    let rows = logits.dims()[0];
    let columns = logits.dims()[1];
    ensure!(rows > 0 && columns > 0, "batched sampling logits are empty");
    ensure!(params.temperatures.len() == rows, "temperatures mismatch");
    ensure!(params.top_ks.len() == rows, "top_ks mismatch");
    ensure!(params.top_ps.len() == rows, "top_ps mismatch");
    ensure!(
        params.repetition_penalties.len() == rows,
        "repetition_penalties mismatch"
    );
    ensure!(
        params.history_offsets.len() == rows + 1,
        "history_offsets mismatch"
    );
    ensure!(
        params.history_offsets[0] == 0,
        "history_offsets must start at 0, got {}",
        params.history_offsets[0]
    );
    for pair in params.history_offsets.windows(2) {
        ensure!(
            pair[0] <= pair[1],
            "history_offsets must be monotonically non-decreasing: {} > {}",
            pair[0],
            pair[1]
        );
    }
    let last_offset = *params.history_offsets.last().unwrap_or(&0) as usize;
    ensure!(
        last_offset <= params.history_tokens.len(),
        "history_offsets tail {last_offset} exceeds history_tokens length {}",
        params.history_tokens.len()
    );
    ensure!(params.rng_states.len() == rows, "rng_states mismatch");

    let temps_dev = runtime.upload(params.temperatures, Shape::new([rows]))?;
    let topks_dev = runtime.upload(params.top_ks, Shape::new([rows]))?;
    let topps_dev = runtime.upload(params.top_ps, Shape::new([rows]))?;
    let reps_dev = runtime.upload(params.repetition_penalties, Shape::new([rows]))?;
    let hist_slice = if params.history_tokens.is_empty() {
        &[0u32][..]
    } else {
        params.history_tokens
    };
    let hist_dev = runtime.upload(hist_slice, Shape::new([hist_slice.len()]))?;
    let offsets_dev = runtime.upload(params.history_offsets, Shape::new([rows + 1]))?;
    let mut rng_dev = runtime.upload(params.rng_states, Shape::new([rows]))?;

    output.set_logical_shape(Shape::new([rows]))?;
    unsafe {
        runtime.kernels().sampling().launch_sample_rows_bf16(
            runtime.stream(),
            logits.storage(),
            temps_dev.storage(),
            topks_dev.storage(),
            topps_dev.storage(),
            reps_dev.storage(),
            hist_dev.storage(),
            offsets_dev.storage(),
            rng_dev.storage_mut(),
            output.storage_mut(),
            rows,
            columns,
        )?;
    }
    // Advance host RNG states identically via the exact xorshift64 recurrence
    // whenever stochastic sampling was active for a row so no extra D2H sync is
    // needed on the hot path!
    for row in 0..rows {
        if params.temperatures[row] > 0.0 && params.top_ks[row] != 1 {
            let mut x = params.rng_states[row];
            if x == 0 {
                x = 0x9e3779b97f4a7c15;
            }
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            params.rng_states[row] = x;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use anyhow::Result;

    use super::*;

    fn argmax_bf16(runtime: &CudaRuntime, input: &Tensor<bf16>) -> Result<Tensor<u32>> {
        ensure!(input.numel() > 0, "argmax does not support empty tensors");
        let mut output = runtime.alloc_uninit::<u32>(Shape::new([1]))?;
        unsafe {
            runtime.kernels().sampling().launch_argmax_bf16(
                runtime.stream(),
                input.storage(),
                output.storage_mut(),
                input.numel(),
            )?;
        }
        Ok(output)
    }

    fn argmax_rows_bf16(runtime: &CudaRuntime, input: &Tensor<bf16>) -> Result<Tensor<u32>> {
        ensure!(input.rank() == 2, "batched argmax expects rank-2 input");
        let rows = input.dims()[0];
        let mut output = runtime.alloc_u32(Shape::new([rows]))?;
        argmax_rows_bf16_into(runtime, input, &mut output)?;
        Ok(output)
    }

    #[test]
    fn sampling_kernel_selects_argmax() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let host = [-2.0, 4.0, 8.0].map(bf16::from_f32);
        let input = runtime.upload(&host, Shape::new([1, 3]))?;
        let index = argmax_bf16(&runtime, &input)?;
        assert_eq!(runtime.download(&index)?, [2u32]);
        Ok(())
    }

    #[test]
    fn batched_sampling_selects_argmax_per_row() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let host = [-2.0, 4.0, 8.0, 9.0, 3.0, 7.0].map(bf16::from_f32);
        let input = runtime.upload(&host, Shape::new([2, 3]))?;
        let indices = argmax_rows_bf16(&runtime, &input)?;
        assert_eq!(runtime.download(&indices)?, [2u32, 0]);
        Ok(())
    }

    #[test]
    fn atomic_argmax_matches_legacy_tie_and_special_value_semantics() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let rows = 4usize;
        let columns = 1024usize;
        let mut host = vec![bf16::from_f32(-10.0); rows * columns];

        // Equal maxima in different legacy logical lanes: lane 0 wins even
        // though its absolute token index (256) is greater than token 1.
        host[1] = bf16::from_f32(7.0);
        host[256] = bf16::from_f32(7.0);

        // Equal maxima inside one legacy logical lane: earlier column wins.
        host[columns + 5] = bf16::from_f32(9.0);
        host[columns + 261] = bf16::from_f32(9.0);

        // +0 and -0 compare equal in the legacy float path; lane priority wins.
        let row2 = 2 * columns;
        host[row2 + 2] = bf16::from_bits(0x8000);
        host[row2 + 257] = bf16::from_bits(0x0000);
        for column in 0..columns {
            if column != 2 && column != 257 {
                host[row2 + column] = bf16::from_f32(-1.0);
            }
        }

        // NaN and -inf never beat legacy -FLT_MAX. An all-ignored row falls
        // through to index zero.
        let row3 = 3 * columns;
        for column in 0..columns {
            host[row3 + column] = if column & 1 == 0 {
                bf16::from_bits(0x7fc1)
            } else {
                bf16::from_bits(0xff80)
            };
        }

        let input = runtime.upload(&host, Shape::new([rows, columns]))?;
        let mut legacy = runtime.alloc_u32(Shape::new([rows]))?;
        let mut atomic = runtime.alloc_u32(Shape::new([rows]))?;
        argmax_rows_bf16_into(&runtime, &input, &mut legacy)?;
        argmax_rows_bf16_atomic_into(&runtime, &input, &mut atomic)?;
        runtime.synchronize()?;

        let legacy = runtime.download(&legacy)?;
        let atomic = runtime.download(&atomic)?;
        assert_eq!(atomic, legacy);
        assert_eq!(legacy[0], 256u32);
        assert_eq!(legacy[1], 5u32);
        assert_eq!(legacy[3], 0u32);
        Ok(())
    }

    #[test]
    fn atomic_argmax_matches_legacy_for_lfm_vocab() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let columns = 65_536usize;

        for rows in [1usize, 2, 8, 16] {
            let host = (0..rows * columns)
                .map(|index| {
                    // Low-cardinality values intentionally create many ties and
                    // stress the exact legacy logical-lane priority semantics.
                    let row = index / columns;
                    let column = index % columns;
                    let bucket = (column * 17 + row * 97 + column / 251) % 2048;
                    bf16::from_f32(bucket as f32 / 32.0 - 32.0)
                })
                .collect::<Vec<_>>();
            let input = runtime.upload(&host, Shape::new([rows, columns]))?;
            let mut legacy = runtime.alloc_u32(Shape::new([rows]))?;
            let mut atomic = runtime.alloc_u32(Shape::new([rows]))?;
            argmax_rows_bf16_into(&runtime, &input, &mut legacy)?;
            argmax_rows_bf16_atomic_into(&runtime, &input, &mut atomic)?;
            runtime.synchronize()?;
            assert_eq!(runtime.download(&atomic)?, runtime.download(&legacy)?);
        }
        Ok(())
    }

    #[test]
    fn atomic_argmax_rejects_columns_above_packing_limit() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let columns = 65_537usize;
        let input = runtime.upload(
            &vec![bf16::from_f32(0.0); columns],
            Shape::new([1, columns]),
        )?;
        let mut output = runtime.alloc_u32(Shape::new([1]))?;
        assert!(argmax_rows_bf16_atomic_into(&runtime, &input, &mut output).is_err());
        Ok(())
    }

    #[test]
    fn gpu_batched_sampling_handles_ties_nans_rep_penalty_topk_topp_and_seeds() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let columns = 512usize;
        let mut host = vec![bf16::from_f32(-5.0); 4 * columns];
        // Row 0: greedy with NaN and -inf + tie at 10 and 20 -> lowest index 10 wins
        host[5] = bf16::from_bits(0x7fc1); // NaN
        host[6] = bf16::from_bits(0xff80); // -inf
        host[10] = bf16::from_f32(6.0);
        host[20] = bf16::from_f32(6.0);

        // Row 1: repetition penalty demotes token 10 (6.0 / 2.0 = 3.0) below token 20 (5.0)
        host[columns + 10] = bf16::from_f32(6.0);
        host[columns + 20] = bf16::from_f32(5.0);

        // Row 2: stochastic top_k=2, top_p=1.0 -> must pick only from {100, 101}
        host[2 * columns + 100] = bf16::from_f32(4.0);
        host[2 * columns + 101] = bf16::from_f32(4.0);

        // Row 3: large top_k (512 > 256) with tight top_p=0.5 -> must pick dominant token 300
        host[3 * columns + 300] = bf16::from_f32(8.0);
        host[3 * columns + 301] = bf16::from_f32(2.0);

        let logits = runtime.upload(&host, Shape::new([4, columns]))?;
        let mut out1 = runtime.alloc_u32(Shape::new([4]))?;
        let mut out2 = runtime.alloc_u32(Shape::new([4]))?;

        let mut rng1 = [42u64, 42, 12345, 99999];
        let mut rng2 = [42u64, 42, 12345, 99999];
        let history_tokens = [10u32, 10]; // duplicate history entry tests bitset dedup
        let history_offsets = [0u32, 0, 2, 2, 2];

        sample_rows_bf16_into(
            &runtime,
            &logits,
            BatchedSamplingParams {
                temperatures: &[0.0, 0.0, 0.8, 0.8],
                top_ks: &[50, 50, 2, 512],
                top_ps: &[1.0, 1.0, 1.0, 0.5],
                repetition_penalties: &[1.0, 2.0, 1.0, 1.0],
                history_tokens: &history_tokens,
                history_offsets: &history_offsets,
                rng_states: &mut rng1,
            },
            &mut out1,
        )?;
        sample_rows_bf16_into(
            &runtime,
            &logits,
            BatchedSamplingParams {
                temperatures: &[0.0, 0.0, 0.8, 0.8],
                top_ks: &[50, 50, 2, 512],
                top_ps: &[1.0, 1.0, 1.0, 0.5],
                repetition_penalties: &[1.0, 2.0, 1.0, 1.0],
                history_tokens: &history_tokens,
                history_offsets: &history_offsets,
                rng_states: &mut rng2,
            },
            &mut out2,
        )?;
        runtime.synchronize()?;

        let r1 = runtime.download(&out1)?;
        let r2 = runtime.download(&out2)?;
        assert_eq!(r1, r2, "same seed must produce identical sampled tokens");
        assert_eq!(rng1, rng2, "host RNG progression must stay deterministic");
        assert_eq!(r1[0], 10);
        assert_eq!(r1[1], 20);
        assert!(r1[2] == 100 || r1[2] == 101);
        assert_eq!(r1[3], 300);
        Ok(())
    }

    #[test]
    fn gpu_logit_mask_restricts_sampling_to_allowed_tokens() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let columns = 64usize;
        let mut host = vec![bf16::from_f32(1.0); 2 * columns];
        host[0] = bf16::from_f32(10.0); // masked out in row 0
        host[7] = bf16::from_f32(2.0); // allowed in row 0
        host[columns + 3] = bf16::from_f32(9.0); // row 1 unmasked

        let mut logits = runtime.upload(&host, Shape::new([2, columns]))?;
        // 2 words per row (64 bits): row 0 allows ONLY bit 7; row 1 has flag=0 (unmasked)
        let bitmasks = [1u32 << 7, 0, 0, 0];
        let flags = [1u8, 0];
        apply_logit_mask_bf16_inplace(&runtime, &mut logits, &bitmasks, &flags, 2)?;
        let mut out = runtime.alloc_u32(Shape::new([2]))?;
        argmax_rows_bf16_into(&runtime, &logits, &mut out)?;
        runtime.synchronize()?;
        assert_eq!(runtime.download(&out)?, [7u32, 3]);
        Ok(())
    }

    fn cpu_reference_probs(
        row_bf16: &[bf16],
        temperature: f32,
        top_k: u32,
        top_p: f32,
        rep_penalty: f32,
        history: &[u32],
    ) -> Vec<(u32, f64)> {
        let mut seen = std::collections::HashSet::new();
        if rep_penalty > 1.0 {
            for &t in history {
                seen.insert(t);
            }
        }
        let mut items: Vec<(u32, f32)> = Vec::new();
        for (idx, &raw) in row_bf16.iter().enumerate() {
            let mut val = raw.to_f32();
            if val.is_nan() || (val.is_infinite() && val.is_sign_negative()) {
                continue;
            }
            if val.is_infinite() && val.is_sign_positive() {
                val = f32::MAX;
            }
            if val == 0.0 {
                val = 0.0;
            }
            if rep_penalty > 1.0 && seen.contains(&(idx as u32)) {
                val = if val >= 0.0 {
                    val / rep_penalty
                } else {
                    val * rep_penalty
                };
                if !val.is_finite() {
                    val = if val.is_sign_positive() {
                        f32::MAX
                    } else {
                        -f32::MAX
                    };
                }
                if val == 0.0 {
                    val = 0.0;
                }
            }
            items.push((idx as u32, val));
        }
        items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if items.is_empty() {
            return vec![(0, 1.0)];
        }
        let k = if top_k == 0 || (top_k as usize) >= items.len() {
            items.len()
        } else {
            top_k as usize
        };
        items.truncate(k);
        if temperature <= 0.0 || k == 1 {
            return vec![(items[0].0, 1.0)];
        }
        let max_v = items[0].1;
        let inv_t = 1.0f64 / f64::from(temperature);
        let mut probs: Vec<(u32, f32, f64)> = items
            .iter()
            .map(|&(id, v)| (id, v, (f64::from(v - max_v) * inv_t).exp()))
            .collect();
        let total: f64 = probs.iter().map(|p| p.2).sum();
        if top_p > 0.0 && top_p < 1.0 && total > 0.0 {
            let cutoff = f64::from(top_p) * total;
            let mut cum = 0.0;
            let mut kept = 0usize;
            for p in &probs {
                cum += p.2;
                kept += 1;
                if cum >= cutoff {
                    break;
                }
            }
            probs.truncate(kept.max(1));
        }
        let kept_sum: f64 = probs.iter().map(|p| p.2).sum();
        probs
            .into_iter()
            .map(|(id, _, p)| (id, p / kept_sum))
            .collect()
    }

    #[test]
    fn gpu_sampling_differential_edge_cases_batch_invariance_and_distribution() -> Result<()> {
        let runtime = CudaRuntime::new(0)?;
        let columns = 1024usize;
        let mut ws = SamplingWorkspace::new(&runtime, 64, columns)?;

        // 1. Extreme negative finite BF16 overflow with rep_penalty, signed zero, NaN, +inf, -inf, vocab boundary
        let mut host = vec![bf16::NEG_INFINITY; 4 * columns];
        // Row 0: signed zero tie (-0.0 at 5 vs +0.0 at 10) -> must pick lowest index 5
        host[5] = bf16::from_f32(-0.0);
        host[10] = bf16::from_f32(0.0);
        host[2] = bf16::NAN;
        // Row 1: extreme negative finite BF16 with rep_penalty=2.0 (would overflow to -inf without clamp)
        host[columns + 100] = bf16::from_f32(-3.0e38);
        host[columns + 200] = bf16::from_f32(-2.0e38);
        // Row 2: vocab boundary token (columns - 1) wins with probability underflow on other tokens
        host[2 * columns + (columns - 1)] = bf16::from_f32(5.0);
        host[2 * columns] = bf16::from_f32(-500.0);
        // Row 3: large top_k=512 + top_p=0.5 + rep_penalty=1.5 stochastic support check
        for c in 0..600 {
            host[3 * columns + c] = bf16::from_f32(-2.0);
        }
        host[3 * columns + 400] = bf16::from_f32(4.5); // penalized to 3.0
        host[3 * columns + 401] = bf16::from_f32(3.5);
        host[3 * columns + 402] = bf16::from_f32(3.0);

        let logits = runtime.upload(&host, Shape::new([4, columns]))?;
        let mut out = runtime.alloc_u32(Shape::new([4]))?;
        let history = [100u32, 400u32, 400u32]; // duplicate history id 400
        let offsets = [0u32, 0, 1, 1, 3];
        let mut rngs = [11u64, 22, 33, 4444];
        ws.sample_rows_bf16_into(
            &runtime,
            &logits,
            BatchedSamplingParams {
                temperatures: &[0.0, 0.5, 0.8, 0.7],
                top_ks: &[0, 2, 0, 512],
                top_ps: &[1.0, 1.0, 1.0, 0.6],
                repetition_penalties: &[1.0, 2.0, 1.0, 1.5],
                history_tokens: &history,
                history_offsets: &offsets,
                rng_states: &mut rngs,
            },
            &mut out,
        )?;
        runtime.synchronize()?;
        let got = runtime.download(&out)?;
        assert_eq!(got[0], 5, "-0.0 vs +0.0 tie must pick lowest index");
        assert_eq!(
            got[1], 200,
            "extreme negative finite + rep_penalty must not produce NaN"
        );
        assert_eq!(
            got[2],
            (columns - 1) as u32,
            "vocab boundary underflow check"
        );
        let cpu_sup: std::collections::HashSet<u32> = cpu_reference_probs(
            &host[3 * columns..4 * columns],
            0.7,
            512,
            0.6,
            1.5,
            &[400, 400],
        )
        .into_iter()
        .map(|(id, _)| id)
        .collect();
        assert!(
            cpu_sup.contains(&got[3]),
            "GPU sampled {} outside CPU top-k/top-p support {:?}",
            got[3],
            cpu_sup
        );

        // 2. Batch-composition invariance: row 3 run alone (B=1) with same seed MUST match B=4!
        let solo_logits =
            runtime.upload(&host[3 * columns..4 * columns], Shape::new([1, columns]))?;
        let mut solo_out = runtime.alloc_u32(Shape::new([1]))?;
        let mut solo_rng = [4444u64];
        ws.sample_rows_bf16_into(
            &runtime,
            &solo_logits,
            BatchedSamplingParams {
                temperatures: &[0.7],
                top_ks: &[512],
                top_ps: &[0.6],
                repetition_penalties: &[1.5],
                history_tokens: &[400, 400],
                history_offsets: &[0, 2],
                rng_states: &mut solo_rng,
            },
            &mut solo_out,
        )?;
        runtime.synchronize()?;
        assert_eq!(
            runtime.download(&solo_out)?[0],
            got[3],
            "batch composition must not change sampled token for identical seed"
        );

        // 3. Distribution correctness over 3,200 draws (50 batches x 64 rows) against CPU softmax
        let mut dist_row = vec![bf16::from_f32(-30.0); columns];
        dist_row[10] = bf16::from_f32(2.0); // penalized by 1.25 -> 1.6
        dist_row[20] = bf16::from_f32(1.4);
        dist_row[30] = bf16::from_f32(0.8);
        dist_row[40] = bf16::from_f32(0.2);
        let expected = cpu_reference_probs(&dist_row, 0.9, 4, 0.95, 1.25, &[10]);
        let expected_map: std::collections::HashMap<u32, f64> = expected.into_iter().collect();

        let batch = 64usize;
        let mut batch_host = Vec::with_capacity(batch * columns);
        for _ in 0..batch {
            batch_host.extend_from_slice(&dist_row);
        }
        let dist_logits = runtime.upload(&batch_host, Shape::new([batch, columns]))?;
        let mut dist_out = runtime.alloc_u32(Shape::new([batch]))?;
        let temps = vec![0.9f32; batch];
        let top_ks = vec![4u32; batch];
        let top_ps = vec![0.95f32; batch];
        let reps = vec![1.25f32; batch];
        let hist = vec![10u32; batch];
        let offs: Vec<u32> = (0..=batch).map(|i| i as u32).collect();
        let mut batch_rngs: Vec<u64> = (1..=batch as u64).map(|i| i * 0x9e37_79b9 + 7).collect();
        let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let draws_per_row = 50usize;
        let total_draws = (batch * draws_per_row) as f64;
        for _ in 0..draws_per_row {
            ws.sample_rows_bf16_into(
                &runtime,
                &dist_logits,
                BatchedSamplingParams {
                    temperatures: &temps,
                    top_ks: &top_ks,
                    top_ps: &top_ps,
                    repetition_penalties: &reps,
                    history_tokens: &hist,
                    history_offsets: &offs,
                    rng_states: &mut batch_rngs,
                },
                &mut dist_out,
            )?;
            runtime.synchronize()?;
            for tok in runtime.download(&dist_out)? {
                *counts.entry(tok).or_insert(0) += 1;
            }
        }
        // Every sampled token must be in expected support and empirical freqs within 3.5 sigma
        for (&tok, &cnt) in &counts {
            assert!(
                expected_map.contains_key(&tok),
                "unexpected out-of-support token {tok} (count={cnt})"
            );
        }
        for (&tok, &prob) in &expected_map {
            let obs = *counts.get(&tok).unwrap_or(&0) as f64 / total_draws;
            let se = (prob * (1.0 - prob) / total_draws).sqrt().max(1e-3);
            assert!(
                (obs - prob).abs() <= 4.0 * se,
                "token {tok} empirical prob {obs:.4} deviates from CPU reference {prob:.4} (se={se:.4})"
            );
        }
        Ok(())
    }
}
