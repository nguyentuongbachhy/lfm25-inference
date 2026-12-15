use anyhow::{Context as _, Result};
use half::bf16;

use crate::{
    cache::{KvPageSize, PagedKvArena, PagedKvCache},
    cuda::{
        CudaRuntime,
        testing::{assert_close_bf16, readback},
    },
    tensor::Shape,
};

use super::{
    attention::{paged_attention_lfm2_bf16_sync, paged_ragged_attention_lfm2_bf16},
    attention_async_fast::{
        FastRaggedAttentionInput, paged_attention_splitk_lfm2_bf16,
        paged_ragged_attention_splitk_lfm2_bf16_into, splitk_workspace_elements,
    },
};

fn compare_splitk_to_reference(page_size: KvPageSize) -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    // Different lengths intentionally exercise independent block-table rows.
    // With 8 splits, the shorter request also exercises empty split ranges.
    let lengths = [257usize, 65usize];
    let pages = lengths.map(|length| length.div_ceil(page_size.value()));
    let block_table_stride = *pages.iter().max().context("missing page count")?;
    let total_pages = pages.iter().sum::<usize>();
    let total_tokens = lengths.iter().sum::<usize>();

    let query_host = (0..lengths.len() * 32 * 64)
        .map(|index| bf16::from_f32(((index * 17 % 113) as f32 - 56.0) / 96.0))
        .collect::<Vec<_>>();
    let key_host = (0..total_tokens * 8 * 64)
        .map(|index| bf16::from_f32(((index * 13 % 97) as f32 - 48.0) / 96.0))
        .collect::<Vec<_>>();
    let value_host = (0..total_tokens * 8 * 64)
        .map(|index| bf16::from_f32(((index * 7 % 89) as f32 - 44.0) / 48.0))
        .collect::<Vec<_>>();

    let query = runtime.upload(&query_host, Shape::new([lengths.len(), 32, 64]))?;
    let key = runtime.upload(&key_host, Shape::new([total_tokens, 8, 64]))?;
    let value = runtime.upload(&value_host, Shape::new([total_tokens, 8, 64]))?;

    let mut block_tables = vec![u32::MAX; lengths.len() * block_table_stride];
    let mut physical_slots = Vec::with_capacity(total_tokens);
    let mut physical_page_base = 0usize;
    for (request, (&length, &request_pages)) in lengths.iter().zip(&pages).enumerate() {
        for logical_page in 0..request_pages {
            block_tables[request * block_table_stride + logical_page] =
                u32::try_from(physical_page_base + logical_page)?;
        }
        for position in 0..length {
            let physical_page = physical_page_base + position / page_size.value();
            let offset = position % page_size.value();
            let physical_slot = physical_page
                .checked_mul(page_size.value())
                .and_then(|base| base.checked_add(offset))
                .context("physical slot overflow")?;
            physical_slots.push(i64::try_from(physical_slot)?);
        }
        physical_page_base += request_pages;
    }
    assert_eq!(physical_page_base, total_pages);

    let physical_slots = runtime.upload(&physical_slots, Shape::new([total_tokens]))?;
    let mut arena = PagedKvArena::new(&runtime, total_pages, page_size)?;
    arena.write_lfm2(&runtime, &key, &value, &physical_slots)?;
    let block_tables = runtime.upload(
        &block_tables,
        Shape::new([lengths.len(), block_table_stride]),
    )?;
    let request_slots = runtime.upload(&[0u32, 1u32], Shape::new([2]))?;
    let positions = runtime.upload(
        &[
            u32::try_from(lengths[0] - 1)?,
            u32::try_from(lengths[1] - 1)?,
        ],
        Shape::new([2]),
    )?;

    // Use the independent reference paged-attention kernel here rather than the
    // optimized async-fast kernel. This prevents a shared fast-path bug from
    // making the split-K regression test pass accidentally.
    let reference = paged_ragged_attention_lfm2_bf16(
        &runtime,
        &query,
        &arena,
        &block_tables,
        block_table_stride,
        &request_slots,
        &positions,
    )?;
    let reference_host = readback(&runtime, &reference)?;

    let mut partials = runtime.alloc_uninit::<f32>(Shape::new([splitk_workspace_elements(2)?]))?;
    let mut candidate = runtime.alloc_bf16(Shape::new([2, 32, 64]))?;
    for splits in [2usize, 4, 8, 16] {
        let input = FastRaggedAttentionInput {
            query: &query,
            arena: &arena,
            block_tables: &block_tables,
            block_table_stride,
            request_slots: &request_slots,
            position_ids: &positions,
        };
        paged_ragged_attention_splitk_lfm2_bf16_into(
            &runtime,
            input,
            &mut partials,
            splits,
            &mut candidate,
        )?;
        assert_close_bf16(
            &readback(&runtime, &candidate)?,
            &reference_host,
            0.04,
            0.03,
        );
    }
    Ok(())
}

#[test]
fn splitk_ragged_attention_matches_reference_ps16() -> Result<()> {
    compare_splitk_to_reference(KvPageSize::P16)
}

#[test]
fn splitk_ragged_attention_matches_reference_ps32() -> Result<()> {
    compare_splitk_to_reference(KvPageSize::P32)
}

#[test]
fn splitk_single_sequence_32_splits_fragmented_and_extreme_logits() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    for page_size in [KvPageSize::P16, KvPageSize::P32] {
        let page = page_size.value();
        let context = 529usize; // non-multiple of 16 and 32
        let num_pages = context.div_ceil(page);
        // Reversed physical page order exercises non-contiguous fragmentation.
        let block_table: Vec<u32> = (0..num_pages)
            .rev()
            .map(u32::try_from)
            .collect::<std::result::Result<_, _>>()?;
        let mut cache =
            PagedKvCache::with_block_table(&runtime, page_size, num_pages, &block_table)?;
        let key_host: Vec<bf16> = (0..context * 8 * 64)
            .map(|i| {
                // Inject high-magnitude entries to verify online-softmax numerical stability.
                let base = ((i * 13 % 97) as f32 - 48.0) / 16.0;
                if i % 1024 == 0 {
                    bf16::from_f32(12.0)
                } else {
                    bf16::from_f32(base)
                }
            })
            .collect();
        let value_host: Vec<bf16> = (0..context * 8 * 64)
            .map(|i| bf16::from_f32(((i * 7 % 89) as f32 - 44.0) / 48.0))
            .collect();
        let mut slots_host = Vec::with_capacity(context);
        for pos in 0..context {
            let phys = usize::try_from(block_table[pos / page])?;
            slots_host.push(i64::try_from(phys * page + (pos % page))?);
        }
        let key = runtime.upload(&key_host, Shape::new([context, 8, 64]))?;
        let value = runtime.upload(&value_host, Shape::new([context, 8, 64]))?;
        let slots = runtime.upload(&slots_host, Shape::new([context]))?;
        cache.write_lfm2(&runtime, &key, &value, &slots)?;

        let query_host: Vec<bf16> = (0..32 * 64)
            .map(|i| bf16::from_f32(((i * 17 % 113) as f32 - 56.0) / 16.0))
            .collect();
        let query = runtime.upload(&query_host, Shape::new([1, 32, 64]))?;
        let pos = runtime.upload(&[u32::try_from(context - 1)?], Shape::new([1]))?;

        let reference = paged_attention_lfm2_bf16_sync(&runtime, &query, &cache, &pos)?;
        let reference_host = readback(&runtime, &reference)?;
        for splits in [4usize, 16, 32] {
            let candidate =
                paged_attention_splitk_lfm2_bf16(&runtime, &query, &cache, &pos, splits)?;
            let cand_host = readback(&runtime, &candidate)?;
            assert!(
                cand_host.iter().all(|v| v.to_f32().is_finite()),
                "non-finite output for page_size={page} splits={splits}"
            );
            assert_close_bf16(&cand_host, &reference_host, 0.04, 0.03);
        }
    }
    Ok(())
}

#[test]
fn fp8_e4m3_kv_cache_attention_matches_bf16_reference() -> Result<()> {
    use super::attention_async_fast::{
        paged_attention_fast_lfm2_bf16, paged_ragged_attention_fast_lfm2_bf16,
    };
    use crate::cache::KvPrecision;

    let runtime = CudaRuntime::new(0)?;
    for page_size in [KvPageSize::P16, KvPageSize::P32] {
        let page = page_size.value();
        let context = 273usize;
        let num_pages = context.div_ceil(page);
        let block_table: Vec<u32> = (0..num_pages)
            .rev()
            .map(u32::try_from)
            .collect::<std::result::Result<_, _>>()?;
        let mut bf16_cache = PagedKvCache::with_block_table_precision(
            &runtime,
            page_size,
            KvPrecision::Bf16,
            num_pages,
            &block_table,
        )?;
        let mut fp8_cache = PagedKvCache::with_block_table_precision(
            &runtime,
            page_size,
            KvPrecision::Fp8E4M3,
            num_pages,
            &block_table,
        )?;
        let key_host: Vec<bf16> = (0..context * 8 * 64)
            .map(|i| {
                let sink = if i < 8 * 64 { 4.0 } else { 1.0 };
                bf16::from_f32(sink * (((i * 13 % 97) as f32 - 48.0) / 96.0))
            })
            .collect();
        let value_host: Vec<bf16> = (0..context * 8 * 64)
            .map(|i| bf16::from_f32(((i * 7 % 89) as f32 - 44.0) / 48.0))
            .collect();
        let mut slots_host = Vec::with_capacity(context);
        for pos in 0..context {
            let phys = usize::try_from(block_table[pos / page])?;
            slots_host.push(i64::try_from(phys * page + (pos % page))?);
        }
        let key = runtime.upload(&key_host, Shape::new([context, 8, 64]))?;
        let value = runtime.upload(&value_host, Shape::new([context, 8, 64]))?;
        let slots = runtime.upload(&slots_host, Shape::new([context]))?;
        bf16_cache.write_lfm2(&runtime, &key, &value, &slots)?;
        fp8_cache.write_lfm2(&runtime, &key, &value, &slots)?;

        let query_host: Vec<bf16> = (0..32 * 64)
            .map(|i| bf16::from_f32(((i * 17 % 113) as f32 - 56.0) / 96.0))
            .collect();
        let query = runtime.upload(&query_host, Shape::new([1, 32, 64]))?;
        let pos = runtime.upload(&[u32::try_from(context - 1)?], Shape::new([1]))?;

        let ref_out = readback(
            &runtime,
            &paged_attention_fast_lfm2_bf16(&runtime, &query, &bf16_cache, &pos)?,
        )?;
        let fp8_unsplit = readback(
            &runtime,
            &paged_attention_fast_lfm2_bf16(&runtime, &query, &fp8_cache, &pos)?,
        )?;
        let fp8_splitk = readback(
            &runtime,
            &paged_attention_splitk_lfm2_bf16(&runtime, &query, &fp8_cache, &pos, 8)?,
        )?;
        for out in [&fp8_unsplit, &fp8_splitk] {
            assert!(out.iter().all(|v| v.to_f32().is_finite()));
            let (mut sq_err, mut sq_ref) = (0.0f64, 0.0f64);
            for (a, b) in out.iter().zip(&ref_out) {
                let d = f64::from(a.to_f32() - b.to_f32());
                let r = f64::from(b.to_f32());
                sq_err += d * d;
                sq_ref += r * r;
            }
            let nrmse = (sq_err / sq_ref.max(1e-12)).sqrt();
            assert!(nrmse < 0.08, "FP8 KV NRMSE too high: {nrmse:.5}");
            assert_close_bf16(out, &ref_out, 0.035, 0.035);
        }

        // Also verify ragged FP8 arena (unsplit & split-K) matches BF16 arena
        let mut fp8_arena =
            PagedKvArena::new_with_precision(&runtime, num_pages, page_size, KvPrecision::Fp8E4M3)?;
        fp8_arena.write_lfm2(&runtime, &key, &value, &slots)?;
        let bt_gpu = runtime.upload(&block_table, Shape::new([1, num_pages]))?;
        let req_slots = runtime.upload(&[0u32], Shape::new([1]))?;
        let rag_out = readback(
            &runtime,
            &paged_ragged_attention_fast_lfm2_bf16(
                &runtime,
                FastRaggedAttentionInput {
                    query: &query,
                    arena: &fp8_arena,
                    block_tables: &bt_gpu,
                    block_table_stride: num_pages,
                    request_slots: &req_slots,
                    position_ids: &pos,
                },
            )?,
        )?;
        assert_close_bf16(&rag_out, &fp8_unsplit, 0.005, 0.005);
    }
    Ok(())
}

#[test]
fn fp8_e4m3_kv_scaling_handles_zero_subnormal_extreme_inf_and_nan() -> Result<()> {
    use super::attention_async_fast::paged_attention_fast_lfm2_bf16;
    use crate::cache::KvPrecision;

    let runtime = CudaRuntime::new(0)?;
    let page_size = KvPageSize::P16;
    let num_pages = 2usize;
    let block_table = [0u32, 1u32];
    let mut fp8_cache = PagedKvCache::with_block_table_precision(
        &runtime,
        page_size,
        KvPrecision::Fp8E4M3,
        num_pages,
        &block_table,
    )?;

    // 5 tokens exercising all edge regimes across KV heads 0..7:
    // tok 0: all-zero K & V
    // tok 1: subnormal / tiny BF16 (1e-38, 1e-20, -1e-30) that previously overflowed 448/amax to +INF
    // tok 2: extreme finite BF16 (+/- 1e30, +/- 3.0e38)
    // tok 3: +Inf/-Inf in lane 0 of head 0 with finite sibling lanes & sibling heads
    // tok 4: NaN in lane 0 of head 0 with finite sibling heads 1..7
    let num_tokens = 5usize;
    let mut key_host = vec![bf16::from_f32(0.0); num_tokens * 8 * 64];
    let mut val_host = vec![bf16::from_f32(0.0); num_tokens * 8 * 64];

    // tok 1: subnormal & tiny values
    for h in 0..8 {
        for d in 0..64 {
            let base = (8 + h) * 64 + d;
            let v = match d % 3 {
                0 => 1e-38f32,
                1 => -1e-30f32,
                _ => 1e-20f32,
            };
            key_host[base] = bf16::from_f32(v);
            val_host[base] = bf16::from_f32(-v);
        }
    }
    // tok 2: extreme finite values
    for h in 0..8 {
        for d in 0..64 {
            let base = (2 * 8 + h) * 64 + d;
            let v = if d == 0 {
                3.0e38f32
            } else if d % 2 == 0 {
                1.0e30f32
            } else {
                -1.0e30f32
            };
            key_host[base] = bf16::from_f32(v);
            val_host[base] = bf16::from_f32(if d == 1 { -3.0e38f32 } else { 0.5e30f32 });
        }
    }
    // tok 3: +/-Inf in head 0 lane 0..1, finite elsewhere
    for h in 0..8 {
        for d in 0..64 {
            let base = (3 * 8 + h) * 64 + d;
            key_host[base] = bf16::from_f32(1.0);
            val_host[base] = bf16::from_f32(0.5);
        }
    }
    key_host[(3 * 8) * 64] = bf16::from_f32(f32::INFINITY);
    val_host[(3 * 8) * 64 + 1] = bf16::from_f32(f32::NEG_INFINITY);
    // tok 4: NaN in head 0 lane 0, finite elsewhere
    for h in 0..8 {
        for d in 0..64 {
            let base = (4 * 8 + h) * 64 + d;
            key_host[base] = bf16::from_f32(0.75);
            val_host[base] = bf16::from_f32(-0.25);
        }
    }
    key_host[(4 * 8) * 64] = bf16::from_f32(f32::NAN);

    let key = runtime.upload(&key_host, Shape::new([num_tokens, 8, 64]))?;
    let val = runtime.upload(&val_host, Shape::new([num_tokens, 8, 64]))?;
    let slots = runtime.upload(&[0i64, 1, 2, 3, 4], Shape::new([num_tokens]))?;
    fp8_cache.write_lfm2(&runtime, &key, &val, &slots)?;

    let (k_fp8, v_fp8, k_scales, v_scales) = fp8_cache
        .fp8_parts()
        .expect("FP8 cache must expose fp8_parts");
    let k_scales_host: Vec<f32> = runtime.download(k_scales)?;
    let v_scales_host: Vec<f32> = runtime.download(v_scales)?;
    let k_bytes: Vec<u8> = runtime.download(k_fp8)?;
    let v_bytes: Vec<u8> = runtime.download(v_fp8)?;

    for tok in 0..num_tokens {
        for h in 0..8 {
            let vec_idx = h * 16 + tok;
            let ks = k_scales_host[vec_idx];
            let vs = v_scales_host[vec_idx];
            assert!(
                ks.is_finite() && ks > 0.0,
                "tok={tok} h={h} key_scale must be finite positive, got {ks}"
            );
            assert!(
                vs.is_finite() && vs > 0.0,
                "tok={tok} h={h} value_scale must be finite positive, got {vs}"
            );
            let elem_base = vec_idx * 64;
            let k_slice = &k_bytes[elem_base..elem_base + 64];
            let v_slice = &v_bytes[elem_base..elem_base + 64];
            if tok == 0 {
                assert_eq!(ks, 1.0);
                assert_eq!(vs, 1.0);
                assert!(k_slice.iter().all(|&b| b == 0));
                assert!(v_slice.iter().all(|&b| b == 0));
            } else if tok <= 3 {
                // E4M3 NaN encodings are 0x7f (+NaN) and 0xff (-NaN).
                assert!(
                    k_slice.iter().all(|&b| (b & 0x7f) != 0x7f),
                    "tok={tok} h={h} produced unexpected FP8 NaN in K"
                );
                assert!(
                    v_slice.iter().all(|&b| (b & 0x7f) != 0x7f),
                    "tok={tok} h={h} produced unexpected FP8 NaN in V"
                );
            } else if tok == 4 {
                if h == 0 {
                    // Lane 0 received NaN -> preserved as E4M3 NaN (0x7f/0xff); finite lanes unaffected
                    assert_eq!(k_slice[0] & 0x7f, 0x7f);
                    assert!(k_slice[1..].iter().all(|&b| (b & 0x7f) != 0x7f));
                } else {
                    assert!(k_slice.iter().all(|&b| (b & 0x7f) != 0x7f));
                }
            }
        }
    }

    // Also run attention over tokens 0..=1 (zero + subnormal) to confirm finite non-NaN output
    let query = runtime.upload(&vec![bf16::from_f32(0.5); 32 * 64], Shape::new([1, 32, 64]))?;
    let pos = runtime.upload(&[1u32], Shape::new([1]))?;
    let out = readback(
        &runtime,
        &paged_attention_fast_lfm2_bf16(&runtime, &query, &fp8_cache, &pos)?,
    )?;
    assert!(
        out.iter()
            .all(|v| v.to_f32().is_finite() && v.to_f32().abs() < 1e-6),
        "zero+subnormal FP8 KV attention output must be finite near zero"
    );
    Ok(())
}
