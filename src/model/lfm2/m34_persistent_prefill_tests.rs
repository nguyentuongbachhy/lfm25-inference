use std::{env, fs, path::PathBuf};

use anyhow::Result;
use half::bf16;
use serde::Serialize;

use crate::{
    cache::{KvPageSize, KvPrecision, PagedKvArena},
    cuda::CudaRuntime,
    model::Fp8PrecisionPolicy,
    ops,
    precision::ExecutionPhase,
    tensor::Shape,
};

use super::{Lfm2Model, RaggedBatchInput};

fn model_dir() -> PathBuf {
    env::var("LFM25_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("models/LFM2.5-1.2B-Instruct"))
}

fn pseudo_bf16_vec(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(bf16::from_f32(u * scale));
    }
    out
}

fn cosine_and_max_abs(a: &[bf16], b: &[bf16]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x.to_f32() as f64;
        let yf = y.to_f32() as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        max_abs = max_abs.max((xf - yf).abs());
    }
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (cos, max_abs)
}

fn argmax_bf16_slice(row: &[bf16]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.to_f32().total_cmp(&b.to_f32()))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn verify_paged_hybrid_flash_case(
    runtime: &CudaRuntime,
    page_size: KvPageSize,
    kv_precision: KvPrecision,
    segments: &[(usize, usize)], // (prefix_len, new_q_len)
    seed: u64,
) -> Result<(f64, f64)> {
    let ps = page_size.value();
    let num_slots = segments.len();
    let max_total_len = segments.iter().map(|(c, q)| c + q).max().unwrap_or(1);
    let block_table_stride = max_total_len.div_ceil(ps).max(1);
    let total_pages: usize = segments
        .iter()
        .map(|(c, q)| (c + q).div_ceil(ps))
        .sum::<usize>()
        .max(1)
        + 4;

    let mut arena =
        PagedKvArena::new_with_precision(runtime, total_pages, page_size, kv_precision)?;
    let mut block_tables_host = vec![0u32; num_slots * block_table_stride];
    let mut next_page = 0u32;

    // Assign scrambled physical pages (stride + reverse order) so page indirection is exercised!
    let mut slot_pages: Vec<Vec<u32>> = Vec::with_capacity(num_slots);
    for (slot, &(c, q)) in segments.iter().enumerate() {
        let pages_needed = (c + q).div_ceil(ps);
        let mut pages = Vec::with_capacity(pages_needed);
        for p in 0..pages_needed {
            // Interleave/scramble physical page indices within [0, total_pages)
            let phys = (total_pages as u32 - 1) - next_page;
            next_page += 1;
            block_tables_host[slot * block_table_stride + p] = phys;
            pages.push(phys);
        }
        slot_pages.push(pages);
    }

    // Write prefix tokens into arena first.
    let mut prefix_slots_host = Vec::new();
    for (slot, &(c, _)) in segments.iter().enumerate() {
        for pos in 0..c {
            let lp = pos / ps;
            let off = pos % ps;
            let phys_slot = (slot_pages[slot][lp] as usize) * ps + off;
            prefix_slots_host.push(phys_slot as i64);
        }
    }
    let total_prefix = prefix_slots_host.len();
    if total_prefix > 0 {
        let prefix_k_host = pseudo_bf16_vec(total_prefix * 8 * 64, seed ^ 0x1111, 0.5);
        let prefix_v_host = pseudo_bf16_vec(total_prefix * 8 * 64, seed ^ 0x2222, 0.5);
        let pk = runtime.upload(&prefix_k_host, Shape::new([total_prefix, 8, 64]))?;
        let pv = runtime.upload(&prefix_v_host, Shape::new([total_prefix, 8, 64]))?;
        let pslots = runtime.upload(&prefix_slots_host, Shape::new([total_prefix]))?;
        arena.write_lfm2(runtime, &pk, &pv, &pslots)?;
    }

    // Build current ragged batch metadata & Q/K/V.
    let mut request_slots_host = Vec::new();
    let mut positions_host = Vec::new();
    let mut current_slots_host = Vec::new();
    let mut segment_offsets_host = vec![0u32];
    let mut max_seg = 0usize;
    for (slot, &(c, q)) in segments.iter().enumerate() {
        max_seg = max_seg.max(q);
        for off_q in 0..q {
            let pos = c + off_q;
            request_slots_host.push(slot as u32);
            positions_host.push(pos as u32);
            let lp = pos / ps;
            let off = pos % ps;
            current_slots_host.push(((slot_pages[slot][lp] as usize) * ps + off) as i64);
        }
        segment_offsets_host.push(positions_host.len() as u32);
    }
    let total_q = positions_host.len();
    let q_host = pseudo_bf16_vec(total_q * 32 * 64, seed ^ 0x3333, 0.5);
    let k_host = pseudo_bf16_vec(total_q * 8 * 64, seed ^ 0x4444, 0.5);
    let v_host = pseudo_bf16_vec(total_q * 8 * 64, seed ^ 0x5555, 0.5);

    let q_dev = runtime.upload(&q_host, Shape::new([total_q, 32, 64]))?;
    let k_dev = runtime.upload(&k_host, Shape::new([total_q, 8, 64]))?;
    let v_dev = runtime.upload(&v_host, Shape::new([total_q, 8, 64]))?;
    let cslots_dev = runtime.upload(&current_slots_host, Shape::new([total_q]))?;
    arena.write_lfm2(runtime, &k_dev, &v_dev, &cslots_dev)?;

    let bt_dev = runtime.upload(
        &block_tables_host,
        Shape::new([num_slots, block_table_stride]),
    )?;
    let rslots_dev = runtime.upload(&request_slots_host, Shape::new([total_q]))?;
    let pos_dev = runtime.upload(&positions_host, Shape::new([total_q]))?;
    let seg_dev = runtime.upload(
        &segment_offsets_host,
        Shape::new([segment_offsets_host.len()]),
    )?;

    let ref_out = ops::hybrid_ragged_attention_lfm2_bf16(
        runtime,
        ops::HybridRaggedAttentionInput {
            query: &q_dev,
            current_key: &k_dev,
            current_value: &v_dev,
            arena: &arena,
            block_tables: &bt_dev,
            block_table_stride,
            request_slots: &rslots_dev,
            position_ids: &pos_dev,
            segment_offsets: &seg_dev,
        },
    )?;

    let mut flash_out = runtime.alloc_bf16(Shape::new([total_q, 32, 64]))?;
    ops::paged_hybrid_ragged_flash_attention_lfm2_bf16_into(
        runtime,
        ops::PagedHybridFlashAttentionInput {
            query: &q_dev,
            arena: &arena,
            block_tables: &bt_dev,
            block_table_stride,
            request_slots: &rslots_dev,
            position_ids: &pos_dev,
            segment_offsets: &seg_dev,
            max_segment_tokens: max_seg,
        },
        &mut flash_out,
    )?;

    let ref_host = runtime.download(&ref_out)?;
    let flash_host = runtime.download(&flash_out)?;
    for &x in &flash_host {
        assert!(x.to_f32().is_finite(), "non-finite flash output");
    }
    Ok(cosine_and_max_abs(&ref_host, &flash_host))
}

#[test]
fn m34_paged_hybrid_flash_attention_matches_scalar_reference_bf16_and_fp8_kv() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let cases: &[(&str, &[(usize, usize)])] = &[
        ("cold_17", &[(0, 17)]),
        ("cold_64", &[(0, 64)]),
        ("cold_129", &[(0, 129)]),
        ("segmented_cold", &[(0, 33), (0, 65), (0, 19)]),
        ("partial_page_chunk", &[(19, 47)]),
        ("deep_chunk", &[(512, 67)]),
        ("single_tok_ext", &[(100, 1)]),
        (
            "mixed_prefill_decode",
            &[(37, 65), (19, 1), (128, 1), (0, 17), (5, 1), (257, 1)],
        ),
    ];

    for (idx, &(name, segs)) in cases.iter().enumerate() {
        for page_size in [KvPageSize::P16, KvPageSize::P32] {
            for kv_prec in [KvPrecision::Bf16, KvPrecision::Fp8E4M3] {
                let (cos, max_abs) = verify_paged_hybrid_flash_case(
                    &runtime,
                    page_size,
                    kv_prec,
                    segs,
                    0xA5A5_0000 + idx as u64,
                )?;
                let (min_cos, max_err) = match kv_prec {
                    KvPrecision::Bf16 => (0.99999, 0.02),
                    // FP8 KV reads current chunk from FP8 arena whereas scalar hybrid_ragged reads
                    // current chunk from BF16, so allow small FP8 E4M3 quantization delta.
                    KvPrecision::Fp8E4M3 => (0.999, 0.08),
                };
                assert!(
                    cos >= min_cos && max_abs <= max_err,
                    "case={name} ps={} kv={kv_prec:?} FAILED: cos={cos:.6} max_abs={max_abs:.6}",
                    page_size.value(),
                );
            }
        }
    }
    Ok(())
}

#[test]
fn m34_fused_swiglu_mxfp8_matches_unfused_byte_for_byte() -> Result<()> {
    let runtime = CudaRuntime::new(0)?;
    let intermediate_size = 8192usize;
    for &rows in &[37usize, 128, 289] {
        let packed_host = pseudo_bf16_vec(rows * intermediate_size * 2, 0xCAFE + rows as u64, 1.2);
        let packed = runtime.upload(&packed_host, Shape::new([rows, intermediate_size * 2]))?;

        let activated = ops::silu_mul_packed_bf16(&runtime, &packed)?;
        let scale_len = crate::cuda::mxfp8_scale_storage_len(rows, intermediate_size)?;
        let mut ref_fp8 = runtime.alloc_uninit::<u8>(Shape::new([rows, intermediate_size]))?;
        let mut ref_scales = runtime.zeros::<u8>(Shape::new([scale_len]))?;
        unsafe {
            runtime.kernels().fp8_quantize().launch_bf16_mxfp8_vec32(
                runtime.stream(),
                activated.storage(),
                ref_fp8.storage_mut(),
                ref_scales.storage_mut(),
                rows,
                intermediate_size,
            )?;
        }

        let mut fused_fp8 = runtime.alloc_uninit::<u8>(Shape::new([rows, intermediate_size]))?;
        let mut fused_scales = runtime.alloc_uninit::<u8>(Shape::new([scale_len]))?;
        ops::silu_mul_packed_bf16_to_mxfp8_vec32_into(
            &runtime,
            &packed,
            &mut fused_fp8,
            &mut fused_scales,
        )?;

        assert_eq!(
            runtime.download(&fused_fp8)?,
            runtime.download(&ref_fp8)?,
            "fused SwiGLU->MXFP8 data mismatch for rows={rows}"
        );
        assert_eq!(
            runtime.download(&fused_scales)?,
            runtime.download(&ref_scales)?,
            "fused SwiGLU->MXFP8 scale mismatch for rows={rows}"
        );
    }
    Ok(())
}

#[test]
fn m34_full_model_chunked_prefill_no_logits_and_zero_pool_misses() -> Result<()> {
    let dir = model_dir();
    if !dir.join("model.safetensors").exists() {
        return Ok(());
    }
    let runtime = CudaRuntime::new(0)?;
    let model = Lfm2Model::load(&runtime, &dir)?;
    let tokenizer = crate::tokenizer::Lfm2Tokenizer::from_model_dir(&dir)?;

    let mut prompt_text = String::from(
        "You are a helpful assistant. Summarize the following systems engineering notes concisely.\n",
    );
    while prompt_text.len() < 4800 {
        prompt_text.push_str(
            "The paged attention kernel maps logical token positions to physical KV pages so prefix blocks can be shared across requests without copying memory. ",
        );
    }
    prompt_text.push_str(
        "\nQuestion: What is the capital of France? Answer in one word: The capital of France is",
    );
    let mut prompt_tokens = tokenizer.encode_text(&prompt_text)?;
    prompt_tokens.truncate(1024);
    let prompt_len = prompt_tokens.len();
    let positions_full: Vec<u32> = (0..prompt_len as u32).collect();
    let slots_full = vec![0u32; prompt_len];

    // 1. Contiguous BF16 prefill reference
    let mut cache_full = model.new_batch_cache_with_precision(
        &runtime,
        2,
        1024,
        128,
        KvPageSize::P16,
        KvPrecision::Bf16,
    )?;
    cache_full.reserve(0, prompt_len + 8)?;
    let full_logits = model.forward_ragged_batch(
        &runtime,
        &mut cache_full,
        RaggedBatchInput {
            token_ids: &prompt_tokens,
            positions: &positions_full,
            request_slots: &slots_full,
            segment_offsets: &[0, prompt_len as u32],
            segment_slots: &[0],
            output_rows: &[(prompt_len - 1) as u32],
            execution_phase: ExecutionPhase::PurePrefill,
        },
    )?;
    let full_host = runtime.download(&full_logits)?;
    let full_argmax = argmax_bf16_slice(&full_host);
    cache_full.release(&runtime, 0)?;

    // 2. Chunked prefill (512 + 300 + 212) using `forward_ragged_batch_no_logits` on chunks 1 & 2!
    let mut cache_chunked = model.new_batch_cache_with_precision(
        &runtime,
        2,
        576,
        128,
        KvPageSize::P16,
        KvPrecision::Bf16,
    )?;
    // Warm up workspace once so we can verify ZERO pool misses in steady state!
    cache_chunked.reserve(0, prompt_len + 8)?;
    model.forward_ragged_batch_no_logits(
        &runtime,
        &mut cache_chunked,
        RaggedBatchInput {
            token_ids: &prompt_tokens[0..512],
            positions: &positions_full[0..512],
            request_slots: &slots_full[0..512],
            segment_offsets: &[0, 512],
            segment_slots: &[0],
            output_rows: &[511],
            execution_phase: ExecutionPhase::PurePrefill,
        },
    )?;
    runtime.synchronize()?;
    cache_chunked.release(&runtime, 0)?;

    // Now measure steady-state chunked prefill with pool stats!
    cache_chunked.reserve(0, prompt_len + 8)?;
    let pool_before = runtime.bf16_pool_stats();
    let fp8_before = runtime.fp8_pool_stats();

    // Chunk 1: 0..512 (no logits)
    model.forward_ragged_batch_no_logits(
        &runtime,
        &mut cache_chunked,
        RaggedBatchInput {
            token_ids: &prompt_tokens[0..512],
            positions: &positions_full[0..512],
            request_slots: &slots_full[0..512],
            segment_offsets: &[0, 512],
            segment_slots: &[0],
            output_rows: &[511],
            execution_phase: ExecutionPhase::PurePrefill,
        },
    )?;
    // Chunk 2: 512..812 (300 tokens, non-pow2, partial page boundary, no logits)
    model.forward_ragged_batch_no_logits(
        &runtime,
        &mut cache_chunked,
        RaggedBatchInput {
            token_ids: &prompt_tokens[512..812],
            positions: &positions_full[512..812],
            request_slots: &slots_full[512..812],
            segment_offsets: &[0, 300],
            segment_slots: &[0],
            output_rows: &[299],
            execution_phase: ExecutionPhase::PurePrefill,
        },
    )?;
    let pool_after_no_logits = runtime.bf16_pool_stats();
    let fp8_after_no_logits = runtime.fp8_pool_stats();
    assert_eq!(
        pool_after_no_logits.misses - pool_before.misses,
        0,
        "no-logits chunked prefill must have 0 BF16 pool misses"
    );
    assert_eq!(
        pool_after_no_logits.hits - pool_before.hits,
        0,
        "no-logits chunked prefill must make 0 BF16 pool allocations"
    );
    assert_eq!(
        fp8_after_no_logits.misses - fp8_before.misses,
        0,
        "no-logits chunked prefill must have 0 FP8 pool misses"
    );

    // Chunk 3: 812..prompt_len (emitting final logits)
    let tail_len = prompt_len - 812;
    let chunked_logits = model.forward_ragged_batch(
        &runtime,
        &mut cache_chunked,
        RaggedBatchInput {
            token_ids: &prompt_tokens[812..prompt_len],
            positions: &positions_full[812..prompt_len],
            request_slots: &slots_full[812..prompt_len],
            segment_offsets: &[0, tail_len as u32],
            segment_slots: &[0],
            output_rows: &[(tail_len - 1) as u32],
            execution_phase: ExecutionPhase::PurePrefill,
        },
    )?;
    let chunked_host = runtime.download(&chunked_logits)?;
    let chunked_argmax = argmax_bf16_slice(&chunked_host);
    let (cos, max_abs) = cosine_and_max_abs(&full_host, &chunked_host);
    eprintln!(
        "chunked_parity: cos={cos:.6} max_abs={max_abs:.4} full_argmax={full_argmax} ({:.4}) chunked_argmax={chunked_argmax} ({:.4}) full_at_chunked={:.4} chunked_at_full={:.4}",
        full_host[full_argmax].to_f32(),
        chunked_host[chunked_argmax].to_f32(),
        full_host[chunked_argmax].to_f32(),
        chunked_host[full_argmax].to_f32(),
    );
    assert!(
        cos > 0.9995 && max_abs < 0.35,
        "chunked prefill logit parity failed: cos={cos:.6}, max_abs={max_abs:.4}"
    );
    assert_eq!(
        full_argmax, chunked_argmax,
        "chunked prefill argmax mismatch: full={full_argmax} vs chunked={chunked_argmax}"
    );

    // Also verify next decode step matches between full and chunked!
    let next_tok = full_argmax as u32;
    cache_full.reserve(1, prompt_len + 8)?; // unused, just keep cache_full valid
    cache_full.release(&runtime, 1)?;
    // Re-run contiguous prefill + 1 decode step vs chunked + 1 decode step
    let d_chunked = model.forward_decode_batch(
        &runtime,
        &mut cache_chunked,
        &[next_tok],
        &[prompt_len as u32],
        &[0],
    )?;
    let d_chunked_host = runtime.download(&d_chunked)?;
    let d_chunked_argmax = argmax_bf16_slice(&d_chunked_host);

    cache_full.reserve(0, prompt_len + 8)?;
    let _ = model.forward_ragged_batch(
        &runtime,
        &mut cache_full,
        RaggedBatchInput {
            token_ids: &prompt_tokens,
            positions: &positions_full,
            request_slots: &slots_full,
            segment_offsets: &[0, prompt_len as u32],
            segment_slots: &[0],
            output_rows: &[(prompt_len - 1) as u32],
            execution_phase: ExecutionPhase::PurePrefill,
        },
    )?;
    let d_full = model.forward_decode_batch(
        &runtime,
        &mut cache_full,
        &[next_tok],
        &[prompt_len as u32],
        &[0],
    )?;
    let d_full_host = runtime.download(&d_full)?;
    let d_full_argmax = argmax_bf16_slice(&d_full_host);
    let (d_cos, d_max_abs) = cosine_and_max_abs(&d_full_host, &d_chunked_host);
    assert_eq!(
        d_full_argmax, d_chunked_argmax,
        "post-prefill decode argmax mismatch: full={d_full_argmax} vs chunked={d_chunked_argmax}"
    );
    assert!(
        d_cos > 0.9999 && d_max_abs < 0.35,
        "post-prefill decode parity failed: cos={d_cos:.6} max_abs={d_max_abs:.4}"
    );

    Ok(())
}

#[derive(Serialize)]
struct M34WorkloadRow {
    workload: String,
    tokens: usize,
    bf16_ms: f64,
    fp8_frontier_ms: f64,
    mxfp8_mlp_ms: f64,
    mxfp8_all_ms: f64,
    bf16_tok_s: f64,
    mxfp8_all_tok_s: f64,
    bf16_pool_misses_per_step: u64,
    bf16_pool_dropped_per_step: u64,
}

#[derive(Serialize)]
struct M34KernelMicrobench {
    name: String,
    old_ms: f64,
    new_ms: f64,
    speedup: f64,
}

#[derive(Serialize)]
struct M34Report {
    workloads: Vec<M34WorkloadRow>,
    attention_microbench: Vec<M34KernelMicrobench>,
    short_conv_ms_by_m: Vec<(usize, f64)>,
    prefill_workspace_576_mib: f64,
    prefill_workspace_2048_mib: f64,
    mxfp8_mlp_resident_mib: f64,
    mxfp8_all_resident_mib: f64,
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[xs.len() / 2]
}

#[test]
#[ignore = "M34 persistent prefill GPU benchmark"]
fn m34_run_persistent_prefill_benchmark() -> Result<()> {
    let dir = model_dir();
    let runtime = CudaRuntime::new(0)?;
    let mut model = Lfm2Model::load(&runtime, &dir)?;

    // Install decode FP8 policy so fp8-frontier can share its weights (+0 MiB).
    let policy_path = PathBuf::from("docs/benchmarks/fp8/selected-policy.json");
    if policy_path.exists() {
        let policy: Fp8PrecisionPolicy = serde_json::from_str(&fs::read_to_string(&policy_path)?)?;
        let _ = model.install_fp8_policy_with_provenance_gate(&runtime, &policy, true)?;
    }

    let ws_576 =
        super::PrefillWorkspace::required_bytes(model.config(), 576)? as f64 / (1024.0 * 1024.0);
    let ws_2048 =
        super::PrefillWorkspace::required_bytes(model.config(), 2048)? as f64 / (1024.0 * 1024.0);

    // 1. Attention kernel microbench: old scalar hybrid_ragged vs new paged_hybrid_ragged_flash
    let mut attention_microbench = Vec::new();
    let attn_cases: &[(&str, &[(usize, usize)])] = &[
        ("contiguous_512", &[(0, 512)]),
        ("contiguous_2048", &[(0, 2048)]),
        ("contiguous_4096", &[(0, 4096)]),
        ("chunk_c512_q512", &[(512, 512)]),
        ("chunk_c1024_q512", &[(1024, 512)]),
        ("chunk_c1536_q289", &[(1536, 289)]),
        (
            "mixed_1x512_8d",
            &[
                (0, 512),
                (512, 1),
                (512, 1),
                (512, 1),
                (512, 1),
                (512, 1),
                (512, 1),
                (512, 1),
                (512, 1),
            ],
        ),
    ];
    let ev_s = runtime.create_timing_event()?;
    let ev_e = runtime.create_timing_event()?;
    for &(name, segs) in attn_cases {
        let ps = 16usize;
        let num_slots = segs.len();
        let max_len = segs.iter().map(|(c, q)| c + q).max().unwrap_or(1);
        let stride = max_len.div_ceil(ps);
        let pages: usize = segs
            .iter()
            .map(|(c, q)| (c + q).div_ceil(ps))
            .sum::<usize>()
            + 2;
        let mut arena =
            PagedKvArena::new_with_precision(&runtime, pages, KvPageSize::P16, KvPrecision::Bf16)?;
        let mut bt_host = vec![0u32; num_slots * stride];
        let mut next_p = 0u32;
        let mut rslots = Vec::new();
        let mut pos = Vec::new();
        let mut cslots = Vec::new();
        let mut seg_off = vec![0u32];
        let mut max_seg = 0usize;
        for (slot, &(c, q)) in segs.iter().enumerate() {
            max_seg = max_seg.max(q);
            let np = (c + q).div_ceil(ps);
            for p in 0..np {
                bt_host[slot * stride + p] = next_p;
                next_p += 1;
            }
            for o in 0..q {
                let p = c + o;
                rslots.push(slot as u32);
                pos.push(p as u32);
                let phys = bt_host[slot * stride + p / ps] as usize;
                cslots.push((phys * ps + (p % ps)) as i64);
            }
            seg_off.push(pos.len() as u32);
        }
        let n_tok = pos.len();
        let q_dev = runtime.zeros::<bf16>(Shape::new([n_tok, 32, 64]))?;
        let k_dev = runtime.zeros::<bf16>(Shape::new([n_tok, 8, 64]))?;
        let v_dev = runtime.zeros::<bf16>(Shape::new([n_tok, 8, 64]))?;
        let cslots_dev = runtime.upload(&cslots, Shape::new([n_tok]))?;
        arena.write_lfm2(&runtime, &k_dev, &v_dev, &cslots_dev)?;
        let bt_dev = runtime.upload(&bt_host, Shape::new([num_slots, stride]))?;
        let rslots_dev = runtime.upload(&rslots, Shape::new([n_tok]))?;
        let pos_dev = runtime.upload(&pos, Shape::new([n_tok]))?;
        let seg_dev = runtime.upload(&seg_off, Shape::new([seg_off.len()]))?;
        let mut out_dev = runtime.alloc_bf16(Shape::new([n_tok, 32, 64]))?;

        // 6 layers equivalent (x6)
        let mut old_samples = Vec::new();
        let mut new_samples = Vec::new();
        for iter in 0..7 {
            runtime.record_into_timing_event(&ev_s)?;
            for _ in 0..6 {
                let _ = ops::hybrid_ragged_attention_lfm2_bf16(
                    &runtime,
                    ops::HybridRaggedAttentionInput {
                        query: &q_dev,
                        current_key: &k_dev,
                        current_value: &v_dev,
                        arena: &arena,
                        block_tables: &bt_dev,
                        block_table_stride: stride,
                        request_slots: &rslots_dev,
                        position_ids: &pos_dev,
                        segment_offsets: &seg_dev,
                    },
                )?;
            }
            runtime.record_into_timing_event(&ev_e)?;
            let ms = runtime.elapsed_ms(&ev_s, &ev_e)?;
            if iter >= 2 {
                old_samples.push(ms);
            }
        }
        for iter in 0..7 {
            runtime.record_into_timing_event(&ev_s)?;
            for _ in 0..6 {
                ops::paged_hybrid_ragged_flash_attention_lfm2_bf16_into(
                    &runtime,
                    ops::PagedHybridFlashAttentionInput {
                        query: &q_dev,
                        arena: &arena,
                        block_tables: &bt_dev,
                        block_table_stride: stride,
                        request_slots: &rslots_dev,
                        position_ids: &pos_dev,
                        segment_offsets: &seg_dev,
                        max_segment_tokens: max_seg,
                    },
                    &mut out_dev,
                )?;
            }
            runtime.record_into_timing_event(&ev_e)?;
            let ms = runtime.elapsed_ms(&ev_s, &ev_e)?;
            if iter >= 2 {
                new_samples.push(ms);
            }
        }
        let old_ms = median(old_samples);
        let new_ms = median(new_samples);
        eprintln!(
            "ATTN_6L {name:<18}: old={old_ms:7.3} ms -> new={new_ms:7.3} ms ({:.2}x)",
            old_ms / new_ms
        );
        attention_microbench.push(M34KernelMicrobench {
            name: name.to_string(),
            old_ms,
            new_ms,
            speedup: old_ms / new_ms,
        });
    }

    // 2. Short-conv 10-layer microbench
    let mut short_conv_ms_by_m = Vec::new();
    for &m in &[512usize, 1024, 2048] {
        let proj = runtime.zeros::<bf16>(Shape::new([m, 6144]))?;
        let w = runtime.zeros::<bf16>(Shape::new([2048, 1, 3]))?;
        let mut states = runtime.zeros::<bf16>(Shape::new([1, 2048, 2]))?;
        let seg_off = runtime.upload(&[0u32, m as u32], Shape::new([2]))?;
        let seg_slots = runtime.upload(&[0u32], Shape::new([1]))?;
        let mut out = runtime.alloc_bf16(Shape::new([m, 2048]))?;
        let mut samples = Vec::new();
        for iter in 0..7 {
            runtime.record_into_timing_event(&ev_s)?;
            for _ in 0..10 {
                ops::short_conv_segmented_lfm2_bf16_into(
                    &runtime,
                    &proj,
                    &w,
                    &mut states,
                    &seg_off,
                    &seg_slots,
                    &mut out,
                )?;
            }
            runtime.record_into_timing_event(&ev_e)?;
            let ms = runtime.elapsed_ms(&ev_s, &ev_e)?;
            if iter >= 2 {
                samples.push(ms);
            }
        }
        let med = median(samples);
        eprintln!("CONV_10L M={m}: {med:.3} ms");
        short_conv_ms_by_m.push((m, med));
    }

    // 3. Full-model workload matrix across 4 precision modes
    type WorkloadFn<'a> = Box<dyn Fn(&Lfm2Model, &mut super::BatchModelCache) -> Result<f64> + 'a>;
    let ev_s_ref = &ev_s;
    let ev_e_ref = &ev_e;
    let make_contiguous = |n: usize| -> (String, usize, WorkloadFn<'_>) {
        let rt = &runtime;
        (
            format!("cold_contiguous_{n}"),
            n,
            Box::new(move |m, cache| {
                let toks: Vec<u32> = (0..n).map(|i| 100 + (i as u32 % 1000)).collect();
                let pos: Vec<u32> = (0..n as u32).collect();
                let slots = vec![0u32; n];
                let mut samples = Vec::new();
                for iter in 0..7 {
                    cache.reserve(0, n + 4)?;
                    rt.record_into_timing_event(ev_s_ref)?;
                    let _ = m.forward_ragged_batch(
                        rt,
                        cache,
                        RaggedBatchInput {
                            token_ids: &toks,
                            positions: &pos,
                            request_slots: &slots,
                            segment_offsets: &[0, n as u32],
                            segment_slots: &[0],
                            output_rows: &[(n - 1) as u32],
                            execution_phase: ExecutionPhase::PurePrefill,
                        },
                    )?;
                    rt.record_into_timing_event(ev_e_ref)?;
                    let ms = rt.elapsed_ms(ev_s_ref, ev_e_ref)?;
                    cache.release(rt, 0)?;
                    if iter >= 2 {
                        samples.push(ms);
                    }
                }
                Ok(median(samples))
            }),
        )
    };
    let make_prefix_ext = |c: usize, q: usize| -> (String, usize, WorkloadFn<'_>) {
        let rt = &runtime;
        (
            format!("prefix_ext_c{c}_q{q}"),
            q,
            Box::new(move |m, cache| {
                let toks: Vec<u32> = (0..q).map(|i| 100 + (i as u32 % 1000)).collect();
                let pos: Vec<u32> = (c..(c + q)).map(|p| p as u32).collect();
                let slots = vec![0u32; q];
                let mut samples = Vec::new();
                for iter in 0..7 {
                    cache.reserve(0, c + q + 4)?;
                    cache.prime_context(rt, 1, c)?;
                    rt.synchronize()?;
                    rt.record_into_timing_event(ev_s_ref)?;
                    let _ = m.forward_ragged_batch(
                        rt,
                        cache,
                        RaggedBatchInput {
                            token_ids: &toks,
                            positions: &pos,
                            request_slots: &slots,
                            segment_offsets: &[0, q as u32],
                            segment_slots: &[0],
                            output_rows: &[(q - 1) as u32],
                            execution_phase: ExecutionPhase::PurePrefill,
                        },
                    )?;
                    rt.record_into_timing_event(ev_e_ref)?;
                    let ms = rt.elapsed_ms(ev_s_ref, ev_e_ref)?;
                    cache.release(rt, 0)?;
                    if iter >= 2 {
                        samples.push(ms);
                    }
                }
                Ok(median(samples))
            }),
        )
    };
    let make_chunked_1825 = || -> (String, usize, WorkloadFn<'_>) {
        let rt = &runtime;
        let chunks = [512usize, 512, 512, 289];
        (
            "chunked_1825_4x".to_string(),
            1825,
            Box::new(move |m, cache| {
                let toks: Vec<u32> = (0..1825).map(|i| 100 + (i as u32 % 1000)).collect();
                let mut samples = Vec::new();
                for iter in 0..7 {
                    cache.reserve(0, 1825 + 4)?;
                    rt.record_into_timing_event(ev_s_ref)?;
                    let mut off = 0usize;
                    for (ci, &clen) in chunks.iter().enumerate() {
                        let pos: Vec<u32> = (off..(off + clen)).map(|p| p as u32).collect();
                        let slots = vec![0u32; clen];
                        let input = RaggedBatchInput {
                            token_ids: &toks[off..off + clen],
                            positions: &pos,
                            request_slots: &slots,
                            segment_offsets: &[0, clen as u32],
                            segment_slots: &[0],
                            output_rows: &[(clen - 1) as u32],
                            execution_phase: ExecutionPhase::PurePrefill,
                        };
                        if ci + 1 < chunks.len() {
                            m.forward_ragged_batch_no_logits(rt, cache, input)?;
                        } else {
                            let _ = m.forward_ragged_batch(rt, cache, input)?;
                        }
                        off += clen;
                    }
                    rt.record_into_timing_event(ev_e_ref)?;
                    let ms = rt.elapsed_ms(ev_s_ref, ev_e_ref)?;
                    cache.release(rt, 0)?;
                    if iter >= 2 {
                        samples.push(ms);
                    }
                }
                Ok(median(samples))
            }),
        )
    };
    let make_mixed = |prefill_n: usize,
                      prefill_segs: usize,
                      decode_n: usize|
     -> (String, usize, WorkloadFn<'_>) {
        let rt = &runtime;
        let total = prefill_n * prefill_segs + decode_n;
        (
            format!("mixed_{prefill_segs}x{prefill_n}_{decode_n}d"),
            total,
            Box::new(move |m, cache| {
                let mut samples = Vec::new();
                for iter in 0..7 {
                    for s in 0..decode_n {
                        cache.reserve(s, 520)?;
                    }
                    cache.prime_context(rt, decode_n, 512)?;
                    for p in 0..prefill_segs {
                        cache.reserve(decode_n + p, prefill_n + 4)?;
                    }
                    rt.synchronize()?;
                    let mut toks = Vec::with_capacity(total);
                    let mut pos = Vec::with_capacity(total);
                    let mut rslots = Vec::with_capacity(total);
                    let mut seg_off = vec![0u32];
                    let mut seg_slots = Vec::new();
                    let mut out_rows = Vec::new();
                    for s in 0..decode_n {
                        toks.push(42);
                        pos.push(512);
                        rslots.push(s as u32);
                        seg_off.push(toks.len() as u32);
                        seg_slots.push(s as u32);
                        out_rows.push((toks.len() - 1) as u32);
                    }
                    for p in 0..prefill_segs {
                        let slot = (decode_n + p) as u32;
                        for k in 0..prefill_n {
                            toks.push(100 + (k as u32 % 1000));
                            pos.push(k as u32);
                            rslots.push(slot);
                        }
                        seg_off.push(toks.len() as u32);
                        seg_slots.push(slot);
                        out_rows.push((toks.len() - 1) as u32);
                    }
                    rt.record_into_timing_event(ev_s_ref)?;
                    let _ = m.forward_ragged_batch(
                        rt,
                        cache,
                        RaggedBatchInput {
                            token_ids: &toks,
                            positions: &pos,
                            request_slots: &rslots,
                            segment_offsets: &seg_off,
                            segment_slots: &seg_slots,
                            output_rows: &out_rows,
                            execution_phase: ExecutionPhase::MixedPrefillDecode,
                        },
                    )?;
                    rt.record_into_timing_event(ev_e_ref)?;
                    let ms = rt.elapsed_ms(ev_s_ref, ev_e_ref)?;
                    for s in 0..(decode_n + prefill_segs) {
                        cache.release(rt, s)?;
                    }
                    if iter >= 2 {
                        samples.push(ms);
                    }
                }
                Ok(median(samples))
            }),
        )
    };

    let mut suite: Vec<(String, usize, WorkloadFn<'_>)> = vec![
        make_contiguous(32),
        make_contiguous(128),
        make_contiguous(256),
        make_contiguous(512),
        make_contiguous(1024),
        make_contiguous(1825),
        make_contiguous(2048),
        make_contiguous(4096),
        make_prefix_ext(512, 512),
        make_prefix_ext(1024, 512),
        make_prefix_ext(1536, 289),
        make_chunked_1825(),
        make_mixed(512, 1, 8),
        make_mixed(256, 1, 8),
        make_mixed(256, 2, 4),
    ];

    let mut bf16_ms = vec![0.0; suite.len()];
    let mut fp8_ms = vec![0.0; suite.len()];
    let mut mx_mlp_ms = vec![0.0; suite.len()];
    let mut mx_all_ms = vec![0.0; suite.len()];
    let mut pool_misses = vec![0u64; suite.len()];
    let mut pool_dropped = vec![0u64; suite.len()];

    // Allocate one reusable cache sized up to 4096 tokens
    let mut cache = model.new_batch_cache_with_precision(
        &runtime,
        12,
        4096,
        640,
        KvPageSize::P16,
        KvPrecision::Bf16,
    )?;

    // Pass 1: BF16
    model.clear_prefill_precision();
    for (i, (name, _, f)) in suite.iter().enumerate() {
        let before = runtime.bf16_pool_stats();
        bf16_ms[i] = f(&model, &mut cache)?;
        let after = runtime.bf16_pool_stats();
        // Divide by 7 iterations (steady state misses are 0 or 1 for output logits)
        pool_misses[i] = (after.misses - before.misses) / 7;
        pool_dropped[i] = (after.dropped_elements - before.dropped_elements) / 7;
        eprintln!(
            "M34 BF16         {name:<20}: {:7.2} ms (misses/step={})",
            bf16_ms[i], pool_misses[i]
        );
    }

    // Pass 2: FP8 Frontier (+0 MiB)
    let _ = model.enable_prefill_fp8_frontier_from_decode(32, true)?;
    for (i, (name, _, f)) in suite.iter().enumerate() {
        fp8_ms[i] = f(&model, &mut cache)?;
        eprintln!(
            "M34 FP8-FRONTIER {name:<20}: {:7.2} ms ({:.2}x vs BF16)",
            fp8_ms[i],
            bf16_ms[i] / fp8_ms[i]
        );
    }

    // Pass 3: MXFP8 MLP
    let _ = model.install_prefill_mxfp8(&runtime, 32, true, |s| s.contains(".mlp."))?;
    let mxfp8_mlp_resident_mib = model.resident_weight_bytes() as f64 / (1024.0 * 1024.0);
    for (i, (name, _, f)) in suite.iter().enumerate() {
        mx_mlp_ms[i] = f(&model, &mut cache)?;
        eprintln!(
            "M34 MXFP8-MLP    {name:<20}: {:7.2} ms ({:.2}x vs BF16)",
            mx_mlp_ms[i],
            bf16_ms[i] / mx_mlp_ms[i]
        );
    }

    // Pass 4: MXFP8 All
    let _ = model.install_prefill_mxfp8(&runtime, 32, true, |_| true)?;
    let mxfp8_all_resident_mib = model.resident_weight_bytes() as f64 / (1024.0 * 1024.0);
    for (i, (name, _, f)) in suite.iter().enumerate() {
        mx_all_ms[i] = f(&model, &mut cache)?;
        eprintln!(
            "M34 MXFP8-ALL    {name:<20}: {:7.2} ms ({:.2}x vs BF16)",
            mx_all_ms[i],
            bf16_ms[i] / mx_all_ms[i]
        );
    }

    let mut workloads = Vec::new();
    for (i, (name, toks, _)) in suite.drain(..).enumerate() {
        workloads.push(M34WorkloadRow {
            workload: name,
            tokens: toks,
            bf16_ms: bf16_ms[i],
            fp8_frontier_ms: fp8_ms[i],
            mxfp8_mlp_ms: mx_mlp_ms[i],
            mxfp8_all_ms: mx_all_ms[i],
            bf16_tok_s: (toks as f64) * 1000.0 / bf16_ms[i],
            mxfp8_all_tok_s: (toks as f64) * 1000.0 / mx_all_ms[i],
            bf16_pool_misses_per_step: pool_misses[i],
            bf16_pool_dropped_per_step: pool_dropped[i],
        });
    }

    let report = M34Report {
        workloads,
        attention_microbench,
        short_conv_ms_by_m,
        prefill_workspace_576_mib: ws_576,
        prefill_workspace_2048_mib: ws_2048,
        mxfp8_mlp_resident_mib,
        mxfp8_all_resident_mib,
    };
    fs::create_dir_all("docs/campaign_v")?;
    fs::write(
        "docs/campaign_v/m34_persistent_prefill_measurements.json",
        serde_json::to_string_pretty(&report)?,
    )?;
    eprintln!("Wrote docs/campaign_v/m34_persistent_prefill_measurements.json");
    Ok(())
}
