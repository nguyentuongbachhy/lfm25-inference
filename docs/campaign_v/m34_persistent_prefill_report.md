# M34 — Persistent Prefill Execution Report

**Branch:** `research/adaptive-prefill-execution`  
**GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (SM120, 8,151 MiB VRAM)  
**Evidence:** [`m34_persistent_prefill_measurements.json`](m34_persistent_prefill_measurements.json) vs M31 baseline [`m31_baseline_measurements.json`](m31_baseline_measurements.json)

## 1. Optimization Gate Decisions

| Candidate | Measured Bottleneck (M31) | Decision | Evidence |
|---|---|---|---|
| **M34.1 Bounded `PrefillWorkspace`** | 36–108 `BufferPool` misses/step, 1.0–9.1 GiB dropped/step, up to 2.88 GiB internal fragmentation | **ACCEPTED** | **0 `BufferPool` misses/step** and **0 dropped elements** across all workloads (`32..4096`, chunked, mixed); fixed `59.9 MiB` at serving `maximum_batch_tokens=576`, explicitly accounted in `GpuMemoryBudget::prefill_workspace_bytes`. |
| **M34.2 Unified Tensor Core Paged Hybrid FlashAttention (`TILE_K=32`, `uint4` loads, BF16 & FP8 KV, `PS16`/`PS32`)** | Scalar `hybrid_ragged_attention` took 55.3% (`50.25 ms`) of `c1024+q512` and caused `+75.5%` chunking tax | **ACCEPTED** | **6.19×–8.24×** 6-layer attention speedup (`c1024+q512`: `49.315 -> 6.946 ms`, `7.10×`; `M=4096`: `584.963 -> 71.743 ms`, `8.15×`). Cuts exact BF16 `chunked_1825` from `283.78 -> 160.11 ms` (**1.77×**) and reduces chunking tax from `+75.5%` to `+7.6%`. |
| **M34.2 Fused QK-Norm + RoPE + Paged KV Write in Prefill** | 4 separate kernels + 2 temp `[T, 2048]`/`[T, 512]` allocations per attention layer | **ACCEPTED** | Zero allocations, 1 kernel launch per attention layer (shared with decode), exact BF16 & FP8 KV parity. |
| **M34.2 Fused `silu_mul_packed_bf16_to_mxfp8_vec32`** | Intermediate `[T, 8192]` BF16 write/read + separate MXFP8 quantization kernel on `mlp.down` | **ACCEPTED** | Byte-for-byte identical FP8 data and swizzled UE8M0 scales vs unfused pipeline (`M=37, 128, 289`). |
| **M34.2 Skip `lm_head` + sampling + D2H on non-emitting chunks (`forward_ragged_batch_no_logits`) + zero-copy last-row `lm_head`** | `1.13 ms`/chunk dead `lm_head` on intermediate prefill chunks; unnecessary `gather_rows` on single-sequence prefill | **ACCEPTED** | Eliminates `~3.4 ms` of dead `lm_head` + sampling + D2H on 4-chunk 1825-token prefill; zero pool allocations on no-logits chunks. |
| **M34.2 Batched per-slot block-table H2D uploads (`cache.rs`)** | 1 tiny 4-byte H2D copy per allocated KV page (128 calls for 2048 tok) | **ACCEPTED** | Collapses to 1 H2D range upload per dirty slot per step. |
| **M34.2 Custom token-tiled `short_conv_segmented` rewrite** | Measured 10-layer `short_conv_segmented` is `0.331 ms` at `M=512` (`0.8%` BF16, `1.8%` MXFP8-All) and `1.338 ms` at `M=2048` (`0.8%` / `1.6%`) | **REJECTED (not a bottleneck)** | Amdahl ceiling `<1%`–`1.8%`; complexity not justified. |
| **M34.3 Prefill CUDA Graph capture** | M31 measured `other_gpu_ms` = `0.24–0.36 ms` (`<0.6%` at `M=512`, `<0.15%` at `M=2048`) | **REJECTED (not justified)** | Padding waste exceeds `<0.3 ms` launch overhead ceiling. |

## 2. Paired Performance Comparison (M31 Baseline vs M34)

All latencies in milliseconds (CUDA event median; lower is better). Opt-in precision modes (`fp8-frontier`, `mxfp8-mlp`, `mxfp8-all`) require explicit `--prefill-precision` / `LFM25_PREFILL_PRECISION`; default remains exact **BF16**.

| Workload | M31 BF16 (ms) | M34 BF16 (ms) | M34 BF16 vs M31 | M34 `fp8-frontier` (+0 MiB) | M34 `mxfp8-mlp` (+792 MiB) | M34 `mxfp8-all` (+1,019 MiB) | M34 `mxfp8-all` vs M31 | BF16 Pool Misses (M31→M34) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cold_contiguous_32` | 8.79 | 8.67 | 1.01× | 8.60 | 7.18 | 6.74 | **1.30×** | 0 → 0 |
| `cold_contiguous_128` | 13.36 | 12.81 | 1.04× | 12.12 | 8.33 | 7.45 | **1.79×** | 0 → 0 |
| `cold_contiguous_256` | 20.62 | 19.68 | 1.05× | 17.30 | 12.55 | 10.37 | **1.99×** | 0 → 0 |
| `cold_contiguous_512` | 41.79 | 39.76 | 1.05× | 33.27 | 22.34 | 18.08 | **2.31×** | 0 → 0 |
| `cold_contiguous_1024` | 86.72 | 80.52 | 1.08× | 69.75 | 47.00 | 37.38 | **2.32×** | 0 → 0 |
| `cold_contiguous_1825` | 161.74 | 148.81 | 1.09× | 128.40 | 90.15 | 76.39 | **2.12×** | 48 → **0** |
| `cold_contiguous_2048` | 176.75 | 160.25 | 1.10× | 139.68 | 99.94 | 83.74 | **2.11×** | 48 → **0** |
| `cold_contiguous_4096` | 412.44 | 351.47 | 1.17× | 317.22 | 235.50 | 205.53 | **2.01×** | 60 → **0** |
| `prefix_ext_c512_q512` | 69.79 | **42.34** | **1.65×** | 35.92 (1.94×) | 24.60 (2.84×) | 20.60 | **3.39×** | — → 0 |
| `prefix_ext_c1024_q512` | 90.29 | **45.73** | **1.97×** | 38.78 (2.33×) | 27.74 (3.25×) | 23.39 | **3.86×** | — → 0 |
| `prefix_ext_c1536_q289` | 67.14 | **36.31** | **1.85×** | 28.97 (2.32×) | 20.53 (3.27×) | 17.88 | **3.76×** | — → 0 |
| `chunked_1825` (vs M31 4-step) | 272.85 | **160.11** | **1.70×** | 134.99 (2.02×) | 93.13 (2.93×) | 78.62 | **3.47×** | — → 0 |
| `chunked_1825` (vs M31 pow2 6-step) | 283.78 | **160.11** | **1.77×** | 134.99 (2.10×) | 93.13 (3.05×) | 78.62 | **3.61×** | — → 0 |
| `mixed_1x512_8d` | 55.37 | **45.41** | **1.22×** | 37.60 (1.47×) | 25.67 (2.16×) | 21.06 | **2.63×** | — → 0 |

## 3. Correctness & Sanitizer Verification

- **Architecture boundaries & Clippy:** `check_architecture_boundaries.py` PASS; pure-CPU & CUDA Clippy (`-D warnings`) PASS.
- **Kernel parity:** `m34_paged_hybrid_flash_attention_matches_scalar_reference_bf16_and_fp8_kv` PASS (8 shapes × PS16/PS32 × BF16/FP8 KV); `m34_fused_swiglu_mxfp8_matches_unfused_byte_for_byte` PASS (`M=37, 128, 289`).
- **Full-model chunked prefill & pool invariants:** `m34_full_model_chunked_prefill_no_logits_and_zero_pool_misses` PASS (exact argmax & post-prefill decode parity, 0 BF16/FP8 pool allocations on no-logits chunks).
- **Compute Sanitizer:**
  - `compute-sanitizer --tool memcheck`: **0 errors**.
  - `compute-sanitizer --tool racecheck`: **0 hazards (0 errors, 0 warnings)**.
