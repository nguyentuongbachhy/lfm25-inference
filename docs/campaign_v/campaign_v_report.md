# Autonomous Engineering Campaign V — Prefill-Centric Adaptive Inference Final Report

**Repository:** `lfm25-inference` (`LFM2.5-1.2B-Instruct`, Rust + CUDA from scratch)  
**Research Branch:** `research/adaptive-prefill-execution` (`main` untouched at `bdb976ae30b83c3e9019bdc99bf0032263b1d646`)  
**Frozen M30 Baseline Binary SHA-256:** `256f6c7ddc1ce9bf8f50d1d52ffe8a0e6f0e6ae1c32d01be0c62658427ba80ca`  
**Frozen Final Campaign V Binary SHA-256:** `a0fa9b896c89d09648d679fb2bcce278f0059f81dc77519f2cf67abd94d05130`  
**Hardware / Toolchain:** NVIDIA GeForce RTX 5060 Laptop GPU (SM120, 8,151 MiB VRAM), CUDA `12.8.93`, `libcublasLt.so.12.8.5.5`, Driver `610.62`, `rustc 1.97.1`  
**Model Identities (SHA-256):** `model.safetensors` `1ba63d9a…`, `config.json` `15d6157f…`, `tokenizer.json` `df1d8d5e…`

---

## 1. Executive Summary

Campaign V systematically characterized post-M30 prefill bottlenecks (M31), separated execution phases and precision domains while consolidating the model/engine architecture (M32), evaluated Tensorwide FP8 and native Blackwell SM120 MXFP8 Block-32 prefill precision (M33), built a bounded persistent `PrefillWorkspace` with unified Tensor Core Paged Hybrid FlashAttention and fused kernels (M34), introduced an interpretable SM120 wave-aware prefill cost model with adaptive non-power-of-two scheduling and isolated online EWMA calibration (M35), and verified sustainable HTTP serving goodput (M36) and full integrated acceptance including an independent technical audit (M37).

**Headline Results (Single Frozen Final Binary `a0fa9b89` vs Frozen M30 Baseline `256f6c7d`, 400 ms TTFT / 50 ms TPOT SLOs):**

| Metric / Workload | M30 Baseline | Campaign V Default (Exact BF16) | Campaign V Opt-in `fp8-frontier` (+0 MiB) | Campaign V Opt-in `mxfp8-mlp` (+792 MiB) | Campaign V Opt-in `mxfp8-all` (+1,019 MiB) |
|---|---:|---:|---:|---:|---:|
| Cold 1825-tok TTFT (mean / p95) | 243.4 / 249.5 ms | **141.1 / 141.6 ms (1.73×)** | **120.3 / 121.3 ms (2.02×)** | **85.7 / 86.2 ms (2.84×)** | **75.5 / 76.8 ms (3.22×)** |
| Cold 128-tok TTFT (mean / p95) | 40.8 / 47.4 ms | **22.5 / 22.6 ms (1.81×)** | **20.4 / 20.7 ms (2.00×)** | **16.7 / 17.0 ms (2.44×)** | **17.1 / 22.1 ms (2.39×)** |
| `long1825_cold_burst_c4` SLO Goodput | 0.40 req/s (8.3% off / 16.7% adm) | **3.98 req/s (9.95×; 50.0% / 100%)** | **5.24 req/s (13.1×; 75.0% / 100%)** | **7.21 req/s (18.0×; 100% / 100%)** | **7.87 req/s (19.7×; 100% / 100%)** |
| `long1825_cold_burst_c8` SLO Goodput | 0.60 req/s (6.2% off / 25.0% adm) | **3.91 req/s (6.5×; 25.0% / 100%)** | **5.25 req/s (8.8×; 37.5% / 100%)** | **7.18 req/s (12.0×; 50.0% / 100%)** | **8.24 req/s (13.7×; 56.2% / 100%)** |
| `mixed_2long_14short_cold` SLO Goodput | 5.04 req/s (29.2% / 66.7%) | **14.85 req/s (2.95×; 50.0% / 100%)** | **17.20 req/s (3.41×; 56.2% / 100%)** | **31.35 req/s (6.22×; 91.7% / 100%)** | **35.00 req/s (6.94×; 100% / 100%)** |
| `short_cold_burst_c16` SLO Goodput | 19.60 req/s (62.5% / 100%) | **26.69 req/s (+36%; 87.5% / 100%)** | **32.17 req/s (1.64×; 100% / 100%)** | **35.14 req/s (1.79×; 100% / 100%)** | **36.59 req/s (1.87×; 100% / 100%)** |
| `active_decode_8_plus_2_cold_1024` TTFT p95 | 387.9 ms (13.39 req/s) | **180.5 ms (-53%; 16.60 req/s)** | **150.0 ms (-61%; 17.53 req/s)** | **102.8 ms (-73%; 19.24 req/s)** | **91.3 ms (-76%; 19.82 req/s)** |
| Admitted SLO Attainment (across all 10 scenarios) | 16.7%–100% (3 scenarios violated) | **100.0% on all 10/10 scenarios** | **100.0% on all 10/10 scenarios** | **100.0% on all 10/10 scenarios** | **100.0% on all 10/10 scenarios** |
| Batched Decode Regression (`C=8`, cold 64 tok) | 1,135.9 ± 40.1 tok/s (5.46 ms TPOT) | **1,135.5 ± 22.8 tok/s (5.51 ms TPOT)** | Preserved (decode bank untouched) | Preserved (decode bank untouched) | Preserved (decode bank untouched) |
| Prefill `BufferPool` Misses (`32..4096` tok) | 48–60 misses/step (1–9.1 GiB dropped) | **0 misses / 0 dropped** | **0 misses / 0 dropped** | **0 misses / 0 dropped** | **0 misses / 0 dropped** |
| Prefill Cost Model MAE (vs M30 68.29 ms) | 68.29 ms (62.79% MAPE) | **1.54 ms (44.3× lower; 5.45% MAPE)** | **1.06 ms (3.35% MAPE)** | **0.60 ms (3.55% MAPE)** | **0.67 ms (4.72% MAPE)** |

---

## 2. Post-M30 Prefill Bottleneck Analysis (M31)

Detailed evidence: [`m31_prefill_bottleneck_register.md`](m31_prefill_bottleneck_register.md), [`m31_baseline_measurements.json`](m31_baseline_measurements.json), [`m31_http_goodput_baseline.json`](m31_http_goodput_baseline.json).

1. **BF16 Linear GEMMs (72%–85% of contiguous prefill):** BF16 Tensor Cores plateaued at `30–34.8 TFLOP/s` on RTX 5060 Laptop SM120 (`mlp_gate_up` + `mlp_down` = 56–60% of contiguous prefill).
2. **Scalar `hybrid_ragged_scalar` Attention Fallback (55.3% of chunked prefill):** Because `is_segmented_prefill` required `all_start_at_zero`, every chunked prefill continuation (`c1024+q512`: `attn_core = 50.25 ms / 90.88 ms`), prefix extension, and mixed batch bypassed Tensor Cores, imposing a `+75.5%` chunking tax (`1825` tok: `283.8 ms` chunked vs `161.7 ms` contiguous).
3. **Cost Model & Scheduler Blindness:** `HardwareCostModel::predict_prefill_ms` used uninterpolated dominating-point jumps ignoring prefix `c`, chunking, and precision (`predict(1825) = 166.7 ms` vs `283.8 ms` actual → over-admitted cold bursts → `8.3%` / `6.2%` SLO attainment). Forced power-of-2 chunking split `1825` into 6 steps (`512+512+512+256+32+1`), running dead `lm_head` (`1.13 ms` each) on 5 non-emitting chunks.
4. **Silent Decode-FP8 Leak:** Confirmed `decode_fp8_enabled && token_count <= maximum_fp8_batch` leaked decode FP8 into pure prefill `M=32` (`max_abs=2.0`, 65,139/65,536 bit diffs) and mixed `M=40` (`max_abs=2.1875`).
5. **`BufferPool` Thrashing:** 64M-element BF16 cap + power-of-2 rounding caused 36–108 pool misses/step (`1.0–9.1 GiB` dropped/freed) and up to `2.88 GiB` internal fragmentation at `M >= 1120`.
6. **Launch Overhead (Non-Bottleneck):** `other_gpu_ms` measured only `0.24–0.36 ms` (`<0.6%` at `M=512`, `<0.15%` at `M=2048`), ruling out prefill CUDA Graphs by Amdahl's law.

---

## 3. Execution, Precision & Architectural Consolidation (M32)

- **Explicit Classification (`src/precision.rs`):** Separated logical `ExecutionPhase` (`PurePrefill`, `PureDecode`, `MixedPrefillDecode`, `SpeculativeVerify`) from physical `KernelTopology` (`DecodeSingleTokenPerSeq`, `ContiguousPrefill`, `SegmentedColdPrefill`, `HybridRagged`). Separated `WeightPrecision`, `ActivationQuantization`, `GemmAlgorithmPolicy`, `ActiveFp8Bank`, and per-domain `DomainPrecisionConfig` inside `ExecutionPrecisionPolicy`.
- **Zero-Duplicate Weight Sharing (`src/model/lfm2/weights.rs`):** `Fp8LinearWeight::data` uses `Arc<Tensor<u8>>` so `fp8-frontier` shares decode FP8 weights at `+0.0 MiB` VRAM while enforcing domain isolation.
- **Architectural Consolidation:** Reduced `src/model/lfm2/mod.rs` (`3,671 → 1,951` LoC) by extracting `weights.rs`, `cache.rs`, `operator_dispatch.rs`, `prefill_executor.rs`, and `numerical_audit_tests.rs`; reduced `src/engine/runner.rs` (`2,569 → 615` LoC) by extracting `benchmark_orchestrator.rs` and `calibration_runner.rs`. Extended `scripts/check_architecture_boundaries.py` (`scheduler` allowed to import pure-CPU leaf `precision`).
- **Verification:** `m32_execution_and_precision_boundaries_verified_on_gpu` proves 0 bit diffs vs BF16 on `PurePrefill M=32` and 1-token prefill tails while preserving Decode FP8 across `C=1..64`.

---

## 4. Prefill Precision & SM120 MXFP8 Research (M33)

Detailed evidence: [`m33_precision_research_report.md`](m33_precision_research_report.md), [`m33_precision_study.json`](m33_precision_study.json), [`m33_mxfp8_and_selective_gate.json`](m33_mxfp8_and_selective_gate.json).

- **Native Blackwell SM120 MXFP8 Feasibility:** Verified working on consumer RTX 5060 Laptop GPU (`SM120`, CUDA `12.8.93`, `libcublasLt 12.8.5.5`, `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0` with `128×4` swizzled UE8M0 scale tiles, `K % 32 == 0`, arbitrary non-128-multiple `M`). Measured **100–113 TFLOP/s** (`2.5–3.6×` over BF16 `33–35 TFLOP/s` and `1.5–1.9×` over Tensorwide FP8 `60–67 TFLOP/s`).
- **Numerical Quality Gate (Held-Out Corpus, BF16 Decode, 2K/4K Needle, Multilingual, Prefill→Decode Transition):**
  - Default remains exact **BF16**.
  - **Accepted (Opt-In, `M >= 32`):**
    - `fp8-frontier` (`15` sites, **`+0.0 MiB`**): Cosine `0.99971`, NRMSE `0.0243`, KL `0.00212`, Top-1 `99.3%`, Top-5 `100%`, PPL `-0.10%`, AR-32 `72.7%`, 2K/4K needle PASS.
    - `mxfp8-mlp` (`32` sites, `+792 MiB`, SM120): Cosine `0.99896`, NRMSE `0.0457`, KL `0.00533`, Top-1 `95.1%`, Top-5 `100%`, PPL `-0.78%`, AR-32 `33.6%`, 2K/4K needle PASS.
    - `mxfp8-all` (`76` sites, `+1,019 MiB`, SM120): Cosine `0.99846`, NRMSE `0.0556`, KL `0.00852`, Top-1 `97.9%`, Top-5 `100%`, PPL `-0.59%`, AR-32 `33.6%`, 2K/4K needle PASS.
  - **Rejected:** Full-model Tensorwide FP8 (`static_all_linear_76`, `dynamic_all_linear_76`: failed KL `0.083–0.175`, NRMSE `0.114–0.181`); intermediate MXFP8 subsets `mxfp8_mlp_convin_42` / `mxfp8_mlp_conv_52` (strict case-sensitive 2K needle mismatch).

---

## 5. Persistent Prefill Execution & Operator Optimizations (M34)

Detailed evidence: [`m34_persistent_prefill_report.md`](m34_persistent_prefill_report.md), [`m34_persistent_prefill_measurements.json`](m34_persistent_prefill_measurements.json).

- **Bounded `PrefillWorkspace`:** Fixed `59.9 MiB` at serving `maximum_batch_tokens = 576` (explicitly budgeted in `GpuMemoryBudget::prefill_workspace_bytes`); eliminated all per-layer allocations (`0` BF16/FP8 `BufferPool` misses and `0` dropped elements across `32..4096`).
- **Unified Paged Hybrid FlashAttention (`kernels/attention.cu`):** Vectorized `uint4`, `TILE_K=32`, 24 KiB union shared memory, branchless full-causal tiles, supporting both BF16 KV and FP8 KV across `PS16` and `PS32` with `logical_page < block_table_stride` bounds guards. Achieved **6.19×–8.24×** 6-layer attention speedup (`c1024+q512`: `49.315 → 6.946 ms`, `7.10×`), cutting exact BF16 `chunked_1825` from `283.78 → 160.11 ms` (**1.77×**) and reducing the chunking tax from `+75.5%` to `+7.6%`.
- **Fused Kernels & Overhead Elimination:** Reused fused `qk_norm_rope_kv_write_arena_decode_bf16` in prefill; added fused `silu_mul_packed_bf16_to_mxfp8_vec32` (byte-for-byte identical vs unfused); added `forward_ragged_batch_no_logits` to skip `lm_head` + sampling + D2H on intermediate chunks; zero-copy last-row `lm_head`; batched per-slot block-table H2D uploads.
- **Note on `--kv-fp8` Prefill Semantics:** Under M34 Paged Hybrid FlashAttention with `--kv-fp8`, current-step K/V are quantized into the FP8 KV arena before attention and read back in FP8 (self-consistent with decode; verified by `m34_paged_hybrid_flash_attention_matches_scalar_reference_bf16_and_fp8_kv`).

---

## 6. Workload-Aware Cost Modeling & Adaptive Scheduling (M35)

Detailed evidence: [`m35_cost_model_and_scheduler_report.md`](m35_cost_model_and_scheduler_report.md), [`docs/serving/m35-adaptive-hardware-ps16.cost-model.json`](../serving/m35-adaptive-hardware-ps16.cost-model.json).

- **Interpretable Wave-Aware Cost Model:** Models fixed base, `lm_head` emission, `total_new_tokens`, SM120 128-row GEMM wave padding `pad128(Q)`, exact causal `attention_pairs = q*c + q*(q+1)/2`, segment count, decode KV load, and `min_batch_tokens = 32` BF16 fallback. Reduced BF16 MAE **44.3×** (`68.29 → 1.54 ms`) and MXFP8 MAE to `0.60–0.67 ms`.
- **Unified Mixed Execution Validated:** Outperformed phase-separated execution across all 4 precision modes (`-1.15` to `-3.82 ms` on `mixed_1x512_8d` due to single weight read), paired with 128-row wave-aligned chunking (e.g., `q=496` under 8 decodes so `Q=504 <= 512`) and `decode_ms` flooring so high-batch decode steps never lose TPOT protection.
- **Adaptive Non-Pow2 Chunking & Isolated Online EWMA:** Consumes exact `remaining` on final chunks, aligns mid-prompt splits to `page_size=16`, stamps `push_token` with `token_ready_us`, and tracks `PrefillRegime::{PurePrefill, MixedPrefillDecode}` EWMA calibration strictly isolated from the 4 `DecodeRegime`s (live serving MAE `0.97–2.43 ms` prefill/mixed; `0.25–0.41 ms` decode).

---

## 7. Sustainable Goodput & Integrated Acceptance (M36 & M37)

Canonical evidence from single frozen binary `a0fa9b89`: [`m36_goodput_bf16.json`](m36_goodput_bf16.json), [`m36_goodput_fp8_frontier.json`](m36_goodput_fp8_frontier.json), [`m36_goodput_mxfp8_mlp.json`](m36_goodput_mxfp8_mlp.json), [`m36_goodput_mxfp8_all.json`](m36_goodput_mxfp8_all.json), [`m37_resilience_soak.json`](m37_resilience_soak.json).

### Verification Matrix

| Check | Status | Result |
|---|---|---|
| `cargo fmt --all -- --check` | **PASSED** | Clean |
| `python3 scripts/check_architecture_boundaries.py` | **PASSED** | Acyclic DAG, 0 `include!()`, pure-CPU isolation intact |
| `cargo clippy --locked --no-default-features --lib --tests -- -D warnings` | **PASSED** | 0 warnings |
| `cargo test --locked --no-default-features --lib --quiet` | **PASSED** | **51/51** passed |
| `cargo clippy --locked --all-targets --all-features -- -D warnings` | **PASSED** | 0 warnings |
| `cargo test --locked --release --quiet -- --test-threads=1` | **PASSED** | **159/159** passed (31 `#[ignore]` bench/eval harnesses) |
| `compute-sanitizer --tool memcheck` (M34 Attention & SwiGLU→MXFP8) | **PASSED** | **0 errors** |
| `compute-sanitizer --tool racecheck` (M34 Attention & SwiGLU→MXFP8) | **PASSED** | **0 hazards (0 errors, 0 warnings)** |
| Paired Short & Long Decode Regression (`bench_concurrency.py` C=1,2,4,8) | **PASSED** | `C=1..8` TPOT `5.47–5.54 ms`, `C=8` `1,135.5 tok/s` vs M30 `1,135.9 tok/s` |
| `scripts/serving/test_all_endpoints.py` (OpenAI + Ollama) | **PASSED** | All endpoints verified |
| `scripts/serving/test_resilience_soak.py` (cancel, slow reader, overload, namespaces, 15 waves × C=6) | **PASSED** | **90/90 OK, 0 errors, VRAM delta +2 MiB** |
| `scripts/serving/bench_prefix_caching.py` | **PASSED** | **3.82×** cold→warm TTFT speedup (`66.78 → 17.46 ms`, `736/767` cached) |
| Independent Read-Only Technical Audit (`research` subagent) | **PASSED AFTER REMEDIATION** | Identified 4 Major + 2 Minor defects (explicit `Engine::prefill_precision`, zero-VRAM `ScaleStorage::External` + `m % 128 == 0` autotune gate + `RwLock::write()`, Paged Hybrid FlashAttention slice/stride bounds checks, `DecodeExecutor` static-scale guard, mixed `decode_ms` floor) — **all 6 remediated and re-verified on frozen binary `a0fa9b89`**. |

### Memory Stability Across Full M36 Serving Suite (10 Scenarios)

| Mode | Start VRAM (MiB) | Peak/End VRAM (MiB) | Delta (MiB) |
|---|---:|---:|---:|
| Campaign V Default (BF16) | 6,037 | 6,049 | +12 |
| Campaign V `fp8-frontier` | 6,037 | 6,047 | +10 |
| Campaign V `mxfp8-mlp` | 6,103 | 6,115 | +12 |
| Campaign V `mxfp8-all` | 6,103 | 6,117 | +14 |

*(Note: `stochastic_and_json_c4` sends `response_format={"type":"json_object"}` with `max_tokens=32` on a generic essay prompt; whenever the model generates a JSON object longer than 32 tokens, the server intentionally returns HTTP `422` per RFC-8259 structured-output contract enforcement — identical to M30 baseline and counted honestly as non-200 in `slo_attainment_offered_pct`.)*

---

## 8. Explicit Status Register (Accepted / Rejected / Deferred / Blocked / Unverified)

### Accepted
- **M32** Explicit `ExecutionPhase` / `KernelTopology` / `ExecutionPrecisionPolicy` boundaries and `lfm2/mod.rs` + `engine/runner.rs` consolidation.
- **M33** Opt-in prefill precision modes (`fp8-frontier` at `+0 MiB`, SM120 `mxfp8-mlp`, SM120 `mxfp8-all`); default remains exact BF16.
- **M34** Bounded persistent `PrefillWorkspace`, unified Tensor Core Paged Hybrid FlashAttention (BF16 & FP8 KV, `PS16`/`PS32`), fused QK/KV postprocess in prefill, fused SwiGLU→MXFP8, `forward_ragged_batch_no_logits`, zero-copy last-row `lm_head`, batched block-table H2D uploads.
- **M35** Wave-aware workload prefill cost model, unified mixed execution, non-pow2 page/wave-aligned adaptive chunking, workload-aware TTFT admission, isolated `PrefillRegime` online EWMA calibration.

### Rejected (with Conclusive Evidence)
- Full-model Tensorwide FP8 prefill (`static_all_linear_76`, `dynamic_all_linear_76`) — failed numerical quality gates (KL `0.083–0.175`, NRMSE `0.114–0.181`).
- Intermediate MXFP8 subsets (`mxfp8_mlp_convin_42`, `mxfp8_mlp_conv_52`) — failed strict case-sensitive 2K needle match.
- Token-tiled `short_conv_segmented` kernel rewrite — measured `0.331 ms` at `M=512` (`0.8%` BF16 / `1.8%` MXFP8-All); not a bottleneck.
- Prefill CUDA Graph capture — measured launch overhead `0.24–0.36 ms` (`<0.6%` at `M=512`); padding cost exceeds Amdahl ceiling.
- Phase-separated prefill/decode execution — slower than unified M34 Paged Hybrid FlashAttention by `1.15–3.82 ms` on `mixed_1x512_8d` due to duplicate weight reads.

### Deferred
- **Default promotion of MXFP8 prefill:** Kept strictly opt-in (`--prefill-precision mxfp8-mlp|mxfp8-all`) pending broader domain validation because greedy 32-token autoregressive agreement is `33.6%` (vs `72.7%` for `fp8-frontier`) despite strong logit cosine (`0.9985–0.9990`), KL (`0.0053–0.0085`), PPL (`-0.59%` to `-0.78%`), and 2K/4K needle recall.
- **Expanded interactive admission envelope (`> 2048` tokens):** Default envelope unchanged per campaign scope; longer prompts (`4096–8192`) were evaluated only in dedicated engine benchmarks.

### Blocked
- **Nsight Compute / CUPTI hardware performance counters:** Blocked by WSL2 GPU counter virtualization; mitigated via CUDA events, controlled microbenchmarks, roofline modeling, and Compute Sanitizer (`memcheck`/`racecheck`).

### Unverified
- **Non-SM120 GPUs (Ada SM89 / Hopper SM90 / datacenter Blackwell SM100):** Untested; MXFP8 Block-32 is explicitly gated on `compute_capability >= 12.0`.
- **Multi-hour endurance soak (> 15 waves):** Only bounded 15-wave C=6 soak (90 requests, `+2 MiB` VRAM delta) was executed.
- **Merge to `main`:** Explicitly withheld pending owner authorization.
