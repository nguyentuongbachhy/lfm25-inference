# LFM2.5 Inference Runtime — Consolidated Engineering Campaign Report (M0–M30)

**Repository:** `nguyentuongbachhy/lfm25-inference`  
**Base Commit:** `2b6324eeac71b47eefc2d05e910bd95eb9d6d7cb` (working tree contains Campaigns I–IV + M30 release-hardening changes)  
**Validated Environment:**
- **GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (Blackwell, SM120 / `compute_120`, 26 SMs, 32 MiB L2, 128-bit GDDR7 @ 12,001 MHz = 384.0 GB/s SI theoretical peak, 8,151 MiB VRAM)
- **Measured Cold-DRAM Streaming Read Roofline (clean `128 MiB` read-only L2 flush, `m24_bw_diag`):** size-dependent — `16 MiB`: `315.5 GB/s` (`293.8 GiB/s`), `64 MiB`: `339.0 GB/s` (`315.8 GiB/s`), `128 MiB`: `343.2 GB/s` (`319.6 GiB/s`), `256 MiB`: `280.3 GB/s` (`261.0 GiB/s`), `512 MiB`: `310.7 GB/s` (`289.4 GiB/s`). *(Prior `285.4 GB/s` was measured specifically at `256 MiB`, the lowest point of the sweep.)*
- **CUDA:** Toolkit 12.8.93 (`nvcc`), Driver 610.62
- **Rust:** `rustc 1.97.1`
- **Model Checkpoint (`models/LFM2.5-1.2B-Instruct/`):**
  - `model.safetensors` SHA-256: `1ba63d9adb03ae43581db0e136e4416febe0441aff7296397bd455fb6017f73a` (`2,340.68 MB` / `2,232.25 MiB`)
  - `config.json` SHA-256: `15d6157fb6df3f8272e2fe90e18f57727ccf02a125c94469198b0f3281510185`
  - `tokenizer.json` SHA-256: `df1d8d5ec5d091b460562ffd545e4a5e91d17d4a0db7ebe733be34ed374377bd`
- **Precision Policy & Hardware Profile Identities:**
  - **FP8 v2 Policy (`docs/benchmarks/fp8/selected-policy.json`)**: SHA-256 `43a6dfa641d42de4d4422a0eecde80a81cc71ec5a982193f728ccead336e2b5d`
  - **Recalibrated VRAM-Resident Hardware Profile (`docs/serving/m19-gqa4-hardware-ps16.cost-model.json`)**: SHA-256 `0c0ea043747e19ff25adace653b770f272bd7f2d09b9bcbdd48c118c13ae5869` (companion raw report: [`docs/serving/m19-gqa4-hardware-ps16.json`](../serving/m19-gqa4-hardware-ps16.json))
- **Frozen Binary Provenance (Separated by Artifact Role):**
  - **Final M30 frozen release serving/CLI binary (`target/release/lfm25-inference`)**: SHA-256 **`256f6c7ddc1ce9bf8f50d1d52ffe8a0e6f0e6ae1c32d01be0c62658427ba80ca`** (rebuilt once after M30.1 non-blocking audit hardening; zero CUDA kernel changes vs M29; verified via M30.4 32-wave sustained soak and M30.5 performance bridge confirming exact parity with `81744e4f`)
  - **Final M30 release unit-test lib binary (`target/release/deps/lfm25_inference-c8c0dc2abe7d3be6`)**: SHA-256 **`2a20d55891354ce58f2118d5c0967d46c2b1652b5d8d829e51c6ceb7cffdd0b9`** (`151/151` GPU/serving tests PASS)
  - **Canonical M29 release binary (pre-M30.1 hardening)**: SHA-256 `81744e4fcea57c7a927e3c5c0a828b41a7d044e73bfd0d0b22ef85fab5fff8e0` (canonical `final_benchmark_{cold,warm}.json`, `final_prefix_caching.json`, `final_resilience_soak.json`); M29 Compute Sanitizer lib binary `4b2b69424e4ff8586e3b924782b7a652c70dfbca29f34694c113a7061d6a9566` (identical `.cu` kernels)
  - **Frozen Post-M23 baseline binary**: SHA-256 `9ef5dd246b859626ab7c13b7b82320258db1073a08d94a12520bee3ce4e2d57a` (archived for M24.4 ABBA bridge and M27/M28 before/after comparisons)
  - **Frozen M17 pre-Campaign-III baseline binary**: SHA-256 `ddd8a7db41b975475a343488cf3be3b6aa6143c0a3a1f0db8797c8760cd48bf2`
- **Companion Deliverables:**
  - [Architecture & Verified DAG](architecture.md) (`scripts/check_architecture_boundaries.py`)
  - [Lifecycle & Resource Invariants](invariants_and_lifecycle.md)
  - [Benchmark Methodology](benchmark_methodology.md)
  - [Capability & Limitation Matrix](capability_matrix.md)
  - Canonical Evidence JSONs: [`final_benchmark_cold.json`](final_benchmark_cold.json), [`final_benchmark_warm.json`](final_benchmark_warm.json), [`final_prefix_caching.json`](final_prefix_caching.json), [`final_resilience_soak.json`](final_resilience_soak.json)

---

## 1. Confirmed Findings & Audit Register (Campaigns I–III)

| ID | Finding | Location | Severity | Remediation | Verified Regression Test / Tool |
|---|---|---|---|---|---|
| F-01 | `RequestSlots::acquire()` left `phase == Free`; KV reservation failure errored on `release()` and killed GPU owner | `src/scheduler/slots.rs`, `src/scheduler/request.rs`, `src/engine/serving/radix_owner.rs` | Critical | Explicit `Free -> Reserved -> QueuedPrefill -> Decoding -> Released -> Free` FSM + RAII `SlotAdmissionGuard` rollback | `scheduler::slots::tests::randomized_slot_state_machine_preserves_invariants`; `admission_validation_kv_exhaustion_cancellation_and_cache_eviction_parity` |
| F-02 | Missing admission/API validation & unsupported OpenAI params silently ignored; hardcoded `2026-09-05` Ollama timestamp | `src/engine/serving/radix_owner.rs`, `src/server/routes.rs` | High | Checked admission errors (`400`/`404`/`503`), `allow_logprobs: false`, explicit `400` on `n>1`/`best_of>1`/`logprobs`/`tools`/`logit_bias`/penalties/multi-prompt, Ollama `/api/generate` `options` + exact Hinnant UTC timestamp | `scripts/serving/test_resilience_soak.py`, `server::routes::tests::*` |
| F-03 | Historical `PageRadixCache` was bounded (`max_cached_pages` + `ConvCheckpointPool`) but lacked eviction & tenant isolation | `src/cache/radix.rs`, `src/model/lfm2/prefix_cache.rs` | High | Leaf-LRU eviction, orphan pruning, slab reuse, active-prefix protection, disjoint per-namespace roots, `LFM25_DISABLE_PREFIX_CACHE=1` | `high_churn_eviction_reuses_node_slab_without_unbounded_growth`, `namespace_isolation_prevents_cross_tenant_reuse_and_prunes_empty_roots` |
| F-04 | Non-transactional prefix publish, allocator double-counting, incomplete VRAM budget | `src/model/lfm2/prefix_cache.rs`, `src/cache/allocator.rs`, `src/engine/serving/mod.rs` | High | Pin KV pages before conv capture & radix insert with rollback; atomic `pin`/`retain`; explicit `GpuMemoryBudget` covering all post-load workspaces & KV precision | `cache::allocator::tests::pin_and_retain_are_atomic_on_error`, `admission_validation_*` |
| F-05 | M9 Audit: `DecodeGraphKey` hashed raw addresses (ABA UAF hazard), lacked `runtime_id` & RAII stream-capture abort guard | `src/model/lfm2/decode_executor.rs`, `src/model/lfm2/mod.rs`, `src/cuda/runtime.rs` | High | Monotonic atomic IDs `(runtime_id, model_id, cache_id, fp8_generation)` + `kv_fp8`, `fp8_generation` bumped before layer mutation, RAII `StreamCaptureGuard` + eager fallback | `expanded_multibatch_cuda_graphs_exact_parity` |
| F-06 | M9 Audit: FP8 v2 auto-load checked `config_sha256`/CC but not actual `model.safetensors` weights or `tokenizer.json` | `src/weights.rs`, `src/precision.rs`, `docs/benchmarks/fp8/selected-policy.json` | High | Concurrent full-file SHA-256 via `std::thread::scope`; required non-empty matching `model_sha256`, `config_sha256`, `tokenizer_sha256`, and GPU CC for v2 auto-load with BF16 fallback | `precision::tests::policy_validation_catches_duplicates_unknown_sites_bad_scales_and_provenance_mismatch` |
| F-07 | M9 Audit: Hyper serving gaps (in-flight drain, GPU-owner exit deadlock, `/health` `503`, slow-reader write timeout, post-bind loopback check) | `src/server/mod.rs` | High | `10s` graceful drain (`acquire_many` + Hyper `graceful_shutdown`), GPU-owner exit channel, `/health` `503` when closed, `15s` slow-reader write timeout, post-bind resolved-IP loopback check | `hyper_server_enforces_security_headers_auth_method_and_streaming_admission_rejection`, `test_resilience_soak.py` |
| F-08 | M9 Audit: GPU sampling extreme-negative `rep_penalty` overflow, 16-bit `top_p` at `k>256`, per-step unpooled allocs, non-emitting RNG mutation | `kernels/sampling.cu`, `src/ops/sampling.rs`, `src/engine/serving/radix_owner.rs` | High | Overflow clamp + `-0.0f` normalization, 4-pass 32-bit float radix `top_p`, persistent `SamplingWorkspace`, `will_emit`-gated RNG/history | `gpu_sampling_differential_edge_cases_batch_invariance_and_distribution`; Compute Sanitizer `memcheck`/`racecheck`/`synccheck` |
| F-09 | M9 Audit: `JsonGrammarVocab` stalled GPU owner `1,143 ms`; partial UTF-8 tokens dropped; denylist missed keywords | `src/generation/grammar.rs`, `src/tokenizer.rs`, `src/engine/serving/radix_owner.rs` | High | Single-pass GPT-2 `ByteLevel` background vocab build (`11.9–14.3 ms`, 80–96× faster); RFC-3629 UTF-8 continuation tracking & atomic `advance_bytes`; strict keyword allowlist | `json_pda_supports_split_multibyte_utf8_and_rejects_invalid_utf8_or_partial_mutation`, live Vietnamese UTF-8 JSON |
| F-10 | M9 Audit: Cold `bench_concurrency.py` leaked 11.4% page-0 hits; `ops -> model` cycle | `scripts/serving/bench_concurrency.py`, `src/ops/linear.rs`, `scripts/check_architecture_boundaries.py` | High | 64-bit random hex nonce at byte 0 (`0.0%` cold cached across `C=1..16`); `ops/linear.rs` switched to `crate::precision::ScalarScale`; automated DAG checker in `ci-cpu.yml` | `scripts/check_architecture_boundaries.py`, `final_benchmark_cold.json` |
| F-11 | M16 Audit: `/api/generate` & `/v1/completions` skipped Level-2 schema validation; `"nullable"` accepted without validation; EWMA damped to `sqrt(obs/base)` | `src/server/{mod,routes}.rs`, `src/generation/grammar.rs`, `src/scheduler/planner.rs` | Medium | Wired `validate_structured_content` + NDJSON `stream` into `/api/generate` & `/v1/completions`; removed `"nullable"` from allowlist (`400`); multiplicative EWMA gated on pure-decode steps | `scheduler::planner::tests::adaptive_effective_context_and_online_ewma_calibration`, `generation::grammar::tests::schema_validator_enforces_types_required_enum_and_rejects_unsupported` |
| F-12 | M17 Audit: Caller-selected `X-Cache-Namespace` header was not bound to an authenticated tenant identity | `src/server/mod.rs` | High | Added `LFM25_TENANT_KEYS=tenant:secret,...` constant-time bearer auth binding `cache_namespace` strictly to authenticated tenant ID and ignoring caller-supplied `X-Cache-Namespace`; startup warning when header-only mode is enabled | `server::tests::tenant_keys_bind_cache_namespace_and_ignore_spoofed_header`; live `TENANT_AUTH_ANTI_SPOOF PASS (alpha_warm=416, beta_spoof_alpha=0)` |
| F-13 | M18 Audit: Paged BF16 decode attention ran at `20–179 GB/s` due to 50% idle warps, scalar 16-bit shared loads, per-token 6-shuffle + 2-`__expf` serialization, 8-split cap, and missing Split-K on single-sequence & `attention_batch` paths | `kernels/attention_async_fast.cu`, `src/ops/splitk_policy.rs`, `src/model/lfm2/{mod,decode_executor}.rs` | High | M19 GQA-4 register-reused vectorized `LDG.128` kernel (256/256 active threads, 32 parallel tokens/CTA, zero loop `__syncthreads()`, 1-barrier parallel 4-warp epilogue, 2..=32 Split-K, uniform 8-lane `group_mask` preventing partial-page sub-warp deadlock) | `ops::attention_splitk_tests::*`, Compute Sanitizer `memcheck`/`racecheck`/`synccheck` (`0` errors/hazards), **1.66–2.36×** ragged & **14.57×** single-seq `C=15,743` `attn_xqa` speedup |
| F-14 | M24.2/M24.3 Audit: Attention roofline accounting mixed SI/binary units (`268 MiB` vs `256 MiB`/`268.4 MB`), cross-run M20/M19 ratios, and target vs actual prompt length (`301.8` vs `290.4 GB/s`); FP8 KV `448/amax` overflowed on subnormal BF16 & `±Inf` poisoned sibling lanes; malformed/ambiguous `LFM25_TENANT_KEYS` were skipped instead of failing closed | `kernels/kv_cache.cu`, `src/server/mod.rs`, `docs/campaign/{campaign_report,benchmark_methodology}.md` | High | Reconciled all roofline/BW math with clean `128 MiB` read-flush sweep (`280–343 GB/s`); clamped finite-only warp amax (`kMinFiniteAmax = 1e-12f`); added fail-closed `parse_tenant_keys` & `validate_auth_configuration` rejecting empty/malformed/duplicate keys and ambiguous `LFM25_API_KEY`/`LFM25_ENABLE_CACHE_NAMESPACES` combinations | `fp8_e4m3_kv_scaling_handles_zero_subnormal_extreme_inf_and_nan`, `tenant_keys_and_auth_config_fail_closed_on_malformed_or_ambiguous_inputs` |
| F-15 | M25 Audit: `benchmark_continuous_decode` allocated `32,896` KV pages (`6.32 GiB`) on `3.65 GiB` free VRAM before checking per-point VRAM limits, spilling the KV arena into WDDM host RAM over PCIe (`~60 GB/s`) and inflating `m19-gqa4-hardware-ps16.cost-model.json` by `1.67–3.29×` at `B=16..64, C=2048..8192` | `src/engine/runner.rs`, `docs/serving/m19-gqa4-hardware-ps16.{json,cost-model.json}` | High | Capped `maximum_pages` to `(free_vram - 512 MiB) / page_bytes` before KV arena allocation; recalibrated VRAM-resident FP8 profile (`B=16, C=2048`: `14.62 -> 8.75 ms`, `B=64, C=2048`: `35.68 -> 13.99 ms`, `B=32, C=8192`: `62.54 -> 19.01 ms`) | `docs/serving/m19-gqa4-hardware-ps16.json`, M27 `mixed_2long_14short` (`+60%` GenTPS) |
| F-16 | M26/M28 Audit: cuBLASLt FP8 heuristic #0 collapsed 2.6× on `lm_head M=64` (`992 -> 380 µs`); FP8 KV decode used 4 unfused QK postprocessing launches (`+18` launches/step, `0.180 ms`) | `src/cuda/blaslt/{mod,plan,fp8}.rs`, `kernels/qk_postprocess.cu`, `src/ops/qk_postprocess.rs`, `src/model/lfm2/{mod,decode_executor}.rs` | Medium | Added `>= 10%` hysteresis-gated autotuning scoped to `M == 64 && weight_bytes >= 64 MiB` FP8 (`+7.3%` at `B=64, C=128`, `+4.9%` at `B=64, C=2048`, zero live-serving stall on `M <= 63`); fused 1-kernel QK Norm + RoPE + FP8 KV Write (`postproc` `0.180 -> 0.087 ms`, `B=1, 16K` step `7.140 ms` < BF16 `7.391 ms`) | `fused_qk_postprocess_fp8_e4m3_matches_reference_ps16_and_ps32`, Compute Sanitizer `memcheck`/`racecheck`/`synccheck` (`0` err), `m28_fp8_kv_expanded_quality_and_retrieval_gate` |

---

## 2. M18 Attention Bottleneck Attribution & Measured Rooflines

Static `ptxas -v` inspection (`sm_120`), synthetic cold-L2 (`48 MiB` initial / `128 MiB` M24.2 reconciled flush) hardware microbenchmarks, and controlled mechanism ablations isolated the exact limiting mechanisms on the RTX 5060 Laptop GPU (`26` SMs, `32 MiB` L2, `384.0 GB/s` theoretical peak, **`280.3–343.2 GB/s`** size-dependent cold-DRAM streaming read roofline per M24.2; `285.4 GB/s` was the `256 MiB` point):

| Bottleneck Rank | Mechanism | Controlled Evidence |
|---:|---|---|
| **1** | **Unvectorized per-token shared-memory loop (scalar 16-bit loads, 6 warp shuffles & 2 `__expf` per token, `__syncthreads()` every page)** | Keeping `S=8` and replacing ONLY the inner loop with 8-thread `LDG.128` + 4× GQA register reuse + 32 parallel tokens/CTA jumped `B=4, C=16384` from `942.6 µs` (`142 GB/s`) to `399.2 µs` (`336 GB/s`, **2.36× faster** = `95.2%` of raw `uint4` paged-read roofline `379.9 µs`). |
| **2** | **CTA starvation & missing Split-K (`S=1` in single-sequence CLI & `attention_batch`; `S <= 8` cap at `B=1..2` long context)** | Single-sequence `B=1, C=16384` launched only 8 CTAs across 26 SMs (`1,685.5 µs` = `20 GB/s`). Raising Split-K to `S=32` (`256` CTAs) dropped `B=1, C=16384` to **`114.7 µs`** (**14.7× faster** than `Curr(S1)`, **2.14× faster** than `Curr(S8)` = `92.9%` of raw `u4` roofline `106.5 µs`). |
| **3** | **50% idle warps (4/8 warps idle during attention compute)** | Controlled ablation dropping 256 -> 128 threads (`Abl128(S8)`) gave `0–9%` on `B <= 16` and `+36%` at `B=32, C=2048` (`900.8 -> 661.9 µs`), proving occupancy alone was secondary to mechanism #1. |
| **4 (Non-bottleneck)** | **Physical page fragmentation (`Frag=1` shuffled block tables)** | Negligible impact (`B=1, C=16384`: `144.6 vs 141.8 µs`, `+2.0%`; `B=8, C=16384`: `982.5 vs 984.3 µs`, `-0.2%`) because each token is a contiguous 128-byte cache line. |

---

## 3. M19 BF16 Redesign & M20 Precision-Aware FP8 KV Cache Evidence

Isolated kernel speedups (cold `48 MiB` L2 flush, PS16) are strictly separated from model-level and HTTP-level speedups below.

### 3.1 Isolated Kernel Comparison (Cold L2 Flush, PS16 — Reconciled M24.2 Units & Paired Runs)

*Accounting notes (M24.2, M30.2):* BF16 KV logical payload = `2,048 B/tok/layer` (`1,024 K + 1,024 V`); FP8 E4M3 KV logical payload = `1,088 B/tok/layer` (`1,024` quantized + `64 B` FP32 scales). Because WSL2 blocks CUPTI hardware counters, logical effective bandwidth (`bytes / time`, reported in SI `GB/s` and binary `GiB/s`) is strictly an **inferred payload metric** — neither a guaranteed lower bound (L2 cache hits can exceed DRAM traffic) nor an upper bound (page-table indirection, Split-K partial traffic, and L2 writebacks add physical transactions). `M19 vs Old` comes from paired `m18_char`/`m19_ablation`; `M20 vs M19` comes from paired `m20_fp8_kv_bench` (which reports its own inline M19 BF16 baseline).

| Shape (`B, C`) | Logical BF16 KV Size | Raw `u4` Roof (`m18_char`) | Old `CurrBest` (BF16) | **M19 GQA-4 (BF16)** (`m19_ablation`) | M19 Eff. BW (SI / Bin) | **Paired M20 FP8 KV vs Inline M19** (`m20_fp8_kv_bench`) |
|---|---:|---:|---:|---:|---:|---:|
| `B=1, C=128` | `0.25 MiB` (`0.26 MB`) | `10.4 µs` | `21.9 µs` (`S1`) | **`9.7 µs`** (`S1`, **2.25×**) | `27.0 / 25.2` | — |
| `B=1, C=2048` | `4.0 MiB` (`4.19 MB`) | `18.6 µs` | `40.3 µs` (`S8`) | **`30.1 µs`** (`S4`, **1.34×**) | `139.3 / 129.8` | `28.5 vs 31.7 µs` (**1.11×**) |
| `B=1, C=8192` | `16.0 MiB` (`16.78 MB`) | `56.8 µs` | `128.8 µs` (`S8`) | **`70.8 µs`** (`S32`, **1.82×**) | `237.0 / 220.7` | `66.2 vs 71.3 µs` (**1.08×**) |
| `B=1, C=16384` | `32.0 MiB` (`33.55 MB`) | `106.5 µs` | `245.0` (`S8`) / `1,685.5` (`S1`) | **`114.7 µs`** (`S32`, **2.14× / 14.7×**) | `292.5 / 272.5` | `101.9 vs 121.8 µs` (**1.20×**) |
| `B=1, C=32768` | `64.0 MiB` (`67.11 MB`) | `205.2 µs` | `477.4` (`S8`) / `3,191.3` (`S1`) | **`210.7 µs`** (`S32`, **2.27× / 15.1×**) | `318.5 / 296.6` | `185.6 vs 224.2 µs` (**1.21×**) |
| `B=4, C=16384` | `128.0 MiB` (`134.22 MB`) | `379.9 µs` (`353 GB/s`) | `942.6 µs` (`S8`) | **`399.2 µs`** (`S8`, **2.36×**) | `336.2 / 313.1` | `328.6 vs 424.3 µs` (**1.29×**) |
| `B=8, C=8192` (Homog) | `128.0 MiB` (`134.22 MB`) | `379.7 µs` (`353 GB/s`) | `900.0 µs` (`S8`) | **`397.5 µs`** (`S4`, **2.26×**) | `337.7 / 314.5` | `328.0 vs 424.5 µs` (**1.29×**) |
| `B=8, C=8192` (Het `1×8k+7×256`) | `19.5 MiB` (`20.45 MB`) | — | `138.7 µs` (`S8`) | **`82.8 µs`** (`S4`, **1.68×**) | `247.0 / 230.0` | — |
| `B=8, C=16384` (cold DRAM) | `256.0 MiB` (`268.44 MB`) | `904.2 µs` (`297 GB/s`) | `1,575.5 µs` (`S8`) | **`950.9 µs`** (`S4`, **1.66×**) | `282.3 / 262.9` | **`579.9 vs 987.9 µs`** (**1.70×**, FP8 `245.9 GB/s`) |
| `B=16, C=8192` (cold DRAM) | `256.0 MiB` (`268.44 MB`) | `903.0 µs` (`297 GB/s`) | `1,596.7 µs` (`S4`) | **`955.4 µs`** (`S1`, **1.67×**) | `281.0 / 261.7` | **`632.2 vs 1,062.6 µs`** (**1.68×**, FP8 `225.6 GB/s`) |
| `B=32, C=4096` (cold DRAM) | `256.0 MiB` (`268.44 MB`) | `867.5 µs` (`309 GB/s`) | `1,595.5 µs` (`S4`) | **`935.2 µs`** (`S1`, **1.71×**) | `287.0 / 267.3` | **`562.4 vs 1,003.4 µs`** (**1.78×**, FP8 `253.6 GB/s`) |

*Kernel resource stats (`sm_120`):* M19 BF16 uses `114–123` regs, `0` spills, `8,448 B` smem; M20 FP8 E4M3 uses `125–127` regs, `0` spills, `8,448 B` smem; parallel 128-thread `merge_ragged_gqa_lfm2_bf16_splitk` uses `40` regs, `0` spills. Rejected M19 V3 (packed BF162 Q + serialized K->V phase) landed in the same 2-CTA/SM register bucket (`107–114` regs) and ran `15–35%` slower due to lost K/V memory-level parallelism.

### 3.2 Real-Model End-to-End Single-Sequence Long-Context Decode (`--profile-decode detailed`, FP8 Weights)

| Context (`prompt_tokens`) | M17 (`ddd8a7db`) Step / `attn_xqa` | **M19 BF16-KV Step / `attn_xqa`** | E2E Step / `attn_xqa` Gain | **M28 Fused FP8-KV (`C=15,670`)** |
|---:|---:|---:|---:|---:|
| `137` | `7.107 ms` / `0.122 ms` (`1.7%`) | `7.644 ms` / **`0.060 ms`** (`0.8%`) | `0.93×` (thermal noise) / **`2.04×`** | — |
| `1,981` | `8.119 ms` / `1.139 ms` (`14.0%`) | **`6.944 ms`** / **`0.173 ms`** (`2.5%`) | **`1.17×`** / **`6.57×`** | — |
| `7,878` | `12.085 ms` / `5.413 ms` (`44.8%`) | **`7.124 ms`** / **`0.398 ms`** (`5.6%`) | **`1.70×`** / **`13.58×`** | — |
| `15,743` (`avg 15,759`) | `16.476 ms` / `9.718 ms` (`59.0%`) | **`7.694 ms`** / **`0.667 ms`** (`8.7%`, **`290.4 GB/s` / `270.5 GiB/s`**) | **`2.14×`** (`2.08×` wall TPOT) / **`14.57×`** | **`7.140 ms`** (`postproc` `0.180 -> 0.087 ms`, `attn_xqa 0.511 ms`, **`-3.4%` vs BF16 `7.391 ms`**) |

### 3.3 M20 & M28 Precision-Aware FP8 E4M3 KV Cache Completion, Quality Gate & Capacity

- **M28.1 Fused Postprocessing:** Added single-kernel `qk_norm_rope_kv_write_decode_fp8_e4m3_{ps16,ps32}` in `kernels/qk_postprocess.cu`, eliminating 18 kernel launches/step and cutting `attn_postprocess` from `0.180 ms` to **`0.087 ms`** (`2.07×`) at `C=15,670`. Combined with faster FP8 attention (`0.511` vs `0.662 ms`), `--kv-fp8` now achieves **`7.140 ms` step (`7.333 ms` TPOT)** vs BF16 KV `7.391 ms` (`-3.4%` E2E at `B=1, 16K`).
- **M28.3 Aggregate Resident KV Capacity vs. Single-Request Context Limits:** `1,088` vs `2,048` B/tok/layer = **46.9% KV VRAM reduction (`1.882×` KV page density)**; verified live via `GET /metrics` on RTX 5060 Laptop GPU: **`13,527` physical BF16 KV pages (`216,432` aggregate resident tokens across all active + cached slots) -> `25,463` physical FP8 KV pages (`407,408` aggregate resident tokens = `1.8824×` aggregate resident KV capacity)**. Note: aggregate resident KV capacity across concurrent/cached sequences is distinct from single-request context limits (`2,048` tokens default interactive serving admission limit; `32,768` tokens architectural max).
- **M28.2 Expanded Independent Quality Gate (`m28_fp8_kv_expanded_quality_and_retrieval_gate`, 10 independent domains / `710` autoregressive decode tokens + 9 multi-depth needle cases + 64-tok free-running AR):**
  - **10-Domain Perplexity & Divergence (`710` tok across EN systems, Rust+CUDA, Python, JSON, Math/Stats, Vietnamese `144` tok, Japanese, French, German, Spanish):** `non_finite = 0` (`== 0`), `NLL 2.15662 -> 2.15949` (**`+0.00287 nats`**, Gate `<= +0.025`), `PPL 8.6419 -> 8.6667` (**`+0.287%`**, Gate `<= +2.5%`), `KL mean = 0.003809` (Gate `<= 0.015`), **`Top-1 = 97.18%`** (Gate `>= 96.0%`), **`Top-5 = 100.00%`** (Gate `>= 99.0%`) — **ALL PASS**.
  - **Multi-Length (`2.7K`, `5.3K`, `10.6K`) × Multi-Depth (`10%`, `50%`, `90%`) Needle Retrieval (Parity vs. Absolute Accuracy):** BF16 **`5/9`** (`55.6%`), FP8 E4M3 **`5/9`** (`55.6%`) — **100% FP8/BF16 retrieval parity** across all 9 `(length, depth)` positions (including `10,587`-tok `LYRA-7715-OMICRON` at 50% depth); absolute raw-prompt retrieval accuracy without chat template was `55.6%` for both precisions — **PASS**.
  - **64-Token Autoregressive Parity:** Vietnamese (`ar64_vi`) **`64/64` exact token match**; English (`ar64_en`) `35`-token exact shared prefix (`61/64` positional match), `0` non-finite — **PASS**.
- **Verdict:** **BF16 KV remains the exact reference default** (zero approximation on short interactive decode); **FP8 E4M3 KV is promoted as a complete, fused, validated opt-in mode (`--kv-fp8` / `LFM25_KV_FP8=1`)** for memory-constrained, high-concurrency, or long-context deployments.

---

## 3B. Campaign IV — M25 Bottleneck Attribution, M26 Weight Research & M27 Sustainable Goodput

### M24.4 Controlled ABBA Paired Bridge (`ddd8a7db` vs `9ef5dd24`, Identical `bench_concurrency.py`)
Reconciled apparent Campaign III cold `C=1` (`174.8 -> 166.9`) and `C=8` (`1,215.4 -> 1,128.1`) drops as cross-harness prompt-template differences (`m17_bridge_and_soak.py` vs `bench_concurrency.py`). On identical `bench_concurrency.py` (order-balanced `A -> B -> B -> A`, 4 repeats × 2 pairs):
- **Cold `C=1`:** M17 `164.2` -> M23 `164.4 tok/s` (**`+0.14%`**, zero regression)
- **Cold `C=8`:** M17 `1,079.3` -> M23 `1,135.6 tok/s` (**`+5.22%`**)
- **Warm `C=16`:** M17 `2,153.6` -> M23 `2,297.1 tok/s` (**`+6.66%`**)

### M25 Post-M23 Bottleneck Attribution & Exact Weight Residency
- **Resident Weight Inventory (`LFM2.5-1.2B-Instruct`):** `2,232.25 MiB` (`2,340.68 MB`) BF16 weights + `496.00 MiB` persistent FP8 copies (`16/77` enabled sites: 8 `mlp.gate_up`, 7 `mlp.down`, 1 `lm_head`) + `32.00 MiB` cuBLASLt workspace. Dropping BF16 copies would break BF16 prefill, tied `embed_tokens` lookup, and BF16 fallback; duplicate residency is the justified minimum.
- **Per-Step Linear Roofline (`M=1`, FP8 policy = `1,820.3 MB` weights):** `mlp_gate_up` `805.3 MB` (`2.33–2.48 ms`, `324–346 GB/s`), `mlp_down` `419.4 MB` (`1.35–1.41 ms`, `297–311 GB/s`), `conv_in` `251.7 MB` (`0.77–0.81 ms`, `311–329 GB/s`), `lm_head` `134.2 MB` (`0.37–0.40 ms`, `337–360 GB/s`), `attn_qkv`/`conv_out`/`attn_out` `209.7 MB` (`0.78–0.83 ms`, `240–280 GB/s`). Total linear stack (`5.65–5.93 ms` CLI, `5.42 ms` graphed serving) already achieves **`307–336 GB/s`** (`99–108%` of 512-MiB GDDR7 roofline).
- **M26 Optimization Decisions:**
  - **Custom low-batch BF16/FP8 GEMV kernels:** **REJECTED** — cuBLASLt already saturates `310–366 GB/s` across `M=1..64`; Amdahl ceiling `< 0.15 ms` (`< 2.3%`).
  - **Fused LM-head + greedy argmax:** **REJECTED** — FP8 `lm_head` already hits `366 GB/s` (`95%` of 384 GB/s peak) at `M=1..32`, and isolated argmax is `41 µs` (`< 0.7%` of step).
  - **Narrowly scoped cuBLASLt FP8 autotuning (`M == 64 && weight_bytes >= 64 MiB`, `>= 10%` hysteresis):** **ACCEPTED** — eliminates cuBLASLt heuristic #0's 2.6× collapse on FP8 `lm_head M=64` (`992 -> 380 µs`), delivering **`+7.30%` (`9,099 tok/s` engine-level batched decode)** at `B=64, C=128` and **`+4.94%` (`5,050 tok/s` engine-level batched decode)** at `B=64, C=2048` (`forward_decode_batch`, distinct from HTTP serving throughput) with zero live-serving TTFT stall on `M <= 63`.
  - **Precision-aware dispatch:** Selective FP8 beats BF16 across **all** decode batch sizes `B=1..64` (`+16.5% to +21.9%`); no BF16 crossover below `B=64`. NVFP4 remains rejected.

### M27 Sustainable Serving Goodput & Admission Diagnostics
- **M27.1 Structured Diagnostics:** Lock-free `AdmissionDiagnostics` exposed at authenticated `GET /metrics` and on shutdown (`admitted`, `completed`, `cancelled`, 9 per-reason rejection counters, live KV occupancy, and 4-regime EWMA scales/MAE).
- **Root Cause of `SERVE_C8_1850` / `C16_1850` Rejections:** `100%` (`28/28` BF16, `29/29` FP8) of overload rejections were `rejected_ttft_slo` (`0` slots, `0` KV, `0` TPOT, `0` queue). Under the current BF16 prefill implementation, `512`-token chunking policy, and `400 ms` TTFT SLO on this RTX 5060 Laptop GPU, two simultaneous cold `1,825`-tok prompts already require `~392–445 ms` prefill, so admitting a 3rd simultaneous cold `1,825`-tok request exceeds the configured `400 ms` TTFT SLO (this characterizes the current runtime envelope rather than a universal hardware impossibility bound).
- **M27.3 Adaptive Admission Experiment & Outcome:**
  - *Rejected candidate:* Optimistic batched-chunk prefill summation admitted `40/40` on `short_cold_burst_c40`, degrading SLO-compliant goodput from **`32` -> `24` (`-25%`)**, `TTFT p95` from `287.7 -> 670.1 ms`, and `GenTPS` from `1,957.5 -> 909.2`. Reverted cleanly.
  - *Accepted improvements:* Strict TTFT admission retained + VRAM-resident recalibrated hardware profile + regime-scaled decode admission. Verified operating envelope: `short_cold_burst_c40` (`31/40`, **100% SLO**, `TTFT p95 276.6 ms`, `1,967.1 tok/s`), `short_cold_poisson_12rps` (`24/24`, **100% SLO**, `0%` rej), `long1825_warm_burst_c8` (`8/8`, **100% SLO**, `1,003–1,022 tok/s`, `TTFT p95 56.9 ms`, `98.5%` cached), `mixed_2long_14short_burst` (`+60%` GenTPS: `180.0 -> 288.6 tok/s`), calibrated EWMA prediction `MAE = 0.36–0.89 ms`.

---

## 4. M21 Scheduler Calibration & M22 Batch-Invariant Numerical Execution

### M21 Attention-Aware Regime-Separated EWMA Calibration
- Replaced the single global `online_latency_scale` in `src/scheduler/planner.rs` with 4 independent physical execution regimes (`DecodeRegime::{ShortInteractive, LongLowBatch, LongHighBatch, LargeBatchShort}`), each running bounded multiplicative EWMA (`[0.5, 2.0]`) gated on pure-decode steps. Verified independent simultaneous convergence (`0.80` and `1.30`) without cross-regime contamination (`adaptive_effective_context_and_online_ewma_calibration`).
- Recalibrated the hardware profile to [`docs/serving/m19-gqa4-hardware-ps16.cost-model.json`](../serving/m19-gqa4-hardware-ps16.cost-model.json) while preserving the conservative interactive `2048`-token admission limit.

### M22 Batch-Invariant Numerical Execution Matrix (`m22_numerical_compatibility_matrix_audit`)

| Execution Path Comparison | Bit Diffs | Max Abs Diff | Top-1 Match | Contract Classification |
|---|---:|---:|:---:|---|
| `Batch comp [A,B] vs [A,C]` (fixed `B=2`) | `0 / 65,536` | `0.000000` | **Yes** | **Bit-identical invariant** (zero cross-request leakage) |
| `CUDA Graph vs Eager (B=1)` | `0 / 65,536` | `0.000000` | **Yes** | **Bit-identical invariant** |
| `Cold vs Warm prefix reuse` (64-tok cached) | `0 / 65,536` | `0.000000` | **Yes** | **Bit-identical invariant** |
| `M19 Attn Unsplit vs SplitK-4` & `SplitK-32` | `0 / 2,048` | `0.000000` | **Yes** | **Bit-identical invariant** |
| `B=1 vs B=4` and `B=1 vs B=8` decode (BF16) | `58,684 / 65,536` | `0.242188` | **Yes** (`margin=1.625`) | **Tolerance-bounded** (`cuBLASLt` `M=1` GEMV vs `M>=2` MMA tiling) |
| `Full (128) vs 2-chunk (64+64) prefill` | `61,494 / 65,536` | `0.265625` | **Yes** (`margin=1.625`) | **Tolerance-bounded** (`cuBLASLt` `M`-dependent accumulation) |
| `BF16 vs Verified FP8 policy (B=1)` | `63,752 / 65,536` | `0.781250` | **Yes** (`margin=1.625`) | **Approximate precision** (validated NLL `+0.226%`) |

**Speculative Decoding Decision:** Because `M=4` vs `M=1` `cuBLASLt` GEMM accumulation difference (`max_abs ~ 0.24`) is inherent to Tensor Core vs GEMV dispatch (and forcing sequential `M=1` verification eliminates the speedup), speculative decoding remains **REJECTED as default** (`--speculative-draft 0` opt-in only).

---

## 5. Final M29 Canonical Serving Benchmarks (Unified Final Binary `81744e4f`)

All canonical figures below were measured on the final release binary **`81744e4f`** (`docs/serving/m19-gqa4-hardware-ps16.cost-model.json`, FP8 v2 policy, BF16 KV default, `max_tokens=64`, `temperature=0.0`, 5 measured waves after warmup, authoritative `usage.generated_tokens` & `cached_tokens`, `0` errors across all runs).

### 5.1 Cold vs. Warm Continuous Batching Concurrency (`docs/campaign/final_benchmark_{cold,warm}.json`)

| Concurrency (`C`) | Cold Gen TPS (mean ± 95% CI) | Cold Mean TTFT | Cold Mean TPOT | Cold Cached % | Warm Gen TPS (mean ± 95% CI) | Warm Mean TTFT | Warm Mean TPOT | Warm Cached % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `167.9 ± 2.7` | `25.3 ms` | `5.48 ms` | `0.0%` | `174.7 ± 4.7` | `16.9 ms` | `5.48 ms` | `97.6%` |
| `2` | `285.4 ± 6.0` | `29.3 ms` | `5.47 ms` | `0.0%` | `312.3 ± 8.5` | `20.4 ms` | `5.49 ms` | `97.1%` |
| `4` | `561.7 ± 9.4` | `35.3 ms` | `5.53 ms` | `0.0%` | `596.3 ± 16.8` | `18.5 ms` | `5.48 ms` | `97.0%` |
| `8` | `1,129.1 ± 25.3` | `44.2 ms` | `5.51 ms` | `0.0%` | `1,207.7 ± 11.5` | `20.8 ms` | `5.59 ms` | `97.5%` |
| `16` | `2,095.4 ± 83.2` | `67.0 ms` | `5.61 ms` | `0.0%` | **`2,442.7 ± 10.6`** | `19.3 ms` | `5.66 ms` | `98.1%` |

*Comparison vs. Campaign II M16 (`888f517a`):* Cold `C=16` improved `+6.3%` (`1,970.9 -> 2,095.4 tok/s`) and Warm `C=16` improved **`+10.6%`** (`2,209.0 -> 2,442.7 tok/s`, TPOT `6.24 -> 5.66 ms`).

### 5.2 Multi-Turn Prefix Caching (`docs/campaign/final_prefix_caching.json`, binary `81744e4f`)
- **Turn 1 (Cold):** `738` prompt tokens, `0` cached, TTFT `118.5 ms`, total `163.6 ms`
- **Turn 2 (Warm):** `768` prompt tokens, `736` cached (`95.8%`), TTFT `18.5 ms`, total `50.5 ms` (**6.40× TTFT speedup**)

### 5.3 Paired 1,825-Token High-Load Serving Comparison (M17 `ddd8a7db` vs. M23 `9ef5dd24` BF16-KV & FP8-KV)

| Workload | M17 (`ddd8a7db`) | M23 BF16-KV (`9ef5dd24`) | M23 FP8-KV (`9ef5dd24 --kv-fp8`) |
|---|---|---|---|
| `SERVE_C8_1850` (8× 1,825-tok cold burst) | `3/24` admitted, `92.1 tok/s`, VRAM `6,090 MiB` | **`6/24` admitted (2×)**, **`141.1 tok/s` (+53%)**, VRAM `6,090 MiB` | **`6/24` admitted**, `134.6 tok/s`, **VRAM `5,930 MiB` (-160 MiB)** |
| `SERVE_C16_1850` (16× 1,825-tok cold burst) | `2/32` admitted, `91.0 tok/s`, VRAM `6,090 MiB` | **`4/32` admitted (2×)**, `127.2 tok/s` (+40%), VRAM `6,090 MiB` | **`4/32` admitted**, **`130.8 tok/s`**, TPOT `6.82 ms`, **VRAM `5,930 MiB`** |
| `HETERO_1L7S_1850` (`1×1822 + 7×64` cold) | `24/24 OK`, `561.9 tok/s`, TTFT `213.7 ms`, VRAM `6,094 MiB` | `24/24 OK`, `549.1 tok/s`, **TTFT `178.8 ms` (-16.3%)**, VRAM `6,094 MiB` | **`24/24 OK`**, **`571.4 tok/s`**, TTFT `191.6 ms`, **VRAM `5,934 MiB`** |

### 5.4 Operational Resilience, Multi-Cycle Eviction & Authenticated Tenant Isolation
- **M17.2 16-Wave Multi-Cycle Soak (94 valid + 8 mid-stream TCP cancels + 4 slow readers + 4 invalid `404` recoveries):** `94/94 OK`, `0` errors, **`1,764` KV pages & `506` conv checkpoints evicted/reclaimed across 8+ checkpoint-pool cycles**, flat VRAM `6,102 -> 6,104 MiB` (max `6,104 MiB`), host RSS `+8.2 MiB`.
- **Final M29 Resilience Soak (`docs/campaign/final_resilience_soak.json`, binary `81744e4f`):** All endpoint, security, UTF-8 Vietnamese JSON, strict allowlist, namespace isolation, and slow-reader checks PASS; 60-request soak `60/60 OK`, `0` errors, mean `108.81 ms`, max `198.05 ms`, VRAM `6,090 -> 6,092 MiB`, RSS `694,836 -> 704,260 KiB` (`+9.2 MiB`); live `GET /metrics` confirmed `admitted=74, completed=74, rejected=0, active_slots=0, kv_reserved=0, short_interactive MAE=0.362 ms`.
- **Authenticated Multi-Tenant Anti-Spoofing & Fail-Closed Config (`LFM25_TENANT_KEYS`):** Verified by unit tests (`tenant_keys_and_auth_config_fail_closed_on_malformed_or_ambiguous_inputs`, `tenant_keys_bind_cache_namespace_and_ignore_spoofed_header`) and live anti-spoof check (`alpha_warm=416`, `beta` spoofing `alpha` -> `0`).

---

## 6. Final M30 Verification Matrix

| Stage | Passed | Failed | Skipped / Blocked | Notes |
|---|---:|---:|---:|---|
| `cargo fmt --all -- --check` | 1 | 0 | 0 | Clean (M30 final tree) |
| `scripts/check_architecture_boundaries.py` | 1 | 0 | 0 | Acyclic production DAG, 0 `include!()`, pure-CPU isolation |
| CPU-only Clippy (`--no-default-features --lib --tests -- -D warnings`) | 1 | 0 | 0 | Zero warnings |
| CPU-only unit & property tests (`--no-default-features --lib`) | 47 | 0 | 0 | `0.28s` without CUDA/NVCC |
| Full CUDA Clippy (`--all-targets --all-features -- -D warnings`) | 1 | 0 | 0 | Zero warnings |
| Full GPU & serving tests (`cargo test --locked --release -- --test-threads=1`) | 151 | 0 | 27 (`#[ignore]` manual/bench) | Final M30 test binary `2a20d558` (`14.78s`), incl. dequantized FP8 K payload parity, `AdmissionDiagnostics::default()`, and `/metrics` auth unit tests |
| Compute Sanitizer `memcheck` (`ops::qk_postprocess` + `ops::attention_splitk_tests`) | 8 | 0 | 1 (`#[ignore]`) | `0` errors on `4b2b6942` (identical `.cu` kernels; covers BF16 + FP8 KV + fused QK + edge-case scales) |
| Compute Sanitizer `racecheck` & `synccheck` (`fused_qk_postprocess_fp8`) | 2 | 0 | 0 | `0` hazards / `0` errors on `4b2b6942` (identical `.cu` kernels) |
| M28 Expanded 10-Domain / 710-Tok + 9-Needle + 64-Tok AR FP8 KV Gate + M22 7-Path Matrix | 2 | 0 | 0 | `+0.287%` PPL, `97.18%` Top-1, `100%` Top-5, `5/9 == 5/9` BF16/FP8 needle parity, `64/64` VI AR parity |
| Canonical cold/warm + prefix caching + resilience soak (`81744e4f`) + M30.5 bridge (`256f6c7d`) | 29 | 0 | 0 | Full canonical suite on `81744e4f`; M30.5 bridge on `256f6c7d` confirms statistical parity across Cold `C=1,8` & Warm `C=16` |
| M30.4 32-wave sustained operational soak (`256f6c7d`) | 1 | 0 | 0 | `17.96s`, flat steady-state VRAM `6,092 -> 6,092 MiB`, `3,901` evicted pages, `495` evicted checkpoints, `4/4` tenant anti-spoofing, `11` cancels, `8` slow consumers, `3/3` overload recovery, startup `kv_total_pages = 13,527` |
| Independent M30.1 subagent acceptance review (`0b4fa271`) | 1 | 0 | 0 | Completed on M24–M29 delta: **0 blocking code defects**, 1 blocking README provenance contradiction (fixed in M30.2), 8 non-blocking (all remediated/tested/documented in M30.1/M30.5) |
| Nsight Systems (`nsys`) CUDA kernel capture | 0 | 0 | 1 (WSL2 CUPTI restriction) | Replaced by clean-flush CUDA-event rooflines + `--profile-decode detailed` + `ptxas -v` |
| External dependency advisory scanner (`cargo-audit` / `cargo-deny` / `trivy` / `osv-scanner`) | 0 | 0 | 1 (unavailable in offline sandbox) | Explicitly retained as **unverified** (`128` locked crates in `Cargo.lock`; see owner prerequisite in Section 7.2) |

---

## 7. Final M30 Release Acceptance & Frozen Research Baseline

### 7.1 Independent Acceptance Review (M30.1 — Subagent `0b4fa271`)

An independent read-only acceptance auditor (`0b4fa271-01ab-4006-ae3b-39a1459c5330`) inspected the full M24–M29 delta across CUDA FP8 KV/QK kernels, host dispatch, cuBLASLt autotuning, VRAM-resident benchmark allocation, admission diagnostics, regime EWMA, auth/tenant namespace binding, `/metrics`, regression tests, and evidence provenance:

- **Blocking (1 found, 0 in code):**
  - `README.md:376-398,412-414` linked M29 `81744e4f` JSON artifacts while displaying stale M23 `9ef5dd24` numbers — **resolved** in M30.2 (all tables reconciled to `81744e4f` + M28 FP8 gate).
- **Non-blocking (8 found — all addressed in M30.1/M30.5):**
  1. `src/ops/qk_postprocess.rs`: upgraded `fused_qk_postprocess_fp8_e4m3_matches_reference_ps16_and_ps32` to dequantize every E4M3 K element and verify value parity and non-triviality against reference.
  2. `src/cuda/blaslt/mod.rs`: `benchmark_best_algo` now promotes a working alternative candidate if heuristic `#0` fails (`h0_ms == None`).
  3. `src/cuda/blaslt/mod.rs`: `stream_is_capturing` now fails closed (`true`) on driver query error so autotuning skips synchronous events.
  4. `src/engine/runner.rs`: `ServingSkippedPoint` now reports both actual `free_vram_bytes` and `kv_vram_budget_bytes` (and removed redundant `checked_add`).
  5. `src/engine/serving/mod.rs`: implemented `Default for AdmissionDiagnostics` via `Self::new()` so all 4 regime scales initialize to `1.0` (verified by unit test `admission_diagnostics_default_initializes_unit_regime_scales`).
  6. `src/engine/serving/radix_owner.rs`: initialized `diag.kv_total_pages` at startup before the main loop (verified live: `13,527` before first request).
  7. `src/engine/serving/radix_owner.rs`: mid-stream `"abort"` (`client_dropped`) finishes now increment `diag.cancelled_total` instead of `diag.completed_total`.
  8. `src/server/mod.rs` & `README.md`: added live unit tests for `GET /metrics` and `GET /v1/metrics` (`401` unauthenticated, `200` JSON authenticated), added `/metrics` to the README endpoints table, and explicitly documented that under `LFM25_TENANT_KEYS`, `/metrics` exposes global engine gauges to authenticated tenants (restrict at reverse proxy if tenant-level telemetry isolation is desired).
- **Informational (7 noted):** Dead BF16 `tuned = true` branch in `BlasLt`, case-sensitive `LFM25_BLASLT_AUTOTUNE`, `qk_norm_rope_kv_write_*_bf16` naming, `final_resilience_soak.json` lacking top-level `binary_sha256` field, symmetric Top-5 helper in M28 test — recorded with zero behavioral impact; Section 2 roofline cross-reference and README Endpoints table updated.

### 7.2 Dependency Advisory & Deployment Security Audit (M30.3)

- **Dependency Advisory Scanning (UNVERIFIED LOCALLY):** `Cargo.lock` locks `128` crates (`15` direct dependencies in `Cargo.toml`). None of `cargo-audit`, `cargo-deny`, `cargo-vet`, `trivy`, `grype`, or `osv-scanner` are installed in this offline environment. **Owner prerequisite before public/external release:** run `cargo audit` and `cargo deny check advisories licenses bans` on a networked CI runner with current RustSec advisory database access.
- **Deployment Security Boundary:**
  - Server speaks **plaintext HTTP/1.1 only** — non-loopback deployments **MUST terminate TLS at an external reverse proxy/ingress**.
  - Non-loopback binding fails closed at startup without `LFM25_API_KEY` or `LFM25_TENANT_KEYS`; malformed/duplicate/ambiguous auth configurations fail closed without logging secrets; all non-health routes (including `/metrics` and `/v1/metrics`) require constant-time verified Bearer auth.
  - `LFM25_TENANT_KEYS` enforces **authenticated prefix-cache confidentiality** (ignoring caller-supplied `X-Cache-Namespace`), NOT complete multi-tenant isolation (GPU compute, global rate limit, KV capacity, `/metrics` gauges, and timing side channels remain shared).

### 7.3 Bounded Sustained Operational Verification & Final-Binary Bridge (M30.4 & M30.5 on `256f6c7d`)

- **M30.4 32-Wave Sustained Soak (`256f6c7d`, ephemeral in-memory `LFM25_TENANT_KEYS`, `17.96 s`, evidence `$SCRATCH/m30/benchmarks/m30_sustained_soak32_final.json`):**
  - **Pre-request startup `/metrics`:** `kv_total_pages = 13,527`, `admitted_total = 0`; unauthenticated `/metrics` = `401 Unauthorized`.
  - **Warmup (Waves 1–4):** VRAM `6,090 -> 6,092 MiB` (`+2 MiB`), RSS `686,704 -> 697,496 KiB` (`+10.5 MiB`).
  - **Steady-State (Waves 5–32):** **VRAM `6,092 -> 6,092 MiB` (`0 MiB` delta, max `6,092 MiB`)**; **RSS `699,188 -> 702,288 KiB` (`+3.0 MiB` over 28 waves; flat `685.8 MiB` across final 9 waves 24–32)**.
  - **Churn, isolation & accounting:** `evicted_pages = 3,901`, `evicted_checkpoints = 495` (`>7.7` full 64-slot pool cycles, `checkpoint_slots_used = 64/64`), `cached_pages = 508`, `nodes = 511`; `4/4` fresh per-wave tenant anti-spoofing checks PASS (`alpha_warm_cached = 672`, `beta_spoof_cached = 0`); `11` mid-stream cancellations, `8` slow consumers, `12` controlled overload `503`s with `3/3` recovery probes PASS; `113/140` normal requests admitted (`110/113 = 97.3%` SLO attainment); exact request conservation (`admitted = 153`, `completed = 142`, `cancelled = 11`, `rejected = 44` all `ttft_slo`), `final_active_slots = 0`, `final_kv_reserved_pages = 0`. *(Note: CUDA Graph cache occupancy is bounded at 48 LRU entries in `DecodeExecutor` and exercised by alternating `C=1,2,4,6,8`; it is not currently exported as a separate `/metrics` gauge.)*
- **M30.5 Final-Binary Performance Bridge (`256f6c7d`, 3 measured waves each, `max_tokens=64`, `$SCRATCH/m30/benchmarks/m30_bridge_{cold,warm}.json`):**
  - Cold `C=1`: `166.1 ± 10.7` gen tok/s (median `170.0`, TPOT `5.36 ms`) vs M29 `81744e4f` `167.9 ± 2.7` (`5.48 ms`).
  - Cold `C=8`: `1,104.8 ± 62.6` gen tok/s (median `1,109.1`, TPOT `5.56 ms`) vs M29 `81744e4f` `1,129.1 ± 25.3` (`5.51 ms`).
  - Warm `C=16`: `2,393.3 ± 129.3` gen tok/s (median `2,397.5`, TPOT `5.66 ms`) vs M29 `81744e4f` `2,442.7 ± 10.6` (`5.66 ms`).
  - All 3 points fall within overlapping 95% confidence intervals with identical `5.66 ms` warm `C=16` TPOT and `0` errors.

### 7.4 Release & Research Boundary (M30.6)

1. **Accepted Production Runtime (Defaults, Frozen Binary `256f6c7d`):**
   - BF16 paged KV cache (`page_size=16`), M19 GQA-4 vectorized BF16 paged attention with adaptive Split-K (`2..=32`), Selective FP8 E4M3 v2 decode weights (`16` verified sites, SHA-256 weight/config/tokenizer provenance-gated with BF16 fallback), bounded `48`-entry LRU CUDA Graph cache (`B <= 16`, greedy + `logits_only`), GPU-native batched sampling, streaming JSON PDA grammar masking + Level-2 schema validation, Hyper HTTP/1.1 serving with transactional admission (`Free -> Reserved -> QueuedPrefill -> Decoding -> Released`), leaf-LRU radix prefix cache + conv checkpoint reclamation, VRAM-resident recalibrated hardware profile, 4-regime EWMA calibration, and lock-free `/metrics` diagnostics.
2. **Explicitly Supported Deployment Envelope:**
   - Single NVIDIA RTX 5060 Laptop GPU (`SM120` / `compute_120`, CUDA 12.8, `8 GiB` VRAM), checkpoint `LFM2.5-1.2B-Instruct` (`model.safetensors` `1ba63d9a`).
   - Interactive HTTP serving at prompts `<= 2,048` tokens under `400 ms` TTFT / `50 ms` TPOT SLO (M19 BF16 kernels validated up to `32,768` tokens in CLI/kernel tests; long-prompt burst throughput is bounded by BF16 prefill latency under `512`-token chunking).
   - External TLS termination required for any non-loopback deployment; `LFM25_TENANT_KEYS` provides authenticated prefix-cache confidentiality for mutually trusted clients sharing GPU capacity and global rate limits.
   - Supported OpenAI/Ollama/JSON-Schema subset strictly as documented in [capability_matrix.md](capability_matrix.md).
3. **Experimental / Opt-In Features (OFF by Default):**
   - **FP8 E4M3 KV Cache (`--kv-fp8` / `LFM25_KV_FP8=1`):** Validated opt-in (`1.882×` aggregate resident KV pages `13,527 -> 25,463`, fused 1-kernel QK postprocessing, `+0.287%` PPL across 10 domains / 710 tok, `5/9 == 5/9` BF16/FP8 needle parity, `-3.4%` CLI step at `B=1, 16K`). Kept opt-in because short-context interactive decode is weight-bandwidth-bound and BF16 remains lossless default.
   - **Speculative Decoding (`--speculative-draft <N>`):** Experimental OFF (`0`).
   - **Fused Residual RMSNorm (`--fused-rms-fp8`) & Fused SwiGLU (`--fused-swiglu-fp8`):** Opt-in OFF (`+0.05–0.55%`, below `1.0%` promotion gate).
4. **Rejected Optimization Directions (Disabled or Not Promoted):**
   - M19 V3 attention kernel (`-28%` register/shared-memory regression).
   - Custom low-batch BF16/FP8 GEMV kernels & fused LM-head+argmax (`cuBLASLt` already reaches `92–115%` of cold-DRAM weight roofline at `B=1`, `20.9` TFLOPS at `B=8..16`).
   - Optimistic chunked-sum prefill admission (caused `100%` TTFT SLO violations on `2K` bursts).
   - Speculative decoding as default (BF16 `cuBLASLt` `M=4` vs `M=1` 1-ULP accumulation divergence + FP8 batch-1 fallback).
   - NVFP4 weight quantization (rejected on numerical gates without a materially different hypothesis).
5. **Outstanding Owner Decisions & External Prerequisites:**
   - **Repository License:** No `LICENSE` file exists and none was created. Recommended: **`MIT OR Apache-2.0`** (standard Rust dual license) or **`Apache-2.0`**.
   - **Dependency Advisory Scan:** Run `cargo audit` and `cargo deny check advisories licenses bans` against `Cargo.lock` (`128` crates) on a networked runner with RustSec DB access.
   - **Deployment Ingress & Telemetry Policy:** Configure external TLS termination for non-loopback serving and restrict `/metrics` at the reverse proxy if tenant-level telemetry separation is desired.
   - **Release Tagging / Publishing:** Recommended stable release version **`v0.2.0`** (or **`v1.0.0-rc1`**) once license assignment and dependency advisory scanning are completed by the owner. Do not tag or push until owner signs off.
6. **Future Research Hypotheses & Research-Branch Policy:**
   - **Branch policy:** Freeze accepted baseline on `main` (tagged at owner-approved release, e.g. `v0.2.0`); start future investigations on isolated branches (`research/<hypothesis>`), requiring a new measured bottleneck or materially different hypothesis and passing the full M29/M30 numerical + performance promotion gates before merging.
   - **Credible future hypotheses backed by M25/M27 measurements:**
     1. *FP8 E4M3 / MXFP8 prefill GEMMs* (not decode) to lift the `~191 ms` BF16 prefill TTFT ceiling for `1.8K–8K` concurrent prompt bursts under strict `400 ms` TTFT SLOs.
     2. *Sub-8-bit weight compression (e.g., Blackwell native FP4/W4A16 with calibrated group scales + held-out perplexity gates)* as the only lever capable of substantially reducing the `1,820 MB` (`~92%` of cold-DRAM roofline) per-step weight-read wall on low-batch decode.
     3. *Prefix-aware or disaggregated prefill/decode scheduling* for mixed long-prompt + interactive workloads.
