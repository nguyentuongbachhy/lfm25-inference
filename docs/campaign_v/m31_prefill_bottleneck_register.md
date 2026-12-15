# M31 — Prefill Research Baseline & Ranked Bottleneck Register

## 1. Frozen M30 Baseline Provenance

| Field | Recorded Value |
|---|---|
| Reference Commit (`main`) | `bdb976ae30b83c3e9019bdc99bf0032263b1d646` |
| Research Branch / Worktree | `research/adaptive-prefill-execution` (`/home/hyy4hc/source/lfm25-inference-adaptive-prefill`) |
| Archived M30 Release Binary | `target/baseline/lfm25-inference-m30-prebuilt` |
| Baseline Binary SHA-256 | `256f6c7ddc1ce9bf8f50d1d52ffe8a0e6f0e6ae1c32d01be0c62658427ba80ca` |
| Model Checkpoint | `models/LFM2.5-1.2B-Instruct/model.safetensors` (`1ba63d9adb03ae43581db0e136e4416febe0441aff7296397bd455fb6017f73a`) |
| Model Config SHA-256 | `15d6157fb6df3f8272e2fe90e18f57727ccf02a125c94469198b0f3281510185` (16 layers: 10 conv + 6 full_attention, `H=2048`, `I=8192`, 32 Q / 8 KV heads, `head_dim=64`, `conv_L=3`, `V=65536`) |
| Tokenizer SHA-256 | `df1d8d5ec5d091b460562ffd545e4a5e91d17d4a0db7ebe733be34ed374377bd` |
| Default FP8 Decode Policy | `docs/benchmarks/fp8/selected-policy.json` (`policy_frontier_16`, schema v2, `decode_only=true`, 16/77 sites: 8 `mlp.gate_up`, 7 `mlp.down`, 1 `lm_head`) |
| Hardware Profile | `docs/serving/m19-gqa4-hardware-ps16.cost-model.json` (`page_size=16`, `interactive_prompt_limit=2048`, `ttft_slo=400 ms`, `tpot_slo=50 ms`) |
| GPU & Compute Capability | NVIDIA GeForce RTX 5060 Laptop GPU, SM120 (`compute_120`), `8,151 MiB` VRAM (`7,888 MiB` idle free) |
| CUDA / Driver / Rust | CUDA 12.8 (`V12.8.93`), Driver `610.62`, `rustc 1.97.1`, `cargo 1.97.1` |
| Resident Weights + Workspace | `2,728.25 MiB` (`2,232.25 MiB` BF16 + `496.00 MiB` decode FP8 copies) + `32 MiB` cuBLASLt workspace; HTTP steady-state VRAM `6,101–6,109 MiB` |
| Evidence Artifacts | [`m31_baseline_measurements.json`](m31_baseline_measurements.json), [`m31_http_goodput_baseline.json`](m31_http_goodput_baseline.json) |

## 2. Independent Verification of Silent Decode-FP8 Leak (M32.1 Input)

Testing `Lfm2Model::forward_ragged_batch` with `decode_fp8_enabled = true, maximum_fp8_batch = 64` against pure BF16 (`decode_fp8_enabled = false`) confirms that decode-calibrated FP8 currently leaks silently into non-decode workloads whenever `token_count <= maximum_fp8_batch`:

| Scenario | Total Tokens | `max_fp8_batch` | Bit Diffs vs BF16 | Max Abs Logit Diff | Leaked Decode FP8? |
|---|---:|---:|---:|---:|:---:|
| Pure prefill (`M=32`) | 32 | 64 | `65,139 / 65,536` | `2.0000` | **Yes** |
| Mixed (`1×32` prefill + `8×1` decode) | 40 | 64 | `574,357 / 589,824` | `2.1875` | **Yes** |

## 3. M31.1 Workload Characterization (Engine BF16 Baseline)

Lengths `4096` and `8192` exceed the validated `2048`-token HTTP serving envelope and were evaluated in the isolated engine harness (`m31_run_all_baseline_measurements`).

| Category | Workload | Tokens | Segs/Steps | GPU Mean (ms) | Tok/s | Pool Misses/Step | Dropped Elem/Step | Internal Frag (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Cold contiguous | `contiguous_32` | 32 | 1 | 8.79 | 3,642 | 0.0 | 0.0M | 20.9 |
| Cold contiguous | `contiguous_128` | 128 | 1 | 13.36 | 9,579 | 0.0 | 0.0M | 111.6 |
| Cold contiguous | `contiguous_256` | 256 | 1 | 20.62 | 12,413 | 0.0 | 0.0M | 92.6 |
| Cold contiguous | `contiguous_512` | 512 | 1 | 41.79 | 12,250 | 0.0 | 0.0M | 393.1 |
| Cold contiguous | `contiguous_1024` | 1024 | 1 | 86.72 | 11,809 | 0.0 | 0.0M | 368.1 |
| Cold contiguous | `contiguous_1825` | 1825 | 1 | 161.74 | 11,284 | 48.0 | 859.8M | 2,883.4 |
| Cold contiguous | `contiguous_2048` | 2048 | 1 | 176.75 | 11,587 | 48.0 | 859.8M | 2,760.1 |
| Cold contiguous (engine-only) | `contiguous_4096` | 4096 | 1 | 412.44 | 9,931 | 60.0 | 1,744.8M | 1,392.1 |
| Cold contiguous (engine-only) | `contiguous_8192` | 8192 | 1 | 1,067.90 | 7,671 | 102.0 | 4,898.9M | 96.1 |
| Cold ragged | `ragged_4x128` | 512 | 4 | 40.36 | 12,687 | 0.0 | 0.0M | 857.1 |
| Cold ragged | `ragged_2x512` | 1024 | 2 | 82.69 | 12,383 | 0.0 | 0.0M | 784.4 |
| Cold ragged | `ragged_8x256` | 2048 | 8 | 149.80 | 13,672 | 36.0 | 557.8M | 2,424.1 |
| Prefix extension | `c512_q64` | 64 | 1 | 13.21 | 4,846 | 0.0 | 0.0M | 81.7 |
| Prefix extension | `c1024_q512` | 512 | 1 | 90.29 | 5,671 | 0.0 | 0.0M | 857.1 |
| Prefix extension | `c1536_q289` | 289 | 1 | 67.14 | 4,305 | 4.0 | 18.9M | 1,768.5 |
| Prefix extension | `c4096_q128` | 128 | 1 | 56.86 | 2,251 | 0.0 | 0.0M | 57.6 |
| Chunked prefill | `1825` sched pow2 (6 steps) | 1825 | 6 | **283.78** | 6,431 | 0.0 | 0.0M | 4,146.9 |
| Chunked prefill | `1825` exact (4 steps) | 1825 | 4 | **272.85** | 6,689 | 0.0 | 0.0M | 5,599.5 |
| Chunked prefill | `1825` 2-step (`1024+801`) | 1825 | 2 | **238.49** | 7,652 | 0.0 | 0.0M | 1,875.3 |
| Chunked prefill | `2048` `4x512` | 2048 | 4 | **315.67** | 6,488 | 0.0 | 0.0M | 3,428.5 |
| Mixed prefill/decode | `1x512 cold + 8d@512` | 520 | 9 | 55.37 | 9,391 | 0.0 | 0.0M | 1,398.9 |
| Mixed prefill/decode | `1x512 c512 + 8d@512` | 520 | 9 | **74.99** | 6,934 | 0.0 | 0.0M | 1,398.9 |
| Mixed prefill/decode | `1x256 cold + 16d@512` | 272 | 17 | 34.45 | 7,896 | 0.0 | 0.0M | 1,133.4 |
| Heterogeneous | `1825 + 3x64` | 2017 | 4 | 172.12 | 11,719 | 36.0 | 557.8M | 2,450.7 |

### Frozen M30 HTTP Serving Baseline (`256f6c7d`, `400 ms` TTFT / `50 ms` TPOT SLO)

| Scenario | Offered | Admitted | SLO-Compliant (of Offered) | TTFT Mean / p95 (ms) | TPOT Mean (ms) | Gen tok/s | Prefill tok/s | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_cold_short_128` | 5 | 5 | `5 (100.0%)` | 40.8 / 47.4 | 5.27 | 107.0 | 529.8 | 6,101 MiB |
| `single_cold_long_1825` | 4 | 4 | `4 (100.0%)` | **243.4 / 249.5** | 5.43 | 65.2 | 3,442.6 | 6,101 MiB |
| `short_cold_burst_c16` | 48 | 30 | `30 (62.5%)` | 134.7 / 156.1 | 6.29 | 897.6 | 2,871.0 | 6,103 MiB |
| `long1825_cold_burst_c4` | 12 | 6 | **`1 (8.3%)`** | **464.9 / 543.5** | 7.79 | 76.9 | 4,062.2 | 6,105 MiB |
| `long1825_cold_burst_c8` | 16 | 4 | **`1 (6.2%)`** | **464.0 / 539.8** | 8.08 | 77.0 | 4,067.9 | 6,105 MiB |
| `mixed_2long_14short_cold` | 48 | 21 | **`14 (29.2%)`** | **364.2 / 642.8** | 13.00 | 242.0 | 4,165.0 | 6,107 MiB |
| `long1825_warm_shared_c8` | 24 | 18 | `18 (75.0%)` | 55.5 / 250.1 | 6.00 | 529.1 | 1,669.9 | 6,107 MiB |
| `poisson_mixed_6rps` | 24 | 24 | `24 (100.0%)` | 102.0 / 186.2 | 7.73 | 150.9 | 1,670.2 | 6,107 MiB |
| `active_decode_8_plus_2_cold_1024` | 30 | 30 | `30 (100.0%)` | 152.3 / 387.9 | 10.43 | 579.8 | 4,413.4 | 6,107 MiB |

## 4. M31.2 Component Attribution & Compute / Memory / Launch Models

### Per-Component GPU Time Attribution

| Component | `M=32` (10.75 ms) | `M=128` (14.74 ms) | `M=512` (43.39 ms) | `M=2048` (180.44 ms) | `M=4096` (421.43 ms) | `c1024+q512` (90.88 ms) | `mixed 512+8d` (55.74 ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mlp_gate_up_gemm` | 4.18 (38.8%) | 4.63 (31.4%) | **18.60 (42.9%)** | **65.73 (36.4%)** | **129.10 (30.6%)** | 18.70 (20.6%) | **21.30 (38.2%)** |
| `mlp_down_gemm` | 2.13 (19.8%) | 4.39 (29.8%) | **8.81 (20.3%)** | **33.50 (18.6%)** | **65.75 (15.6%)** | 8.86 (9.8%) | 9.83 (17.6%) |
| `attn_core` | 0.15 (1.4%) | 0.62 (4.2%) | 2.71 (6.3%) | **33.19 (18.4%)** | **124.49 (29.5%)** | **50.25 (55.3%)** | **10.78 (19.3%)** |
| `conv_in_gemm` | 1.03 (9.5%) | 1.13 (7.7%) | 4.06 (9.3%) | 16.52 (9.2%) | 33.22 (7.9%) | 4.06 (4.5%) | 4.60 (8.3%) |
| `attn_qkv_gemm` | 0.42 (3.9%) | 0.59 (4.0%) | 1.58 (3.7%) | 4.91 (2.7%) | 10.23 (2.4%) | 1.59 (1.7%) | 1.60 (2.9%) |
| `conv_out_gemm` | 0.40 (3.7%) | 0.56 (3.8%) | 1.58 (3.6%) | 5.11 (2.8%) | 11.93 (2.8%) | 1.59 (1.8%) | 1.60 (2.9%) |
| `attn_out_gemm` | 0.22 (2.1%) | 0.33 (2.3%) | 0.95 (2.2%) | 3.08 (1.7%) | 7.01 (1.7%) | 0.97 (1.1%) | 0.97 (1.7%) |
| `mlp_swiglu` | 0.13 (1.2%) | 0.27 (1.9%) | 1.10 (2.5%) | 5.42 (3.0%) | 12.68 (3.0%) | 1.13 (1.2%) | 1.19 (2.1%) |
| `attn_qk_norm_rope + kv_write` | 0.24 (2.2%) | 0.36 (2.4%) | 1.10 (2.5%) | 4.31 (2.4%) | 10.43 (2.5%) | 1.11 (1.2%) | 1.11 (2.0%) |
| `rms_norm_residual` | 0.26 (2.4%) | 0.27 (1.8%) | 0.63 (1.5%) | 2.50 (1.4%) | 6.59 (1.6%) | 0.67 (0.7%) | 0.63 (1.1%) |
| `conv_kernel` | 0.08 (0.7%) | 0.12 (0.8%) | 0.38 (0.9%) | 3.02 (1.7%) | 5.89 (1.4%) | 0.38 (0.4%) | 0.48 (0.9%) |
| `lm_head` | 1.13 (10.5%) | 1.13 (7.7%) | 1.13 (2.6%) | 1.13 (0.6%) | 1.16 (0.3%) | 1.13 (1.2%) | 1.16 (2.1%) |
| `metadata_prepare` | 0.02 (0.2%) | 0.07 (0.5%) | 0.49 (1.1%) | 1.69 (0.9%) | 2.62 (0.6%) | 0.18 (0.2%) | 0.22 (0.4%) |
| `other_gpu_overhead` | 0.36 (3.3%) | 0.25 (1.7%) | 0.24 (0.6%) | 0.29 (0.2%) | 0.26 (0.1%) | 0.25 (0.3%) | 0.26 (0.5%) |

### Separate Compute, Memory-Traffic, and Launch-Overhead Models

1. **Compute Roofline (Measured cuBLASLt Tensor Core Throughput on RTX 5060 Laptop SM120):**
   - Total linear GEMM FLOPs/token (excl. `lm_head`): `2.071 GFLOP/tok` (`16×(2048×16384 + 8192×2048) + 10×(2048×6144 + 2048×2048) + 6×(2048×2048 + 2×512×2048 + 2048×2048) × 2`).
   - **BF16 Tensor Core plateau (`M >= 256`):** **`30.0–34.8 TFLOP/s`** (`mlp_gate_up` `34.8 TF/s`, `mlp_down` `34.2 TF/s`, `conv_in` `33.0 TF/s`, `proj_2048x2048` `34.3 TF/s`). At `M <= 64`, GEMMs are weight-bandwidth-bound (`266–464 GB/s`, `8–15 TF/s`); `M = 128` is transitional (`15.7–31.4 TF/s`, with a cuBLASLt heuristic cliff on `mlp_down M=128`).
   - **FP8 E4M3 Tensorwide plateau (`M >= 256`, including separate BF16->E4M3 quantization):** **`54.1–67.7 TFLOP/s`** — **`1.85×–2.26×` faster than BF16** (`mlp_gate_up M=512`: `1,150.7 -> 509.6 µs = 2.26×`; `mlp_down M=512`: `541.1 -> 281.5 µs = 1.92×`; `conv_in M=512`: `394.2 -> 197.3 µs = 2.00×`; `proj_2048x2048 M=512`: `152.0 -> 77.4 µs = 1.96×`; `lm_head M=1..64`: `937–994 -> 397–414 µs = 2.36–2.40×`). Note: FP8 `mlp_gate_up M=128` shows a cuBLASLt heuristic #0 collapse (`285.4 µs`, `0.99×` vs `263.4 µs` at `M=256`).
2. **Memory-Traffic & Allocation Model:**
   - For `M <= 64`, weight reads (`2.07 GB` BF16 / `1.04 GB` FP8) dominate (`~6.2 ms` floor at `330 GB/s`).
   - For `M >= 512`, intermediate activation bandwidth (`silu_mul`, `qk_norm+rope`, `residual_rms_norm`, `conv_kernel`, `fp8_quantize`) accounts for `~3.2 ms` (`7.4%`) at `M=512` and `~15.3 ms` (`8.5%`) at `M=2048`.
   - `BufferPool` power-of-two rounding + `64M`-element (`128 MiB`) BF16 pool cap causes severe thrashing above `M=1024`: `36–108` pool misses/step (`1.0–9.1 GiB` dropped/freed per forward pass!) and up to `2.88 GiB` internal fragmentation/step.
3. **Launch-Overhead Model:**
   - ~200 GPU launches per forward pass produce only `0.24–0.36 ms` total inter-kernel gap (`other_gpu_ms`): `3.3%` at `M=32`, `0.6%` at `M=512`, `0.15%` at `M=2048`. Bounded CUDA Graph capture for prefill has an Amdahl ceiling `< 0.3 ms` (`< 0.7%` at `M=512`) and does not justify padding overhead.

## 5. Ranked Prefill Bottleneck Register

| Rank | Bottleneck | Measured Share / Impact | Plausible Improvement Bound | Proposed Experiments |
|---:|---|---|---|---|
| **1** | **Compute-bound BF16 linear GEMMs** (`mlp_gate_up`, `mlp_down`, `conv_in`, `conv_out`, `attn_qkv`, `attn_out`) | **72%–85%** of contiguous prefill (`36.7 ms` of `43.4 ms` at `M=512`; `128.9 ms` of `180.4 ms` at `M=2048`) | **-32% to -46%** on contiguous prefill (`-14 to -20 ms` at `M=512`, `-55 to -75 ms` at `M=2048`) via prefill-calibrated FP8 E4M3 (`1.85–2.26×` Tensor Core speedup) + cuBLASLt autotuning for heuristic cliffs | **M33.1** Prefill-calibrated selective tensorwide FP8 (static vs dynamic scaling); **M33.2** MXFP8 SM120 feasibility & prototype; **M33.3** strict held-out numerical gate |
| **2** | **Scalar fallback `hybrid_ragged_scalar` on chunked, prefix-extension & mixed attention** + low-occupancy `16×16` WMMA FlashAttention | **55.3%** of `c1024+q512` (`50.25 ms` vs `2.71 ms` cold Flash!), **19.3%** of mixed `512+8d` (`10.78 ms`), **+75% chunking tax** (`283.8 ms` vs `161.7 ms` for 1825 tok); `18.4%–29.5%` of `2048–4096` contiguous | **-35% to -50%** on chunked `1825–2048` TTFT (`-100 to -140 ms`); **-15%** on mixed `512+8d`; **2–3×** faster FlashAttention at `M >= 1024` | **M34.2** Tensor Core Paged-Prefix + Ragged FlashAttention kernel covering chunked prefill, prefix extension, and mixed prefill+decode (plus wider-tile FlashAttention) |
| **3** | **Chunking & workload-blind cost model / scheduler** (`predict_prefill_ms` step-jumps, ignores prefix `c`, ignores chunking; power-of-2 chunking splits 1825 into 6 steps; wasted `lm_head` on non-emitting chunks) | **91.7%–93.8% SLO failure** on `long1825_cold_burst_c4/c8` (cost model predicts `167 ms` vs `270–284 ms` actual -> over-admits -> `465 ms` TTFT!); **`+10.9 ms`** pow2 chunking tax + **`3.4–5.7 ms`** wasted non-emitting `lm_head` | **2×–3×** higher SLO-compliant goodput on concurrent cold 1825-tok bursts; **-15 to -45 ms** TTFT from exact non-pow2 + adaptive chunking & skipping non-emitting `lm_head` | **M35.1** Interpretable causal-pair + segment + precision prefill cost model; **M35.2** mixed vs phase-specific execution evaluation; **M35.3** deadline-aware non-pow2 adaptive chunking; **M35.4** separate prefill/mixed online EWMA; skip `lm_head` on non-emitting chunks |
| **4** | **Unbounded per-layer BF16 allocations & BufferPool thrashing** (`64M`-elem cap + pow2 rounding) | **36–108 pool misses/step** (`1.0–9.1 GiB` dropped/freed/step) at `M >= 1120`; `0.4–2.9 GiB` internal fragmentation/step | Zero per-step dynamic allocations/misses, bounded peak activation VRAM (`~32–128 MiB`), lower tail jitter & faster `M >= 1120` prefill | **M34.1** Bounded liveness-reused persistent prefill workspace (`PrefillExecutor`) |
| **5** | **Secondary elementwise & recurrent operators** (unfused 4-kernel QK norm+RoPE+KV write, unfused SwiGLU+FP8 quantize, low-occupancy 8-block `short_conv`, unfused `residual_rms_norm`+FP8 quantize) | **6.8%–8.6%** of prefill (`3.2 ms` at `M=512`, `15.3 ms` at `M=2048`) | **-3% to -6%** end-to-end (`-1.5 to -2.5 ms` at `M=512`, `-6 to -10 ms` at `M=2048`) | **M34.2** Fused multi-token QK norm+RoPE+KV write; fused SwiGLU->FP8 & residual-RMSNorm->FP8 for prefill; token-tiled `short_conv` |
| **6** | **Silent decode-FP8 leakage & monolithic model/runner coupling** | Confirmed `max_abs = 2.00–2.19` silent FP8 leak into `M <= 64` prefill/mixed; `lfm2/mod.rs` (3,671 LoC) & `runner.rs` (2,569 LoC) | Clean execution-phase & precision boundaries enabling safe independent prefill/decode/mixed precision policies | **M32.1–M32.3** Explicit `ExecutionPhase`, separated `PrecisionPolicy`, modular `weights`/`cache`/`prefill_executor` extraction |
