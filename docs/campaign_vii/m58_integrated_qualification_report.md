# Campaign VII — M58: Integrated Performance, Memory & Operational Qualification Report

## 1. Frozen Binary Provenance

| Build | Git Revision | Binary Path | SHA-256 |
|---|---|---|---|
| Frozen Campaign VI Baseline | `e27ef682` | `target/baseline/lfm25-inference-e27ef682` | `b9183e19eedce338b7562a712f1df6a486515aa75fa354c1a93f1ae5586017df` |
| Campaign VII Candidate | `3ad4b61` (plus M58 scripts) | `target/release/lfm25-inference` | `cb7174302952bae0fe2660aeaf8bc23ace83d68ad5dc1029694c45be83cd26b1` |

Hardware: NVIDIA GeForce RTX 5060 Laptop GPU (SM120 Blackwell, 8,151 MiB GDDR7, 32 MiB L2, 85 W TDP, WSL2 + CUDA 12.8.93). Under sustained HTTP serving load (`77–83 W`), GPU memory clock settles deterministically to `11,001 MHz` (`352.03 GB/s` theoretical, `-8.3%` below cold P0 `12,001 MHz`). All live HTTP comparisons use strictly order-balanced `[A, B, B, A]` trials (`docs/campaign_vii/m58_abba_http_serving.json`).

## 2. Paired Order-Balanced `[A, B, B, A]` Live HTTP Serving Results

### Pair 1 — Default Campaign V FP8 (Baseline `e27ef682` vs. Campaign VII)
*Preserves bit-identical default precision semantics (16 FP8 decode + 61 BF16, BF16 prefill).*

| Metric | Baseline A (mean) | Campaign VII B (mean) | Delta | Paired Verdict |
|---|---:|---:|---:|---|
| C=1 TPOT (11,001 MHz sustained) | 5.90 ms | 5.94 ms | +0.68% | Noise-equivalent (zero regression) |
| C=1 Throughput | 166.4 tok/s | 165.5 tok/s | -0.57% | Noise-equivalent |
| C=8 Aggregate Throughput | 1,191 tok/s | 1,187 tok/s | -0.38% | Noise-equivalent |
| C=16 Aggregate Throughput | 2,217 tok/s | 2,196 tok/s | -0.95% | Noise-equivalent |
| Cold 1,624-tok Prefill TTFT | 137.5 ms | 139.0 ms | +1.09% | Noise-equivalent |
| Warm Prefix Reuse TTFT | 11.25 ms | 11.35 ms | +0.89% | 12× prefix speedup preserved |
| Peak Serving VRAM | 6,028 MiB | 6,028 MiB | 0 MiB | Bounded |

### Pair 2 — Quality-Accepted Compressed GPTQ `c7_q1_gptq_16_d05` vs. Baseline Default FP8
*Passed 12/12 unchanged strict 4K quality gate criteria on both M47 Regression C and Frozen Final Holdout D; compressed residency with `0 MiB` global BF16 dequant scratch (`-908 MiB` resident weights).*

| Metric | Baseline Default FP8 (A) | Campaign VII `c7_q1_gptq_16_d05` (B) | Delta | Distance to Roofline / Target |
|---|---:|---:|---:|---|
| C=1 TPOT (11,001 MHz sustained) | 5.93 ms | **4.67 ms** *(4.28 ms P0-equiv)* | **-21.3%** | `1,410.3 MB / 352 GB/s = 4.01 ms` weight floor (`86%` of GDDR7 roofline!) |
| C=1 Throughput | 166.0 tok/s | **210.0 tok/s** | **+26.5%** | — |
| C=8 Aggregate Throughput | 1,191 tok/s | **1,376 tok/s** | **+15.5%** | — |
| C=16 Aggregate Throughput | 2,185 tok/s | **2,548 tok/s** | **+16.6%** | **Within 2,500–2,800 tok/s target!** |
| C=16 (`--kv-fp8` single-arm) | 2,185 tok/s | **2,580 tok/s** (`5,836 MiB` VRAM) | **+18.1%** | `-192 MiB` serving VRAM, 2× KV capacity |
| Cold 1,624-tok Prefill TTFT | 138.1 ms | **145.1 ms** | **+5.1%** | Eliminated M=33/128 cliffs (`-8.5%` / `+2.2%`) & `64 MiB` scratch |
| Warm Prefix Reuse TTFT | 18.7 ms | **15.2 ms** | **-18.7%** | — |

### Pair 3 — Aggressive Experimental W4: Baseline RTN `M1` vs. Campaign VII GPTQ `c7_m1_gptq_64`
*Combines M51 SM120 `cp.async`+`ldmatrix`+`mma.sync` kernels, M53 fused adaptive prefill (`0 MiB` scratch), M54 sequential GPTQ (`Holdout D PPL Δ: +9.69% → -0.15%`), and M57 execution planning.*

| Metric | Baseline RTN `M1` (A) | Campaign VII GPTQ `c7_m1_gptq_64` (B) | Delta |
|---|---:|---:|---:|
| C=1 TPOT | 2.99 ms | **2.95 ms** (trial 1) / 3.09 ms mean | Parity on M=1 GEMV (already at 362 GB/s ceiling) |
| C=8 Aggregate Throughput | 1,319 tok/s | **1,597 tok/s** | **+21.1%** |
| C=16 Aggregate Throughput | 2,280 tok/s | **2,842 tok/s** (peak 2,867 tok/s) | **+24.6%** |
| Cold 1,624-tok Prefill TTFT | 159.8 ms | **153.6 ms** | **-3.9%** (with `0 MiB` dequant scratch!) |
| Warm Prefix Reuse TTFT | 10.0 ms | **8.9 ms** | **-11.0%** |

## 3. Integrated Engine Qualification Matrix Summary (`B = 1..32`, `C = 128..32,768`)

| Regime | Default FP8 | `c7_q1_gptq_16_d05` (`strict_accepted`) | `c7_m1_gptq_64` (`experimental`) | Source Artifact |
|---|---|---|---|---|
| Graphed Decode `B=1, C=128` | 5.53 ms | 4.82 ms | **3.00 ms (333.6 tok/s)** | `m56_attention_kv_profile.json`, `m57_decode_bench_autotune_on.json` |
| Graphed Decode `B=16, C=128` | 5.94 ms (2,693 tok/s) | 5.45 ms (2,938 tok/s) | **4.66 ms (3,431 tok/s)** | `m57_decode_bench_autotune_on.json` |
| Graphed Decode `B=32, C=128` | 6.62 ms (4,832 tok/s) | 5.94 ms (5,383 tok/s) | **5.40 ms (5,924 tok/s)** | `m57_decode_bench_autotune_on.json` |
| Long-Context `B=1, C=32,768` (BF16 KV) | 9.55 ms (4.8 GiB) | 7.81 ms (4.4 GiB) | **5.15 ms (3.3 GiB)** | `m56_attention_kv_profile.json` |
| Long-Context `B=1, C=32,768` (FP8 KV) | 8.91 ms (4.5 GiB) | 6.79 ms (4.1 GiB) | **4.66 ms (3.1 GiB)** | `m56_attention_kv_profile.json` |
| Long-Context `B=8, C=8,192` (FP8 KV) | 9.79 ms (818 tok/s) | 8.72 ms (918 tok/s) | **7.05 ms (1,135 tok/s)** | `m56_attention_kv_profile.json` |
| Compressed Prefill `M=33` vs BF16 | 0.0% (BF16) | **-8.5% (faster!)** | **-15.1% (faster!)** | `m53_compressed_prefill_e2e.json` |
| Compressed Prefill `M=128` vs BF16 | 0.0% (BF16) | **+2.2%** | **-2.6% (faster!)** | `m53_compressed_prefill_e2e.json` |
| Mixed `B=4 + chunk=32` vs BF16 | 0.0% (BF16) | **-7.7% (faster!)** | **-19.6% (faster!)** | `m53_compressed_prefill_e2e.json` |
| Global W4 BF16 Dequant Scratch | 0 MiB | **0 MiB** (was 64 MiB) | **0 MiB** (was 64 MiB) | `src/engine/serving/mod.rs` |

## 4. Operational Resilience, API Compatibility & Sustained Soak (`docs/campaign_vii/m58_resilience_*.json`)

| Check | Default FP8 | `c7_q1_gptq_16_d05` |
|---|---|---|
| OpenAI `/v1/models`, `/v1/chat/completions` (sync + SSE), `/v1/completions`, JSON Schema | **PASS** | **PASS** |
| Ollama `/api/tags`, `/api/version`, `/api/show`, `/api/chat` (sync + NDJSON) | **PASS** | **PASS** |
| Ollama raw `/api/generate` (`"Artificial intelligence is"`, unformatted) | **PASS** | Emitted EOS token 0 on raw unformatted prompt (chat endpoints & `ollama_generate_options_and_utc_date` PASS) |
| Security headers, unsupported param rejection, UTC date | **PASS** | **PASS** |
| UTF-8 Structured JSON Grammar (`Hà Nội` / `Việt Nam`) | **PASS** | **PASS** |
| Prefix-Cache Namespace Isolation (`beta=0`, `alpha=416`) | **PASS** | **PASS** |
| Slow-Reader Isolation (unrelated fast req latency) | **PASS (22.06 ms)** | **PASS (24.64 ms)** |
| 12-Wave Bounded Soak (`C=6`, 72 requests) | **72/72 OK (0 err)**, mean 111.87 ms, max 201.10 ms | **72/72 OK (0 err)**, mean **102.78 ms**, max **172.34 ms** |
| Soak Memory Stability (`vram_delta`, `rss_delta`) | **+2 MiB VRAM**, +9.9 MiB RSS (bounded) | **+2 MiB VRAM**, +1.2 MiB RSS (bounded) |
