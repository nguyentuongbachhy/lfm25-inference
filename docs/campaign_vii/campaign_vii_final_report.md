# Campaign VII — Final Research & Engineering Acceptance Report

**Hardware-Roofline-Driven Inference Optimization (`lfm25-inference`, M49–M59)**

---

## 1. Executive Summary

Campaign VII evolved `lfm25-inference` on **NVIDIA GeForce RTX 5060 Laptop GPU (Blackwell SM120, 8 GiB GDDR7, 32 MiB L2, CUDA 12.8.93)** from a Campaign VI baseline whose W4A16 compressed-prefill paths suffered severe `+41.5%` to `+73.4%` regressions (and whose RTN W4 policies all failed strict 4K quality gates) into a **hardware-specialized, roofline-verified, zero-scratch W4A16 + native GPU GPTQ inference stack** while preserving exact default Campaign V FP8 execution semantics.

### Headline Verified Results (6-Trial Order-Balanced Paired HTTP Serving & 3-Corpus Strict 4K Quality)

| Workload / Metric | Frozen Baseline (`e27ef682`, Default FP8) | Campaign VII Default FP8 | Campaign VII `c7_q1_gptq_16_d05` (Opt-in GPTQ) | Campaign VII `c7_m1_gptq_64` (Experimental) | Baseline RTN `M1` |
|---|---:|---:|---:|---:|---:|
| **HTTP C=1 TPOT** (median, `http_summary.json`) | `5.47 ms` | `5.49 ms` (`+0.47%`, CI spans 0) | **`4.42 ms`** (**`-19.2%`**) | **`2.76 ms`** (**`-49.5%`** vs FP8; `-1.1%` vs RTN M1) | `2.79 ms` |
| **HTTP C=1 Throughput** | `177.6 tok/s` | `176.7 tok/s` (`-0.47%`) | **`219.0 tok/s`** (**`+23.4%`**) | **`346.1 tok/s`** (**`+94.9%`** vs FP8; `+2.4%` vs RTN M1) | `338.5 tok/s` |
| **HTTP C=16 Aggregate Throughput** | `2,354.3 tok/s` | `2,348.3 tok/s` (`-0.25%`) | **`2,616.3 tok/s`** (**`+10.9%`**) | **`2,876.6 tok/s`** (**`+22.2%`** vs FP8; **`+14.2%`** vs RTN M1) | `2,523.8 tok/s` |
| **HTTP Warm-Prefix TTFT** | `10.03 ms` | `10.12 ms` (`+0.78%`) | **`8.23 ms`** (**`-18.4%`**) | **`6.47 ms`** (**`-35.5%`** vs FP8) | `6.43 ms` |
| **HTTP Cold Prefill TTFT** | `158.1 ms` | `158.6 ms` (`+0.33%`) | `168.2 ms` (`+6.8%`) | `173.3 ms` (**`-2.3%`** vs RTN M1) | `177.0 ms` |
| **Engine Compressed Prefill `M=33` vs BF16** (`prefill.json`) | `8.64 ms` (ref) | `8.64 ms` | **`8.19 ms` (`-5.2%`)** *(was `+41.5%`)* | **`7.67 ms` (`-11.3%`)** *(was `+73.4%`)* | — |
| **Engine Mixed `B=4 + chunk=32` vs BF16** (`prefill.json`) | `10.59 ms` (ref) | `10.59 ms` | **`9.47 ms` (`-10.6%`)** *(was `+58.5%`)* | **`8.44 ms` (`-20.3%`)** *(was `+65.0%`)* | — |
| **Engine Compressed Prefill `M=512` vs BF16** (`prefill.json`) | `40.47 ms` (ref) | `40.47 ms` | `44.36 ms` (`+9.6%`) | `47.69 ms` (`+17.8%`) | — |
| **Global BF16 Dequant Scratch (fused paths)** | `64 MiB` (W4) | `0 MiB` | **`0 MiB`** | **`0 MiB`** | `64 MiB` |
| **Model Resident Weights (`decode.json`)** | `2,728.2 MiB` | `2,728.2 MiB` | **`1,953.2 MiB`** (`-28.4%`) | **`1,099.4 MiB`** (`-59.7%`) | `1,099.4 MiB` |
| **Strict 4K Quality: M47 Reg C / Holdout D / Confirm E** | PASS / PASS / PASS | PASS / PASS / PASS | **PASS / PASS / PASS (12/12 × 3)** | FAIL (`KL=0.0549`) | FAIL (`PPL +9.7%`) |

---

## 2. Provenance, Revisions & Binary Identities

- **Repository / Branch**: `research/hardware-roofline-optimization` (branched from `origin/main` `e27ef68233c31205353450753f3a5342fb0437a1`; `main` untouched).
- **Frozen Baseline Binary**: `target/baseline/lfm25-inference-e27ef682` (`SHA-256: b9183e19eedce338b7562a712f1df6a486515aa75fa354c1a93f1ae5586017df`).
- **Final Audited Binary**: `target/release/lfm25-inference` (`SHA-256: b826f966249b7c86baec692c86f8fcc48f14754115ce9db4d61411013a14c049`).
- **Model / Config / Tokenizer SHA-256**:
  - `model.safetensors`: `1ba63d9adb03ae43581db0e136e4416febe0441aff7296397bd455fb6017f73a`
  - `config.json`: `15d6157fb6df3f8272e2fe90e18f57727ccf02a125c94469198b0f3281510185`
  - `tokenizer.json`: `df1d8d5ec5d091b460562ffd545e4a5e91d17d4a0db7ebe733be34ed374377bd`
- **Tracked `.w4bin` Artifact SHA-256s** (reproducible natively via `--calibrate-w4`):
  - `c7_q1_gptq_16_d05.w4bin`: `efa60620538753231cc726592ba4b162fd2a61a445d8fd679a2f88b92f90b4be`
  - `c7_m1_gptq_64.w4bin`: `8661e6afc5be997f94ae6030f418083f110ff7c0ca73bc2151b1c6839133a3c5`
- **Strictly Disjoint Quality Corpora (0 shared 10-word shingles across all 5 splits)**:
  - Calibration A (`docs/campaign_vii/m54_calibration_corpus.json`): 13,801 tokens (`sha256=1aa4c4d7eee5...`).
  - Dev Split B (`docs/campaign_vi/m41_datasets.json`): site-sensitivity screening only.
  - M47 Regression C (`docs/campaign_vi/m47_independent_4k_corpus.json`): regression evidence (4,224 scored tokens).
  - Frozen Final Holdout D (`docs/campaign_vii/m54_final_holdout_4k_corpus.json`): one-shot holdout (4,224 scored tokens, `sha256=4e2bbc7ea0dc...`, needle `COBALT-FALCON-7392`).
  - Independent Confirmation Set E (`docs/campaign_vii/m59_holdout_e.json`, `m59_preregistration.md`): additional preregistered falsification corpus (4,000+ scored tokens, needle `ORCHID-PEBBLE-5813`).

---

## 3. Measured SM120 Hardware Roofline vs. Achieved Performance

### 3.1 Measured Hardware Ceilings (`docs/campaign_vii/verification/hardware.csv`, median of 5 trials via `scripts/m49_probe.cu`)

| Hardware Primitive | Measured Limit | Classification |
|---|---:|---|
| Cold DRAM Read Bandwidth | `331.93 GB/s` | Measured (CUDA event, 512 MiB) |
| Cold DRAM Write Bandwidth | `331.43 GB/s` | Measured (CUDA event, 512 MiB) |
| Cold DRAM Copy Bandwidth | `318.20 GB/s` | Measured (CUDA event, 512 MiB) |
| Sustained DRAM Theoretical Ceiling (11,001 MHz, 128-bit GDDR7) | `352.03 GB/s` | Analytical (power-limited P-state under 80 W load) |
| L2 Cache Bandwidth | `1,026.51 GB/s` | Measured (L2-resident probe) |
| Shared Memory Bandwidth | `3,750.95 GB/s` | Measured |
| BF16 Tensor Core GEMM Ceiling (cuBLASLt) | `34.00 TFLOP/s` | Measured (4096³) |
| FP8 E4M3 Tensor Core GEMM Ceiling (cuBLASLt) | `65.78 TFLOP/s` | Measured (4096³) |
| Single Kernel Launch Latency | `6.05 µs` GPU / `3.36 µs` CPU submit | Measured |
| 100-Kernel CUDA Graph Replay | `75.02 µs` GPU / `42.41 µs` CPU submit | Measured (`0.75 µs/kernel`) |
| 64 B H2D / D2H Transfer | `4.55 µs` / `4.42 µs` | Measured |
| 16 MiB H2D / D2H Transfer | `25.64 GB/s` / `26.57 GB/s` | Measured |

> **Hardware-Counter Limitation (Documented, Never Fabricated)**: On this Windows 11 + WSL2 WDDM host (`KMD 610.62`), `ncu 2025.1.1.0` fails with `LibraryNotLoaded`, `nsys 2024.6.2` captures zero CUDA kernel/memory trace rows, and `CUPTI v26` returns `CUPTI_ERROR_INVALID_DEVICE` (`docs/campaign_vii/verification/{ncu,nsys,cupti}.txt`). All rooflines below therefore compare **CUDA-event wall timings** against **exact logical byte/FLOP accounting** and **cold-DRAM / Tensor Core microbenchmark ceilings**.

### 3.2 Distance to Hardware Roofline (Measured Results)

| Execution Region / Policy | Logical Traffic or FLOPs | Measured Performance | Hardware Ceiling | % of Measured Roofline |
|---|---:|---:|---:|---:|
| **SM120 W4A16 GEMV (`N=16384, K=2048, g=32, M=1`)** | `20.98 MB` | `65 µs` (`321 GB/s`) | `331.9 GB/s` (cold read) | **`96.7%`** |
| **SM120 W4A16 GEMV (`N=2048, K=8192, g=32, M=1`)** | `10.50 MB` | `33 µs` (`316 GB/s`) | `331.9 GB/s` (cold read) | **`95.2%`** |
| **SM120 W4A16 GEMV (`N=6144, K=2048, g=32, M=1`)** | `7.87 MB` | `25 µs` (`311 GB/s`) | `331.9 GB/s` (cold read) | **`93.7%`** |
| **SM120 W4A16 MMA (`N=6144, K=2048, g=32, M=512`)** | `12.88 GFLOP` | `463 µs` (`27.8 TFLOP/s`) | `34.0 TFLOP/s` (BF16 TC) | **`81.8%`** *(includes in-register INT4→FP16 dequant)* |
| **SM120 W4A16 MMA (`N=16384, K=2048, g=32, M=128`)** | `8.59 GFLOP` | `330 µs` (`26.0 TFLOP/s`) | `34.0 TFLOP/s` (BF16 TC) | **`76.5%`** |
| **Paged GQA-4 Attention (BF16 KV, `B=1 C=32768`)** | `64.0 MiB` | `218 µs` (`307.9 GB/s`) | `331.9 GB/s` (cold read) | **`92.8%`** |
| **Paged GQA-4 Attention (FP8 KV, `B=1 C=32768`)** | `34.0 MiB` | `189.6 µs` (`188.1 GB/s`) | `331.9 GB/s` (dequant/ALU-limited) | `56.7%` (`-13%` to `-27%` latency vs BF16 KV) |
| **Full-Model Engine Decode `Default FP8` (`B=1, C=128`, graphed)** | `1,820.3 MB` | `5.666 ms` (`321.3 GB/s` eff.) | `331.9 GB/s` | **`96.8%`** *(near physical ceiling)* |
| **Full-Model Engine Decode `c7_q1_gptq_16_d05` (`B=1, C=128`, graphed)** | `1,410.3 MB` | `4.789 ms` (`294.5 GB/s` eff.) | `331.9 GB/s` | **`88.7%`** |
| **Full-Model Engine Decode `c7_m1_gptq_64` (`B=1, C=128`, graphed)** | `884.1 MB` | `2.958 ms` (`298.9 GB/s` eff.) | `331.9 GB/s` | **`90.1%`** |

---

## 4. Target Assessment (Recalculated Against Actual SM120 Limits)

| Research Target | Campaign VII Target | Measured Result | Status & Roofline Context |
|---|---:|---:|---|
| Default FP8 C=1 TPOT | `≤ 5.2 ms` | `5.47–5.49 ms` HTTP (`5.67 ms` sustained engine) | **Roofline-limited**: `1,820.3 MB / 331.9 GB/s = 5.48 ms` cold-DRAM floor at sustained 11,001 MHz (`96.8%` of measured roofline). Unreachable without reducing active weight bytes. |
| Quality-accepted compressed C=1 TPOT | **`≤ 4.5 ms`** | **`4.42 ms` HTTP** (`c7_q1_gptq_16_d05`) | **ACHIEVED** (`-19.2%` vs Default FP8; passes all 12/12 strict 4K criteria across C, D, and E). |
| Experimental aggressive W4 C=1 TPOT | `≤ 2.6 ms` | `2.76 ms` HTTP (`2.96 ms` sustained engine) | **Near roofline**: `884.1 MB / 331.9 GB/s = 2.66 ms` weight floor alone (excluding KV, activations, norms, conv, launch overhead). |
| Default C=16 throughput | `2,500–2,800 tok/s` | `2,348 tok/s` Default FP8; **`2,616 tok/s`** `c7_q1_gptq_16_d05`; **`2,877 tok/s`** `c7_m1_gptq_64` | Default FP8 sits at `2,560 tok/s` engine / `2,348 tok/s` HTTP; `c7_q1_gptq_16_d05` achieves **`2,616 tok/s`** HTTP (`2,954 tok/s` engine) inside target. |
| Compressed prefill `M=33` regression | **`≤ +5%`** | **`-5.2%` (`Q1`) / `-11.3%` (`M1`)** | **EXCEEDED** (now *faster* than BF16 prefill; eliminated `+41.5% / +73.4%` cliffs). |
| Compressed prefill `M=512` regression | `≤ +5%` | `+9.6%` (`Q1`) / `+17.8%` (`M1`) | **Partially met / compute-roofline-bounded**: fused W4 MMA sustains `25.3–27.8 TFLOP/s` vs `34.0 TFLOP/s` BF16 cuBLASLt (`~78–82%` of BF16 TC ceiling due to in-register INT4→FP16 dequant ALU); beats dequant+cuBLASLt on every single shape while keeping `0 MiB` scratch. |
| Global BF16 dequant scratch on fused paths | **`0 MiB`** | **`0 MiB`** | **ACHIEVED** (eliminated `64 MiB` global scratch buffer). |
| BF16 cold TTFT, 1,825 prompt tokens | `≤ 120 ms` | `158.1–158.6 ms` (pure BF16) | **Roofline-infeasible in pure BF16**: `4.27 TFLOPs / 34.0 TFLOP/s = 125.6 ms` linear-GEMM-only floor. (Campaign V opt-in `MXFP8-all` remains available at `75.5 ms`.) |

---

## 5. Classification of Outcomes

### Accepted Optimizations (Integrated in Production Code)
1. **SM120-Specialized W4A16 Kernels (`kernels/int4_linear.cu`, `src/cuda/kernels/int4_linear.rs`, `src/ops/linear.rs`)**:
   - Spill-free factored GEMV (`M=1,2,4` with small-N specializations) hitting `311–321 GB/s` (`94–97%` of cold-DRAM roofline).
   - 3-stage `cp.async` + XOR-swizzled `ldmatrix.x4` + `mma.sync.m16n8k16` + in-register FP16 `hfma2` dequantization (`16×64`, `32×64`, `64×64`), `0` local-memory spills, hitting `25–28 TFLOP/s` and beating `dequant + cuBLASLt` on all 216 tested `(N, K, g, M)` cells (`max NRMSE = 0.0083`, `min cosine = 0.999966`).
   - Preserved legacy non-SM120 fallback (`w4_legacy_asym_m{1,2,4}`, `wmma`, threshold 32).
2. **Zero-Scratch Fused W4 Dispatch & W4 Scheduler Cost Model (`src/model/lfm2/operator_dispatch.rs`, `src/scheduler/{cost_model,planner}.rs`)**:
   - Eliminated the `64 MiB` global BF16 dequantization scratch on fused compressed paths (`0 MiB`), eliminating `M=33` and mixed `B=4 + chunk=32` regressions completely (`-5.2%` to `-20.3%` faster than BF16).
   - Calibrated W4 prefill/decode cost curves in `HardwareCostModel` (with exact BF16 identity preserved for `RetainBf16Reference`).
3. **Native Rust+CUDA Offline Sequential GPU GPTQ & `.w4bin` Artifacts (`kernels/gptq_quantize.cu`, `src/ops/gptq.rs`, `src/model/{w4_artifact.rs,lfm2/gptq_calibration.rs}`)**:
   - Zero Python/PyTorch runtime dependencies; calibrates 16 W4 sites over 13,801 tokens in ~19 s on RTX 5060.
   - Blocked GPU Cholesky + inverse + 128-col GPTQ with `damp=0.05` and 16-point Hessian-weighted MSE clipping; lazy calibration-only PTX loading; SHA-256 corpus & artifact provenance + finite/FP16-overflow validation + atomic BF16 release on install.

### Strictly Verified Opt-In Compressed Policies (Conservative Runtime Governance)
- **`docs/campaign_vii/policies/c7_q1_gptq_16_d05.json`** (`16 W4 g=32 + 9 FP8 + 52 BF16`, `1,410.3 MB/step`, `1,953.2 MiB` resident) and **`docs/campaign_vii/policies/c7_sens16_gptq_d05.json`** (`16 W4 + 7 FP8`, `1,425.5 MB/step`) both **PASSED all 12/12 unchanged strict 4K quality criteria across THREE completely disjoint 4K+ corpora** (M47 Regression C, Frozen Holdout D, and Independent Confirmation Set E), with `c7_q1_gptq_16_d05` delivering **`4.42 ms` C=1 TPOT (`-19.2%`)** and **`2,616 tok/s` C=16 (`+10.9%`)** with `0` errors across 72/72 resilience soak requests (`+2 MiB` VRAM delta).
- Per M59 governance hardening (`00f72db`), default execution remains unchanged **Campaign V FP8 decode + BF16 prefill** unless `--w4-policy` and `--w4-weights` are explicitly provided, and runtime startup always prints a conservative warning banner rather than trusting external JSON self-certification.

### Experimental Optimizations (Explicitly Opt-In, Non-Passing Strict 4K)
- **`docs/campaign_vii/policies/c7_m1_gptq_64.json`** (`64 W4 + 1 FP8`, `884.1 MB/step`, `1,099.4 MiB` resident): delivers `2.76 ms` HTTP C=1 TPOT (`346.1 tok/s`) and `2,877 tok/s` C=16 (`+14.2%` vs RTN `M1`), and dramatically improves quality over RTN `M1` (Holdout D PPL `+9.69% → -0.15%`, 2K/4K needle PASS, 4/4 JSON), but mean KL (`0.0549 > 0.025`) remains above strict 4K bounds.
- **`docs/campaign_vii/policies/c7_sens15_lmw4_d05.json`**: retained experimental (tighter worst-sequence margin on D; excluded from Set E confirmation).

### Rejected Hypotheses
- Documented in full in [rejected_directions_register.md](file:///home/hyy4hc/source/lfm25-inference/docs/campaign_vii/rejected_directions_register.md) (10 rejected/reverted directions: factored `A×Q` MMA, BF16 metadata truncation, wider CTA tiles, W4 split-K reduction buffer, AWQ norm folding, W3/W6 formats, promoting `M1`, M56 FP8 KV `__half2` attention rewrite, M57 execution-planning changes on default FP8, and pure-BF16 ≤120 ms cold prefill).

### Unverified Assumptions & Remaining Limitations
- **WSL2 Hardware Counters**: L2 hit rate, DRAM sector amplification, warp stall reasons, and Tensor Core pipe utilization cannot be directly read via `ncu`/`CUPTI` on this WSL2 WDDM host; validating physical DRAM sector ratios on bare-metal Linux remains future work.
- **Narrow Synthetic Confirmation Corpora**: Although `c7_q1_gptq_16_d05` passed all 12/12 strict 4K criteria across three disjoint corpora (C, D, E; >12,600 scored tokens), general downstream benchmark suites (MMLU, GSM8K, HumanEval, multilingual QA) were not run; additionally, M58 noted an EOS emission on one unformatted raw `/api/generate` prompt (`"Artificial intelligence is"`) under `c7_q1_gptq_16_d05`.
- **Single-GPU Power/Thermal Throttling**: Under sustained ~80 W load, RTX 5060 Laptop shifts `memclk` `12,001 → 11,001 MHz` (`-8.3%`), requiring order-balanced paired trials for all comparisons.

---

## 6. Next Dominant Bottleneck

With Default FP8 (`96.8%` of cold-DRAM roofline), W4A16 GEMV (`94–97%`), and BF16 KV paged attention (`93%`) all operating near the RTX 5060 Laptop's `331.9 GB/s` cold-DRAM ceiling:
1. **For single-request / low-batch decode**: The dominant remaining bottleneck is **logical active weight bytes per token** (`1,410.3 MB` in `c7_q1_gptq_16_d05` vs `884.1 MB` in `c7_m1_gptq_64`) — closing the quality gap between 16-site and 32–48-site W4 (e.g., via higher-order/outlier-preserving W4 or native SM120 FP4/NVFP4 when toolchain/scale support matures) is the highest-leverage lever.
2. **For long-token compressed prefill (`M ≥ 256`)**: The dominant bottleneck is **in-register INT4→FP16 dequantization ALU overhead** inside `w4_asym_linear_mma_64x64` (`25–28 TFLOP/s` vs `34 TFLOP/s` BF16 / `65.8 TFLOP/s` FP8 Tensor Cores). On SM120, pairing W4 decode with MXFP8/FP8 Tensor Core prefill (or hardware-native FP4 MMA when supported) is the only path past the 34 TFLOP/s BF16 wall.

---

## 7. Exact Reproduction Commands & Artifact Index

```bash
# 1. Static & CPU gates
cargo fmt --all -- --check
python3 scripts/check_architecture_boundaries.py
cargo clippy --no-default-features --all-targets -- -D warnings
cargo clippy --all-targets -- -D warnings
cargo test --no-default-features --lib

# 2. Full CUDA release unit tests (STRICTLY --test-threads=1 on WSL2) & release binary
cargo test --release --lib -- --test-threads=1
cargo build --release

# 3. Compute Sanitizer (memcheck + racecheck on W4 SM120 and GPTQ kernels)
TEST_BIN=$(ls -t target/release/deps/lfm25_inference-* | grep -v '\.d$' | head -n 1)
compute-sanitizer --tool memcheck --error-exitcode=1 "$TEST_BIN" ops::linear::tests::m51_sm120_w4_dispatch_boundaries_and_parity --test-threads=1
compute-sanitizer --tool racecheck --error-exitcode=1 "$TEST_BIN" ops::linear::tests::m51_sm120_w4_dispatch_boundaries_and_parity --test-threads=1
compute-sanitizer --tool memcheck --error-exitcode=1 "$TEST_BIN" ops::gptq::tests::m59_gptq_diagonal_hessian_and_two_blocks --test-threads=1
compute-sanitizer --tool racecheck --error-exitcode=1 "$TEST_BIN" ops::gptq::tests::m59_gptq_diagonal_hessian_and_two_blocks --test-threads=1

# 4. Native GPU GPTQ calibration (reproduces c7_q1_gptq_16_d05.w4bin)
./target/release/lfm25-inference \
  --calibrate-w4 docs/campaign_vii/policies/c7_q1_gptq_16_d05.json \
  --w4-calibration-corpus docs/campaign_vii/m54_calibration_corpus.json \
  --w4-calibration-output target/w4_artifacts/c7_q1_gptq_16_d05.w4bin \
  --w4-damp 0.05

# 5. Independent quality confirmation (Set E) and paired HTTP serving
cargo test --release --lib m59_confirm_frozen_e -- --ignored --nocapture --test-threads=1
python3 scripts/m59_serving.py
```

### Complete Campaign VII Evidence Package (`docs/campaign_vii/`)
- **M49–M50**: `m49_hardware_and_baseline_report.md`, `m49_hardware_profile.json`, `m49_baseline_m39_inventory.json`, `m49_baseline_http.json`, `m50_roofline_and_bottleneck_register.md`, `m50_w4_baseline_matrix.json`, `verification/hardware.csv`
- **M51–M53**: `m51_m53_w4_kernels_and_dispatch_report.md`, `m53_compressed_prefill_e2e.json`, `m53_engine_decode_e2e.json`, `verification/linear.json`, `verification/prefill.json`, `verification/ptxas.txt`
- **M54–M55**: `m54_m55_quantization_and_pareto_report.md`, `m54_calibration_corpus.json`, `m54_final_holdout_4k_corpus.json`, `m54_gptq_site_sensitivity.json`, `m54_candidate_screening_m47_reg.json`, `m54_3_refined_screening_m47_reg.json`, `m55_final_holdout_d_quality.json`, `policies/*.json`
- **M56–M57**: `m56_attention_kv_report.md`, `m56_attention_kv_profile.json`, `verification/m56_long_context_attention_profile.log`, `m57_execution_planning_report.md`, `m57_decode_bench_autotune_{off,on}.json`, `verification/decode.json`
- **M58–M59**: `m58_integrated_qualification_report.md`, `m58_abba_http_serving.json`, `m58_resilience_{default_fp8,c7_q1_gptq}.json`, `m59_preregistration.md`, `m59_holdout_e.json`, `verification/m59_confirmation_e.json`, `verification/http_summary.json`, `verification/sanitizer_{w4,gptq}_{memcheck,racecheck}.log`, `m59_audit_and_remediation_report.md`, `rejected_directions_register.md`, `campaign_vii_final_report.md`
