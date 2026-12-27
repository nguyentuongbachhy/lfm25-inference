# Campaign VII — Final Research & Engineering Acceptance Report

**Hardware-Roofline-Driven Inference Optimization (`lfm25-inference`, M49–M60)**

> **M60 Pre-Merge Reconciliation Notice:** This final report has been updated with canonical final-revision M60 evidence (`m60_pre_merge_acceptance_report.md`, binary SHA-256 `9e9f690b648c5c998f099d0254cedae8b93ee4d89a43de080e0fa15da9782e89`). Earlier M57 execution-planning experiments (`3ad4b61`, reverted in `00f72db`), M58 pilot measurements (`1,624`-token prompt), and M59 pre-hardening artifacts (`026d0c1`, `1747d646...`) are explicitly preserved as historical research evidence and superseded here by canonical M60 final-binary measurements.

---

## 1. Executive Summary & Final Verdict

**Pre-Merge Verdict (M60): `GO` (Ready for Owner-Authorized Merge to `main`).**

Campaign VII evolved `lfm25-inference` on **NVIDIA GeForce RTX 5060 Laptop GPU (Blackwell SM120, 8 GiB GDDR7, 32 MiB L2, CUDA 12.8.93)** from a Campaign VI baseline whose W4A16 compressed-prefill paths suffered `+41.5%` to `+73.4%` regressions (and whose RTN W4 policies failed all strict 4K quality gates) into a **hardware-specialized, zero-scratch SM120 W4A16 + native Rust/CUDA GPU GPTQ inference stack**, while retaining Campaign V selective FP8 as production default (note: default runtime behavior is intentionally not bit-identical to `e27ef682` on raw `/v1/completions` and `/api/generate` endpoints due to the M60.5 `<|startoftext|>` BOS tokenization correction).

### Canonical Final-Revision Performance & Memory Summary (4-Block Paired HTTP Serving, 1,825-Token Prompt, Binary `9e9f690b648c...`)

*Medians across 4 Latin-rotated blocks are reported as primary cell values; paired statistical mean effects are explicitly labeled in parentheses (`m60_final_performance_matrix.json`). Formal final-revision TOST equivalence (`±2.5%`, $\alpha = 0.05$) was established for Default FP8 cold 1,825-token TTFT (`[-1.22%, -0.07%]`), but not conclusively established for C1/C8/C16 decode in the 4-block M60 run due to GPU memory-clock variation (`11,001` vs. `12,001 MHz`).*

| Workload / Metric | Frozen Baseline (`e27ef682`, Default FP8) | Final M60 Default FP8 (`B`) | Final M60 `c7_q1_gptq_16_d05` (`Q`, Opt-in) | Final M60 `c7_sens16_gptq_d05` (`S`, Opt-in) | Final M60 `c7_m1_gptq_64` (`M`, Experimental) |
|---|---:|---:|---:|---:|---:|
| **HTTP C=1 TPOT** (median, `m60_final_performance_matrix.json`) | `5.36 ms` | `5.37 ms` | **`4.43 ms` (`-17.14%`)** | **`4.52 ms` (`-16.04%`)** | **`2.81 ms` (`-47.77%`)** |
| **HTTP C=1 Throughput** | `181.2 tok/s` | `180.8 tok/s` | **`218.4 tok/s` (`+20.50%`)** | `215.1 tok/s` (`+19.01%`) | **`340.9 tok/s` (`+88.97%`)** |
| **HTTP C=8 Throughput** | `1,331 tok/s` | `1,320 tok/s` | **`1,434 tok/s` (`+8.51%`)** | `1,413 tok/s` (`+6.51%`) | **`1,641 tok/s` (`+24.02%`)** |
| **HTTP C=16 Aggregate Throughput** | `2,281 tok/s` | `2,280 tok/s` | **`2,565 tok/s` (`+11.13%`)** | `2,526 tok/s` (`+9.45%`) | **`2,843 tok/s` (`+23.70%`)** |
| **HTTP Warm-Prefix TTFT** (1,825-tok cached) | `9.6 ms` | `10.0 ms` | **`8.1 ms` (`-17.77%`)** | **`7.7 ms` (`-20.09%`)** | **`5.7 ms` (`-41.64%`)** |
| **HTTP Cold Prefill TTFT** (1,825-tok exact) | `155.9 ms` | `154.9 ms` *(TOST equiv)* | `162.3 ms` (**`+3.86%`**) | `164.2 ms` (`+5.12%`) | `167.3 ms` (`+7.27%`) |
| **Engine Compressed Prefill `M=33` vs BF16** (`verification/prefill.json`) | `8.64 ms` (ref) | `8.64 ms` | **`8.19 ms` (`-5.2%`)** *(was `+41.5%`)* | — | **`7.67 ms` (`-11.3%`)** *(was `+73.4%`)* |
| **Engine Mixed `B=4 + chunk=32` vs BF16** (`verification/prefill.json`) | `10.59 ms` (ref) | `10.59 ms` | **`9.47 ms` (`-10.6%`)** *(was `+58.5%`)* | — | **`8.44 ms` (`-20.3%`)** *(was `+65.0%`)* |
| **Global BF16 Dequant Scratch (SM120 `M ≤ 1024`)** | `64 MiB` (W4) | `0 B` | **`0 B`** *(64 MiB budgeted fallback at `M>1024`)* | **`0 B`** | **`0 B`** |
| **Exact Resident Weights (`m60_memory_inventory.json`)** | `2,728.25 MiB` (`2,860,775,040 B`) | `2,728.25 MiB` | **`1,953.25 MiB`** (**`-775.00 MiB`**) | **`1,839.75 MiB`** (**`-888.50 MiB`**) | **`1,099.37 MiB`** (**`-1,628.88 MiB`**) |
| **Peak Observed HTTP Serving VRAM** | `6,028 MiB` | `6,030 MiB` | **`5,324 MiB`** *(5,228 MiB `--kv-fp8`)* | **`5,132 MiB`** | **`4,556 MiB`** |
| **Strict 4K Diagnostic Gates (C / D / E)** | PASS / PASS / PASS | PASS / PASS / PASS | **PASS / PASS / PASS (12/12 × 3)** | **PASS / PASS / PASS (12/12 × 3)** | FAIL (`KL=0.0549`) |
| **M60.4 Downstream (MMLU / GSM8K / Full HumanEval / IFEval / WT2 KL)** | Reference | `46.5 / 63 / 54.9 / 67 / 0.0087` | **`46.5 / 66 / 52.4 / 67 / 0.0332`** | `48.0 / 61 / 54.9 / 64 / 0.0345` | `43.5 / 63 / 47.6 / 67 / 0.0953` |

---

## 2. Provenance, Revisions & Binary Identities (`m60/m60_source_and_binary_provenance.json`)

- **Repository / Branch**: `research/hardware-roofline-optimization` (`0` commits behind `origin/main` `e27ef68233c31205353450753f3a5342fb0437a1`; clean fast-forward ancestry, `main` and `stash@{0}` untouched).
- **Frozen Baseline Binary**: `target/baseline/lfm25-inference-e27ef682` (`SHA-256: b9183e19eedce338b7562a712f1df6a486515aa75fa354c1a93f1ae5586017df`).
- **Final Audited Candidate Binary**: `target/release/lfm25-inference` (`SHA-256: 9e9f690b648c5c998f099d0254cedae8b93ee4d89a43de080e0fa15da9782e89`).
- **Model / Config / Tokenizer SHA-256**:
  - `model.safetensors`: `1ba63d9adb03ae43581db0e136e4416febe0441aff7296397bd455fb6017f73a`
  - `config.json`: `15d6157fb6df3f8272e2fe90e18f57727ccf02a125c94469198b0f3281510185`
  - `tokenizer.json`: `df1d8d5ec5d091b460562ffd545e4a5e91d17d4a0db7ebe733be34ed374377bd`
- **Local Gitignored `.w4bin` Artifacts** (reproducible natively in ~19 s via `--calibrate-w4`, never tracked in Git):
  - `c7_q1_gptq_16_d05.w4bin`: `efa60620538753231cc726592ba4b162fd2a61a445d8fd679a2f88b92f90b4be`
  - `c7_sens16_gptq_d05.w4bin`: `27071d28be8970998d0c920015afb88fed341b03455d7e7f2f856712897d3943`
  - `c7_m1_gptq_64.w4bin`: `8661e6afc5be997f94ae6030f418083f110ff7c0ca73bc2151b1c6839133a3c5`

---

## 3. Corrected Roofline, FLOP & Byte-Level Accounting (`m60/m60_roofline_and_flop_accounting.md`, `m60/m60_memory_inventory.json`)

### 3.1 Measured SM120 Ceilings (`verification/hardware.csv`, median of 5 trials)
- Cold DRAM Read / Write / Copy (512 MiB): **`331.93 / 331.43 / 318.20 GB/s`** (analytical bus peak: `384.03 GB/s` at 12,001 MHz P0 / `352.03 GB/s` at 11,001 MHz sustained).
- L2 / Shared Memory Bandwidth: **`1,026.51 GB/s`** / **`3,750.95 GB/s`**.
- BF16 / FP8 E4M3 Tensor Core GEMM (4096³ cuBLASLt): **`34.00 TFLOP/s`** / **`65.78 TFLOP/s`**.
- Kernel Launch / 100-Node CUDA Graph Replay / 64 B H2D: **`6.05 µs`** / **`75.02 µs`** / **`4.55 µs`**.
- **WSL2 Profiler Blocker (Documented, Never Fabricated):** `ncu 2025.1.1` (`LibraryNotLoaded`), `nsys 2024.6.2` (0 GPU rows), and `CUPTI v26` (`CUPTI_ERROR_INVALID_DEVICE`) are blocked on WSL2 WDDM (`KMD 610.62`). All bandwidth efficiency ratios reported below are **effective logical-weight bandwidths** (`logical_bytes / cuda_event_s`), not physical hardware-counter DRAM utilization.

### 3.2 Effective Logical-Bandwidth & Compute Proximity

| Execution Region | Logical Bytes or FLOPs | Measured Performance | Reference Microbenchmark Ceiling | Effective Ratio |
|---|---:|---:|---:|---:|
| SM120 W4A16 GEMV (`16384×2048, g=32, M=1`) | `20.98 MB` | `65 µs` (`321 GB/s` eff.) | `331.9 GB/s` (cold read) | `96.7%` logical-BW ratio |
| SM120 W4A16 MMA (`6144×2048, g=32, M=512`) | `12.88 GFLOP` | `463 µs` (`27.8 TFLOP/s`) | `34.0 TFLOP/s` (BF16 TC) | `81.8%` *(incl. INT4→FP16 dequant)* |
| Paged GQA-4 Attention (BF16 KV, `B=1 C=32768`) | `64.0 MiB` | `218 µs` (`307.9 GB/s` eff.) | `331.9 GB/s` (cold read) | `92.8%` logical-BW ratio |
| Full-Model Decode `Default FP8` (`B=1 C=128`, graph) | `1,820.3 MB` | `5.666 ms` (`321.3 GB/s` eff.) | `331.9 GB/s` | `96.8%` logical-BW ratio *(note L2/KV/clock caveats in M60.2)* |
| Full-Model Decode `c7_q1_gptq_16_d05` (`B=1 C=128`, graph) | `1,410.3 MB` | `4.789 ms` (`294.5 GB/s` eff.) | `331.9 GB/s` | `88.7%` logical-BW ratio |
| Full-Model Decode `c7_m1_gptq_64` (`B=1 C=128`, graph) | `884.1 MB` | `2.958 ms` (`298.9 GB/s` eff.) | `331.9 GB/s` | `90.1%` logical-BW ratio |
| **Pure BF16 Cold Prefill (`L=1,825`, 4 chunks, 1-row `lm_head`)** | **`3.8654 TFLOP` useful** | `154.9–155.9 ms` HTTP (`24.8 TF/s`) | `34.0 TFLOP/s` (`113.69 ms` floor) | `72.9%` *(corrected from erroneous M59 `4.27 TF`)* |

---

## 4. Classification of Outcomes

### Accepted Optimizations (Integrated on Branch)
1. **SM120-Specialized W4A16 Linear Kernels (`kernels/int4_linear.cu`, `src/cuda/kernels/int4_linear.rs`, `src/ops/linear.rs`)**: Spill-free factored GEMV (`M=1,2,4`) + 3-stage `cp.async` + XOR-swizzled `ldmatrix.x4` + `mma.sync.m16n8k16` + in-register FP16 `hfma2` dequantization (`16×64`, `32×64`, `64×64`), `0` spills, beating `dequant + cuBLASLt` on all 216 tested `(N, K, g, M)` cells (`max NRMSE = 0.0083`, `min cosine = 0.999966`), with preserved non-SM120 legacy fallback (`w4_legacy_asym_m{1,2,4}`, `wmma`, threshold 32).
2. **Zero-Scratch Fused W4 Dispatch & W4 Scheduler Cost Model (`src/model/lfm2/operator_dispatch.rs`, `src/scheduler/{cost_model,planner}.rs`)**: Eliminated the `64 MiB` global BF16 dequant scratch on SM120 compressed paths (`M ≤ 1024`), turning `M=33` (`-5.2% / -11.3%`) and mixed `B=4 + chunk=32` (`-10.6% / -20.3%`) faster than BF16 while preserving budgeted `64 MiB` fallback for `M > 1024` or non-SM120.
3. **Native Rust+CUDA Offline Sequential GPU GPTQ & Hardened `.w4bin` Artifacts (`kernels/gptq_quantize.cu`, `src/ops/gptq.rs`, `src/model/{w4_artifact.rs,lfm2/gptq_calibration.rs}`)**: Zero Python/PyTorch runtime dependencies; ~19 s native calibration on RTX 5060; lazy calibration-only PTX load; strict SHA-256 + provenance + finite/FP16-range + non-negative damping validation; atomic VRAM rollback on install error.
4. **Raw Completion BOS Compliance Fix (`src/tokenizer.rs`, `src/server/mod.rs`, M60.5)**: Added `Lfm2Tokenizer::encode_completion_prompt` matching `tokenizer_config.json` (`"add_bos_token": true`), fixing degenerate repetition on Exact BF16/Default FP8 and immediate EOS on W4 GPTQ across `/v1/completions` and `/api/generate` (`0/25` immediate EOS, `25/25` coherent completions across all 6 policies).

### Precision-Policy Final Classifications
- **Production Default:** Campaign V selective FP8 decode + BF16 prefill (M57 execution-planning experiments reverted in `00f72db`; expanded CUDA Graph coverage remains capped at `B ≤ 16` with a 48-entry graph cache; raw completion endpoints intentionally apply the M60.5 BOS fix).
- **Diagnostic Quality Accepted; Experimental Opt-In (`experimental_quality_tradeoff` runtime banner):** `c7_q1_gptq_16_d05` (`4.43 ms` C=1, `2,565 tok/s` C=16, `-775.00 MiB` weights) and `c7_sens16_gptq_d05` (`4.52 ms` C=1, `2,526 tok/s` C=16, `-888.50 MiB` weights) — both passed 12/12 unchanged strict 4K diagnostic gates across C, D, and E, but did not pass all preregistered M60.4 downstream gates (Q1 WikiText-2 KL `0.0332 > 0.025`, some subset NI tests inconclusive, Structured JSON schema `16/20` for both BF16 and Q1 with `14/20` Q1 factual accuracy).
- **Experimental Quality Trade-Off:** `c7_sens15_lmw4_d05` (failed Holdout D `prefill_fullseq worst_seq = +8.31%`), `c7_m1_gptq_64` (`2.81 ms` C=1, `2,843 tok/s` C=16, `-1,628.88 MiB`, `KL = 0.0549 / 0.0953`), and Campaign VI RTN W4 policies.
- **Explicit Hardware & Measurement Disclosures:** Roofline efficiency ratios reflect logical traffic and CUDA-event timings, not physical DRAM counters (`ncu`, `CUPTI`, and GPU `nsys` remain blocked on WSL2 WDDM); non-SM120 physical GPU execution remains unverified; zero global BF16 dequantization scratch applies to supported SM120 fused paths (`M ≤ 1024`, `K % 64 == 0`), while fallback paths retain budgeted `64 MiB` scratch.

### Rejected / Reverted Directions
- Documented in full in [rejected_directions_register.md](rejected_directions_register.md) (10 rejected/reverted directions, including M56 FP8 KV `__half2` attention and M57 execution-planning modifications reverted in `00f72db`).

---

## 5. Next Dominant Bottleneck

1. **Single-request / low-batch decode:** Logical active weight bytes per token (`1,410.3 MB` in `c7_q1_gptq_16_d05` vs `884.1 MB` in `c7_m1_gptq_64`) — closing the quality gap beyond 16 W4 sites (especially on high-entropy Wikipedia text) without increasing active bytes.
2. **Long-token compressed prefill (`M ≥ 256`):** In-register INT4→FP16 dequantization ALU inside `w4_asym_linear_mma_64x64` (`25–28 TFLOP/s` vs `34.0 TFLOP/s` BF16 / `65.8 TFLOP/s` FP8 Tensor Cores).

---

## 6. Exact Reproduction Commands & Complete Artifact Index

```bash
# 1. Locked static, CPU, single-threaded CUDA release tests & binary build
cargo fmt --all -- --check
python3 scripts/check_architecture_boundaries.py
cargo clippy --locked --no-default-features --all-targets -- -D warnings
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --no-default-features --lib
cargo test --locked --release --lib -- --test-threads=1
cargo build --locked --release

# 2. Deterministic Compute Sanitizer (memcheck + racecheck)
TEST_BIN=$(cargo test --locked --release --lib --no-run --message-format=json | python3 -c "import sys, json; bins=[json.loads(l)['executable'] for l in sys.stdin if l.startswith('{') and json.loads(l).get('executable') and json.loads(l).get('profile',{}).get('test')]; print(bins[-1])")
compute-sanitizer --tool memcheck --error-exitcode=1 "$TEST_BIN" ops::linear::tests::m51_sm120_w4_dispatch_boundaries_and_parity --test-threads=1
compute-sanitizer --tool racecheck --error-exitcode=1 "$TEST_BIN" ops::linear::tests::m51_sm120_w4_dispatch_boundaries_and_parity --test-threads=1
compute-sanitizer --tool memcheck --error-exitcode=1 "$TEST_BIN" ops::gptq::tests::m59_gptq_diagonal_hessian_and_two_blocks --test-threads=1
compute-sanitizer --tool racecheck --error-exitcode=1 "$TEST_BIN" ops::gptq::tests::m59_gptq_diagonal_hessian_and_two_blocks --test-threads=1

# 3. Native GPU GPTQ calibration (reproduces c7_q1_gptq_16_d05.w4bin)
./target/release/lfm25-inference \
  --calibrate-w4 docs/campaign_vii/policies/c7_q1_gptq_16_d05.json \
  --w4-calibration-corpus docs/campaign_vii/m54_calibration_corpus.json \
  --w4-calibration-output target/w4_artifacts/c7_q1_gptq_16_d05.w4bin \
  --w4-damp 0.05

# 4. M60 canonical qualification suites
python3 scripts/m60_fetch_and_freeze_datasets.py
cargo test --locked --release --lib m60_raw_completion_eos_audit -- --ignored --nocapture --test-threads=1
cargo test --locked --release --lib m60_dispatch_and_fallback_audit -- --ignored --nocapture --test-threads=1
cargo test --locked --release --lib m60_wikitext2_ppl_eval -- --ignored --nocapture --test-threads=1
python3 scripts/m60_downstream_eval.py
python3 scripts/m60_final_perf_and_soak.py
```

### Complete Campaign VII Evidence Package (`docs/campaign_vii/`)
- **M60 Pre-Merge Qualification (`docs/campaign_vii/m60/`):** [m60_pre_merge_acceptance_report.md](m60/m60_pre_merge_acceptance_report.md), [m60_source_and_binary_provenance.json](m60/m60_source_and_binary_provenance.json), [m60_evidence_reconciliation.md](m60/m60_evidence_reconciliation.md), [m60_roofline_and_flop_accounting.md](m60/m60_roofline_and_flop_accounting.md), [m60_memory_inventory.json](m60/m60_memory_inventory.json), [m60_downstream_preregistration.md](m60/m60_downstream_preregistration.md), [m60_downstream_quality_results.json](m60/m60_downstream_quality_results.json), [m60_raw_completion_analysis.md](m60/m60_raw_completion_analysis.md), [m60_artifact_hygiene_report.md](m60/m60_artifact_hygiene_report.md), [m60_final_performance_matrix.json](m60/m60_final_performance_matrix.json), [m60_stability_report.md](m60/m60_stability_report.md), [m60_integration_readiness.md](m60/m60_integration_readiness.md).
- **M49–M59 Milestone Reports & Evidence:** [m49_hardware_and_baseline_report.md](m49_hardware_and_baseline_report.md), [m50_roofline_and_bottleneck_register.md](m50_roofline_and_bottleneck_register.md), [m51_m53_w4_kernels_and_dispatch_report.md](m51_m53_w4_kernels_and_dispatch_report.md), [m54_m55_quantization_and_pareto_report.md](m54_m55_quantization_and_pareto_report.md), [m56_attention_kv_report.md](m56_attention_kv_report.md), [m57_execution_planning_report.md](m57_execution_planning_report.md) *(historical — reverted in `00f72db`)*, [m58_integrated_qualification_report.md](m58_integrated_qualification_report.md) *(historical pilot)*, [m59_audit_and_remediation_report.md](m59_audit_and_remediation_report.md), [rejected_directions_register.md](rejected_directions_register.md).
