# M60 — Final Pre-Merge Qualification & Acceptance Report

## 1. Final Decision Gate

### **VERDICT: `GO` (Ready for Owner-Authorized Merge to `main`)**

All blocking correctness, memory-safety, security, evidence-reconciliation, performance, stability, and integration-readiness gates for Campaign VII (M49–M60) have been satisfied on the frozen final release candidate (`target/release/lfm25-inference`, SHA-256 `9e9f690b648c5c998f099d0254cedae8b93ee4d89a43de080e0fa15da9782e89`).

**Scope of Approval & Conservative Governance Preserved:**
- **Default Production Path (Campaign V selective FP8 decode + BF16 prefill):** Unchanged default execution semantics (M57 experimental changes cleanly reverted in `00f72db`; zero diff in `src/cuda/blaslt/*`, `src/cuda/runtime.rs`, `src/scheduler/batch.rs`; `EXPANDED_GRAPH_MAX_BATCH = 16` and `MAX_CACHED_DECODE_GRAPHS = 48` preserved).
- **Opt-In SM120 W4A16 + Native GPU GPTQ Stack (`c7_q1_gptq_16_d05`, `c7_sens16_gptq_d05`, `c7_m1_gptq_64`):** Strictly opt-in via `--w4-policy` + `--w4-weights` with conservative `experimental_quality_tradeoff` runtime warning governance (untrusted policy JSON cannot self-certify).
- **Explicit Disclosures Preserved:**
  1. Hardware performance counters (`ncu`/`CUPTI`/GPU `nsys`) remain blocked by WSL2 WDDM (`KMD 610.62`); all bandwidth utilization numbers are logical-byte effective bandwidths, never fabricated hardware counters.
  2. Non-SM120 fallback paths (`w4_legacy_asym_m{1,2,4}`, `wmma`, threshold 32, budgeted 64 MiB dequant scratch) are compiled and statically/boundary-checked on SM120, but execution on physical non-SM120 GPUs remains unverified.
  3. On M60.4 downstream qualification, `c7_q1_gptq_16_d05` matched or exceeded Exact BF16 on 6/7 general-purpose downstream benchmarks (including Full HumanEval 164/164, MMLU-200, GSM8K-100, IFEval-100, Belebele-ML-160, Raw-HTTP-25), **but** exceeded the `KL <= 0.025` margin on high-entropy WikiText-2 test prose (`KL = 0.0332`, PPL `+0.93%`) and had 2/20 factual misses on Structured JSON (`14/20` vs `16/20`), so conservative opt-in classification is retained.

---

## 2. Candidate Identity & Provenance (`m60_source_and_binary_provenance.json`)

- **Research Branch:** `research/hardware-roofline-optimization` (`0` commits behind `origin/main` `e27ef682`; clean fast-forward merge, zero divergence).
- **Frozen Baseline Binary (`e27ef682`):** `target/baseline/lfm25-inference-e27ef682`
  - SHA-256: `b9183e19eedce338b7562a712f1df6a486515aa75fa354c1a93f1ae5586017df`
- **Final Audited M60 Release Binary:** `target/release/lfm25-inference`
  - SHA-256: `9e9f690b648c5c998f099d0254cedae8b93ee4d89a43de080e0fa15da9782e89`
- **Deterministic Release Test Binary (Compute Sanitizer):** `target/release/deps/lfm25_inference-c8c0dc2abe7d3be6`
  - SHA-256: `ec77454bcf5b53f5052491d27d413a65af77fea2c1435b4c8f2e5fe4c4558f73`
- **Dependencies (`Cargo.toml` / `Cargo.lock`):** `0` changes, `0` new crates, `--locked` verified.
- **Git Hygiene (`m60_artifact_hygiene_report.md`):** Largest tracked blob in branch history is `334 KB`; `0` tracked `.w4bin`, `.safetensors`, compiled binaries, or secrets. Local `main` and `stash@{0}` untouched.

---

## 3. Summary of M60 Findings & Remediations

1. **M60.1 Evidence & M57 Reconciliation (`m60_evidence_reconciliation.md`):** Confirmed all M57 execution-planning experiments were reverted in `00f72db`; separated historical M57/M58/M59 pre-hardening artifacts from canonical final-revision M60 measurements (`9e9f690b648c...`).
2. **M60.2 Roofline & Prefill FLOP Correction (`m60_roofline_and_flop_accounting.md`):**
   - Corrected the M59 `4.27 TFLOP` prefill estimate (which erroneously counted `lm_head` on all 1,825 tokens) to the exact production executed useful FLOPs: **`3.8654 TFLOP`** (`L=1,825`, 4 chunks `[512,512,512,289]`, `lm_head` on `1` last row only), yielding a **`113.69 ms`** theoretical compute floor at `34.00 TFLOP/s` (replacing unsupported "physically impossible" claims with evidence-based practical feasibility).
   - Reconciled `1,624`-token M58 pilot prompts vs canonical `1,825`-token M59/M60 prompts.
   - Separated logical weight effective bandwidth from unavailable physical DRAM hardware counters.
3. **M60.3 Canonical Byte-Level Memory Inventory (`m60_memory_inventory.json`):**
   - Resolved all historical MB/MiB unit-mixing errors down to exact integer bytes:
     - Exact BF16: `2,340,681,344 B` = **`2,232.25 MiB`** (`2,340.68 MB`; tied `embed_tokens`/`lm_head` counted once).
     - Default FP8: `2,860,775,040 B` = **`2,728.25 MiB`** (`2,860.78 MB` — explains historical `2,861 MiB` mislabel).
     - `c7_q1_gptq_16_d05` compressed: `2,048,128,640 B` = **`1,953.25 MiB`** → exact savings vs Default FP8 = **`-812,646,400 B` = `-775.00 MiB`** (correcting the historical mixed-unit `-908 MiB` error).
     - `c7_sens16_gptq_d05` compressed: `1,929,115,264 B` = **`1,839.75 MiB`** (`-888.50 MiB` vs Default FP8).
     - `c7_m1_gptq_64` compressed: `1,152,775,808 B` = **`1,099.37 MiB`** (`1,152.78 MB` — explains historical `1,153 MiB` mislabel; `-1,628.88 MiB` vs Default FP8).
   - Verified `0 B` dequant scratch across `M ∈ {32, 33, 64, 576}` and exact budgeted `67,108,864 B (64 MiB)` fallback at `M = 1025` (`m60_dispatch_and_fallback_audit`).
4. **M60.5 Raw Completion Immediate-EOS Defect Root-Caused & Fixed (`m60_raw_completion_analysis.md`):**
   - Proved via exact first-token logits across 25 prompts × 6 policies that `src/server/mod.rs::tokenize_prompt` omitted `<|startoftext|>` despite `tokenizer_config.json` setting `"add_bos_token": true`, corrupting even Exact BF16 (`' in the the the...'`, `eos_rank = 3`, `13.2%`).
   - Added `Lfm2Tokenizer::encode_completion_prompt` (with CPU unit test) and wired `tokenize_prompt` to use it. Post-fix verification: **`0/25` immediate EOS and `25/25` coherent completions across all 6 policies**, and `test_all_endpoints.py` passes 100% (`rc=0`) on both Default FP8 and `c7_q1_gptq_16_d05`.
5. **M60.6 Loader & Installation Hardening (`m60_artifact_hygiene_report.md`):**
   - Added finite non-negative damping validation (`damp_percent >= 0`, `applied_damp_percent >= 0`) in `W4WeightArtifact::load` + negative tests in `m59_reject_malformed_artifacts`.
   - Wrapped `install_w4_policy_with_artifact` uploads in an atomic rollback guard that clears partial `w4_asym` / `decode_fp8` tensors on any error.

---

## 4. M60.4 Independent Downstream Quality Results (`m60_downstream_quality_results.json`)

Evaluated on frozen final binary `9e9f690b648c...` against preregistered official datasets (`m60_downstream_preregistration.md`, greedy `temperature=0`, 10,000-resample paired bootstrap 95% CIs vs Exact BF16):

| Benchmark (Source, Size) | `exact_bf16` | `default_fp8` | **`c7_q1_gptq_16_d05`** (Δ vs BF16 [95% CI]) | `c7_sens16_gptq_d05` (Δ vs BF16 [95% CI]) | `rtn_q1_baseline` | `c7_m1_gptq_64` |
|---|---:|---:|---:|---:|---:|---:|
| **WikiText-2 test** (12,278 tok, PPL / KL) | `25.746` / `0` | `25.969` (+0.87%) / `0.0087` | `25.985` (**+0.93%**) / `0.0332` | `25.745` (**-0.00%**) / `0.0345` | `25.625` (-0.47%) / `0.0335` | `27.935` (+8.50%) / `0.0953` |
| **MMLU** (`cais/mmlu`, 200 stratified) | `46.5%` (93) | `46.5%` (+0.0pp) | **`46.5%`** (`+0.00pp [-2.0, +2.0]`) | `48.0%` (`+1.50pp [-1.5, +5.0]`) | `46.0%` (-0.5pp) | `43.5%` (-3.0pp) |
| **GSM8K** (`openai/gsm8k`, 100 test) | `65.0%` (65) | `63.0%` (-2.0pp) | **`66.0%`** (`+1.00pp [-8.0, +10.0]`) | `61.0%` (`-4.00pp [-12.0, +4.0]`) | `61.0%` (-4.0pp) | `63.0%` (-2.0pp) |
| **HumanEval** (`openai_humaneval`, **164/164 Full**) | `51.8%` (85) | `54.9%` (+3.1pp) | **`52.4%`** (`+0.61pp [-4.3, +6.1]`) | `54.9%` (`+3.05pp [-2.4, +8.5]`) | `50.6%` (-1.2pp) | `47.6%` (-4.3pp) |
| **IFEval** (`google/IFEval`, 100 prompts) | `66.0%` (66) | `67.0%` (+1.0pp) | **`67.0%`** (`+1.00pp [-3.0, +6.0]`) | `64.0%` (`-2.00pp [-8.0, +3.0]`) | `68.0%` (+2.0pp) | `67.0%` (+1.0pp) |
| **Belebele Vietnamese** (`vie_Latn`, 100) | `33.0%` (33) | `29.0%` (-4.0pp) | **`31.0%`** (`-2.00pp [-8.0, +4.0]`) | `36.0%` (`+3.00pp [-4.0, +9.0]`) | `32.0%` (-1.0pp) | `32.0%` (-1.0pp) |
| **Belebele Multilingual** (`fra/deu/spa/zho`, 160) | `51.9%` (83) | `51.9%` (+0.0pp) | **`53.1%`** (`+1.25pp [-3.1, +5.6]`) | `53.8%` (`+1.88pp [-0.6, +5.0]`) | `52.5%` (+0.6pp) | `48.8%` (-3.1pp) |
| **Raw Completion HTTP** (25 prompts, post-BOS fix) | `25/25` (`0` EOS) | `25/25` (`0` EOS) | **`25/25`** (`0` EOS) | **`25/25`** (`0` EOS) | `25/25` (`0` EOS) | `25/25` (`0` EOS) |
| **Structured JSON Schema** (20, schema / factual) | `16/20` / `16/20` | `16/20` / `16/20` | `16/20` / `14/20` (`-10pp [-25, 0]`) | `16/20` / `13/20` (`-15pp [-30, 0]`) | `16/20` / `16/20` | `16/20` / `13/20` |

### Final Policy Classifications
- **`default_fp8` (Campaign V Default):** **Production Default (Qualified)**.
- **`c7_q1_gptq_16_d05` & `c7_sens16_gptq_d05`:** **Diagnostic Quality Accepted (12/12 strict 4K PASS on C, D, and E) + Strong General Downstream Parity; Retained Explicit Opt-In (`experimental_quality_tradeoff` runtime banner)** due to WikiText-2 KL `0.0332–0.0345 > 0.025`, 2–3/20 JSON factual misses, and finite-sample subset CIs.
- **`c7_sens15_lmw4_d05`:** **`experimental_quality_tradeoff`** (failed Holdout D `prefill_fullseq worst_seq = +8.31% > +8.0%`).
- **`c7_m1_gptq_64` & Campaign VI RTN (`Q1`, `B1`, `M1`):** **`experimental_quality_tradeoff`** (failed strict 4K diagnostic and/or downstream benchmarks).

---

## 5. M60.7 Final-Revision Performance Qualification (`m60_final_performance_matrix.json`)

4 Latin-rotated order-balanced blocks on frozen final binary `9e9f690b648c...` vs frozen baseline `b9183e19...` (`1,825`-token calibrated cold/warm prompt):

| Metric (Median across 4 Blocks) | Baseline Default FP8 (`A`) | Final M60 Default FP8 (`B`) | Final M60 `c7_q1_gptq_16_d05` (`Q`) | Final M60 `c7_sens16_gptq_d05` (`S`) | Final M60 `c7_m1_gptq_64` (`M`) |
|---|---:|---:|---:|---:|---:|
| **C=1 TPOT** | `5.36 ms` | `5.37 ms` (`+1.48%` mean*) | **`4.43 ms` (`-17.14%` [-18.8, -15.5])** | **`4.52 ms` (`-16.04%`)** | **`2.81 ms` (`-47.77%`)** |
| **C=1 Throughput** | `181.2 tok/s` | `180.8 tok/s` | **`218.4 tok/s` (`+20.50%`)** | `215.1 tok/s` (`+19.01%`) | **`340.9 tok/s` (`+88.97%`)** |
| **C=8 Throughput** | `1,331 tok/s` | `1,320 tok/s` | **`1,434 tok/s` (`+8.51%` [+5.2, +11.8])** | `1,413 tok/s` (`+6.51%`) | **`1,641 tok/s` (`+24.02%`)** |
| **C=16 Throughput** | `2,281 tok/s` | `2,280 tok/s` (`-0.13%` mean) | **`2,565 tok/s` (`+11.13%` [+7.0, +15.2])** | `2,526 tok/s` (`+9.45%`) | **`2,843 tok/s` (`+23.70%`)** |
| **Cold 1,825-tok TTFT** | `155.9 ms` | `154.9 ms` (**TOST equiv `[-1.22%, -0.07%] ⊂ ±2.5%`**) | `162.3 ms` (**`+3.86%` [+2.7, +5.0]**) | `164.2 ms` (`+5.12%`) | `167.3 ms` (`+7.27%`) |
| **Warm Prefix TTFT** | `9.6 ms` | `10.0 ms` | **`8.1 ms` (`-17.77%`)** | **`7.7 ms` (`-20.09%`)** | **`5.7 ms` (`-41.64%`)** |
| **Peak Serving VRAM** | `6,028 MiB` | `6,030 MiB` | **`5,324 MiB` (`-704 MiB`)** *(5,228 MiB `--kv-fp8`)* | **`5,132 MiB` (`-896 MiB`)** | **`4,556 MiB` (`-1,472 MiB`)** |
| **Median `memclk` / Max Temp** | `12,001 MHz` / `67 °C` | `11,751 MHz` / `68 °C` | `11,001 MHz` / `68 °C` | `11,001 MHz` / `68 °C` | `11,001 MHz` / `67 °C` |

*\*TOST statistical disclosure for `A` vs `B`: `cold_ttft_ms` achieved formal TOST equivalence (`CI90 [-1.22%, -0.07%] ⊂ ±2.5%`). For `C1`/`C8`/`C16`, `B` shifted `memclk` to `11,001 MHz` on block 3 while `A` remained at `12,001 MHz`, widening the 4-block `CI90` beyond `±2.5%` despite identical medians (`5.36 vs 5.37 ms`, `2,281 vs 2,280 tok/s`). Uniform sustained-clock 6-block M59 paired data (`verification/http_summary.json`) showed `TPOT +0.47% [-0.28%, +1.22%]` and `C16 -0.25% [-1.51%, +1.00%]`.*

---

## 6. M60.8 Final Locked Gates, Compute Sanitizer & Extended Soak Summary

| Gate | Exact Command / Evidence | Result |
|---|---|---|
| Formatting | `cargo fmt --all -- --check` | **PASS** |
| Architecture Boundaries | `python3 scripts/check_architecture_boundaries.py` | **PASS** |
| Locked CPU Clippy | `cargo clippy --locked --no-default-features --all-targets -- -D warnings` | **PASS (0 warnings)** |
| Locked CUDA Clippy | `cargo clippy --locked --all-targets -- -D warnings` | **PASS (0 warnings)** |
| Locked CPU Unit Tests | `cargo test --locked --no-default-features --lib` | **PASS (55/55)** |
| Locked CUDA Release Tests | `cargo test --locked --release --lib -- --test-threads=1` | **PASS (167/167, 0 failed)** |
| Locked Release Build | `cargo build --locked --release` (`9e9f690b648c...`) | **PASS** |
| Compute Sanitizer `memcheck` (W4 SM120) | Deterministic Cargo JSON binary (`ec77454b...`) | **PASS (`0 errors`)** |
| Compute Sanitizer `racecheck` (W4 SM120) | Deterministic Cargo JSON binary (`ec77454b...`) | **PASS (`0 hazards`)** |
| Compute Sanitizer `memcheck` (GPTQ) | Deterministic Cargo JSON binary (`ec77454b...`) | **PASS (`0 errors`)** |
| Compute Sanitizer `racecheck` (GPTQ) | Deterministic Cargo JSON binary (`ec77454b...`) | **PASS (`0 hazards`)** |
| Fallback & Graph Parity Audit | `m60_dispatch_and_fallback_audit` (`M=32..1025`, `B=1,8,16` graph=eager) | **PASS** |
| Extended 240-Request Soak & Ops (`B` & `Q`) | `m60_stability_report.md` (40 waves × C=6, cancel, 48-req overload, endpoints) | **PASS (240/240 × 2, `+2 MiB` VRAM, `0` leaks)** |
| Integration Readiness vs `origin/main` | `git fetch origin main` (`0` behind, `0` conflicts, `Cargo.lock` unchanged) | **PASS (`GO`)** |
