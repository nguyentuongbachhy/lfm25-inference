# M38 — Campaign V Pre-Merge Acceptance Report

**Branch:** `research/adaptive-prefill-execution`  
**Audited Code Revision:** `11dd631cce24cdca4ebdbfc4f34acdb0511efc05` (this commit adds M38 acceptance documentation and evidence only; zero source changes)  
**Main Baseline:** `bdb976ae30b83c3e9019bdc99bf0032263b1d646` (untouched)  
**Frozen M30 Baseline Binary SHA-256:** `256f6c7ddc1ce9bf8f50d1d52ffe8a0e6f0e6ae1c32d01be0c62658427ba80ca`  
**Frozen Final Campaign V Binary SHA-256:** `a0fa9b896c89d09648d679fb2bcce278f0059f81dc77519f2cf67abd94d05130`  
**M38 Bridge Evidence:** [`m38_bridge_results.json`](m38_bridge_results.json)  
**Verdict:** **GO** (ready for merge within documented constraints)

---

## 1. Source and Artifact Identity (M38.1)

- **Branch & History:** 4 code/evidence commits ahead of M30 (`b44e582`, `039dec7`, `9258f0b`, `11dd631`; diff vs. M30: `64 files changed, +20,105 / -4,762`).
- **Dependency & Hygiene Check:** Zero diff to `Cargo.toml` or `Cargo.lock`. Tracked binary/weight/credential scan (`git ls-files`): `NONE`. `main` untouched at `bdb976ae30b83c3e9019bdc99bf0032263b1d646`.
- **Artifact Provenance:** All four canonical M36 JSON reports (`m36_goodput_{bf16,fp8_frontier,mxfp8_mlp,mxfp8_all}.json`) carry `binary_sha256 = a0fa9b896c89…` and `hardware_profile = docs/serving/m35-adaptive-hardware-ps16.cost-model.json`; M31 HTTP baseline carries `256f6c7ddc1c…`.
- **Superseded Intermediate Failures:** All intermediate build/test/audit failures (missing `<stdint.h>`, Clippy lints, `AdmissionDiagnostics` 4→6 test assertion, `max_batch_tokens: Some(1)` batched FP8 decode regression, and the 4 Major + 2 Minor Campaign V audit defects) are superseded by clean passing runs on `11dd631` / `a0fa9b89` (`51/51` pure-CPU tests, `159/159` release GPU tests, Compute Sanitizer `memcheck` 0 errors / `racecheck` 0 hazards, canonical M36 + M37 + M38 bridge verification).

---

## 2. Independent Remediation Review (M38.2)

- **Status:** **Executed & Verified** (`REMEDIATION VERIFIED`) by an independent read-only auditor reviewing `9258f0b..11dd631` and `bdb976ae..9258f0b` across all 9 M38.2 focus areas.
- **Parity-Test Tolerance Audit:** Confirmed **no tolerances were weakened** to pass tests. All test diffs in `9258f0b..11dd631` are `cargo fmt` whitespace-only except `src/engine/serving/mod.rs:839-845` updating `regime_calibration.len()` from hardcoded `4` to `DecodeRegime::COUNT + PrefillRegime::COUNT` (6).

### Audit Findings Closure Matrix

| Finding | Severity | Status | Verified Location |
|---|---|---|---|
| `Engine::prefill_precision_mode()` guessing from `resident_weight_bytes()` | Major | **Closed** | `src/engine/runner.rs:125,146,167-195` |
| MXFP8 per-`M` `ScaleStorage::Block32` VRAM creep (+172 MiB), live autotune stalls, `RwLock::read()` descriptor mutation | Major | **Closed** | `src/cuda/blaslt/fp8.rs:219-251,329-358,420-433`; `src/cuda/blaslt/mod.rs:479-510,546-687` |
| Missing host slice-length checks and device `logical_page < block_table_stride` guard in Paged Hybrid FlashAttention | Major | **Closed** | `kernels/attention.cu:1299-1301,1420-1422`; `src/cuda/kernels/attention.rs:301-342,398-449` |
| Batched FP8 decode regression (`max_batch_tokens: Some(1)`) | Major | **Closed** | `src/model/lfm2/mod.rs:218` |
| `DecodeExecutor` static-scale leak on non-static prefill/mixed batches | Minor | **Closed** | `src/model/lfm2/decode_executor.rs:407-413,445-450,608-613` |
| Mixed-step `decode_ms` floor & `< 32`-token BF16 fallback cost tracking | Minor | **Closed** | `src/scheduler/planner.rs:392-394,436`; `src/scheduler/cost_model.rs:394-399`; `src/engine/serving/radix_owner.rs:1201-1234` |

---

## 3. Precision Capability and Quality Matrix (M38.3)

All approximate prefill modes remain **strictly opt-in** (`--prefill-precision` / `LFM25_PREFILL_PRECISION`, default `bf16`). Evidence: [`m33_mxfp8_and_selective_gate.json`](m33_mxfp8_and_selective_gate.json), [`m38_bridge_results.json`](m38_bridge_results.json).

| Mode (Activation Regime) | Equivalence Contract | Sites / Calibration Identity | Hidden NRMSE / Cos | NLL (3.0586 ref) / PPL Δ | Logit NRMSE / Cos | Mean KL (nats) | Top-1 / Top-5 | AR-32 Agree | Non-Finite | 2K / 4K Needle | Cold/Warm Prefix, Mixed & Decode Isolation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Default BF16** (all `M`) | **Reference** (chunked vs. contig: exact argmax, cos > 0.9995, max_abs < 0.35) | 0 quantized; BF16 weights | 0.0000 / 1.00000 | 3.0586 / 0.000% | 0.0000 / 1.00000 | 0.00000 | 100.0% / 100.0% | 100.0% | 0 | PASS / PASS | Exact BF16 KV parity (`max_abs <= 0.02`); 100% decode isolation |
| **`fp8-frontier`** (opt-in, `M >= 32`, `SM >= 8.9`) | **Tolerance-bounded** | 15 sites (`Arc`-shared `selected-policy.json` weights + dynamic E4M3 activations) | 0.0641 / 0.99795 | 3.0575 / −0.102% | 0.0243 / 0.99971 | 0.00212 | 99.3% / 100.0% | 72.7% | 0 | PASS / PASS | Cold/warm & mixed PASS; 4/4 valid JSON; 100% decode isolation |
| **`mxfp8-mlp`** (opt-in, `M >= 32`, `SM >= 12.0`) | **Tolerance-bounded** | 32 MLP sites (`K % 32 == 0`; calibration-free UE8M0 Block-32) | 0.0973 / 0.99526 | 3.0507 / −0.780% | 0.0457 / 0.99896 | 0.00533 | 95.1% / 100.0% | 33.6% | 0 | PASS / PASS | Cold/warm & mixed PASS; 4/4 valid JSON; 100% decode isolation |
| **`mxfp8-all`** (opt-in, `M >= 32`, `SM >= 12.0`) | **Tolerance-bounded** | 76 linear sites (`K % 32 == 0`; calibration-free UE8M0 Block-32) | 0.1209 / 0.99270 | 3.0527 / −0.588% | 0.0556 / 0.99846 | 0.00852 | 97.9% / 100.0% | 33.6% | 0 | PASS / PASS | Cold/warm & mixed PASS; 4/4 valid JSON; **exact decode isolation verified** (`solo_match=True`, `coscheduled_match=True`) |

---

## 4. Actual Memory and KV-Capacity Matrix (M38.4)

Measured on frozen binary `a0fa9b89` (`RTX 5060 Laptop`, `8,151 MiB` VRAM, `page_size=16`, `maximum_batch_tokens=576`, `PrefillWorkspace=59.9 MiB`, `DecodeExecutor≈130 MiB`, `temp_pool_budget=160 MiB`, `cuda_graph_headroom=64 MiB`, `safety_headroom=815 MiB`; zero WDDM host-memory spill).

| Precision + KV Mode | Resident Weights | Prefill Weight Δ | Serving Peak VRAM (MiB) | Free VRAM Headroom (MiB) | Usable Physical KV Pages | Aggregate KV Tokens | KV Arena (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16 + BF16 KV** (default) | 2,728.3 MiB | +0.0 MiB | 6,037 (6,049 M36) | 1,863 | **13,208** | **211,328** | 2,476.5 |
| **`fp8-frontier` + BF16 KV** | 2,728.3 MiB | **+0.0 MiB** | 6,037 (6,047 M36) | 1,863 | **13,208** (0 lost) | **211,328** | 2,476.5 |
| **`mxfp8-mlp` + BF16 KV** | 3,520.2 MiB | **+792.0 MiB** (768 FP8 + 24 UE8M0) | 6,103 (6,115 M36) | 1,797 | **12,355** (−6.5%) | **197,680** | 2,316.6 |
| **`mxfp8-all` + BF16 KV** | 3,747.1 MiB | **+1,018.9 MiB** (988 FP8 + 31 UE8M0) | 6,103 (6,117 M36) | 1,797 | **11,160** (−15.5%) | **178,560** | 2,092.5 |
| **BF16 + FP8 KV** (`--kv-fp8`) | 2,728.3 MiB | +0.0 MiB | 5,877 | 2,023 | **24,862** | **397,792** | 2,476.5 |
| **`mxfp8-mlp` + FP8 KV** | 3,520.2 MiB | +792.0 MiB | 6,103 | 1,797 | **23,256** | **372,096** | 2,316.5 |
| **`mxfp8-all` + FP8 KV** | 3,747.1 MiB | +1,018.9 MiB | 6,103 | 1,797 | **21,007** | **336,112** | 2,092.5 |

---

## 5. Scheduler Generalization and SLO Accounting (M38.5)

### Held-Out Generalization (24 Unseen Workloads Independent of M34 Fit)

| Mode | GPU-Step Pure MAE (CUDA events) | GPU-Step Mixed MAE (CUDA events) | E2E HTTP TTFT Pure (`pred − obs`) | E2E HTTP TTFT Mixed (`pred − obs`) |
|---|---|---|---|---|
| **BF16** | **2.78 ms** (`n=38`, `scale=0.839`) | **2.50 ms** (`n=6`, `scale=0.839`) | `n=20`: MAE `6.13 ms`, signed `−4.94 ms`, p95 `9.95 ms`, underpred `17/20` (max `21.9 ms`) | `n=4`: MAE `22.59 ms`, signed `−22.59 ms`, max underpred `52.89 ms` |
| **`mxfp8-all`** | **2.08 ms** (`n=38`, `scale=0.827`) | **5.80 ms** (`n=8`, `scale=0.891`) | `n=19`: MAE `8.18 ms`, signed `−8.18 ms`, p95 `23.44 ms`, underpred `19/19` (max `23.44 ms`) | `n=4`: MAE `10.10 ms`, signed `−10.10 ms`, max underpred `11.99 ms` |

### Aggregate Canonical M36 SLO Accounting (All 10 Scenarios, 223 Offered Requests Each)

| Configuration | Offered | Admitted HTTP 200 | Rejected HTTP 503 | HTTP 422 (JSON `max_tokens=32`) | Server Admitted / Completed (incl. 3 warmup + 422) | SLO-Compliant | Attainment (Offered) | Attainment (Admitted 200) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M30 Baseline** (`256f6c7d`) | 223 | 151 | 69 | 3 | 157 / 157 | 136 | 61.0% | 90.1% (15 violations) |
| **Campaign V BF16** (default) | 223 | 168 | 53 | 2 | 173 / 173 | **168** | **75.3%** | **100.0%** (0 violations) |
| **Campaign V `fp8-frontier`** | 223 | 181 | 39 | 3 | 187 / 187 | **181** | **81.2%** | **100.0%** (0 violations) |
| **Campaign V `mxfp8-mlp`** | 223 | 204 | 15 | 4 | 211 / 211 | **204** | **91.5%** | **100.0%** (0 violations) |
| **Campaign V `mxfp8-all`** | 223 | 210 | 9 | 4 | 217 / 217 | **210** | **94.2%** | **100.0%** (0 violations) |

---

## 6. Cross-Regime Performance Assessment (M38.6)

| Regime | M30 Baseline (`256f6c7d`) | Final (`a0fa9b89`, BF16 default) | Assessment |
|---|---|---|---|
| **Short Decode `C=1..8` (BF16 KV)** | `C=1`: 163.8 t/s (5.50 ms); `C=8`: 1,135.9 ± 40.1 t/s (5.46 ms) | `C=1`: **171.0 t/s** (5.47 ms); `C=8`: **1,135.5 ± 22.8 t/s** (5.51 ms); TTFT −17% to −30% | **Non-inferior / TTFT improved** |
| **Short Decode `C=16` (BF16 KV, 48/48 OK)** | 1,526.6 t/s, TPOT 5.92 ms (p95 6.31 ms), TTFT 100.62 ms | 1,482.2 t/s (−2.9%), TPOT 6.22 ms (+0.30 ms, p95 7.34 ms), TTFT **91.60 ms (−9.0%)** | **Within statistical noise; TTFT improved** |
| **Long-Context Decode (~1,153 tok, BF16 KV)** | `C=1`: 88.8 t/s (5.55 ms); `C=4`: 110.0 (7.44 ms, 4/8 adm); `C=8`: 106.3 (7.51 ms, 4/16 adm) | `C=1`: **105.1 t/s** (5.49 ms); `C=4`: **173.6** (7.62 ms, 6/8 adm); `C=8`: **179.0** (7.45 ms, 6/16 adm) | **Substantially improved (+18% to +68%)** |
| **FP8 KV (`--kv-fp8`) Short & Long** | Short `C=1`: 169.5 (5.29 ms); `C=8`: 978.5 (5.55 ms); Long `C=4`: 110.2 (7.41 ms) | Short `C=1`: **170.3** (5.25 ms); `C=8`: **1,011.4** (5.55 ms); Long `C=4`: **181.6 (+65%)** (TTFT 243.9 ms) | **Parity on short; +65% on long** |
| **Warm Prefix / Mixed / Structured JSON** | Warm C8: 16.53 req/s; Mixed 8d+2×1024: 13.39 req/s (p95 387.9 ms) | Warm C8: **21.62 req/s** (`bench_prefix_caching`: 3.82×); Mixed: **16.60 req/s** (p95 **180.5 ms**); JSON (`max_tokens=96`): **4/4 valid** across all 4 modes | **Improved / verified** |

---

## 7. Integration Hygiene & Remaining Limitations (M38.7)

- **Verified:** `cargo fmt --check`, `check_architecture_boundaries.py`, pure-CPU & CUDA Clippy (`-D warnings`), `51/51` CPU tests, `159/159` release GPU tests, Compute Sanitizer `memcheck`/`racecheck` (0 errors / 0 hazards), CLI `--help` & legacy v1 hardware-profile (`m19-gqa4-hardware-ps16.cost-model.json`) startup compatibility, zero dependency changes since M30.
- **Explicitly Unverified:** Nsight Compute / CUPTI hardware counters (WSL2 blocked), non-SM120 GPUs, multi-hour endurance soaks (> 15 waves × C=6), external crate advisory scanning (`cargo-audit`), and third-party license audit.
- **Final Verdict:** **GO** — ready for merge into `main` within documented constraints.
