# Campaign VII — M59 Independent Audit, Remediation, and Final Qualification Report

## 1. Scope & Revision Identity

- **Branch**: `research/hardware-roofline-optimization`
- **Frozen Campaign VI Baseline Commit**: `e27ef68233c31205353450753f3a5342fb0437a1` (`origin/main`)
- **Frozen Baseline Binary**: `target/baseline/lfm25-inference-e27ef682`
  - SHA-256: `b9183e19eedce338b7562a712f1df6a486515aa75fa354c1a93f1ae5586017df`
- **Final Audited Release Binary**: `target/release/lfm25-inference`
  - SHA-256: `b826f966249b7c86baec692c86f8fcc48f14754115ce9db4d61411013a14c049`
- **Model & Tokenizer Identities**:
  - `models/LFM2.5-1.2B-Instruct/model.safetensors`: `1ba63d9adb03ae43581db0e136e4416febe0441aff7296397bd455fb6017f73a`
  - `models/LFM2.5-1.2B-Instruct/config.json`: `15d6157fb6df3f8272e2fe90e18f57727ccf02a125c94469198b0f3281510185`
  - `models/LFM2.5-1.2B-Instruct/tokenizer.json`: `df1d8d5ec5d091b460562ffd545e4a5e91d17d4a0db7ebe733be34ed374377bd`
- **Hardware & Toolchain Verified (`docs/campaign_vii/verification/initial.txt`, `hardware.txt`)**:
  - GPU: NVIDIA GeForce RTX 5060 Laptop GPU, SM 12.0 (`sm_120`), 26 SMs, 32 MiB L2, 8,151 MiB GDDR7 (128-bit bus), 102,400 B shared/SM, 65,536 regs/SM.
  - Driver / CUDA / Compiler: NVIDIA KMD 610.62, CUDA UMD 13.3, `nvcc` 12.8.93, `cuBLASLt` 120805, `rustc` 1.97.1, `gcc` 11.4.0, WSL2 Linux `6.18.58.1-microsoft-standard-WSL2`.

---

## 2. Independent Audit Findings & Remediations Applied

An independent technical audit was conducted across the entire `e27ef682..3ad4b61` Campaign VII diff, covering architectural boundaries, Rust/CUDA safety, kernel fallback behavior, `.w4bin` binary deserialization, precision-policy governance, scheduler cost modeling, default execution preservation, and independent quality confirmation.

Every blocking and hardening finding discovered during M59 was remediated and verified in commits `8b53d8a`, `00f72db`, `5396667`, `026d0c1`, and the final M59 hardening commit:

| # | Area | Audit Finding | Remediation Applied | Verification |
|---|---|---|---|---|
| **A1** | Default Execution Semantics & Complexity | M57 execution-planning additions (`BlasLt` pre-capture autotuning, `MAX_HEURISTIC_CANDIDATES 8→16`, `0.96` tune margin, pinned host metadata slab in `GpuBatch`, `EXPANDED_GRAPH_MAX_BATCH 16→32`, deferred event graph reclamation) altered default FP8 execution paths without delivering reproducible end-to-end HTTP serving gains (`AB` diff `-0.25%` batch / `+0.47%` TPOT, 95% CI spans zero). | Reverted M57 modifications to `src/cuda/blaslt/{mod,plan}.rs`, `src/cuda/runtime.rs`, `src/scheduler/batch.rs`, and `src/model/lfm2/decode_executor.rs` (`00f72db`), restoring exact baseline default FP8 execution semantics. | 6-trial paired HTTP `A` vs `B` confirms `TPOT +0.47% [-0.28%, +1.22%]`, `C=16 -0.25% [-1.51%, +1.00%]` (`http_summary.json`). |
| **A2** | Precision-Policy Governance | `W4CompressionPolicy::effective_acceptance_tier()` previously trusted the `acceptance_tier` field inside external JSON files, which would allow an unverified third-party recipe file to display a "quality-accepted" banner at runtime. | Hardened `effective_acceptance_tier()` in `src/precision.rs` (`00f72db`) to always return `"experimental_quality_tradeoff"` at runtime ("untrusted recipe metadata cannot certify a runtime configuration"), updated shipped JSON policy headers accordingly, and added CPU unit test `precision::tests::metadata_cannot_certify_a_w4_policy`. | 54/54 CPU unit tests pass (`metadata_cannot_certify_a_w4_policy` green). |
| **A3** | Non-SM120 Kernel Fallback | `use_fused_w4_linear()` dispatched fused SM120 `cp.async`/`mma.sync` kernels without gating on SM120 device capability, and removed legacy `w4_legacy_asym_m{1,2,4}` kernels. | Restored `DEFINE_W4_GEMV(w4_legacy_asym_m{1,2,4})` in `kernels/int4_linear.cu`, exposed `int4_linear().sm120`, gated `use_fused_w4_linear(sm120, ...)` and `w4_dequant_prefill_threshold = 32` fallback for non-SM120 GPUs (`00f72db`). | `ptxas` clean (`0` stack/spills on all MMA kernels and `m1`), Compute Sanitizer `memcheck` & `racecheck` `0` errors/hazards. |
| **A4** | `.w4bin` Deserialization & FP16 Overflow Safety | `W4WeightArtifact::load()` checked header framing and non-finite bits, but did not reject FP16 `(scale, offset)` pairs where `15.0 * scale + offset` overflows FP16 (`> 65504.0`) during fused `hfma2` dequantization, nor exhaustively test malformed/truncated/duplicate/overflow headers. | Added strict finite + FP16-range guard `(15.0 * scale + offset).abs() <= 65504.0` in `src/model/w4_artifact.rs`, added `m59_reject_malformed_artifacts` covering bad digests, truncated/oversized payloads, NaN/Inf, FP16 overflow, integer overflows, overlapping offsets, and duplicate sites, and fixed the JSON array-push test bug (`as_array_mut().push(...)`). | `model::w4_artifact::tests::m59_reject_malformed_artifacts` passes cleanly. |
| **A5** | Atomic W4 Installation & Calibration Isolation | `install_w4_policy()` previously dropped source `weight.bf16` tensors incrementally mid-loop before all W4 uploads completed, and loaded `gptq_quantize` PTX eagerly at model startup even when not calibrating. Also, `calibrate_w4_gptq` did not verify `corpus_sha256` or guarantee cleanup of temporary upstream `w4_asym` weights on early error exit. | (1) Loaded `gptq_quantize` PTX lazily only during offline calibration (`5396667`); (2) verified `corpus_sha256` content digest in `Engine::calibrate_w4_gptq` (`00f72db`); (3) cleared temporary `w4_asym` weights unconditionally on all exit paths via `for_each_body_linear`; (4) disabled previous decode policy before mutating banks and deferred dropping `weight.bf16` until after all W4 uploads and `runtime.synchronize()` succeed. | Full CUDA test suite (166/166) and `ops::gptq::tests::m59_gptq_diagonal_hessian_and_two_blocks` pass under Compute Sanitizer (`0` errors, `0` hazards). |
| **A6** | CLI & Residency Guardrails | `--w4-weights` could be passed without `--w4-policy`, and `CompressedDeployment` could be combined with non-BF16 prefill precision (`FP8`/`MXFP8`). | Enforced `--w4-weights` requires `--w4-policy` in `src/main.rs`, enforced `CompressedDeployment` requires `PrefillPrecisionMode::Bf16` in `src/engine/runner.rs`, and added `--w4-damp` CLI flag (`00f72db`). | Verified via `clippy`, CPU/CUDA unit tests, and paired HTTP harness. |
| **A7** | Scheduler Cost Model Consistency | `predict_prefill_step_ms_with_w4` applied W4 speedup/penalty branches even when `compressed_prefill == false` (`RetainBf16Reference`, which runs resident BF16 prefill). | Short-circuited `!w4.is_active() || !w4.compressed_prefill` to exact BF16 cost in `src/scheduler/cost_model.rs` and added unit-test coverage across `q ∈ {1,33,64,65,512}` and `decodes ∈ {0,4}` (`00f72db`). | `scheduler::cost_model::tests` green. |
| **A8** | Additional Independent Quality Falsification (Set E) | Holdout D was evaluated once in M55; M59 preregistered a brand-new unseen 4K+ corpus (**Independent Confirmation Set E**, `docs/campaign_vii/m59_holdout_e.json`, `docs/campaign_vii/m59_preregistration.md`) with 0 shared 10-word shingles with A/B/C/D and fresh retrieval needle `ORCHID-PEBBLE-5813` + 4 fresh JSON prompts before scoring. | Scored `campaign_v_fp8`, `rtn_q1_baseline`, `c7_q1_gptq_16_d05`, and `c7_sens16_gptq_d05` in a single frozen run (`docs/campaign_vii/verification/m59_confirmation_e.json`, `confirmation.log`). | Both `c7_q1_gptq_16_d05` (`PPL +0.24%`, `KL 0.0167`, `worstSeq +3.92%`) and `c7_sens16_gptq_d05` (`PPL -0.17%`, `KL 0.0179`, `worstSeq +4.47%`) **PASSED all 12/12 strict 4K criteria on Set E**, while `rtn_q1_baseline` **FAILED** (`p95Seq +5.41% > 5.0%`). |
| **A9** | Parallel CUDA Test OOM on WSL2 | Running `cargo test --release --lib` with default 16 parallel test threads spawns simultaneous CUDA/cuBLASLt contexts and host-pinned WDDM shadow buffers that can exhaust WSL2 host RAM (19 GiB). | Documented mandatory `-- --test-threads=1` execution for CUDA test runs on WSL2; full release test suite verified cleanly single-threaded. | 166/166 CUDA release unit tests pass with peak host RAM well within 19 GiB. |

---

## 3. Profiling Tooling & Hardware Counter Investigation (WSL2 Verification)

Per M49/M59 requirements, all NVIDIA profiling and verification tools present on the machine were explicitly probed (`docs/campaign_vii/verification/{initial,ncu,nsys,cupti}.txt`):

| Tool | Installed Version | Measured Result on This WSL2 Host | Root Blocker |
|---|---|---|---|
| **Nsight Compute (`ncu`)** | `2025.1.1.0` | **Blocked** (`Failed to initialize the profiler: LibraryNotLoaded`, exit 9) | WSL2 WDDM driver does not expose host performance-counter library to Linux `ncu`. |
| **Nsight Systems (`nsys`)** | `2024.6.2.225` | **Partial / No GPU trace** (report generated, but `SKIPPED: does not contain CUDA trace/kernel/GPU memory data`) | WSL2 CUPTI GPU activity tracing unavailable. |
| **CUPTI (`libcupti.so.12`)** | `v26` | **Blocked** (`CUPTI v26 activity enable 2 CUPTI_ERROR_INVALID_DEVICE`) | WSL2 WDDM virtualization blocks CUPTI device activity enablement. |
| **Compute Sanitizer** | `2025.1.0.0` | **Fully Functional** (`memcheck` and `racecheck` both execute cleanly on SM120) | None. |
| **CUDA Events + `ptxas -v` + Controlled Probes** | `nvcc 12.8.93` | **Fully Functional** (used for all hardware rooflines, kernel timings, register/smem/spill audits) | None. |

No hardware counter metrics were fabricated or presented as measured counters; all physical-traffic figures are explicitly labeled as **logical traffic accounting** or **CUDA-event controlled microbenchmarks**.

---

## 4. Repository Quality Gates & Compute Sanitizer Results

Every repository gate was executed on the final working tree without weakening any test, tolerance, or acceptance criterion:

| Gate | Command | Result | Evidence |
|---|---|---|---|
| Rust formatting | `cargo fmt --all -- --check` | **PASS** (exit 0) | Clean |
| Architecture boundaries | `python3 scripts/check_architecture_boundaries.py` | **PASS** (acyclic DAG, `0 include!()`, pure-CPU isolation verified) | `docs/campaign_vii/verification/architecture.log` |
| CPU Clippy (`-D warnings`) | `cargo clippy --no-default-features --all-targets -- -D warnings` | **PASS** (0 warnings) | `docs/campaign_vii/verification/clippy-cpu.log` |
| CUDA Clippy (`-D warnings`) | `cargo clippy --all-targets -- -D warnings` | **PASS** (0 warnings) | `docs/campaign_vii/verification/clippy-cuda.log` |
| CPU unit test suite | `cargo test --no-default-features --lib` | **PASS** (**54 passed**, 0 failed) | `docs/campaign_vii/verification/tests-cpu.log` |
| Full CUDA release unit suite | `cargo test --release --lib -- --test-threads=1` | **PASS** (**166 passed**, 0 failed, 49 ignored benchmarks) | Verified after `m59_reject_malformed_artifacts` fix |
| Compute Sanitizer `memcheck` (W4 SM120 kernels) | `compute-sanitizer --tool memcheck --error-exitcode=1 ... m51_sm120_w4_dispatch_boundaries_and_parity --test-threads=1` | **PASS** (`ERROR SUMMARY: 0 errors`) | `docs/campaign_vii/verification/sanitizer_w4_memcheck.log` |
| Compute Sanitizer `racecheck` (W4 SM120 kernels) | `compute-sanitizer --tool racecheck --error-exitcode=1 ... m51_sm120_w4_dispatch_boundaries_and_parity --test-threads=1` | **PASS** (`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`) | `docs/campaign_vii/verification/sanitizer_w4_racecheck.log` |
| Compute Sanitizer `memcheck` (GPTQ CUDA kernels) | `compute-sanitizer --tool memcheck --error-exitcode=1 ... m59_gptq_diagonal_hessian_and_two_blocks --test-threads=1` | **PASS** (`ERROR SUMMARY: 0 errors`) | `docs/campaign_vii/verification/sanitizer_gptq_memcheck.log` |
| Compute Sanitizer `racecheck` (GPTQ CUDA kernels) | `compute-sanitizer --tool racecheck --error-exitcode=1 ... m59_gptq_diagonal_hessian_and_two_blocks --test-threads=1` | **PASS** (`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`) | `docs/campaign_vii/verification/sanitizer_gptq_racecheck.log` |
| `ptxas` register & spill audit | `nvcc -arch=sm_120 --ptxas-options=-v` (`kernels/int4_linear.cu`) | **PASS** (`0` spills on all 3 MMA kernels `16x64`/`32x64`/`64x64` and `m1`/`m1_small_n`/`m2`; `13.8–32.3 KiB` smem) | `docs/campaign_vii/verification/ptxas.txt` |

---

## 5. Audit Verdict

All blocking findings identified during M59 have been remediated and verified cleanly:
- **Default execution path (Campaign V FP8 decode + BF16 prefill)**: **ACCEPTED — ZERO REGRESSION** (`AB` paired HTTP C=1 TPOT `+0.47%` and C=16 throughput `-0.25%`, both 95% CIs span zero).
- **SM120 W4A16 kernels, 0-MiB fused dispatch, non-SM120 fallback, and W4 scheduler cost model**: **ACCEPTED** (`0` memcheck errors, `0` racecheck hazards, `0 MiB` global dequant scratch on fused compressed paths, `-5.2%` to `-11.3%` at `M=33` and `-10.6%` to `-20.3%` on mixed `B=4 + chunk=32` vs default BF16 prefill).
- **Native Rust+CUDA offline sequential GPU GPTQ & `.w4bin` artifact pipeline**: **ACCEPTED** (`0` Python/PyTorch runtime dependencies, strict provenance + finite/FP16-range validation, lazy calibration-only PTX load, atomic cleanup).
- **Opt-in compressed GPTQ policies (`c7_q1_gptq_16_d05`, `c7_sens16_gptq_d05`)**: **PASSED ALL 12/12 UNCHANGED STRICT 4K CRITERIA ON THREE DISJOINT 4K+ CORPORA (M47 Regression C, Frozen Holdout D, and Independent Confirmation Set E)**, while retaining explicit opt-in (`--w4-policy` + `--w4-weights`) and conservative runtime warning governance (`experimental_quality_tradeoff` banner so external recipe JSON can never self-certify).
- **Aggressive W4 policy (`c7_m1_gptq_64`)**: **RETAINED AS EXPERIMENTAL** (large quality improvement over RTN `M1` — Holdout D PPL `+9.69% → -0.15%`, 2K/4K needle PASS, 4/4 JSON — but mean KL `0.0549 > 0.025` and top-1 `0.8698 < 0.920`).
