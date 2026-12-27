# M60.1 — Campaign VII Evidence Reconciliation

This document explicitly reconciles every methodological, numerical, unit, and revision discrepancy across M49–M59 reports and establishes which artifacts represent **canonical final-release evidence** versus **superseded historical research history**.

---

## 1. Critical M57 Reconciliation (Reverted Features vs. Final Implementation)

During M57 (`3ad4b61`), four execution-planning modifications were implemented and benchmarked in `docs/campaign_vii/m57_execution_planning_report.md` and `docs/campaign_vii/m57_decode_bench_autotune_{off,on}.json`:

| M57 Experimental Change | Status in Final Code (`HEAD`) | Exact Verification Against `e27ef682` | Reason for Disposition |
|---|---|---|---|
| Pre-capture cuBLASLt autotuning (`tune_linear_bf16`, `tune_linear_fp8`, `pre_tune_for_capture`, `MAX_HEURISTIC_CANDIDATES 8→16`, `0.96` margin) | **REVERTED in `00f72db`** | `git diff e27ef682..HEAD -- src/cuda/blaslt/` is **empty (0 lines)** | Did not deliver reproducible E2E HTTP serving gains on Default FP8; altered default execution semantics. |
| Pinned host metadata slab (`CudaRuntime::pinned_u8`, `GpuBatch::metadata_host: PinnedHostSlice<u8>`) | **REVERTED in `00f72db`** | `git diff e27ef682..HEAD -- src/cuda/runtime.rs src/scheduler/batch.rs` is **empty (0 lines)** | 64 B H2D transfer is `4.55 µs` (`<0.1%` of step); negligible E2E impact. |
| Expanded CUDA Graph batch cap `16 → 32` & cache cap `48 → 64` | **REVERTED in `00f72db`** | `src/model/lfm2/decode_executor.rs` retains `EXPANDED_GRAPH_MAX_BATCH = 16`, `MAX_CACHED_DECODE_GRAPHS = 48` (only `#[cfg(test)]` `graph_stats()` helper added) | Restores exact baseline default execution envelope (`B=1..16` graphed, `B=32, 64` eager). |
| Event-based deferred CUDA Graph reclamation (`retired: VecDeque`) | **REVERTED in `00f72db`** | `DecodeGraphCache::insert` retains baseline `runtime.synchronize()` on LRU eviction | Graph cache eviction is rare in serving; avoided extra lifetime complexity. |

- **Documentation Reconciliation:** `docs/campaign_vii/m57_execution_planning_report.md` and `docs/campaign_vii/m57_decode_bench_autotune_{off,on}.json` are preserved strictly as **historical M57 research artifacts** showing why those changes were investigated and later reverted. No final report attributes `B=32` graphed throughput or pre-capture autotune gains to the final release binary.

---

## 2. Source & Binary Revision Reconciliation Across Artifacts

| Evidence Artifact | Commit Tested | Binary SHA-256 | Current Status |
|---|---|---|---|
| `docs/campaign_vii/m49_baseline_*`, `m50_*` | `e27ef682` (baseline) | `b9183e19...` | Valid frozen baseline reference |
| `docs/campaign_vii/m53_*`, `m56_*`, `m57_*` | `fc8d1ff` / `3ad4b61` | `cb717430...` | **Historical** (pre-M59 revert of M57; superseded by M59/M60 verification) |
| `docs/campaign_vii/m58_abba_http_serving.json`, `m58_resilience_*.json` | `3ad4b61` | `cb717430...` | **Historical M58 pilot** (pre-M59 revert; used 1,624-tok prompt, not 1,825-tok) |
| `docs/campaign_vii/verification/{http_summary.json, decode.json, prefill.json, linear.json, m59_confirmation_e.json}` | `026d0c1` | `1747d646...` | **Pre-final M59 verification** (collected before `58e7e66` atomic BF16 release + M60.5 BOS fix + M60.6 loader hardening) |
| **`docs/campaign_vii/m60/*`** | **Final M60 revision** | **`9e9f690b648c5c998f099d0254cedae8b93ee4d89a43de080e0fa15da9782e89`** | **CANONICAL FINAL-RELEASE EVIDENCE** |

---

## 3. Numerical & Accounting Discrepancies Resolved

| # | Discrepancy | Historical Reports | Canonical Reconciled Value | Root Cause |
|---|---|---|---|---|
| **D1** | Default FP8 resident weights | `2,861 MiB` (M54/M55) vs `2,728.2 MiB` (M59) | **`2,860,775,040 B` = `2,728.2477 MiB` (`2,860.78 MB`)** | M54/M55 printed decimal MB (`10^6`) with a binary `MiB` label. |
| **D2** | `c7_q1_gptq_16_d05` weight savings vs Default FP8 | `-908 MiB` (M54/M55/M58) vs `-775 MiB` (M59) | **`-812,646,400 B` = `-775.0000 MiB` (`-812.65 MB`)** | M54/M55/M58 subtracted binary Q1 (`1,953.25 MiB`) from decimal FP8 (`2,861 MB`) — a `133 MiB` unit-mixing error. |
| **D3** | `c7_m1_gptq_64` resident weights | `1,153 MiB` (M54/M55) vs `1,099.4 MiB` (M59) | **`1,152,775,808 B` = `1,099.3727 MiB` (`1,152.78 MB`)** | M54/M55 printed decimal MB with a `MiB` label. Exact delta vs FP8: `-1,628.8750 MiB`. |
| **D4** | BF16 prefill FLOPs (`L=1,825`) | `3.84 TFLOP` (M50) vs `4.27 TFLOP` (M59 final report) | **`3.8654 TFLOP` useful (`113.69 ms` @ `34.0 TF/s`)** | M59 final report erroneously included `lm_head` for all 1,825 tokens (`+0.4899 TFLOP`); production executes `lm_head` on `1` row only. |
| **D5** | Cold prefill prompt length | `1,624` tokens (M58) vs `1,825` tokens (Campaign V / M59 / M60) | **`1,825` tokens canonical** (`158.1 ms` BF16 HTTP); M58 `1,624`-tok (`137.5 ms`) labeled non-comparable | M58 script lacked tokenizer-calibrated padding; M59/M60 assert `prompt == 1825`. |
| **D6** | `c7_sens15_lmw4_d05` Holdout D status | Reported `PASS (12/12)` in M55 table | **FAILED full-sequence regime (`prefill_fullseq worst_seq = +8.31% > +8.0%`) → `experimental_quality_tradeoff`** | M55 `strict_gate_pass` evaluated `combined` only; M59 (`00f72db`) enforced all 3 regimes (`combined`, `prefill_fullseq`, `prefill_handoff`) and excluded `sens15` from Set E. |
| **D7** | Statistical equivalence claims | Earlier reports called `95% CI spanning zero` "zero regression / noise-equivalent" | **Formal non-inferiority / TOST bounds** (`m60_final_performance_matrix.json`) | A CI spanning zero only fails to reject equality; non-inferiority requires the entire 95% CI to fall strictly inside the preregistered margin (e.g., `±2.5%`). |
| **D8** | Raw completion immediate EOS (`"Artificial intelligence is"`) | Noted as unexplained Q1 quirk in M58 | **Root-caused & fixed in M60.5**: `/api/generate` & `/v1/completions` omitted `<|startoftext|>` (`add_bos_token: true`) | Pre-existing `tokenize_prompt` bug broke even Exact BF16 (`' in the the the...'`, `eos_rank=3`). Fixed via `Lfm2Tokenizer::encode_completion_prompt`. |
