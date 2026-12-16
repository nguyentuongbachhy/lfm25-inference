# M35 — Workload-Aware Cost Modeling and Adaptive Scheduling Report

**Branch:** `research/adaptive-prefill-execution`  
**Profile:** [`docs/serving/m35-adaptive-hardware-ps16.cost-model.json`](../serving/m35-adaptive-hardware-ps16.cost-model.json) (backward-compatible extension of v1 schema)

## 1. M35.1 — Interpretable Workload-Aware Prefill Cost Model

Replaced single-feature step-jumping `CostCurve::predict(1, tokens, tokens)` with a bounded, physically interpretable per-precision linear model (`PrefillCostCoeffs` / `PrefillCostTable` in `src/scheduler/cost_model.rs`):

$$\hat{t}_{\text{step}} = b_0 + \mathbb{I}[\text{emit}] \cdot b_{\text{lm}} + c_q \cdot Q + c_{\text{pad}} \cdot \text{pad}_{128}(Q) + c_a \cdot \frac{A}{10^6} + c_s \cdot (S - 1) + c_d \cdot \frac{\sum c_{\text{dec}}}{10^6}$$

where:
- $Q$ = total new tokens in step (prefill + active decode rows),
- $\text{pad}_{128}(Q) = (-Q) \bmod 128$ = SM120 128-row Tensor Core GEMM wave quantization remainder (explains the exact `+5.6 to +11.5 ms` mixed-batch wave cliff observed at $Q=264$ and $Q=520$),
- $A = \sum_i \left(q_i c_i + \frac{q_i(q_i+1)}{2}\right)$ = exact logical causal query-key attention pairs,
- $S$ = number of segments, $\mathbb{I}[\text{emit}]$ = whether `lm_head` runs on the step (`1.13 ms` vs `0.0 ms` on no-logits intermediate chunks).

### Prediction Accuracy vs Legacy M30 Cost Model (RTX 5060 Laptop M34 Dataset)

| Model / Precision Mode | MAE (ms) | MAPE (%) | Held-out `chunked_1825_4x` Pred vs Actual |
|---|---:|---:|---:|
| **Legacy M30 `predict_prefill_ms` (BF16)** | **68.29 ms** | **62.79%** | 166.7 ms vs 283.8 ms (41.3% under-pred → SLO violation!) |
| **M35 BF16 (default)** | **1.54 ms** (**44.3× lower**) | **5.45%** (**11.5× lower**) | 156.10 ms vs 160.11 ms (2.5% err) |
| **M35 `fp8-frontier`** | **1.06 ms** | **3.35%** | 134.33 ms vs 134.99 ms (0.5% err) |
| **M35 `mxfp8-mlp`** | **0.60 ms** | **3.55%** | 93.56 ms vs 93.13 ms (0.5% err) |
| **M35 `mxfp8-all`** | **0.67 ms** | **4.72%** | 78.16 ms vs 78.62 ms (0.6% err) |

## 2. M35.2 — Mixed Execution: Unified Ragged vs Phase-Separated

Measured comparison on `mixed_1x512_8d` (1×512 prefill + 8 decodes @ c=512; pure decode `8d@512 ≈ 6.8 ms`):

| Precision Mode | Unified Mixed Ragged (M34 Paged Flash) | Phase-Separated (Prefill + Decode) | Winner |
|---|---:|---:|---|
| BF16 | **45.41 ms** | 46.56 ms (`39.76 + 6.8`) | **Unified** (`-1.15 ms`, single weight pass) |
| `fp8-frontier` | **37.60 ms** | 40.07 ms (`33.27 + 6.8`) | **Unified** (`-2.47 ms`) |
| `mxfp8-mlp` | **25.67 ms** | 29.14 ms (`22.34 + 6.8`) | **Unified** (`-3.47 ms`) |
| `mxfp8-all` | **21.06 ms** | 24.88 ms (`18.08 + 6.8`) | **Unified** (`-3.82 ms`) |

**Decision:** Keep **unified single-stream mixed ragged execution** with M34 Paged Hybrid FlashAttention (avoids duplicate weight reads), combined with M35.3 **128-row wave-aligned chunking** (e.g., `q=496` instead of `512` under 8 decodes so $Q=504 \le 512$, avoiding the 5th GEMM tile spill) and strict decode-deadline gating (when heavy decode load approaches `step_budget_ms`, automatically falls back to pure-decode steps to protect TPOT).

## 3. M35.3 & M35.4 — Adaptive Non-Pow2 Scheduling & Separate Online EWMA

- **Eliminated forced power-of-2 chunk fragmentation:** Final chunks consume exact `remaining` (e.g., `289` in 1 step instead of `256+32+1`), while mid-prompt splits align to `page_size=16` boundaries (preserving radix prefix-cache checkpoints) and 128-row GEMM wave boundaries when decodes are co-scheduled.
- **Fixed decode deadline timestamping:** `push_token` now stamps `token_ready_us` (completion time) rather than pre-step `now_us`, aligning `next_token_deadline_us` with actual measured TPOT.
- **Workload-aware TTFT admission:** `admit_request_radix` now uses `predict_request_prefill_ms(prefix, remaining, max_chunk, active_decodes, avg_decode_ctx, prefill_precision) * online_prefill_latency_scale` — never reviving optimistic admission, strictly preserving memory safety and TTFT/TPOT SLOs.
- **Isolated online EWMA regimes:** Added `PrefillRegime::{PurePrefill, MixedPrefillDecode}` (`[0.5, 2.0]`, $\alpha = 0.12$), strictly isolated from the 4 `DecodeRegime`s and exported via `/metrics` (`AdmissionDiagnosticsSnapshot::regime_calibration`). Boundary-truncated steps skip EWMA updates to prevent bias.

## 4. Pure-CPU Verification

- `python3 scripts/check_architecture_boundaries.py`: **PASS** (acyclic DAG, pure-CPU isolation verified).
- `cargo clippy --locked --no-default-features --lib --tests -- -D warnings`: **PASS** (0 warnings).
- `cargo test --locked --no-default-features --lib --quiet`: **51/51 PASS** (including `m35_attention_pairs_and_prefill_cost_model_accuracy` and `m35_adaptive_non_pow2_chunking_wave_alignment_and_isolated_prefill_ewma`).
- `cargo clippy --locked --all-targets --all-features -- -D warnings`: **PASS** (0 warnings).
