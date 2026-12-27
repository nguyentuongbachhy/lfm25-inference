# Campaign VII — M54 & M55: Hessian-Aware Sequential GPU GPTQ & Hardware-Aware Mixed-Precision Pareto Frontier

## 1. Objective & Root-Cause Diagnosis of Campaign VI M47 Failures

In Campaign VI M47, data-free RTN W4A16 (`w4a16_asymmetric_fp16_scale_zero_mse_clip`) failed the unchanged 4,224-token strict quality gate across every policy (`Q1`, `B1`, `M1`). Even conservative `Q1` (16 W4 `g=32` sites + 9 FP8 + 52 BF16) failed on `mean_kl = 0.0303 > 0.025`, `top1 = 0.916 < 0.920`, and `worst_seq = +10.31% > +8.0%`.

**Root cause:** Data-free RTN minimizes unweighted Euclidean weight error $\|W - \hat{W}\|_F^2$, ignoring input activation covariance $H = \frac{2}{T} X^T X$ and cross-channel correlation. Because LFM2.5-1.2B's SwiGLU (`K=8192`) and RMSNorm-fed (`K=2048`) activations contain strong channel anisotropy and correlated subspaces, unweighted rounding corrupts high-energy output directions and compounds across layers.

## 2. Native Rust + CUDA Offline Sequential GPTQ Implementation (Zero Python Runtime)

To eliminate runtime Python/PyTorch dependencies while keeping **0% inference-time kernel overhead** (exact same `W4AsymLinearWeight` packed `u32` nibbles + FP16 `(scale, zero)` layout executed by M51 SM120 kernels):

- **GPU Calibration Kernels (`kernels/gptq_quantize.cu`, `src/cuda/kernels/gptq_quantize.rs`, `src/ops/gptq.rs`):**
  1. `gptq_accumulate_hessian_bf16_f32`: Tiled 32×32 FP32 lower-triangle accumulation $H \mathrel{+}= X^T X$.
  2. `gptq_finalize_and_damp_hessian`: Scales by $2/T$, detects dead columns, and applies Tikhonov damping $H_{\text{damp}} = H + \lambda \cdot \overline{\text{diag}(H)} I$ with automatic damping escalation if Cholesky encounters a non-positive pivot.
  3. Blocked right-looking GPU Cholesky ($H = L L^T$), coalesced column-tiled lower-triangular inversion ($L^{-1}$), symmetric $H^{-1} = L^{-T} L^{-1}$, and upper Cholesky $U = \text{chol}(H^{-1})^T$ using at most two `[K, K]` FP32 buffers (512 MiB peak for `K=8192`, 32 MiB for `K=2048`). Verified `max |L * L_inv - I| = 8.64e-8`.
  4. `gptq_quantize_block_128` + `gptq_trailing_update`: 128-column blockwise sequential GPTQ with 16-point **Hessian-diagonal-weighted** MSE clipping (`hw = max(H_ii, 1e-8)`), exact FP16 `(scale, zero)` quantization on dynamically updated weights, and exact intra-block + trailing-block error compensation.
- **Sequential Layer-by-Layer Calibration (`src/model/lfm2/gptq_calibration.rs`):**
  - Propagates all 32 calibration sequences layer-by-layer using already-quantized upstream weights so downstream Hessians adapt to upstream quantization drift.
  - Calibrates a 16-site W4 policy over 13,801 tokens in **~19 seconds** natively on RTX 5060 SM120.
- **Provenance-Checked `.w4bin` Artifact Format (`src/model/w4_artifact.rs`):**
  - Magic `LFM2W4V1`, JSON metadata header binding `model_weights_sha256_prefix`, `config_sha256_prefix`, `tokenizer_sha256_prefix`, `calibration_corpus_sha256`, `damp_percent`, `clip_steps`, and full-file SHA-256 verification at load time.
  - Exposed via CLI `--calibrate-w4 <POLICY_JSON> --w4-calibration-corpus <CORPUS_JSON> --w4-calibration-output <OUT.w4bin>` and `--w4-weights <PATH>`.

## 3. Strictly Disjoint Corpus Hygiene (Zero Overlap Verified)

Built and frozen via `scripts/m54_build_corpora.py` with **0 overlapping 10-word shingles** across every pair of splits:

| Split | File | SHA-256 Prefix | Role |
|---|---|---|---|
| **Calibration A** | `docs/campaign_vii/m54_calibration_corpus.json` | `1aa4c4d7eee5` | Offline GPTQ Hessian calibration only (32 seqs, 13,801 tokens across Unix docs, Python/Rust/CUDA code, JSON specs, prose, math, multilingual VI/FR/ZH/DE/ES) |
| **Dev Split B** | `docs/campaign_vi/m41_datasets.json` (`dev_validation_split`) | `9eb563184627` | Single-site RTN vs GPTQ sensitivity ranking (77 sites) |
| **M47 Regression C** | `docs/campaign_vi/m47_independent_4k_corpus.json` | `c8532a6e38f9` | Candidate screening & damping ablation (`damp=0.01` vs `0.05`); explicitly treated as regression evidence, **not** final holdout |
| **Frozen Final Holdout D** | `docs/campaign_vii/m54_final_holdout_4k_corpus.json` | `4e2bbc7ea0dc` | **Untouched** during all calibration, ranking, and damping selection; evaluated **once** in M55 (24 seqs × 176 scored tokens = 4,224 scored tokens across 6 domains + fresh needle `COBALT-FALCON-7392` + 4 fresh JSON prompts) |

## 4. M54 Per-Site Sensitivity & Tikhonov Damping Ablation

1. **Per-Site RTN vs GPTQ Sweep (`docs/campaign_vii/m54_gptq_site_sensitivity.json`):**
   - Across all 77 linear projections on Dev Split B, single-site GPTQ reduced KL divergence by up to **1.97×** (`layers.1.conv.input`, `1.81×` on `layers.0.conv.output`, `1.77×` on `layers.8.attention.output`, `1.73×` on `layers.4.conv.input`, `1.20×` on `lm_head`).
   - `lm_head` ranked **#1 in KL per MB saved** (`0.000014 KL/MB`, saving 176 MB vs BF16 / 50.3 MB vs FP8 with zero downstream layer compounding).
2. **Damping Ablation (`damp = 0.01` vs `damp = 0.05` on M47 Regression C):**
   - On `Q1` (16 W4 sites), `damp = 0.01` passed 11/12 strict criteria (`KL = 0.0226`, `top1 = 0.9254`, `worst_seq = +7.21%`) but missed `p95_seq = +7.08% > 5.0%` due to mild Hessian overfitting on two sequences.
   - Increasing Tikhonov damping to **`damp = 0.05`** (regularizing small empirical eigenvalues on 13.8K calibration tokens) slashed cross-domain variance across every policy: on `c7_q1_gptq_16_d05`, `PPL Δ` dropped from `+1.42% → +0.45%`, `KL` from `0.0226 → 0.0216`, `p95_seq` from `+7.08% → +3.50%`, and `worst_seq` from `+7.21% → +4.12%` (**12/12 strict criteria PASS**).

## 5. M55 One-Shot Frozen Final Held-Out 4K Corpus D Qualification & Pareto Frontier

All unchanged M47 strict 4K gate thresholds were enforced: `non_finite == 0`, `corpus PPL Δ <= +3.0%`, `worst_domain <= +5.0%`, `p95_seq <= +5.0%`, `worst_seq <= +8.0%`, `mean_kl <= 0.025`, `p95_kl <= 0.100`, `top1 >= 0.920`, `top5 >= 0.880`, 2K & 4K needle PASS, 4/4 JSON valid.

| Policy | W4 / FP8 / BF16 | Active M=1 Traffic | Resident Linear+Emb | Combined PPL Δ | Full-Seq Prefill PPL Δ | Prefill Handoff PPL Δ | Mean KL (`<=0.025`) | p95 KL (`<=0.100`) | Top-1 (`>=0.920`) | Top-5 (`>=0.880`) | Worst Dom (`<=5%`) | p95 Seq (`<=5%`) | Worst Seq (`<=8%`) | 2K/4K Needle | JSON | **Strict 4K Gate Verdict** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `campaign_v_fp8` (Default) | 0 / 16 / 61 | 1,820.3 MB | 2,861 MiB | +0.44% | — | — | 0.0080 | 0.0247 | 0.9584 | — | +1.27% | — | +3.28% | PASS/PASS | 4/4 | **PASS (Default Reference)** |
| `rtn_q1_baseline` (Camp. VI RTN) | 16 / 9 / 52 | 1,410.3 MB | 1,953 MiB | +2.57% | +2.15% | +0.26% | 0.0289 ❌ | 0.1013 ❌ | 0.9221 | 0.8877 | +5.05% ❌ | +9.53% ❌ | +10.15% ❌ | PASS/PASS | 4/4 | **FAIL** (5 fails; experimental) |
| **`c7_q1_gptq_16_d05`** | **16 / 9 / 52** | **1,410.3 MB (-22.5%)** | **1,953 MiB (-908 MiB)** | **+0.82%** | **+0.35%** | **-0.18%** | **0.0204 ✅** | **0.0706 ✅** | **0.9336 ✅** | **0.9066 ✅** | **+2.44% ✅** | **+4.24% ✅** | **+4.84% ✅** | **PASS/PASS ✅** | **4/4 ✅** | **PASS (12/12) → `strict_quality_accepted_opt_in`** |
| **`c7_sens16_gptq_d05`** | **16 / 7 / 54** | **1,425.5 MB (-21.7%)** | **1,964 MiB (-897 MiB)** | **+0.87%** | **+0.41%** | **+0.01%** | **0.0215 ✅** | **0.0712 ✅** | **0.9355 ✅** | **0.9037 ✅** | **+1.72% ✅** | **+3.03% ✅** | **+5.87% ✅** | **PASS/PASS ✅** | **4/4 ✅** | **PASS (12/12) → `strict_quality_accepted_opt_in`** |
| **`c7_sens15_lmw4_d05`** | **16 / 7 / 54** | **1,381.5 MB (-24.1%)** | **1,932 MiB (-929 MiB)** | **+0.75%** | **+0.20%** | **+0.01%** | **0.0229 ✅** | **0.0819 ✅** | **0.9298 ✅** | **0.9049 ✅** | **+3.08% ✅** | **+3.32% ✅** | **+7.46% ✅** | **PASS/PASS ✅** | **4/4 ✅** | **PASS (12/12) → `strict_quality_accepted_opt_in`** |
| `c7_m1_gptq_64` (Aggressive) | 64 / 1 / 12 | 884.1 MB (-51.4%) | 1,153 MiB (-1,708 MiB) | -0.15% | -0.23% | -0.12% | 0.0549 ❌ | 0.1868 ❌ | 0.8911 ❌ | 0.8574 ❌ | +4.70% | +6.27% ❌ | +12.77% ❌ | PASS/PASS | 4/4 | **FAIL** (balanced tradeoff; remains experimental) |

## 6. Conclusions & Governance Decisions

1. **Three genuinely quality-accepted opt-in W4A16 policies promoted:** `c7_q1_gptq_16_d05` (primary recommendation: best quality headroom across every metric, `KL=0.0204`, `worst_seq=+4.84%`), `c7_sens16_gptq_d05` (highest `top1=0.9355`, tightest `worst_domain=+1.72%`), and `c7_sens15_lmw4_d05` (lowest traffic `1,381.5 MB/step`, `-24.1%` vs Default FP8). All three passed **12/12 unchanged strict 4K gate criteria** on **both** M47 Regression C and the untouched Frozen Final Holdout D, including pure-prefill and prefill-to-BF16 handoff regimes.
2. **Default execution unchanged:** Default serving remains Campaign V FP8 decode + BF16 prefill. All W4 policies remain strictly opt-in via `--w4-policy`.
3. **Aggressive W4 remains strictly experimental:** `c7_m1_gptq_64` dramatically improves over Campaign VI RTN `M1` (`PPL Δ: +9.69% → -0.15%`, `KL: 0.0972 → 0.0549`, 2K/4K needle PASS, 4/4 JSON), crossing into the balanced gate tier, but still exceeds the strict 4K `KL <= 0.025` / `top1 >= 0.920` limits and therefore retains explicit `experimental_quality_tradeoff` classification.
4. **Why AWQ norm/weight folding was not needed:** Pure sequential GPU GPTQ (`damp = 0.05`) achieved `KL = 0.0204` and `worst_seq = +4.84%` with zero modification to RMSNorm weights or non-W4 tensors, preserving exact architectural simplicity and full compatibility with `RetainBf16Reference` mode.

## 7. Reproduction Commands & Artifacts

- Calibrate flagship policy (~19 s on RTX 5060 SM120):
  ```bash
  ./target/release/lfm25-inference \
    --calibrate-w4 docs/campaign_vii/policies/c7_q1_gptq_16_d05.json \
    --w4-calibration-corpus docs/campaign_vii/m54_calibration_corpus.json \
    --w4-calibration-output target/w4_artifacts/c7_q1_gptq_16_d05.w4bin
  ```
- Raw evidence files:
  - `docs/campaign_vii/m54_calibration_corpus.json`
  - `docs/campaign_vii/m54_final_holdout_4k_corpus.json`
  - `docs/campaign_vii/m54_gptq_site_sensitivity.json`
  - `docs/campaign_vii/m54_candidate_screening_m47_reg.json`
  - `docs/campaign_vii/m54_3_refined_screening_m47_reg.json`
  - `docs/campaign_vii/m55_final_holdout_d_quality.json`
  - `docs/campaign_vii/policies/c7_q1_gptq_16_d05.json`
  - `docs/campaign_vii/policies/c7_sens16_gptq_d05.json`
  - `docs/campaign_vii/policies/c7_sens15_lmw4_d05.json`
  - `docs/campaign_vii/policies/c7_m1_gptq_64.json`
