# Campaign VI — M41 Layer-Wise Sensitivity & M42 Precision Policy Pareto Frontier

## 1. Strictly Disjoint Dataset Provenance (`docs/campaign_vi/m41_datasets.json`)

| Split | Domains Covered | Usage | SHA-256 Prefix |
|---|---|---|---|
| **Calibration (A)** | Technical EN, Rust code, JSON | Reserved for optional salience stats (W4A16 Asym MSE-clip is data-free per group) | Recorded in `m41_sensitivity_matrix.json` |
| **Policy-Search / Dev (B)** | Multilingual (EN/VI/FR/ZH), Python code, JSON, math reasoning, long-context needle (80 teacher-forced decode observations) | M41 77-site screening, M41.3 interaction study, M42 Pareto search | Recorded in `m41_sensitivity_matrix.json` |
| **Final Held-Out Acceptance (C)** | Disjoint multilingual (EN/VI/FR/ZH), SQL+Rust code, JSON, math reasoning, long-context needle | **STRICTLY UNTOUCHED** in M41–M42; reserved for M45 final evaluation | Recorded in `m41_sensitivity_matrix.json` |

Dev BF16 reference: `mean NLL = 1.2007`, `PPL = 3.32`. Campaign V 16-site FP8 baseline on Dev: `KL = 0.00312`, `top1 = 100.0%`, `hidden_nrmse = 0.0675`.

## 2. M41 Layer-Wise 77-Site Sensitivity Findings (`docs/campaign_vi/m41_sensitivity_matrix.json`)

1. **Early layers (`layers.0..1`) and `attention.value` (`layers.2`, `layers.5`) dominate downstream sensitivity**:
   - Top-5 most sensitive sites under `W4 Asym g=64`: `layers.1.mlp.down` (`KL=0.00597`, `g32=0.00258`), `layers.2.attention.value` (`KL=0.00592`, `g32=0.00590`), `layers.1.mlp.gate_up` (`KL=0.00586`), `layers.0.conv.output` (`KL=0.00555`), `layers.5.attention.value` (`KL=0.00457`).
   - By comparison, rejected W4A4 NVFP4 produced `KL = 0.03075` on a **single** `layers.8.mlp.gate_up` site — **5×–15× worse** than our W4A16 single-site errors.
2. **Group size `g=32` (`5.0 bpp`) dramatically beats `g=64` (`4.5 bpp`) on full-model perplexity & cosine**:
   - Across all multi-site sweeps, `g=64` shifted dev PPL upward by `+5% to +10%`, whereas `g=32` stayed within `-3.7% to +1.7%` with `lCos = 0.978–0.991` at only `~6–7%` higher M=1 latency.
3. **Sub-additive error compounding (`0.48×–0.68×` of linear sum)**:
   - `all_mlp_32_g32`: `sumKL = 0.0538`, `actualKL = 0.0292` (`0.54×` ratio), `top1 = 91.2%`.
   - `all_conv_20_g32`: `sumKL = 0.0243`, `actualKL = 0.0166` (`0.68×` ratio), `top1 = 96.3%`, `hNRMSE = 0.1456`.
   - `all_mlp_conv_52_g32`: `sumKL = 0.0782`, `actualKL = 0.0467` (`0.60×` ratio), `top1 = 92.5%`.
   - Consecutive MLP layers `layers.6..11` (`consec_mlp_l6_l11_g64`): `ratio = 0.94×` (near-additive within consecutive layers, sub-additive across heterogeneous conv/attn/MLP blocks).

## 3. M42 Precision Allocation Algorithm & Validated Pareto Frontier (`docs/campaign_vi/m42_policy_pareto.json`)

**Algorithm**: Early-layer-protected greedy Multiple-Choice Knapsack (`early_layer_protected_sensitivity_per_mb_mckp`), ranking body sites by `(w4_g32_mean_kl × sensitivity_penalty) / mb_saved` (with `4.0×` protection weight on `layers.0..1` and `2.5×` on `attention.value`), evaluating 26 total candidate policies across two sweeps (13 unprotected + 13 early-layer-protected) end-to-end on the dev split.

### Representative Validated Pareto Frontier (vs Campaign V baseline: `1,820.3 MB` M=1 traffic, `2,860.5 MB` resident linear weights, `5.57 ms` M=1 TPOT)

| Policy (`docs/campaign_vi/policies/`) | Class | W4 g32 / FP8 / BF16 | M=1 Traffic (Δ vs CV) | Est. M=1 TPOT (Speedup) | Compressed VRAM Saved | Dev KL | Dev Top-1 | Logit Cos | Hidden Cos | Dev PPL Δ | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`q1_prot_top16_g32_cvfp8`** | Quality-First | 16 / 9 / 52 | **1,410.3 MB (-22.5%)** | 4.88 ms (1.14×) | **1,182 MB** | **0.0161** | **96.3%** | **0.9907** | **0.9828** | +1.70% | **ACCEPTED** |
| **`b1_prot_top40_g32_cvfp8`** | Balanced | 40 / 1 / 36 | **1,093.1 MB (-39.9%)** | **3.93 ms (1.42×)** | **1,499 MB** | **0.0310** | **93.8%** | **0.9841** | **0.9728** | +1.27% | **ACCEPTED** |
| **`m1_prot_top64_g32_lmfp8`** | Memory+Speed | 64 / 1 / 12 | **884.1 MB (-51.4%)** | **3.38 ms (1.65×)** | **1,708 MB** | **0.0425** | **92.5%** | **0.9783** | **0.9621** | -3.68% | **ACCEPTED** |
| **`m2_prot_top68_g32_lmbf16`** | Max-Memory (0 FP8) | 68 / 0 / 9 | **936.1 MB (-48.6%)** | 3.67 ms (1.52×) | **1,924 MB** | **0.0441** | **91.2%** | **0.9765** | **0.9561** | -5.64% | **ACCEPTED** |
| `a1_all76_g32_lmfp8` | Aggressive | 76 / 1 / 0 | 781.7 MB (-57.1%) | 3.10 ms (1.80×) | 1,810 MB | 0.0699 | 90.0% | 0.9700 | 0.9397 | -7.23% | **REJECTED** (KL>0.05) |
| `a2_all77_g64` | Aggressive | 77 g64 / 0 / 0 | 658.2 MB (-63.8%) | 2.79 ms (2.00×) | 1,934 MB | 0.0766 | 91.2% | 0.9600 | 0.9259 | +8.80% | **REJECTED** (KL & PPL) |

**Key takeaway**: Sensitivity-aware protection of just the **12 most critical sites** (`m1_prot_top64_g32_lmfp8`) reduces dev KL by **45%** vs uniform all-77 W4 (`0.0425` vs `0.0766`) while still cutting M=1 logical traffic by **`-51.4%`** and resident linear weight memory by **`1,708 MB`** (`~1.63 GiB`).
