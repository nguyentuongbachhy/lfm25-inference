# M33 — Prefill Precision Research (Tensorwide FP8 & Blackwell MXFP8 Block32)

## 1. Pre-Registered Numerical Promotion Gate (M33.3)

Defined prior to candidate evaluation against **exact BF16 prefill with identical BF16 subsequent decode** (preventing decode or KV precision from masking prefill error) on an independent 6-domain natural-text held-out corpus (CUDA/systems, convex optimization math, JSON telemetry spec, Vietnamese, French, German; 144 teacher-forced prefill-to-decode transitions), plus `2,052`-token and `4,097`-token needle retrieval and 4×32-token greedy autoregressive rollouts:

- Non-finite values (`NaN`/`Inf`): `0`
- Teacher-forced relative PPL delta: `<= +1.0%`
- Logit NRMSE: `<= 0.08` (strict target `<= 0.05`)
- Logit cosine similarity: `>= 0.997` (strict target `>= 0.9985`)
- Mean `KL(BF16 || Cand)`: `<= 0.015` nats (strict target `<= 0.008`)
- Top-1 agreement: `>= 93.0%`; Top-5 agreement: `>= 99.5%`
- Long-context (`2K` & `4K`) needle retrieval parity with BF16 reference

## 2. M33.2 Native Blackwell MXFP8 Block32 Feasibility (SM120, CUDA 12.8, `libcublasLt 12.8.5.5`)

**Verified hardware & library support:** Consumer Blackwell RTX 5060 Laptop GPU (`SM120`, `compute_120`) with CUDA `12.8.93` and `libcublasLt.so.12.8.5.5` **natively supports** `CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0` (E4M3 × E4M3 with 1-byte UE8M0 power-of-2 scale per 32 K-elements in `128×4` 512-byte swizzled scale tiles) across ALL tested LFM2.5 linear shapes and arbitrary `M` (including non-128-multiple `M = 32, 289, 1825`), returning `5–7` valid cuBLASLt heuristic algorithms within the existing `32 MiB` workspace.

### Isolated Kernel Comparison (Including Activation Quantization & Scale Generation)

| Shape `(N×K)` | `M` | BF16 (µs) | Static Tensorwide FP8 (µs / ×) | Dynamic Tensorwide FP8 (µs / ×) | **MXFP8 Block32 (µs / × / TFLOP/s)** |
|---|---:|---:|---:|---:|---:|
| `mlp_gate_up (16384×2048)` | 128 | 259.2 | 236.3 (1.10×) | 260.8 (0.99×) | **123.2 (2.10×, 69.7 TF/s)** |
| `mlp_gate_up (16384×2048)` | 289 | 650.5 | 320.8 (2.03×) | 343.0 (1.90×) | **236.8 (2.75×, 81.9 TF/s)** |
| `mlp_gate_up (16384×2048)` | 512 | 1,126.5 | 507.2 (2.22×) | 526.8 (2.14×) | **409.0 (2.75×, 84.0 TF/s; GEMM 291.7 µs)** |
| `mlp_gate_up (16384×2048)` | 1024 | 2,123.5 | 1,156.3 (1.84×) | 1,160.2 (1.83×) | **607.4 (3.50×, 113.1 TF/s)** |
| `mlp_gate_up (16384×2048)` | 1825 | 3,794.2 | 1,913.6 (1.98×) | 1,910.6 (1.99×) | **1,291.1 (2.94×, 94.9 TF/s)** |
| `mlp_gate_up (16384×2048)` | 2048 | 4,060.6 | 2,100.1 (1.93×) | 2,068.2 (1.96×) | **1,327.6 (3.06×, 103.5 TF/s)** |
| `mlp_down (2048×8192)` | 512 | 538.2 | 266.1 (2.02×) | 294.4 (1.83×) | **215.3 (2.50×, 79.8 TF/s; GEMM 140.8 µs)** |
| `mlp_down (2048×8192)` | 1024 | 1,107.1 | 519.9 (2.13×) | 546.3 (2.03×) | **419.4 (2.64×, 81.9 TF/s)** |
| `mlp_down (2048×8192)` | 2048 | 2,074.0 | 1,263.8 (1.64×) | 1,363.1 (1.52×) | **903.6 (2.30×, 76.1 TF/s; GEMM 522.7 µs)** |
| `conv_in (6144×2048)` | 512 | 393.8 | 194.5 (2.03×) | 208.6 (1.89×) | **140.7 (2.80×, 91.6 TF/s)** |
| `conv_in (6144×2048)` | 1024 | 927.2 | 457.5 (2.03×) | 464.4 (2.00×) | **256.8 (3.61×, 100.4 TF/s)** |
| `proj_2048x2048` | 512 | 151.8 | 79.2 (1.92×) | 93.5 (1.62×) | **70.7 (2.15×, 60.8 TF/s)** |
| `attn_kv (512×2048)` | 512 | 53.4 | **34.0 (1.57×)** | 39.7 (1.34×) | 52.7 (1.01×, quant-bound) |

**Key hardware finding:** On consumer Blackwell SM120, native MXFP8 Block32 reaches **100–113 TFLOP/s** (`3.0–3.6×` over BF16's `33–35 TFLOP/s` and `1.5–1.9×` over Tensorwide FP8's `60–67 TFLOP/s`) without any offline activation calibration! On small `N=512` projections (`attn_kv`), quant overhead cancels the GEMM win for `M <= 512`.

## 3. M33.1 & M33.3 Full-Model Held-Out Quality, Latency & VRAM Evaluation

Prefill activation `amax` differs measurably from decode (`0.79×–1.13×` across sample layers), confirming decode scales must not be blindly reused. Complete evidence: [`m33_precision_study.json`](m33_precision_study.json) and [`m33_mxfp8_and_selective_gate.json`](m33_mxfp8_and_selective_gate.json).

| Candidate (Evaluated `M >= 64`; runtime opt-in `M >= 32`) | Sites | +VRAM | Hidden NRMSE | PPL Δ | Logit NRMSE | Cosine | Mean KL | Top-1 | Top-5 | AR-32 Agree | `512` ms (×) | `1024` ms (×) | `2048` ms (×) | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **BF16 Reference** | 0 | 0 MiB | 0.0000 | 0.000% | 0.0000 | 1.00000 | 0.00000 | 100.0% | 100.0% | 100.0% | 42.16 (1.00×) | 86.44 (1.00×) | 178.62 (1.00×) | Default Reference |
| **`tw_dynamic_frontier_15`** | 15 | **0.0 MiB** | **0.0641** | **-0.102%** | **0.0243** | **0.99971** | **0.00212** | **99.3%** | **100.0%** | **72.7%** | **35.2 (1.20×)** | 74.5 (1.16×) | 157.6 (1.13×) | **ACCEPTED (opt-in, zero-VRAM)** |
| **`tw_static_frontier_15`** | 15 | **0.0 MiB** | 0.0664 | -0.132% | 0.0251 | 0.99968 | 0.00203 | 98.6% | 100.0% | **74.2%** | 35.0 (1.21×) | 74.2 (1.17×) | 157.1 (1.14×) | **ACCEPTED (opt-in, zero-VRAM)** |
| **`tw_static_mid_mlp_24`** | 24 | 272.0 MiB | 0.0712 | +0.306% | 0.0309 | 0.99952 | 0.00303 | 97.9% | 100.0% | 62.5% | 31.2 (1.35×) | 67.4 (1.28×) | 146.3 (1.22×) | **ACCEPTED (opt-in)** |
| **`mxfp8_mlp_32`** | 32 | 792.0 MiB | 0.0973 | -0.780% | **0.0457** | **0.99896** | **0.00533** | **95.1%** | **100.0%** | 33.6% | **24.5 (1.72×)** | **52.6 (1.64×)** | **121.6 (1.47×)** | **ACCEPTED (opt-in, SM120)** |
| `mxfp8_mlp_convin_42` | 42 | 917.9 MiB | 0.1157 | -0.588% | 0.0522 | 0.99864 | 0.00745 | 95.8% | 100.0% | 44.5% | 22.8 (1.85×) | 48.9 (1.77×) | 117.1 (1.53×) | **REJECTED (strict needle case diff)**¹ |
| `mxfp8_mlp_conv_52` | 52 | 959.9 MiB | 0.1173 | -0.556% | 0.0527 | 0.99861 | 0.00772 | 96.5% | 100.0% | 44.5% | 22.1 (1.91×) | 47.4 (1.82×) | 115.6 (1.55×) | **REJECTED (strict needle case diff)**¹ |
| **`mxfp8_all_linear_76`** | 76 | 1,018.9 MiB | 0.1209 | -0.588% | 0.0556 | 0.99846 | 0.00852 | **97.9%** | **100.0%** | 33.6% | **20.2 (2.08×)** | **43.6 (1.98×)** | **112.4 (1.59×)** | **ACCEPTED (opt-in, SM120 max speed)** |
| `static_all_linear_76` (TW) | 76 | 620.0 MiB | — | -27.3% | 0.1806 | 0.98367 | 0.17506 | 92.2% | 99.2% | — | 24.2 (1.75×) | — | 125.3 (1.42×) | **REJECTED** (failed KL/NRMSE/Top-1) |
| `dynamic_all_linear_76` (TW) | 76 | 620.0 MiB | — | -12.0% | 0.1142 | 0.99352 | 0.08333 | 95.3% | 100.0% | — | 24.6 (1.71×) | — | 128.6 (1.39×) | **REJECTED** (failed KL/NRMSE/needle) |

¹ *Note:* On the 2048-token needle test, `mxfp8_mlp_convin_42` and `mxfp8_mlp_conv_52` recalled the exact uppercase passkey `"ALPHA-7492-OMEGA"` while BF16 recalled `"Alpha-7492-OMEGA"`; the strict case-sensitive match check marked them failed (`needle_2048_match: false`), so both intermediate subsets remain rejected in favor of `mxfp8_mlp_32` and `mxfp8_all_linear_76`. Lower `AR-32 Agree` (`33.6%`) on MXFP8 reflects greedy autoregressive branching after small prefill logit perturbations (KL `0.005–0.008`, cosine `0.9985–0.9990`, PPL `-0.59%` to `-0.78%`), which is why all approximate prefill modes remain strictly **opt-in**.

**Promotion Policy:** Default prefill remains exact **BF16**. Opt-in prefill precision modes (`fp8-frontier` at `0 MiB` extra VRAM; `mxfp8-mlp` and `mxfp8-all` on SM120 delivering `1.72×–2.08×` prefill speedup) activate for `M >= 32` via explicit `--prefill-precision` / `LFM25_PREFILL_PRECISION` without altering decode precision or default BF16 reference semantics.
