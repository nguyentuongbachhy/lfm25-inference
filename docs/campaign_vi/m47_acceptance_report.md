# M47 — Campaign VI Sub-8-bit Weight Compression Acceptance & Integration Readiness Report

- **Date**: 2026-12-16
- **Branch Reviewed**: `research/sensitivity-aware-weight-compression`
- **Frozen Candidate Revision**: `c17d6cd6e074577a8df9645fd67c96a0b7b76661`
- **Frozen Candidate Binary**: `target/release/lfm25-inference` (`SHA-256: 80ca9e12c134157a462d4804fe6a4a4e55deb1e409eae78f7c8749a4604465bd`)
- **Accepted Campaign V Revision**: `11dd631cce24cdca4ebdbfc4f34acdb0511efc05` (with docs-only M38 tip `6a8c46c4426adc4c9178230d0d881b566148621c` on `research/adaptive-prefill-execution`)
- **Frozen Campaign V Baseline Binary**: `target/baseline/lfm25-inference-campaign-v-prebuilt` (`SHA-256: a0fa9b896c89d09648d679fb2bcce278f0059f81dc77519f2cf67abd94d05130`)
- **Main Baseline**: `bdb976ae30b83c3e9019bdc99bf0032263b1d646` (untouched)
- **Final Verdict**: **CONDITIONAL GO**

---

## 1. Commit Ancestry, Provenance & Integration Readiness (M47.1)

### Commit Graph
- `main` (`bdb976ae`): M30 Campaign IV baseline.
- `research/adaptive-prefill-execution` (`6a8c46c4`): 5 commits ahead of `main` (`11dd631` code/docs + 1 docs-only M38 acceptance commit `6a8c46c`).
- `research/sensitivity-aware-weight-compression` (`c17d6cd6`): branches cleanly from `11dd631` + 6 Campaign VI commits (`8987e5e..c17d6cd`).

### Relationship Between `11dd631` and `6a8c46c`
- `c17d6cd` contains **100% of accepted Campaign V production code** (`git diff 11dd631..6a8c46c -- src/ kernels/ Cargo.toml` is empty).
- Exactly **one commit** from `research/adaptive-prefill-execution` is absent from Campaign VI ancestry: `6a8c46c4426adc4c9178230d0d881b566148621c` (`docs(m38): record Campaign V pre-merge acceptance report and bridge evidence`), touching only:
  - `docs/campaign_v/m38_bridge_results.json`
  - `docs/campaign_v/m38_pre_merge_acceptance_report.md`
- **Safe Integration Path (Zero Conflicts)**: Merge `research/adaptive-prefill-execution` (`6a8c46c`) into `main` first (or cherry-pick `6a8c46c`), then merge `research/sensitivity-aware-weight-compression` (`c17d6cd`).

### Verified Artifact Fingerprints (SHA-256)
| Artifact | SHA-256 |
|---|---|
| `models/LFM2.5-1.2B-Instruct/model.safetensors` | `1ba63d9adb03ae43581db0e136e4416febe0441aff7296397bd455fb6017f73a` |
| `models/LFM2.5-1.2B-Instruct/config.json` | `15d6157fb6df3f8272e2fe90e18f57727ccf02a125c94469198b0f3281510185` |
| `models/LFM2.5-1.2B-Instruct/tokenizer.json` | `df1d8d5ec5d091b460562ffd545e4a5e91d17d4a0db7ebe733be34ed374377bd` |
| `docs/serving/m35-adaptive-hardware-ps16.cost-model.json` | `5d26c3533fca8b6fd4babd86d4480f28f830bef24ac2bf28bccaa83da0be55ce` |
| `docs/benchmarks/fp8/selected-policy.json` | `43a6dfa641d42de4d4422a0eecde80a81cc71ec5a982193f728ccead336e2b5d` |
| `docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json` | `e046ff8b8314de70ea06b27454b689777d5320094ada995a5272593705f13e34` |
| `docs/campaign_vi/policies/b1_prot_top40_g32_cvfp8.json` | `ddbdd24d91f1dbba5879333933e6aa00c01344bc47c5b242d2d80a34464da233` |
| `docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json` | `79715217f4db9031e6234b5109c96e6f868a0f9db3c14bc684dac57e974135b2` |
| Frozen Campaign V binary | `a0fa9b896c89d09648d679fb2bcce278f0059f81dc77519f2cf67abd94d05130` |
| Frozen Campaign VI binary (verified unchanged after M47) | `80ca9e12c134157a462d4804fe6a4a4e55deb1e409eae78f7c8749a4604465bd` |

---

## 2. Expanded Independent Quality Acceptance (M47.2)

### Independent Corpus & Pre-Registered Gates
- **Corpus**: `docs/campaign_vi/m47_independent_4k_corpus.json` (`SHA-256: cc87ef5f89cf3ed8...`), **24 sequences × 176 scored tokens = 4,224 scored tokens** (`80`-token prefix + `176`-token scored continuation per sequence), 6 domains (`704` scored tokens/domain): local `/usr/share/doc/` Unix docs, Campaign I–IV architecture docs, Rust/CUDA production source code, JSON/Jinja specs, and freshly authored strictly disjoint multilingual (VI/FR/ZH/DE+ES) and math/logic reasoning passages. Verified zero overlap with M41 calibration/dev/held-out splits.
- **Pre-Registered Strict Opt-In Gate** (frozen prior to execution): `non_finite == 0`, corpus `PPL Δ <= +3.0%`, worst domain `PPL Δ <= +5.0%`, p95 seq `<= +5.0%`, worst seq `<= +8.0%`, `mean_kl <= 0.025`, `p95_kl <= 0.100`, `top1 >= 0.920`, `top5 >= 0.880`, 2K & 4K needle `PASS`, `4/4` JSON valid.
- **Pre-Registered Balanced Reference Gate**: `non_finite == 0`, corpus `PPL Δ <= +5.0%`, `mean_kl <= 0.060`, `top1 >= 0.880`, 2K & 4K needle `PASS`, `4/4` JSON valid.
- **BF16 Reference Self-Consistency**: `max_diff = 0.0` (exact bit-identity); `fullseq_vs_step` tiling delta `0.0937%`.

### Corpus-Level & Downstream Results (Combined Production Regime, `n = 4,224` tokens)
Evidence: `docs/campaign_vi/m47_expanded_quality.json`.

| Policy | Corpus PPL Δ | Worst Domain Δ | p95 / Worst Seq Δ | Mean KL (p95) | Top-1 | Top-5 | Non-Finite | AR-32 Match (pfx) | 2K / 4K Needle | JSON | Strict / Balanced |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **BF16 Reference** | +0.00% | +0.00% | +0.00% / +0.00% | 0.0000 (0.000) | 1.000 | 1.000 | 0 | 100.0% (32.0) | PASS / PASS | 4/4 | Reference |
| **Campaign V FP8** (default) | **+0.28%** | **+1.18%** | +2.16% / +3.44% | **0.0076** (0.024) | **0.957** | **0.943** | 0 | 77.3% (24.0) | PASS / PASS | 4/4 | **PASS / PASS** |
| **Q1** (`16 W4 g=32`) | +2.06% | +4.06% | +4.42% / **+10.31%** | **0.0303** (0.099) | **0.916** | 0.891 | 0 | 54.7% (17.2) | PASS / PASS | 4/4 | **FAIL** / PASS |
| **B1** (`40 W4 g=32`) | +0.90% | +2.81% | +6.64% / +8.53% | **0.0561** (0.189) | 0.891 | 0.857 | 0 | 35.2% (10.5) | PASS / PASS | 4/4 | FAIL / PASS |
| **M1** (`64 W4 g=32`) | +4.59% | **+13.43%** | +23.47% / **+24.11%** | **0.0877** (0.305) | 0.867 | 0.829 | 0 | 32.0% (9.8) | PASS / PASS | 4/4 | **FAIL / FAIL** |

### Per-Domain PPL Δ & Mean KL (`Combined`, 704 tokens/domain)
| Domain | FP8 (dPPL / KL) | Q1 (dPPL / KL) | B1 (dPPL / KL) | M1 (dPPL / KL) |
|---|---:|---:|---:|---:|
| `multilingual_prose` | +1.18% / 0.0089 | +2.34% / 0.0336 | +1.48% / 0.0623 | +3.11% / 0.0993 |
| `out_of_domain_unix_docs` | +0.86% / 0.0069 | +2.58% / 0.0239 | +2.81% / 0.0418 | +3.60% / 0.0621 |
| `reasoning_math_logic` | -0.60% / 0.0070 | +1.06% / 0.0263 | +0.37% / 0.0499 | +0.15% / 0.0777 |
| `source_code_rust_cuda` | -0.69% / 0.0065 | +4.06% / 0.0277 | +1.38% / 0.0519 | **+13.43%** / 0.0810 |
| `structured_json_spec` | +0.19% / 0.0080 | -0.43% / 0.0361 | -0.93% / 0.0671 | -0.55% / 0.1143 |
| `systems_architecture_prose` | +0.72% / 0.0085 | +2.84% / 0.0340 | +0.34% / 0.0638 | **+8.47%** / 0.0915 |

*(Note: Small negative PPL deltas on `structured_json_spec` do NOT indicate quality improvement — `B1` and `M1` simultaneously show high distributional drift `KL = 0.067–0.114` and lower `top1 = 0.848–0.865`. Expanding beyond 4,224 to 16,384 tokens was unnecessary because `Q1`'s `mean_kl = 0.0303` exceeds `0.025` across 5 of 6 domains, resolving classification uncertainty decisively.)*

### Separated Prefill-Only vs Decode-Only vs Combined Quantization Attribution (`n = 4,224`)
| Policy | Prefill-Only Handoff (`W4 pref → BF16 dec`) | Decode-Only (`BF16 pref → W4 dec`) | Combined (`W4 pref → W4 dec`) | Prefill-Only Full-Seq (`M=255 dequant+BF16`) |
|---|---:|---:|---:|---:|
| **Q1** | PPL +0.34% / KL **0.0027** / top1 0.977 | PPL +2.00% / KL **0.0279** / top1 0.924 | PPL +2.06% / KL **0.0303** / top1 0.916 | PPL +1.91% / KL 0.0256 / top1 0.924 |
| **B1** | PPL -0.79% / KL **0.0077** / top1 0.966 | PPL +1.75% / KL **0.0485** / top1 0.900 | PPL +0.90% / KL **0.0561** / top1 0.891 | PPL +0.94% / KL 0.0550 / top1 0.896 |
| **M1** | PPL +1.50% / KL **0.0195** / top1 0.938 | PPL +3.04% / KL **0.0694** / top1 0.880 | PPL +4.59% / KL **0.0877** / top1 0.867 | PPL +4.71% / KL 0.0859 / top1 0.875 |

**Key Finding**: **80–92%** of total combined KL divergence originates from the per-step W4 decode pass, while **8–22%** originates from W4 prefill KV/conv state perturbation; the two components compose nearly additively (`0.0027 + 0.0279 ≈ 0.0303`, `0.0077 + 0.0485 ≈ 0.0561`, `0.0195 + 0.0694 ≈ 0.0877`). Notably, `Q1` in `RetainBf16Reference` (`decode_only`) passes `top1 = 0.924` and `worst_seq = +7.88%`, whereas `CompressedDeployment` (`combined`) tips narrowly past the strict gate (`KL = 0.0303`, `top1 = 0.916`, `worst_seq = +10.31%`).

---

## 3. Final Policy Classification & Runtime Safeguards (M47.3)

### Explicit 4-Tier Classification
| Classification | Policies | Evidence & Contract |
|---|---|---|
| **Default / Reference** | `BF16` (`--disable-fp8-policy`), `Campaign V FP8` (default) | Exact BF16 reference (`0.0` self-diff) and strict-gate-verified FP8 decode (`+0.28%` PPL, `KL=0.0076`, `top1=0.957`). Default runtime behavior is 100% preserved. |
| **Quality-Accepted Opt-In** | *(None in Campaign VI)* | `Q1` missed the pre-registered 4K strict gate (`KL=0.0303 > 0.025`, `top1=0.916 < 0.920`, `worst_seq=+10.31% > +8.0%`) and therefore is NOT promoted to strict quality-accepted opt-in. |
| **Experimental Quality-Trade-Off (Opt-In Only)** | `q1_prot_top16_g32_cvfp8` (conservative), `b1_prot_top40_g32_cvfp8` (balanced), `m1_prot_top64_g32_lmfp8` (aggressive memory/speed; degrades code `+13.4%` / worst seq `+24.1%`) | Explicit `--w4-policy <path>` required. Never auto-loaded. Preserves 2K/4K needle retrieval and `4/4` JSON with zero non-finite outputs, trading distributional fidelity (`KL = 0.030–0.088`) for `-20%` to `-48%` C=1 TPOT and `+20.6%` to `+56.5%` KV capacity. |
| **Rejected** | Uniform full-model NVFP4/W4 without early-layer protection; legacy BF16 `(scale, zero)` recipes; unvalidated policies | Blocked by sensitivity screening (M40/M42) and runtime `W4CompressionPolicy::validate` recipe/provenance checks. |

### Live Safeguard Verification (`docs/campaign_vi/m47_safeguards_audit.json`)
All **14/14** live CLI checks passed against frozen binary `80ca9e12`:
- Default execution never auto-loads W4 (`exit=0`, zero W4 activation).
- `--w4-policy ... --w4-residency compressed` combined with `--prefill-precision mxfp8-mlp | mxfp8-all | fp8-frontier` -> rejected (`exit=1`).
- `--w4-policy` combined with `--calibrate-fp8` / `--benchmark-fp8` -> rejected (`exit=1`).
- Malformed JSON, `schema_version=2`, legacy `bf16_scale_zero` recipe, mismatched `model_weights_sha256_prefix`, `<8`-char hex prefix, `mse_clip_grid=16`, unknown site name -> all rejected (`exit=1`).
- Compressed residency drops `bf16` tensors (`None`), logs `dropped_bf16=... MiB`, and `bf16_ref()` errors explicitly so compressed mode cannot silently claim exact BF16 reference execution.
- **Documentation/UX Gap Noted**: Policy JSONs in `docs/campaign_vi/policies/*.json` still carry M42 search labels (`quality_first`, `balanced`, `memory_first`), and startup logs do not yet print an explicit `"EXPERIMENTAL quality-trade-off"` warning banner.

---

## 4. Default-Path Performance Bridge (M47.4)

6-pair order-balanced ABBA comparison (`[A,B,B,A] × 3`, 12 sequential server runs) between frozen Campaign V (`A: a0fa9b89`) and frozen Campaign VI default FP8 (`B: 80ca9e12`) under identical serving flags (`/v1/chat/completions` streaming SSE, `max_tokens=64`, warmed CUDA Graphs). Evidence: `docs/campaign_vi/m47_default_abba_bridge.json`.

| Concurrency | Agg tok/s A (mean ± sd) | Agg tok/s B (mean ± sd) | Paired Δ tok/s (95% CI, df=5) | TPOT p50 A / B (Δ) | TPOT p95 A / B | TTFT p50 A / B | Significant (95%)? |
|---|---:|---:|---:|---:|---:|---:|---|
| **C=1** | 179.8 ± 0.7 | 179.6 ± 0.4 | **-0.10%** `[-0.43%, +0.22%]` | 5.36 / 5.38 ms (+0.28%) | 5.50 / 5.52 ms | 15.1 / 15.3 ms | No |
| **C=8** | 1299.2 ± 6.6 | 1295.8 ± 10.3 | **-0.27%** `[-1.40%, +0.87%]` | 5.47 / 5.47 ms (+0.06%) | 5.53 / 5.53 ms | 46.6 / 46.4 ms | No |
| **C=16** | 2334.1 ± 25.1 | 2343.7 ± 8.7 | **+0.41%** `[-0.77%, +1.59%]` | 5.69 / 5.62 ms (-1.14%) | 5.99 / 6.00 ms | 72.0 / 72.9 ms | No |

**Conclusion**: Previously reported ~2.5% single-run C=8/C=16 differences were single-sample variance. Across 6 order-balanced pairs, all deltas are within `-0.27%` to `+0.41%` with 95% CIs within `±1.6%` straddling zero. **No reproducible material default-path regression exists**; no code modification was warranted.

---

## 5. Compressed Prefill Bottleneck Attribution (M47.5)

Evidence: `docs/campaign_vi/m47_compressed_prefill_char.json`.

### Kernel Breakdown on `ffn_gate_up (16384×2048)` Across Dispatch Boundaries (`M=2→3`, `M=32→33`)
| M | BF16 GEMM | Standalone Dequant (`298 GB/s`) | Dequant + BF16 | Fused W4 (GEMV / WMMA) | Active Path (threshold=32) | vs BF16 |
|---:|---:|---:|---:|---:|---|---:|
| 1 | 0.198 ms | 0.289 ms | 0.448 ms | **0.046 ms** (GEMV) | fused_w4_gemv | -77.0% |
| 2 | 0.205 ms | 0.289 ms | 0.413 ms | **0.070 ms** (GEMV) | fused_w4_gemv | -65.8% |
| 3 | 0.187 ms | 0.289 ms | 0.407 ms | **0.078 ms** (WMMA) | fused_w4_wmma | -58.0% |
| 16 | 0.189 ms | 0.289 ms | 0.415 ms | **0.081 ms** (WMMA) | fused_w4_wmma | -57.2% |
| 32 | 0.223 ms | 0.289 ms | 0.490 ms | **0.160 ms** (WMMA) | fused_w4_wmma | -28.1% |
| **33** | 0.202 ms | 0.289 ms | **0.439 ms** | **0.220 ms** (WMMA) | dequant_plus_bf16 | **+116.8%** |
| 128 | 0.259 ms | 0.289 ms | 0.504 ms | 0.575 ms (WMMA) | dequant_plus_bf16 | +94.1% |
| 256 | 0.509 ms | 0.289 ms | 0.729 ms | 1.326 ms (WMMA) | dequant_plus_bf16 | +43.3% |
| 512 | 1.148 ms | 0.289 ms | 1.370 ms | 2.426 ms (WMMA) | dequant_plus_bf16 | +19.3% |

### Full-Model E2E Prefill & Mixed-Step Interference (`B=4` decode @ ctx=512 + prefill chunk)
| Workload | FP8/BF16 Baseline | Q1 Compressed (Δ) | M1 Compressed (Δ) |
|---|---:|---:|---:|
| Pure Prefill `M=16` | 7.62 ms | 6.68 ms (-12.3%) | 6.04 ms (-20.8%) |
| Pure Prefill `M=32` | 8.55 ms | 7.89 ms (-7.7%) | 7.42 ms (-13.2%) |
| Pure Prefill **`M=33`** | 8.08 ms | 11.43 ms (**+41.5%**) | 14.00 ms (**+73.4%**) |
| Pure Prefill `M=128` | 13.98 ms | 16.41 ms (+17.4%) | 19.60 ms (+40.2%) |
| Pure Prefill `M=256` | 20.72 ms | 23.75 ms (+14.6%) | 26.84 ms (+29.5%) |
| Pure Prefill `M=512` | 39.74 ms | 43.07 ms (+8.4%) | 46.52 ms (**+17.1%**) |
| Mixed `B=4 + chunk=32` (`M=36`) | 8.89 ms | 14.10 ms (**+58.5%**) | 14.67 ms (**+65.0%**) |
| Mixed `B=4 + chunk=128` (`M=132`) | 16.49 ms | 19.53 ms (+18.4%) | 22.76 ms (+38.1%) |
| Mixed `B=4 + chunk=512` (`M=516`) | 45.28 ms | 48.75 ms (+7.7%) | 51.62 ms (+14.0%) |

**Root Cause & Future Research Recommendation**:
- **>90%** of the compressed prefill penalty is fixed-cost DRAM traffic from dequantizing W4+FP16 scales (`0.625 B/param` read) to the `64 MiB` BF16 scratch (`2.0 B/param` write) and re-reading BF16 in `cuBLASLt` (`+3.0–3.4 ms` for `Q1`, `+5.6–6.8 ms` for `M1`). Host submission overhead is minor (`10–18 us` vs `3–7 us`, `<0.5 ms` total).
- At `M=33` (and mixed `B=4 + chunk=32`, total `M=36`), the hard `M=32` crossover switches prematurely while fused W4 WMMA is still `2.0x` faster than `dequant+BF16` (`0.220` vs `0.439 ms`).
- **Recommendation**: Extending fused-dequant GEMM (Marlin-style W4A16 Tensor Core kernel) has high E2E ceiling (**`-23%` to `-42%`** latency recovery in `M=33..256` interactive/mixed prefill + freeing `64 MiB` scratch), **justifying a separate future research task only if compressed W4 serving is promoted for mixed/chunked-prefill production**; at `M >= 512`, BF16 compute dominates (`~14.6%` ceiling, approaching BF16 parity).

---

## 6. Memory-Capacity Reconciliation & Operational Consistency (M47.6)

### Exact Byte-Level Memory & KV Capacity Reconciliation (Frozen `80ca9e12`, VRAM Limit = `8,151 MiB`)
Evidence: `docs/campaign_vi/m47_memory_ops_consistency.json`. Analytical weights match runtime-reported resident weights within `<= 0.1 MiB`.

| Config | W4 Payload + FP16 Scales | Retained BF16 + FP8 | Total Weights | Dequant Scratch | KV Arena | CUDA Pool & Runtime | Idle / Peak VRAM | KV Pages (Tokens) | Δ vs Equiv KV Baseline | Δ vs BF16 KV Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `default_fp8` + BF16 KV | 0 + 0 MiB | 2232.2 + 496.0 MiB | 2728.2 MiB | 0 MiB | 2492.2 MiB | 816.6 MiB | 6037 / 6037 MiB | 13,292 (212,672) | +0.0% | +0.0% |
| `default_fp8` + FP8 KV | 0 + 0 MiB | 2232.2 + 496.0 MiB | 2728.2 MiB | 0 MiB | 2345.7 MiB | 835.1 MiB | 5909 / 5909 MiB | 25,021 (400,336) | +0.0% | +88.2% |
| `q1_comp` + BF16 KV | 212.0 + 53.0 MiB | 1384.2 + 304.0 MiB | **1953.2 MiB** | 64 MiB | 3004.3 MiB | 1047.5 MiB | 6005 / **6007** MiB | 16,023 (256,368) | **+20.6%** | +20.6% |
| `q1_comp` + FP8 KV | 212.0 + 53.0 MiB | 1384.2 + 304.0 MiB | **1953.2 MiB** | 64 MiB | 2827.6 MiB | 1096.2 MiB | 5877 / 5877 MiB | 30,161 (482,576) | **+20.5%** | +126.9% |
| `b1_comp` + BF16 KV | 386.0 + 96.5 MiB | 688.2 + 128.0 MiB | **1298.7 MiB** | 64 MiB | 3548.2 MiB | 1190.1 MiB | 6037 / 6037 MiB | 18,924 (302,784) | **+42.4%** | +42.4% |
| `b1_comp` + FP8 KV | 386.0 + 96.5 MiB | 688.2 + 128.0 MiB | **1298.7 MiB** | 64 MiB | 3339.7 MiB | 1206.6 MiB | 5845 / 5845 MiB | 35,623 (569,968) | **+42.4%** | +168.0% |
| `m1_comp` + BF16 KV | 458.5 + 114.6 MiB | 398.2 + 128.0 MiB | **1099.4 MiB** | 64 MiB | 3900.4 MiB | 1069.2 MiB | 6069 / **6071** MiB | 20,802 (332,832) | **+56.5%** | +56.5% |
| `m1_comp` + FP8 KV | 458.5 + 114.6 MiB | 398.2 + 128.0 MiB | **1099.4 MiB** | 64 MiB | 3671.0 MiB | 1042.6 MiB | 5813 / 5813 MiB | 39,157 (626,512) | **+56.5%** | +194.6% |

*(W4 `g=32` storage is `0.50 B/param` packed + `0.125 B/param` FP16 `(scale, zero)` = `0.625 B/param` = `5.0 bits/param`. The `~230–350 MiB` higher CUDA pool residual under compressed modes includes the `64 MiB` dequant scratch plus CUDA allocator pool retention from startup BF16 deallocation.)*

### Live W4 Operational Consistency (`Q1` and `M1` on Frozen `80ca9e12`)
- **Prefix-Cache Reuse**: `Q1` cold `74.29 ms → warm 27.12 ms` (`-63.5%` TTFT, `44` radix pages); `M1` cold `77.90 ms → warm 28.75 ms` (`-63.1%` TTFT, `44` radix pages).
- **Mid-Stream Client Cancellation**: 4 concurrent sockets aborted after 3 chunks -> `cancelled_total = 4`, `active_slots = 0`, `kv_reserved_pages = 0`, post-cancel recovery request `OK` on both `Q1` and `M1`.
- **CUDA Graph Reuse (`C=1` repeated 3×)**: `Q1 = [4.37, 4.24, 4.31] ms`; `M1 = [2.89, 2.76, 2.77] ms`.
- **Mixed Prefill/Decode `C=12` Burst**: `12/12` OK on both (`Q1 p50 = 5.24 ms`, `peak = 6,007 MiB`; `M1 p50 = 5.03 ms`, `peak = 6,071 MiB`), zero WDDM spill (`< 8,151 MiB`), `active_slots = 0`, `kv_reserved_pages = 0` after drain.
- **M46 Audit Remediation Verification**: Commit `c17d6cd` remediated all 9 independent audit findings (`1 Critical, 4 Major, 4 Minor`), independently signed off `ALL 9/9 PASS` (`aaad7b6d`) alongside `0`-error Compute Sanitizer `memcheck`/`racecheck`, `52/52` CPU tests, and `161/161` CUDA release tests.

---

## 7. Remaining Limitations

1. **No W4 Policy Passes the Pre-Registered Strict 4K Quality Gate**: Even `Q1` (`16 W4`) sits at `KL = 0.0303`, `top1 = 0.916`, `worst_seq = +10.31%` on 4,224 independent tokens; `M1` (`64 W4`) degrades code (`+13.43%`) and worst-case sequences (`+24.11%`).
2. **Compressed Prefill & Mixed-Step `M=33..256` Latency Penalty**: Fixed dequantization cost (`+3.0–6.8 ms`) and a sharp `M=32→33` cliff penalize chunked/mixed steps (`+58.5%` to `+65.0%` on `B=4 + chunk=32`).
3. **Experimental Metadata/Banner Polish**: Policy JSONs still carry M42 search class names (`quality_first`, `balanced`, `memory_first`), and startup logs do not explicitly label `Q1`/`B1`/`M1` as experimental quality-trade-off modes.
4. **Hardware-Specific Scope**: SM120 / RTX 5060 Laptop GPU (`8,151 MiB`), LFM2.5-1.2B-Instruct only; multi-hour endurance and external advisory scanning remain outside M47 scope.

---

## 8. Integration Recommendation & Final Verdict

**Verdict: CONDITIONAL GO**

Campaign VI is technically sound, zero-regression on the default FP8 path, operationally clean under stress/cancellation/prefix-caching, and verified by independent audit and Compute Sanitizer. It is ready for integration into `main` **subject to three explicit owner confirmations/conditions**:

1. **Preserve Campaign V M38 Docs via Ordered Merge**: Merge `research/adaptive-prefill-execution` (`6a8c46c`) into `main` first (or cherry-pick `6a8c46c`), then merge `research/sensitivity-aware-weight-compression` (`c17d6cd`) — zero conflicts.
2. **Enforce Experimental Classification for All W4 Policies**: Keep Campaign V FP8 as the sole default; classify `Q1`, `B1`, and `M1` explicitly as opt-in **Experimental quality-trade-off** policies (do not represent `Q1` as meeting the strict 4K quality gate, and update policy metadata/startup warnings either pre-merge or in a small follow-up hygiene commit).
3. **Accept Documented Compressed-Prefill Trade-Off**: Acknowledge the `+8–17%` (`M=512`) and `+41–73%` (`M=33` / mixed `chunk=32`) compressed prefill overhead as a documented limitation of opt-in `--w4-residency compressed` (with threshold tuning or Marlin-style large-M W4A16 GEMM deferred to a separate future campaign if needed).
