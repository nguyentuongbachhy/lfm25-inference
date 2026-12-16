# Autonomous Engineering Campaign VI — Sensitivity-Aware Sub-8-Bit Weight Compression (M39–M46 Final Report)

## 1. Frozen Baseline & Final Source / Binary Identity

| Identity | Value |
|---|---|
| Repository | `https://github.com/nguyentuongbachhy/lfm25-inference` |
| Campaign V accepted baseline commit | `11dd631cce24cdca4ebdbfc4f34acdb0511efc05` |
| Frozen Campaign V binary SHA-256 | `a0fa9b896c89d09648d679fb2bcce278f0059f81dc77519f2cf67abd94d05130` |
| Campaign VI research branch | `research/sensitivity-aware-weight-compression` |
| **Frozen Campaign VI binary SHA-256** | **`80ca9e12c134157a462d4804fe6a4a4e55deb1e409eae78f7c8749a4604465bd`** |
| Model / Config / Tokenizer SHA-256 prefixes | `1ba63d9a` / `15d6157f` / `df1d8d5e` (`LFM2.5-1.2B-Instruct`, 16 layers: 10 Conv + 6 GQA-4 Attn) |
| Hardware / CUDA / Driver / Rust | NVIDIA GeForce RTX 5060 Laptop GPU (SM120, `8,151 MiB` GDDR7, ~360 GB/s cold DRAM, 32 MB L2), CUDA `12.8.93`, Driver `610.62`, `rustc 1.97.1` |

Inherited Campaign V acceptance gaps closed in M39: C=16 paired decode baseline, 8K–16K single-stream decode baseline, precision guards on `--fused-rms-fp8` / `--fused-swiglu-fp8`, MXFP8 prefill warmup in `warm_serving_path`, and `PrefillWorkspace::effective_intermediate_size()` (`61.6 → 44.03 MiB`, `-17.6 MiB`).

## 2. Exact Resident-Weight & Logical-Traffic Inventory (M39)

77 linear projections (`1,170,210,816` params; embedding tied with `lm_head`: `268.44 MB`; non-linear norms/conv1d: `0.32 MB`). Campaign V default (`selected-policy.json`: 16 FP8 + 61 BF16) reads **`1,820.33 MB / M=1 step`** and retains **`2,728.2 MiB`** resident weights (`2,232.0 MiB` BF16 + `496.0 MiB` FP8 shadow):
- `mlp.gate_up` (16 sites, 8 FP8 / 8 BF16): `805.3 MB` (**44.2%**)
- `mlp.down` (16 sites, 7 FP8 / 9 BF16): `419.4 MB` (**23.0%**)
- `conv.input` + `conv.output` (20 sites, 100% BF16): `335.6 MB` (**18.4%**)
- `lm_head` (1 site, FP8): `134.2 MB` (**7.4%**)
- `attention.{q,k,v,o}` (24 sites, 100% BF16): `125.8 MB` (**6.9%**)

Full per-projection data: [`docs/campaign_vi/m39_weight_inventory.json`](m39_weight_inventory.json) and [`docs/campaign_vi/m39_baseline_report.md`](m39_baseline_report.md).

## 3. Native FP4 & Custom W4A16 Hardware Feasibility (M40)

- **Historical NVFP4 (`docs/research/nvfp4_rejection.md`)**: W4A4 (E2M1 weights + E2M1 dynamic activations) gave 1.52–1.65× isolated speedups but failed disjoint quality propagation (`14–15%` local relative L2 error, `KL = 0.0406` on 2 sites).
- **Live SM120 cuBLASLt 12.8.5.5 Probe**: `CUDA_R_4F_E2M1 × CUDA_R_16BF`, `CUDA_R_4I × CUDA_R_16BF`, and `CUDA_R_4F_E2M1 × CUDA_R_8F_E4M3` all return `CUBLAS_STATUS_NOT_SUPPORTED`. Native cuBLASLt W4A16/W4A8 is unavailable on GeForce SM120.
- **Promoted Primitive (`kernels/int4_linear.cu`)**: **Weight-Only Asymmetric Groupwise INT4 (`W4A16`, `g=32` at `5.00 bpp` and `g=64` at `4.50 bpp`) with 8-point MSE-optimal group clipping and FP16 `__half2` `(scale, zero)` metadata**.
  - `M <= 2`: Warp-coalesced 128-bit `__ldg` GEMV (`3.1×–4.1×` vs BF16, `1.77×–1.96×` vs FP8 on L2-flushed `>= 96 MB` cold-DRAM pools; `16384×2048`: `198.3 → 57.7 µs`, `2048×8192`: `96.7 → 30.9 µs`).
  - `3 <= M <= 32`: BF16→FP32 **Tensor Core WMMA** fused-dequant GEMM (`BM=16, BN=64, BK=128`, padded shared memory `stride=136`, `1.68×–2.35×` vs BF16 at `M=8..16`).
  - Local quantization error on real LFM2.5 weights: **`7.56%–7.82%` NRMSE (`0.997` cosine)** at `g=32` — nearly **2× lower error** than rejected W4A4 NVFP4 (`14–15%`).

Evidence: [`docs/campaign_vi/m40_primitive_screening.json`](m40_primitive_screening.json), [`docs/campaign_vi/m40_hardware_feasibility_report.md`](m40_hardware_feasibility_report.md).

## 4. Layer-Wise Sensitivity & Precision Allocation Optimizer (M41–M42)

- **Strictly Disjoint Splits (`docs/campaign_vi/m41_datasets.json`)**: Calibration (A), Policy-Search/Dev (B, 80 teacher-forced decode observations across EN/VI/FR/ZH multilingual, Python code, JSON, math reasoning, long-context needle), and Final Held-Out Acceptance (C, strictly untouched until M45).
- **Sensitivity Findings (`docs/campaign_vi/m41_sensitivity_matrix.json`)**:
  - Early layers (`layers.0..1`) and `attention.value` (`layers.2`, `layers.5`) dominate downstream KL (`0.0032–0.0060` single-site KL).
  - Multi-site noise compounds **sub-additively** (`0.48×–0.68×` of sum of single-site KL across heterogeneous blocks; `0.94×` across consecutive MLPs).
  - `g=32` (`5.00 bpp`) dramatically outperforms `g=64` on full-model perplexity with only `~6–7%` latency difference.
- **Optimizer (`docs/campaign_vi/m42_policy_pareto.json`)**: Early-layer-protected greedy Multiple-Choice Knapsack (`26` candidate policies evaluated across 2 sweeps; `9` provenance-bound policy JSONs exported to `docs/campaign_vi/policies/`). Protecting just the 12 most sensitive early-layer/`attention.value` sites cuts dev KL by **45%** vs uniform all-77 W4 (`0.0425` vs `0.0766`).

## 5. Runtime Integration, Memory Residency & Adaptive Dispatch (M43–M44)

- **Typed Zero-Overhead Integration**: `LinearWeight` holds `bf16: Option<Tensor<bf16>>` + `w4_asym: Option<W4AsymLinearWeight>` with static dispatch. Opt-in CLI flags: `--w4-policy <PATH>` and `--w4-residency <compressed|retain-bf16>`. Default runtime without `--w4-policy` is 100% unchanged.
- **Compressed Deployment Residency**: Drops BF16 copies of W4-compressed body sites immediately after GPU quantization (`90–172 ms` startup), freeing **`775–1,835 MiB`** of actual GPU VRAM before KV cache allocation (`GpuMemoryBudget` accounts for the `64 MiB` lazily-allocated reusable `PrefillWorkspace::w4_dequant_scratch` derived from `Lfm2Config`).
- **Adaptive Execution Contract**: `M <= 2` fused GEMV; `3 <= M <= 32` fused Tensor Core WMMA; `M > 32` resident BF16 (in `retain-bf16`) or reusable-scratch dequant + cuBLASLt BF16 (in `compressed`, keeping 1,825-tok cold prefill TTFT within `+18.0%`: `161.3 → 190.3 ms` while freeing `1.63 GiB` VRAM).
- **CUDA Graph Parity**: `DecodeGraphKey` includes `w4_generation` and `w4_enabled`; verified **`max_diff == 0.0` (100% bit-exact)** across `B=1/8` BF16 KV and `B=1` FP8 KV.

## 6. Before / After Performance, Capacity & Held-Out Quality Summary (M45)

| Metric (vs Frozen Campaign V Binary `a0fa9b89`) | Campaign V Default FP8 | **`q1_16w4` (Strict Quality PASS)** | `b1_40w4` (High-Speed Opt-In) | `m1_64w4` (Max-Speed Opt-In) | `m1_64w4` + FP8 KV |
|---|---:|---:|---:|---:|---:|
| Active M=1 Logical Weight Traffic | 1,820.3 MB | **1,410.3 MB (-22.5%)** | 1,093.1 MB (-39.9%) | **884.1 MB (-51.4%)** | **884.1 MB (-51.4%)** |
| Resident Weight Memory | 2,728.2 MiB | **1,953.2 MiB (-28.4%)** | 1,298.7 MiB (-52.4%) | **1,099.4 MiB (-59.7%)** | **1,099.4 MiB (-59.7%)** |
| Live Usable Physical KV Pages (Tokens) | 13,208 (211K) | **16,023 (256K, `+21.3%`)** | 18,924 (303K, `+43.3%`) | **20,802 (333K, `+57.5%`)** | **39,157 (627K, `+57.5%`)** |
| **Live HTTP C=1 TPOT / tok/s (ABBA)** | 5.34 ms (158.4) | **4.29 ms (199.5, `-19.7%`)** | 3.42 ms (226.3, `-36.0%`) | **2.75 ms (297.9, `-48.5%`)** | **2.76 ms (298.2, `-48.3%`)** |
| **Live HTTP C=8 TPOT / tok/s (ABBA)** | 5.59 ms (1,172) | **4.82 ms (1,271, `+8.4%`)** | 4.79 ms (1,294, `+10.4%`) | **4.57 ms (1,431, `+22.1%`)** | 4.64 ms (1,418, `+21.0%`) |
| **Live HTTP C=16 TPOT / tok/s (ABBA)** | 5.81 ms (2,223) | **5.16 ms (2,330, `+4.8%`)** | 5.05 ms (2,399, `+7.9%`) | **4.91 ms (2,469, `+11.1%`)** | 4.87 ms (2,372, `+6.7%`) |
| Engine B=1 Long Context (8K / 16K) | 6.11 / 6.49 ms | — | 5.00 / 5.38 ms | **4.10 / 4.57 ms** | **4.19 ms @ 16K** |
| Mixed Serving SLO Attainment / JSON | 100.0% / 4/4 | **100.0% / 4/4** | 100.0% / 4/4 | 100.0% / 4/4 | 100.0% / 4/4 |
| Peak Serving VRAM (8,151 MiB limit) | 6,042 MiB | 6,009 MiB | 6,041 MiB | 6,073 MiB | 5,815 MiB |
| Held-Out KL / Top-1 / Logit Cos (`obs=120`) | 0.0045 / 97.5% / 0.998 | **0.0157 / 96.7% / 0.990** | 0.0448 / 94.2% / 0.982 | 0.0574 / 93.3% / 0.974 | — |
| Held-Out PPL Δ / AR-32 Match (Prefix) | -0.28% / 57.0% (16.8) | **+2.68% / 57.8% (18.2)** | +7.27% / 46.1% (14.8) | +7.72% / 49.2% (14.8) | — |
| 2K & 4K Needle Retrieval (`COBALT-ORCHID-7362`) | PASS / PASS | **PASS / PASS** | PASS / PASS | PASS / PASS | — |
| Pre-Registered Strict Held-Out Gate | PASS | **PASS** | FAIL (PPL>+5%) | FAIL (PPL>+5%, hCos=0.947) | — |

Campaign VI Default FP8 (`C1` without `--w4-policy`): `5.32 ms` C=1 (`-0.4%` vs frozen `5.34 ms`), `5.53 ms` C=8, `5.98 ms` C=16, `100.0%` mixed SLO — **zero regression on default mode**.

## 7. Rejected Directions & Stop Reasons

| Candidate | Status | Concrete Evidence / Stop Reason |
|---|---|---|
| Native cuBLASLt SM120 W4A16 / W4A8 | **Rejected** | `CUBLAS_STATUS_NOT_SUPPORTED` on RTX 5060 Laptop (SM120, cuBLASLt 12.8.5.5). |
| NVFP4 / MXFP4 W4A4 | **Rejected** | Quality-rejected (`docs/research/nvfp4_rejection.md`: 14–15% local error, failed propagation on 2 sites). |
| Uniform Symmetric INT4 (`g=32/64/128`) | **Rejected** | ~20% worse local weight NRMSE than Asymmetric at only 4–10% kernel latency difference. |
| NF4 (`g=32/64`) | **Not promoted** | ~15% slower in WMMA due to warp-shuffle LUT without beating `Asym g=32` accuracy. |
| `W4 Asym g=64` full-body policies | **Rejected** | Consistently increased dev PPL by `+5% to +10%`; superseded by `g=32`. |
| Unprotected / All-76 / All-77 W4 (`a1`, `a2`, `m2`) | **Rejected** | Compressing early layers `0..1` and `attention.value` degraded KL to `0.068–0.077` and held-out PPL to `+10.5%`. |

## 8. Integrated Verification & Independent Audit Status (M46)

- **Automated Checks (all exit `0` on final frozen source)**:
  - `cargo fmt --check`, `scripts/check_architecture_boundaries.py`, `cargo clippy --no-default-features --all-targets -- -D warnings`, `cargo clippy --features cuda --all-targets -- -D warnings`
  - `cargo test --no-default-features --quiet`: **`52/52` passed**
  - `cargo test --release --features cuda --quiet`: **`161/161` passed**
  - `m43_w4_runtime_integration_and_cuda_graph_parity`: **PASS** (`max_diff == 0.0`, BF16 KV & FP8 KV)
  - Compute Sanitizer on final FP16-metadata `kernels/int4_linear.cu`: **`memcheck`: `0 errors`**, **`racecheck`: `0 hazards (0 errors, 0 warnings)`**
  - C1 CLI guard test: verified `--w4-policy` (`compressed`) + `--prefill-precision mxfp8-mlp` fails fast cleanly.
- **Independent Technical Audit (`Independent Campaign VI Auditor`)**: Completed full code + artifact audit; identified 1 Critical (`C1`: CLI conflict with MXFP8/FP8-cal modes), 4 Major (`M1` stale recipe string, `M2` incomplete provenance/silent FP8 path, `M3` local array `alignas(16)` + dequant host bounds + FP16 clamping, `M4` report table/threshold/q1 HTTP alignment), and 4 Minor (`m1–m4`) findings — **all remediated and re-verified**.
- **Explicitly Unverified**: Multi-hour serving soak, WSL2 Nsight Compute/CUPTI hardware counters, non-SM120 GPUs, external CVE/license audits, and larger (>1,000-token) WikiText-2 held-out PPL sweeps (current held-out teacher-forced NLL/PPL covers 5 unseen domains × 24 tokens = 120 observations).

## 9. Experimental Budget & Merge Recommendation

- **Experimental Budget**: 6 distinct shapes × 7 M-values × 6 formats screened in M40 (`252` cold-DRAM measurements); `77` single-site projections × 2 group sizes + `14` multi-site interaction groups in M41; `26` Pareto policy candidates in M42; `5` full-model engine profiles in M44; `5` held-out quality evaluations + `7` live ABBA HTTP serving runs + `8` live KV-capacity probes in M45.
- **Merge Verdict**: **GO (Opt-In Integration Ready)** — Recommend merging `research/sensitivity-aware-weight-compression` into `main` (after Campaign V merge) with default BF16/FP8 execution unchanged, promoting **`q1_prot_top16_g32_cvfp8`** as the validated strict-quality opt-in W4A16 policy (`-19.7%` live HTTP C=1 TPOT, `-22.5%` traffic, `-775 MiB` resident weights, `+21.3%` KV capacity, `PASS` on every strict held-out gate), and retaining **`b1_prot_top40_g32_cvfp8`** / **`m1_prot_top64_g32_lmfp8`** as explicitly documented high-speed / max-KV-capacity opt-in profiles (`-36.0%` to `-48.5%` live HTTP C=1 TPOT, `+43.3%` to `+57.5%` KV capacity, `100%` needle & JSON accuracy, `+7.3%–+7.7%` held-out PPL trade-off). Final merge and push left to owner authorization.
