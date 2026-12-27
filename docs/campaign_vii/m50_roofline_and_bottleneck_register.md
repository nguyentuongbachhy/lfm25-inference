# Campaign VII — M50 End-to-End Roofline Analysis & Prioritized Bottleneck Register

## 1. Per-Operator Decode Attribution (`M = 1`, Eager CLI Detailed Profile, 128 Steps, Context ~150)

Measured directly on frozen baseline binary `b9183e19` (`e27ef682`). Logical traffic for linear families uses exact 77-site inventory (`docs/campaign_vii/m49_baseline_m39_inventory.json`).

| Component | BF16 (µs / %) | Default FP8 (µs / %) | Exp. Q1 (µs / %) | Exp. B1 (µs / %) | Exp. M1 (µs / %) | Default FP8 Logical Bytes | Default FP8 Eff. BW | Bound Classification |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `mlp_gate_up_gemm` (16 sites) | 3,141.8 (38.0%) | **2,471.4 (35.9%)** | 1,449.0 (25.9%) | 1,382.0 (26.5%) | 1,224.1 (29.6%) | 805.3 MB | 325.8 GB/s | **DRAM BW** (`AI ≈ 1.33`) |
| `mlp_down_gemm` (16 sites) | 1,637.5 (19.8%) | **1,417.8 (20.6%)** | 1,254.4 (22.4%) | 813.5 (15.6%) | 574.6 (13.9%) | 419.4 MB | 295.8 GB/s | **DRAM BW** (`AI ≈ 1.28`) |
| `conv_in_proj` (10 sites) | 836.6 (10.1%) | **813.5 (11.8%)** | 713.4 (12.7%) | 534.0 (10.2%) | 426.9 (10.3%) | 251.7 MB | 309.4 GB/s | **DRAM BW** (`AI = 1.00`) |
| `lm_head` (1 site) | 913.4 (11.1%) | **395.4 (5.8%)** | 375.2 (6.7%) | 381.6 (7.3%) | 375.5 (9.1%) | 134.2 MB | 339.4 GB/s | **DRAM BW** (`AI = 2.00`) |
| `conv_out_proj` (10 sites) | 308.8 (3.7%) | **348.5 (5.1%)** | 324.2 (5.8%) | 366.2 (7.0%) | 182.7 (4.4%) | 83.9 MB | 240.7 GB/s | **DRAM BW + Launch** |
| `attn_qkv_proj` (18 sites) | 316.8 (3.8%) | **324.5 (4.7%)** | 306.0 (5.5%) | 332.8 (6.4%) | 196.3 (4.7%) | 75.5 MB | 232.7 GB/s | **DRAM BW + Launch** |
| `attn_out_proj` (6 sites) | 201.1 (2.4%) | **193.5 (2.8%)** | 209.2 (3.7%) | 250.5 (4.8%) | 151.8 (3.7%) | 50.3 MB | 260.0 GB/s | **DRAM BW + Launch** |
| `residual_norm` (33 launches) | 230.7 (2.8%) | **256.4 (3.7%)** | 272.7 (4.9%) | 280.7 (5.4%) | 283.4 (6.9%) | ~0.5 MB | ~2 GB/s | **Launch / Latency** |
| `sampling` (argmax) | 155.4 (1.9%) | **142.7 (2.1%)** | 140.1 (2.5%) | 159.6 (3.1%) | 156.9 (3.8%) | 0.13 MB | <1 GB/s | **Kernel / Sync Latency** |
| `mlp_silu` (16 launches) | 70.4 (0.9%) | **68.5 (1.0%)** | 74.2 (1.3%) | 84.0 (1.6%) | 70.4 (1.7%) | ~0.8 MB | ~12 GB/s | **Launch / Latency** |
| `attn_postprocess` (6 launches) | 65.7 (0.8%) | **43.5 (0.6%)** | 86.2 (1.5%) | 124.9 (2.4%) | 74.2 (1.8%) | ~0.04 MB | <1 GB/s | **Launch / Latency** |
| `attn_xqa` (6 layers @ C≈150) | 53.4 (0.7%) | **62.5 (0.9%)** | 65.5 (1.2%) | 85.5 (1.6%) | 65.3 (1.6%) | ~1.8 MB | ~29 GB/s | **Latency** (DRAM @ C≥4K) |
| `conv_kernel` (10 launches) | 45.1 (0.6%) | **43.8 (0.6%)** | 46.1 (0.8%) | 62.1 (1.2%) | 45.0 (1.1%) | ~0.3 MB | ~7 GB/s | **Launch / Latency** |
| `other_cuda_ms` (eager gaps) | 289.7 (3.5%) | **296.9 (4.3%)** | 283.6 (5.1%) | 366.4 (7.0%) | 313.2 (7.6%) | — | — | **Eliminated by CUDA Graphs** |
| **Total Eager CLI Envelope** | **8,266.3 µs** | **6,879.2 µs** | **5,600.0 µs** | **5,223.8 µs** | **4,140.3 µs** | **1,820.3 MB** | — | — |
| **Graphed Engine (`C=128`)** | **8,330 µs** | **5,640 µs** | *(4,550 HTTP)* | *(3,670 HTTP)* | *(2,950 HTTP)* | — | **323–345 GB/s** | — |

## 2. Cold-DRAM Linear Kernel Roofline Matrix (`docs/campaign_vii/m50_w4_baseline_matrix.json`, `g=32`)

Measured on `>= 96 MiB` rotating cold-DRAM pools across all 6 LFM2.5 production shapes and `M ∈ {1..576}` (`108` points).

| Shape `[N, K]` | M | BF16 cuBLASLt (µs / TF) | Dequant+BF16 (µs) | Baseline W4 (µs / TF / GB/s) | Roofline Ceiling (µs, 350 GB/s / 34 TF) | W4 Gap vs Roofline |
|---|---:|---:|---:|---:|---:|---|
| `mlp_gate_up [16384, 2048]` | 1 | 199.2 (0.3) | 457.3 | **64.2** (1.1 / 327) | ~60.0 µs | 1.07× (near roof) |
| `mlp_gate_up [16384, 2048]` | 2 | 198.8 (0.7) | 438.5 | **82.1** (1.6 / 256) | ~60.1 µs | **1.37× (local spill!)** |
| `mlp_gate_up [16384, 2048]` | 16 | 188.8 (5.7) | 416.6 | **89.0** (12.1 / 242) | ~62.0 µs | **1.44× (SMEM dequant)** |
| `mlp_gate_up [16384, 2048]` | 33 | 199.7 (11.1) | 437.5 | **227.1** (9.8 / 98) | ~68.0 µs | **3.34× (BM=16 wave tail!)** |
| `mlp_gate_up [16384, 2048]` | 128 | 256.2 (33.5) | 502.2 | **576.8** (14.9 / 44) | ~252.0 µs (TC) | **2.29× (44% of TC roof)** |
| `mlp_gate_up [16384, 2048]` | 512 | 1,129.8 (30.4) | 1,380.8 | **2,387.6** (14.4 / 17) | ~1,010 µs (TC) | **2.36× (42% of TC roof)** |
| `mlp_down [2048, 8192]` | 1 | 98.2 (0.3) | 186.5 | **33.1** (1.0 / 318) | ~30.0 µs | 1.10× |
| `mlp_down [2048, 8192]` | 16 | 96.3 (5.6) | 185.7 | **79.4** (6.8 / 136) | ~31.0 µs | **2.56× (no Split-K, 32 CTAs/26 SMs!)** |
| `mlp_down [2048, 8192]` | 33 | 107.2 (10.3) | 185.9 | **153.5** (7.2 / 73) | ~36.0 µs | **4.26×** |
| `mlp_down [2048, 8192]` | 512 | 544.8 (31.5) | 630.8 | **1,283.0** (13.4 / 16) | ~505 µs (TC) | **2.54× (39% of TC roof)** |
| `conv_in [6144, 2048]` | 16 | 75.4 (5.3) | 96.3 | **41.9** (9.6 / 194) | ~24.0 µs | **1.75×** |
| `conv_in [6144, 2048]` | 512 | 397.2 (32.4) | 468.0 | **998.4** (12.9 / 16) | ~378 µs (TC) | **2.64× (38% of TC roof)** |
| `square_2048 [2048, 2048]` | 16 | 26.8 (5.0) | 32.2 | **22.5** (6.0 / 122) | ~9.0 µs | **2.50× (no Split-K)** |
| `attn_kv [512, 2048]` | 16 | **47.6** (0.7) | 51.5 | **16.4** (2.0 / 45) | ~4.5 µs | **cuBLASLt H0 collapse + W4 under-occ** |
| `lm_head [65536, 2048]` | 1 | 737.0 (0.4) | 2,132.5 | **231.8** (1.2 / 362) | ~225 µs | 1.03× (at DRAM roof!) |
| `lm_head [65536, 2048]` | 16 | 910.1 (4.7) | 2,119.4 | **333.4** (12.9 / 258) | ~240 µs | **1.39×** |

### Compiler Resource & SASS Diagnosis (`nvcc -arch=sm_120 -Xptxas=-v`, `cuobjdump -sass`)

- `w4_asym_linear_wmma`: `80` registers, `25,856 B` SMEM, `1` barrier, **1,080 `FFMA` + 805 `LOP3` + 579 `PRMT` + 508 `FADD` + 286 `FMUL` + 156 `F2FP`** per kernel — scalar nibble unpacking and SMEM dequantization choke Tensor Core utilization to `38–44%` of SM120 peak, while `BM=16` re-reads weights `ceil(M/16)` times (`32×` at `M=512`).
- `w4_asym_linear_m2`: `40` registers, **`8 B` stack frame (`8 B` spill stores, `16 B` spill loads)** — directly explains the `256 GB/s` M=2 bandwidth drop vs `327 GB/s` at M=1.

## 3. Roofline-Recalculated Research Targets (Section 6 Calibration)

| Target | Original Target | Recalculated Hardware Ceiling (SM120 RTX 5060 Laptop) | Feasibility Assessment |
|---|---:|---:|---|
| Default FP8 C=1 TPOT | ≤ 5.2 ms | `1,820.3 MB / 352–384 GB/s = 4.74–5.17 ms` weights + `~0.35 ms` non-linear = **5.1–5.5 ms** | Tight at sustained 11 GHz memclk (`5.5 ms`); reachable only via non-linear/overhead cuts or P0 burst; **do not alter default precision semantics** |
| Quality-accepted compressed C=1 TPOT | ≤ 4.5 ms | `16–36` W4 sites with GPTQ/AWQ: `~1,150–1,400 MB / 350 GB/s + 0.35 ms` = **3.6–4.4 ms** | **HIGHLY ACHIEVABLE** (P0 priority: M51+M54+M55) |
| Experimental aggressive W4 C=1 TPOT | ≤ 2.6 ms | `M1` (`884 MB / 350 GB/s = 2.53 ms` weights + `~0.35 ms` non-linear = **2.88 ms** at 11 GHz, **2.65 ms** at 12 GHz) | Near physical DRAM roof; optimizing GEMV + non-linear/D2H pushes M1 to `~2.6–2.75 ms` |
| Default C=16 throughput | 2,500–2,800 tok/s | Baseline already **2,443.7 tok/s** HTTP (`2,707 tok/s` engine) | **ACHIEVABLE** via non-linear + D2H/H2D + B=16 cuBLASLt/graph polish |
| Compressed prefill M=33 regression | ≤ +5% | Fused SM120 `mma.sync` W4 beats BF16 at M=33 (`~105 µs` vs `200 µs` BF16 → **negative regression / speedup!**) | **EXCEEDABLE** (P0 priority: M51–M53) |
| Compressed prefill M=512 regression | ≤ +5% | Fused SM120 `mma.sync` W4 at `~30–32 TFLOP/s` matches BF16 (`30.4 TFLOP/s`) → **`~0% to +3%`** | **ACHIEVABLE** (P0 priority: M51–M53) |
| Global BF16 dequant scratch on fused paths | 0 MiB | Eliminated when fused W4 GEMM handles `M = 1..576+` | **ACHIEVABLE** (reclaims `64 MiB` VRAM!) |
| BF16 cold TTFT, 1,825 prompt tokens | ≤ 120 ms | `1,825` tok BF16 linear FLOPs ≈ `3.84 TFLOP` / `30–34 TFLOP/s` = `113–128 ms` + `~14 ms` FlashAttn/norm/conv = **127–142 ms analytical floor** | **Physically compute-bound in exact BF16** (`88–98%` of SM120 34.1 TF peak); `fp8-frontier` achieves `120.3 ms` and `mxfp8-all` achieves `72–75 ms` |

## 4. Prioritized Bottleneck Register (Drives Execution Order)

| Rank | Milestone | Bottleneck | Measured Impact | Theoretical E2E Ceiling | Action |
|---|---|---|---|---|---|
| **1 (P0)** | **M51–M52** | W4A16 WMMA `12–15 TFLOP/s` (42% TC roof), `BM=16` weight re-reads, no Split-K (`mlp.down` 136 GB/s @ M=16), `M=2` spill | `+41–73%` M=33 prefill cliff, `+58–65%` mixed cliff, `+8–17%` M=512 tax, `64 MiB` scratch, slow `B=4..16` W4 decode | `-40%` M=33/mixed prefill, `-15%` M=512, `-20%` B=16 W4 decode, **`0 MiB`** scratch | Build SM120 `mma.sync.m16n8k16` + `cp.async` multi-stage + in-register `bf16x2` unpack + Split-K + spill-free GEMV |
| **2 (P0)** | **M53** | Hard `M=32` dequant crossover + missing W4 scheduler cost model | Premature switch at `M=33` / mixed `M=36`; scheduler blind to W4 prefill/decode costs | Eliminates cliff + accurate W4 SLO admission | Hardware-calibrated dispatch table, drop 64 MiB scratch on fused paths, W4 cost model |
| **3 (P0)** | **M54–M55** | Data-free RTN W4 fails strict 4K gate (`Q1` KL `0.0303 > 0.025`, `top1 0.916 < 0.920`, `worst_seq +10.31%`) | Zero quality-accepted W4 policies | **2×–3×** KL reduction via Hessian-aware GPTQ + AWQ channel scaling (zero runtime overhead!) → strict-gate PASS at `<= 4.5 ms` TPOT | Offline Rust/CUDA GPTQ + AWQ calibration & sensitivity-aware Pareto search + frozen new independent holdout |
| **4 (P1)** | **M57** | Pageable D2H/H2D (`35 µs` D2H vs `4.3 µs` pinned), `sampling` `143 µs` eager, `residual_norm` `256 µs` eager, `EXPANDED_GRAPH_MAX_BATCH=16` (`B=32` eager cliff), `attn_kv` BF16 `M=16/32` cuBLASLt collapse | `~0.15–0.35 ms/step` across all modes (Default FP8 + W4), `+0.84 ms` at `B=32` | `-3% to -6%` C=1/C=16 TPOT on Default FP8 & W4, `-12%` at B=32 | Audit pinned transfers, single-launch argmax, `B=32` graph eligibility, startup dispatch/plan polish |
| **5 (P2)** | **M56** | Long-context (`C=8K–32K`) paged KV decode attention (grows to `35–55%` of TPOT under fast W4) | `C=16K` BF16 KV adds `+2.72 ms` (`8.36` vs `5.64 ms` in M39) | Re-verify cold-DRAM efficiency at `C=128..32K` for BF16 & FP8 KV; optimize FP8 register dequant / Split-K if gap > 10% | Re-profile after M51–M52 and optimize only where roofline gap is real |
