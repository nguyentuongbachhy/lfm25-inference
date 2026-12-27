# Campaign VII — M51–M53 SM120 W4A16 Kernels, Memory Pipeline & Adaptive Dispatch Report

## 1. Bottleneck Hypothesis & Theoretical Ceiling

From M50 profiling (`docs/campaign_vii/m50_w4_baseline_matrix.json`), the Campaign VI W4A16 linear kernels (`kernels/int4_linear.cu`) suffered from four hardware-level bottlenecks on RTX 5060 Laptop (SM120, 26 SMs, 100 KiB SMEM/SM, 34.14 TFLOP/s BF16 TC peak):

1. **WMMA Scalar SMEM Dequantization Bottleneck**: `w4_asym_linear_wmma` dequantized W4 into `25.8 KiB` of shared memory via scalar nibble shifts/FP32 FMA (`1,080 FFMA + 805 LOP3 + 579 PRMT + 508 FADD + 286 FMUL + 156 F2FP`), executing 2 `__syncthreads()` per K-tile with single-buffered synchronous global loads and plateauing at **12–15 TFLOP/s** (`38–44%` of SM120 peak).
2. **`BM=16` Weight Re-Reading**: Fixed `BM=16, BN=64` tiles forced `ceil(M/16)` redundant reads of the weight matrix (`32×` at `M=512`), forcing a hard `M=32` fallback to `dequant_to_bf16 + cuBLASLt` (`64 MiB` scratch, `+41.5% to +73.4%` E2E regression at `M=33`, `+58.5% to +65.0%` on mixed `B=4+chunk=32`, `+8.4% to +17.1%` at `M=512`).
3. **`M=2` GEMV Local-Memory Spill**: `w4_asym_linear_m2` spilled `8 B` stack frame (`8 B` store, `16 B` load), dropping `M=2` effective bandwidth from `327 → 256 GB/s`.
4. **Missing W4 Cost Model**: `HardwareCostModel` modeled only BF16/FP8/MXFP8, leaving W4 decode and compressed-prefill SLO admission uncalibrated.

## 2. Promoted SM120 Kernel Architecture (`kernels/int4_linear.cu`, `src/cuda/kernels/int4_linear.rs`)

Preserves the exact existing `[N, K/8]` row-major packed INT4 layout and `[N, K/g]` FP16 `__half2` `(scale, zero)` metadata with **zero weight repacking** and **zero runtime metadata precision loss**:

- **Spill-Free Factored GEMV (`M = 1, 2`, tiny-N `M <= 4`)**:
  - Exploits $\sum_{j=0}^{31} x_j (q_j s + z) = s \sum x_j q_j + z \sum x_j$, eliminating 32 FMAs per 32 weights, unpacking each nibble once across all `M_TILE` rows, and adding 4-warp small-N specializations (`w4_asym_linear_m{1,2}_small_n` for `N <= 2048`).
  - SM120 `ptxas`: `m1`/`m1_small_n` `37 regs / 0 spills`; `m2` `39 regs / 0 spills`.
- **100%-Async 3-Stage `cp.async` + `mma.sync.aligned.m16n8k16` Kernels (`16×64`, `32×64`, `64×64`)**:
  - All three memory streams (`X` 16B `cp.async.cg`, packed `W4` 16B `cp.async.cg`, and FP16 `(scale, zero)` 8B/4B `cp.async.ca`) are staged asynchronously across 3 pipeline stages with **one `__syncthreads()` per `BK=64` tile**.
  - Eliminates unpacked weight traffic to SMEM (`4×` smaller weight staging), XOR-swizzles `s_x` for bank-conflict-free `ldmatrix.sync.aligned.m8n8.x4`, unpacks 2 nibbles in registers via `0x64006400` FP16 magic + `__hsub2` + `__hfma2` (preserving full 10-bit FP16 metadata precision) into BF16x2 `mma.sync` operands, and writes outputs directly from accumulator registers (with odd-`N` alignment safety guard).
  - SM120 `ptxas` resource profiles:
    - `w4_asym_linear_mma_16x64`: `55` regs, `13,824 B` SMEM, `0` spills (`6` CTAs/SM).
    - `w4_asym_linear_mma_32x64`: `68` regs, `19,968 B` SMEM, `0` spills (`5` CTAs/SM).
    - `w4_asym_linear_mma_64x64`: `116` regs, `32,256 B` SMEM, `0` spills (`3` CTAs/SM).

### Hardware-Calibrated `O(1)` Dispatch Table (`Int4LinearKernels::select_asym_dispatch`)

- `M <= 2` or `K % 64 != 0` or (`M <= 4 && N <= 512`): Spill-free factored GEMV (`4`-warp for `N <= 2048`, `8`-warp for `N > 2048`).
- `3 <= M <= 16`: `16×64` 3-stage MMA.
- `17 <= M <= 32`: `16×64` for `N <= 2048` (2 M-tiles saturate 26 SMs); `32×64` for `N > 2048`.
- `33 <= M <= 64`: `16×64` for `N <= 2048`; `64×64` for `N > 2048`.
- `65 <= M <= 112`: `32×64` (avoids 64-row wave tail, e.g., `M=96`).
- `M >= 113`: `16×64` for `N <= 512 && M <= 256`; `64×64` otherwise.

## 3. Kernel-Level Cold-DRAM Comparison (`>= 96 MiB` Rotating Pools, `g=32`)

| Shape `[N, K]` | M | BF16 cuBLASLt (µs) | Old Dequant+BF16 (µs) | Old W4 (µs) | **New SM120 W4 (µs)** | **vs Old Active** | **vs Pure BF16** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mlp_gate_up [16384, 2048]` | 32 | 218.4 | 485.6 | 172.5 | **100.8** (`32×64`) | **-41.6%** | **-53.8%** |
| `mlp_gate_up [16384, 2048]` | 33 | 199.7 | 437.5 | 245.5 | **163.6** (`64×64`) | **-62.6%** | **-18.1%** |
| `mlp_gate_up [16384, 2048]` | 64 | 202.2 | 439.9 | 298.5 | **166.5** (`64×64`) | **-62.2%** | **-17.7%** |
| `mlp_gate_up [16384, 2048]` | 128 | 256.2 | 502.2 | 574.7 | **298.9** (`64×64`, 28.7 TF) | **-40.5%** | +16.7% |
| `mlp_gate_up [16384, 2048]` | 512 | 1,129.8 | 1,380.8 | 2,396.9 | **1,336.4** (`64×64`) | **-3.2%** | +18.3% |
| `mlp_down [2048, 8192]` | 16 | 96.3 | 185.7 | 80.1 | **63.8** (`16×64`) | **-20.3%** | **-33.7%** |
| `mlp_down [2048, 8192]` | 33 | 107.2 | 185.9 | 153.5 | **85.1** (`16×64`) | **-54.2%** | **-20.6%** |
| `mlp_down [2048, 8192]` | 64 | 107.1 | 186.8 | 156.5 | **102.9** (`16×64`) | **-44.9%** | **-3.9%** |
| `mlp_down [2048, 8192]` | 512 | 544.8 | 630.8 | 1,268.3 | **580.5** (`64×64`, 29.6 TF) | **-8.0%** | +6.6% |
| `conv_in [6144, 2048]` | 33 | 74.0 | 112.8 | 93.2 | **67.7** (`64×64`) | **-40.0%** | **-8.5%** |
| `conv_in [6144, 2048]` | 512 | 397.2 | 468.0 | 1,018.5 | **466.1** (`64×64`, 27.6 TF) | **-0.4%** | +17.3% |
| `square_2048 [2048, 2048]` | 33 | 31.9 | 47.1 | 40.1 | **23.2** (`16×64`) | **-50.7%** | **-27.3%** |
| `square_2048 [2048, 2048]` | 512 | 152.0 | 168.2 | 284.9 | **149.1** (`64×64`, 28.8 TF) | **-11.4%** | **-1.9%** |
| `attn_kv [512, 2048]` | 1 / 512 | 11.2 / 53.5 | 24.0 / 59.6 | 8.7 / 76.2 | **6.3 / 48.1** | **-27.6% / -19.3%** | **-43.8% / -10.1%** |
| `lm_head [65536, 2048]` | 32 / 64 / 512 | 896.9 / 900.5 / 4,092 | 2,176 / 2,151 / 5,306 | 654 / 1,477 / 11,207 | **371.3 / 596.1 / 4,943** | **-43.2% / -72.3% / -6.9%** | **-58.6% / -33.8%** / +20.8% |

## 4. End-to-End Full-Model Impact (`docs/campaign_vii/m53_compressed_prefill_e2e.json`, `m53_engine_decode_e2e.json`)

### 4.1 Compressed Prefill & Mixed-Step Elimination of the `M=32→33` Cliff

| Workload | Baseline Q1 Δ (M47.5) | **Campaign VII Q1 Δ** | Baseline M1 Δ (M47.5) | **Campaign VII M1 Δ** |
|---|---:|---:|---:|---:|
| Pure Prefill `M=32` | -7.7% | **-18.7%** (`7.02 ms` vs `8.63 ms`) | -13.2% | **-28.6%** (`6.16 ms`) |
| Pure Prefill **`M=33`** | **`+41.5%`** (`11.43 ms`) | **`-8.5%`** (`7.75 ms` vs `8.47 ms`) | **`+73.4%`** (`14.00 ms`) | **`-15.1%`** (`7.18 ms`) |
| Pure Prefill `M=128` | `+17.4%` (`16.41 ms`) | **`+2.2%`** (`13.33 ms` vs `13.05 ms`) | `+40.2%` (`19.60 ms`) | **`-2.6%`** (`12.72 ms`) |
| Pure Prefill `M=512` | `+8.4%` (`43.07 ms`) | **`+7.2%`** (`42.77 ms` vs `39.91 ms`) | `+17.1%` (`46.52 ms`) | **`+15.7%`** (`46.18 ms`) |
| Mixed **`B=4 + chunk=32` (`M=36`)** | **`+58.5%`** (`14.10 ms`) | **`-7.7%`** (`9.40 ms` vs `10.19 ms`) | **`+65.0%`** (`14.67 ms`) | **`-19.6%`** (`8.19 ms`) |
| Mixed `B=4 + chunk=128` (`M=132`) | `+18.4%` (`19.53 ms`) | **`+5.0%`** (`17.22 ms` vs `16.40 ms`) | `+38.1%` (`22.76 ms`) | **`+8.6%`** (`17.81 ms`) |
| Global BF16 Dequant Scratch | `64 MiB` | **`0 MiB`** | `64 MiB` | **`0 MiB`** |

### 4.2 Graphed Full-Model Batched Decode (`m53_engine_decode_e2e.json`)

- **`m1_64w4` `B=16, C=128`**: `5.09 ms` (`3,141 tok/s`) → **`4.64 ms` (`3,449.0 tok/s`, `+9.8%`)**; VRAM `3,106 → 2,946 MiB` (`-160 MiB`).
- **`b1_40w4` `B=16, C=128`**: `5.31 ms` (`3,016 tok/s`) → **`4.98 ms` (`3,211.9 tok/s`, `+6.5%`)**; VRAM `3,266 → 3,042 MiB` (`-224 MiB`).
- **`m2_68w4` `B=16, C=128`**: `5.37 ms` (`2,979 tok/s`) → **`4.82 ms` (`3,320.2 tok/s`, `+11.5%`)**.

## 5. Adaptive Dispatch, `0 MiB` Scratch & W4 Cost Model (M53)

- `RetainBf16Reference` crossover updated to `DEFAULT_W4_DEQUANT_PREFILL_THRESHOLD = 64` (exact empirical crossover vs resident BF16 cuBLASLt).
- `CompressedDeployment` routes all `K % 64 == 0` shapes up to `M <= 1024` (`DEFAULT_W4_COMPRESSED_FUSED_MAX_M`) directly to the fused SM120 MMA kernels, keeping `PrefillWorkspace::w4_dequant_scratch = None` (`0 MiB` budgeted in `GpuMemoryBudget`, reclaiming `64 MiB` for KV cache) while preserving the `dequant + cuBLASLt` fallback for unaligned `K` or extreme `M > 1024`.
- Added `W4CostProfile` (`src/precision.rs`) and `predict_decode_ms_with_w4` / `predict_prefill_step_ms_with_w4` / `predict_request_prefill_ms_with_w4` (`src/scheduler/cost_model.rs`, wired into `Scheduler`, `Engine::continuous_config`, and `radix_owner.rs`). Default BF16/FP8 scheduling is bit-for-bit unchanged when `w4_cost` is disabled.

## 6. Rejected Variants (Logged with Evidence)

- **Factored `A × Q` MMA with `s_xsum`**: Required 3 barriers/tile and `149–151` registers (limiting `64×128` to 1 CTA/SM); superseded by 1-barrier in-register FP16 `hfma2` dequant (`55–116` regs, `+15–20%` faster).
- **Direct BF16 `hfma2` metadata rounding**: `+2–4%` faster than exact FP16 `hfma2` but truncates FP16 `(scale, zero)` from 10-bit to 7-bit mantissa, undoing the M45 metadata accuracy upgrade; rejected to preserve numerical fidelity.
- **`64×128`, `32×128`, `16×128`, `128×64` tiles**: Either exceeded 48 KiB static SMEM (`128×64` 3-stage = `56.8 KiB`) or lost occupancy/throughput vs 3-stage `64×64` (`128×64` 2-stage `1,445 µs` vs `64×64` 3-stage `1,336 µs`).
- **Separate Split-K reduction buffer for `mlp_down M=3..16`**: Saved only `6 µs`/site (`~0.09 ms` at `B=16`) at the cost of a second kernel launch and extra scratch workspace; rejected under Principle #10.

## 7. Verification

- `m40_int4_kernel_matches_dequant_reference`: **PASS**.
- `m51_sm120_w4_dispatch_boundaries_and_parity` (odd `N=95`, unaligned `N=96`, `K=32/64/128/256`, `g=32/64`, `M=1..128`): **PASS** (`cos > 0.9995`, `nrmse < 0.025`).
- `m43_w4_runtime_integration_and_cuda_graph_parity`: **PASS** (`max_diff == 0.0` across `B=1/8` BF16 KV & `B=1` FP8 KV).
- `compute-sanitizer --tool memcheck`: **`0 errors`** on both `m40` and `m51` test suites.
- `compute-sanitizer --tool racecheck`: **`0 hazards (0 errors, 0 warnings)`** on both `m40` and `m51` test suites.
- `check_architecture_boundaries.py`, CPU Clippy (`-D warnings`), `53/53` CPU tests, and CUDA Clippy (`-D warnings`): **PASS**.
