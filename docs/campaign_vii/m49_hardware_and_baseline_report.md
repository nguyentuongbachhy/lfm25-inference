# Campaign VII — M49 Reproducible Baseline & Hardware Characterization

## 1. Frozen Source, Binary, and Artifact Identities

| Artifact | Identity / SHA-256 |
|---|---|
| Verified `origin/main` revision | `e27ef68233c31205353450753f3a5342fb0437a1` ("Add MIT License to the project", post-Campaign VI M48) |
| Isolated Campaign VII branch | `research/hardware-roofline-optimization` (clean working tree; pre-existing local `README.md` edit on local `main` preserved in `git stash`) |
| Frozen baseline release binary (`target/baseline/lfm25-inference-e27ef682`) | `b9183e19eedce338b7562a712f1df6a486515aa75fa354c1a93f1ae5586017df` |
| `models/LFM2.5-1.2B-Instruct/model.safetensors` | `1ba63d9adb03ae43581db0e136e4416febe0441aff7296397bd455fb6017f73a` |
| `models/LFM2.5-1.2B-Instruct/config.json` | `15d6157fb6df3f8272e2fe90e18f57727ccf02a125c94469198b0f3281510185` |
| `models/LFM2.5-1.2B-Instruct/tokenizer.json` | `df1d8d5ec5d091b460562ffd545e4a5e91d17d4a0db7ebe733be34ed374377bd` |
| `docs/benchmarks/fp8/selected-policy.json` | `43a6dfa641d42de4d4422a0eecde80a81cc71ec5a982193f728ccead336e2b5d` |
| `docs/serving/m35-adaptive-hardware-ps16.cost-model.json` | `5d26c3533fca8b6fd4babd86d4480f28f830bef24ac2bf28bccaa83da0be55ce` |

## 2. Verified Hardware, Toolchain, and Operating Envelope

- **GPU**: NVIDIA GeForce RTX 5060 Laptop GPU, Blackwell **SM120** (`compute_120` configured in `.cargo/config.toml`).
- **Compute / Memory Resources**: **26 SMs**, `8,151 MiB` (`8,546,484,224 B`) GDDR7 VRAM, **32 MiB L2 cache**, **128-bit memory bus**, `100 KiB` shared memory/SM (`99 KiB` opt-in/block), `65,536` 32-bit registers/SM, `1,536` max threads/SM (`48` warps/SM), `24` max blocks/SM, `1` async copy engine.
- **Clocks, Power, and Thermal Behavior (Measured)**:
  - Power limit: **85 W**; idle temp `43–48 °C` (`10–19 W`), sustained serving load `59–63 °C` (`81–84 W`).
  - **Sustained Memory-Clock Shift**: At P0 idle/burst, GDDR7 clocks at **12,001 MHz** (`384.03 GB/s` theoretical peak). Under sustained 80–84 W serving load, memory clock settles to **11,001 MHz** (`352.03 GB/s` theoretical peak, `-8.3%`), while graphics clocks boost to `2,450–2,737 MHz` (`3,090 MHz` max). This 8% power-cap P-state shift makes paired, order-balanced ABBA comparisons mandatory for all E2E claims.
- **Host / Toolchain**: Windows 11 + WSL2 (`480 GiB` free disk, `19 GiB` host RAM, `16 GiB` available), CUDA Toolkit `12.8.93` (`nvcc V12.8.93`), Driver KMD `610.62`, `rustc 1.97.1`, `cargo 1.97.1`, `compute-sanitizer 2025.1.0.0`.

## 3. Sustainable Hardware Limits (Measured vs. Analytical)

Raw data: [`docs/campaign_vii/m49_hardware_profile.json`](m49_hardware_profile.json).

| Hardware Limit | Measurement Method | Measured / Analytical Value | Notes |
|---|---|---:|---|
| Cold DRAM Read (`512 MiB`, ILP-4 `uint4`) | Standalone CUDA event kernel (`16×` L2) | **314.44 GB/s** | 81.9% of 384 GB/s P0 peak |
| Cold DRAM Write (`512 MiB`, ILP-4 `uint4`) | Standalone CUDA event kernel | **311.64 GB/s** | — |
| Cold DRAM Copy (`512 MiB`, ILP-4 `uint4`) | Standalone CUDA event kernel | **303.49 GB/s** | — |
| Cold DRAM Streaming (`65536×2048` W4 GEMV) | `m50_w4_baseline_matrix` (`96+ MiB` pool) | **362.0 GB/s** | 94.3% of 384 GB/s P0 peak (L2+L1 prefetch) |
| L2 Cache Read (`16 MiB` unhoisted) | Standalone CUDA event kernel | **1,742.67 GB/s** | 5.54× cold DRAM read |
| Shared Memory Bandwidth (Analytical) | `26 SMs × 128 B/clk × 2.21–3.09 GHz` | **7.36–10.28 TB/s** | Analytical ceiling (not microbench-folded) |
| BF16 Tensor Core Peak (`4096³` / `512×16384×2048`) | `cublasLtMatmul` (`CUDA_R_16BF`, FP32 acc) | **34.14 / 29.52 TFLOP/s** | Ridge point vs 314–355 GB/s: **96–109 FLOP/B** |
| FP8 Tensorwide TC Peak (`4096³` / `512×16384×2048`) | `cublasLtMatmul` (`CUDA_R_8F_E4M3`, FP32 acc) | **66.12 / 69.48 TFLOP/s** | Ridge point: **186–210 FLOP/B** |
| Eager Empty Kernel Launch | 1,000 back-to-back launches | **4.66 µs CPU / 13.07 µs GPU** | WDDM inter-kernel launch gap |
| CUDA Graph Replay (100 empty nodes) | 200 graph launches | **36.06 µs CPU / 0.646 µs/node GPU** | **20.2×** lower per-node GPU gap |
| PCIe H2D / D2H `64 B` (Pinned vs. Pageable) | `cudaMemcpyAsync` (500 reps) | **8.69 / 4.32 µs** vs **12.77 / 35.01 µs** | **8.1×** D2H penalty for pageable host memory |
| PCIe H2D / D2H `16 MiB` (Pinned) | `cudaMemcpyAsync` (100 reps) | **20.69 / 17.96 GB/s** | — |

## 4. Profiler and Hardware-Counter Investigation

| Tool | Status | Exact Verified Result / Blocker |
|---|---|---|
| Nsight Compute (`ncu`) | **Unavailable** | `ERROR : nsight-compute directory is not found under /usr/local/cuda-12.8/bin/../ or /opt/nvidia` |
| Nsight Systems (`nsys`) | **Unavailable** | `Error: Nsight Systems 2024.6.2 hasn't been installed with CUDA Toolkit 12.8` |
| CUPTI (`libcupti.so.2025.1.1`, v26) | **Blocked by WSL2 WDDM** | Live probe (`m49_cupti_probe.cpp`): `cuptiActivityEnable` → `CUPTI_ERROR_INVALID_DEVICE (2)`; `cuptiProfilerInitialize` → `CUPTI_ERROR_INVALID_DEVICE (2)`; `cuptiProfilerDeviceSupported` → `isSupported=0`, `CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED (39)`; `cuptiPmSamplingEnable` → `CUPTI_ERROR_INVALID_PARAMETER (1)` |
| Compute Sanitizer (`2025.1.0.0`) | **Available** | Full `memcheck` and `racecheck` supported on SM120 |
| `ptxas`, `cuobjdump`, `nvdisasm` | **Available** | Exact SM120 register counts, shared memory, local spills, and full SASS disassembly |

**Defensible Fallback Methodology**: No hardware counters are fabricated or estimated as measured counters. All kernel and engine evaluations combine CUDA event timing (`cudaEventElapsedTime`), L2-flushed rotating pools (`>= 96 MiB`, `3×` L2), exact logical FLOP/byte accounting, `nvcc -arch=sm_120 -Xptxas=-v` resource reports, `cuobjdump -sass` instruction counts, and Compute Sanitizer verification.

## 5. Re-Established Frozen Baseline Performance (`e27ef682`, binary `b9183e19`)

### 5.1 Graphed Engine Decode Suite (`docs/campaign_vii/m49_baseline_m39_inventory.json`)

| Regime | Precision | KV | Batch | Context | Mean TPOT (ms) | p95 TPOT (ms) | Agg. tok/s |
|---|---|---|---:|---:|---:|---:|---:|
| Short decode | Default FP8 (16 sites) | BF16 | 1 | 128 | **5.64** | 5.75 | 177.2 |
| Short decode | Default FP8 | BF16 | 2 | 128 | **5.67** | 5.88 | 352.5 |
| Short decode | Default FP8 | BF16 | 4 | 128 | **5.73** | 5.92 | 698.5 |
| Short decode | Default FP8 | BF16 | 8 | 128 | **5.86** | 5.98 | 1,365.0 |
| Short decode | Default FP8 | BF16 | 16 | 128 | **5.91** | 6.02 | 2,707.1 |
| Short decode | Default FP8 (eager B=32) | BF16 | 32 | 128 | **6.75** | 6.81 | 4,738.9 |
| Long context | Default FP8 | BF16 | 1 | 2,048 | **6.09** | 6.16 | 164.2 |
| Long context | Default FP8 | BF16 | 1 | 8,192 | **7.86** | 7.95 | 127.2 |
| Long context | Default FP8 | BF16 | 1 | 16,384 | **8.36** | 8.51 | 119.6 |
| Long context | Default FP8 | FP8 | 1 | 8,192 | **6.53** | 7.78 | 153.2 |
| Long context | Default FP8 | FP8 | 1 | 16,384 | **7.97** | 8.06 | 125.5 |
| Pure BF16 ref | BF16 | BF16 | 1 | 128 | **8.33** | 8.46 | 120.1 |
| Pure BF16 ref | BF16 | BF16 | 16 | 128 | **8.48** | 8.59 | 1,885.8 |

### 5.2 Live HTTP Serving Baseline (`docs/campaign_vii/m49_baseline_http.json`, `max_tokens=64`, 3 waves after warmup)

| Config | KV Pages | C=1 TPOT / tok/s | C=8 TPOT / tok/s | C=16 TPOT / tok/s | Cold 1,624-tok TTFT | Sustained Mem Clock |
|---|---:|---:|---:|---:|---:|---:|
| **Default FP8** (`e27ef682`) | 13,292 | **5.73 ms** / 169.5 | 5.87 ms / 1,263.0 | **5.63 ms / 2,443.7** | **138.3 ms** | 12,001 MHz |
| `mxfp8-all` prefill | 11,244 | 5.81 ms / 168.8 | — | — | **72.2 ms** | 11,001 MHz |
| Exp. W4 `q1` compressed | 16,023 | **4.55 ms** / 212.9 | — | 5.21 ms / 2,596.9 | — | 11,001 MHz |
| Exp. W4 `b1` compressed | 18,924 | **3.67 ms** / 261.0 | — | — | — | 11,001 MHz |
| Exp. W4 `m1` compressed | 20,802 | **2.95 ms** / 321.8 | — | 4.86 ms / 2,721.5 | — | 11,001 MHz |
