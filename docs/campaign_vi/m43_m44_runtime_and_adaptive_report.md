# Campaign VI — M43 Compressed Weight Residency & M44 Workload-Adaptive Precision Report

## 1. M43 Typed Compressed-Weight Architecture & Residency

- **Typed zero-overhead storage**: Extended `LinearWeight` (`src/model/lfm2/weights.rs`) with `bf16: Option<Tensor<bf16>>`, `w4_asym: Option<W4AsymLinearWeight>`, and cached `[n, k]` dimensions; `W4AsymLinearWeight` stores packed `Arc<Tensor<u32>>` (`[N, K/8]`) and packed `(scale, zero)` `Arc<Tensor<u32>>` (`[N, K/g]`, upgraded from BF16 to FP16 `__half2` in M45 for 8× finer metadata precision; note M41/M42/M44 measurements preceded that M45 metadata upgrade, while M45 quality, ABBA HTTP serving, and M46 Compute Sanitizer were executed on the final FP16 metadata kernel). Zero dynamic dispatch, zero trait objects, zero runtime string lookups in hot paths.
- **Provenance-gated opt-in CLI**: `--w4-policy <PATH>` and `--w4-residency <compressed|retain-bf16>` (`src/precision.rs`, `src/main.rs`). Strictly opt-in; default BF16 / FP8 runtime behavior is 100% unchanged. `W4CompressionPolicy::validate` rejects schema mismatches, model SHA-256 mismatches, tokenizer SHA-256 mismatches, and unknown site names before mutating weights.
- **Two residency modes**:
  1. `CompressedDeployment` (default when `--w4-policy` is set): Drops `weight.bf16` on all W4-compressed body sites immediately after startup quantization (`130–172 ms` GPU startup cost), freeing **`1,430–1,835 MiB`** of actual GPU VRAM before KV cache allocation in `GpuMemoryBudget` (which accounts for the lazily allocated `64 MiB` shared `PrefillWorkspace::w4_dequant_scratch` buffer).
  2. `RetainBf16Reference`: Retains original BF16 weights alongside W4 copies for zero-dequant BF16 prefill or side-by-side reference comparison.
- **CUDA Graph & Sanitizer verification**:
  - Extended `DecodeGraphKey` (`src/model/lfm2/decode_executor.rs`) with `w4_generation: u64` and `w4_enabled: bool`.
  - `m43_w4_runtime_integration_and_cuda_graph_parity`: Verified **`max_diff == 0.0` (100% bit-exact parity)** between eager and CUDA-graphed `DecodeExecutor` across `B=1, B=8` (BF16 KV) and `B=1` (FP8 KV).
  - Compute Sanitizer on `kernels/int4_linear.cu` (`m40_int4_kernel_matches_dequant_reference`):
    - **`memcheck`**: `0 errors`
    - **`racecheck`**: `0 hazards (0 errors, 0 warnings)`

## 2. M44 Workload-Adaptive Dispatch & Full-Model Engine Performance (`docs/campaign_vi/m44_adaptive_engine_bench.json`)

Dispatch contract per W4-compressed projection:
- **`M <= 2`**: Bank-conflict-free warp-coalesced `__ldg` fused-dequant GEMV.
- **`3 <= M <= 32`** (`DEFAULT_W4_DEQUANT_PREFILL_THRESHOLD = 32`): BF16→FP32 **Tensor Core WMMA** fused-dequant GEMM (`BM=16, BN=64, BK=128`).
- **`M > 32`**: Uses resident BF16 if present (`RetainBf16Reference`), else dequantizes on-the-fly into the single reusable `64 MiB` `PrefillWorkspace::w4_dequant_scratch` buffer and runs cuBLASLt BF16 Tensor Core GEMM (`CompressedDeployment`).

### Startup Quantization & Actual Resident Weight Memory

| Configuration | Residency | Startup Quant (ms) | Resident Weights (MiB) | Saved vs Campaign V | Actual GPU VRAM @ C=128 (MiB) |
|---|---|---:|---:|---:|---:|
| Campaign V FP8 (16 FP8 + 61 BF16) | BF16 + FP8 copy | 12.1 | 2,728.2 | baseline | 4,546 |
| `q1_quality_first_16w4` | Compressed | 89.9 | 1,953.2 | -775.0 MiB (-28.4%) | 3,906 (-640 MiB) |
| **`b1_balanced_40w4`** | **Compressed** | **130.8** | **1,298.7** | **-1,429.5 MiB (-52.4%)** | **3,266 (-1,280 MiB)** |
| **`m1_memory_speed_64w4`** | **Compressed** | **171.7** | **1,099.4** | **-1,628.8 MiB (-59.7%)** | **3,106 (-1,440 MiB)** |
| **`m2_max_memory_68w4_0fp8`** | **Compressed** | **166.0** | **893.0** | **-1,835.2 MiB (-67.3%)** | **2,786 (-1,760 MiB)** |

### Graphed Full-Model Decode Latency & Throughput

| Regime | Campaign V FP8 | `q1_16w4` | `b1_40w4` | **`m1_64w4`** | `m2_68w4 (0 FP8)` | **`m1` vs Campaign V** |
|---|---:|---:|---:|---:|---:|---:|
| **B=1, C=128 (BF16 KV)** | 5.86 ms (170.8 tok/s) | 5.74 ms | 4.44 ms (225.2) | **3.00 ms (333.5 tok/s)** | 3.89 ms (256.9) | **`-48.8%` TPOT (`1.95×`)** |
| **B=4, C=128 (BF16 KV)** | 5.72 ms (699.8 tok/s) | 5.54 ms | 5.59 ms (715.6) | **4.88 ms (819.0 tok/s)** | 5.12 ms (781.2) | **`-14.7%` TPOT (`1.17×`)** |
| **B=8, C=128 (BF16 KV)** | 5.73 ms (1,396 tok/s) | 5.59 ms | 5.20 ms (1,538) | **5.07 ms (1,579 tok/s)** | 5.32 ms (1,503) | **`-11.5%` TPOT (`1.13×`)** |
| **B=16, C=128 (BF16 KV)** | 5.89 ms (2,717 tok/s) | 5.48 ms | 5.31 ms (3,016) | **5.09 ms (3,141 tok/s)** | 5.37 ms (2,979) | **`-13.6%` TPOT (`1.16×`)** |
| **B=1, C=8,192 (BF16 KV)** | 6.11 ms (163.8 tok/s) | — | 5.00 ms (199.9) | **4.10 ms (243.9 tok/s)** | — | **`-32.9%` TPOT (`1.49×`)** |
| **B=1, C=16,384 (BF16 KV)** | 6.49 ms (154.0 tok/s) | — | 5.38 ms (185.7) | **4.57 ms (218.6 tok/s)** | — | **`-29.6%` TPOT (`1.42×`)** |
| **B=1, C=16,384 (FP8 KV)** | — | — | 5.07 ms (197.1) | **4.19 ms (238.5 tok/s)** | — | **238.5 tok/s @ 16K!** |

### Adaptive Prefill TTFT (`CompressedDeployment`, `thr=32`)

| Prompt Length | Campaign V BF16 | `q1_16w4` | `b1_40w4` | `m1_64w4` | `m2_68w4` | `m1` Δ vs BF16 |
|---|---:|---:|---:|---:|---:|---:|
| `L = 128` | 13.14 ms | 17.06 ms | 20.67 ms | 21.85 ms | 20.28 ms | +8.71 ms |
| `L = 512` | 39.91 ms | 44.35 ms | 47.10 ms | 47.97 ms | 47.91 ms | +8.06 ms (+20.2%) |
| `L = 1,825` | 161.32 ms | 178.85 ms | 188.37 ms | 190.31 ms | 197.15 ms | +28.99 ms (+18.0%) |

**Adaptive crossover finding**: The `thr = 32` default crossover was selected from M40 cold-DRAM kernel profiling (`w4_wmma` beats `dequant+BF16` at `M <= 32`, while `dequant+BF16` wins at `M >= 64`). In the M44 full-model prefill suite (`L ∈ {128, 512, 1825}` with 512-token chunks, so every chunk had `M >= 128`), all three tested settings (`16, 32, 64`) exercised the same `dequant+BF16` path, confirming stable reusable-scratch prefill overhead (`+18.0%` at `L=1825` while saving `1.63 GiB` of duplicate BF16 weights).
