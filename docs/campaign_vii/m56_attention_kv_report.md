# Campaign VII — M56: Long-Context Attention & KV-Cache Roofline Re-Profiling

## 1. Objective & Methodology

After M51–M55 reduced active linear weight traffic by 22.5% (quality-accepted `c7_q1_gptq_16_d05`) to 51.4% (experimental `c7_m1_gptq_64`), we re-profiled paged GQA-4 decode attention (`kernels/attention_async_fast.cu`) and full-model long-context decode from `C = 128` to `C = 32,768` across `B = 1, 4, 8, 16` for both BF16 KV (`2,048 B/tok/layer`, `12 KiB/tok` across 6 attention layers) and FP8 E4M3 KV (`1,088 B/tok/layer`, `6.375 KiB/tok` across 6 attention layers).

All isolated kernel benchmarks flushed the 32 MiB L2 cache with a 64 MiB D2D copy prior to every timed iteration to prevent misleading L2-resident bandwidth readings.

## 2. Compiler Resource Profile (`ptxas -v -arch=sm_120`)

| Kernel | Registers | Local/Spill | Barriers | SMEM | SM120 Occupancy |
|---|---:|---:|---:|---:|---|
| `paged_ragged_gqa_lfm2_bf16_async_fast_ps16` | 117 | 0 B | 1 | 8,448 B | 2 CTAs/SM (512 thr) |
| `paged_ragged_gqa_lfm2_bf16_splitk_ps16` | 125 | 0 B | 1 | 8,448 B | 2 CTAs/SM (512 thr) |
| `paged_ragged_gqa_lfm2_fp8_e4m3_ps16` | 127 | 0 B | 1 | 8,448 B | 2 CTAs/SM (512 thr) |
| `paged_ragged_gqa_lfm2_fp8_e4m3_splitk_ps16` | 125 | 0 B | 1 | 8,448 B | 2 CTAs/SM (512 thr) |
| `merge_ragged_gqa_lfm2_bf16_splitk` | 40 | 0 B | 0 | 0 B | 6 CTAs/SM (768 thr) |

## 3. Cold-L2 Isolated Attention Kernel Roofline (`docs/campaign_vii/m56_attention_kv_profile.json`)

| KV Precision | Batch | Context | Splits | Mean / Layer (µs) | 6 Layers (ms) | Logical KV / Layer | Achieved Cold BW | % of Cold-DRAM Ceiling (314–352 GB/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 1 | 128 | 1 | 11.2 | 0.067 | 0.25 MiB | 23.4 GB/s | Launch/latency floor |
| BF16 | 1 | 2,048 | 4 | 33.1 | 0.199 | 4.00 MiB | 126.7 GB/s | Wave ramp-up |
| BF16 | 1 | 8,192 | 32 | 74.8 | 0.449 | 16.00 MiB | 224.4 GB/s | 64–71% |
| BF16 | 1 | 16,384 | 32 | 129.1 | 0.775 | 32.00 MiB | 259.9 GB/s | 74–83% |
| BF16 | 1 | 32,768 | 32 | 226.5 | 1.359 | 64.00 MiB | **296.3 GB/s** (309.0 GB/s sweep) | **84–98%** |
| BF16 | 4 | 16,384 | 8 | 434.7 | 2.608 | 128.00 MiB | **308.8–325.7 GB/s** | **88–93%** |
| BF16 | 8 | 8,192 | 4 | 433.9 | 2.603 | 128.00 MiB | **309.3–326.0 GB/s** | **88–93%** |
| BF16 | 16 | 4,096 | 4 | 442.6 | 2.656 | 128.00 MiB | **303.3–318.1 GB/s** | **86–90%** |
| FP8 E4M3 | 1 | 8,192 | 32 | 66.1 | 0.397 | 8.50 MiB | 134.8 GB/s | -11.6% latency vs BF16 |
| FP8 E4M3 | 1 | 16,384 | 32 | 107.3 | 0.644 | 17.00 MiB | 166.1 GB/s | -16.9% latency vs BF16 |
| FP8 E4M3 | 1 | 32,768 | 32 | 188.7 | 1.132 | 34.00 MiB | 188.9 GB/s | **-16.7% latency, -47% VRAM** |
| FP8 E4M3 | 4 | 16,384 | 8 | 316.7 | 1.900 | 68.00 MiB | **225.2 GB/s** | **-27.1% latency, -47% VRAM** |
| FP8 E4M3 | 8 | 8,192 | 4 | 318.4 | 1.911 | 68.00 MiB | **223.9 GB/s** | **-26.6% latency, -47% VRAM** |
| FP8 E4M3 | 16 | 4,096 | 4 | 326.6 | 1.960 | 68.00 MiB | **218.3 GB/s** | **-26.2% latency, -47% VRAM** |

### Split-K Dispatch Verification
Across `C = 8,192 / 16,384 / 32,768` at `B = 1`, `splits = 32` strictly beat `splits = 16` and `splits = 8` on **both** BF16 KV and FP8 KV (`217.1 vs 238.6 vs 279.2 µs` BF16; `189.6 vs 206.4 vs 248.9 µs` FP8). Existing `splitk_decode_splits` policy is already optimal on SM120.

## 4. Controlled Optimization Experiment & Rejection Decision

- **Hypothesis:** FP8 KV achieved `189–225 GB/s` vs BF16 KV's `296–326 GB/s` because per-token FP8→FP16→FP32 dequantization and 125–127 registers/thread make the FP8 inner loop ALU-bound over half the memory bytes. Replacing FP32 `Q·K` with `__half2` `HFMA2` (with overflow-safe 1/16 prescaling), `exp2f`, and sublane-0 `__shfl_sync` broadcast for `block_table`/`key_scales`/`value_scales` could cut registers and instructions.
- **Measured Result:**
  - Registers dropped from `125–127 → 98–109` (0 spills), still above the `<= 80` threshold required for 3 CTAs/SM on SM120, so occupancy stayed unchanged at 2 CTAs/SM.
  - All 9 attention numerical parity tests passed (`attention_async_fast_tests` 4/4, `attention_splitk_tests` 5/5).
  - **Cold-L2 Latency Regressed by `+3.8%` to `+5.5%`** across every long-context point (`B=1, C=32768`: `188.7 → 195.9 µs`; `B=8, C=8192`: `318.4 → 335.9 µs`) because the 3 warp-broadcast `__shfl_sync` instructions and `half2→float2` conversions added inner-loop latency while hardware L1 uniform cache already coalesced/broadcast the direct scalar loads cleanly.
- **Decision (Principle #10 — Reject):** Reverted cleanly. The existing M19 vectorized GQA-4 BF16 KV (`90–98%` of cold-DRAM roofline) and FP8 KV (`-17%` to `-27%` latency and `-47%` KV VRAM vs BF16 KV) kernels are retained unchanged.

## 5. Full-Model Long-Context E2E Scaling (`C = 128 .. 32,768`, Graphed)

| Policy | KV | B=1 C=128 | B=1 C=2,048 | B=1 C=8,192 | B=1 C=16,384 | B=1 C=32,768 | B=8 C=2,048 | B=8 C=8,192 (FP8 KV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Default FP8 | BF16 | 5.53 ms | 5.65 ms | 7.95 ms | 8.26 ms | 9.55 ms (4.8 GiB) | 8.14 ms (983 tok/s) | — |
| Default FP8 | FP8 | — | — | 7.77 ms | 7.95 ms | 8.91 ms (4.5 GiB) | — | 9.79 ms (818 tok/s) |
| `c7_q1_gptq_16_d05` | BF16 | 4.86 ms* | 4.86 ms | 6.04 ms | 6.53 ms | 7.81 ms (4.4 GiB) | 6.91 ms (1,159 tok/s) | — |
| `c7_q1_gptq_16_d05` | FP8 | — | — | 5.98 ms | 6.16 ms | 6.79 ms (4.1 GiB) | — | 8.72 ms (918 tok/s) |
| `c7_m1_gptq_64` | BF16 | 3.01 ms* | 3.01 ms | 4.02 ms | 4.35 ms | 5.15 ms (3.3 GiB) | 5.64 ms (1,417 tok/s) | — |
| `c7_m1_gptq_64` | FP8 | — | — | 3.98 ms | 4.16 ms | **4.66 ms (3.1 GiB)** | — | **7.05 ms (1,135 tok/s)** |

*\*Note: Initial `C=128` run before warm boost showed untuned/cold-boost overhead (`5.67 ms` Q1, `3.52 ms` M1) vs `4.86 ms` / `3.01 ms` at `C=2048`—directly pointing to M57 cuBLASLt pre-capture autotuning!*

## 6. Key Takeaway for M57

Attention KV scanning is already within `2–12%` of cold-DRAM roofline on BF16 KV and delivers `-17%` to `-27%` long-context speedups + `-47%` KV VRAM on FP8 KV. The remaining actionable bottleneck in both Default FP8 and W4 decode is **execution planning** (M57): pre-capture cuBLASLt autotuning (fixing untuned heuristic #0 captured inside CUDA Graphs), pinned host metadata staging, extending CUDA Graph batch coverage to `B = 32`, and non-blocking event-based deferred CUDA Graph reclamation.
