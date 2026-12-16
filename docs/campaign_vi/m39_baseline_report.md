# Campaign VI — M39 Post-Campaign-V Baseline Freeze & Exact Weight Inventory

## 1. Frozen Baseline & Environment Provenance

| Field | Value |
|---|---|
| Repository | `https://github.com/nguyentuongbachhy/lfm25-inference` |
| Campaign V accepted commit | `11dd631cce24cdca4ebdbfc4f34acdb0511efc05` |
| Campaign VI worktree & branch | `research/sensitivity-aware-weight-compression` |
| Frozen Campaign V binary SHA-256 | `a0fa9b896c89d09648d679fb2bcce278f0059f81dc77519f2cf67abd94d05130` |
| Model (`model.safetensors`) | `1ba63d9a87039a6d56fa90e2b99a3f88...` (`LFM2.5-1.2B-Instruct`, 16 layers: 10 conv + 6 GQA-4 attn) |
| Config (`config.json`) | `15d6157f...` (`hidden=2048`, `effective_intermediate=8192`, `raw_intermediate=12288`, `vocab=65536`) |
| Tokenizer (`tokenizer.json`) | `df1d8d5e...` |
| GPU / Driver / CUDA / Rust | NVIDIA GeForce RTX 5060 Laptop GPU (SM120, 8,151 MiB GDDR7, ~360 GB/s cold DRAM, 32 MB L2), Driver `610.62`, CUDA `12.8.93`, `rustc 1.97.1` |
| Active Campaign V decode policy | `docs/benchmarks/fp8/selected-policy.json` (16/77 FP8 E4M3 decode sites, 61/77 BF16, `max_fp8_batch=16`) |

## 2. Inherited Campaign V Acceptance Gaps Closed in M39

1. **Gap 1 — C=16 decode comparison**: Reused M38 paired HTTP C=16 evidence (`m38_bridge_results.json`: `6.22 ms` mean TPOT, `1,482.2 tok/s`, 48/48 OK) and added full engine-level graphed `B = 1, 2, 4, 8, 16, 32` baselines in `docs/campaign_vi/m39_weight_inventory.json`.
2. **Gap 2 — 8K–16K decode baseline**: Measured single-stream graphed engine decode across `C = 128, 2048, 8192, 16384` for both BF16 KV and FP8 KV (table below).
3. **Gap 3 — Experimental fused FP8 flag precision guards**: Guarded all 5 experimental `--fused-rms-fp8` and `--fused-swiglu-fp8` dispatch sites in `src/model/lfm2/mod.rs` with `precision.activation_quantization == ActivationQuantization::StaticTensorwideE4M3`.
4. **Gap 4 — MXFP8 first-hit autotuning warmup**: Extended `warm_serving_path` in `src/engine/serving/mod.rs` to warm MXFP8 prefill shapes `M ∈ {128, 256, 384, 512}` at startup (and added `prefill_workspace` to OOM diagnostics).
5. **Gap 5 — `PrefillWorkspace` intermediate sizing**: Updated `PrefillWorkspace::new` and `PrefillWorkspace::required_bytes` in `src/model/lfm2/prefill_executor.rs` to use `config.effective_intermediate_size()` (`8192` instead of raw `12288`), cutting `PrefillWorkspace(576)` from `~61.6 MiB` to **`44.03 MiB`** (`-17.6 MiB`).

Verification: `check_architecture_boundaries.py`, `cargo clippy --no-default-features --all-targets -- -D warnings`, `cargo clippy --features cuda --all-targets -- -D warnings`, and `cargo test --no-default-features --quiet` all exited `0`.

## 3. Exact 77-Projection Weight & Traffic Inventory

Total linear parameters across all 77 projections: **`1,170,210,816`** (embedding tied with `lm_head`: `134,217,728` params = `268.44 MB` BF16; non-linear norm/conv1d weights: `157,696` params = `0.32 MB` BF16).
Total resident linear weight bytes under Campaign V default (`selected-policy.json`):
- BF16 master linear weights: **`2,340.42 MB`** (`2,232.00 MiB`)
- FP8 E4M3 decode shadow copy (16 sites): **`+520.09 MB`** (`+496.00 MiB`)
- Combined linear weight residency: **`2,860.51 MB`** (`2,728.00 MiB`)
- **Active `M=1` logical decode weight traffic**: **`1,820.33 MB / step`** (`1,736.00 MiB / step`), reproducing the exact Campaign IV/V byte count.

| Operator family | Sites (FP8/BF16) | Shape `[N, K]` | BF16 res. (MB) | Active M=1 traffic (MB) | Traffic share | Cold-DRAM M=1 est. (~360 GB/s) | W4A16 g=64 M=1 traffic (MB) | Max M=1 traffic saved (MB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `mlp.gate_up` | 16 (8 / 8) | `[16384, 2048]` | 1,073.7 | **805.3** | **44.2%** | ~2.24 ms | 285.2 | **-520.1** |
| `mlp.down` | 16 (7 / 9) | `[2048, 8192]` | 536.9 | **419.4** | **23.0%** | ~1.17 ms | 142.6 | **-276.8** |
| `conv.input` | 10 (0 / 10) | `[6144, 2048]` | 251.7 | **251.7** | **13.8%** | ~0.70 ms | 66.8 | **-184.9** |
| `lm_head` | 1 (1 / 0) | `[65536, 2048]` | 268.4 | **134.2** | **7.4%** | ~0.37 ms | 71.3 | **-62.9** |
| `conv.output` | 10 (0 / 10) | `[2048, 2048]` | 83.9 | **83.9** | **4.6%** | ~0.23 ms | 22.3 | **-61.6** |
| `attention.query` | 6 (0 / 6) | `[2048, 2048]` | 50.3 | **50.3** | **2.8%** | ~0.14 ms | 13.4 | **-36.9** |
| `attention.output` | 6 (0 / 6) | `[2048, 2048]` | 50.3 | **50.3** | **2.8%** | ~0.14 ms | 13.4 | **-36.9** |
| `attention.key` | 6 (0 / 6) | `[512, 2048]` | 12.6 | **12.6** | **0.7%** | ~0.04 ms | 3.3 | **-9.3** |
| `attention.value` | 6 (0 / 6) | `[512, 2048]` | 12.6 | **12.6** | **0.7%** | ~0.04 ms | 3.3 | **-9.3** |
| **Total (77 sites)** | **77 (16 / 61)** | — | **2,340.4** | **1,820.3** | **100.0%** | **~5.06 ms** | **621.6** | **-1,198.7 (-65.8%)** |

> **Critical bandwidth observation (L2 vs Cold DRAM)**: Isolated single-matrix microbenchmarks (`docs/campaign_vi/m39_weight_inventory.json`) show `16384x2048` FP8 (`33.6 MB`) at `766.5 GB/s` and `2048x8192` FP8 (`16.8 MB`) at `570.2 GB/s` due to RTX 5060 Laptop's 32 MB L2 cache, whereas `65536x2048` (`134.2 MB` FP8 / `268.4 MB` BF16) spills L2 and reveals true cold GDDR7 DRAM throughput of **`300–362 GB/s`**. During full-model decode, all 77 matrices stream sequentially through L2, so every layer is cold-DRAM bound (`1,820.3 MB / 360 GB/s ≈ 5.06 ms` linear + `~0.51 ms` non-linear/attention = **`5.57 ms`** measured graphed TPOT). All M40 primitive benchmarks must therefore flush L2 / rotate across `>64 MB` weight pools to measure honest cold-DRAM speedup.

## 4. Post-Campaign-V Graphed Engine Decode Baseline (`m39_weight_inventory.json`)

| Regime | Precision | KV | Batch | Context | Mean TPOT (ms) | p95 TPOT (ms) | Agg. tok/s | VRAM used (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Short decode | FP8 selected | BF16 | 1 | 128 | **5.57** | 5.80 | 179.5 | 4,546 |
| Short decode | FP8 selected | BF16 | 2 | 128 | **5.68** | 5.76 | 352.2 | 4,546 |
| Short decode | FP8 selected | BF16 | 4 | 128 | **5.77** | 5.82 | 692.7 | 4,546 |
| Short decode | FP8 selected | BF16 | 8 | 128 | **5.80** | 5.96 | 1,378.2 | 4,546 |
| Short decode | FP8 selected | BF16 | 16 | 128 | **5.83** | 6.05 | 2,743.0 | 4,546 |
| Short decode | FP8 selected (BF16 fallback) | BF16 | 32 | 128 | **6.87** | 7.14 | 4,655.8 | 4,546 |
| Long context | FP8 selected | BF16 | 1 | 2,048 | **6.23** | 6.54 | 160.5 | 4,546 |
| Long context | FP8 selected | BF16 | 1 | 8,192 | **6.57** | 7.92 | 152.2 | 4,546 |
| Long context | FP8 selected | BF16 | 1 | 16,384 | **8.38** | 8.53 | 119.4 | 4,546 |
| Short/Long FP8 KV | FP8 selected | FP8 | 1 | 128 | **6.36** | 7.67 | 157.3 | 4,546 |
| Long FP8 KV | FP8 selected | FP8 | 1 | 8,192 | **7.74** | 7.85 | 129.2 | 4,546 |
| Long FP8 KV | FP8 selected | FP8 | 1 | 16,384 | **7.97** | 8.07 | 125.4 | 4,546 |
| Pure BF16 ref | BF16 ref | BF16 | 1 | 128 | **8.35** | 10.13 | 119.7 | 4,354 |
| Pure BF16 ref | BF16 ref | BF16 | 8 | 128 | **8.37** | 8.55 | 955.2 | 4,354 |
| Pure BF16 ref | BF16 ref | BF16 | 16 | 128 | **8.50** | 8.66 | 1,882.1 | 4,354 |

## 5. Highest-Leverage Compression Targets (M39 Acceptance)

1. **`mlp.gate_up` + `mlp.down` (32 sites)**: **`1,224.7 MB` (`67.3%` of M=1 traffic)**, `1,610.6 MB` BF16 residency. Compressing to W4A16 saves up to `796.9 MB/step` (`-43.8%` of total model traffic!) and `~1,182 MB` resident VRAM when dropping BF16 copies.
2. **`conv.input` + `conv.output` (20 sites, currently 100% BF16!)**: **`335.6 MB` (`18.4%` of M=1 traffic)**. Currently untouched by FP8 — compressing to W4A16 (or FP8 for sensitive sites) yields up to `246.5 MB/step` (`-13.5%` traffic) and a ~3.5–3.8× per-site speedup over BF16!
3. **`lm_head` (1 site, FP8)** & **`attention.{q,k,v,o}` (24 sites, BF16)**: `134.2 MB` (`7.4%`) and `125.8 MB` (`6.9%`) respectively — historically higher numerical sensitivity (`lm_head` failed NVFP4 model propagation despite strong local error), making them prime candidates for sensitivity-aware selective retention at FP8/BF16 in M41–M42.
