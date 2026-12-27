# M60.2 — Corrected Hardware Roofline, Prefill FLOP Accounting & Workload Identity

## 1. Decode Roofline Methodology & Terminology Discipline

Earlier Campaign VII summaries reported `96.8%` for Default FP8 (`5.666 ms` on `1,820.33 MB` logical weight traffic) and `90.1%` for `c7_m1_gptq_64` (`2.958 ms` on `884.08 MB`) against `331.93 GB/s` cold-DRAM read bandwidth. **That ratio is an *effective logical-weight bandwidth ratio* computed from analytical logical byte accounting and CUDA-event wall time — NOT a hardware-counter-measured DRAM utilization figure.**

To eliminate ambiguity, Campaign VII / M60 strictly separates six distinct quantities:

| Metric | Definition | RTX 5060 Laptop (SM120) Value | Source / Availability |
|---|---|---|---|
| **Analytical DRAM bus peak (P0 12,001 MHz)** | `12,001 MHz × 2 (DDR/PAM3 eff. 24 Gbps) × 128-bit / 8` | `384.03 GB/s` | Analytical (cold idle burst) |
| **Analytical DRAM bus peak (sustained 11,001 MHz)** | Sustained power-limited P-state under 77–83 W load | `352.03 GB/s` | Analytical (`nvidia-smi` observed clock) |
| **Measured cold-DRAM microbenchmark** | 512 MiB contiguous streaming read / write / copy (`m49_probe.cu`) | `331.93 / 331.43 / 318.20 GB/s` | Measured (CUDA events, `hardware.csv`) |
| **Logical weight traffic (`B=1`)** | Sum of active weight + scale/zero bytes across 77 linear sites | `1,820.33 MB` (FP8) / `1,410.33 MB` (Q1) / `884.08 MB` (M1) | Exact analytical integer bytes (`m60_memory_inventory.json`) |
| **Effective logical weight bandwidth** | `logical_weight_bytes / step_wall_s` | `321.3 GB/s` (Default FP8) / `294.5 GB/s` (Q1) / `298.9 GB/s` (M1) | Derived from CUDA-event step time |
| **Physical DRAM traffic / counter utilization** | Actual GDDR7 read+write sectors (including L2 misses, KV, activations, metadata, writeback) | **Unavailable on WSL2 WDDM** | Blocked: `ncu 2025.1.1` (`LibraryNotLoaded`), `nsys` (0 GPU rows), `CUPTI v26` (`CUPTI_ERROR_INVALID_DEVICE`) |

### What Logical-Weight Bandwidth Omits (Why `321.3 / 331.9 = 96.8%` Is Not Physical Saturation Proof)
1. **L2 cache reuse (32 MiB L2):** Small weights (`attn_kv`, `conv_out`, `norm` weights), activations, and short-context KV (`C=128` BF16 KV is only `1.5 MiB` across 6 layers) are largely L2-resident (`1,026.5 GB/s` measured L2 bandwidth), which reduces physical DRAM traffic below logical total bytes.
2. **Omitted non-weight traffic:** KV-cache reads/writes, ShortConv state reads/writes, intermediate activations, and weight scale/zero metadata add physical bytes not counted in weight-only denominators (at `C=16,384` BF16 KV, KV alone adds `192 MiB/step`).
3. **Power-state / clock shifts:** Cold bursts run at `12,001 MHz` (`384.0 GB/s` theoretical), whereas sustained serving settles at `11,001 MHz` (`352.0 GB/s` theoretical, `-8.3%`). Comparing a cold-clock microbenchmark against a warm-clock serving step (or vice versa) distorts ratios by up to `~8.3%`.
4. **Serial dependencies & non-linear latency:** 33 RMSNorms, 16 SwiGLU ops, 10 ShortConv kernels, 6 attention + RoPE kernels, and argmax sampling contribute `~0.35–0.55 ms` of latency-bound/launch-bound time that overlaps only partially with GEMM streaming.

**Defensible conclusion:** Default FP8 `B=1` decode (`5.67 ms` engine / `5.49 ms` HTTP) achieves an **effective logical weight throughput of `321–332 GB/s`**, placing it within `~5–10%` of the measured cold-DRAM streaming ceiling (`331.9 GB/s`) under sustained 11 GHz operation; however, exact physical DRAM sector efficiency and warp stall breakdown remain **unverified via hardware counters on WSL2**.

---

## 2. Corrected Prefill FLOP Accounting (`M60.2B`)

### Bug Identified in M59 `campaign_vii_final_report.md`
The previous M59 final report stated:
> `4.27 TFLOPs / 34.0 TFLOP/s = 125.6 ms` linear-GEMM-only floor → concluded BF16 cold TTFT `≤ 120 ms` is *"physically impossible"*.

**Audit finding:** That `4.2713 TFLOP` figure erroneously multiplied the full `lm_head` (`65,536 × 2,048 = 134,217,728` params) by **every prompt token (`M = 1,825`)**, adding `+0.4899 TFLOPs (+12.9%)` of non-existent work!

In actual production execution (`src/model/lfm2/prefill_executor.rs` + `src/engine/serving/radix_owner.rs`):
- `maximum_prefill_tokens = 512`, so `L = 1,825` executes as **4 chunks**: `[512, 512, 512, 289]`.
- Chunks 1–3 call `forward_ragged_batch_no_logits` (`emit_logits = false`) → **0 `lm_head` FLOPs**.
- Chunk 4 (`289` tokens) calls `forward_ragged_batch` with `single_last_row_output = true` → calls `lm_head_last_row_dispatch`, executing `lm_head` on **exactly `M_lm = 1` row** (`0.000268 TFLOPs`)!

### Exact Executed Prefill FLOPs (`FLOPs = sum(2 × M_i × N_i × K_i)`)

LFM2.5-1.2B exact architecture (`config.json`): `H = 2048`, `F = 8192` (`block_auto_adjust_ff_dim = true`), `V = 65536`, 16 layers (`10` ShortConv `L_cache = 3`, `6` full attention with `32` Q heads, `8` KV heads, `head_dim = 64`).

- **76 Body linear projections per token**: `1,035,993,088` parameters (`2.071986 GFLOP/token`):
  - `16 × mlp.gate_up [16384, 2048]`: `536,870,912`
  - `16 × mlp.down [2048, 8192]`: `268,435,456`
  - `10 × conv.in_proj [6144, 2048]`: `125,829,120`
  - `10 × conv.out_proj [2048, 2048]`: `41,943,040`
  - `6 × attn.q_proj [2048, 2048]`: `25,165,824`
  - `6 × attn.k_proj [512, 2048]`: `6,291,456`
  - `6 × attn.v_proj [512, 2048]`: `6,291,456`
  - `6 × attn.out_proj [2048, 2048]`: `25,165,824`
- **`lm_head [65536, 2048]` (`M_lm = 1` last row only)**: `134,217,728` params → `0.2684 GFLOP`.

| Component | `L = 1,624` Tokens (M58 Pilot) | `L = 1,825` Tokens (Canonical M59/M60) | Notes |
|---|---:|---:|---|
| 76 Body Linear GEMMs (`2 × L × 1.036B`) | `3.3649 TFLOP` | `3.7814 TFLOP` | Chunks `[512,512,512,88]` / `[512,512,512,289]` |
| `lm_head` (`M_lm = 1` last row only) | `0.000268 TFLOP` | `0.000268 TFLOP` | Erroneously counted as `0.4899 TFLOP` in M59 final report |
| Causal Attention (6 layers, **useful** triangular `L(L+1)/2`) | `0.0649 TFLOP` | `0.0819 TFLOP` | FlashAttention skips masked upper-triangle tiles; diagonal tiles do ~50% masked work |
| Causal Attention (full square `L²` upper bound) | `0.1296 TFLOP` | `0.1637 TFLOP` | Upper bound without causal block skipping |
| ShortConv (`10L, k=3`) + 33 RMSNorm + 16 SwiGLU + 6 RoPE | `0.0017 TFLOP` | `0.0019 TFLOP` | Bandwidth/latency-bound, negligible FLOPs |
| **Total Actual Executed Useful FLOPs** | **`3.4317 TFLOP`** | **`3.8654 TFLOP`** | Reconciles M50's `~3.84 TFLOP` estimate (`3.78 + ~0.06`) |
| **Theoretical Compute Floor @ `34.00 TFLOP/s`** | **`100.93 ms`** | **`113.69 ms`** | **Below 120 ms — NOT physically impossible by FLOPs alone** |
| Measured HTTP Cold TTFT (Default BF16 prefill) | `137.5 ms` *(M58 pilot)* | `158.1–158.6 ms` *(M59/M60)* | Effective end-to-end `24.4–25.0 TFLOP/s` (`71.7–73.4%` of isolated 4096³ BF16 GEMM peak) |

### Evidence-Based Feasibility Conclusion (Replacing "Physically Impossible")
- **Why `< 120 ms` is NOT physically impossible:** Actual executed useful FLOPs for `L = 1,825` are `3.8654 TFLOP`, yielding a `113.69 ms` theoretical compute floor at the measured `34.00 TFLOP/s` isolated 4096³ BF16 Tensor Core peak (not `125.6 ms`).
- **Why `< 120 ms` is practically unattainable in pure BF16 without disproportionate engineering or precision change:** Reaching `120 ms` HTTP TTFT requires sustaining `> 32.2 TFLOP/s` (`94.7%` of the isolated 4096³ BF16 GEMM peak) **end-to-end** across smaller shapes (`attn_kv [512, 2048]`, tail chunk `M=289`), FlashAttention (`~10–14 ms`), ShortConv/norms/SwiGLU (`~6–8 ms`), and HTTP/tokenization overhead (`~2–4 ms`). Campaign V already provides an opt-in precision solution (`--prefill-precision mxfp8-all` at `~75.5 ms`), so reopening pure-BF16 prefill kernel micro-optimization is not justified.

---

## 3. Benchmark Workload Identity Reconciliation (`1,624` vs `1,825` Prompt Tokens)

| Artifact | Prompt Construction | Exact Tokenizer Length | Default FP8 Cold TTFT | Direct Comparison Allowed? |
|---|---|---:|---:|---|
| Campaign V historical baseline (`docs/campaign_v/`) | Fixed 1,825-token prompt | `1,825` tokens | `141.1 ms` (BF16) / `75.5 ms` (MXFP8-all) | Historical reference (different serving build & power state) |
| M58 pilot (`docs/campaign_vii/m58_abba_http_serving.json`) | `make_prompt(1150, ...)` without padding | **`1,624` tokens** | `137.5 ms` (Base) / `139.0 ms` (C7) | **NOT directly comparable to 1,825-token runs**; labeled historical M58 pilot |
| M59 / M60 canonical HTTP (`scripts/m58_abba_serving_qualification.py`) | `make_prompt(1150, "fixed") + " test" * pad` calibrated against `/v1/chat/completions` usage | **Exactly `1,825` tokens** (asserted `cold["prompt"] == 1825`) | `158.1 ms` (Base) / `158.6 ms` (C7) | **Canonical paired comparison workload** |
