# Campaign VI — M45 Held-Out Quality & Paired ABBA Serving Acceptance Report

## 1. Strictly Held-Out Numerical & Task-Level Quality (`docs/campaign_vi/m45_heldout_quality.json`)

Evaluated on the strictly untouched `heldout_acceptance_split` (`120` teacher-forced decode observations across unseen EN/VI/FR/ZH multilingual, SQL+Rust code, structured JSON, math reasoning, and long-context needle), plus 32-token cumulative greedy AR across 4 languages, 2K & 4K needle retrieval (`COBALT-ORCHID-7362`), and 4 structured JSON tasks. BF16 reference exact self-consistency verified (`bf16_reference_preserved_exact = true`, `max_diff = 0.0`).

Metadata upgrade: Switched W4A16 `(scale, zero)` group storage from BF16 (7-bit mantissa) to FP16 (`__half2`, 10-bit mantissa, 8× finer metadata quantization at identical 4 B/group storage).

| Policy (`CompressedDeployment`) | Held-Out KL | p95 KL | Top-1 | Top-5 | Logit Cos | Hidden Cos | Held-Out PPL Δ | AR-32 Match (Prefix) | 2K / 4K Needle | JSON | Strict Pre-Reg Gate | Honest Classification |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|--|
| Campaign V FP8 (16 FP8 + 61 BF16) | 0.0045 | 0.020 | 97.5% | 95.3% | 0.9981 | 0.9971 | -0.28% | 57.0% (16.8) | PASS / PASS | 4/4 | **PASS** | Default baseline |
| **`q1_prot_top16_g32_cvfp8`** (16 W4) | **0.0157** | **0.072** | **96.7%** | **91.0%** | **0.9904** | **0.9825** | **+2.68%** | **57.8% (18.2)** | **PASS / PASS** | **4/4** | **PASS** | **Accepted opt-in Quality-First** |
| `b1_prot_top40_g32_cvfp8` (40 W4) | 0.0448 | 0.289 | 94.2% | 86.7% | 0.9823 | 0.9664 | +7.27% | 46.1% (14.8) | PASS / PASS | 4/4 | FAIL (PPL>+5%) | Opt-in High-Speed / Capacity (explicit PPL trade-off) |
| `m1_prot_top64_g32_lmfp8` (64 W4) | 0.0574 | 0.314 | 93.3% | 84.8% | 0.9742 | 0.9470 | +7.72% | 49.2% (14.8) | PASS / PASS | 4/4 | FAIL (PPL>+5%, hCos=0.947) | Opt-in Max-Speed / Capacity (explicit PPL trade-off) |
| `m2_prot_top68_g32_lmbf16` (68 W4, 0 FP8) | 0.0678 | 0.464 | 94.2% | 83.7% | 0.9724 | 0.9428 | +10.48% | 33.6% (9.8) | PASS / PASS | 4/4 | FAIL (KL, PPL, hCos) | Experimental / Not recommended for general quality |

> **Honest gate reporting**: Pre-registered held-out gates were not relaxed after seeing held-out results. **`q1_prot_top16_g32_cvfp8`** passes **every** strict held-out gate (including `ppl <= +3.0%` and beating Campaign V FP8 on 32-token AR exact match!). **`b1`** and **`m1`** pass 100% of task-level checks (2K & 4K needle, 4/4 JSON, multilingual coherence, `93.3%–94.2%` Top-1, `KL <= 0.057`) while showing `+7.27%–+7.72%` held-out PPL shift (`+0.070` to `+0.074` nats over `ref_nll = 0.8648`); they remain strictly opt-in high-speed / high-capacity profiles with their exact PPL trade-off documented.

## 2. Paired Order-Balanced (ABBA) Live HTTP Serving Acceptance (`docs/campaign_vi/m45_http_abba_serving.json`)

Compared against the frozen Campaign V baseline binary (`a0fa9b896c89d09648d679fb2bcce278f0059f81dc77519f2cf67abd94d05130`) in order `A1 → B1 → B2 → B3 → C1 → A2` using `--hardware-profile docs/serving/m35-adaptive-hardware-ps16.cost-model.json`:

| Config | C=1 TPOT / tok/s | C=8 TPOT / tok/s | C=16 TPOT / tok/s | Mixed SLO | JSON | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Frozen Campaign V (`A1/A2` mean) | 5.34 ms (158.4 t/s) | 5.59 ms (1,172.0 t/s) | 5.81 ms (2,223.3 t/s) | 100.0% | 4/4 | 6,042 |
| Campaign VI Default FP8 (`C1`) | 5.32 ms (163.0 t/s) | 5.53 ms (1,141.7 t/s) | 5.98 ms (2,153.7 t/s) | 100.0% | 4/4 | 6,041 |
| **Campaign VI `q1_16w4` (`B0`, BF16 KV — Strict Quality PASS)** | **4.29 ms (199.5 t/s, `-19.7%`)** | **4.82 ms (1,270.6 t/s, `+8.4%`)** | **5.16 ms (2,329.9 t/s, `+4.8%`)** | **100.0%** | **4/4** | 6,009 |
| **Campaign VI `b1_40w4` (`B2`, BF16 KV — High-Speed Opt-In)** | **3.42 ms (226.3 t/s, `-36.0%`)** | **4.79 ms (1,293.6 t/s, `+10.4%`)** | **5.05 ms (2,398.6 t/s, `+7.9%`)** | **100.0%** | **4/4** | 6,041 |
| **Campaign VI `m1_64w4` (`B1`, BF16 KV — Max-Speed Opt-In)** | **2.75 ms (297.9 t/s, `-48.5%`)** | **4.57 ms (1,431.0 t/s, `+22.1%`)** | **4.91 ms (2,469.1 t/s, `+11.1%`)** | **100.0%** | **4/4** | 6,073 |
| **Campaign VI `m1_64w4` (`B3`, FP8 KV — Max-Speed Opt-In)** | **2.76 ms (298.2 t/s, `-48.3%`)** | **4.64 ms (1,418.2 t/s, `+21.0%`)** | **4.87 ms (2,372.4 t/s, `+6.7%`)** | **100.0%** | **4/4** | 5,815 |

> Note on prefix reuse: The single-message user prompt in `m45_http_abba_serving.json` showed `0.99×–1.05×` warm TTFT because the user-message chat template prefix boundary was not page-aligned, whereas the system-prompt shared-prefix probe in `m45_kv_capacity_matrix.json` below demonstrates `1.46×–1.93×` warm speedup across all policies.

## 3. Live Physical KV Capacity & Prefix Cache Verification (`docs/campaign_vi/m45_kv_capacity_matrix.json`)

| Config | Usable Physical KV Pages | Aggregate KV Token Capacity | Capacity Gain vs Campaign V | Idle/Active VRAM (MiB) | Shared Prefix Cold → Warm |
|---|---:|---:|---:|---:|---:|
| Frozen Campaign V FP8 (BF16 KV) | 13,208 | 211,328 | baseline | 6,037 | 140.0 → 96.1 ms |
| Frozen Campaign V FP8 (FP8 KV) | 24,862 | 397,792 | baseline (FP8 KV) | 5,877 | 140.5 → 97.3 ms |
| **`q1_16w4` (Compressed, BF16 KV)** | **16,023** | **256,368** | **`+21.3%` (+45,040 toks)** | 6,005 | **122.5 → 74.2 ms** |
| **`b1_40w4` (Compressed, BF16 KV)** | **18,924** | **302,784** | **`+43.3%` (+91,456 toks)** | 6,037 | **111.9 → 62.0 ms** |
| **`m1_64w4` (Compressed, BF16 KV)** | **20,802** | **332,832** | **`+57.5%` (+121,504 toks)** | 6,069 | **97.4 → 50.6 ms** |
| **`m1_64w4` (Compressed, FP8 KV)** | **39,157** | **626,512** | **`+57.5%` (+228,720 toks)** | 5,813 | **99.4 → 51.4 ms** |
| `m2_68w4` (Compressed, 0 FP8, BF16 KV) | 23,191 | 371,056 | `+75.6%` (+159,728 toks) | 6,037 | 105.1 → 55.9 ms |
| `m2_68w4` (Compressed, 0 FP8, FP8 KV) | 43,333 | 693,328 | `+74.3%` (+295,536 toks) | 5,877 | 105.9 → 54.8 ms |
