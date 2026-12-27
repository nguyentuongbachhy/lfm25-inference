# M60.8 — Extended Serving Stability, Resilience & Operational Soak Report

Executed on the frozen final M60 release binary (`target/release/lfm25-inference`, SHA-256 `9e9f690b648c5c998f099d0254cedae8b93ee4d89a43de080e0fa15da9782e89`) against both **Default Campaign V FP8 (`B`)** and **Opt-in Compressed GPTQ `c7_q1_gptq_16_d05` (`Q`)** with `LFM25_ENABLE_CACHE_NAMESPACES=1`. Raw measurements: [m60_extended_soak_raw.json](m60_extended_soak_raw.json).

---

## 1. Operational & API Compatibility Matrix

| Operational Check | Default FP8 (`B`) | `c7_q1_gptq_16_d05` (`Q`) |
|---|---|---|
| Full OpenAI + Ollama suite (`scripts/serving/test_all_endpoints.py`) | **PASS (rc=0)** | **PASS (rc=0)** *(includes `/api/generate` `"Artificial intelligence is"` post-M60.5 BOS fix)* |
| Security headers & `/v1/models` metadata | **PASS** | **PASS** |
| Unsupported OpenAI parameters rejected (`400`) | **PASS** | **PASS** |
| Ollama `/api/generate` options & UTC `created_at` | **PASS** | **PASS** |
| UTF-8 JSON Schema Grammar (`Hà Nội` / `Việt Nam`) | **PASS** | **PASS** |
| Prefix-cache tenant namespace isolation | **PASS** (`beta=0`, `alpha=416`) | **PASS** (`beta=0`, `alpha=416`) |
| Slow-reader stream isolation (unrelated fast request) | **PASS** (`22.68 ms`) | **PASS** (`17.59 ms`) |
| 4× concurrent mid-stream cancellations (`cancel_stream_early`) | **PASS** (`[3, 3, 3, 3]` chunks; `active_slots=0`, `kv_reserved_pages=0`) | **PASS** (`[3, 3, 3, 3]` chunks; `active_slots=0`, `kv_reserved_pages=0`) |
| 48-request overload burst (`make_prompt(1280)`) | **PASS** (`3` OK, `45` clean `503`, `0` other errors, `0.62 s`) | **PASS** (`3` OK, `45` clean `503`, `0` other errors, `0.61 s`) |
| Post-overload recovery request | **PASS** (`active_slots=0`, `kv_reserved_pages=0`) | **PASS** (`active_slots=0`, `kv_reserved_pages=0`) |

---

## 2. Extended 40-Wave (240-Request) Sustained Soak (`3.3×` M58 Duration)

| Metric | Default FP8 (`B`) | `c7_q1_gptq_16_d05` (`Q`) | Assessment |
|---|---:|---:|---|
| Waves × Concurrency | `40 × 6 = 240` requests | `40 × 6 = 240` requests | Sustained load |
| Completed OK / Errors | **`240 / 0`** | **`240 / 0`** | Zero failures |
| Mean Request Latency | `109.57 ms` | **`98.34 ms`** (`-10.2%`) | Faster compressed serving |
| Max Request Latency | `200.63 ms` | **`172.48 ms`** | Bounded tail |
| VRAM Start → End (Delta) | `6,026 → 6,028 MiB` (**`+2 MiB`**) | `5,258 → 5,260 MiB` (**`+2 MiB`**) | Zero VRAM leak; `-768 MiB` serving footprint on `Q` |
| Peak Observed VRAM (incl. overload) | `6,030 MiB` | `5,262 MiB` | Well within 8,151 MiB GDDR7 |
| Host RSS Start → End (Delta) | `715.9 → 725.8 MiB` (`+9.9 MiB`) | `858.9 → 860.5 MiB` (`+1.6 MiB`) | Bounded; zero leak |
| GPU Peak Temperature / Power | `68 °C` / `84.48 W` | `70 °C` / `83.20 W` | Safe laptop thermal envelope |
| GPU Memory Clock Range | `9,001–12,001 MHz` | `9,001–11,001 MHz` | Normal dynamic P-state scaling |
| Final `active_slots` / `kv_reserved_pages` | `0 / 0` | `0 / 0` | Complete slot & KV reclamation |

## 3. Stability Verdict

Both Default Campaign V FP8 and `c7_q1_gptq_16_d05` demonstrated zero errors, zero VRAM/host-RSS leaks, clean cancellation/overload slot & KV reclamation, tenant namespace isolation, and full OpenAI/Ollama endpoint compatibility across the 240-request sustained soak and operational fault-injection suite.
