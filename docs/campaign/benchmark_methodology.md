# Benchmark Methodology & Verification Protocol

## 1. Authoritative Token Accounting & Metric Definitions

Prior serving benchmarks (`scripts/serving/bench_concurrency.py` at commit `2b6324e`) counted non-empty SSE `delta.content` chunks as generated tokens. This conflates transport chunks (which vary with multi-byte UTF-8 holdback, stop-string holdback, and EOS suppression) with actual model decode steps.

All serving benchmarks now consume authoritative engine counters returned in the terminal SSE/JSON `usage` object:
- `usage.prompt_tokens`: exact tokenized prompt length.
- `usage.prompt_tokens_details.cached_tokens`: exact radix-cached prefix tokens skipped during prefill.
- `usage.generated_tokens`: exact model-generated token count (including EOS/stop tokens).
- `usage.completion_tokens`: delivered non-EOS completion tokens.
- `sse_chunks`: recorded separately for transport observability only; never reported as tokens/sec.

### Separate Performance & Serving Metric Definitions (M30.2)
- **Offered load**: Total request rate (req/s) or burst size submitted by clients, including requests subsequently rejected by admission control.
- **Acceptance rate**: Fraction of offered requests admitted by the GPU owner (`admitted / offered`; complement of rejection rate).
- **Throughput (Engine-level vs. HTTP-level)**:
  - *Engine-level batched decode throughput*: `batch_size / step_mean_s` measured directly around `forward_decode_batch` without HTTP transport, tokenization, SSE serialization, or scheduler admission overhead.
  - *HTTP serving throughput*: `sum(usage.generated_tokens) / wall_s` measured end-to-end across HTTP clients including tokenization, prefill/TTFT, scheduling, and SSE streaming. Engine-level and HTTP-level numbers are never mixed in the same comparison.
- **SLO attainment**: Fraction of admitted/completed requests satisfying all configured latency targets (`TTFT <= 400 ms` and `TPOT <= 50 ms` under the default interactive profile).
- **Goodput**: Rate or count of requests that both complete successfully (`200 OK`) **and** satisfy every latency SLO (`slo_compliant_completions / wall_s`). Throughput increases achieved by weakening SLOs or admitting requests that violate TTFT/TPOT are not counted as goodput gains.

## 2. Cache & Graph Isolation

To eliminate cross-configuration benchmark contamination:
- **Cold-cache sweeps (`--cache-mode cold`)**: prepend a random 64-bit hex nonce at byte 0 of the system prompt (well inside page 0, tokens `0..15`), ensuring `mean_cached_token_ratio == 0.0%` across every concurrency level (`C = 1..16`). (An earlier M8 format `[bench-cold-id=...]` shared 16 leading tokens across concurrent `C=8` requests and leaked 11.4% page-0 hits; fixed in M10.)
- **Warm-cache sweeps (`--cache-mode warm`)**: prime the shared system context once outside the timed window and observe `mean_cached_token_ratio > 0.90` (typically `97–98%`).
- **Cache-disabled sweeps**: start the server with `LFM25_DISABLE_PREFIX_CACHE=1` to measure uncached baseline overhead cleanly.
- **Warmup separation**: first-use CUDA Graph capture and cuBLASLt plan warmup execute in an unmeasured warmup wave before steady-state measurement begins.

## 3. Statistical & Provenance Discipline

- **ABBA order-balanced comparisons**: optimization acceptance tests run order-balanced `A -> B -> B -> A` trials to cancel thermal throttling and clock drift on the laptop GPU. Canonical standalone tables are always reported separately from paired ABBA deltas.
- **Uncertainty**: multi-wave canonical runs report mean, median, and 95% confidence interval half-widths (using conservative $t$-multipliers for small $n$: `2.262` for $n < 10$, `2.093` for $n < 20$, `1.96` for $n \ge 20$). Tail percentiles (`p95`) are reported only when sample size $n \ge 20$.
- **Provenance**: every canonical JSON artifact (`final_benchmark_cold.json`, `final_benchmark_warm.json`, `final_prefix_caching.json`) records `git_commit`, `git_dirty`, `binary_sha256`, `model_config_sha256`, `gpu_info` (GPU name, compute capability, driver, temperature, clock, VRAM), `cuda_version`, `seed`, and `timestamp_utc`. Release binary SHA-256 and unit-test/sanitizer binary SHA-256 are tracked separately.
- **Cold-L2 Roofline & Layer Separation (M18–M20, Reconciled in M24.2)**:
  - **Unit discipline**: Logical payload sizes are reported explicitly in both binary (`MiB` / `GiB/s`, powers of $2^{10}$) and SI decimal (`MB` / `GB/s`, powers of $10^3$; advertised peak `384.0 GB/s` is SI decimal: $128\text{ bit}/8 \times 12.001\text{ GHz} \times 2$).
  - **Measured size-dependent DRAM roofline (`m24_bw_diag`, clean `128 MiB` read-only L2 flush on RTX 5060 Laptop GPU, 32 MiB L2)**: `16 MiB` (`315.5 GB/s` / `293.8 GiB/s`), `32 MiB` (`329.6 GB/s` / `307.0 GiB/s`), `64 MiB` (`339.0 GB/s` / `315.8 GiB/s`), `128 MiB` (`343.2 GB/s` / `319.6 GiB/s`), `256 MiB` (`280.3 GB/s` / `261.0 GiB/s`), `512 MiB` (`310.7 GB/s` / `289.4 GiB/s`). By contrast, a `48 MiB` *write* flush leaves dirty L2 lines that penalize `16–128 MiB` payloads by ~5–6%.
  - **Logical effective bandwidth vs. physical DRAM hardware counters (M30.2)**: Because WSL2 blocks CUPTI hardware counters, no physical DRAM transaction counters were collected. Logical effective bandwidth (`logical_kv_bytes / kernel_time`, where BF16 KV = `2,048 B/tok/layer` and FP8 E4M3 KV = `1,088 B/tok/layer` including `64 B` FP32 scales) is strictly an **inferred payload metric** — it is **neither** a guaranteed lower bound (L2 cache hits/reuse can make logical effective bandwidth *exceed* physical DRAM traffic) **nor** a guaranteed upper bound (page-table indirection, Split-K partial workspace writes/reads, and dirty L2 writebacks add extra physical memory traffic beyond logical payload bytes). Hardware-counter DRAM utilization remains unmeasured under WSL2.
  - **Layer separation**: Isolated kernel speedups, single-sequence model-level `--profile-decode detailed` speedups, engine-level batched decode speedups, and end-to-end HTTP serving speedups are always reported in separate tables, and cross-run ratios are never mixed across separate benchmark invocations.
  - **VRAM-resident hardware profiling (M25)**: `benchmark_continuous_decode` caps `BatchModelCache` allocation to `free_vram - 512 MiB` before allocating KV pages so oversized points are cleanly skipped rather than silently spilling into unified host memory over PCIe (~60 GB/s).

## 4. Reproducible Verification & Benchmark Commands

```bash
# 1. Pure-CPU verification (no NVCC, CUDA, GPU, or checkpoint required)
cargo fmt --all -- --check
python3 scripts/check_architecture_boundaries.py
cargo clippy --locked --no-default-features --lib --tests -- -D warnings
cargo test --locked --no-default-features --lib

# 2. Full CUDA build, GPU test suite, and Compute Sanitizer
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo build --locked --release
cargo test --locked --release -- --test-threads=1

# 3. Live resilience, API contracts, UTF-8 structured output, namespace isolation, and mixed soak
LFM25_ENABLE_CACHE_NAMESPACES=1 ./target/release/lfm25-inference \
  --model models/LFM2.5-1.2B-Instruct \
  --hardware-profile docs/serving/m19-gqa4-hardware-ps16.cost-model.json \
  --serve 127.0.0.1:8088
python3 scripts/serving/test_all_endpoints.py http://127.0.0.1:8088
python3 scripts/serving/test_resilience_soak.py http://127.0.0.1:8088 --check-namespaces --soak-waves 10

# 4. Authoritative cold & warm serving concurrency and prefix-caching benchmarks
python3 scripts/serving/bench_prefix_caching.py http://127.0.0.1:8088 \
  --binary target/release/lfm25-inference --output docs/campaign/final_prefix_caching.json
python3 scripts/serving/bench_concurrency.py http://127.0.0.1:8088 \
  --concurrency 1,2,4,8,16 --max-tokens 64 --repeats 5 --cache-mode cold \
  --binary target/release/lfm25-inference --output docs/campaign/final_benchmark_cold.json
python3 scripts/serving/bench_concurrency.py http://127.0.0.1:8088 \
  --concurrency 1,2,4,8,16 --max-tokens 64 --repeats 5 --cache-mode warm \
  --binary target/release/lfm25-inference --output docs/campaign/final_benchmark_warm.json
```
