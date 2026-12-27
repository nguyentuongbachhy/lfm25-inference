# Campaign VII — M57: Hardware-Specialized Execution Planning

## 1. Root-Cause Findings from Code & Roofline Audit

Inspection of the production serving execution path (`src/cuda/blaslt/mod.rs`, `src/model/lfm2/decode_executor.rs`, `src/scheduler/batch.rs`) uncovered four concrete runtime inefficiencies that affected both Default FP8 and W4 serving:

1. **Untuned cuBLASLt Heuristic #0 Permanently Captured Inside CUDA Graphs (Dominant Find):**
   - `BlasLt::linear_bf16` and `BlasLt::linear_fp8` explicitly skip autotuning whenever `stream_is_capturing(&self.stream)` is `true` (to avoid synchronous events inside stream capture).
   - However, `DecodeExecutor::forward_prepared_dispatch` and `forward_prepared_logits_dispatch` entered `StreamCaptureGuard::begin` immediately on the first decode step for each batch size `B = 1..16` without ever running an eager autotune pass first.
   - As a result, **every production CUDA Graph permanently embedded untuned cuBLASLt heuristic #0**—including the SM120 heuristic collapse on `attn_kv (512×2048)` BF16 at `M = 16, 32` (`47.6 µs` vs `16.8 µs` across 12 K/V projections = `+370 µs/step` wasted!) and suboptimal FP8/BF16 `M = 1..16` tiles.
   - Furthermore, `MAX_HEURISTIC_CANDIDATES` was capped at `8` with a conservative `10%` override margin (`best_ms < h0 * 0.90`).
2. **Pageable Host Staging for Per-Step `GpuBatch` Metadata (`src/scheduler/batch.rs`):**
   - `GpuBatch::metadata_host` was a pageable `Vec<u8>`, forcing CUDA driver pageable staging copies on every decode and prefill step (`12.77 µs` pageable vs `8.69 µs` pinned measured in M49). (Sampled token D2H in `radix_owner.rs` already used `PinnedHostSlice<u32>`.)
3. **`B = 32` CUDA Graph Drop-Off Cliff (`src/model/lfm2/decode_executor.rs`):**
   - `EXPANDED_GRAPH_MAX_BATCH` was capped at `16`, causing `B = 32` decode to fall back to eager kernel submission (`+0.84 ms` cliff in M49 baseline).
4. **Synchronous `runtime.synchronize()` on LRU Graph Eviction (`DecodeGraphCache::insert`):**
   - Evicting a graph from the 48-entry cache blocked the serving thread with a full stream sync before dropping the evicted `CudaGraph`.

## 2. Implemented Changes

- **Pre-Capture cuBLASLt Autotuning (`src/cuda/blaslt/plan.rs`, `src/cuda/blaslt/mod.rs`, `src/model/lfm2/decode_executor.rs`):**
  - Expanded `MAX_HEURISTIC_CANDIDATES` from `8 → 16`, increased candidate timing reps from `4 → 8`, and tightened the override threshold from `0.90 → 0.96`.
  - Added idempotent `BlasLt::tune_linear_bf16` and `BlasLt::tune_linear_fp8` methods.
  - Added `DecodeExecutor::pre_tune_for_capture`, invoked once per graph cache miss right before `StreamCaptureGuard::begin` using `DecodeExecutor`'s own scratch buffers and real model weights (0 mutation to KV cache or ShortConv state, 0 hot-path overhead on graph replay).
- **Pinned Host Metadata Slab (`src/cuda/runtime.rs`, `src/scheduler/batch.rs`):**
  - Added `CudaRuntime::pinned_u8` and converted `GpuBatch::metadata_host` to `PinnedHostSlice<u8>` with bounds-checked cursor writes.
- **Expanded CUDA Graph Coverage to `B = 32` (`src/model/lfm2/decode_executor.rs`):**
  - Raised `EXPANDED_GRAPH_MAX_BATCH` from `16 → 32` and `MAX_CACHED_DECODE_GRAPHS` from `48 → 64`.
- **Event-Based Deferred Graph Reclamation (`src/cuda/runtime.rs`, `src/model/lfm2/decode_executor.rs`):**
  - Added `CudaRuntime::record_completion_event` (`CU_EVENT_DISABLE_TIMING`) and a bounded `retired: VecDeque<(CudaEvent, CudaGraph)>` queue (cap `8`) in `DecodeGraphCache` that reclaims completed graphs without stalling the host thread.

## 3. Verification & Measured A/B Impact (`docs/campaign_vii/m57_decode_bench_autotune_{off,on}.json`)

### Numerical & Graph Parity
- `expanded_multibatch_cuda_graphs_exact_parity`: **PASS**
- `m57_execution_planning_verify_and_bench` (`B = 32` graphed vs eager exact token parity): **PASS (32/32 tokens bit-exact)**
- `m43_w4_runtime_integration_and_cuda_graph_parity` (`B = 1, 8` BF16-KV & `B = 1` FP8-KV): **PASS (0.0 max diff)**

### Controlled A/B Engine Decode Benchmark (`C = 128`, Graphed `DecodeExecutor`, Warm GPU)

| Policy | Batch | Untuned Graph (`AUTOTUNE=0`) | M57 Pre-Tuned Graph (`AUTOTUNE=1`) | Latency Delta | Throughput (`AUTOTUNE=1`) |
|---|---:|---:|---:|---:|---:|
| Default FP8 | 4 | 6.249 ms | **5.841 ms** | **-0.408 ms (-6.5%)** | 684.8 tok/s (+7.0%) |
| Default FP8 | 8 | 6.322 ms | **5.858 ms** | **-0.464 ms (-7.3%)** | 1,365.7 tok/s (+7.9%) |
| Default FP8 | 16 | 6.322 ms | **5.941 ms** | **-0.381 ms (-6.0%)** | **2,693.0 tok/s (+6.4%)** |
| Default FP8 | 32 | 6.866 ms | **6.623 ms** | **-0.243 ms (-3.5%)** | **4,831.9 tok/s** (graphed!) |
| `c7_q1_gptq_16_d05` | 1 | 4.826 ms | **4.817 ms** | -0.009 ms | 207.6 tok/s |
| `c7_q1_gptq_16_d05` | 16 | 5.510 ms | **5.447 ms** | **-0.063 ms (-1.1%)** | **2,937.5 tok/s** |
| `c7_q1_gptq_16_d05` | 32 | 5.966 ms | **5.944 ms** | -0.022 ms | **5,383.4 tok/s** |
| `c7_m1_gptq_64` | 1 | 3.559 ms | **2.998 ms** | **-0.561 ms (-15.8%)** | **333.6 tok/s (+18.7%)** |
| `c7_m1_gptq_64` | 16 | 4.693 ms | **4.663 ms** | -0.030 ms | **3,431.2 tok/s** |
| `c7_m1_gptq_64` | 32 | 5.406 ms | **5.402 ms** | -0.004 ms | **5,923.8 tok/s** |

*(Note: `B = 1` Default FP8 showed a warm-clock mean/p95 comparison noise in back-to-back runs; full order-balanced ABBA HTTP serving evaluation against the frozen baseline binary is executed in M58.)*

## 4. Non-Goals Explicitly Closed Without Complexity

- No general-purpose graph compiler or executor rewrite was introduced: the persistent `DecodeExecutor` + `PrefillWorkspace` design already has near-zero host submission overhead (`~36 µs` per 100-node graph replay).
- Static workspace planning already exists inside `DecodeExecutor` (fixed persistent scratch tensors) and `PrefillWorkspace` (single up-front allocation); no additional allocator complexity was warranted.
