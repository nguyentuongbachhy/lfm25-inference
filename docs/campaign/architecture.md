# LFM2.5 Inference Runtime — Architectural Boundaries & Ownership Model

## 1. Design Identity

`lfm25-inference` is a hardware-specialized, from-scratch Rust and CUDA inference engine targeting hybrid language models (`LFM2.5-1.2B-Instruct`, combining gated short convolutions and grouped-query full attention) on consumer NVIDIA GPUs (validated on RTX 5060 Laptop GPU, SM120, CUDA 12.8).

Production runtime execution avoids external ML frameworks (no PyTorch, Candle, Burn, GGML/GGUF, or ONNX) while using mature commodity libraries for HTTP transport (`hyper` 1.x / `hyper-util`), serialization (`serde` / `serde_json`), tokenization (`tokenizers`), and cryptographic provenance (`sha2`).

## 2. Verified Production Module Dependency DAG

The crate exposes a library root (`src/lib.rs`) paired with a thin CLI entrypoint (`src/main.rs`). Production dependencies are **mechanically verified to be acyclic** on every CI run via `scripts/check_architecture_boundaries.py` (wired into `.github/workflows/ci-cpu.yml`):

```text
Pure-CPU Leaf Foundations (zero internal dependencies, zero cudarc):
  config, precision, tensor (CPU shape/metadata), tokenizer

GPU Backend & Storage:
  cuda        -> [tensor]
  weights     -> [cuda, tensor]
  cache       -> [cuda, tensor]         (allocator/radix/block_table/page_size are pure-CPU)
  scheduler   -> [cuda, tensor]         (request/slots/cost_model/planner are pure-CPU)

Operators & Generation:
  ops         -> [cache, cuda, precision, tensor]
  generation  -> [cuda, ops, tensor, tokenizer]   (grammar is pure-CPU)

Model & Runtime Orchestration:
  model       -> [cache, config, cuda, ops, precision, scheduler, tensor, weights]
  engine      -> [cache, config, cuda, generation, model, ops, precision, scheduler, tensor, tokenizer]
  server      -> [cache, engine, generation, scheduler, tokenizer]
  benchmark   -> [cache, engine, generation, scheduler]
```

### Key Architectural Invariants (Mechanically Checked)

1. **Zero `include!()` coupling**: All textual `include!()` splices have been eliminated and replaced with encapsulated Rust submodules (`src/model/lfm2/{mod,prefix_cache,decode_executor}.rs` and `src/engine/serving/{mod,radix_owner}.rs`).
2. **Acyclic production DAG**: The prior `ops -> model` cycle (`src/ops/linear.rs` importing `ScalarScale`) was removed by referencing `crate::precision::ScalarScale`. `scripts/check_architecture_boundaries.py` enforces zero cycles and zero upward imports from lower layers into `engine`, `server`, or `benchmark`.
3. **Pure-CPU verification (`--no-default-features --lib`)**: Core state-management, configuration, precision-policy validation, radix prefix index, KV allocator, scheduler, tokenizer, and JSON grammar/schema modules compile and pass 47 tests with zero CUDA/NVCC/GPU dependencies.
4. **Single GPU-owner thread**: All CUDA context, stream, cuBLASLt, CUDA Graph, KV physical allocation, persistent `SamplingWorkspace`, and radix cache mutations occur exclusively on the single GPU-owner thread (`src/engine/serving/radix_owner.rs`). `JsonGrammarVocab` initialization runs off the GPU-owner thread on a dedicated background worker (`~12–14 ms`).
5. **No HTTP/protocol leakage into model or operator execution**: `src/model/` and `src/ops/` operate exclusively on token IDs, `BatchedSamplingParams`, logit bitmasks, and GPU tensors.

## 3. Resource Ownership Matrix

| Resource | Single Owner | Lifecycle / Reclamation |
|---|---|---|
| CUDA Context, Stream, cuBLASLt, Buffer Pools | `CudaRuntime` (GPU-owner thread, monotonic `id`) | Created on `Engine::load`; dropped on owner exit |
| Model Weights (BF16 + optional selective FP8) | `Lfm2Model` (monotonic `id`, `fp8_generation`, `model_sha256`) | Loaded from safetensors with concurrent full-file SHA-256; FP8 quantized once after v2 provenance check |
| Physical KV Pages & Reference Counts | `KvPageAllocator` inside `BatchModelCache` (monotonic `id`) | Reserved on admission, consumed on growth, pinned/unpinned atomically by radix cache, freed on `ref == 0` |
| Request Slots & Sequence Buffers | `RequestSlots` (GPU-owner loop) | Transactional `SlotAdmissionGuard` (`Free -> Reserved -> QueuedPrefill -> Decoding -> Released -> Free`) |
| Prefix Index, Namespace Roots & LRU Metadata | `PageRadixCache` (GPU-owner loop) | Per-namespace disjoint roots (`DEFAULT_CACHE_NAMESPACE = 0`); global leaf-LRU eviction & empty-root pruning |
| Recurrent Convolution Checkpoints | `ConvCheckpointPool` (GPU-owner loop) | Acquired/released with double-release guard; reclaimed alongside evicted radix leaves |
| Persistent Decode Scratch & CUDA Graphs | `DecodeExecutor` (GPU-owner loop) | Fixed-address workspaces; bounded 48-entry LRU graph cache keyed by `(runtime_id, model_id, cache_id, fp8_generation, batch, bucket, fp8, kv_fp8, logits_only)` across `MokOneKernel`, `Unsplit`, `Split4`, `Split8`, `Split16`, and `Split32` (up to `32,768` context) with RAII `StreamCaptureGuard` |
| Persistent Sampling & Logit-Mask Scratch | `SamplingWorkspace` (GPU-owner loop) | Pre-allocated GPU buffers accounted in `GpuMemoryBudget`; zero per-step alloc/free on hot decode path |
| Per-Request Sampling RNG & Grammar PDA | `ResponseState` (GPU-owner loop) | Seeded on admission; advanced only on emitting rows; cleared on finish/abort |
| HTTP Connections, Rate Limit, Tokenization Permits | `ServerState` (Tokio frontend) | Bounded semaphores (`256` connections, `16` tokenizers), bounded timeouts, true graceful drain (`10s` budget) on `SIGINT`/`SIGTERM` or GPU-owner exit |
