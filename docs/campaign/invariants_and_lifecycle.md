# Runtime Correctness, Lifecycle, and Memory Invariants

## 1. Request Slot State Machine (`src/scheduler/request.rs`, `src/scheduler/slots.rs`)

Every request slot follows an explicit transactional lifecycle:

```text
Free --[acquire]--> Reserved --[initialize]--> QueuedPrefill --[push_token]--> Decoding
  ^                    |                             |                             |
  |                    +-------------+---------------+-----------------------------+
  |                                  v
  +<-----------[clear]----------- Released
```

### Enforced Invariants (`RequestSlots::verify_invariants`)

- `free.len() + active_slots == capacity`
- Every entry in `free` is in bounds, unique (no duplicates), has `phase == RequestPhase::Free`, and has empty token storage.
- Every slot not in `free` has `phase != RequestPhase::Free`.
- `SlotAdmissionGuard` guarantees RAII rollback (`Reserved | QueuedPrefill -> Released -> Free`) on any admission failure or early return.
- Duplicate `release()` is rejected with an error.
- `advance_prefill()` and `reduce_reservation()` use checked arithmetic (no silent saturating underflow).

## 2. Exact Non-Double-Counting KV Page Accounting (`src/cache/allocator.rs`)

### Invariants (`KvPageAllocator::verify_invariants`)

- `free_pages` contains every physical page with `page_refs[p] == 0` and `!cache_pinned[p]`, with zero duplicates.
- `cached_pages == count(cache_pinned[p] == true)`, and every pinned page has `page_refs[p] >= 1`.
- `reserved_pages` tracks the sum of **remaining future private pages** that active requests may still allocate before reaching `maximum_tokens`.
- **Collective-growth safety invariant**: `reserved_pages <= free_pages.len()` holds at every step.
  - Growing a sequence by `k` pages atomically pops `k` pages from `free_pages` and subtracts `k` from both the slot's remaining reservation and global `reserved_pages` (leaving `free_pages.len() - reserved_pages` invariant).
  - Pinning already-allocated pages into the radix cache does not double-charge `reserved_pages`.
- `pin_cached_pages`, `unpin_cached_pages`, and `retain_pages` validate all pages (bounds, refcount overflow, duplicate pins) **before** mutating any state.
- A cached page is evictable iff `cache_pinned[p] && page_refs[p] == 1` (owned solely by the cache; zero active request references).

## 3. Hybrid Prefix Cache & Transactional Publication (`src/cache/radix.rs`, `src/model/lfm2/prefix_cache.rs`)

- **Leaf-based LRU eviction**: Only leaf nodes (`children.is_empty()`) whose physical page has zero active request references (and is not protected by an in-progress admission) may be evicted. Internal nodes required by descendants are never evicted.
- **Orphan pruning**: When evicting a leaf causes its parent to become a checkpoint-less evictable leaf, the parent is pruned immediately so stranded KV pages cannot accumulate.
- **Node slab reuse**: Evicted node indices are recycled into `free_nodes` so high-churn workloads have bounded host memory.
- **Transactional publication order**:
  1. Plan required pages (`plan_publish`) and validate block-table allocations.
  2. Evict LRU unreferenced leaves if page budget or checkpoint pool is full.
  3. Acquire convolution checkpoint slot.
  4. **Pin newly cached KV pages in `KvPageAllocator` BEFORE mutating `PageRadixCache`.**
  5. Capture GPU convolution states; on error, unpin pages and release checkpoint slot.
  6. Insert checkpoint into `PageRadixCache`; on error, unpin pages and release checkpoint slot.

## 4. Explicit GPU Memory Budget (`src/engine/serving/mod.rs`)

`Engine::continuous_config` accounts for all post-model-load allocations before sizing the KV arena:
- Resident BF16 + selective FP8 weights (already allocated before `memory_info()`)
- cuBLASLt workspace (already allocated)
- Active recurrent convolution states (`conv_layers * max_slots * hidden * (conv_l_cache - 1) * sizeof(bf16)`)
- Convolution checkpoint pool (`conv_layers * checkpoint_capacity * hidden * (conv_l_cache - 1) * sizeof(bf16)`)
- Persistent `DecodeExecutor` workspaces (`hidden`, `normalized`, `query/key/value`, `wide`, `activated`, `logits`, `fp8_input`, `splitk_partials`, `sampled`)
- `GpuBatch` metadata & block tables
- BF16/FP8 temporary tensor pool budget (160 MiB)
- CUDA Graph headroom (64 MiB)
- Safety headroom (`max(10% total VRAM, 512 MiB)`)

If remaining VRAM cannot cover minimum serving warmup pages, startup fails fast with a full breakdown instead of silently clamping to 1 page and failing mid-initialization.

## 5. Admission Isolation, Streaming Ack, Backpressure, and Cancellation

- All malformed request inputs (empty prompt, zero `max_new_tokens`, out-of-range token IDs, length overflow, sequence capacity violation, invalid sampling params, unsupported JSON Schema keywords) return `400 Bad Request` without terminating the GPU owner.
- Streaming requests await an explicit `admitted` acknowledgement from the GPU owner **before** sending HTTP `200 OK`.
- Per-request token streaming uses bounded channels (`128` tokens, `64` HTTP frames). On `TrySendError::Full` or `Closed`, the GPU owner aborts the slow/disconnected request without blocking unrelated sequences.
- Disconnected non-streaming and streaming clients are reaped at the top of every scheduling loop iteration (`reap_disconnected_requests`).
- Every admission outcome and rejection reason (`queue_full`, `bad_request`, `context_limit`, `tpot_slo`, `ttft_slo`, `slots_exhausted`, `kv_exhausted`, `expired_deadline`, `prefix_attach`, plus live KV occupancy and 4-regime EWMA calibration scales/MAE) is tracked via lock-free atomics (`AdmissionDiagnostics`) and exposed at authenticated `GET /metrics` and on shutdown.

## 6. FP8 KV Scaling & Authenticated Tenant Configuration Invariants (M24.3, M28.1)

- **FP8 E4M3 KV scale finiteness & positivity (`kernels/kv_cache.cu`, `kernels/qk_postprocess.cu`)**: Per-(token, KV-head) warp `amax` reduces only finite lanes (`isfinite(x) ? fabsf(x) : 0.0f`) and clamps tiny positive/subnormal values via `kMinFiniteAmax = 1e-12f`. All-zero heads store `scale = 1.0f` (`inv = 0.0f`), preserving exact zero. Finite scales are strictly positive and normal (`scale >= 1e-12f / 448.0f`), `inv_scale` never overflows to `+Inf`, `±Inf` saturates cleanly via `__NV_SATFINITE` without poisoning sibling finite lanes (`0 * Inf = NaN`), and `NaN` remains observable as E4M3 `0x7f` without corrupting scales.
- **Fail-closed authentication & cache-namespace trust boundary (`src/server/mod.rs`)**:
  - `LFM25_TENANT_KEYS` fails startup on empty strings, missing `:` separators, empty tenant IDs or secrets, duplicate tenant IDs, namespace hash collisions, or duplicate secrets across tenants.
  - Ambiguous auth combinations (`LFM25_API_KEY` + `LFM25_TENANT_KEYS`, or `LFM25_TENANT_KEYS` + `LFM25_ENABLE_CACHE_NAMESPACES=1`) fail closed at startup.
  - Scope boundary: authenticated tenant keys enforce **prefix-cache confidentiality isolation** (disjoint radix roots, KV pages, and checkpoints per tenant), NOT hard multi-tenant compute QoS or timing side-channel isolation across shared GPU batches and global rate limits.
