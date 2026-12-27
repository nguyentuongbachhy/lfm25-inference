# lfm25-inference

A from-scratch Rust + CUDA inference runtime and OpenAI-compatible serving engine for `LFM2.5-1.2B-Instruct`.

The project focuses on explicit GPU memory management, custom CUDA kernels,
cuBLASLt GEMMs, paged KV caching, fused activations, low-latency decode, continuous GPU
batching, and an OpenAI-compatible HTTP API server without PyTorch, Candle, GGUF/GGML, ONNX, or Burn.

Key runtime features:
- **OpenAI & Ollama Compatible Serving (Documented Subset)**: Hyper 1.x HTTP/1.1 server implementing OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models` and Ollama `/api/tags`, `/api/version`, `/api/show`, `/api/chat`, `/api/generate` (including `options` and real UTC timestamps) with SSE/NDJSON streaming, pre-`200 OK` GPU admission confirmation, bounded backpressure, slow-reader write timeouts, cancellation propagation, and `SIGINT`/`SIGTERM` graceful in-flight drain (see [`docs/campaign/capability_matrix.md`](docs/campaign/capability_matrix.md) for exact supported/rejected parameters).
- **Continuous GPU Batching**: Authoritatively token-accounted continuous batching scaling up to **1,129.1 ± 25.3 gen tok/s (cold)** / **1,207.7 ± 11.5 gen tok/s (warm)** at $C=8$ and **2,095.4 ± 83.2 gen tok/s (cold)** / **2,442.7 ± 10.6 gen tok/s (warm)** at $C=16$ (`max_tokens=64`, RTX 5060 Laptop GPU, binary `81744e4f`; [`docs/campaign/final_benchmark_cold.json`](docs/campaign/final_benchmark_cold.json), [`docs/campaign/final_benchmark_warm.json`](docs/campaign/final_benchmark_warm.json)).
- **Bounded Multi-Turn Radix Prefix Caching**: Reference-aware leaf-LRU KV & recurrent-convolution checkpoint cache with transactional pin-before-insert publication, fail-closed authenticated per-tenant bearer cache isolation (`LFM25_TENANT_KEYS=tenantA:secretA,...`, ignoring caller-supplied headers; cache confidentiality boundary only, not hard QoS/timing isolation), optional trusted-proxy header isolation (`LFM25_ENABLE_CACHE_NAMESPACES=1` + `X-Cache-Namespace`), authenticated admission diagnostics (`GET /metrics`), and `LFM25_DISABLE_PREFIX_CACHE=1` toggle ([`docs/campaign/final_prefix_caching.json`](docs/campaign/final_prefix_caching.json)).
- **Bounded Multi-Batch & Logits-Only CUDA Graphs**: Default-enabled 48-entry LRU graph cache keyed by monotonic `(runtime_id, model_id, cache_id, fp8_generation, kv_fp8)` covering $B \le 16$ across `MokOneKernel`, `Unsplit`, `Split4`, `Split8`, `Split16`, and `Split32` buckets (up to `32,768` context) for both greedy and stochastic/structured-JSON (`logits_only`) paths with 100% bit-identical parity (`LFM25_EXPANDED_CUDA_GRAPHS=0` to disable).
- **GPU-Native Batched Sampling**: Persistent `SamplingWorkspace` (zero per-step allocs) executing device-resident temperature, exact 64-bit radix top-k, 32-bit top-p nucleus, deduplicated repetition penalty, and deterministic seeded RNG with zero CPU logit downloads; differentially verified against CPU softmax reference.
- **Structured Outputs (Levels 1–3)**: Level 1 strict JSON Schema keyword allowlist (`400` on unsupported keywords like `$ref`, `pattern`, `multipleOf`, `format`); Level 2 strict post-generation JSON Schema validation + truncation rejection (`422`); Level 3 GPU logit-masked RFC-8259 JSON PDA with typed `JsonRootKind` and full RFC-3629 multi-byte UTF-8 support (e.g. Vietnamese/CJK/emoji split across BPE tokens) initialized off the GPU-owner thread (`~13 ms`).
- **Tensor Core FlashAttention**: Contiguous & segmented/ragged prefill FlashAttention with zero padding waste.
- **Selective FP8 E4M3 Decode (v2 Provenance-Gated, Production Default)**: Checkpoint- and GPU-validated (+0.226% NLL delta) selective FP8 decode policy (`schema_version: 2`, verifying full-file `model_sha256`, `config_sha256`, `tokenizer_sha256`, and GPU compute capability before auto-loading, falling back safely to BF16 on mismatch; serves decode batches $B \le 64$).
- **SM120-Native W4A16 Kernels & Offline GPU GPTQ (Campaign VII, Experimental Opt-In)**: 3-stage `cp.async` + `ldmatrix` + `mma.sync.m16n8k16` fused W4A16 linear kernels with zero global BF16 dequantization scratch on supported SM120 fused paths ($M \le 1024$, $K \bmod 64 = 0$; budgeted 64 MiB fallback retained for $M > 1024$ or non-SM120), hardware-calibrated W4 scheduler cost modeling, and a zero-Python native Rust+CUDA sequential GPU GPTQ calibrator (`--calibrate-w4`) with provenance-verified `.w4bin` artifacts (`--w4-policy` + `--w4-weights`). All W4/GPTQ policies remain strictly opt-in under conservative runtime governance.
- **Hardened Security Defaults**: Loopback-only default with post-bind resolved-IP verification; non-loopback bindings fail closed unless `LFM25_API_KEY` or `LFM25_TENANT_KEYS` is configured (constant-time Bearer auth), strict configurable CORS allowlist (`LFM25_CORS_ORIGINS`, no wildcard `*`), security headers, connection/tokenization/body/header/timeout bounds, and a `1000 RPS` default global token-bucket rate limiter (`LFM25_RATE_LIMIT_RPS`, exempting `/health`).

The current validated target is an NVIDIA GeForce RTX 5060 Laptop GPU
(Blackwell GeForce SM120) with CUDA 12.8.x. BF16 remains the golden reference
and fallback path. A checkpoint- and GPU-specific selective E4M3 policy is
available for decode.

For full engineering verification, invariants, capability boundaries, and canonical benchmarks, see
[`docs/campaign/campaign_report.md`](docs/campaign/campaign_report.md) and [`docs/campaign/capability_matrix.md`](docs/campaign/capability_matrix.md).

## Requirements

Recommended environment for reproducing the validated runtime:

- Linux or WSL2
- NVIDIA GPU with CUDA support
- CUDA Toolkit 12.8.x for the validated SM120 build
- Rust toolchain
- `LFM2.5-1.2B-Instruct` checkpoint files

Verify the GPU and CUDA compiler first:

```bash
nvidia-smi
nvcc --version
```

The measured build uses:

```text
GPU architecture: compute_120
CUDA compiler:    12.8.x
```

## Repository Setup

Clone the repository:

```bash
git clone https://github.com/nguyentuongbachhy/lfm25-inference.git
cd lfm25-inference
```

Place the model under:

```text
models/LFM2.5-1.2B-Instruct/
```

The runtime expects the Hugging Face model/tokenizer/config files in that
directory, including the model safetensors checkpoint.

## Build

For the validated RTX 5060 Laptop / SM120 target:

```bash
LLM_CUDA_ARCH=compute_120 cargo build --release
```

Check the project:

```bash
LLM_CUDA_ARCH=compute_120 cargo check --all-features
```

Run the CPU-only correctness suite (no CUDA, NVCC, or model weights required):

```bash
cargo test --locked --no-default-features --lib
```

Run the full GPU correctness suite:

```bash
LLM_CUDA_ARCH=compute_120 cargo test --locked --release -- --test-threads=1
```

GPU tests and benchmarks require direct CUDA device access.

## Run Inference

### BF16 reference path

BF16 is the default path and should be used as the correctness reference:

```bash
LLM_CUDA_ARCH=compute_120 cargo run --release -- \
  --model models/LFM2.5-1.2B-Instruct \
  --prompt "Who are you?" \
  --max-new-tokens 64 \
  --page-size 16 \
  --temperature 0.0
```

### Selective E4M3 decode

The validated policy keeps prefill, KV cache, attention math, normalization,
RoPE, residual operations, embeddings, and sampling outside the selective FP8
GEMM path.

Enable the frozen decode policy explicitly at startup:

```bash
LLM_CUDA_ARCH=compute_120 cargo run --release -- \
  --model models/LFM2.5-1.2B-Instruct \
  --fp8-policy docs/benchmarks/fp8/selected-policy.json \
  --prompt "Who are you?" \
  --max-new-tokens 128 \
  --page-size 16 \
  --temperature 0.0
```

The promoted policy is specific to the measured checkpoint and GPU. Re-run
calibration, held-out validation, and performance benchmarks before treating it
as validated on a different checkpoint or GPU.

### Sampling

Example stochastic generation:

```bash
LLM_CUDA_ARCH=compute_120 cargo run --release -- \
  --model models/LFM2.5-1.2B-Instruct \
  --prompt "Write one sentence about CUDA." \
  --max-new-tokens 64 \
  --temperature 0.1 \
  --top-k 50 \
  --repetition-penalty 1.05 \
  --seed 42
```

## Serving

The runtime includes an OpenAI-compatible and vLLM-aligned HTTP API server powered by high-performance continuous GPU batching, paged KV caching, and fused kernels.

### Endpoints Overview

| Method | Endpoint | Protocol | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/v1/chat/completions` | OpenAI | Chat completions with ChatML formatting, SSE streaming, and structured outputs |
| `POST` | `/v1/completions` | OpenAI | Classic text completion API (OpenAI compatible) |
| `GET` | `/v1/models` | OpenAI | List available models (`object: "list"`, `max_model_len: 32768`) |
| `GET` | `/v1/models/{model}` | OpenAI | Retrieve specific model metadata |
| `POST` | `/api/chat` | Ollama | Native Ollama chat endpoint with NDJSON streaming (`stream: true` default) |
| `POST` | `/api/generate` | Ollama | Native Ollama text completion endpoint with NDJSON streaming |
| `GET` | `/api/tags` | Ollama | List models for OpenWebUI / Ollama CLI discovery |
| `POST` | `/api/show` | Ollama | Show model architecture, context length, template, and parameters |
| `GET` | `/api/version` | Ollama | Ollama version compatibility probe (`{"version": "0.1.0"}`) |
| `GET` | `/health` | Generic | Server health check (`{"status": "ok"}`) |
| `GET` | `/metrics`, `/v1/metrics` | Generic | Structured JSON admission rejection counters, KV/cache gauges, and 4-regime EWMA telemetry (requires Bearer auth when configured) |
| `GET` | `/version` | Generic | Runtime version information |
| `OPTIONS`| `*` | CORS | CORS preflight restricted to configured `LFM25_CORS_ORIGINS` allowlist (no wildcard `*`) |

### Security & Serving Configuration

- **Non-loopback binding & TLS requirement:** Binding outside loopback (e.g. `0.0.0.0:8088`) fails at startup unless `LFM25_API_KEY` or `LFM25_TENANT_KEYS` is set; all non-health routes (including `/metrics` and `/v1/metrics`) then require `Authorization: Bearer <token>` (constant-time verified, zero secret logging). Note that under `LFM25_TENANT_KEYS`, any authenticated tenant token can read global engine gauges on `/metrics`; restrict `/metrics` at the reverse proxy if tenant-level telemetry isolation is desired. Because the server speaks plaintext HTTP/1.1 only, **non-loopback deployments MUST terminate TLS at an external reverse proxy or ingress** so bearer credentials never traverse untrusted networks in cleartext.
- **CORS:** Omitted by default; set comma-separated allowed origins via `LFM25_CORS_ORIGINS=https://app.example.com`.
- **Rate limiting:** Global token bucket enabled by default at `1000 RPS` (configurable via `LFM25_RATE_LIMIT_RPS`; shared across tenants; health endpoints `/health`, `/v1/health` are exempt).
- **Prefix cache controls & isolation scope:** Enabled by default in single-tenant namespace `0`; for fail-closed authenticated per-tenant prefix-cache confidentiality set `LFM25_TENANT_KEYS=tenantA:secretA,tenantB:secretB` (rejects empty/malformed/duplicate entries and ambiguous combinations with `LFM25_API_KEY` or `LFM25_ENABLE_CACHE_NAMESPACES=1`; derives `cache_namespace` strictly from authenticated bearer identities and ignores caller-supplied `X-Cache-Namespace` headers). Note: authenticated tenant keys enforce **prefix-cache confidentiality isolation** (disjoint radix roots, KV pages, and checkpoints), not complete multi-tenant security, hard compute QoS/fairness, or timing-side-channel isolation across shared GPU batches. For mutually trusted clients/proxies only, `LFM25_ENABLE_CACHE_NAMESPACES=1` enables header selection; disable prefix caching via `LFM25_DISABLE_PREFIX_CACHE=1`.
- **Bounds:** `2 MiB` max request body, `128` max headers, `256` max concurrent connections, `16` max concurrent tokenization workers, bounded streaming channels, `15s` slow-reader write timeout, and `10s` graceful drain on `SIGINT`/`SIGTERM`.

### Starting the Server

Start the production continuous server on port `8088` (or any custom port):

```bash
LLM_CUDA_ARCH=compute_120 cargo run --release -- \
  --model models/LFM2.5-1.2B-Instruct \
  --serve 127.0.0.1:8088 \
  --hardware-profile docs/serving/m19-gqa4-hardware-ps16.cost-model.json
```

> [!NOTE]
> The selective FP8 policy (`docs/benchmarks/fp8/selected-policy.json`) is auto-detected at startup if present. If your environment uses an HTTP proxy, specify `--noproxy "*"` with `curl` to ensure direct loopback requests.

### Automated End-to-End Evaluation & Verification

To verify that all endpoints (OpenAI & Ollama) work correctly and reproduce the benchmark numbers with a single command:

```bash
./scripts/run_serving_evaluation.sh 8088
```

This master script automatically:
1. Compiles the release binary (if needed).
2. Spawns the server on `127.0.0.1:8088`.
3. Verifies all OpenAI (`/v1/*`) and Ollama (`/api/*`) endpoints with `scripts/serving/test_all_endpoints.py`.
4. Executes the Multi-Turn Radix Tree Prefix Caching benchmark with `scripts/serving/bench_prefix_caching.py`.
5. Executes the Continuous Batching Concurrency benchmark ($C=1, 2, 4, 8$) with `scripts/serving/bench_concurrency.py`.
6. Gracefully shuts down the background server upon completion.

### API Usage Examples

#### 1. Chat Completion (Non-Streaming)

```bash
curl --noproxy "*" -s -X POST http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LFM2.5-1.2B-Instruct",
    "messages": [
      {"role": "system", "content": "You are a helpful AI assistant."},
      {"role": "user", "content": "Explain quantum computing in one sentence."}
    ],
    "max_tokens": 100,
    "temperature": 0.0
  }'
```

#### 2. Streaming Chat Completion (OpenAI SSE)

```bash
curl --noproxy "*" -N -s -X POST http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LFM2.5-1.2B-Instruct",
    "messages": [
      {"role": "user", "content": "Count from 1 to 5."}
    ],
    "max_tokens": 100,
    "stream": true
  }'
```

#### 3. Structured Output (OpenAI `json_schema`)

Enforce JSON syntax masking during decode and Level-2 JSON Schema validation on the completed response (note: OpenAI `tools`/`tool_choice` function-calling parameters are not supported and return `400 Bad Request`):

```bash
curl --noproxy "*" -s -X POST http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LFM2.5-1.2B-Instruct",
    "messages": [
      {"role": "user", "content": "List 2 planets and their order from the sun."}
    ],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "planets_list",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "planets": {
              "type": "array",
              "items": {
                "type": "object",
                "properties": {
                  "name": {"type": "string"},
                  "order": {"type": "integer"}
                },
                "required": ["name", "order"]
              }
            }
          },
          "required": ["planets"]
        }
      }
    },
    "max_tokens": 128
  }'
```

#### 4. Ollama Payload Compatibility (`format` + `options`)

Supported Ollama request fields (`format`, `options.temperature`, `options.top_k`, `options.top_p`, `options.repeat_penalty`, `options.num_predict`) are accepted on `/v1/chat/completions`, `/api/chat`, and `/api/generate` (see [`docs/campaign/capability_matrix.md`](docs/campaign/capability_matrix.md) for the exact supported subset):

```bash
curl --noproxy "*" -s -X POST http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LFM2.5-1.2B-Instruct",
    "stream": false,
    "format": {
      "type": "object",
      "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "selected_chunk_ids": {"type": "array", "items": {"type": "string"}}
      },
      "required": ["answerable", "answer", "selected_chunk_ids"]
    },
    "keep_alive": "5m",
    "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 128},
    "messages": [
      {
        "role": "system",
        "content": "You are a grounded enterprise assistant. Answer only from the evidence."
      },
      {
        "role": "user",
        "content": "Evidence: [chunk_01] Apollo 11 landed in 1969.\nQuestion: When did Apollo 11 land?"
      }
    ]
  }'
```

The server automatically injects the schema instruction, strips markdown code blocks, and returns a clean, parseable JSON object in `choices[0].message.content`.

#### 5. Text Completion (`/v1/completions`)

```bash
curl --noproxy "*" -s -X POST http://127.0.0.1:8088/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Liquid Foundation Models are",
    "max_tokens": 64,
    "temperature": 0.0
  }'
```

#### 6. Native Ollama Chat (`/api/chat` - NDJSON Streaming)

Compatible with the core Ollama chat streaming subset (`messages`, `format`, `options`, `stream`). By default, `stream` is `true`, emitting newline-delimited JSON (NDJSON) chunks:

```bash
curl --noproxy "*" -N -s -X POST http://127.0.0.1:8088/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LFM2.5-1.2B-Instruct",
    "messages": [
      {"role": "user", "content": "Explain photosynthesis in 2 sentences."}
    ],
    "options": {
      "num_predict": 100,
      "temperature": 0.0
    }
  }'
```

#### 7. Native Ollama Raw Generation (`/api/generate`)

```bash
curl --noproxy "*" -N -s -X POST http://127.0.0.1:8088/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "model": "LFM2.5-1.2B-Instruct",
    "prompt": "The capital of France is",
    "options": {
      "num_predict": 30,
      "temperature": 0.0
    }
  }'
```

#### 8. CORS Preflight Check

```bash
# Requires LFM25_CORS_ORIGINS=http://localhost:3000 to echo Access-Control-Allow-Origin
curl --noproxy "*" -s -I -X OPTIONS \
  -H "Origin: http://localhost:3000" \
  http://127.0.0.1:8088/v1/chat/completions
# Returns HTTP/1.1 204 No Content (no Access-Control-Allow-Origin unless origin is allowlisted)
```

### Performance & Scalability Evidence

All HTTP serving figures below use authoritative engine-reported `usage.generated_tokens` and `usage.prompt_tokens_details.cached_tokens`, explicit cold (`0.0%` cached verified) and warm (`>97%` cached) modes, 5 measured waves per concurrency level after warmup, and 95% confidence intervals (final M29 release binary SHA-256 `81744e4f`, RTX 5060 Laptop GPU, FP8 v2 policy, M19 GQA-4 BF16 paged decode attention, VRAM-resident `m19-gqa4-hardware-ps16.cost-model.json`, `max_tokens=64`, `temperature=0.0`). These end-to-end HTTP serving figures include tokenization, prefill, scheduling, and SSE transport and are reported separately from isolated kernel and engine-level batched decode numbers. See [`docs/campaign/benchmark_methodology.md`](docs/campaign/benchmark_methodology.md).

#### Continuous Batching Concurrency Scaling (Cold vs. Warm Prefix Cache — HTTP Serving)

| Concurrency ($C$) | Cold Gen Throughput (tok/s) | Cold Mean TPOT | Cold Mean TTFT | Cold Cached | Warm Gen Throughput (tok/s) | Warm Mean TTFT | Warm Cached |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **167.9 ± 2.7** | 5.48 ms | 25.3 ms | 0.0% | **174.7 ± 4.7** | 16.9 ms | 97.6% |
| **2** | **285.4 ± 6.0** | 5.47 ms | 29.3 ms | 0.0% | **312.3 ± 8.5** | 20.4 ms | 97.1% |
| **4** | **561.7 ± 9.4** | 5.53 ms | 35.3 ms | 0.0% | **596.3 ± 16.8** | 18.5 ms | 97.0% |
| **8** | **1,129.1 ± 25.3** | 5.51 ms | 44.2 ms | 0.0% | **1,207.7 ± 11.5** | 20.8 ms | 97.5% |
| **16** | **2,095.4 ± 83.2** | 5.61 ms | 67.0 ms | 0.0% | **2,442.7 ± 10.6** | 19.3 ms | 98.1% |

Canonical artifacts: [`docs/campaign/final_benchmark_cold.json`](docs/campaign/final_benchmark_cold.json) and [`docs/campaign/final_benchmark_warm.json`](docs/campaign/final_benchmark_warm.json).

#### Multi-Turn Radix Tree Prefix Caching Speedup

Measured on a 738-token multi-turn prompt with unique cold session nonce ([`docs/campaign/final_prefix_caching.json`](docs/campaign/final_prefix_caching.json), binary `81744e4f`):

| Turn | Status | Prompt Size | Cached Tokens | Time-to-First-Token (TTFT) | Total Time | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Turn 1** | Cold Prefill | 738 tokens | 0 | **118.5 ms** | 163.6 ms | Baseline (1.0x) |
| **Turn 2** | Radix Cache Hit | 768 tokens | 736 | **18.5 ms** | 50.5 ms | **6.40x Faster TTFT** |

`--page-size` and precision selection are engine startup policies. They are not
request-level overrides.

### Campaign VII (M49–M60): SM120 W4A16, Native GPU GPTQ & Canonical M60 Evidence

Campaign VII adds SM120-specialized W4A16 kernels, zero-scratch fused compressed prefill ($M \le 1024$), W4 scheduler cost modeling, native Rust+CUDA offline GPU GPTQ calibration, hardened `.w4bin` artifact loading, and an intentional raw-completion BOS-token fix (`<|startoftext|>` on `/v1/completions` and `/api/generate`, matching `tokenizer_config.json: "add_bos_token": true`).

#### Canonical M60 Final-Revision HTTP Performance (4 Order-Balanced Blocks, 1,825-Token Prompt, RTX 5060 Laptop SM120)

Medians across 4 Latin-rotated blocks (`docs/campaign_vii/m60/m60_final_performance_matrix.json`, binary SHA-256 `9e9f690b648c...` vs. frozen `e27ef682` baseline `b9183e19...`). Paired statistical deltas are reported separately in parentheses:

| Metric | Previous Default FP8 (`e27ef682`) | Campaign VII Default FP8 | GPTQ Q1 (`c7_q1_gptq_16_d05`) | GPTQ M1 (`c7_m1_gptq_64`) |
|---|---:|---:|---:|---:|
| **HTTP C=1 TPOT** (median) | `5.36 ms` | `5.37 ms` *(paired mean `+1.48%`)* | **`4.43 ms`** *(paired `-17.14%`)* | **`2.81 ms`** *(paired `-47.77%`)* |
| **HTTP C=1 Throughput** (median) | `181.2 tok/s` | `180.8 tok/s` *(paired `-1.47%`)* | **`218.4 tok/s`** *(paired `+20.50%`)* | **`340.9 tok/s`** *(paired `+88.97%`)* |
| **HTTP C=16 Throughput** (median) | `2,281 tok/s` | `2,280 tok/s` *(paired `-0.13%`)* | **`2,565 tok/s`** *(paired `+11.13%`)* | **`2,843 tok/s`** *(paired `+23.70%`)* |
| **Cold TTFT, 1,825 tokens** (median) | `155.9 ms` | `154.9 ms` *(paired `-0.65%`, TOST equiv)* | `162.3 ms` *(paired `+3.86%`)* | `167.3 ms` *(paired `+7.27%`)* |
| **Peak Serving VRAM** | `6,028 MiB` | `6,030 MiB` | **`5,324 MiB`** *(`-775.00 MiB` weights)* | **`4,556 MiB`** *(`-1,628.88 MiB` weights)* |

#### Final Precision-Policy Classification & Opt-In Usage

| Policy | Classification |
|---|---|
| Campaign V selective FP8 decode + BF16 prefill | **Production default** |
| `c7_q1_gptq_16_d05` | Diagnostic quality accepted; **experimental opt-in** |
| `c7_sens16_gptq_d05` | Diagnostic quality accepted; **experimental opt-in** |
| `c7_sens15_lmw4_d05` | **Experimental quality trade-off** |
| `c7_m1_gptq_64` | **Experimental quality trade-off** |
| Campaign VI RTN W4 policies | **Experimental quality trade-off** |

No W4/GPTQ policy is promoted to production default. Derived `.w4bin` weight files are gitignored and not redistributed; reproduce locally from your checkpoint (~19 s on RTX 5060) and pass `--w4-policy` + `--w4-weights` explicitly:

```bash
# 1. Calibrate GPTQ Q1 artifact locally
./target/release/lfm25-inference \
  --calibrate-w4 docs/campaign_vii/policies/c7_q1_gptq_16_d05.json \
  --w4-calibration-corpus docs/campaign_vii/m54_calibration_corpus.json \
  --w4-calibration-output target/w4_artifacts/c7_q1_gptq_16_d05.w4bin \
  --w4-damp 0.05

# 2. Serve with explicit opt-in W4/GPTQ flags (emits conservative startup warning)
./target/release/lfm25-inference \
  --serve 127.0.0.1:8088 \
  --hardware-profile docs/serving/m35-adaptive-hardware-ps16.cost-model.json \
  --w4-policy docs/campaign_vii/policies/c7_q1_gptq_16_d05.json \
  --w4-weights target/w4_artifacts/c7_q1_gptq_16_d05.w4bin \
  --w4-residency compressed
```

#### Campaign VII Required Disclosures

- **Diagnostic vs. Downstream Quality:** `c7_q1_gptq_16_d05` and `c7_sens16_gptq_d05` passed all 12/12 unchanged strict 4K diagnostic criteria across M47 Regression C, Holdout D, and Confirmation E, but did not pass all preregistered M60.4 downstream qualification gates: GPTQ Q1 WikiText-2 test KL was `0.0332` (exceeding the `0.025` threshold despite `+0.93%` PPL), several subset non-inferiority tests remain statistically inconclusive ($N=100\text{–}200$), and Structured JSON schema conformance was `16/20` for both BF16 reference and GPTQ Q1 with `14/20` factual accuracy on Q1.
- **Statistical Equivalence Scope:** Formal final-revision TOST equivalence (`±2.5%`, $\alpha = 0.05$) was established for cold 1,825-token TTFT (`[-1.22%, -0.07%]`), but not conclusively established for C1/C8/C16 decode in the 4-block M60 run due to GPU memory-clock P-state variation (`11,001` vs. `12,001 MHz`).
- **M57 Reverted / Graph Bounds:** M57 execution-planning experiments (pre-capture cuBLASLt autotuning, pinned metadata slab, $B=32$ graphs, deferred event eviction) were reverted in `00f72db` and are not part of the final implementation. Expanded CUDA Graph batch coverage remains capped at $B \le 16$ with a 48-entry LRU cache.
- **Roofline & Profiler Boundaries:** Reported roofline efficiency ratios derive from logical byte accounting and CUDA-event timing, not physical DRAM hardware counters. Nsight Compute (`ncu`), CUPTI, and GPU Nsight Systems tracing remain blocked on the validated WSL2 WDDM host.
- **Hardware & Scratch Scope:** Non-SM120 physical GPU execution remains unverified. Zero global BF16 dequantization scratch applies to supported SM120 fused paths ($M \le 1024$, $K \bmod 64 = 0$); fallback paths retain budgeted scratch (`64 MiB`).
- **Intentional Raw-Completion Correction:** The M60 BOS-token fix (`encode_completion_prompt`) intentionally corrects missing `<|startoftext|>` tokenization on `/v1/completions` and `/api/generate`; default runtime outputs on raw completion endpoints are therefore intentionally not bit-identical to `e27ef682`.

See [`docs/campaign_vii/campaign_vii_final_report.md`](docs/campaign_vii/campaign_vii_final_report.md) and [`docs/campaign_vii/m60/m60_pre_merge_acceptance_report.md`](docs/campaign_vii/m60/m60_pre_merge_acceptance_report.md) for complete evidence.

### Production Defaults & Empirical Gating Matrix

All runtime defaults are frozen according to empirical ABBA benchmarking across diverse prompt languages on the target RTX 5060 Laptop GPU.

| Optimization / Flag | Production Default | Environment Variable | CLI Flag | Empirical Gate Verdict |
|---|:---:|---|---|---|
| **Selective FP8 E4M3** | **ON** | Auto-detected from `docs/benchmarks/fp8/` | `--fp8-policy <path>` | **ACCEPT**: +0.226% NLL delta, 1.221x TPOT speedup |
| **Tensor Core FlashAttention** | **ON** | Built-in | Built-in | **ACCEPT**: 2.513x TTFT speedup, zero padding overhead |
| **Atomic Greedy Argmax** | **ON** ($B \le 16$) | Built-in | Built-in | **ACCEPT**: 2.0–2.54x kernel speedup, 100% top-1 agreement |
| **M19 GQA-4 BF16 Paged Decode Attention** | **ON** | Built-in | Built-in | **ACCEPT**: `1.66–2.36x` isolated ragged kernel & `14.57x` `attn_xqa` / `2.14x` E2E CLI step gain at `C=15,743`, `100%` exact greedy parity |
| **M20/M28 FP8 E4M3 KV Cache (Fused QK Write)** | **OFF** (opt-in) | `LFM25_KV_FP8=1` | `--kv-fp8` | **ACCEPT AS OPT-IN**: `1.882x` aggregate KV page capacity (`13,527 -> 25,463` pages), `1.68–1.78x` isolated cold-DRAM kernel speedup (`B=8..32`), `-3.4%` CLI step at `B=1, 16K`, `+0.287%` PPL across 10 domains / 710 tok, `5/9 == 5/9` BF16/FP8 needle parity |
| **Radix Tree Prefix Caching** | **ON** | `LFM25_DISABLE_PREFIX_CACHE=0`, `LFM25_TENANT_KEYS` | Built-in | **ACCEPT**: Bounded leaf-LRU eviction, fail-closed bearer-bound cache confidentiality, `6.40x` multi-turn TTFT speedup |
| **Bounded Multi-Batch & Logits CUDA Graphs** | **ON** ($B \le 16$) | `LFM25_CUDA_GRAPHS=1`, `LFM25_EXPANDED_CUDA_GRAPHS=1` | Built-in | **ACCEPT**: 48-entry LRU cache (`MokOneKernel`/`Unsplit`/`Split4`/`Split8`/`Split16`/`Split32`, greedy + `logits_only`, `kv_fp8`), `+10.6%` warm HTTP `C=16` TPS (`2,442.7 tok/s`), `0` bit diffs vs eager |
| **Speculative Decoding** | **OFF** (`0`) | `LFM25_SPECULATIVE_DRAFT=0` | `--speculative-draft <N>` | **REJECT AS DEFAULT**: Layer-0 `cuBLASLt` `M=4` vs `M=1` 1-ULP accumulation compounds to `0.094–0.125` logit delta on BF16, plus CLI FP8 `M=4 > maximum_fp8_batch=1` fallback. Opt-in only. |
| **Fused Residual RMSNorm** | **OFF** (`false`) | `LFM25_FUSED_RMS_FP8=0` | `--fused-rms-fp8` | **REJECT AS DEFAULT**: +0.55% speedup fails $\ge 1.0\%$ threshold. Opt-in only. |
| **Fused SwiGLU $\to$ FP8** | **OFF** (`false`) | `LFM25_FUSED_SWIGLU_FP8=0` | `--fused-swiglu-fp8` | **REJECT AS DEFAULT**: +0.05%–0.13% incremental benefit is pure noise. Opt-in only. |
| **Metadata Scratchpad** | **OFF** (`false`) | `LFM25_METADATA_SCRATCH=0` | `--metadata-scratch` | **REJECT**: -0.17% throughput regression. |

#### Exact Defaults ABBA Benchmark Results (100 Trials, 5 Domains)

| Configuration | Mean TPOT (ms) | p50 TPOT (ms) | p95 TPOT (ms) | Mean TTFT (ms) | Paired Speedup | Bitwise Parity | Gate Verdict |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| **A: Conservative Validated Baseline** | 6.057 | 6.060 | 6.105 | 35.89 | **1.0000x** (ref) | **100.0%** | **FROZEN PRODUCTION DEFAULT** |
| **B: Prior Default (Spec3 + Both Fused)** | 5.681 | 5.805 | 6.082 | 35.55 | 1.0662x | **20.0% (FAIL)** | REJECT AS DEFAULT |
| **C: Spec3 + Fused RMS Only** | 5.684 | 5.821 | 6.098 | 35.31 | 1.0656x | **20.0% (FAIL)** | REJECT AS DEFAULT |
| **D: Deterministic Fused RMS Only** | 6.023 | 6.018 | 6.073 | 36.45 | 1.0055x (+0.55%) | **100.0%** | REJECT AS DEFAULT (<1.0% gain) |
| **E: Deterministic Both Fused** | 6.015 | 6.006 | 6.095 | 35.86 | 1.0069x (+0.69%) | **100.0%** | REJECT AS DEFAULT (<1.0% gain) |

See [`docs/final_release_report.md`](docs/final_release_report.md) for full gate and reproducibility analysis.

## Profiling

Use coarse profiling first:

```bash
LLM_CUDA_ARCH=compute_120 cargo run --release -- \
  --model models/LFM2.5-1.2B-Instruct \
  --prompt "Write the integers from 1 to 1000, separated by commas." \
  --max-new-tokens 128 \
  --temperature 0.0 \
  --profile-decode coarse \
  --profile-warmup-steps 8 \
  --profile-steps 100
```

Use detailed profiling only for bottleneck attribution after coarse profiling
identifies the dominant region. Detailed CUDA-event instrumentation adds
measurement overhead and should not be used as the uninstrumented latency
baseline.

## Benchmarking

Paged decode attention:

```bash
LLM_CUDA_ARCH=compute_120 cargo test --release \
  bench_paged_attention_lfm2_bf16 -- \
  --ignored --nocapture --test-threads=1
```

Contiguous prefill attention:

```bash
LLM_CUDA_ARCH=compute_120 cargo test --release \
  bench_prefill_attention_lfm2_bf16 -- \
  --ignored --nocapture --test-threads=1
```

Serving decode benchmark:

```bash
LLM_CUDA_ARCH=compute_120 cargo run --release -- \
  --benchmark-serving docs/serving/ps16-decode.json \
  --page-size 16
```

Load/goodput benchmark using the validated selective-E4M3 scheduler profile:

```bash
LLM_CUDA_ARCH=compute_120 cargo run --release -- \
  --model models/LFM2.5-1.2B-Instruct \
  --fp8-policy docs/benchmarks/fp8/selected-policy.json \
  --benchmark-load docs/serving/ps16-load.json \
  --hardware-profile docs/serving/m19-gqa4-hardware-ps16.cost-model.json \
  --page-size 16
```

### Serving & Concurrency Benchmarks

Run the all-in-one automated serving benchmark suite:

```bash
./scripts/run_serving_evaluation.sh 8088
```

Or run dedicated Python benchmark harnesses against an already running server:

```bash
# Verify all OpenAI and Ollama endpoints
python3 scripts/serving/test_all_endpoints.py http://127.0.0.1:8088

# Benchmark Multi-Turn Radix Tree Prefix Caching (TTFT speedup)
python3 scripts/serving/bench_prefix_caching.py http://127.0.0.1:8088

# Benchmark Continuous Batching Concurrency Scaling (C = 1, 2, 4, 8)
python3 scripts/serving/bench_concurrency.py http://127.0.0.1:8088
```

More benchmark and validation commands are collected in
[`docs/command.md`](docs/command.md).

## FP8 Calibration and Validation

Calibration is an offline workflow and always starts from the BF16 reference
model.

Example calibration:

```bash
LLM_CUDA_ARCH=compute_120 cargo run --release -- \
  --model models/LFM2.5-1.2B-Instruct \
  --calibrate-fp8 path/to/calibration.txt \
  --fp8-eval-corpus path/to/disjoint-validation.txt \
  --calibration-output docs/benchmarks/fp8/calibration-summary.json \
  --calibration-max-sequences 256 \
  --calibration-max-tokens 1024 \
  --fp8-eval-sequences 16 \
  --fp8-eval-max-tokens 128
```

Evaluate a frozen policy on an independent test corpus:

```bash
LLM_CUDA_ARCH=compute_120 cargo run --release -- \
  --model models/LFM2.5-1.2B-Instruct \
  --evaluate-fp8 docs/benchmarks/fp8/selected-policy.json \
  --fp8-eval-corpus path/to/disjoint-test.txt \
  --fp8-eval-sequences 32 \
  --fp8-eval-max-tokens 256 \
  --evaluation-output docs/benchmarks/final/quality.json
```

The production decode path does not perform calibration, CPU readback, or policy
search.

## Runtime Design

The runtime uses a small set of production principles:

- BF16 remains the reproducible reference and fallback.
- Prefill and decode are treated as different workloads.
- Model weights are resolved into typed structures at startup.
- Decode avoids hot-path string lookup and unnecessary allocation.
- Temporary device memory is reused through bounded pools.
- KV pages are managed by the engine rather than by individual requests.
- Precision and page size are startup policies.
- Numerical optimizations are validated through downstream hidden/logit quality,
  not only local kernel error.
- Performance changes are promoted using end-to-end measurements, not isolated
  microbenchmarks alone.

The current runtime includes:
- **Paged GQA/XQA Decode Attention**: Zero-allocation paged KV caching with Split-K reduction.
- **Tensor Core FlashAttention**: Contiguous and segmented/ragged multi-sequence prefill attention.
- **Selective FP8 E4M3 Decode**: Empirically validated decode acceleration for selected MLP GEMMs (+0.226% NLL delta).
- **Scratchless Atomic Greedy Argmax**: High-speed reduction bypassing CPU synchronization and intermediate staging.
- **Bounded CUDA Graphs**: Lazy graph capture eliminating single-stream host launch overhead.
- **Radix Tree Multi-Turn Prefix Caching**: Automated KV block reuse across conversation turns.
- **OpenAI & Ollama Serving Stack**: Continuous GPU batching, SSE streaming, NDJSON streaming, and schema-guided structured outputs.
- **Experimental Opt-in Enhancements**: Multilingual speculative decoding (`--speculative-draft <N>`), Fused RMSNorm-FP8 (`--fused-rms-fp8`), and Fused SwiGLU-FP8 (`--fused-swiglu-fp8`).

## Project Layout

The main directories are:

```text
src/        Rust runtime, model, engine, serving, and CUDA integration
kernels/    CUDA kernel sources
models/     local model checkpoints (not expected to be committed)
docs/       commands, campaign reports, benchmark evidence, and architecture
scripts/    architecture boundary checks, serving tests, and benchmark automation
```

## Documentation

Start with these files:

- [`docs/campaign_vii/campaign_vii_final_report.md`](docs/campaign_vii/campaign_vii_final_report.md) — Campaign VII (M49–M60) final research and engineering acceptance report.
- [`docs/campaign_vii/m60/m60_pre_merge_acceptance_report.md`](docs/campaign_vii/m60/m60_pre_merge_acceptance_report.md) — M60 pre-merge qualification, downstream evaluation, byte-level memory inventory, and evidence reconciliation.
- [`docs/campaign/campaign_report.md`](docs/campaign/campaign_report.md) — consolidated engineering campaign report, finding register, verification results, and optimization decisions.
- [`docs/campaign/architecture.md`](docs/campaign/architecture.md) — module boundaries, dependency direction, and ownership model.
- [`docs/campaign/invariants_and_lifecycle.md`](docs/campaign/invariants_and_lifecycle.md) — request lifecycle, allocator, radix eviction, and VRAM budget invariants.
- [`docs/campaign/capability_matrix.md`](docs/campaign/capability_matrix.md) — supported vs. unsupported API, sampling, structured output, and deployment capabilities.
- [`docs/final_release_report.md`](docs/final_release_report.md) — historical pre-campaign release report.
- [`docs/command.md`](docs/command.md) — runnable correctness, benchmark,
  profiling, serving, and FP8 commands.
- [`docs/optimization.md`](docs/optimization.md) — historical implemented
  optimizations and measured bottlenecks.
- [`docs/fp8_report.md`](docs/fp8_report.md) — selective E4M3 calibration,
  quality, and E2E evidence.
- [`docs/benchmarks/validated-runtime-v2.md`](docs/benchmarks/validated-runtime-v2.md)
  — validated atomic argmax production delta.
- [`docs/research/nvfp4_rejection.md`](docs/research/nvfp4_rejection.md) — why
  NVFP4 was rejected for production despite strong primitive performance.
- [`docs/architecture/fp8_kv_cache_roadmap.md`](docs/architecture/fp8_kv_cache_roadmap.md) —
  technical architecture and kernel design blueprint for FP8 E4M3 KV cache.
- [`docs/next_optimization_roadmap.md`](docs/next_optimization_roadmap.md) —
  future optimization directions, gates, and stop conditions.

## Current Scope and Limitations

- The runtime is currently specialized for `LFM2.5-1.2B-Instruct`.
- The published performance evidence is specific to the measured RTX 5060
  Laptop GPU / SM120 environment.
- The validated E4M3 policy accelerates selective decode GEMMs (up to $B \le 64$ in `DecodeExecutor` serving; CLI single-prompt uses $B = 1$).
- BF16 weights remain resident alongside persistent selected FP8 copies.
- Prefill remains BF16.
- KV cache defaults to BF16; validated opt-in per-(token, KV-head) FP8 E4M3 KV cache (`--kv-fp8` / `LFM25_KV_FP8=1`) with fused 1-kernel QK Norm + RoPE + FP8 KV write provides `1.882×` aggregate resident KV page capacity across all active and cached slots (`13,527` pages / `216,432` tokens BF16 -> `25,463` pages / `407,408` tokens FP8; distinct from the `2,048`-token interactive prompt admission limit and `32,768`-token architectural max), `1.68–1.78×` isolated cold-DRAM high-batch attention kernel speedup, and `-3.4%` CLI step latency at `B=1, 16K` (`+0.287%` PPL across 10 domains / 710 tokens) while keeping BF16 as the exact reference default.
- Long-context decode receives less benefit from weight-only FP8 because
  attention and KV traffic become a larger fraction of TPOT.
- Research branches may contain rejected or experimental code that is not part
  of the production `main` path.

Future work is intentionally kept out of the README. See
[`docs/next_optimization_roadmap.md`](docs/next_optimization_roadmap.md) before
starting another optimization campaign.

## License

This repository is licensed under the [MIT License](LICENSE).

Model checkpoints (`models/LFM2.5-1.2B-Instruct/`, gitignored) and any locally derived quantized `.w4bin` weight artifacts are governed by Liquid AI's upstream LFM Open License v1.0 and are not redistributed in this repository.
