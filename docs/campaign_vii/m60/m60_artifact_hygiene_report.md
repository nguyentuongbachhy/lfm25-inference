# M60.6 — Artifact Safety, Reproducibility, Licensing & Repository Hygiene Report

## 1. Git History & Working Tree Object Audit (`e27ef682..HEAD`)

Full blob scan across every commit in `git rev-list --objects e27ef682..HEAD`:

| Check | Result | Evidence |
|---|---|---|
| **Largest tracked blob in branch history** | `334,504 B` (`326.7 KiB`) — `docs/campaign_vii/verification/decode.json` | Clean; zero oversized blobs |
| **Tracked `.w4bin` weight artifacts** | **0 files** (`*.w4bin` is in `.gitignore`) | Verified via `git rev-list --objects` |
| **Tracked `.safetensors` / model weights** | **0 files** (`models` is in `.gitignore`) | Verified |
| **Tracked compiled binaries / `.cubin` / `.nsys-rep` / `.sqlite`** | **0 files** (`target` is in `.gitignore`) | Verified |
| **Secrets / credentials / private keys scan** | **0 hits** across `docs/campaign_vii/`, `src/`, `scripts/` | Scanned for `ghp_`, `sk-`, `BEGIN .* PRIVATE KEY` |
| **Machine-specific path references (`/home/<user>`)** | Fixed hardcoded `file:///home/hyy4hc/...` link in `campaign_vii_final_report.md` to relative link. Remaining occurrences exist only inside raw compiler/profiler logs (`verification/*.log`, `identity.txt`, `nsys.txt`) and one historical JSON fixture inside frozen `m54_final_holdout_4k_corpus.json` (retained unmodified to preserve corpus SHA-256 integrity). | Documented transparently |
| **Local gitignored `target/w4_artifacts/`** | 14 experimental/candidate `.w4bin` files (`~5.3 GiB` total) on local disk only — **not tracked by Git**. Only small policy JSONs (`~4 KiB`) + SHA-256 digests + exact `--calibrate-w4` commands are committed. | Reproducible natively in ~19 s via `--calibrate-w4` |

No oversized or unsuitable objects exist in Git history; **no history rewrite is required**.

---

## 2. Dependency & Licensing Audit

- **`Cargo.toml` / `Cargo.lock`**: **0 new crates added** and **0 lockfile modifications** in Campaign VII (`git diff e27ef682..HEAD -- Cargo.toml Cargo.lock` is empty; 128 locked packages unchanged). Production runtime remains 100% native Rust + CUDA with **zero Python or PyTorch runtime dependencies**.
- **Repository License**: MIT License ([LICENSE](../../../LICENSE)).
- **Base Model (`models/LFM2.5-1.2B-Instruct`)**: Liquid AI LFM2.5-1.2B-Instruct is distributed under the **LFM Open License v1.0** (not tracked in this repository; `models/` is gitignored). Any derived quantized `.w4bin` weight files are subject to the upstream LFM Open License v1.0 redistribution and attribution terms — accordingly, this repository **does not redistribute derived `.w4bin` weights**, shipping only calibration code, small JSON policy manifests, and SHA-256 digests for local reproduction from a user-obtained checkpoint.
- **M60.4 External Benchmark Datasets (gitignored under `target/m60_datasets/`)**:
  - `Salesforce/wikitext` (`wikitext-2-raw-v1`): CC-BY-SA-3.0
  - `cais/mmlu`: MIT
  - `openai/gsm8k`: MIT
  - `openai/openai_humaneval`: MIT
  - `google/IFEval`: Apache-2.0
  - `facebook/belebele`: CC-BY-SA-4.0
  - None of the external dataset payloads are committed to Git; only the preregistration manifest, sample counts, SHA-256 hashes, and aggregate/paired evaluation metrics are stored under `docs/campaign_vii/m60/`.

---

## 3. Artifact Loader & Installation Path Security Audit (`src/model/w4_artifact.rs`, `src/model/lfm2/mod.rs`)

| Security / Safety Invariant | Implementation Verification | Status |
|---|---|---|
| **Bounded file size before parsing** | `W4WeightArtifact::load` checks `(16..=1 << 30).contains(&size)` (`<= 1 GiB`) before reading. | **PASS** |
| **Header length & framing validation** | Checks 8-byte magic `LFM2W4V1`, version `1`, `hdr_len <= 1 MiB && hdr_len <= size - 16`, `1..=77` sites. | **PASS** |
| **Integer overflow protection** | Uses `checked_mul` / `checked_add` for `params = n * k`, byte counts, and `cursor` offsets; `try_reserve_exact` for word vectors. | **PASS** |
| **Canonical contiguous bounds & overlap rejection** | Enforces `entry.offset == cursor` strictly sequentially and `cursor == payload_len` + EOF read `0` (rejects gaps, overlaps, truncation, trailing garbage). | **PASS** |
| **Duplicate, empty & unknown site rejection** | `!sites.contains_key(&entry.site) && !entry.site.is_empty()` in `load()`; `validate_policy()` verifies exact site count, exact policy assignment match, and exact `(N, K)` shape against `Lfm2Config`. | **PASS** |
| **Model / config / tokenizer provenance** | `validate_provenance()` enforces 8..=64 hex prefix match against SHA-256 of loaded `model.safetensors`, `config.json`, `tokenizer.json`. `validate_policy()` enforces `calibration_corpus_sha256` 64-hex match. | **PASS** |
| **Full-file SHA-256 verification** | Required (`weights_artifact_sha256` mandatory for GPTQ in `install_w4_policy_with_artifact`); validated as 64 hex chars before streaming and compared against running `Sha256` over magic + header + payload. | **PASS** |
| **Finite & complete INT4-domain FP16 range check** | Every packed `(scale, offset)` pair is checked: `scale.is_finite() && offset.is_finite() && (15.0 * scale + offset).abs() <= 65504.0` (covers both affine endpoints `q=0` and `q=15` of FP16 fused `hfma2`). | **PASS** |
| **Damping metadata finiteness & non-negativity (M60.6 hardening)** | Added `header.damp_percent.is_finite() && header.damp_percent >= 0.0` and `entry.applied_damp_percent.is_finite() && entry.applied_damp_percent >= 0.0` in `W4WeightArtifact::load()` + unit tests in `m59_reject_malformed_artifacts`. | **PASS (Hardened in M60.6)** |
| **Failure atomicity & VRAM cleanup (M60.6 hardening)** | `install_w4_policy_with_artifact` disables prior decode policy before mutation, wraps all uploads in a fallible closure that clears partial `w4_asym` / `lm_head_w4_asym` / `decode_fp8` on any error, and drops source `weight.bf16` **only after** all uploads + `runtime.synchronize()` succeed. | **PASS (Hardened in M60.6)** |
| **Calibration failure cleanup** | `calibrate_w4_gptq` loads `gptq_quantize` PTX lazily only during calibration, verifies `corpus_sha256`, and clears temporary upstream `w4_asym` on every exit path via `for_each_body_linear`. | **PASS** |
| **Policy metadata cannot self-certify** | `W4CompressionPolicy::effective_acceptance_tier()` always returns `"experimental_quality_tradeoff"` at runtime regardless of JSON metadata, verified by `precision::tests::metadata_cannot_certify_a_w4_policy`. | **PASS** |
| **Note on allocation before digest verification** | `load()` streams site `Vec<u32>` payloads while computing the running SHA-256 (bounded to actual file size `<= 1 GiB` via `try_reserve_exact`), discarding all buffers on digest mismatch before returning. For adversarial untrusted files on low-RAM hosts, a two-pass digest-first check could eliminate even transient allocation; current single-pass is safe for local verified paths and bounded `<= 1 GiB`. | **Documented (non-blocking)** |
