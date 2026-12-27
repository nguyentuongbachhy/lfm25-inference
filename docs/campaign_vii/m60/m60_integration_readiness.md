# M60.8 — Integration Readiness Assessment (`research/hardware-roofline-optimization` → `origin/main`)

## 1. Git Ancestry & Divergence Check

Verified directly via `git fetch origin main` and `git rev-list --left-right --count origin/main...HEAD`:

- **`origin/main` HEAD:** `e27ef68233c31205353450753f3a5342fb0437a1` (`Add MIT License to the project`)
- **Research Branch:** `research/hardware-roofline-optimization`
- **Ancestry Relationship:** `origin/main` is a direct ancestor of `HEAD` (**`0` commits behind**, fast-forward clean merge with **zero divergence and zero merge conflicts**).
- **Protected User State:**
  - Local `main` remains untouched.
  - `stash@{0}: On main: backup-user-readme-pre-campaign-vii` remains untouched.
  - Branch has **not** been pushed, merged, or released externally.

## 2. Diff Surface & Architecture Boundary Audit (`e27ef682..HEAD`)

| Area | Status | Notes |
|---|---|---|
| `Cargo.toml` / `Cargo.lock` / `build.rs` | **0 lines changed** | Zero new external dependencies; `--locked` builds and tests pass cleanly. |
| Default FP8 / BF16 CUDA runtime (`src/cuda/blaslt/*`, `src/cuda/runtime.rs`, `src/scheduler/batch.rs`) | **0 lines changed** | M57 experimental edits reverted cleanly in `00f72db`; exact baseline default execution semantics preserved. |
| `src/model/lfm2/decode_executor.rs` | `+5` test-only lines (`#[cfg(test)] graph_stats`) | `EXPANDED_GRAPH_MAX_BATCH = 16`, `MAX_CACHED_DECODE_GRAPHS = 48` unchanged. |
| `src/tokenizer.rs` & `src/server/mod.rs` | `+12` / `±1` lines (M60.5 BOS fix) | Fixes pre-existing missing-BOS bug on `/v1/completions` and `/api/generate` across all policies (BF16, FP8, W4). |
| New W4 SM120 + GPTQ code (`kernels/int4_linear.cu`, `kernels/gptq_quantize.cu`, `src/model/w4_artifact.rs`, `src/model/lfm2/gptq_calibration.rs`, `src/ops/gptq.rs`, `src/scheduler/cost_model.rs`) | Strictly opt-in & gated | Non-SM120 fallback (`w4_legacy_asym_m{1,2,4}`, `wmma`, threshold 32, budgeted 64 MiB dequant scratch) retained; lazy GPTQ PTX load only during offline calibration. |
| Architecture boundary check (`scripts/check_architecture_boundaries.py`) | **PASS** | Acyclic production DAG, `0 include!()`, pure-CPU `--no-default-features` isolation verified. |
| API Contract Compatibility | **PASS** | OpenAI & Ollama endpoints verified via `test_all_endpoints.py` and `test_resilience_soak.py` (with `/api/generate` BOS compliance restored). |

## 3. Non-SM120 Hardware Compatibility Disclosure

- Fallback code paths (`!sm120` branch in `use_fused_w4_linear`, legacy `w4_legacy_asym_m{1,2,4}` & `wmma` kernels, `w4_dequant_prefill_threshold = 32`, and `w4_compressed_requires_dequant_scratch` reserving 64 MiB) are compiled, `ptxas`-verified, and statically/boundary-checked on SM120.
- **Explicit Disclosure:** Because only an NVIDIA GeForce RTX 5060 Laptop GPU (SM120) is available on this host, **execution on non-SM120 GPUs (e.g., SM80/SM86/SM89) remains explicitly unverified on physical hardware**.

## 4. Merge Readiness Summary

- **Merge conflicts:** None (`0` commits behind `origin/main`, fast-forward mergeable).
- **Dependency / licensing conflicts:** None (`Cargo.lock` unchanged; MIT codebase; derived `.w4bin` weights gitignored and not redistributed).
- **Pre-merge condition:** Complete final M60.7 paired performance, M60.8 locked gates + deterministic Compute Sanitizer + extended 240-request soak, and commit the final M60 evidence package cleanly on `research/hardware-roofline-optimization` before owner-authorized merge.
