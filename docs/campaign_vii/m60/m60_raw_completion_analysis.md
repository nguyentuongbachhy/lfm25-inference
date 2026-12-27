# M60.5 — Raw Completion Immediate-EOS Root-Cause Analysis & Remediation

## 1. Issue Summary

During M58 operational endpoint validation, `c7_q1_gptq_16_d05` emitted EOS (`<|im_end|>`, token ID `7`) immediately (`0` generated tokens) on the Ollama raw completion endpoint (`POST /api/generate`) for the prompt `"Artificial intelligence is"` (`scripts/serving/test_all_endpoints.py`), whereas Default FP8 and chat endpoints produced non-empty output.

## 2. Diagnostic Methodology (`m60_raw_completion_eos_audit`)

To isolate the exact cause without altering sampling, suppressing EOS, or special-casing prompts, we evaluated **all 6 precision policies** (`exact_bf16`, `default_fp8`, `rtn_q1_baseline`, `c7_q1_gptq_16_d05`, `c7_sens16_gptq_d05`, `c7_m1_gptq_64`) on `"Artificial intelligence is"` plus **24 independent preregistered raw-completion prompts** (`25` total, `target/m60_datasets/raw_completion_25.json`) under two tokenization modes:

1. **`no_bos`** — exact pre-fix `/api/generate` & `/v1/completions` code path (`src/server/mod.rs::tokenize_prompt` → `Lfm2Tokenizer::encode_text`, which passed `add_special_tokens = false`, omitting `<|startoftext|>`).
2. **`with_bos`** — prepending `<|startoftext|>` (token ID `1`), matching `models/LFM2.5-1.2B-Instruct/tokenizer_config.json` (`"add_bos_token": true`), `encode_chat_prompt`, and `encode_user_prompt`.

Full per-prompt logits, top-5 distributions, EOS ranks/probabilities, and greedy 16-token continuations are recorded in [m60_raw_completion_logits.json](m60_raw_completion_logits.json).

## 3. Exact Logit & Behavioral Findings (`"Artificial intelligence is"`)

| Policy | Mode | Prompt Token IDs | EOS (`id=7`) Rank | EOS Prob | EOS Logit | Top-1 Token (`prob`) | Immediate EOS? | Prefill-vs-Step Max Diff | First 16 Greedy Tokens |
|---|---|---|---:|---:|---:|---|---|---:|---|
| `exact_bf16` | `no_bos` | `[7325, 10944, 12062, 856]` | **3** | **0.1316** | `15.81` | `' in'` (`0.1587`) | No | `0.375` | `' in the the the the the the the the the the the the the the the'` |
| `default_fp8` | `no_bos` | `[7325, 10944, 12062, 856]` | **3** | **0.1316** | `15.81` | `' in'` (`0.1587`) | No | `0.938` | `' in in in in in in on in in on in in on in in on'` |
| `rtn_q1_baseline` | `no_bos` | `[7325, 10944, 12062, 856]` | **3** | **0.1341** | `16.38` | `' is'` (`0.2839`) | No | `0.859` | `' is is is is is is is is is is is is is is is is'` |
| `c7_q1_gptq_16_d05` | `no_bos` | `[7325, 10944, 12062, 856]` | **1** | **0.2109** | `16.62` | `<\|im_end\|>` (`0.2109`) | **Yes** | `1.016` | `''` *(immediate EOS)* |
| `c7_sens16_gptq_d05` | `no_bos` | `[7325, 10944, 12062, 856]` | **1** | **0.1606** | `16.00` | `<\|im_end\|>` (`0.1606`) | **Yes** | `0.625` | `''` *(immediate EOS)* |
| `c7_m1_gptq_64` | `no_bos` | `[7325, 10944, 12062, 856]` | **4** | **0.1112** | `15.69` | `' is'` (`0.1722`) | No | `0.469` | `' is is is is is is is is is is is is is is is is'` |
| **`exact_bf16`** | **`with_bos`** | `[1, 7325, 10944, 12062, 856]` | **5,288** | **0.0000** | `4.06` | `' a'` (`0.1403`) | **No** | `0.094` | `' a field of computer science that aims to create machines that can think and act like'` |
| **`default_fp8`** | **`with_bos`** | `[1, 7325, 10944, 12062, 856]` | **5,288** | **0.0000** | `4.06` | `' a'` (`0.1403`) | **No** | `0.719` | `' a field of computer science that aims to create systems capable of performing tasks that typically'` |
| **`rtn_q1_baseline`** | **`with_bos`** | `[1, 7325, 10944, 12062, 856]` | **5,422** | **0.0000** | `4.00` | `' a'` (`0.1425`) | **No** | `0.688` | `' a field of computer science that aims to create machines that can perform tasks that normally'` |
| **`c7_q1_gptq_16_d05`** | **`with_bos`** | `[1, 7325, 10944, 12062, 856]` | **5,776** | **0.0000** | `3.94` | `' a'` (`0.1444`) | **No** | `0.828` | `' a field of computer science that aims to create systems capable of performing tasks that typically'` |
| **`c7_sens16_gptq_d05`** | **`with_bos`** | `[1, 7325, 10944, 12062, 856]` | **5,017** | **0.0000** | `4.19` | `' a'` (`0.1402`) | **No** | `0.828` | `' a field of computer science that aims to create systems capable of performing tasks that typically'` |
| **`c7_m1_gptq_64`** | **`with_bos`** | `[1, 7325, 10944, 12062, 856]` | **5,150** | **0.0000** | `4.09` | `' a'` (`0.1364`) | **No** | `0.547` | `' a field of computer science that aims to create intelligent machines that can think and learn'` |

### Broader 25-Prompt Evidence (`no_bos` Corrupts Even Exact BF16)
Across the 25 prompts under `no_bos`, **even Exact BF16 collapsed into degenerate repetition** on multiple natural-text prompts:
- `"Liquid AI creates"` → `' new new old old old old old old old old...'` (`with_bos`: `' foundation models with custom-designed...'`)
- `"Photosynthesis is the biological process by which plants"` → `' is is is is is is is is...'` (`with_bos`: `', algae, and some bacteria convert light e...'`)
- `"In quantum mechanics, the Heisenberg uncertainty principle states that"` → `' that that that that that that that...'` (`with_bos`: `' certain pairs of physical properties cann...'`)
- `"In operating systems, virtual memory allows processes to"` → `' be be be be be be be be...'` (`with_bos`: `' use more memory than is physically availa...'`)

## 4. Root-Cause Classification

- **Primary Root Cause:** **Genuine pre-existing tokenizer/API defect** in `src/server/mod.rs::tokenize_prompt` (used by `/v1/completions` and `/api/generate`). `models/LFM2.5-1.2B-Instruct/tokenizer_config.json` explicitly configures `"add_bos_token": true` (`<|startoftext|>`, ID `1`), and `Lfm2Tokenizer::encode_chat_prompt` / `encode_user_prompt` both prepend `<|startoftext|>`. However, `tokenize_prompt` called raw `encode_text(&prompt)` (`add_special_tokens = false`), stripping LFM2.5's mandatory position-0 BOS attention sink.
- **Secondary Interaction:** Without BOS, Exact BF16 already placed EOS at rank #3 (`13.2%`, logit `15.81` vs top-1 `15.87%`) while producing broken repetition. Normal `~0.8`-logit quantization perturbation in W4A16 GPTQ tipped that already-corrupted distribution from rank #3 to rank #1 (`21.1%`).
- **Ruled Out:** Not a precision-dispatch defect, not a prefill-to-decode state-transition defect, and not an inherent GPTQ limitation on properly tokenized prompts.

## 5. Remediation & Verification

- Added `Lfm2Tokenizer::encode_completion_prompt(&self, prompt: &str)` in `src/tokenizer.rs` (prepends `<|startoftext|>` unless `prompt` already starts with `<|startoftext|>`, matching `tokenizer_config.json: add_bos_token = true`, while preserving raw `encode_text` for corpus utilities).
- Wired `src/server/mod.rs::tokenize_prompt` to call `tokenizer.encode_completion_prompt(&prompt)`.
- Added CPU regression unit test `tokenizer::tests::encode_completion_prompt_prepends_single_bos` (`PASS`).
- **Post-fix Live HTTP Verification (`/api/generate`, 25 prompts across all 6 policies, `m60_downstream_quality_results.json`):**
  - `exact_bf16`, `default_fp8`, `c7_q1_gptq_16_d05`, `c7_sens16_gptq_d05`, `rtn_q1_baseline`, `c7_m1_gptq_64`: **`0/25` immediate EOS** and **`25/25` (100%) coherent non-empty completions** on every single policy, including `"Artificial intelligence is"` (and `test_all_endpoints.py` passes 100% on both Default FP8 and `c7_q1_gptq_16_d05`).
