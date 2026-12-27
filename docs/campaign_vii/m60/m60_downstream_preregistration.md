# M60.4 — Preregistered Independent Downstream Quality Evaluation Protocol

**Frozen prior to scoring any candidate model.**

## 1. Purpose & Scope

Campaign VII's M55 Holdout D and M59 Confirmation E verified strict teacher-forced diagnostic quality across 4K+ synthetic/curated sequences, needle retrieval, and 4 JSON prompts. Those diagnostic gates do not by themselves establish general downstream model capability. M60.4 evaluates all locked candidates on an independently specified, multi-domain downstream suite sourced from official public benchmarks with verified permissive licenses.

> **Disclosure on Subset Sizes:** Full MMLU (14,042), GSM8K (1,319), IFEval (541), and Belebele (900/language) exceed practical single-laptop evaluation budgets across 6 precision configurations. Except for **HumanEval** (evaluated on the **complete 164/164 official test set**), we evaluate **deterministic, preregistered subsets** frozen below. Results on subsets must be reported with exact sample counts ($N$) and paired confidence intervals, and must never be described as full-benchmark scores. Unknown overlap with base-model pretraining data is not claimed to be zero; only separation from Campaign VI/VII calibration and policy-search corpora (`Cal_A`, `Dev_B`, `Reg_C`, `Hold_D`, `Conf_E`) is measured.

---

## 2. Locked Candidates & Comparators

All candidates are frozen before scoring; no damping, site assignment, or prompt tuning is permitted on M60.4 data:

| Arm | Role | Runtime Flags | Artifact SHA-256 |
|---|---|---|---|
| `exact_bf16` | Exact Reference | `--bf16` | N/A |
| `default_fp8` | Default Production Reference | *(default Campaign V FP8 decode + BF16 prefill)* | `docs/benchmarks/fp8/selected-policy.json` (`43a6dfa6...`) |
| `c7_q1_gptq_16_d05` | Primary GPTQ Candidate | `--w4-policy docs/campaign_vii/policies/c7_q1_gptq_16_d05.json --w4-residency compressed` | `efa60620538753231cc726592ba4b162fd2a61a445d8fd679a2f88b92f90b4be` |
| `c7_sens16_gptq_d05` | Alternative Conservative GPTQ Candidate | `--w4-policy docs/campaign_vii/policies/c7_sens16_gptq_d05.json --w4-residency compressed` | `27071d28be8970998d0c920015afb88fed341b03455d7e7f2f856712897d3943` |
| `rtn_q1_baseline` | Diagnostic Comparator (Campaign VI RTN) | `--w4-policy docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json --w4-residency compressed` | On-the-fly RTN |
| `c7_m1_gptq_64` | Diagnostic Comparator (Experimental Aggressive) | `--w4-policy docs/campaign_vii/policies/c7_m1_gptq_64.json --w4-residency compressed` | `8661e6afc5be997f94ae6030f418083f110ff7c0ca73bc2151b1c6839133a3c5` |

*Note on `c7_sens15_lmw4_d05`*: Excluded from downstream promotion candidates because it failed Holdout D `prefill_fullseq worst_seq_ppl_delta_pct = +8.31% > +8.0%` and was excluded from Confirmation Set E; remains classified `experimental_quality_tradeoff`.

---

## 3. Frozen Dataset Manifest & Corpus Separation

All subsets were fetched deterministically on `2026-12-27T12:56:04Z` via `scripts/m60_fetch_and_freeze_datasets.py` and frozen under `target/m60_datasets/` (gitignored):

| Domain | Official Source | License | Subset / Total | Frozen File SHA-256 | 10-Word Shingle Overlap (`Cal_A / Dev_B / Reg_C / Hold_D / Conf_E`) |
|---|---|---|---|---|---|
| Language Modeling | `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test`) | CC-BY-SA-3.0 | 48 passages (~12K scored tok) / 4,358 lines | `5512af6891b51198430f0c2b7e10cc9576fc9bf82f1af720fd93ec2559a0572c` | `0 / 0 / 0 / 0 / 0` |
| General Knowledge | `cais/mmlu` (`all`, `test`) | MIT | 200 stratified (19 subjects) / 14,042 | `5b9a5c77cfc40596392f23976825b67e8297053a060e4033b271572c6f7df03d` | `0 / 0 / 0 / 0 / 0` |
| Math Reasoning | `openai/gsm8k` (`main`, `test`) | MIT | 100 (`row_idx 0..99`) / 1,319 | `fa06fadff2b25029eb2465b8e168caf5cc5cb092760e37aafffd8a75c72733e9` | `0 / 0 / 0 / 0 / 0` |
| Code Generation | `openai/openai_humaneval` (`test`) | MIT | **164 / 164 (Full Official)** | `1135db9dd3538dd168a3511664eca37a80d6e39a17811da606f9c39e5ce8a775` | `1* / 0 / 0 / 0 / 0` |
| Instruction Following | `google/IFEval` (`train`) | Apache-2.0 | 100 (`row_idx 0..99`) / 541 | `18ab79d1faf6b844df4eeef89d41a60434ea9fc86cf4cdaff7d056d4ab072bf9` | `0 / 0 / 0 / 0 / 0` |
| Vietnamese Reading Comp. | `facebook/belebele` (`vie_Latn`, `test`) | CC-BY-SA-4.0 | 100 (`row_idx 0..99`) / 900 | `6e81047f48b3725291a5615ad7c662d71d07bc011b7da5d5075f11c24a9d4218` | `0 / 0 / 0 / 0 / 0` |
| Multilingual Reading Comp. | `facebook/belebele` (`fra/deu/spa/zho`, `test`) | CC-BY-SA-4.0 | 160 (40 × 4 langs) / 3,600 | `0a5e848177c4edda2819efbf75c6b95f44e9aff7e33d5e732daf0eb63db6b4e7` | `0 / 0 / 0 / 0 / 0` |
| Raw Completion | Preregistered M60.5 set | Original (MIT) | 25 prompts (incl. M58 repro) | `64c04318ba93c1cbac02f3764604e8254995da15baf19a04161661bc639d8bcd` | `0 / 0 / 0 / 0 / 0` |
| Structured Output | Preregistered JSON Schema set | Original (MIT) | 20 schema-constrained prompts | `37ac924b04f05d1938eb5034c1324c5b8ed24abda61e1fd11b562de9f69d225a` | `0 / 0 / 0 / 0 / 0` |

*\*Single incidental Python docstring/signature shingle match between HumanEval and `Cal_A`; zero overlap with `Dev_B`, `Reg_C`, `Hold_D`, or `Conf_E`.*

---

## 4. Frozen Prompt Templates, Decoding Parameters & Scoring Methods

All HTTP evaluations use `temperature=0.0` (greedy deterministic decoding) and identical prompt templates across all policies:

1. **WikiText-2 PPL (native engine exact teacher-forced scoring)**:
   - Prefix length = 64 tokens; scored tokens = up to 256 tokens per passage (`<= 12,288` total scored tokens), `BOS` prepended (`id=1`), batched prefill+decode identical to M47/M55/M59 harness. Reports exact NLL, PPL, relative PPL Δ vs BF16, mean KL, p95 KL, top-1 agreement, and top-5 overlap.
2. **MMLU (200) & Belebele Vietnamese (100) & Belebele Multilingual (160)**:
   - Chat prompt (`/v1/chat/completions`, `max_tokens=16`, `temperature=0.0`): instructs model to answer with a single letter `A`, `B`, `C`, or `D`. Scored by deterministic parser extracting the first standalone answer letter `A–D` (or explicit `Answer: X` match).
3. **GSM8K (100)**:
   - Chat prompt (`max_tokens=384`, `temperature=0.0`): step-by-step math solution ending with `#### <number>`. Scored by exact numeric match (parsing `#### <num>` or final number in response, normalized for commas/decimals).
4. **HumanEval (164/164, pass@1)**:
   - Chat prompt (`max_tokens=384`, `temperature=0.0`) supplying the exact function signature + docstring and requesting complete Python code. Code extracted cleanly from fenced block or body and executed in an **isolated, resource-bounded subprocess sandbox** (`RLIMIT_AS=512 MiB`, `RLIMIT_CPU=3 s`, `RLIMIT_FSIZE=1 MiB`, wall timeout `4 s`, empty temp cwd, stripped env, no network) against official `check(candidate)` tests.
5. **IFEval (100)**:
   - Chat prompt (`max_tokens=384`, `temperature=0.0`) with exact IFEval prompt text. Programmatically evaluates verifiable instruction checks (`instruction_id_list` + `kwargs`) supported by deterministic Python verifiers (strict prompt-level and instruction-level pass rates; unsupported verifier IDs, if any, are explicitly reported rather than silently treated as passing).
6. **Raw Completion (25)**:
   - Evaluated BOTH in native engine (exact first-token EOS logit/rank/prob + top-5 + 16-token greedy, comparing `no_bos` vs `with_bos`) AND live HTTP `/api/generate` (`max_tokens=24`, `temperature=0.0`). Tracks immediate-EOS rate (`completion_tokens == 0`) and non-empty coherent completion rate.
7. **Structured Output (20)**:
   - Live HTTP `/v1/chat/completions` with strict `response_format: {type: "json_schema", ...}` (`max_tokens=96`, `temperature=0.0`). Tracks (a) HTTP 200 valid JSON schema conformance rate and (b) factual field accuracy.

---

## 5. Preregistered Non-Inferiority Margins & Statistical Methodology

- **Statistical method**: Paired per-sample differences ($d_i = s_{\text{cand},i} - s_{\text{ref},i} \in \{-1, 0, +1\}$ for binary accuracy tasks; per-sequence $\Delta \text{NLL}_i$ for WikiText-2) with **10,000-resample paired percentile bootstrap 95% confidence intervals** (fixed seed `20261227`) and exact McNemar discordant counts $(n_{10}, n_{01})$.
- **Preregistered non-inferiority criteria (relative to Exact BF16 reference)**:
  - **WikiText-2 PPL**: relative PPL increase $\le +2.5\%$, mean KL $\le 0.025$, non-finite logits $= 0$.
  - **Binary accuracy benchmarks (MMLU, GSM8K, HumanEval, IFEval, Belebele Vie, Belebele Multi)**: point-estimate drop $\ge -3.0$ percentage points ($\Delta \ge -0.030$) vs Exact BF16 AND paired bootstrap 95% CI lower bound $\ge -6.0$ pp (reflecting finite-sample binomial SE of $\sim 1.5\text{–}3.0$ pp on $N=100\text{–}200$ paired discordant rates).
  - **Structured Output**: schema conformance rate $\ge 95\%$ (no more than 1 schema miss vs BF16) and factual accuracy drop $\ge -5.0$ pp.
  - **Raw Completion**: immediate-EOS rate delta vs BF16 $\le +4.0$ pp (at most 1 extra immediate EOS across 25 prompts) — any larger regression must be root-caused and classified accurately.
- **Promotion distinction**:
  - **Diagnostic Quality Accepted**: passes all 12/12 unchanged strict 4K criteria across M47 C, Holdout D, and Confirmation E.
  - **Downstream Quality Accepted**: additionally satisfies all preregistered M60.4 non-inferiority margins across all 9 domains (or explicitly retains conservative classification if any domain misses or is underpowered/inconclusive).
