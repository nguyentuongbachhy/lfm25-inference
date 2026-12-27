#!/usr/bin/env python3
"""M60.4 Independent Downstream Quality Evaluation Suite (pure stdlib, paired per-sample stats)."""
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import pathlib
import random
import re
import resource
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

DATA_DIR = pathlib.Path("target/m60_datasets")
OUT_DIR = pathlib.Path("docs/campaign_vii/m60")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BIN = "target/release/lfm25-inference"
PROFILE = "docs/serving/m35-adaptive-hardware-ps16.cost-model.json"
PORT = 18960
URL = f"http://127.0.0.1:{PORT}"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

ARMS = [
    ("exact_bf16", [BIN, "--bf16"]),
    ("default_fp8", [BIN]),
    (
        "c7_q1_gptq_16_d05",
        [BIN, "--w4-policy", "docs/campaign_vii/policies/c7_q1_gptq_16_d05.json", "--w4-residency", "compressed"],
    ),
    (
        "c7_sens16_gptq_d05",
        [BIN, "--w4-policy", "docs/campaign_vii/policies/c7_sens16_gptq_d05.json", "--w4-residency", "compressed"],
    ),
    (
        "rtn_q1_baseline",
        [BIN, "--w4-policy", "docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json", "--w4-residency", "compressed"],
    ),
    (
        "c7_m1_gptq_64",
        [BIN, "--w4-policy", "docs/campaign_vii/policies/c7_m1_gptq_64.json", "--w4-residency", "compressed"],
    ),
]


@contextlib.contextmanager
def serve(arm_name: str, base_cmd: list[str]):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))
    log_path = pathlib.Path("target/m60_datasets") / f"server_{arm_name}.log"
    cmd = [*base_cmd, "--serve", f"127.0.0.1:{PORT}", "--hardware-profile", PROFILE]
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=log)
        try:
            for _ in range(450):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server {arm_name} exited early; see {log_path}")
                try:
                    with OPENER.open(f"{URL}/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(0.2)
            else:
                raise RuntimeError(f"Server {arm_name} startup timeout")
            yield proc
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def post_json(path: str, payload: dict, timeout: int = 90) -> tuple[int, dict]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{URL}{path}", data=raw, headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:
            body = {"error": str(exc)}
        return exc.code, body


def chat(prompt: str, max_tokens: int, system: str | None = None, response_format: dict | None = None) -> tuple[int, str, dict]:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    body = {
        "model": "LFM2.5-1.2B-Instruct",
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if response_format is not None:
        body["response_format"] = response_format
    status, data = post_json("/v1/chat/completions", body)
    if status != 200:
        return status, "", data
    text = data["choices"][0]["message"]["content"]
    return status, text, data


def parse_mcq(text: str) -> int:
    s = text.strip()
    m = re.search(r"(?:answer|đáp án|réponse|antwort|respuesta|答案)\s*[:：islà]*\s*\(?([A-D])\)?\b", s, re.I)
    if m:
        return "ABCD".index(m.group(1).upper())
    m = re.match(r"^\s*\(?([A-D])\)?(?:[\.\)\:\s]|$)", s)
    if m:
        return "ABCD".index(m.group(1).upper())
    m = re.search(r"\b([A-D])\b", s)
    if m:
        return "ABCD".index(m.group(1).upper())
    return -1


def eval_mcq_set(samples: list[dict], kind: str) -> list[int]:
    def run_one(item: dict) -> int:
        letters = ["A", "B", "C", "D"]
        opts = "\n".join(f"{letters[i]}. {item['choices'][i]}" for i in range(4))
        if kind == "mmlu":
            prompt = (
                f"Subject: {item['subject']}\n"
                f"Question: {item['question']}\n{opts}\n\n"
                "Answer with a single letter (A, B, C, or D) only."
            )
        else:
            prompt = (
                f"Passage:\n{item['passage']}\n\n"
                f"Question: {item['question']}\n{opts}\n\n"
                "Answer with a single letter (A, B, C, or D) only."
            )
        st, text, _ = chat(prompt, max_tokens=12)
        if st != 200:
            return 0
        return 1 if parse_mcq(text) == item["answer"] else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(run_one, samples))


def parse_gsm8k_number(text: str) -> str:
    m = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        val = m.group(1).replace(",", "").strip()
    else:
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
        val = nums[-1].replace(",", "").strip() if nums else ""
    try:
        f = float(val)
        if abs(f - round(f)) < 1e-6:
            return str(int(round(f)))
        return f"{f:.6f}".rstrip("0").rstrip(".")
    except Exception:
        return val


def eval_gsm8k(samples: list[dict]) -> list[int]:
    def run_one(item: dict) -> int:
        prompt = (
            f"Solve the following math problem step by step. "
            f"End your response with '#### <final_number>'.\n\n{item['question']}"
        )
        st, text, _ = chat(prompt, max_tokens=384)
        if st != 200:
            return 0
        pred = parse_gsm8k_number(text)
        gold = parse_gsm8k_number(item["gold"])
        return 1 if pred == gold and gold != "" else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(run_one, samples))


def extract_python_code(prompt_sig: str, response: str, entry_point: str) -> str:
    # Prefer fenced python block if present
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", response, re.S)
    code = blocks[0] if blocks else response
    if f"def {entry_point}" in code:
        # Ensure imports from prompt_sig are available
        header_lines = []
        for ln in prompt_sig.splitlines():
            if ln.startswith(("from ", "import ")):
                header_lines.append(ln)
        prefix = "\n".join(header_lines) + "\n" if header_lines else ""
        return prefix + code
    # Treat as function body completion
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        code = "\n".join(("    " + ln if ln.strip() else "") for ln in lines)
    return prompt_sig + "\n" + code


def run_humaneval_sandbox(full_code: str, test_code: str, entry_point: str) -> int:
    harness = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"

    def set_limits():
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))

    with tempfile.TemporaryDirectory(prefix="m60_he_") as tmpdir:
        script_path = pathlib.Path(tmpdir) / "solution.py"
        script_path.write_text(harness, encoding="utf-8")
        try:
            res = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                env={"PATH": "/usr/bin:/bin", "HOME": tmpdir, "TMPDIR": tmpdir},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4.0,
                preexec_fn=set_limits,
            )
            return 1 if res.returncode == 0 else 0
        except Exception:
            return 0


def eval_humaneval(samples: list[dict]) -> list[int]:
    def gen_one(item: dict) -> tuple[dict, str]:
        prompt = (
            "Complete the following Python function. Return only valid Python code inside a ```python``` block.\n\n"
            f"```python\n{item['prompt']}```"
        )
        st, text, _ = chat(prompt, max_tokens=384)
        return item, text if st == 200 else ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        generated = list(pool.map(gen_one, samples))

    scores = []
    for item, resp in generated:
        if not resp:
            scores.append(0)
            continue
        code = extract_python_code(item["prompt"], resp, item["entry_point"])
        scores.append(run_humaneval_sandbox(code, item["test"], item["entry_point"]))
    return scores


def check_ifeval_instruction(inst_id: str, kw: dict, response: str, prompt: str) -> bool | None:
    text = response.strip()
    words = re.findall(r"\b[\w'-]+\b", text)
    sentences = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text) if s.strip()]
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    def cmp_rel(actual: int, target: int, rel: str) -> bool:
        if rel == "at least":
            return actual >= target
        if rel == "less than":
            return actual < target
        if rel == "at most":
            return actual <= target
        return actual == target

    if inst_id == "punctuation:no_comma":
        return "," not in text
    if inst_id == "length_constraints:number_words":
        return cmp_rel(len(words), int(kw["num_words"]), kw.get("relation", "at least"))
    if inst_id == "length_constraints:number_sentences":
        return cmp_rel(len(sentences), int(kw["num_sentences"]), kw.get("relation", "at least"))
    if inst_id == "length_constraints:number_paragraphs":
        if "***" in text:
            p_list = [p.strip() for p in text.split("***") if p.strip()]
        else:
            p_list = paras
        return len(p_list) == int(kw["num_paragraphs"])
    if inst_id == "length_constraints:nth_paragraph_first_word":
        n_p = int(kw["num_paragraphs"])
        nth = int(kw["nth_paragraph"])
        fw = str(kw["first_word"]).lower()
        if len(paras) != n_p or nth < 1 or nth > len(paras):
            return False
        m = re.match(r"^\W*([\w'-]+)", paras[nth - 1])
        return bool(m and m.group(1).lower() == fw)
    if inst_id == "keywords:existence":
        low = text.lower()
        return all(str(k).lower() in low for k in (kw.get("keywords") or []))
    if inst_id == "keywords:forbidden_words":
        low = text.lower()
        return all(not re.search(rf"\b{re.escape(str(k).lower())}\b", low) for k in (kw.get("forbidden_words") or []))
    if inst_id == "keywords:frequency":
        cnt = len(re.findall(rf"\b{re.escape(str(kw['keyword']).lower())}\b", text.lower()))
        return cmp_rel(cnt, int(kw["frequency"]), kw.get("relation", "at least"))
    if inst_id == "keywords:letter_frequency":
        cnt = text.lower().count(str(kw["letter"]).lower())
        return cmp_rel(cnt, int(kw["let_frequency"]), kw.get("let_relation", "at least"))
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*(?:\*|-|•)\s+", text)
        return len(bullets) == int(kw["num_bullets"])
    if inst_id == "detectable_format:json_format":
        cand = text
        m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
        if m:
            cand = m.group(1).strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:number_highlighted_sections":
        cnt = len(re.findall(r"\*[^*\n]+\*", text))
        return cnt >= int(kw["num_highlights"])
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", text))
    if inst_id == "detectable_format:constrained_response":
        return text in ("My answer is yes.", "My answer is no.", "My answer is maybe.")
    if inst_id == "detectable_format:multiple_sections":
        spl = str(kw.get("section_spliter", "Section"))
        cnt = len(re.findall(rf"\b{re.escape(spl)}\s*\d+", text, re.I))
        return cnt >= int(kw["num_sections"])
    if inst_id == "change_case:english_capital":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.isupper() for c in alpha)
    if inst_id == "change_case:english_lowercase":
        alpha = [c for c in text if c.isalpha()]
        return bool(alpha) and all(c.islower() for c in alpha)
    if inst_id == "change_case:capital_word_frequency":
        caps = [w for w in words if w.isalpha() and w.isupper() and len(w) >= 1]
        return cmp_rel(len(caps), int(kw["capital_frequency"]), kw.get("capital_relation", "at least"))
    if inst_id == "startend:end_checker":
        return text.rstrip().lower().endswith(str(kw["end_phrase"]).strip().lower())
    if inst_id == "startend:quotation":
        return len(text) >= 2 and text[0] == '"' and text[-1] == '"'
    if inst_id == "combination:repeat_prompt":
        req_p = str(kw["prompt_to_repeat"]).strip().lower()
        return text.lower().startswith(req_p)
    if inst_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0] != parts[1]
    if inst_id == "detectable_content:number_placeholders":
        cnt = len(re.findall(r"\[[^\[\]\n]+\]", text))
        return cnt >= int(kw["num_placeholders"])
    if inst_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).lower()
        return marker in text.lower()
    return None


def eval_ifeval(samples: list[dict]) -> dict:
    def gen_one(item: dict) -> tuple[dict, str]:
        st, text, _ = chat(item["prompt"], max_tokens=384)
        return item, text if st == 200 else ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        generated = list(pool.map(gen_one, samples))

    prompt_scores = []
    inst_total = inst_verified = inst_passed = 0
    unsupported = set()
    for item, resp in generated:
        all_ok = True
        any_ver = False
        for iid, kw in zip(item["instruction_id_list"], item["kwargs"], strict=True):
            inst_total += 1
            res = check_ifeval_instruction(iid, kw or {}, resp, item["prompt"])
            if res is None:
                unsupported.add(iid)
            else:
                any_ver = True
                inst_verified += 1
                if res:
                    inst_passed += 1
                else:
                    all_ok = False
        prompt_scores.append(1 if (any_ver and all_ok) else 0)
    return {
        "prompt_scores": prompt_scores,
        "inst_total": inst_total,
        "inst_verified": inst_verified,
        "inst_passed": inst_passed,
        "unsupported_ids": sorted(unsupported),
    }


def eval_raw_http(samples: list[dict]) -> dict:
    results = []
    for item in samples:
        st, data = post_json(
            "/api/generate",
            {
                "model": "LFM2.5-1.2B-Instruct",
                "prompt": item["prompt"],
                "stream": False,
                "options": {"num_predict": 24, "temperature": 0.0},
            },
        )
        resp = data.get("response", "") if st == 200 else ""
        ev_cnt = data.get("eval_count", 0) if st == 200 else 0
        results.append(
            {
                "id": item["id"],
                "status": st,
                "eval_count": ev_cnt,
                "immediate_eos": (st == 200 and ev_cnt == 0 and resp == ""),
                "non_empty": (st == 200 and len(resp.strip()) > 0),
                "response_preview": resp[:120],
            }
        )
    return {
        "immediate_eos_count": sum(1 for r in results if r["immediate_eos"]),
        "non_empty_scores": [1 if r["non_empty"] else 0 for r in results],
        "rows": results,
    }


def eval_structured_json(samples: list[dict]) -> dict:
    schema_scores = []
    factual_scores = []
    for item in samples:
        rf = {
            "type": "json_schema",
            "json_schema": {"name": item["id"], "strict": True, "schema": item["schema"]},
        }
        st, text, _ = chat(item["prompt"], max_tokens=96, response_format=rf)
        if st != 200:
            schema_scores.append(0)
            factual_scores.append(0)
            continue
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "properties" in obj and not any(k in obj for k in item["schema"].get("required", [])):
                obj = obj["properties"]
            ok_schema = isinstance(obj, dict) and all(k in obj for k in item["schema"].get("required", []))
        except Exception:
            obj = None
            ok_schema = False
        schema_scores.append(1 if ok_schema else 0)
        ok_fact = ok_schema
        if ok_fact and isinstance(obj, dict):
            for k, v in item.get("check_exact", {}).items():
                if obj.get(k) != v:
                    ok_fact = False
            for k, sub in item.get("check_contains", {}).items():
                if sub.lower() not in str(obj.get(k, "")).lower():
                    ok_fact = False
            for k in item.get("check_nonempty", []):
                val = obj.get(k)
                if not val:
                    ok_fact = False
        factual_scores.append(1 if ok_fact else 0)
    return {"schema_scores": schema_scores, "factual_scores": factual_scores}


def paired_bootstrap_binary(cand: list[int], ref: list[int], n_boot: int = 10000, seed: int = 20261227) -> dict:
    assert len(cand) == len(ref) and len(cand) > 0
    n = len(cand)
    diffs = [c - r for c, r in zip(cand, ref)]
    n10 = sum(1 for c, r in zip(cand, ref) if c == 1 and r == 0)
    n01 = sum(1 for c, r in zip(cand, ref) if c == 0 and r == 1)
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {
        "cand_rate": sum(cand) / n,
        "ref_rate": sum(ref) / n,
        "delta_pp": obs * 100.0,
        "ci95_lo_pp": lo * 100.0,
        "ci95_hi_pp": hi * 100.0,
        "n": n,
        "discordant_cand1_ref0": n10,
        "discordant_cand0_ref1": n01,
    }


def main():
    mmlu = json.loads((DATA_DIR / "mmlu_subset_200.json").read_text())["samples"]
    gsm8k = json.loads((DATA_DIR / "gsm8k_subset_100.json").read_text())["samples"]
    humaneval = json.loads((DATA_DIR / "humaneval_full_164.json").read_text())["samples"]
    ifeval = json.loads((DATA_DIR / "ifeval_subset_100.json").read_text())["samples"]
    vie = json.loads((DATA_DIR / "belebele_vie_100.json").read_text())["samples"]
    multi = json.loads((DATA_DIR / "belebele_multi_160.json").read_text())["samples"]
    raw_c = json.loads((DATA_DIR / "raw_completion_25.json").read_text())["samples"]
    struct_j = json.loads((DATA_DIR / "structured_json_20.json").read_text())["samples"]

    bin_sha = hashlib.sha256(pathlib.Path(BIN).read_bytes()).hexdigest()
    per_arm = {}

    for arm_name, cmd in ARMS:
        t0 = time.perf_counter()
        print(f"\n=== Evaluating {arm_name} ===", flush=True)
        with serve(arm_name, cmd):
            s_mmlu = eval_mcq_set(mmlu, "mmlu")
            print(f"  MMLU(200):        {sum(s_mmlu)}/{len(s_mmlu)} ({sum(s_mmlu)/len(s_mmlu)*100:.1f}%)", flush=True)
            s_gsm = eval_gsm8k(gsm8k)
            print(f"  GSM8K(100):       {sum(s_gsm)}/{len(s_gsm)} ({sum(s_gsm)/len(s_gsm)*100:.1f}%)", flush=True)
            s_he = eval_humaneval(humaneval)
            print(f"  HumanEval(164):   {sum(s_he)}/{len(s_he)} ({sum(s_he)/len(s_he)*100:.1f}%)", flush=True)
            r_if = eval_ifeval(ifeval)
            s_if = r_if["prompt_scores"]
            print(f"  IFEval(100):      prompt {sum(s_if)}/{len(s_if)} ({sum(s_if)/len(s_if)*100:.1f}%), inst {r_if['inst_passed']}/{r_if['inst_verified']} (tot {r_if['inst_total']}, unsup {r_if['unsupported_ids']})", flush=True)
            s_vie = eval_mcq_set(vie, "belebele")
            print(f"  Belebele-VI(100): {sum(s_vie)}/{len(s_vie)} ({sum(s_vie)/len(s_vie)*100:.1f}%)", flush=True)
            s_mul = eval_mcq_set(multi, "belebele")
            print(f"  Belebele-ML(160): {sum(s_mul)}/{len(s_mul)} ({sum(s_mul)/len(s_mul)*100:.1f}%)", flush=True)
            r_raw = eval_raw_http(raw_c)
            print(f"  Raw-HTTP(25):     imm_eos={r_raw['immediate_eos_count']}/25 non_empty={sum(r_raw['non_empty_scores'])}/25", flush=True)
            r_st = eval_structured_json(struct_j)
            print(f"  StructJSON(20):   schema={sum(r_st['schema_scores'])}/20 factual={sum(r_st['factual_scores'])}/20", flush=True)

        per_arm[arm_name] = {
            "wall_s": round(time.perf_counter() - t0, 2),
            "mmlu_200": s_mmlu,
            "gsm8k_100": s_gsm,
            "humaneval_164": s_he,
            "ifeval_100": s_if,
            "ifeval_meta": {k: v for k, v in r_if.items() if k != "prompt_scores"},
            "belebele_vie_100": s_vie,
            "belebele_multi_160": s_mul,
            "raw_http_non_empty_25": r_raw["non_empty_scores"],
            "raw_http_immediate_eos": r_raw["immediate_eos_count"],
            "raw_http_rows": r_raw["rows"],
            "structured_schema_20": r_st["schema_scores"],
            "structured_factual_20": r_st["factual_scores"],
        }
        # Checkpoint after every arm
        (OUT_DIR / "m60_downstream_quality_results.json").write_text(
            json.dumps({"binary_sha256": bin_sha, "per_arm": per_arm}, indent=2) + "\n"
        )

    # Compute paired comparisons vs exact_bf16 and default_fp8
    binary_keys = [
        "mmlu_200",
        "gsm8k_100",
        "humaneval_164",
        "ifeval_100",
        "belebele_vie_100",
        "belebele_multi_160",
        "raw_http_non_empty_25",
        "structured_schema_20",
        "structured_factual_20",
    ]
    summary = {}
    for arm_name in per_arm:
        arm_sum = {"wall_s": per_arm[arm_name]["wall_s"], "raw_http_immediate_eos": per_arm[arm_name]["raw_http_immediate_eos"], "scores": {}, "vs_bf16": {}, "vs_fp8": {}}
        for k in binary_keys:
            xs = per_arm[arm_name][k]
            arm_sum["scores"][k] = {"passed": sum(xs), "total": len(xs), "pct": round(100.0 * sum(xs) / len(xs), 2)}
            arm_sum["vs_bf16"][k] = paired_bootstrap_binary(xs, per_arm["exact_bf16"][k])
            arm_sum["vs_fp8"][k] = paired_bootstrap_binary(xs, per_arm["default_fp8"][k])
        summary[arm_name] = arm_sum

    # Merge WikiText-2 native PPL results if present
    wt_path = OUT_DIR / "m60_wikitext2_ppl.json"
    wt_data = json.loads(wt_path.read_text()) if wt_path.exists() else None

    final_doc = {
        "binary_path": BIN,
        "binary_sha256": bin_sha,
        "dataset_manifest": json.loads((DATA_DIR / "manifest.json").read_text()),
        "wikitext2_ppl": wt_data,
        "summary": summary,
        "per_arm_raw_http": {k: per_arm[k]["raw_http_rows"] for k in per_arm},
        "ifeval_meta": {k: per_arm[k]["ifeval_meta"] for k in per_arm},
    }
    (OUT_DIR / "m60_downstream_quality_results.json").write_text(json.dumps(final_doc, indent=2) + "\n")
    print("\n=== M60.4 DOWNSTREAM SUMMARY COMPLETE ===")


if __name__ == "__main__":
    main()
