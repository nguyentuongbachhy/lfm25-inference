#!/usr/bin/env python3
"""Fetch official licensed downstream benchmark subsets and freeze deterministic manifests for M60.4."""
import hashlib
import json
import pathlib
import re
import time
import urllib.parse
import urllib.request

OUT_DIR = pathlib.Path("target/m60_datasets")
OUT_DIR.mkdir(parents=True, exist_ok=True)
BASE = "https://datasets-server.huggingface.co/rows"


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> dict:
    qs = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    url = f"{BASE}?{qs}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "lfm25-m60-eval/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_paged(dataset: str, config: str, split: str, total_needed: int, stride: int = 1, start: int = 0):
    """Fetch deterministic rows via offset paging (max 100 rows/request)."""
    out = []
    if stride == 1:
        offset = start
        while len(out) < total_needed:
            chunk = min(100, total_needed - len(out))
            data = fetch_rows(dataset, config, split, offset, chunk)
            rows = data.get("rows", [])
            if not rows:
                break
            out.extend(rows)
            offset += len(rows)
            if len(rows) < chunk:
                break
        return out
    # Strided sampling across large datasets (e.g., MMLU 14042 rows): fetch blocks evenly spaced
    info = fetch_rows(dataset, config, split, 0, 1)
    total = info["num_rows_total"]
    step = max(1, total // total_needed)
    indices = [i * step for i in range(total_needed) if i * step < total]
    # Group nearby indices or fetch in 1-row/small batches? Better: fetch 20 contiguous blocks of 10 rows evenly spaced!
    return indices


def fetch_stratified_blocks(dataset: str, config: str, split: str, n_blocks: int, block_size: int):
    info = fetch_rows(dataset, config, split, 0, 1)
    total = info["num_rows_total"]
    stride = (total - block_size) // max(1, n_blocks - 1)
    rows = []
    for b in range(n_blocks):
        off = min(b * stride, max(0, total - block_size))
        data = fetch_rows(dataset, config, split, off, block_size)
        rows.extend(data.get("rows", []))
    return total, rows


def shingles(text: str, k: int = 10):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + k]) for i in range(max(0, len(words) - k + 1))}


def load_existing_shingles():
    existing = {}
    files = [
        ("Cal_A", "docs/campaign_vii/m54_calibration_corpus.json"),
        ("Dev_B", "docs/campaign_vi/m41_datasets.json"),
        ("Reg_C", "docs/campaign_vi/m47_independent_4k_corpus.json"),
        ("Hold_D", "docs/campaign_vii/m54_final_holdout_4k_corpus.json"),
        ("Conf_E", "docs/campaign_vii/m59_holdout_e.json"),
    ]
    for tag, path in files:
        p = pathlib.Path(path)
        if not p.exists():
            continue
        obj = json.loads(p.read_text())
        texts = []
        if isinstance(obj, dict):
            for key in ("sequences", "dev_validation_split", "calibration_split"):
                for item in obj.get(key, []):
                    if isinstance(item, dict) and "text" in item:
                        texts.append(item["text"])
        s = set()
        for t in texts:
            s |= shingles(t)
        existing[tag] = s
    return existing


def save_json(name: str, payload: dict) -> dict:
    path = OUT_DIR / f"{name}.json"
    raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    return {"path": str(path), "bytes": len(raw), "sha256": sha}


def main():
    manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "benchmarks": {}}
    existing_shingles = load_existing_shingles()

    # 1. WikiText-2-raw-v1 test split (first 2,000 lines -> concatenate articles -> 48 non-empty ~300-word passages)
    print("Fetching WikiText-2 test...", flush=True)
    wt_rows = fetch_paged("Salesforce/wikitext", "wikitext-2-raw-v1", "test", 2000)
    articles = []
    cur = []
    for r in wt_rows:
        line = r["row"]["text"]
        if re.match(r"^\s*=\s+[^=]+\s+=\s*$", line) and cur:
            joined = "".join(cur).strip()
            if len(joined.split()) >= 220:
                articles.append(joined)
            cur = [line]
        else:
            cur.append(line)
    if cur:
        joined = "".join(cur).strip()
        if len(joined.split()) >= 220:
            articles.append(joined)
    # Chunk articles into deterministic 48 sequences (~320 words each)
    wt_seqs = []
    for idx, art in enumerate(articles):
        words = art.split()
        for off in range(0, len(words) - 220, 320):
            chunk = " ".join(words[off : off + 360])
            wt_seqs.append({"id": f"wt2_test_{len(wt_seqs):03d}", "domain": "wikitext2", "article_idx": idx, "text": chunk})
            if len(wt_seqs) >= 48:
                break
        if len(wt_seqs) >= 48:
            break
    wt_payload = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "split": "test",
        "license": "CC-BY-SA-3.0",
        "num_sequences": len(wt_seqs),
        "sequences": wt_seqs,
    }
    wt_meta = save_json("wikitext2_subset", wt_payload)
    wt_sh = set().union(*(shingles(x["text"]) for x in wt_seqs))
    wt_meta["overlap_10word"] = {k: len(wt_sh & v) for k, v in existing_shingles.items()}
    wt_meta["count"] = len(wt_seqs)
    manifest["benchmarks"]["wikitext2"] = wt_meta
    print("  WikiText-2:", wt_meta["count"], "seqs, overlap:", wt_meta["overlap_10word"], flush=True)

    # 2. MMLU (cais/mmlu all/test): 200 questions via 20 evenly spaced blocks of 10 across 14,042 rows
    print("Fetching MMLU test (200 stratified)...", flush=True)
    mmlu_total, mmlu_rows = fetch_stratified_blocks("cais/mmlu", "all", "test", 20, 10)
    mmlu_items = [
        {
            "row_idx": r["row_idx"],
            "subject": r["row"]["subject"],
            "question": r["row"]["question"],
            "choices": r["row"]["choices"],
            "answer": r["row"]["answer"],
        }
        for r in mmlu_rows
    ]
    mmlu_meta = save_json(
        "mmlu_subset_200",
        {
            "dataset": "cais/mmlu",
            "config": "all",
            "split": "test",
            "license": "MIT",
            "total_split_rows": mmlu_total,
            "num_samples": len(mmlu_items),
            "unique_subjects": len({x["subject"] for x in mmlu_items}),
            "samples": mmlu_items,
        },
    )
    mmlu_sh = set().union(*(shingles(x["question"]) for x in mmlu_items))
    mmlu_meta["overlap_10word"] = {k: len(mmlu_sh & v) for k, v in existing_shingles.items()}
    mmlu_meta["count"] = len(mmlu_items)
    mmlu_meta["unique_subjects"] = len({x["subject"] for x in mmlu_items})
    manifest["benchmarks"]["mmlu"] = mmlu_meta
    print("  MMLU:", mmlu_meta["count"], "samples across", mmlu_meta["unique_subjects"], "subjects", flush=True)

    # 3. GSM8K (openai/gsm8k main/test): first 100 test problems
    print("Fetching GSM8K test (100)...", flush=True)
    gsm_rows = fetch_paged("openai/gsm8k", "main", "test", 100)
    gsm_items = []
    for r in gsm_rows:
        ans_text = r["row"]["answer"]
        m = re.search(r"####\s*([^\n]+)", ans_text)
        gold = m.group(1).strip().replace(",", "") if m else ""
        gsm_items.append({"row_idx": r["row_idx"], "question": r["row"]["question"], "gold": gold})
    gsm_meta = save_json(
        "gsm8k_subset_100",
        {
            "dataset": "openai/gsm8k",
            "config": "main",
            "split": "test",
            "license": "MIT",
            "total_split_rows": 1319,
            "num_samples": len(gsm_items),
            "samples": gsm_items,
        },
    )
    gsm_sh = set().union(*(shingles(x["question"]) for x in gsm_items))
    gsm_meta["overlap_10word"] = {k: len(gsm_sh & v) for k, v in existing_shingles.items()}
    gsm_meta["count"] = len(gsm_items)
    manifest["benchmarks"]["gsm8k"] = gsm_meta
    print("  GSM8K:", gsm_meta["count"], "samples", flush=True)

    # 4. HumanEval (openai/openai_humaneval test): ALL 164 official tasks
    print("Fetching HumanEval full test (164)...", flush=True)
    he_rows = fetch_paged("openai/openai_humaneval", "openai_humaneval", "test", 164)
    he_items = [
        {
            "row_idx": r["row_idx"],
            "task_id": r["row"]["task_id"],
            "prompt": r["row"]["prompt"],
            "entry_point": r["row"]["entry_point"],
            "test": r["row"]["test"],
        }
        for r in he_rows
    ]
    he_meta = save_json(
        "humaneval_full_164",
        {
            "dataset": "openai/openai_humaneval",
            "config": "openai_humaneval",
            "split": "test",
            "license": "MIT",
            "total_split_rows": 164,
            "num_samples": len(he_items),
            "samples": he_items,
        },
    )
    he_sh = set().union(*(shingles(x["prompt"]) for x in he_items))
    he_meta["overlap_10word"] = {k: len(he_sh & v) for k, v in existing_shingles.items()}
    he_meta["count"] = len(he_items)
    manifest["benchmarks"]["humaneval"] = he_meta
    print("  HumanEval:", he_meta["count"], "samples (FULL official set)", flush=True)

    # 5. IFEval (google/IFEval train): first 100 verifiable prompts
    print("Fetching IFEval (100)...", flush=True)
    if_rows = fetch_paged("google/IFEval", "default", "train", 100)
    if_items = [
        {
            "row_idx": r["row_idx"],
            "key": r["row"]["key"],
            "prompt": r["row"]["prompt"],
            "instruction_id_list": r["row"]["instruction_id_list"],
            "kwargs": r["row"]["kwargs"],
        }
        for r in if_rows
    ]
    if_meta = save_json(
        "ifeval_subset_100",
        {
            "dataset": "google/IFEval",
            "config": "default",
            "split": "train",
            "license": "Apache-2.0",
            "total_split_rows": 541,
            "num_samples": len(if_items),
            "samples": if_items,
        },
    )
    if_sh = set().union(*(shingles(x["prompt"]) for x in if_items))
    if_meta["overlap_10word"] = {k: len(if_sh & v) for k, v in existing_shingles.items()}
    if_meta["count"] = len(if_items)
    manifest["benchmarks"]["ifeval"] = if_meta
    print("  IFEval:", if_meta["count"], "samples", flush=True)

    # 6. Belebele Vietnamese (facebook/belebele vie_Latn/test): first 100 questions
    print("Fetching Belebele Vietnamese (100)...", flush=True)
    vie_rows = fetch_paged("facebook/belebele", "vie_Latn", "test", 100)
    vie_items = [
        {
            "row_idx": r["row_idx"],
            "link": r["row"]["link"],
            "question_number": r["row"]["question_number"],
            "passage": r["row"]["flores_passage"],
            "question": r["row"]["question"],
            "choices": [
                r["row"]["mc_answer1"],
                r["row"]["mc_answer2"],
                r["row"]["mc_answer3"],
                r["row"]["mc_answer4"],
            ],
            "answer": int(r["row"]["correct_answer_num"]) - 1,
        }
        for r in vie_rows
    ]
    vie_meta = save_json(
        "belebele_vie_100",
        {
            "dataset": "facebook/belebele",
            "config": "vie_Latn",
            "split": "test",
            "license": "CC-BY-SA-4.0",
            "total_split_rows": 900,
            "num_samples": len(vie_items),
            "samples": vie_items,
        },
    )
    vie_sh = set().union(*(shingles(x["passage"] + " " + x["question"]) for x in vie_items))
    vie_meta["overlap_10word"] = {k: len(vie_sh & v) for k, v in existing_shingles.items()}
    vie_meta["count"] = len(vie_items)
    manifest["benchmarks"]["belebele_vietnamese"] = vie_meta
    print("  Belebele Vietnamese:", vie_meta["count"], "samples", flush=True)

    # 7. Belebele Multilingual (fra_Latn, deu_Latn, spa_Latn, zho_Hans): 40 each = 160 questions
    print("Fetching Belebele Multilingual (4x40=160)...", flush=True)
    multi_items = []
    for cfg in ["fra_Latn", "deu_Latn", "spa_Latn", "zho_Hans"]:
        mrows = fetch_paged("facebook/belebele", cfg, "test", 40)
        for r in mrows:
            multi_items.append(
                {
                    "lang": cfg,
                    "row_idx": r["row_idx"],
                    "link": r["row"]["link"],
                    "passage": r["row"]["flores_passage"],
                    "question": r["row"]["question"],
                    "choices": [
                        r["row"]["mc_answer1"],
                        r["row"]["mc_answer2"],
                        r["row"]["mc_answer3"],
                        r["row"]["mc_answer4"],
                    ],
                    "answer": int(r["row"]["correct_answer_num"]) - 1,
                }
            )
    multi_meta = save_json(
        "belebele_multi_160",
        {
            "dataset": "facebook/belebele",
            "configs": ["fra_Latn", "deu_Latn", "spa_Latn", "zho_Hans"],
            "split": "test",
            "license": "CC-BY-SA-4.0",
            "total_split_rows_per_lang": 900,
            "num_samples": len(multi_items),
            "samples": multi_items,
        },
    )
    multi_sh = set().union(*(shingles(x["passage"] + " " + x["question"]) for x in multi_items))
    multi_meta["overlap_10word"] = {k: len(multi_sh & v) for k, v in existing_shingles.items()}
    multi_meta["count"] = len(multi_items)
    manifest["benchmarks"]["belebele_multilingual"] = multi_meta
    print("  Belebele Multilingual:", multi_meta["count"], "samples", flush=True)

    # 8. Preregistered 25 Raw Completion prompts (M60.5 + M60.4)
    raw_prompts = [
        {"id": "raw_00_m58_repro", "domain": "tech", "prompt": "Artificial intelligence is"},
        {"id": "raw_01_endpoint", "domain": "tech", "prompt": "Liquid AI creates"},
        {"id": "raw_02_science", "domain": "science", "prompt": "Photosynthesis is the biological process by which plants"},
        {"id": "raw_03_science", "domain": "science", "prompt": "In quantum mechanics, the Heisenberg uncertainty principle states that"},
        {"id": "raw_04_history", "domain": "history", "prompt": "The printing press invented by Johannes Gutenberg in the fifteenth century"},
        {"id": "raw_05_history", "domain": "history", "prompt": "During the Industrial Revolution, steam power transformed"},
        {"id": "raw_06_systems", "domain": "systems", "prompt": "A modern GPU memory hierarchy consists of registers, shared memory, L2 cache, and"},
        {"id": "raw_07_systems", "domain": "systems", "prompt": "In operating systems, virtual memory allows processes to"},
        {"id": "raw_08_code_py", "domain": "code", "prompt": "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n    while"},
        {"id": "raw_09_code_rs", "domain": "code", "prompt": "fn fibonacci(n: u64) -> u64 {\n    match n {\n        0 => 0,\n        1 => 1,\n        _ =>"},
        {"id": "raw_10_math", "domain": "math", "prompt": "The Pythagorean theorem relates the three sides of a right triangle by the equation"},
        {"id": "raw_11_math", "domain": "math", "prompt": "To compute the derivative of f(x) = x^3 + 2x, we apply the power rule and obtain"},
        {"id": "raw_12_prose", "domain": "prose", "prompt": "The morning fog lifted slowly over the harbor as fishing boats"},
        {"id": "raw_13_prose", "domain": "prose", "prompt": "When designing a reliable distributed database, engineers must carefully balance"},
        {"id": "raw_14_short", "domain": "short", "prompt": "Machine learning is"},
        {"id": "raw_15_short", "domain": "short", "prompt": "The capital of France is"},
        {"id": "raw_16_short", "domain": "short", "prompt": "Water boils at"},
        {"id": "raw_17_short", "domain": "short", "prompt": "Rust is a systems programming language that"},
        {"id": "raw_18_vi", "domain": "vietnamese", "prompt": "Trí tuệ nhân tạo là một lĩnh vực của khoa học máy tính"},
        {"id": "raw_19_vi", "domain": "vietnamese", "prompt": "Hà Nội là thủ đô của Việt Nam và nổi tiếng với"},
        {"id": "raw_20_vi", "domain": "vietnamese", "prompt": "Cà phê phin Việt Nam thường được pha bằng"},
        {"id": "raw_21_fr", "domain": "multilingual", "prompt": "La Tour Eiffel est un monument emblématique situé à"},
        {"id": "raw_22_de", "domain": "multilingual", "prompt": "Die Relativitätstheorie von Albert Einstein beschreibt"},
        {"id": "raw_23_json_frag", "domain": "structured", "prompt": '{\n  "service": "inference-engine",\n  "status": "healthy",\n  "metrics": {'},
        {"id": "raw_24_list", "domain": "prose", "prompt": "Three key advantages of static typing in software engineering are:\n1."},
    ]
    raw_meta = save_json("raw_completion_25", {"num_samples": len(raw_prompts), "samples": raw_prompts})
    raw_sh = set().union(*(shingles(x["prompt"]) for x in raw_prompts))
    raw_meta["overlap_10word"] = {k: len(raw_sh & v) for k, v in existing_shingles.items()}
    raw_meta["count"] = len(raw_prompts)
    manifest["benchmarks"]["raw_completion"] = raw_meta

    # 9. Preregistered 20 Structured Output (JSON Schema) prompts
    structured_prompts = [
        {
            "id": "json_01", "prompt": "Give the capital and continent of Japan.",
            "schema": {"type": "object", "properties": {"capital": {"type": "string"}, "continent": {"type": "string"}}, "required": ["capital", "continent"]},
            "check_contains": {"capital": "tokyo", "continent": "asia"},
        },
        {
            "id": "json_02", "prompt": "What is the chemical symbol and atomic number of gold?",
            "schema": {"type": "object", "properties": {"symbol": {"type": "string"}, "atomic_number": {"type": "integer"}}, "required": ["symbol", "atomic_number"]},
            "check_exact": {"symbol": "Au", "atomic_number": 79},
        },
        {
            "id": "json_03", "prompt": "Return the number of sides of an octagon and whether it is a polygon.",
            "schema": {"type": "object", "properties": {"sides": {"type": "integer"}, "is_polygon": {"type": "boolean"}}, "required": ["sides", "is_polygon"]},
            "check_exact": {"sides": 8, "is_polygon": True},
        },
        {
            "id": "json_04", "prompt": "Thủ đô của Việt Nam là gì và thuộc khu vực nào ở châu Á?",
            "schema": {"type": "object", "properties": {"capital": {"type": "string"}, "region": {"type": "string"}}, "required": ["capital", "region"]},
            "check_nonempty": ["capital", "region"],
        },
        {
            "id": "json_05", "prompt": "Classify the sentiment of 'The latency dropped by 40% and all tests pass' as positive, neutral, or negative.",
            "schema": {"type": "object", "properties": {"sentiment": {"type": "string", "enum": ["positive", "neutral", "negative"]}, "confidence": {"type": "number"}}, "required": ["sentiment", "confidence"]},
            "check_exact": {"sentiment": "positive"},
        },
        {
            "id": "json_06", "prompt": "List the first three prime numbers as an array of integers and their sum.",
            "schema": {"type": "object", "properties": {"primes": {"type": "array", "items": {"type": "integer"}}, "sum": {"type": "integer"}}, "required": ["primes", "sum"]},
            "check_exact": {"primes": [2, 3, 5], "sum": 10},
        },
        {
            "id": "json_07", "prompt": "Give the boiling point of water at 1 atm in Celsius and Fahrenheit.",
            "schema": {"type": "object", "properties": {"celsius": {"type": "integer"}, "fahrenheit": {"type": "integer"}}, "required": ["celsius", "fahrenheit"]},
            "check_exact": {"celsius": 100, "fahrenheit": 212},
        },
        {
            "id": "json_08", "prompt": "Extract name, role, and years from: 'Elena has worked as a compiler engineer for 7 years.'",
            "schema": {"type": "object", "properties": {"name": {"type": "string"}, "role": {"type": "string"}, "years": {"type": "integer"}}, "required": ["name", "role", "years"]},
            "check_contains": {"name": "elena", "role": "compiler"},
            "check_exact": {"years": 7},
        },
        {
            "id": "json_09", "prompt": "Is Python statically typed or dynamically typed? Answer with enum static or dynamic.",
            "schema": {"type": "object", "properties": {"typing": {"type": "string", "enum": ["static", "dynamic"]}}, "required": ["typing"]},
            "check_exact": {"typing": "dynamic"},
        },
        {
            "id": "json_10", "prompt": "Compute 17 * 6 and state whether the product is even.",
            "schema": {"type": "object", "properties": {"product": {"type": "integer"}, "is_even": {"type": "boolean"}}, "required": ["product", "is_even"]},
            "check_exact": {"product": 102, "is_even": True},
        },
        {
            "id": "json_11", "prompt": "Return HTTP status codes for OK and Not Found.",
            "schema": {"type": "object", "properties": {"ok": {"type": "integer"}, "not_found": {"type": "integer"}}, "required": ["ok", "not_found"]},
            "check_exact": {"ok": 200, "not_found": 404},
        },
        {
            "id": "json_12", "prompt": "Give the planet name closest to the Sun and whether it has rings.",
            "schema": {"type": "object", "properties": {"planet": {"type": "string"}, "has_rings": {"type": "boolean"}}, "required": ["planet", "has_rings"]},
            "check_contains": {"planet": "mercury"},
            "check_exact": {"has_rings": False},
        },
        {
            "id": "json_13", "prompt": "Provide the ISO currency code for Japan and the United Kingdom.",
            "schema": {"type": "object", "properties": {"japan": {"type": "string"}, "uk": {"type": "string"}}, "required": ["japan", "uk"]},
            "check_exact": {"japan": "JPY", "uk": "GBP"},
        },
        {
            "id": "json_14", "prompt": "In binary, what is decimal 13, and how many 1-bits does it contain?",
            "schema": {"type": "object", "properties": {"binary": {"type": "string"}, "ones": {"type": "integer"}}, "required": ["binary", "ones"]},
            "check_exact": {"binary": "1101", "ones": 3},
        },
        {
            "id": "json_15", "prompt": "Identify the author of 'Pride and Prejudice' and publication century (integer, e.g. 19).",
            "schema": {"type": "object", "properties": {"author": {"type": "string"}, "century": {"type": "integer"}}, "required": ["author", "century"]},
            "check_contains": {"author": "austen"},
            "check_exact": {"century": 19},
        },
        {
            "id": "json_16", "prompt": "Convert 3 kilometers into meters and state unit.",
            "schema": {"type": "object", "properties": {"meters": {"type": "integer"}, "unit": {"type": "string"}}, "required": ["meters", "unit"]},
            "check_exact": {"meters": 3000},
        },
        {
            "id": "json_17", "prompt": "Return the 3 primary additive RGB colors as lowercase strings.",
            "schema": {"type": "object", "properties": {"colors": {"type": "array", "items": {"type": "string"}}}, "required": ["colors"]},
            "check_nonempty": ["colors"],
        },
        {
            "id": "json_18", "prompt": "Cho biết kết quả của 15 + 27 và liệu nó có chia hết cho 2 không.",
            "schema": {"type": "object", "properties": {"sum": {"type": "integer"}, "divisible_by_two": {"type": "boolean"}}, "required": ["sum", "divisible_by_two"]},
            "check_exact": {"sum": 42, "divisible_by_two": True},
        },
        {
            "id": "json_19", "prompt": "Give the TCP default port for HTTPS and whether it uses TLS.",
            "schema": {"type": "object", "properties": {"port": {"type": "integer"}, "uses_tls": {"type": "boolean"}}, "required": ["port", "uses_tls"]},
            "check_exact": {"port": 443, "uses_tls": True},
        },
        {
            "id": "json_20", "prompt": "Name the largest ocean on Earth and its hemisphere coverage (north, south, or both).",
            "schema": {"type": "object", "properties": {"ocean": {"type": "string"}, "hemisphere": {"type": "string", "enum": ["north", "south", "both"]}}, "required": ["ocean", "hemisphere"]},
            "check_contains": {"ocean": "pacific"},
            "check_exact": {"hemisphere": "both"},
        },
    ]
    st_meta = save_json("structured_json_20", {"num_samples": len(structured_prompts), "samples": structured_prompts})
    st_sh = set().union(*(shingles(x["prompt"]) for x in structured_prompts))
    st_meta["overlap_10word"] = {k: len(st_sh & v) for k, v in existing_shingles.items()}
    st_meta["count"] = len(structured_prompts)
    manifest["benchmarks"]["structured_json"] = st_meta

    m_path = OUT_DIR / "manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("\nFROZEN MANIFEST WRITTEN TO", m_path)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
