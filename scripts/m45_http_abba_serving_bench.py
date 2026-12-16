#!/usr/bin/env python3
"""
Campaign VI M45.2 — Paired Order-Balanced (ABBA) HTTP Serving & KV-Capacity Acceptance Bench.
Compares the frozen Campaign V binary (a0fa9b89) against Campaign VI release binary
(default FP8, W4A16 Balanced b1, W4A16 Memory+Speed m1, and W4A16 m1 + FP8 KV).
"""

import concurrent.futures
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

PORT = 18455
BASE_URL = f"http://127.0.0.1:{PORT}"
FROZEN_BIN = "target/baseline/lfm25-inference-campaign-v-prebuilt"
NEW_BIN = "target/release/lfm25-inference"


def nvidia_vram_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0].strip())


def fetch_metrics() -> dict:
    with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=5) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    kv_total_pages = None
    kv_token_cap = None
    for line in text.splitlines():
        if line.startswith("lfm25_kv_total_pages "):
            kv_total_pages = int(float(line.split()[1]))
        elif line.startswith("lfm25_kv_cache_pages_total "):
            kv_total_pages = int(float(line.split()[1]))
        elif "kv_total_pages" in line and not line.startswith("#"):
            kv_total_pages = int(float(line.split()[-1]))
    # Also parse Prometheus or JSON metrics if present
    return {"raw": text, "kv_total_pages": kv_total_pages}


def start_server(binary: str, extra_args: list[str], log_path: str) -> tuple[subprocess.Popen, dict]:
    cmd = [
        binary,
        "--serve",
        f"127.0.0.1:{PORT}",
        "--model",
        "models/LFM2.5-1.2B-Instruct",
        "--hardware-profile",
        "docs/serving/m35-adaptive-hardware-ps16.cost-model.json",
    ] + extra_args
    logf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, text=True)
    kv_pages = None
    kv_tokens = None
    resident_mib = None
    deadline = time.time() + 90.0
    ready = False
    while time.time() < deadline:
        if proc.poll() is not None:
            logf.flush()
            raise RuntimeError(f"server exited early ({proc.returncode}): {cmd}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.25)
    if not ready:
        proc.terminate()
        raise RuntimeError(f"server failed to become ready: {cmd}")
    time.sleep(0.5)
    logf.flush()
    startup_text = open(log_path).read()
    m_kv = re.search(r"kv_pages=(\d+)|(\d+)\s+physical KV pages|total_pages=(\d+)|kv_cache.*?\((\d+)\s+pages", startup_text)
    if m_kv:
        kv_pages = int(next(g for g in m_kv.groups() if g is not None))
    # Also try /metrics
    try:
        met = fetch_metrics()
        if met["kv_total_pages"] is not None:
            kv_pages = met["kv_total_pages"]
        for line in met["raw"].splitlines():
            if not line.startswith("#") and "kv_pages" in line and "total" in line:
                kv_pages = int(float(line.split()[-1]))
            if not line.startswith("#") and "kv_capacity_tokens" in line:
                kv_tokens = int(float(line.split()[-1]))
    except Exception:
        pass
    m_res = re.search(r"resident=([\d.]+)\s*MiB", startup_text)
    if m_res:
        resident_mib = float(m_res.group(1))
    if kv_pages is not None and kv_tokens is None:
        kv_tokens = kv_pages * 16
    idle_vram = nvidia_vram_mib()
    return proc, {
        "idle_vram_mib": idle_vram,
        "kv_total_pages": kv_pages,
        "kv_token_capacity": kv_tokens,
        "resident_weight_mib": resident_mib,
        "startup_tail": startup_text.splitlines()[-10:],
    }


def stop_server(proc: subprocess.Popen):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    time.sleep(1.0)


def stream_chat(prompt: str, max_tokens: int = 64, temperature: float = 0.0, seed: int = 42) -> dict:
    payload = json.dumps({
        "model": "LFM2.5-1.2B-Instruct",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t = None
    chunks = []
    n_tok = 0
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
                if delta:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(delta)
                    n_tok += 1
        t1 = time.perf_counter()
        ttft_ms = ((first_tok_t or t1) - t0) * 1000.0
        gen_ms = (t1 - (first_tok_t or t1)) * 1000.0
        tpot_ms = gen_ms / max(n_tok - 1, 1) if n_tok > 1 else 0.0
        return {
            "ok": status == 200 and n_tok > 0,
            "status": status,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "total_ms": (t1 - t0) * 1000.0,
            "tokens": n_tok,
            "text": "".join(chunks),
        }
    except Exception as exc:
        return {"ok": False, "status": 0, "error": str(exc), "ttft_ms": 0.0, "tpot_ms": 0.0, "total_ms": 0.0, "tokens": 0, "text": ""}


def run_concurrent_wave(concurrency: int, waves: int, prompt_fn, max_tokens: int = 64, temperature: float = 0.0) -> dict:
    results = []
    peak_vram = nvidia_vram_mib()
    t_start = time.perf_counter()
    for w in range(waves):
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [
                ex.submit(stream_chat, prompt_fn(w * concurrency + i), max_tokens, temperature, 42 + i)
                for i in range(concurrency)
            ]
            for f in futs:
                results.append(f.result())
        peak_vram = max(peak_vram, nvidia_vram_mib())
    wall_s = time.perf_counter() - t_start
    oks = [r for r in results if r["ok"]]
    ttfts = sorted(r["ttft_ms"] for r in oks)
    tpots = sorted(r["tpot_ms"] for r in oks if r["tokens"] > 1)
    tot_toks = sum(r["tokens"] for r in oks)
    return {
        "offered": len(results),
        "ok": len(oks),
        "err": len(results) - len(oks),
        "ttft_mean_ms": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
        "ttft_p95_ms": round(ttfts[int(len(ttfts) * 0.95) - 1 if len(ttfts) > 1 else 0], 2) if ttfts else 0.0,
        "tpot_mean_ms": round(statistics.mean(tpots), 2) if tpots else 0.0,
        "tpot_p95_ms": round(tpots[int(len(tpots) * 0.95) - 1 if len(tpots) > 1 else 0], 2) if tpots else 0.0,
        "agg_tok_s": round(tot_toks / wall_s, 1) if wall_s > 0 else 0.0,
        "peak_vram_mib": peak_vram,
    }


def eval_config(name: str, binary: str, extra_args: list[str]) -> dict:
    log_path = f"target/campaign_v_logs/m45_http_{name}.log"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    proc, info = start_server(binary, extra_args, log_path)
    try:
        # Warmup 2 short requests
        _ = stream_chat("Warmup: count from 1 to 5.", max_tokens=16)
        _ = stream_chat("Warmup: name three oceans.", max_tokens=16)

        # 1. Single-stream interactive decode (C=1, 6 requests x 64 tokens)
        c1 = run_concurrent_wave(
            1, 6,
            lambda i: f"Request #{i}: Write a concise technical paragraph explaining GPU memory bandwidth bottlenecks in transformer decoding.",
            max_tokens=64,
        )

        # 2. Concurrent C=8 short decode (2 waves = 16 requests x 64 tokens)
        c8 = run_concurrent_wave(
            8, 2,
            lambda i: f"Batch8-{i}: Briefly explain three practical advantages of paged KV caching in modern LLM serving systems.",
            max_tokens=64,
        )

        # 3. Concurrent C=16 short decode (2 waves = 32 requests x 64 tokens)
        c16 = run_concurrent_wave(
            16, 2,
            lambda i: f"Batch16-{i}: Summarize how hybrid convolution and attention layers balance local context and long-range recall.",
            max_tokens=64,
        )

        # 4. Warm-prefix reuse test (shared ~400-tok system prefix: cold vs warm)
        shared_prefix = ("System policy document section: " + "All GPU inference workers must preserve transactional KV page ownership and maintain bounded VRAM margins without host spill. " * 22)
        cold_pfx = stream_chat(shared_prefix + "\nQuestion 1: Summarize the VRAM rule in one sentence.", max_tokens=32)
        warm_pfx = stream_chat(shared_prefix + "\nQuestion 2: Summarize the KV ownership rule in one sentence.", max_tokens=32)

        # 5. Mixed active decode (4 streams) + incoming ~900-tok cold prefill burst (2 streams)
        long_prompt_base = "Historical engineering archive entry: " + ("Telemetry packets across cluster nodes 1 through 16 verified nominal thermal envelopes and stable GDDR7 bandwidth under continuous serving load. " * 34)
        mixed_results = []
        t0_mix = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = []
            for i in range(4):
                futs.append(("decode", ex.submit(stream_chat, f"MixedDec-{i}: Explain quantization-aware inference step by step.", 64, 0.0, 100 + i)))
            time.sleep(0.05)
            for i in range(2):
                futs.append(("prefill", ex.submit(stream_chat, f"{long_prompt_base}\nLongReq-{i}: Summarize the telemetry status in two sentences.", 32, 0.0, 200 + i)))
            for kind, f in futs:
                r = f.result()
                r["kind"] = kind
                mixed_results.append(r)
        mix_wall = time.perf_counter() - t0_mix
        mix_ok = [r for r in mixed_results if r["ok"]]
        mix_slo_ok = [r for r in mix_ok if r["ttft_ms"] <= 1000.0 and r["tpot_ms"] <= 40.0]

        # 6. Stochastic sampling + Structured JSON validity
        stoch = stream_chat("List three interesting facts about Blackwell GPUs.", max_tokens=48, temperature=0.7, seed=1234)
        json_prompts = [
            'Return ONLY valid JSON with keys "city" and "country" for Paris, France.',
            'Return ONLY valid JSON with keys "language" and "typed" (boolean) for Rust.',
            'Return ONLY valid JSON with keys "ocean" and "deepest" (boolean) for Pacific.',
            'Return ONLY valid JSON with keys "metal" and "symbol" for Gold (Au).',
        ]
        json_valid = 0
        for jp in json_prompts:
            jr = stream_chat(jp, max_tokens=48, temperature=0.0)
            txt = jr["text"]
            s, e = txt.find("{"), txt.rfind("}")
            cand = txt[s:e+1] if s != -1 and e != -1 and e >= s else txt.strip()
            try:
                json.loads(cand)
                json_valid += 1
            except Exception:
                pass

        peak_vram = max(info["idle_vram_mib"], c1["peak_vram_mib"], c8["peak_vram_mib"], c16["peak_vram_mib"], nvidia_vram_mib())
        return {
            "name": name,
            "binary": binary,
            "extra_args": extra_args,
            "idle_vram_mib": info["idle_vram_mib"],
            "peak_vram_mib": peak_vram,
            "kv_total_pages": info["kv_total_pages"],
            "kv_token_capacity": info["kv_token_capacity"],
            "resident_weight_mib": info["resident_weight_mib"],
            "c1_decode": c1,
            "c8_decode": c8,
            "c16_decode": c16,
            "prefix_reuse": {
                "cold_ttft_ms": round(cold_pfx["ttft_ms"], 2),
                "warm_ttft_ms": round(warm_pfx["ttft_ms"], 2),
                "warm_speedup": round(cold_pfx["ttft_ms"] / max(warm_pfx["ttft_ms"], 0.1), 2),
            },
            "mixed_serving": {
                "offered": len(mixed_results),
                "completed": len(mix_ok),
                "slo_compliant": len(mix_slo_ok),
                "offered_slo_pct": round(100.0 * len(mix_slo_ok) / len(mixed_results), 1),
                "decode_tpot_mean_ms": round(statistics.mean(r["tpot_ms"] for r in mix_ok if r["kind"] == "decode"), 2),
                "prefill_ttft_mean_ms": round(statistics.mean(r["ttft_ms"] for r in mix_ok if r["kind"] == "prefill"), 2),
                "goodput_req_s": round(len(mix_slo_ok) / mix_wall, 2),
            },
            "stochastic_ok": stoch["ok"] and stoch["tokens"] >= 16,
            "json_valid": json_valid,
            "json_total": len(json_prompts),
        }
    finally:
        stop_server(proc)


def main():
    # Order-balanced ABBA comparison:
    # A1 = Frozen Campaign V (a0fa9b89)
    # B1 = Campaign VI W4 m1_64w4 (compressed)
    # B2 = Campaign VI W4 b1_40w4 (compressed)
    # B3 = Campaign VI W4 m1_64w4 + FP8 KV (compressed)
    # C1 = Campaign VI default FP8 (regression check vs frozen A)
    # A2 = Frozen Campaign V (a0fa9b89) second run (ABBA order balance!)
    runs = [
        ("A1_frozen_cv_fp8", FROZEN_BIN, []),
        ("B1_cvi_w4_m1_64w4_bf16kv", NEW_BIN, ["--w4-policy", "docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json", "--w4-residency", "compressed"]),
        ("B2_cvi_w4_b1_40w4_bf16kv", NEW_BIN, ["--w4-policy", "docs/campaign_vi/policies/b1_prot_top40_g32_cvfp8.json", "--w4-residency", "compressed"]),
        ("B3_cvi_w4_m1_64w4_fp8kv", NEW_BIN, ["--w4-policy", "docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json", "--w4-residency", "compressed", "--kv-fp8"]),
        ("C1_cvi_default_fp8", NEW_BIN, []),
        ("A2_frozen_cv_fp8", FROZEN_BIN, []),
    ]
    out_rows = []
    for name, binary, extra in runs:
        res = eval_config(name, binary, extra)
        out_rows.append(res)
        print(
            f"  {name:28s} | kv_pages={str(res['kv_total_pages']):>6s} peakVRAM={res['peak_vram_mib']:4d}MiB "
            f"| C1={res['c1_decode']['tpot_mean_ms']:4.2f}ms ({res['c1_decode']['agg_tok_s']:5.1f}t/s) "
            f"| C8={res['c8_decode']['tpot_mean_ms']:4.2f}ms ({res['c8_decode']['agg_tok_s']:6.1f}t/s) "
            f"| C16={res['c16_decode']['tpot_mean_ms']:4.2f}ms ({res['c16_decode']['agg_tok_s']:6.1f}t/s) "
            f"| mixSLO={res['mixed_serving']['offered_slo_pct']:5.1f}% JSON={res['json_valid']}/{res['json_total']} "
            f"pfx={res['prefix_reuse']['cold_ttft_ms']:.0f}->{res['prefix_reuse']['warm_ttft_ms']:.0f}ms",
            flush=True,
        )

    os.makedirs("docs/campaign_vi", exist_ok=True)
    with open("docs/campaign_vi/m45_http_abba_serving.json", "w") as f:
        json.dump({"runs": out_rows}, f, indent=2)
    print("Saved docs/campaign_vi/m45_http_abba_serving.json")


if __name__ == "__main__":
    main()
