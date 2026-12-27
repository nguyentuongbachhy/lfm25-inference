#!/usr/bin/env python3
"""
Campaign VII M58 — Paired Order-Balanced ABBA Live HTTP Serving Qualification.

Compares frozen baseline binary `target/baseline/lfm25-inference-e27ef682` (A)
against Campaign VII binary `target/release/lfm25-inference` (B) using strictly
order-balanced [A, B, B, A] trials across:
  1. Default FP8 (identical precision semantics)
  2. Quality-Accepted Compressed W4 (c7_q1_gptq_16_d05 vs Baseline Default FP8)
  3. Experimental Aggressive W4 (c7_m1_gptq_64 vs Baseline RTN M1)
  4. Quality-Accepted Compressed W4 + FP8 KV (c7_q1_gptq_16_d05 --kv-fp8)

Records per-trial TTFT, TPOT (mean/p50/p95), aggregate throughput, cold/warm
prefix TTFT, and nvidia-smi clock/power/temperature/VRAM telemetry.
"""
import concurrent.futures
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

BASE_BIN = "target/baseline/lfm25-inference-e27ef682"
NEW_BIN = "target/release/lfm25-inference"
HW_PROFILE = "docs/serving/m35-adaptive-hardware-ps16.cost-model.json"
HOST = "127.0.0.1"
PORT = 18958


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gpu_telemetry() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        sm, mem, temp, pwr, vram = [x.strip() for x in out.split(",")]
        return {
            "sm_mhz": int(sm),
            "mem_mhz": int(mem),
            "temp_c": int(temp),
            "power_w": float(pwr),
            "vram_mib": int(vram),
        }
    except Exception as exc:
        return {"error": str(exc)}


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def start_server(binary: str, extra_args: list[str]) -> subprocess.Popen:
    cmd = [
        binary,
        "--serve",
        f"{HOST}:{PORT}",
        "--hardware-profile",
        HW_PROFILE,
        *extra_args,
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    deadline = time.time() + 90.0
    while time.time() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"server exited early ({proc.returncode}): {err[-1200:]}")
        try:
            with OPENER.open(f"http://{HOST}:{PORT}/health", timeout=1.0) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.25)
    proc.terminate()
    raise RuntimeError("server failed to become healthy within 90s")


def stop_server(proc: subprocess.Popen):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    time.sleep(1.0)


def stream_request(prompt: str, max_tokens: int) -> dict:
    payload = json.dumps(
        {
            "model": "LFM2.5-1.2B-Instruct",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t = None
    tokens = 0
    with OPENER.open(req, timeout=90.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    tokens += 1
    t1 = time.perf_counter()
    ttft_ms = ((first_tok_t or t1) - t0) * 1000.0
    total_ms = (t1 - t0) * 1000.0
    gen_ms = (t1 - (first_tok_t or t0)) * 1000.0
    tpot_ms = gen_ms / max(tokens - 1, 1) if tokens > 1 else total_ms
    return {
        "tokens": tokens,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "total_ms": total_ms,
    }


def run_concurrency_wave(concurrency: int, max_tokens: int, seed_tag: str) -> dict:
    prompts = [
        f"[{seed_tag} req#{i}] Write a detailed technical explanation of how modern GPU memory hierarchies, L2 caches, and warp schedulers interact during matrix multiplication."
        for i in range(concurrency)
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(stream_request, p, max_tokens) for p in prompts]
        res = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    tot_toks = sum(r["tokens"] for r in res)
    tpots = sorted(r["tpot_ms"] for r in res)
    ttfts = sorted(r["ttft_ms"] for r in res)
    return {
        "concurrency": concurrency,
        "total_tokens": tot_toks,
        "wall_s": wall_s,
        "agg_tok_s": tot_toks / wall_s,
        "tpot_mean_ms": statistics.mean(tpots),
        "tpot_p50_ms": tpots[len(tpots) // 2],
        "tpot_p95_ms": tpots[min(len(tpots) - 1, int(len(tpots) * 0.95))],
        "ttft_mean_ms": statistics.mean(ttfts),
        "ttft_p95_ms": ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))],
    }


def run_single_trial(binary: str, extra_args: list[str], trial_tag: str, include_c32: bool) -> dict:
    proc = start_server(binary, extra_args)
    try:
        # Warmup C=1 and C=16 (populates CUDA graphs and autotuned plans)
        stream_request("Warmup short request for graph capture.", 16)
        run_concurrency_wave(16, 16, f"{trial_tag}_warm16")
        if include_c32:
            run_concurrency_wave(32, 12, f"{trial_tag}_warm32")
        time.sleep(0.5)

        # 1. C=1 streaming (3 repetitions, 96 tokens each)
        c1_runs = [
            stream_request(
                f"[{trial_tag} c1_{i}] Explain step by step how a lock-free ring buffer synchronizes producers and consumers on weakly ordered CPUs.",
                96,
            )
            for i in range(3)
        ]
        c1_tpots = [r["tpot_ms"] for r in c1_runs]
        c1_ttfts = [r["ttft_ms"] for r in c1_runs]
        c1_tok_s = [r["tokens"] / (r["total_ms"] / 1000.0) for r in c1_runs]

        # 2. C=8 and C=16 concurrent waves (64 tokens each)
        c8 = run_concurrency_wave(8, 64, f"{trial_tag}_c8")
        c16 = run_concurrency_wave(16, 64, f"{trial_tag}_c16")
        c32 = run_concurrency_wave(32, 48, f"{trial_tag}_c32") if include_c32 else None

        # 3. Cold long prefill TTFT (~1,624 tokens) followed by Warm prefix reuse TTFT!
        base_para = (
            "In high-throughput neural network inference systems, hardware efficiency depends on "
            "balancing Tensor Core utilization during compute-bound prefill against DRAM bandwidth "
            "saturation during memory-bound autoregressive decoding across heterogeneous batch sizes. "
        )
        long_prompt = (
            f"[unique_prefix_{trial_tag}] "
            + (base_para * 39)
            + "\nSummarize the key trade-off in one sentence."
        )
        cold_long = stream_request(long_prompt, 8)
        warm_long = stream_request(long_prompt + " Be concise.", 8)

        telem = gpu_telemetry()
        return {
            "c1_tpot_mean_ms": statistics.mean(c1_tpots),
            "c1_tpot_p50_ms": statistics.median(c1_tpots),
            "c1_ttft_mean_ms": statistics.mean(c1_ttfts),
            "c1_tok_s": statistics.mean(c1_tok_s),
            "c8_agg_tok_s": c8["agg_tok_s"],
            "c8_tpot_mean_ms": c8["tpot_mean_ms"],
            "c16_agg_tok_s": c16["agg_tok_s"],
            "c16_tpot_mean_ms": c16["tpot_mean_ms"],
            "c16_tpot_p95_ms": c16["tpot_p95_ms"],
            "c32_agg_tok_s": c32["agg_tok_s"] if c32 else None,
            "c32_tpot_mean_ms": c32["tpot_mean_ms"] if c32 else None,
            "cold_long_ttft_ms": cold_long["ttft_ms"],
            "warm_long_ttft_ms": warm_long["ttft_ms"],
            "telemetry": telem,
        }
    finally:
        stop_server(proc)


def summarize_abba(trials_a: list[dict], trials_b: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        va = [t[k] for t in trials_a if t.get(k) is not None]
        vb = [t[k] for t in trials_b if t.get(k) is not None]
        if not va or not vb:
            continue
        ma = statistics.mean(va)
        mb = statistics.mean(vb)
        pct = ((mb - ma) / ma) * 100.0 if ma != 0 else 0.0
        # Paired differences (trial i of B minus trial i of A)
        diffs = [b - a for a, b in zip(va, vb)]
        sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
        ci95 = 1.96 * sd / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
        out[k] = {
            "baseline_a_mean": round(ma, 3),
            "campaign_vii_b_mean": round(mb, 3),
            "delta": round(mb - ma, 3),
            "delta_pct": round(pct, 2),
            "paired_ci95": round(ci95, 3),
            "raw_a": [round(x, 3) for x in va],
            "raw_b": [round(x, 3) for x in vb],
        }
    return out


def run_abba_pair(
    pair_name: str,
    a_bin: str,
    a_args: list[str],
    b_bin: str,
    b_args: list[str],
    include_c32: bool = True,
) -> dict:
    print(f"\n=== M58 ABBA Pair: {pair_name} (order A, B, B, A) ===", flush=True)
    order = [("A", a_bin, a_args), ("B", b_bin, b_args), ("B", b_bin, b_args), ("A", a_bin, a_args)]
    trials_a, trials_b = [], []
    for idx, (arm, binary, args) in enumerate(order):
        tag = f"{pair_name}_{arm}_{idx}"
        res = run_single_trial(binary, args, tag, include_c32=include_c32)
        telem = res["telemetry"]
        c32_s = f"C32={res['c32_agg_tok_s']:.0f}" if res["c32_agg_tok_s"] else "C32=n/a"
        print(
            f"  [{arm} #{idx}] C1={res['c1_tpot_mean_ms']:.2f}ms ({res['c1_tok_s']:.1f} tok/s) "
            f"C8={res['c8_agg_tok_s']:.0f} C16={res['c16_agg_tok_s']:.0f} {c32_s} "
            f"coldTTFT={res['cold_long_ttft_ms']:.1f}ms warmTTFT={res['warm_long_ttft_ms']:.1f}ms "
            f"| mem={telem.get('mem_mhz')}MHz pwr={telem.get('power_w')}W vram={telem.get('vram_mib')}MiB",
            flush=True,
        )
        if arm == "A":
            trials_a.append(res)
        else:
            trials_b.append(res)
    keys = [
        "c1_tpot_mean_ms",
        "c1_tok_s",
        "c8_agg_tok_s",
        "c16_agg_tok_s",
        "c16_tpot_mean_ms",
        "c32_agg_tok_s",
        "cold_long_ttft_ms",
        "warm_long_ttft_ms",
    ]
    return {
        "pair_name": pair_name,
        "arm_a": {"binary": a_bin, "args": a_args},
        "arm_b": {"binary": b_bin, "args": b_args},
        "summary": summarize_abba(trials_a, trials_b, keys),
        "trials_a": trials_a,
        "trials_b": trials_b,
    }


def main():
    report = {
        "baseline_binary": BASE_BIN,
        "baseline_sha256": sha256_file(BASE_BIN),
        "campaign_vii_binary": NEW_BIN,
        "campaign_vii_sha256": sha256_file(NEW_BIN),
        "pairs": [],
    }

    # Pair 1: Default FP8 (Baseline e27ef682 vs Campaign VII)
    report["pairs"].append(
        run_abba_pair(
            "default_fp8_baseline_vs_c7",
            BASE_BIN,
            [],
            NEW_BIN,
            [],
            include_c32=False,
        )
    )

    # Pair 2: Quality-Accepted Compressed GPTQ W4 (c7_q1_gptq_16_d05) vs Baseline Default FP8
    report["pairs"].append(
        run_abba_pair(
            "default_fp8_vs_c7_q1_gptq_strict_accepted",
            BASE_BIN,
            [],
            NEW_BIN,
            ["--w4-policy", "docs/campaign_vii/policies/c7_q1_gptq_16_d05.json"],
            include_c32=False,
        )
    )

    # Pair 3: Aggressive Experimental W4 (Baseline RTN M1 vs Campaign VII GPTQ M1 + SM120 kernels + M53/M57)
    report["pairs"].append(
        run_abba_pair(
            "baseline_rtn_m1_vs_c7_gptq_m1",
            BASE_BIN,
            ["--w4-policy", "docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json"],
            NEW_BIN,
            ["--w4-policy", "docs/campaign_vii/policies/c7_m1_gptq_64.json"],
            include_c32=False,
        )
    )

    # Standalone verification: Quality-Accepted W4 + FP8 KV
    print("\n=== M58 Single-Arm Verification: c7_q1_gptq_16_d05 + FP8 KV ===", flush=True)
    fp8_kv_res = run_single_trial(
        NEW_BIN,
        ["--w4-policy", "docs/campaign_vii/policies/c7_q1_gptq_16_d05.json", "--kv-fp8"],
        "c7_q1_gptq_fp8kv",
        include_c32=False,
    )
    report["c7_q1_gptq_fp8kv"] = fp8_kv_res
    print(
        f"  [c7_q1_gptq + FP8 KV] C1={fp8_kv_res['c1_tpot_mean_ms']:.2f}ms "
        f"C16={fp8_kv_res['c16_agg_tok_s']:.0f} tok/s "
        f"coldTTFT={fp8_kv_res['cold_long_ttft_ms']:.1f}ms warmTTFT={fp8_kv_res['warm_long_ttft_ms']:.1f}ms "
        f"vram={fp8_kv_res['telemetry'].get('vram_mib')}MiB",
        flush=True,
    )

    out_path = Path("docs/campaign_vii/m58_abba_http_serving.json")
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
