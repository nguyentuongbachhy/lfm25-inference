#!/usr/bin/env python3
"""
Continuous Batching Concurrency Scaling Benchmark (Authoritative Token Accounting).

Fixes previous methodological flaws:
- Uses authoritative engine `usage.generated_tokens` / `usage.completion_tokens`
  and `usage.prompt_tokens_details.cached_tokens` from SSE finish chunks instead
  of counting non-empty SSE content chunks as tokens.
- Supports explicit `--cache-mode cold|warm` to prevent silent prefix-cache
  contamination across concurrency sweeps.
- Separates warmup from steady-state measurement and records full provenance,
  statistical summaries, and machine-readable JSON output.
"""

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Write three concise sentences about the benefits of hardware-aware systems engineering.",
    "List five major cities in Asia and one notable feature of each.",
    "Explain the difference between L1 cache and L2 cache in simple terms.",
    "Why is seawater salty? Give a concise scientific explanation.",
    "Describe three habits that improve long-term physical health.",
    "How long does the Moon take to orbit Earth and what effects does it cause?",
    "Why are leaves green during spring and summer?",
    "State four core principles of maintainable systems software.",
]

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def sha256_file(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_provenance(binary_path=None):
    def run_cmd(cmd):
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None

    return {
        "git_commit": run_cmd(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(run_cmd(["git", "status", "--porcelain"])),
        "gpu_info": run_cmd([
            "nvidia-smi",
            "--query-gpu=name,compute_cap,driver_version,temperature.gpu,clocks.gr,memory.used,memory.total",
            "--format=csv,noheader",
        ]),
        "cuda_version": run_cmd(["nvcc", "--version"]),
        "model_config_sha256": sha256_file("models/LFM2.5-1.2B-Instruct/config.json"),
        "binary_path": binary_path,
        "binary_sha256": sha256_file(binary_path) if binary_path else None,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def ci95_halfwidth(values):
    if len(values) < 2:
        return None
    sd = statistics.stdev(values)
    # Conservative t-multiplier for small n, 1.96 for large n
    t_mult = 2.262 if len(values) < 10 else (2.093 if len(values) < 20 else 1.96)
    return t_mult * sd / math.sqrt(len(values))


def run_single_request(base_url, messages, max_tokens, temperature, seed, api_key=None):
    payload = json.dumps({
        "model": "LFM2.5-1.2B-Instruct",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
    }).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers=headers,
    )
    t0 = time.perf_counter()
    first_token_time = None
    last_token_time = None
    itl_ms = []
    sse_chunks = 0
    usage = {}
    finish_reason = None
    status_code = 200
    try:
        with opener.open(req, timeout=120) as resp:
            status_code = resp.status
            for line in resp:
                line_str = line.decode("utf-8", errors="replace").strip()
                if not line_str.startswith("data: ") or line_str == "data: [DONE]":
                    continue
                data = json.loads(line_str[6:])
                choice = data["choices"][0]
                delta = choice.get("delta", {}).get("content")
                if delta:
                    now = time.perf_counter()
                    if first_token_time is None:
                        first_token_time = now
                    elif last_token_time is not None:
                        itl_ms.append((now - last_token_time) * 1000.0)
                    last_token_time = now
                    sse_chunks += 1
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                if data.get("usage"):
                    usage = data["usage"]
    except urllib.error.HTTPError as err:
        return {
            "ok": False,
            "status_code": err.code,
            "error": str(err),
        }
    except Exception as err:
        return {
            "ok": False,
            "status_code": 0,
            "error": str(err),
        }

    t1 = time.perf_counter()
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    delivered_tokens = int(usage.get("completion_tokens", 0))
    generated_tokens = int(usage.get("generated_tokens", delivered_tokens))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    ttft_ms = (first_token_time - t0) * 1000.0 if first_token_time else (t1 - t0) * 1000.0
    total_sec = t1 - t0
    decode_sec = max(t1 - first_token_time, 0.0) if first_token_time else 0.0
    tpot_ms = (decode_sec * 1000.0 / max(generated_tokens - 1, 1)) if generated_tokens > 1 else None
    return {
        "ok": True,
        "status_code": status_code,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "cached_prefix_tokens": cached_tokens,
        "delivered_tokens": delivered_tokens,
        "generated_tokens": generated_tokens,
        "sse_chunks": sse_chunks,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "itl_ms": itl_ms,
        "total_sec": total_sec,
    }


def make_messages(prompt, cache_mode, nonce_id):
    if cache_mode == "cold":
        # Random hex token at byte 0 of the system prompt breaks token equality
        # well inside page 0 (tokens 0..15), guaranteeing 0% radix page reuse
        # across concurrent requests within a wave.
        return [
            {
                "role": "system",
                "content": f"{nonce_id} Concise technical assistant.",
            },
            {"role": "user", "content": prompt},
        ]
    shared_context = (
        "Reference context: LFM2.5-1.2B-Instruct is a hybrid language model combining "
        "short gated convolutions with grouped-query full attention layers. "
    ) * 6
    return [
        {"role": "system", "content": f"You are a concise technical assistant.\n{shared_context}"},
        {"role": "user", "content": prompt},
    ]


def bench_concurrency(base_url, concurrency, max_tokens, cache_mode, temperature, seed, api_key, wave_id):
    rng = random.Random(seed + wave_id * 997 + concurrency * 31)
    tasks = []
    for i in range(concurrency):
        prompt = PROMPTS[i % len(PROMPTS)]
        nonce = f"{rng.getrandbits(64):016x}"
        tasks.append((make_messages(prompt, cache_mode, nonce), seed + i))

    if cache_mode == "warm":
        # Prime the shared prefix once outside the timed window.
        run_single_request(base_url, tasks[0][0], 4, 0.0, seed, api_key)

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(
            executor.map(
                lambda item: run_single_request(
                    base_url, item[0], max_tokens, temperature, item[1], api_key
                ),
                tasks,
            )
        )
    t_end = time.perf_counter()
    wall_clock = t_end - t_start

    ok_res = [r for r in results if r["ok"]]
    rejected = sum(1 for r in results if not r["ok"] and r.get("status_code") == 503)
    errors = len(results) - len(ok_res)

    total_generated = sum(r["generated_tokens"] for r in ok_res)
    total_delivered = sum(r["delivered_tokens"] for r in ok_res)
    total_sse_chunks = sum(r["sse_chunks"] for r in ok_res)
    total_prompt = sum(r["prompt_tokens"] for r in ok_res)
    total_cached = sum(r["cached_prefix_tokens"] for r in ok_res)
    ttfts = [r["ttft_ms"] for r in ok_res]
    tpots = [r["tpot_ms"] for r in ok_res if r["tpot_ms"] is not None]
    all_itl = [x for r in ok_res for x in r["itl_ms"]]

    return {
        "concurrency": concurrency,
        "wall_clock_sec": wall_clock,
        "requests": len(results),
        "succeeded": len(ok_res),
        "rejected_503": rejected,
        "errors": errors,
        "total_prompt_tokens": total_prompt,
        "total_cached_prefix_tokens": total_cached,
        "cached_token_ratio": (total_cached / total_prompt) if total_prompt > 0 else 0.0,
        "total_generated_tokens": total_generated,
        "total_delivered_tokens": total_delivered,
        "total_sse_chunks": total_sse_chunks,
        "aggregate_generated_tps": total_generated / wall_clock if wall_clock > 0 else 0.0,
        "aggregate_delivered_tps": total_delivered / wall_clock if wall_clock > 0 else 0.0,
        "sse_chunks_per_sec": total_sse_chunks / wall_clock if wall_clock > 0 else 0.0,
        "mean_ttft_ms": statistics.mean(ttfts) if ttfts else None,
        "p50_ttft_ms": percentile(ttfts, 0.50),
        "p95_ttft_ms": percentile(ttfts, 0.95) if len(ttfts) >= 20 else None,
        "mean_tpot_ms": statistics.mean(tpots) if tpots else None,
        "p50_itl_ms": percentile(all_itl, 0.50),
        "p95_itl_ms": percentile(all_itl, 0.95) if len(all_itl) >= 20 else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Authoritative continuous-batching benchmark")
    parser.add_argument("url", nargs="?", default=os.getenv("SERVER_URL", "http://127.0.0.1:8088"))
    parser.add_argument("--concurrency", default="1,2,4,8", help="Comma-separated concurrency levels")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3, help="Measured waves per concurrency level")
    parser.add_argument("--cache-mode", choices=["cold", "warm"], default="cold")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--binary", default=None, help="Server binary path for provenance sha256")
    parser.add_argument("--output", default=None, help="Path to save JSON benchmark artifact")
    args = parser.parse_args()

    api_key = os.getenv("LFM25_API_KEY")
    levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]

    print("=" * 88)
    print(f" CONTINUOUS BATCHING BENCHMARK (cache_mode={args.cache_mode}, repeats={args.repeats}, max_tokens={args.max_tokens})")
    print(f" Target: {args.url} | Accounting: authoritative usage.generated_tokens")
    print("=" * 88)

    # Warmup outside measurement
    run_single_request(
        args.url,
        make_messages("Warmup request.", "cold", f"warmup-{args.seed}"),
        max_tokens=8,
        temperature=0.0,
        seed=args.seed,
        api_key=api_key,
    )

    aggregated = []
    for c in levels:
        waves = []
        for rep in range(args.repeats):
            w = bench_concurrency(
                args.url,
                c,
                args.max_tokens,
                args.cache_mode,
                args.temperature,
                args.seed,
                api_key,
                wave_id=rep + 1,
            )
            waves.append(w)
        gen_tps = [w["aggregate_generated_tps"] for w in waves]
        del_tps = [w["aggregate_delivered_tps"] for w in waves]
        ttfts = [w["mean_ttft_ms"] for w in waves if w["mean_ttft_ms"] is not None]
        tpots = [w["mean_tpot_ms"] for w in waves if w["mean_tpot_ms"] is not None]
        cached_ratios = [w["cached_token_ratio"] for w in waves]
        row = {
            "concurrency": c,
            "repeats": args.repeats,
            "mean_generated_tps": statistics.mean(gen_tps),
            "median_generated_tps": statistics.median(gen_tps),
            "ci95_generated_tps": ci95_halfwidth(gen_tps),
            "mean_delivered_tps": statistics.mean(del_tps),
            "mean_ttft_ms": statistics.mean(ttfts) if ttfts else None,
            "mean_tpot_ms": statistics.mean(tpots) if tpots else None,
            "mean_cached_token_ratio": statistics.mean(cached_ratios),
            "total_generated_tokens": sum(w["total_generated_tokens"] for w in waves),
            "total_delivered_tokens": sum(w["total_delivered_tokens"] for w in waves),
            "total_sse_chunks": sum(w["total_sse_chunks"] for w in waves),
            "total_errors": sum(w["errors"] for w in waves),
            "waves": waves,
        }
        aggregated.append(row)

    print(
        f"{'C':<4} | {'Gen Tok/s (mean±CI)':<22} | {'Del Tok/s':<10} | {'TTFT (ms)':<10} | {'TPOT (ms)':<10} | {'Cached %':<8} | {'Err':<3}"
    )
    print("-" * 88)
    for r in aggregated:
        ci = f"±{r['ci95_generated_tps']:.1f}" if r["ci95_generated_tps"] is not None else "n/a"
        ttft = f"{r['mean_ttft_ms']:.2f}" if r["mean_ttft_ms"] is not None else "n/a"
        tpot = f"{r['mean_tpot_ms']:.2f}" if r["mean_tpot_ms"] is not None else "n/a"
        print(
            f"{r['concurrency']:<4} | {r['mean_generated_tps']:>9.1f} {ci:<12} | {r['mean_delivered_tps']:>10.1f} | {ttft:>10} | {tpot:>10} | {r['mean_cached_token_ratio']*100:>7.1f}% | {r['total_errors']:<3}"
        )
    print("=" * 88)

    report = {
        "schema_version": 2,
        "methodology": "authoritative_usage_generated_tokens_cache_isolated",
        "provenance": collect_provenance(args.binary),
        "config": {
            "url": args.url,
            "concurrency_levels": levels,
            "max_tokens": args.max_tokens,
            "repeats": args.repeats,
            "cache_mode": args.cache_mode,
            "temperature": args.temperature,
            "seed": args.seed,
        },
        "results": aggregated,
    }
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved benchmark artifact to {args.output}")


if __name__ == "__main__":
    main()
