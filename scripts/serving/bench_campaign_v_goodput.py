#!/usr/bin/env python3
"""Deterministic HTTP serving goodput benchmark for Campaign V (M31 baseline & M36 evaluation).

Measures cold/warm interactive requests, concurrent cold 1825-tok bursts, short bursts,
mixed long+short bursts, sustained Poisson arrivals, active-decode + incoming-prefill,
and structured-output requests with authoritative usage counters, SLO attainment,
rejection reasons, and VRAM/metrics snapshots.
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_PARAGRAPH = (
    "In distributed systems and GPU inference engines, memory bandwidth, cache residency, "
    "scheduling discipline, and numerical stability jointly determine tail latency and "
    "sustainable serving goodput under strict service-level objectives. "
)


def make_prompt(target_words: int, nonce: str | None) -> str:
    prefix = f"[nonce:{nonce}] " if nonce is not None else "[shared-system-context-v1] "
    words = BASE_PARAGRAPH.split()
    out = [prefix]
    count = 0
    idx = 0
    while count < target_words:
        w = words[idx % len(words)]
        out.append(w)
        count += 1
        idx += 1
    out.append("Summarize the key takeaway in two concise sentences.")
    return " ".join(out)


def query_gpu_vram_mib() -> dict:
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total,temperature.gpu,clocks.gr",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        parts = [p.strip() for p in raw.split(",")]
        return {
            "used_mib": int(parts[0]),
            "free_mib": int(parts[1]),
            "total_mib": int(parts[2]),
            "temp_c": int(parts[3]),
            "clock_mhz": int(parts[4]),
        }
    except Exception:
        return {}


def fetch_metrics(base_url: str) -> dict:
    req = urllib.request.Request(f"{base_url}/metrics", method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def send_chat_stream(
    base_url: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    json_mode: bool = False,
    timeout: float = 60.0,
) -> dict:
    payload = {
        "model": "LFM2.5-1.2B-Instruct",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    first_tok_t = None
    usage = {}
    status = 0
    error_body = ""
    chunk_times = []
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if "usage" in ev and ev["usage"]:
                    usage = ev["usage"]
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        now = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = now
                        chunk_times.append(now)
    except urllib.error.HTTPError as e:
        status = e.code
        try:
            error_body = e.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            error_body = str(e)
    except Exception as e:
        status = -1
        error_body = str(e)[:200]
    t1 = time.perf_counter()

    total_ms = (t1 - t0) * 1000.0
    ttft_ms = (first_tok_t - t0) * 1000.0 if first_tok_t is not None else total_ms
    gen_tokens = int(usage.get("generated_tokens", usage.get("completion_tokens", 0)) or 0)
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    cached_tokens = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    )
    tpot_ms = (
        (t1 - first_tok_t) * 1000.0 / max(1, gen_tokens - 1)
        if first_tok_t is not None and gen_tokens > 1
        else 0.0
    )
    return {
        "status": status,
        "error": error_body,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "total_ms": total_ms,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "generated_tokens": gen_tokens,
    }


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def summarize(
    name: str,
    results: list[dict],
    wall_s: float,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    metrics_before: dict,
    metrics_after: dict,
    vram_peak: int,
) -> dict:
    offered = len(results)
    ok = [r for r in results if r["status"] == 200]
    rej = [r for r in results if r["status"] == 503]
    other_err = [r for r in results if r["status"] not in (200, 503)]
    slo_ok = [
        r
        for r in ok
        if r["ttft_ms"] <= ttft_slo_ms and r["tpot_ms"] <= tpot_slo_ms
    ]
    ttfts = [r["ttft_ms"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok if r["tpot_ms"] > 0]
    total_prompt = sum(r["prompt_tokens"] for r in ok)
    total_cached = sum(r["cached_tokens"] for r in ok)
    total_gen = sum(r["generated_tokens"] for r in ok)
    rej_delta = {}
    if metrics_before and metrics_after:
        for k, v in metrics_after.items():
            if k.startswith("rejected_") and isinstance(v, (int, float)):
                b = metrics_before.get(k, 0)
                if v - b > 0:
                    rej_delta[k] = v - b
    return {
        "name": name,
        "offered": offered,
        "admitted_ok": len(ok),
        "rejected_503": len(rej),
        "other_errors": len(other_err),
        "slo_compliant": len(slo_ok),
        "slo_attainment_offered_pct": (100.0 * len(slo_ok) / offered) if offered else 0.0,
        "slo_attainment_admitted_pct": (100.0 * len(slo_ok) / len(ok)) if ok else 0.0,
        "wall_s": round(wall_s, 4),
        "goodput_req_s": round(len(slo_ok) / wall_s, 3) if wall_s > 0 else 0.0,
        "prefill_tok_s": round((total_prompt - total_cached) / wall_s, 1) if wall_s > 0 else 0.0,
        "gen_tok_s": round(total_gen / wall_s, 1) if wall_s > 0 else 0.0,
        "ttft_mean_ms": round(statistics.mean(ttfts), 2) if ttfts else 0.0,
        "ttft_p50_ms": round(pct(ttfts, 50), 2) if ttfts else 0.0,
        "ttft_p95_ms": round(pct(ttfts, 95), 2) if ttfts else 0.0,
        "ttft_max_ms": round(max(ttfts), 2) if ttfts else 0.0,
        "tpot_mean_ms": round(statistics.mean(tpots), 2) if tpots else 0.0,
        "tpot_p95_ms": round(pct(tpots, 95), 2) if tpots else 0.0,
        "mean_prompt_tokens": round(total_prompt / len(ok), 1) if ok else 0.0,
        "cached_ratio_pct": round(100.0 * total_cached / total_prompt, 2) if total_prompt else 0.0,
        "rejection_reasons": rej_delta,
        "peak_vram_mib": vram_peak,
    }


def run_burst(base_url: str, specs: list[tuple], waves: int, ttft_slo: float, tpot_slo: float, name: str) -> dict:
    m0 = fetch_metrics(base_url)
    all_res = []
    vram_peak = query_gpu_vram_mib().get("used_mib", 0)
    t_start = time.perf_counter()
    for w in range(waves):
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as ex:
            futs = []
            for idx, spec in enumerate(specs):
                words, cold, max_tok, temp, json_mode = spec
                nonce = f"{name}-w{w}-r{idx}-{random.getrandbits(48):012x}" if cold else None
                prompt = make_prompt(words, nonce)
                futs.append(
                    ex.submit(send_chat_stream, base_url, prompt, max_tok, temp, 42 + idx, json_mode)
                )
            for f in futs:
                all_res.append(f.result())
        vram_peak = max(vram_peak, query_gpu_vram_mib().get("used_mib", 0))
    wall_s = time.perf_counter() - t_start
    m1 = fetch_metrics(base_url)
    return summarize(name, all_res, wall_s, ttft_slo, tpot_slo, m0, m1, vram_peak)


def run_poisson(
    base_url: str,
    name: str,
    n_requests: int,
    rate_rps: float,
    word_choices: list[int],
    max_tokens: int,
    ttft_slo: float,
    tpot_slo: float,
    seed: int = 2026,
) -> dict:
    rng = random.Random(seed)
    m0 = fetch_metrics(base_url)
    vram_peak = query_gpu_vram_mib().get("used_mib", 0)
    futs = []
    t0 = time.perf_counter()
    next_t = t0
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for i in range(n_requests):
            now = time.perf_counter()
            if next_t > now:
                time.sleep(next_t - now)
            words = word_choices[i % len(word_choices)]
            nonce = f"{name}-{i}-{rng.getrandbits(48):012x}"
            prompt = make_prompt(words, nonce)
            futs.append(ex.submit(send_chat_stream, base_url, prompt, max_tokens, 0.0, 100 + i, False))
            next_t += rng.expovariate(rate_rps)
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    vram_peak = max(vram_peak, query_gpu_vram_mib().get("used_mib", 0))
    m1 = fetch_metrics(base_url)
    return summarize(name, results, wall_s, ttft_slo, tpot_slo, m0, m1, vram_peak)


def run_decode_plus_prefill(base_url: str, ttft_slo: float, tpot_slo: float) -> dict:
    """Launch 8 active decode streams, wait 60ms so they enter decode, then inject 2 cold 1024-tok prefills."""
    m0 = fetch_metrics(base_url)
    vram_peak = query_gpu_vram_mib().get("used_mib", 0)
    t0 = time.perf_counter()
    all_res = []
    for w in range(3):
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            dec_futs = []
            for i in range(8):
                prompt = make_prompt(96, f"dp-dec-w{w}-{i}-{random.getrandbits(32):08x}")
                dec_futs.append(ex.submit(send_chat_stream, base_url, prompt, 64, 0.0, 200 + i, False))
            time.sleep(0.08)
            pref_futs = []
            for j in range(2):
                prompt = make_prompt(750, f"dp-pref-w{w}-{j}-{random.getrandbits(32):08x}")
                pref_futs.append(ex.submit(send_chat_stream, base_url, prompt, 32, 0.0, 300 + j, False))
            for f in dec_futs + pref_futs:
                all_res.append(f.result())
        vram_peak = max(vram_peak, query_gpu_vram_mib().get("used_mib", 0))
    wall_s = time.perf_counter() - t0
    m1 = fetch_metrics(base_url)
    return summarize("active_decode_8_plus_2_cold_1024", all_res, wall_s, ttft_slo, tpot_slo, m0, m1, vram_peak)


def wait_health(base_url: str, timeout: float = 90.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with opener.open(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError("server failed to become healthy")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", default="models/LFM2.5-1.2B-Instruct")
    ap.add_argument("--hardware-profile", default="docs/serving/m19-gqa4-hardware-ps16.cost-model.json")
    ap.add_argument("--port", type=int, default=18088)
    ap.add_argument("--output", required=True)
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL env overrides")
    ap.add_argument("--ttft-slo-ms", type=float, default=400.0)
    ap.add_argument("--tpot-slo-ms", type=float, default=50.0)
    args = ap.parse_args()

    bin_path = Path(args.binary).resolve()
    bin_sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()
    base_url = f"http://127.0.0.1:{args.port}"
    env = os.environ.copy()
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    cmd = [
        str(bin_path),
        "--model", args.model,
        "--hardware-profile", args.hardware_profile,
        "--serve", f"127.0.0.1:{args.port}",
        *args.extra_arg,
    ]
    srv_log = Path(args.output).with_suffix(".server.log")
    srv_log.parent.mkdir(parents=True, exist_ok=True)
    with open(srv_log, "wb") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
        try:
            wait_health(base_url)
            # Warmup 2 cold requests
            send_chat_stream(base_url, make_prompt(64, "warmup-1"), 16)
            send_chat_stream(base_url, make_prompt(256, "warmup-2"), 16)
            # Prime shared prefix for warm test
            send_chat_stream(base_url, make_prompt(1250, None), 8)

            random.seed(20261215)
            scenarios = []
            # 1. Single cold interactive short (~128 tok)
            scenarios.append(run_burst(base_url, [(90, True, 32, 0.0, False)], 5, args.ttft_slo_ms, args.tpot_slo_ms, "single_cold_short_128"))
            # 2. Single cold long (~1825 tok)
            scenarios.append(run_burst(base_url, [(1280, True, 32, 0.0, False)], 4, args.ttft_slo_ms, args.tpot_slo_ms, "single_cold_long_1825"))
            # 3. Short cold burst C=16
            scenarios.append(run_burst(base_url, [(90, True, 64, 0.0, False)] * 16, 3, args.ttft_slo_ms, args.tpot_slo_ms, "short_cold_burst_c16"))
            # 4. Concurrent cold 1825-tok C=4
            scenarios.append(run_burst(base_url, [(1280, True, 32, 0.0, False)] * 4, 3, args.ttft_slo_ms, args.tpot_slo_ms, "long1825_cold_burst_c4"))
            # 5. Concurrent cold 1825-tok C=8
            scenarios.append(run_burst(base_url, [(1280, True, 32, 0.0, False)] * 8, 2, args.ttft_slo_ms, args.tpot_slo_ms, "long1825_cold_burst_c8"))
            # 6. Mixed 2 long + 14 short cold burst
            mixed_specs = [(1280, True, 32, 0.0, False)] * 2 + [(50, True, 32, 0.0, False)] * 14
            scenarios.append(run_burst(base_url, mixed_specs, 3, args.ttft_slo_ms, args.tpot_slo_ms, "mixed_2long_14short_cold"))
            # 7. Warm shared prefix C=8 (~1825 tok)
            scenarios.append(run_burst(base_url, [(1250, False, 32, 0.0, False)] * 8, 3, args.ttft_slo_ms, args.tpot_slo_ms, "long1825_warm_shared_c8"))
            # 8. Sustained Poisson mixed (6 rps, mix of 90w and 700w prompts)
            scenarios.append(run_poisson(base_url, "poisson_mixed_6rps", 24, 6.0, [90, 90, 90, 700], 32, args.ttft_slo_ms, args.tpot_slo_ms))
            # 9. Active decode (8) + incoming cold 1024-tok prefills (2)
            scenarios.append(run_decode_plus_prefill(base_url, args.ttft_slo_ms, args.tpot_slo_ms))
            # 10. Stochastic + JSON structured output burst C=4
            struct_specs = [
                (90, True, 32, 0.7, False),
                (90, True, 32, 0.7, False),
                (90, True, 32, 0.0, True),
                (90, True, 32, 0.0, True),
            ]
            scenarios.append(run_burst(base_url, struct_specs, 3, args.ttft_slo_ms, args.tpot_slo_ms, "stochastic_and_json_c4"))

            final_metrics = fetch_metrics(base_url)
            report = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "binary": str(bin_path),
                "binary_sha256": bin_sha,
                "hardware_profile": args.hardware_profile,
                "extra_args": args.extra_arg,
                "env_overrides": args.env,
                "gpu_end": query_gpu_vram_mib(),
                "final_metrics": final_metrics,
                "scenarios": scenarios,
            }
            Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            for s in scenarios:
                print(
                    f"[GOODPUT] {s['name']:32s} off={s['offered']:2d} ok={s['admitted_ok']:2d} "
                    f"slo={s['slo_compliant']:2d}({s['slo_attainment_offered_pct']:5.1f}%) "
                    f"rej={s['rejected_503']:2d} ttft={s['ttft_mean_ms']:6.1f}/p95={s['ttft_p95_ms']:6.1f}ms "
                    f"tpot={s['tpot_mean_ms']:5.2f}ms gen={s['gen_tok_s']:6.1f}tok/s pre={s['prefill_tok_s']:7.1f}tok/s "
                    f"vram={s['peak_vram_mib']}MiB"
                )
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
