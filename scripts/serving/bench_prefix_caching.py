#!/usr/bin/env python3
"""
Multi-Turn Radix Tree Prefix Caching Benchmark (Authoritative Accounting).

Uses a unique run nonce so Turn 1 is guaranteed cold even if run repeatedly
against the same server, and verifies authoritative `cached_tokens` from
`usage.prompt_tokens_details` on Turn 2.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def send_chat_stream(base_url, messages, max_tokens=30, api_key=None):
    payload = json.dumps({
        "model": "LFM2.5-1.2B-Instruct",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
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
    sse_chunks = 0
    full_text = ""
    usage = {}
    with opener.open(req, timeout=120) as resp:
        for line in resp:
            line_str = line.decode("utf-8", errors="replace").strip()
            if line_str.startswith("data: ") and line_str != "data: [DONE]":
                data = json.loads(line_str[6:])
                delta = data["choices"][0]["delta"].get("content", "")
                if delta:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    sse_chunks += 1
                    full_text += delta
                if data.get("usage"):
                    usage = data["usage"]
    t1 = time.perf_counter()
    ttft_ms = (first_token_time - t0) * 1000.0 if first_token_time else (t1 - t0) * 1000.0
    total_ms = (t1 - t0) * 1000.0
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    generated_tokens = int(usage.get("generated_tokens", usage.get("completion_tokens", 0)))
    return {
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "prompt_tokens": prompt_tokens,
        "cached_prefix_tokens": cached_tokens,
        "generated_tokens": generated_tokens,
        "sse_chunks": sse_chunks,
        "text": full_text,
    }


def _sha256_file(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_provenance(binary_path=None):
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
        "model_config_sha256": _sha256_file("models/LFM2.5-1.2B-Instruct/config.json"),
        "binary_path": binary_path,
        "binary_sha256": _sha256_file(binary_path) if binary_path else None,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main():
    parser = argparse.ArgumentParser(description="Multi-turn radix prefix cache benchmark")
    parser.add_argument("url", nargs="?", default=os.getenv("SERVER_URL", "http://127.0.0.1:8088"))
    parser.add_argument("--seed", type=int, default=int(time.time()))
    parser.add_argument("--binary", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    api_key = os.getenv("LFM25_API_KEY")

    print("=" * 72)
    print(" MULTI-TURN RADIX TREE PREFIX CACHING BENCHMARK (AUTHORITATIVE)")
    print(f" Target: {args.url} | Run nonce: {args.seed}")
    print("=" * 72)

    nonce_hex = hashlib.sha256(f"prefix-bench-{args.seed}".encode()).hexdigest()[:16]
    context_doc = (
        f"{nonce_hex} "
        + (
            "Liquid AI builds hybrid foundation models combining gated short convolutions "
            "with grouped-query full attention layers. The LFM2.5-1.2B-Instruct model uses "
            "a hidden dimension of 2048 and 16 layers total (10 convolution and 6 attention). "
        )
        * 12
    )

    messages_turn1 = [
        {"role": "system", "content": f"{nonce_hex} You are a helpful AI assistant. Answer concisely based on the text."},
        {"role": "user", "content": f"Document: {context_doc}\n\nQuestion 1: What is the hidden dimension?"},
    ]

    res1 = send_chat_stream(args.url, messages_turn1, max_tokens=24, api_key=api_key)
    print(
        f"[Turn 1 Cold] TTFT={res1['ttft_ms']:.2f} ms | prompt={res1['prompt_tokens']} "
        f"cached={res1['cached_prefix_tokens']} | gen_tok={res1['generated_tokens']}"
    )

    messages_turn2 = messages_turn1 + [
        {"role": "assistant", "content": res1["text"].strip()},
        {"role": "user", "content": "Question 2: How many total layers does it have?"},
    ]
    res2 = send_chat_stream(args.url, messages_turn2, max_tokens=24, api_key=api_key)
    print(
        f"[Turn 2 Warm] TTFT={res2['ttft_ms']:.2f} ms | prompt={res2['prompt_tokens']} "
        f"cached={res2['cached_prefix_tokens']} | gen_tok={res2['generated_tokens']}"
    )

    speedup = res1["ttft_ms"] / max(res2["ttft_ms"], 0.001)
    print("-" * 72)
    print(
        f" Prefix Caching Speedup: {speedup:.2f}x "
        f"(Cold TTFT: {res1['ttft_ms']:.2f} ms -> Warm TTFT: {res2['ttft_ms']:.2f} ms, "
        f"cached={res2['cached_prefix_tokens']}/{res2['prompt_tokens']} tokens)"
    )
    print("-" * 72)

    if args.output:
        payload = {
            "schema_version": 2,
            "seed": args.seed,
            "provenance": _collect_provenance(args.binary),
            "turn1_cold": res1,
            "turn2_warm": res2,
            "ttft_speedup": speedup,
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
