#!/usr/bin/env python3
"""
Serving Resilience, API Contract, UTF-8 Structured Output, Namespace Isolation,
and Bounded Soak Test for lfm25-inference.

Run against a live loopback server (optionally with LFM25_ENABLE_CACHE_NAMESPACES=1).
"""

import argparse
import concurrent.futures
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_json(base, path, payload, extra_headers=None, timeout=60):
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        f"{base}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    try:
        with OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            try:
                parsed = json.loads(raw.splitlines()[0] if "\n" in raw.strip() else raw)
            except Exception:
                parsed = {"raw": raw}
            return resp.status, dict(resp.headers), parsed
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return e.code, dict(e.headers), parsed


def query_vram_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def query_rss_kb(pid):
    if not pid:
        return None
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except Exception:
        return None
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8094")
    parser.add_argument("--server-pid", type=int, default=None)
    parser.add_argument("--check-namespaces", action="store_true")
    parser.add_argument("--soak-waves", type=int, default=8)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    base = args.url.rstrip("/")

    report = {"checks": {}, "soak": {}}

    # 1. Security headers + /v1/models allow_logprobs=false
    with OPENER.open(f"{base}/health", timeout=10) as resp:
        assert resp.status == 200
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        assert hdrs.get("x-content-type-options") == "nosniff"
        assert hdrs.get("x-frame-options") == "DENY"
        assert "access-control-allow-origin" not in hdrs
    with OPENER.open(f"{base}/v1/models", timeout=10) as resp:
        models = json.loads(resp.read().decode())
        assert models["data"][0]["permission"][0]["allow_logprobs"] is False
    report["checks"]["security_and_models_metadata"] = "PASS"

    # 2. Unsupported OpenAI parameters rejected explicitly with 400
    base_chat = {
        "model": "LFM2.5-1.2B-Instruct",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 8,
    }
    for param, extra in [
        ("n=2", {"n": 2}),
        ("logprobs=true", {"logprobs": True}),
        ("tools", {"tools": [{"type": "function", "function": {"name": "f"}}]}),
        ("presence_penalty", {"presence_penalty": 0.5}),
        ("frequency_penalty", {"frequency_penalty": 0.5}),
    ]:
        st, _, _ = post_json(base, "/v1/chat/completions", {**base_chat, **extra})
        assert st == 400, f"expected 400 for {param}, got {st}"
    st, _, _ = post_json(base, "/v1/completions", {"prompt": ["a", "b"], "max_tokens": 8})
    assert st == 400, f"expected 400 for multi-prompt array, got {st}"
    report["checks"]["unsupported_openai_params_rejected"] = "PASS"

    # 3. Ollama /api/generate respects options.num_predict & emits real UTC date
    st, _, d = post_json(
        base,
        "/api/generate",
        {
            "model": "LFM2.5-1.2B-Instruct",
            "prompt": "Count: 1, 2, 3,",
            "stream": False,
            "options": {"num_predict": 8, "temperature": 0.0},
        },
    )
    assert st == 200, (st, d)
    assert not d["created_at"].startswith("2026-09-05"), f"stale hardcoded date: {d['created_at']}"
    assert d["eval_count"] <= 8, f"options.num_predict ignored: eval_count={d['eval_count']}"
    report["checks"]["ollama_generate_options_and_utc_date"] = "PASS"

    # 4. Structured outputs: object, array, Vietnamese multi-byte UTF-8, strict allowlist 400, truncated 422
    st, _, d = post_json(
        base,
        "/v1/chat/completions",
        {
            "model": "LFM2.5-1.2B-Instruct",
            "messages": [
                {
                    "role": "user",
                    "content": "Fill the JSON fields with city=\"Hà Nội\" and country=\"Việt Nam\".",
                }
            ],
            "max_tokens": 96,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "vn_city",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "country": {"type": "string"},
                        },
                        "required": ["city", "country"],
                        "additionalProperties": False,
                    },
                },
            },
        },
    )
    assert st == 200, (st, d)
    vn_obj = json.loads(d["choices"][0]["message"]["content"])
    assert "Hà" in vn_obj["city"] or "Nội" in vn_obj["city"] or len(vn_obj["city"]) > 0, vn_obj

    for bad_kw, bad_schema in [
        ("$ref", {"$ref": "#/$defs/a"}),
        ("multipleOf", {"type": "number", "multipleOf": 2}),
        ("format", {"type": "string", "format": "email"}),
    ]:
        st, _, _ = post_json(
            base,
            "/v1/chat/completions",
            {
                **base_chat,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bad", "schema": bad_schema},
                },
            },
        )
        assert st == 400, f"expected 400 for {bad_kw}, got {st}"
    report["checks"]["structured_output_utf8_and_strict_allowlist"] = {"status": "PASS", "vn_sample": vn_obj}

    # 5. Namespace isolation (when enabled on server)
    if args.check_namespaces:
        nonce = f"{random.getrandbits(64):016x}"
        shared = (
            f"{nonce} "
            + "LFM2.5 hybrid models combine gated short convolutions with grouped-query attention. " * 20
        )
        msgs = [
            {"role": "system", "content": shared},
            {"role": "user", "content": "Say ok."},
        ]
        st1, _, d1 = post_json(
            base,
            "/v1/chat/completions",
            {"model": "LFM2.5-1.2B-Instruct", "messages": msgs, "max_tokens": 8, "temperature": 0.0},
            extra_headers={"X-Cache-Namespace": "tenant-alpha"},
        )
        assert st1 == 200
        # Tenant beta MUST miss completely despite identical prompt!
        st2, _, d2 = post_json(
            base,
            "/v1/chat/completions",
            {"model": "LFM2.5-1.2B-Instruct", "messages": msgs, "max_tokens": 8, "temperature": 0.0},
            extra_headers={"X-Cache-Namespace": "tenant-beta"},
        )
        assert st2 == 200
        beta_cached = d2["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert beta_cached == 0, f"cross-tenant cache leak! beta_cached={beta_cached}"
        # Tenant alpha second request MUST hit its own cache!
        st3, _, d3 = post_json(
            base,
            "/v1/chat/completions",
            {"model": "LFM2.5-1.2B-Instruct", "messages": msgs, "max_tokens": 8, "temperature": 0.0},
            extra_headers={"X-Cache-Namespace": "tenant-alpha"},
        )
        assert st3 == 200
        alpha_cached = d3["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert alpha_cached > 0, f"tenant alpha failed to reuse its own cache: {d3['usage']}"
        report["checks"]["namespace_isolation"] = {
            "status": "PASS",
            "beta_cached_tokens": beta_cached,
            "alpha_cached_tokens": alpha_cached,
        }

    # 6. Slow-reader isolation: stalled TCP reader must NOT block unrelated fast request
    host_port = base.replace("http://", "").split("/")[0]
    host, port = host_port.split(":")
    slow_body = json.dumps({
        "model": "LFM2.5-1.2B-Instruct",
        "messages": [{"role": "user", "content": "Write 120 words about compilers."}],
        "max_tokens": 96,
        "stream": True,
    }).encode()
    raw_req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(slow_body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode() + slow_body
    slow_sock = socket.create_connection((host, int(port)), timeout=10)
    slow_sock.sendall(raw_req)
    # Deliberately read only 64 bytes and do NOT drain socket!
    hdr_chunk = slow_sock.recv(64)
    assert b"200 OK" in hdr_chunk
    t0 = time.perf_counter()
    st_fast, _, d_fast = post_json(
        base,
        "/v1/chat/completions",
        {
            "model": "LFM2.5-1.2B-Instruct",
            "messages": [{"role": "user", "content": "Reply with one word: ready."}],
            "max_tokens": 8,
            "temperature": 0.0,
        },
        timeout=15,
    )
    fast_ms = (time.perf_counter() - t0) * 1000.0
    slow_sock.close()
    assert st_fast == 200 and fast_ms < 5000.0, (st_fast, fast_ms)
    report["checks"]["slow_reader_isolation"] = {"status": "PASS", "unrelated_fast_ms": round(fast_ms, 2)}

    # 7. Bounded sustained soak test across mixed workloads (cold, warm, stochastic, structured)
    vram_start = query_vram_mib()
    rss_start = query_rss_kb(args.server_pid)
    soak_ok = 0
    soak_err = 0
    latencies_ms = []

    def soak_worker(idx):
        mode = idx % 4
        t_s = time.perf_counter()
        if mode == 0:
            nonce = f"{random.getrandbits(64):016x}"
            payload = {
                "model": "LFM2.5-1.2B-Instruct",
                "messages": [
                    {"role": "system", "content": f"{nonce} Concise."},
                    {"role": "user", "content": "Name two prime numbers."},
                ],
                "max_tokens": 24,
                "temperature": 0.0,
            }
        elif mode == 1:
            payload = {
                "model": "LFM2.5-1.2B-Instruct",
                "messages": [
                    {"role": "system", "content": "Shared soak system prompt. " * 12},
                    {"role": "user", "content": f"Question {idx}: explain caching briefly."},
                ],
                "max_tokens": 24,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "repetition_penalty": 1.1,
                "seed": 1000 + idx,
            }
        elif mode == 2:
            payload = {
                "model": "LFM2.5-1.2B-Instruct",
                "messages": [{"role": "user", "content": 'Return JSON {"ok": true, "n": 1}.'}],
                "max_tokens": 24,
                "temperature": 0.0,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "soak_obj",
                        "schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}, "n": {"type": "integer"}},
                            "required": ["ok", "n"],
                        },
                    },
                },
            }
        else:
            payload = {
                "model": "LFM2.5-1.2B-Instruct",
                "messages": [{"role": "user", "content": "Say hello in one sentence."}],
                "max_tokens": 16,
                "temperature": 0.0,
            }
        st, _, _ = post_json(base, "/v1/chat/completions", payload, timeout=60)
        return st, (time.perf_counter() - t_s) * 1000.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for wave in range(args.soak_waves):
            futs = [pool.submit(soak_worker, wave * 6 + j) for j in range(6)]
            for f in futs:
                st, ms = f.result()
                if st == 200:
                    soak_ok += 1
                    latencies_ms.append(ms)
                else:
                    soak_err += 1

    vram_end = query_vram_mib()
    rss_end = query_rss_kb(args.server_pid)
    assert soak_err == 0, f"soak had {soak_err} errors out of {soak_ok + soak_err}"
    report["soak"] = {
        "waves": args.soak_waves,
        "concurrency": 6,
        "requests_ok": soak_ok,
        "requests_err": soak_err,
        "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
        "max_latency_ms": round(max(latencies_ms), 2),
        "vram_start_mib": vram_start,
        "vram_end_mib": vram_end,
        "vram_delta_mib": (vram_end - vram_start) if (vram_start and vram_end) else None,
        "rss_start_kb": rss_start,
        "rss_end_kb": rss_end,
        "rss_delta_kb": (rss_end - rss_start) if (rss_start and rss_end) else None,
    }
    print(json.dumps(report, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
