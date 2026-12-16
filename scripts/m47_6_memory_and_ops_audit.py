#!/usr/bin/env python3
"""M47.6 Memory-Capacity Reconciliation and Operational Consistency Audit.

Runs directly against the frozen Campaign VI release binary (80ca9e12):
1. Byte-level reconciliation of W4 payload, FP16 scale/zero metadata, retained weights,
   64 MiB dequant scratch, CUDA allocator/runtime overhead, peak VRAM, and KV capacity
   (reporting FP8 KV relative to equivalent FP8 KV baseline AND BF16 KV vs BF16 KV).
2. Live operational checks under W4 compressed serving (Q1 and M1):
   - Prefix-cache reuse (radix_cached_pages > 0 and warm TTFT drop)
   - Mid-stream client cancellation (clean abort, active_slots=0, kv_reserved_pages=0)
   - Mixed prefill/decode under concurrent burst & graph-cache reuse (zero OOM/spill)
"""
import concurrent.futures
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target/release/lfm25-inference")
MODEL = str(ROOT / "models/LFM2.5-1.2B-Instruct")
HW_PROFILE = str(ROOT / "docs/serving/m35-adaptive-hardware-ps16.cost-model.json")
Q1 = str(ROOT / "docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json")
B1 = str(ROOT / "docs/campaign_vi/policies/b1_prot_top40_g32_cvfp8.json")
M1 = str(ROOT / "docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json")


def nvidia_vram_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0].strip())


def fetch_metrics(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def start_server(port: int, extra_args: list[str], log_path: Path) -> tuple[subprocess.Popen, dict]:
    cmd = [
        BIN,
        "--serve",
        f"127.0.0.1:{port}",
        "--model",
        MODEL,
        "--hardware-profile",
        HW_PROFILE,
        *extra_args,
    ]
    logf = open(log_path, "w")
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        stdout=logf,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 60.0:
        if proc.poll() is not None:
            logf.close()
            raise RuntimeError(f"Server exited early ({proc.returncode}): {log_path.read_text()[-400:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.5) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    else:
        os.killpg(proc.pid, signal.SIGKILL)
        raise RuntimeError("Server startup timeout")
    time.sleep(0.4)
    logf.flush()
    logf.close()
    text = log_path.read_text()
    m_res = re.search(r"resident=([\d.]+)\s*MiB", text)
    m_drop = re.search(r"dropped_bf16=([\d.]+)\s*MiB", text)
    met = fetch_metrics(port)
    idle_vram = nvidia_vram_mib()
    return proc, {
        "resident_weight_mib": float(m_res.group(1)) if m_res else None,
        "dropped_bf16_mib": float(m_drop.group(1)) if m_drop else 0.0,
        "idle_vram_mib": idle_vram,
        "metrics_initial": met,
    }


def stop_server(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
    time.sleep(1.0)


def stream_chat(port: int, prompt: str, max_tokens: int = 48) -> dict:
    payload = json.dumps(
        {
            "model": "LFM2.5-1.2B-Instruct",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t = None
    last_t = None
    n_tok = 0
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = resp.status
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if delta:
                now = time.perf_counter()
                if first_t is None:
                    first_t = now
                last_t = now
                n_tok += 1
    t1 = time.perf_counter()
    return {
        "status": status,
        "tokens": n_tok,
        "ttft_ms": ((first_t or t1) - t0) * 1000.0,
        "tpot_ms": ((last_t - first_t) * 1000.0 / (n_tok - 1)) if (first_t and last_t and n_tok > 1) else 0.0,
    }


def cancel_stream_early(port: int, prompt: str, cancel_after_chunks: int = 3) -> int:
    payload = json.dumps(
        {
            "model": "LFM2.5-1.2B-Instruct",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128,
            "temperature": 0.0,
            "seed": 42,
            "stream": True,
        }
    ).encode("utf-8")
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + payload
    s = socket.create_connection(("127.0.0.1", port), timeout=15)
    s.sendall(req)
    buf = b""
    seen = 0
    try:
        while seen < cancel_after_chunks:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
            seen = buf.count(b"data: ")
    finally:
        s.close()
    return seen


def analytical_breakdown(policy_path: str | None) -> dict:
    inv = json.loads((ROOT / "docs/campaign_vi/m39_weight_inventory.json").read_text())
    sites = inv["projections"]

    w4_payload_b = 0
    w4_meta_b = 0
    bf16_linear_b = 0
    fp8_linear_b = 0
    w4_count = 0
    fp8_count = 0
    bf16_count = 0

    if policy_path is None:
        for s in sites:
            params = s["params"]
            bf16_linear_b += params * 2
            bf16_count += 1
            if s["decode_precision"].lower() == "fp8_e4m3":
                fp8_linear_b += params * 1
                fp8_count += 1
        dequant_scratch_b = 0
    else:
        w4_pol = json.loads(Path(policy_path).read_text())
        assign = w4_pol["site_assignments"]
        for s in sites:
            params = s["params"]
            mode = assign.get(s["site"], "bf16")
            if mode == "w4_asym_g32":
                w4_payload_b += params // 2
                w4_meta_b += (params // 32) * 4
                w4_count += 1
            elif mode == "w4_asym_g64":
                w4_payload_b += params // 2
                w4_meta_b += (params // 64) * 4
                w4_count += 1
            elif mode == "fp8_e4m3":
                bf16_linear_b += params * 2
                fp8_linear_b += params * 1
                fp8_count += 1
            else:
                bf16_linear_b += params * 2
                bf16_count += 1
        dequant_scratch_b = 16384 * 2048 * 2  # 64 MiB persistent PrefillWorkspace scratch

    # Note: lm_head is tied to embed_tokens in BF16 (256 MiB); inv["non_linear_bytes"] holds norms + conv1d.
    has_lm_head = any(s["site"] == "lm_head" for s in sites)
    embed_extra_b = 0 if has_lm_head else int(inv["embedding_bytes"])
    norms_and_conv_b = int(inv["non_linear_bytes"])

    total_logical_weights_b = w4_payload_b + w4_meta_b + bf16_linear_b + fp8_linear_b + embed_extra_b + norms_and_conv_b
    mib = 1024.0 * 1024.0
    return {
        "w4_sites": w4_count,
        "fp8_sites": fp8_count,
        "bf16_only_sites": bf16_count,
        "w4_payload_mib": round(w4_payload_b / mib, 2),
        "w4_scale_zero_mib": round(w4_meta_b / mib, 2),
        "retained_bf16_mib": round((bf16_linear_b + embed_extra_b + norms_and_conv_b) / mib, 2),
        "retained_fp8_mib": round(fp8_linear_b / mib, 2),
        "logical_weights_total_mib": round(total_logical_weights_b / mib, 2),
        "dequant_scratch_mib": round(dequant_scratch_b / mib, 2),
    }


def run_ops_stress(port: int, tag: str) -> dict:
    # 1. Prefix-cache reuse
    long_prefix = (
        "System architecture reference manual: "
        + " ".join(f"Section {i} specifies deterministic page-table locking and zero-copy KV block ownership across active decode slots." for i in range(28))
    )
    r_cold = stream_chat(port, long_prefix + " Question: Summarize section 1 in one sentence.", 32)
    met_after_cold = fetch_metrics(port)
    r_warm = stream_chat(port, long_prefix + " Question: Summarize section 2 in one sentence.", 32)
    met_after_warm = fetch_metrics(port)

    # 2. Mid-stream client cancellation (4 concurrent aborted streams)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(cancel_stream_early, port, f"Cancel test {i}: Write a 500-word essay about GPU memory hierarchies.", 3)
            for i in range(4)
        ]
        chunks_before_abort = [f.result() for f in futs]
    time.sleep(1.5)
    met_after_cancel = fetch_metrics(port)
    # Post-cancel recovery sanity request
    r_recover = stream_chat(port, "Reply with the word OK.", 8)

    # 3. Graph-cache reuse (C=1 repeated 3x) & Mixed prefill/decode burst under load (C=12)
    g_tpots = [stream_chat(port, f"Graph probe {i}: Explain CUDA graphs briefly.", 48)["tpot_ms"] for i in range(3)]
    peak_vram = nvidia_vram_mib()

    mixed_prompts = [
        long_prefix + f" Mixed long {i}: List three key invariants." if i < 4
        else f"Mixed short {i}: Write a detailed paragraph on FP16 vs BF16 dynamic range."
        for i in range(12)
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(stream_chat, port, p, 48) for p in mixed_prompts]
        # Sample VRAM while mixed burst is active
        for _ in range(6):
            peak_vram = max(peak_vram, nvidia_vram_mib())
            time.sleep(0.15)
        mixed_res = [f.result() for f in futs]
    time.sleep(0.5)
    met_final = fetch_metrics(port)
    peak_vram = max(peak_vram, nvidia_vram_mib())

    return {
        "tag": tag,
        "prefix_cache": {
            "cold_ttft_ms": round(r_cold["ttft_ms"], 2),
            "warm_ttft_ms": round(r_warm["ttft_ms"], 2),
            "ttft_speedup_pct": round((1.0 - r_warm["ttft_ms"] / r_cold["ttft_ms"]) * 100.0, 1) if r_cold["ttft_ms"] > 0 else 0.0,
            "radix_cached_pages_after_cold": met_after_cold.get("radix_cached_pages", 0),
            "radix_cached_pages_after_warm": met_after_warm.get("radix_cached_pages", 0),
        },
        "cancellation": {
            "aborted_clients": len(chunks_before_abort),
            "chunks_received_before_close": chunks_before_abort,
            "cancelled_total_metric": met_after_cancel.get("cancelled_total", 0),
            "active_slots_after_cancel": met_after_cancel.get("active_slots", -1),
            "kv_reserved_pages_after_cancel": met_after_cancel.get("kv_reserved_pages", -1),
            "post_cancel_recovery_ok": r_recover["status"] == 200 and r_recover["tokens"] > 0,
        },
        "graph_reuse_c1_tpots_ms": [round(x, 2) for x in g_tpots],
        "mixed_burst_c12": {
            "ok_count": sum(1 for r in mixed_res if r["status"] == 200 and r["tokens"] > 0),
            "total": len(mixed_res),
            "p50_tpot_ms": round(statistics.median(r["tpot_ms"] for r in mixed_res if r["tpot_ms"] > 0), 2),
            "peak_vram_mib": peak_vram,
            "wddm_spill_free": peak_vram < 8151,
            "active_slots_after_drain": met_final.get("active_slots", -1),
            "kv_reserved_pages_after_drain": met_final.get("kv_reserved_pages", -1),
            "kv_allocated_pages_after_drain": met_final.get("kv_allocated_pages", -1),
            "radix_cached_pages_after_drain": met_final.get("radix_cached_pages", -1),
            "admitted_total": met_final.get("admitted_total", 0),
            "completed_total": met_final.get("completed_total", 0),
            "rejected_total": met_final.get("rejected_total", 0),
        },
    }


def main() -> None:
    log_dir = ROOT / "target/campaign_v_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("default_fp8_bf16kv", None, "bf16", []),
        ("default_fp8_fp8kv", None, "fp8", ["--kv-fp8"]),
        ("q1_comp_bf16kv", Q1, "bf16", ["--w4-policy", Q1, "--w4-residency", "compressed"]),
        ("q1_comp_fp8kv", Q1, "fp8", ["--w4-policy", Q1, "--w4-residency", "compressed", "--kv-fp8"]),
        ("b1_comp_bf16kv", B1, "bf16", ["--w4-policy", B1, "--w4-residency", "compressed"]),
        ("b1_comp_fp8kv", B1, "fp8", ["--w4-policy", B1, "--w4-residency", "compressed", "--kv-fp8"]),
        ("m1_comp_bf16kv", M1, "bf16", ["--w4-policy", M1, "--w4-residency", "compressed"]),
        ("m1_comp_fp8kv", M1, "fp8", ["--w4-policy", M1, "--w4-residency", "compressed", "--kv-fp8"]),
    ]

    mem_rows = []
    ops_reports = []
    base_port = 18510

    for idx, (name, pol_path, kv_prec, extra_args) in enumerate(configs):
        port = base_port + idx
        log_path = log_dir / f"m47_6_{name}.log"
        ana = analytical_breakdown(pol_path)
        proc, info = start_server(port, extra_args, log_path)
        try:
            met = info["metrics_initial"]
            kv_pages = int(met["kv_total_pages"])
            kv_tokens = kv_pages * 16
            # KV page byte size for LFM2.5 (6 attn layers, 8 kv heads, 64 head_dim, K+V, page_size=16):
            # BF16: 6 * 2 * 16 * 8 * 64 * 2 = 196,608 B = 0.1875 MiB/page
            # FP8:  6 * 2 * 16 * 8 * 64 * 1 =  98,304 B = 0.09375 MiB/page
            bytes_per_page = 196608 if kv_prec == "bf16" else 98304
            kv_arena_mib = round((kv_pages * bytes_per_page) / (1024.0 * 1024.0), 1)
            peak_vram = info["idle_vram_mib"]

            if name in ("q1_comp_bf16kv", "m1_comp_bf16kv"):
                ops = run_ops_stress(port, name)
                ops_reports.append(ops)
                peak_vram = max(peak_vram, ops["mixed_burst_c12"]["peak_vram_mib"])

            # CUDA runtime + allocator pool + graphs + workspace overhead = idle_vram - weights - kv_arena
            res_w = info["resident_weight_mib"] if info["resident_weight_mib"] is not None else ana["logical_weights_total_mib"]
            cuda_pool_overhead_mib = round(info["idle_vram_mib"] - res_w - kv_arena_mib, 1)

            row = {
                "config": name,
                "kv_precision": kv_prec,
                "analytical": ana,
                "runtime_resident_weights_mib": info["resident_weight_mib"],
                "dropped_bf16_mib": info["dropped_bf16_mib"],
                "kv_total_pages": kv_pages,
                "kv_token_capacity": kv_tokens,
                "kv_arena_mib": kv_arena_mib,
                "idle_vram_mib": info["idle_vram_mib"],
                "peak_vram_mib": peak_vram,
                "cuda_runtime_pool_and_ws_mib": cuda_pool_overhead_mib,
            }
            mem_rows.append(row)
        finally:
            stop_server(proc)

    # Add relative KV capacity vs equivalent KV precision baseline
    bf16_base_pages = next(r["kv_total_pages"] for r in mem_rows if r["config"] == "default_fp8_bf16kv")
    fp8_base_pages = next(r["kv_total_pages"] for r in mem_rows if r["config"] == "default_fp8_fp8kv")
    for r in mem_rows:
        equiv_base = bf16_base_pages if r["kv_precision"] == "bf16" else fp8_base_pages
        r["kv_delta_vs_equiv_kv_baseline_pct"] = round(((r["kv_total_pages"] - equiv_base) / equiv_base) * 100.0, 2)
        r["kv_delta_vs_bf16kv_baseline_pct"] = round(((r["kv_total_pages"] - bf16_base_pages) / bf16_base_pages) * 100.0, 2)

    # Capture M46 remediation commit summary
    m46_stat = subprocess.check_output(["git", "show", "--stat", "--oneline", "c17d6cd"], cwd=ROOT, text=True)

    out_doc = {
        "binary": BIN,
        "vram_limit_mib": 8151,
        "bf16_kv_baseline_pages": bf16_base_pages,
        "fp8_kv_baseline_pages": fp8_base_pages,
        "memory_reconciliation": mem_rows,
        "operational_stress": ops_reports,
        "m46_remediation_commit_stat": m46_stat.strip().splitlines(),
    }
    out_path = ROOT / "docs/campaign_vi/m47_memory_ops_consistency.json"
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n")

    print("=== M47.6 Memory & KV Capacity Reconciliation (frozen 80ca9e12) ===")
    for r in mem_rows:
        a = r["analytical"]
        print(
            f"  {r['config']:20s} | W4={a['w4_payload_mib']:5.1f}+{a['w4_scale_zero_mib']:4.1f}M "
            f"retBF16={a['retained_bf16_mib']:6.1f}M FP8={a['retained_fp8_mib']:5.1f}M "
            f"scr={a['dequant_scratch_mib']:4.0f}M | KV={r['kv_total_pages']:5d}pg ({r['kv_token_capacity']:6d}tok, "
            f"{r['kv_delta_vs_equiv_kv_baseline_pct']:+5.1f}% vs equiv {r['kv_precision'].upper()}KV) | "
            f"VRAM idle={r['idle_vram_mib']} peak={r['peak_vram_mib']}MiB"
        )
    print("=== M47.6 Live Operational Stress (W4 Compressed Serving) ===")
    for o in ops_reports:
        pc, cn, mb = o["prefix_cache"], o["cancellation"], o["mixed_burst_c12"]
        print(
            f"  {o['tag']:16s} | prefix: cold={pc['cold_ttft_ms']}ms warm={pc['warm_ttft_ms']}ms ({pc['ttft_speedup_pct']:+.1f}%) radix_pg={pc['radix_cached_pages_after_warm']} | "
            f"cancel: metric={cn['cancelled_total_metric']} active={cn['active_slots_after_cancel']} resv={cn['kv_reserved_pages_after_cancel']} recov={cn['post_cancel_recovery_ok']} | "
            f"mixedC12: ok={mb['ok_count']}/{mb['total']} p50={mb['p50_tpot_ms']}ms peak={mb['peak_vram_mib']}MiB active={mb['active_slots_after_drain']} resv={mb['kv_reserved_pages_after_drain']}"
        )


if __name__ == "__main__":
    main()
