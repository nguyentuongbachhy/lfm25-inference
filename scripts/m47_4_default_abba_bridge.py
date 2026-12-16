#!/usr/bin/env python3
"""M47.4 bounded paired ABBA default-path performance bridge (Campaign V vs Campaign VI).

Compares frozen Campaign V binary (A) against frozen Campaign VI binary (B) under
identical default FP8 serving flags across 6 order-balanced pairs (AB, BA, AB, BA, AB, BA)
at C=1, C=8, and C=16 using /v1/chat/completions streaming SSE with 95% Student-t CIs.
"""
import concurrent.futures
import json
import math
import os
import signal
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN_A = str(ROOT / "target/baseline/lfm25-inference-campaign-v-prebuilt")
BIN_B = str(ROOT / "target/release/lfm25-inference")
MODEL = str(ROOT / "models/LFM2.5-1.2B-Instruct")
HW_PROFILE = str(ROOT / "docs/serving/m35-adaptive-hardware-ps16.cost-model.json")

SEQUENCE = ["A", "B", "B", "A", "A", "B", "B", "A", "A", "B", "B", "A"]
T_CRIT_DF5_95 = 2.57058  # two-sided 95% Student-t critical value for df = 5 (6 pairs)


def wait_ready(port: int, timeout_s: float = 45.0) -> None:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Server on port {port} did not become ready within {timeout_s}s")


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p) - 1))
    return s[idx]


def stream_chat(port: int, prompt: str, max_tokens: int) -> dict:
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
    first_tok_t = None
    last_tok_t = None
    n_tok = 0
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = resp.status
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if delta:
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                last_tok_t = now
                n_tok += 1
    t_end = time.perf_counter()
    ttft_ms = ((first_tok_t or t_end) - t0) * 1000.0
    tpot_ms = (
        ((last_tok_t - first_tok_t) * 1000.0 / (n_tok - 1))
        if (first_tok_t and last_tok_t and n_tok > 1)
        else 0.0
    )
    return {
        "status": status,
        "tokens": n_tok,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "total_ms": (t_end - t0) * 1000.0,
    }


def run_wave(port: int, concurrency: int, wave_id: int, max_tokens: int) -> dict:
    prompts = [
        f"Topic {wave_id}-{i}: Write a long, detailed, multi-paragraph technical explanation of paged virtual memory, multi-level page tables, TLB shootdowns, and hugepage tradeoffs in Linux."
        for i in range(concurrency)
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(stream_chat, port, p, max_tokens) for p in prompts]
        res = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    ok = [r for r in res if r["status"] == 200 and r["tokens"] > 1]
    total_toks = sum(r["tokens"] for r in ok)
    return {
        "ok": len(ok),
        "total": concurrency,
        "total_tokens": total_toks,
        "wall_s": wall_s,
        "agg_tok_s": total_toks / wall_s if wall_s > 0 else 0.0,
        "ttfts": [r["ttft_ms"] for r in ok],
        "tpots": [r["tpot_ms"] for r in ok],
    }


def measure_server(port: int, run_idx: int) -> dict:
    # Warm up C=1, C=8, C=16 CUDA graphs & workspaces
    run_wave(port, 1, 900 + run_idx * 10, 16)
    run_wave(port, 8, 901 + run_idx * 10, 16)
    run_wave(port, 16, 902 + run_idx * 10, 16)

    out = {}
    for conc, waves in [(1, 4), (8, 2), (16, 2)]:
        all_ttft, all_tpot, all_tps = [], [], []
        ok_cnt = 0
        tot_cnt = 0
        tot_toks = 0
        for w in range(waves):
            res = run_wave(port, conc, run_idx * 100 + conc * 10 + w, 64)
            ok_cnt += res["ok"]
            tot_cnt += res["total"]
            tot_toks += res["total_tokens"]
            all_ttft.extend(res["ttfts"])
            all_tpot.extend(res["tpots"])
            all_tps.append(res["agg_tok_s"])
        assert ok_cnt == tot_cnt and tot_toks > 0, f"Failed requests in C{conc}: {ok_cnt}/{tot_cnt}"
        out[f"C{conc}"] = {
            "ok": ok_cnt,
            "total": tot_cnt,
            "total_tokens": tot_toks,
            "agg_tok_s": statistics.mean(all_tps),
            "ttft_p50_ms": percentile(all_ttft, 0.50),
            "ttft_p95_ms": percentile(all_ttft, 0.95),
            "tpot_p50_ms": percentile(all_tpot, 0.50),
            "tpot_p95_ms": percentile(all_tpot, 0.95),
            "tpot_mean_ms": statistics.mean(all_tpot),
        }
    return out


def paired_stats(a_vals: list[float], b_vals: list[float]) -> dict:
    diffs = [b - a for a, b in zip(a_vals, b_vals)]
    n = len(diffs)
    mean_a = statistics.mean(a_vals)
    mean_b = statistics.mean(b_vals)
    sd_a = statistics.stdev(a_vals) if n > 1 else 0.0
    sd_b = statistics.stdev(b_vals) if n > 1 else 0.0
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 0 else 0.0
    ci_half = T_CRIT_DF5_95 * se_d
    t_stat = mean_d / se_d if se_d > 1e-12 else 0.0
    pct_delta = (mean_d / mean_a * 100.0) if abs(mean_a) > 1e-12 else 0.0
    ci_pct_lo = ((mean_d - ci_half) / mean_a * 100.0) if abs(mean_a) > 1e-12 else 0.0
    ci_pct_hi = ((mean_d + ci_half) / mean_a * 100.0) if abs(mean_a) > 1e-12 else 0.0
    return {
        "mean_a": mean_a,
        "sd_a": sd_a,
        "mean_b": mean_b,
        "sd_b": sd_b,
        "paired_delta": mean_d,
        "paired_delta_pct": pct_delta,
        "ci95_pct_lo": ci_pct_lo,
        "ci95_pct_hi": ci_pct_hi,
        "t_stat_df5": t_stat,
        "statistically_significant_95": (ci_pct_lo > 0.0) or (ci_pct_hi < 0.0),
    }


def main() -> None:
    runs = []
    base_port = 18480
    for idx, arm in enumerate(SEQUENCE):
        port = base_port + idx
        binary = BIN_A if arm == "A" else BIN_B
        cmd = [
            binary,
            "--serve",
            f"127.0.0.1:{port}",
            "--model",
            MODEL,
            "--hardware-profile",
            HW_PROFILE,
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            wait_ready(port)
            metrics = measure_server(port, idx)
            runs.append({"run_idx": idx, "arm": arm, "metrics": metrics})
            c1, c8, c16 = metrics["C1"], metrics["C8"], metrics["C16"]
            print(
                f"  run {idx:2d} [{arm}] | "
                f"C1 tpot={c1['tpot_p50_ms']:.2f}ms ({c1['agg_tok_s']:5.1f}t/s) | "
                f"C8 tpot={c8['tpot_p50_ms']:.2f}ms ({c8['agg_tok_s']:6.1f}t/s) | "
                f"C16 tpot={c16['tpot_p50_ms']:.2f}ms ({c16['agg_tok_s']:6.1f}t/s)",
                flush=True,
            )
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            time.sleep(1.0)

    summary = {}
    for conc in ("C1", "C8", "C16"):
        summary[conc] = {}
        for metric in ("agg_tok_s", "tpot_p50_ms", "tpot_p95_ms", "ttft_p50_ms", "ttft_p95_ms"):
            a_pair, b_pair = [], []
            for p in range(0, len(runs), 2):
                r1, r2 = runs[p], runs[p + 1]
                a_r = r1 if r1["arm"] == "A" else r2
                b_r = r2 if r1["arm"] == "A" else r1
                a_pair.append(a_r["metrics"][conc][metric])
                b_pair.append(b_r["metrics"][conc][metric])
            summary[conc][metric] = paired_stats(a_pair, b_pair)

    report = {
        "arm_a": "campaign_v_frozen_a0fa9b89",
        "arm_b": "campaign_vi_default_80ca9e12",
        "sequence": SEQUENCE,
        "pairs": 6,
        "runs": runs,
        "paired_summary": summary,
    }
    out_path = ROOT / "docs/campaign_vi/m47_default_abba_bridge.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print("=== M47.4 Paired ABBA Summary (6 pairs, 95% Student-t CI) ===")
    for conc in ("C1", "C8", "C16"):
        s_tps = summary[conc]["agg_tok_s"]
        s_tpot = summary[conc]["tpot_p50_ms"]
        s_p95 = summary[conc]["tpot_p95_ms"]
        s_ttft = summary[conc]["ttft_p50_ms"]
        print(
            f"  {conc:3s}: tok/s A={s_tps['mean_a']:6.1f} B={s_tps['mean_b']:6.1f} ({s_tps['paired_delta_pct']:+5.2f}%, 95%CI [{s_tps['ci95_pct_lo']:+.2f}%, {s_tps['ci95_pct_hi']:+.2f}%] sig={s_tps['statistically_significant_95']}) | "
            f"TPOTp50 A={s_tpot['mean_a']:.2f} B={s_tpot['mean_b']:.2f} ({s_tpot['paired_delta_pct']:+.2f}%, 95%CI [{s_tpot['ci95_pct_lo']:+.2f}%, {s_tpot['ci95_pct_hi']:+.2f}%]) | "
            f"TPOTp95 A={s_p95['mean_a']:.2f} B={s_p95['mean_b']:.2f} | "
            f"TTFTp50 A={s_ttft['mean_a']:.1f} B={s_ttft['mean_b']:.1f}"
        )


if __name__ == "__main__":
    main()
