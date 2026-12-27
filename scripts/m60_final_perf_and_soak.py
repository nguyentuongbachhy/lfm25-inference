#!/usr/bin/env python3
"""M60.7 Final-Revision Paired HTTP Qualification (with TOST non-inferiority) + M60.8 Extended 240-Request Soak."""
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import pathlib
import socket
import statistics as stats
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path("scripts").resolve()))
from serving.bench_campaign_v_goodput import make_prompt
from m47_6_memory_and_ops_audit import cancel_stream_early, fetch_metrics

OUT = pathlib.Path("docs/campaign_vii/m60")
TMP = pathlib.Path("target/m60_datasets")
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

BASE = "target/baseline/lfm25-inference-e27ef682"
NEW = "target/release/lfm25-inference"
PROFILE = "docs/serving/m35-adaptive-hardware-ps16.cost-model.json"
PORT = 18962
URL = f"http://127.0.0.1:{PORT}"
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))

ARMS = {
    "A": [BASE],
    "B": [NEW],
    "Q": [NEW, "--w4-policy", "docs/campaign_vii/policies/c7_q1_gptq_16_d05.json", "--w4-residency", "compressed"],
    "S": [NEW, "--w4-policy", "docs/campaign_vii/policies/c7_sens16_gptq_d05.json", "--w4-residency", "compressed"],
    "M": [NEW, "--w4-policy", "docs/campaign_vii/policies/c7_m1_gptq_64.json", "--w4-residency", "compressed"],
    "B_FP8KV": [NEW, "--kv-fp8"],
    "Q_FP8KV": [NEW, "--w4-policy", "docs/campaign_vii/policies/c7_q1_gptq_16_d05.json", "--w4-residency", "compressed", "--kv-fp8"],
}


def sample_gpu():
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=clocks.mem,temperature.gpu,power.draw,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "mem_mhz": int(float(parts[0])),
        "temp_c": int(float(parts[1])),
        "power_w": float(parts[2]),
        "vram_mib": int(float(parts[3])),
    }


@contextlib.contextmanager
def gpu_monitor():
    samples = []
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            try:
                samples.append(sample_gpu())
            except Exception:
                pass
            stop.wait(0.5)

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    try:
        yield samples
    finally:
        stop.set()
        th.join(timeout=2)


@contextlib.contextmanager
def serve(arm: str, tag: str, namespaces: bool = False):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))
    env = os.environ.copy()
    if namespaces:
        env["LFM25_ENABLE_CACHE_NAMESPACES"] = "1"
    cmd = [*ARMS[arm], "--serve", f"127.0.0.1:{PORT}", "--hardware-profile", PROFILE]
    log_file = TMP / f"m60_perf_{tag}.log"
    with log_file.open("w") as log:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        try:
            for _ in range(450):
                if p.poll() is not None:
                    raise RuntimeError(f"server {arm} died, see {log_file}")
                try:
                    with OPEN.open(URL + "/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(0.2)
            else:
                raise RuntimeError("startup timeout")
            yield p
        finally:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def request(prompt: str, limit: int = 64) -> dict:
    body = json.dumps(
        dict(
            model="LFM2.5-1.2B-Instruct",
            temperature=0,
            stream=True,
            messages=[dict(role="user", content=prompt)],
            max_tokens=limit,
        )
    ).encode()
    req = urllib.request.Request(
        URL + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    first = finish = usage = None
    done = False
    with OPEN.open(req, timeout=90) as res:
        for raw in res:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            obj = json.loads(data)
            item = obj["choices"][0]
            if item.get("delta", {}).get("content"):
                first = first or time.perf_counter()
            if item.get("finish_reason"):
                finish = item["finish_reason"]
                usage = obj.get("usage")
    end = time.perf_counter()
    if not (first and done and usage and finish == "length" and usage["completion_tokens"] == limit):
        raise RuntimeError(f"incomplete stream {finish=} {usage=} {done=}")
    return dict(
        tokens=limit,
        prompt=usage["prompt_tokens"],
        cached=usage["prompt_tokens_details"]["cached_tokens"],
        ttft=1000 * (first - start),
        tpot=1000 * (end - first) / (limit - 1),
        total=1000 * (end - start),
    )


def wave(c: int, tag: str, limit: int = 64) -> dict:
    prompts = [
        f"[{tag} req {i}] Write a detailed technical explanation of how modern GPU memory hierarchies, L2 caches, and warp schedulers interact during matrix multiplication."
        for i in range(c)
    ]
    with concurrent.futures.ThreadPoolExecutor(c) as pool:
        start = time.perf_counter()
        rows = list(pool.map(request, prompts, [limit] * c))
        elapsed = time.perf_counter() - start
    return dict(seconds=elapsed, rows=rows, rate=c * limit / elapsed)


def long_prompt(padding: int) -> str:
    return make_prompt(1150, "fixed") + " test" * padding


def calibrate_1825() -> int:
    with serve("A", "cal1825"):
        n = request(long_prompt(0), 4)["prompt"]
        pad = 1825 - n
        probe = request(long_prompt(pad), 4)
        assert pad >= 0 and probe["prompt"] == 1825, (n, pad, probe)
        return pad


def run_trial(arm: str, idx: int, pad: int) -> dict:
    with serve(arm, f"b{idx}_{arm}"):
        with gpu_monitor() as gpu_samples:
            wave(1, "warm", 16)
            wave(16, "warmgroup", 16)
            c1 = [wave(1, f"c1_{idx}_{i}") for i in range(3)]
            c8 = [wave(8, f"c8_{idx}_{i}") for i in range(2)]
            c16 = [wave(16, f"c16_{idx}_{i}") for i in range(2)]
            cold = request(long_prompt(pad), 4)
            warm = request(long_prompt(pad), 4)
            assert cold["prompt"] == 1825 and cold["cached"] == 0 and warm["cached"] >= 1792
            metrics = fetch_metrics(PORT)
    summary = dict(
        c1_tpot_ms=stats.mean(w["rows"][0]["tpot"] for w in c1),
        c1_tok_s=192 / sum(w["seconds"] for w in c1),
        c8_tok_s=1024 / sum(w["seconds"] for w in c8),
        c16_tok_s=2048 / sum(w["seconds"] for w in c16),
        cold_ttft_ms=cold["ttft"],
        warm_ttft_ms=warm["ttft"],
    )
    quant = lambda xs: [sorted(xs)[math.ceil(len(xs) * p) - 1] for p in (0.5, 0.95, 0.99)]
    c16_rows = [r for w in c16 for r in w["rows"]]
    gpu_sum = {
        "mem_mhz_median": stats.median(s["mem_mhz"] for s in gpu_samples) if gpu_samples else 0,
        "temp_c_max": max((s["temp_c"] for s in gpu_samples), default=0),
        "power_w_mean": round(stats.mean(s["power_w"] for s in gpu_samples), 2) if gpu_samples else 0,
        "vram_mib_max": max((s["vram_mib"] for s in gpu_samples), default=0),
    }
    return {
        "arm": arm,
        "block": idx,
        "summary": summary,
        "c16_quantiles": {k: quant([r[k] for r in c16_rows]) for k in ("tpot", "ttft", "total")},
        "gpu": gpu_sum,
        "scheduler_regime_calibration": metrics.get("regime_calibration", []),
    }


def paired_tost(xs: list[float], ys: list[float], margin_pct: float) -> dict:
    # t_crit for df = n-1, two-sided 95% (90% CI for alpha=0.05 TOST!)
    n = len(xs)
    t_95 = {3: 3.182446, 4: 2.776445, 5: 2.570582}[n - 1]
    t_90 = {3: 2.353363, 4: 2.131847, 5: 2.015048}[n - 1]
    diffs = [100.0 * (y / x - 1.0) for x, y in zip(xs, ys, strict=True)]
    mean = stats.mean(diffs)
    sd = stats.stdev(diffs)
    se = sd / math.sqrt(n)
    ci95 = [mean - t_95 * se, mean + t_95 * se]
    ci90 = [mean - t_90 * se, mean + t_90 * se]
    tost_equiv = ci90[0] >= -margin_pct and ci90[1] <= margin_pct
    return {
        "n_blocks": n,
        "mean_pct": round(mean, 3),
        "ci95_pct": [round(ci95[0], 3), round(ci95[1], 3)],
        "ci90_tost_pct": [round(ci90[0], 3), round(ci90[1], 3)],
        "tost_margin_pct": margin_pct,
        "tost_equivalent_alpha05": tost_equiv,
    }


def run_extended_soak_and_ops(arm: str) -> dict:
    print(f"\n=== M60.8 Extended 40-Wave (240-req) Soak & Operational Tests: {arm} ===", flush=True)
    rep = {"arm": arm}
    with serve(arm, f"soak_{arm}", namespaces=True) as proc:
        with gpu_monitor() as gpu_samples:
            # 1. All endpoints (verifies M60.5 BOS fix on /api/generate too!)
            ep_log = TMP / f"m60_endpoints_{arm}.log"
            with ep_log.open("w") as f:
                r_ep = subprocess.run(
                    [sys.executable, "scripts/serving/test_all_endpoints.py", URL],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    timeout=180,
                )
            rep["test_all_endpoints_rc"] = r_ep.returncode
            print(f"  test_all_endpoints rc={r_ep.returncode}", flush=True)

            # 2. Extended 40-wave x C=6 = 240-request soak + namespaces + slow-reader + UTF-8 JSON
            soak_json = TMP / f"m60_soak_{arm}.json"
            soak_log = TMP / f"m60_soak_{arm}.log"
            with soak_log.open("w") as f:
                r_soak = subprocess.run(
                    [
                        sys.executable,
                        "scripts/serving/test_resilience_soak.py",
                        URL,
                        "--server-pid",
                        str(proc.pid),
                        "--check-namespaces",
                        "--soak-waves",
                        "40",
                        "--output",
                        str(soak_json),
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    timeout=360,
                )
            rep["test_resilience_soak_rc"] = r_soak.returncode
            if soak_json.exists():
                rep["soak_data"] = json.loads(soak_json.read_text())
            print(f"  test_resilience_soak (40 waves = 240 reqs) rc={r_soak.returncode}", flush=True)

            # 3. 4x concurrent cancellation + slot/KV reclamation check
            rep["metrics_before_cancel"] = fetch_metrics(PORT)
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                rep["cancel_chunks"] = list(
                    pool.map(
                        lambda i: cancel_stream_early(PORT, f"Cancel test {i}: Write a long history of computing.", 3),
                        range(4),
                    )
                )
            time.sleep(1.5)
            rep["metrics_after_cancel"] = fetch_metrics(PORT)

            # 4. 48-request overload burst + recovery
            def inv(prompt):
                try:
                    return request(prompt, 32)
                except urllib.error.HTTPError as e:
                    return {"http": e.code, "body": e.read(200).decode(errors="ignore")}
                except Exception as e:
                    return {"error": str(e)}

            with concurrent.futures.ThreadPoolExecutor(48) as pool:
                t0 = time.perf_counter()
                ov_rows = list(pool.map(inv, [make_prompt(1280, f"ov-{i}") for i in range(48)]))
                ov_s = time.perf_counter() - t0
            ok_ov = [r for r in ov_rows if "tokens" in r]
            rej_503 = sum(1 for r in ov_rows if r.get("http") == 503)
            other_err = len(ov_rows) - len(ok_ov) - rej_503
            rep["overload_48"] = {
                "offered": 48,
                "completed_ok": len(ok_ov),
                "rejected_503": rej_503,
                "other_errors": other_err,
                "wall_s": round(ov_s, 2),
            }
            time.sleep(1.0)
            rep["metrics_after_overload"] = fetch_metrics(PORT)
            rep["recovery_request"] = request("Explain why caching improves performance in one sentence.", 16)
            rep["metrics_final"] = fetch_metrics(PORT)

        rep["gpu_telemetry"] = {
            "samples": len(gpu_samples),
            "mem_mhz_min": min((s["mem_mhz"] for s in gpu_samples), default=0),
            "mem_mhz_max": max((s["mem_mhz"] for s in gpu_samples), default=0),
            "temp_c_max": max((s["temp_c"] for s in gpu_samples), default=0),
            "power_w_max": max((s["power_w"] for s in gpu_samples), default=0),
            "vram_mib_start": gpu_samples[0]["vram_mib"] if gpu_samples else 0,
            "vram_mib_end": gpu_samples[-1]["vram_mib"] if gpu_samples else 0,
            "vram_mib_max": max((s["vram_mib"] for s in gpu_samples), default=0),
        }
    return rep


def main():
    base_sha = hashlib.sha256(pathlib.Path(BASE).read_bytes()).hexdigest()
    new_sha = hashlib.sha256(pathlib.Path(NEW).read_bytes()).hexdigest()
    print(f"Baseline SHA-256: {base_sha}", flush=True)
    print(f"Final M60 SHA-256: {new_sha}", flush=True)

    pad = calibrate_1825()
    print(f"Calibrated 1,825-token prompt padding = {pad}", flush=True)

    blocks = ["ABQSM", "MSQBA", "QSMAB", "BAMQS"]
    trials = []
    for b_idx, order in enumerate(blocks):
        for arm in order:
            row = run_trial(arm, b_idx, pad)
            trials.append(row)
            s = row["summary"]
            print(
                f"  block={b_idx} arm={arm} | C1={s['c1_tpot_ms']:.2f}ms ({s['c1_tok_s']:.1f}t/s) | C8={s['c8_tok_s']:.0f} | C16={s['c16_tok_s']:.0f} | cold={s['cold_ttft_ms']:.1f}ms warm={s['warm_ttft_ms']:.1f}ms | memclk={row['gpu']['mem_mhz_median']}MHz {row['gpu']['temp_c_max']}C {row['gpu']['power_w_mean']}W",
                flush=True,
            )

    # FP8 KV spot trials for B and Q
    fp8kv_trials = {}
    for arm in ["B_FP8KV", "Q_FP8KV"]:
        r = run_trial(arm, 0, pad)
        fp8kv_trials[arm] = r
        s = r["summary"]
        print(
            f"  FP8-KV arm={arm} | C1={s['c1_tpot_ms']:.2f}ms | C16={s['c16_tok_s']:.0f} | cold={s['cold_ttft_ms']:.1f}ms | vram={r['gpu']['vram_mib_max']}MiB",
            flush=True,
        )

    # Aggregate summaries & paired TOST comparisons
    arm_summary = {}
    metrics_keys = ["c1_tpot_ms", "c1_tok_s", "c8_tok_s", "c16_tok_s", "cold_ttft_ms", "warm_ttft_ms"]
    for arm in ["A", "B", "Q", "S", "M"]:
        sub = [t for t in trials if t["arm"] == arm]
        arm_summary[arm] = {
            "median": {k: round(stats.median(t["summary"][k] for t in sub), 3) for k in metrics_keys},
            "mean": {k: round(stats.mean(t["summary"][k] for t in sub), 3) for k in metrics_keys},
            "min_max": {
                k: [round(min(t["summary"][k] for t in sub), 3), round(max(t["summary"][k] for t in sub), 3)]
                for k in metrics_keys
            },
            "c16_p50_p95_p99_median_blocks": {
                q: [round(stats.median(t["c16_quantiles"][q][i] for t in sub), 3) for i in range(3)]
                for q in ("tpot", "ttft", "total")
            },
            "gpu_mem_mhz_median": stats.median(t["gpu"]["mem_mhz_median"] for t in sub),
            "gpu_power_w_mean": round(stats.mean(t["gpu"]["power_w_mean"] for t in sub), 2),
            "gpu_temp_c_max": max(t["gpu"]["temp_c_max"] for t in sub),
            "gpu_vram_mib_max": max(t["gpu"]["vram_mib_max"] for t in sub),
            "scheduler_calibration_last_block": sub[-1]["scheduler_regime_calibration"],
        }

    paired = {}
    margins = {
        "c1_tpot_ms": 2.5,
        "c1_tok_s": 2.5,
        "c8_tok_s": 2.5,
        "c16_tok_s": 2.5,
        "cold_ttft_ms": 2.5,
        "warm_ttft_ms": 5.0,
    }
    for pair_name, a, b in [("A_vs_B", "A", "B"), ("A_vs_Q", "A", "Q"), ("A_vs_S", "A", "S"), ("A_vs_M", "A", "M")]:
        xs_by_k = {k: [t["summary"][k] for t in trials if t["arm"] == a] for k in metrics_keys}
        ys_by_k = {k: [t["summary"][k] for t in trials if t["arm"] == b] for k in metrics_keys}
        paired[pair_name] = {k: paired_tost(xs_by_k[k], ys_by_k[k], margins[k]) for k in metrics_keys}

    perf_doc = {
        "baseline_binary": BASE,
        "baseline_sha256": base_sha,
        "final_binary": NEW,
        "final_sha256": new_sha,
        "prompt_tokens_cold_warm": 1825,
        "blocks": blocks,
        "arm_summary": arm_summary,
        "paired_comparisons": paired,
        "fp8_kv_spot": fp8kv_trials,
        "raw_trials": trials,
    }
    (OUT / "m60_final_performance_matrix.json").write_text(json.dumps(perf_doc, indent=2) + "\n")
    print("\nWrote docs/campaign_vii/m60/m60_final_performance_matrix.json", flush=True)

    # M60.8 Extended Soak & Operational Resilience for B (Default FP8) and Q (c7_q1_gptq_16_d05)
    ops_reports = {}
    for arm in ["B", "Q"]:
        ops_reports[arm] = run_extended_soak_and_ops(arm)
    (OUT / "m60_extended_soak_raw.json").write_text(json.dumps(ops_reports, indent=2) + "\n")
    print("Wrote docs/campaign_vii/m60/m60_extended_soak_raw.json", flush=True)


if __name__ == "__main__":
    main()
