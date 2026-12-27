"""Paired Campaign VII HTTP measurement. Run from the repository root."""
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import statistics as stats
import subprocess
import sys
import time
import urllib.request

from serving.bench_campaign_v_goodput import make_prompt

OUT = Path("docs/campaign_vii/verification")
BASE = "target/baseline/lfm25-inference-e27ef682"
NEW = "target/release/lfm25-inference"
PROFILE = "docs/serving/m35-adaptive-hardware-ps16.cost-model.json"
URL = "http://127.0.0.1:18958"
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))
ARMS = {
    "A": [BASE],
    "B": [NEW],
    "Q": [NEW, "--w4-policy", "docs/campaign_vii/policies/c7_q1_gptq_16_d05.json", "--w4-residency", "compressed"],
    "R": [BASE, "--w4-policy", "docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json", "--w4-residency", "compressed"],
    "M": [NEW, "--w4-policy", "docs/campaign_vii/policies/c7_m1_gptq_64.json", "--w4-residency", "compressed"],
}


@contextlib.contextmanager
def serve(arm, tag, namespaces=False):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 18958))
    env = os.environ.copy()
    if namespaces:
        env["LFM25_ENABLE_CACHE_NAMESPACES"] = "1"
    cmd = [*ARMS[arm], "--serve", URL.split("//")[1], "--hardware-profile", PROFILE]
    with (OUT / f"{tag}.log").open("w") as log:
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        try:
            for _ in range(450):
                if p.poll() is not None:
                    raise RuntimeError(f"server died, see {tag}.log")
                try:
                    with OPEN.open(URL + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(.2)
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


def request(prompt, limit=64):
    body = json.dumps(dict(model="LFM2.5-1.2B-Instruct", temperature=0, stream=True,
                           messages=[dict(role="user", content=prompt)], max_tokens=limit)).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    first = finish = usage = None
    output = hashlib.sha256()
    done = False
    with OPEN.open(req, timeout=60) as res:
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
            text = item.get("delta", {}).get("content")
            if text:
                first = first or time.perf_counter()
                output.update(text.encode())
            if item.get("finish_reason"):
                finish = item["finish_reason"]
                usage = obj.get("usage")
    end = time.perf_counter()
    if not (first and done and usage and finish == "length" and
            usage["completion_tokens"] == limit and usage["prompt_tokens"] > 0 and
            usage["total_tokens"] == usage["prompt_tokens"] + limit):
        raise RuntimeError(f"incomplete stream {finish=} {usage=} {done=}")
    return dict(tokens=limit, prompt=usage["prompt_tokens"],
                cached=usage["prompt_tokens_details"]["cached_tokens"],
                output=output.hexdigest()[:16], ttft=1000*(first-start),
                tpot=1000*(end-first)/(limit-1), total=1000*(end-start))


def wave(c, tag, limit=64):
    prompts = [f"[{tag} request {i}] Write a detailed technical explanation of how modern GPU memory hierarchies, L2 caches, and warp schedulers interact during matrix multiplication." for i in range(c)]
    with concurrent.futures.ThreadPoolExecutor(c) as pool:
        start = time.perf_counter()
        rows = list(pool.map(request, prompts, [limit]*c))
        elapsed = time.perf_counter()-start
    return dict(seconds=elapsed, rows=rows, rate=c*limit/elapsed)


def long_prompt(padding):
    return make_prompt(1150, "fixed") + " test"*padding


def calibrate():
    with serve("A", "token-count"):
        n = request(long_prompt(0), 4)["prompt"]
        pad = 1825-n
        probe = request(long_prompt(pad), 4)
        print(n, pad, probe, flush=True)
        if pad < 0 or probe["prompt"] != 1825:
            raise ValueError("unexpected tokenization")
        wave(16, "probe", 64)
        return pad


def trial(arm, index, pad):
    tag = f"trial-{index}-{arm}"
    with serve(arm, tag):
        wave(1, "warm", 16)
        wave(16, "warmgroup", 16)
        c1 = [wave(1, f"single {i}") for i in range(3)]
        c16 = [wave(16, f"batch {i}") for i in range(2)]
        cold = request(long_prompt(pad), 4)
        warm = request(long_prompt(pad), 4)
        if cold["prompt"] != 1825 or cold["cached"] or warm["cached"] < 1792:
            raise ValueError((cold, warm))
        summary = dict(tpot=stats.mean(w["rows"][0]["tpot"] for w in c1),
                       single=192/sum(w["seconds"] for w in c1),
                       batch=2048/sum(w["seconds"] for w in c16),
                       cold=cold["ttft"], warm=warm["ttft"])
        return dict(arm=arm, index=index, c1=c1, c16=c16, cold=cold, warm=warm, summary=summary)


def summarize(rows):
    result = {}
    for arm in ARMS:
        subset = [t for t in rows if t["arm"] == arm]
        values = [w["summary"] for w in subset]
        raw = [r for w in subset for batch in w["c16"] for r in batch["rows"]]
        quant = lambda xs: [sorted(xs)[math.ceil(len(xs)*p)-1] for p in (.5,.95,.99)]
        result[arm] = dict(median_min_max={k: [stats.median(x[k] for x in values), min(x[k] for x in values), max(x[k] for x in values)] for k in values[0]},
                           c16_p50_p95_p99={k:quant([x[k] for x in raw]) for k in ("tpot","ttft","total")})
    for a,b in ["AB","AQ","RM"]:
        effects = {}
        for key in rows[0]["summary"]:
            def get(label):
                return [r["summary"][key] for r in rows if r["arm"] == label]
            diffs = [100*(y/x-1) for x,y in zip(get(a),get(b),strict=True)]
            if len(diffs) != 6:
                raise ValueError("six matched blocks required")
            mean = stats.mean(diffs)
            margin = 2.570582 * stats.stdev(diffs) / math.sqrt(6)
            effects[key] = [mean, mean-margin, mean+margin]
        result[a+b] = effects
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pad = calibrate()
    path = OUT/"http.jsonl"
    records = []
    with path.open("w") as out:
        for b, order in enumerate(["ABQRM","MRQBA","QRMAB","BAMRQ","RMABQ","QBAMR"]):
            for arm in order:
                row = trial(arm, b, pad)
                row.update(padding=pad, sha256=hashlib.sha256(Path(ARMS[arm][0]).read_bytes()).hexdigest(), end=time.time())
                print(json.dumps(row), file=out, flush=True)
                print(b, arm, row["summary"], flush=True)
                records.append(row)
    (OUT/"http_summary.json").write_text(json.dumps(summarize(records),indent=2)+"\n")


if __name__ == "__main__":
    main()
