"""Loopback-only qualification, run after the paired pure workload study."""
import concurrent.futures as futures
import json
import subprocess
import sys
import time
import urllib.error

from m58_abba_serving_qualification import OUT, URL, make_prompt, request, serve, wave
from m47_6_memory_and_ops_audit import cancel_stream_early, fetch_metrics


def invoke(prompt):
    try:
        return request(prompt, 48)
    except urllib.error.HTTPError as e:
        return {"http": e.code, "body": e.read(240).decode()}
    except (RuntimeError, OSError) as e:
        return {"error": str(e)}


def mixed(block, overload=False):
    jobs = []
    with futures.ThreadPoolExecutor(48 if overload else 10) as pool:
        start = time.perf_counter()
        if overload:
            for i in range(48):
                jobs.append(pool.submit(invoke, make_prompt(1280, f"overload-{i}")))
        else:
            for i in range(8):
                jobs.append(pool.submit(invoke, f"[run {block} {i}] Write a long tutorial on how to read and validate a CSV file in Rust with examples and tests."))
            time.sleep(.08)
            for i in range(2):
                jobs.append(pool.submit(invoke, make_prompt(750, f"arrival-{block}-{i}")))
        rows = [j.result() for j in jobs]
        seconds = time.perf_counter()-start
    n = len(rows)
    ok = [r for r in rows if "tokens" in r]
    success = sum(r["ttft"] <= 400 and r["tpot"] <= 50 for r in ok)
    return dict(offered=n, completed=len(ok), slo=success, seconds=seconds,
                goodput=success/seconds, rows=rows)


def operational(arm, process):
    report = {}
    for test, args in [
        ("test_all_endpoints", []),
        ("test_resilience_soak", ["--server-pid", str(process.pid), "--check-namespaces",
                                  "--soak-waves", "32", "--output", str(OUT/f"soak-{arm}.json")])
    ]:
        with (OUT/f"{test}-{arm}.log").open("w") as f:
            result = subprocess.run([sys.executable, f"scripts/serving/{test}.py", URL, *args],
                                    stdout=f, stderr=subprocess.STDOUT, timeout=150)
        report[test] = result.returncode
    report["before"] = fetch_metrics(18958)
    with futures.ThreadPoolExecutor(4) as pool:
        report["interrupted_chunks"] = list(pool.map(
            lambda i: cancel_stream_early(18958, f"Cancel {i}. Write a long history of space travel.", 3),
            range(4)))
    time.sleep(1.5)
    report["after_cancel"] = fetch_metrics(18958)
    report["overload"] = mixed(0, True)
    time.sleep(.5)
    report["after_overload"] = fetch_metrics(18958)
    report["recovery"] = request("Write an essay about trees and soil.", 16)
    (OUT/f"operations-{arm}.json").write_text(json.dumps(report, indent=2)+"\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for block, order in enumerate(["ABQ","QBA","BQA","AQB","QAB","BAQ"]):
        for arm in order:
            with serve(arm, f"mix-{block}-{arm}") as proc:
                wave(8, "before", 24)
                row = mixed(block)
                row.update(arm=arm, block=block, metrics=fetch_metrics(18958))
                print(block, arm, row["completed"], row["slo"], row["goodput"], flush=True)
                results.append(row)
                (OUT/"mixed.json").write_text(json.dumps(results)+"\n")
    for arm in ["B","Q"]:
        with serve(arm, f"ops-{arm}", namespaces=True) as proc:
            operational(arm,proc)


if __name__ == "__main__":
    main()
