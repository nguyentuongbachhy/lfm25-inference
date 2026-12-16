#!/usr/bin/env python3
"""Token-efficient logged command wrapper for Campaign V verification and benchmarks.

Redirects stdout and stderr to local files, preserves exit status, reports elapsed time
and evidence paths, and prints bounded diagnostic excerpts (<=25 lines on success,
<=50 lines on failure).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

DIAG_RE = re.compile(
    r"(error\[|error:|warning:|FAILED|test result:|passed|failed|PANIC|panicked|"
    r"TTFT|TPOT|prefill|decode|tok/s|ms|MiB|VRAM|NLL|PPL|cosine|NRMSE|KL|top-?1|"
    r"ERROR SUMMARY|COMPUTE-SANITIZER|Finished|Compiling|Running)",
    re.IGNORECASE,
)


def extract_lines(text: str, max_lines: int, failed: bool) -> list[str]:
    lines = [ln.rstrip("\n") for ln in text.splitlines() if ln.strip()]
    if len(lines) <= max_lines:
        return lines
    if failed:
        # Prioritize error lines plus tail context
        err_lines = [ln for ln in lines if DIAG_RE.search(ln)]
        tail_budget = min(20, max_lines // 2)
        head_budget = max_lines - tail_budget
        picked = err_lines[-head_budget:] if err_lines else lines[:head_budget]
        tail = lines[-tail_budget:]
        combined = []
        seen = set()
        for ln in picked + ["--- tail ---"] + tail:
            if ln not in seen or ln == "--- tail ---":
                combined.append(ln)
                seen.add(ln)
        return combined[:max_lines]
    # Normal execution: prioritize summary/diagnostic tail
    tail = lines[-max_lines:]
    return tail


def main() -> int:
    parser = argparse.ArgumentParser(description="Logged command runner")
    parser.add_argument("--name", required=True, help="Short slug for log files")
    parser.add_argument(
        "--log-dir",
        default="target/campaign_v_logs",
        help="Directory for stdout/stderr/meta logs",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=None,
        help="Override max printed diagnostic lines",
    )
    parser.add_argument(
        "--cwd",
        default=None,
        help="Working directory for the command",
    )
    parser.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Command to execute (prefix with --)",
    )
    args = parser.parse_args()
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("run_logged.py: missing command after --", file=sys.stderr)
        return 2

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = f"{ts}_{args.name}"
    stdout_path = log_dir / f"{prefix}.stdout.log"
    stderr_path = log_dir / f"{prefix}.stderr.log"
    meta_path = log_dir / f"{prefix}.meta.json"

    t0 = time.monotonic()
    with open(stdout_path, "wb") as out_f, open(stderr_path, "wb") as err_f:
        proc = subprocess.run(cmd, stdout=out_f, stderr=err_f, cwd=args.cwd)
    elapsed_s = time.monotonic() - t0

    meta = {
        "name": args.name,
        "cmd": cmd,
        "cwd": args.cwd or os.getcwd(),
        "exit_code": proc.returncode,
        "elapsed_s": round(elapsed_s, 3),
        "timestamp_utc": ts,
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    failed = proc.returncode != 0
    max_lines = args.max_lines if args.max_lines is not None else (45 if failed else 25)
    stdout_text = stdout_path.read_text(encoding="utf-8", errors="replace")
    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")

    print(
        f"[run_logged] name={args.name} exit={proc.returncode} elapsed={elapsed_s:.2f}s "
        f"stdout={stdout_path} stderr={stderr_path}"
    )
    combined = stdout_text
    if stderr_text.strip():
        combined = (combined + "\n" if combined.strip() else "") + stderr_text
    excerpt = extract_lines(combined, max_lines=max_lines, failed=failed)
    for ln in excerpt:
        print(ln)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
