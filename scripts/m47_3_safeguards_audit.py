#!/usr/bin/env python3
"""M47.3 live runtime safeguard verification against the frozen Campaign VI binary."""
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = str(ROOT / "target/release/lfm25-inference")
MODEL = str(ROOT / "models/LFM2.5-1.2B-Instruct")
Q1 = ROOT / "docs/campaign_vi/policies/q1_prot_top16_g32_cvfp8.json"
M1 = ROOT / "docs/campaign_vi/policies/m1_prot_top64_g32_lmfp8.json"


def run_cli(args: list[str], timeout: int = 90) -> tuple[int, str, str]:
    p = subprocess.run(
        [BIN, "--model", MODEL, *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return p.returncode, p.stdout, p.stderr


def main() -> None:
    results = []
    base_pol = json.loads(Q1.read_text())

    def record(name: str, expect_fail: bool, rc: int, stdout: str, stderr: str) -> None:
        ok = (rc != 0) if expect_fail else (rc == 0)
        msg = (stderr.strip().splitlines()[-1] if stderr.strip() else stdout.strip().splitlines()[-1] if stdout.strip() else "")
        results.append(
            {
                "check": name,
                "expect_fail": expect_fail,
                "exit_code": rc,
                "passed": ok,
                "diagnostic": msg[:200],
            }
        )
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:42s} exit={rc:3d} | {msg[:100]}")

    # 1. Default execution (no --w4-policy): must stay FP8 decode + BF16 prefill
    rc, out, err = run_cli(["--prompt", "Hello", "--max-new-tokens", "2"])
    w4_not_loaded = "w4" not in (out + err).lower()
    results.append(
        {
            "check": "default_no_w4_auto_load",
            "expect_fail": False,
            "exit_code": rc,
            "passed": rc == 0 and w4_not_loaded,
            "diagnostic": "default FP8 path ran with zero W4 activation" if w4_not_loaded else (err + out)[:180],
        }
    )
    print(f"  [{'PASS' if (rc == 0 and w4_not_loaded) else 'FAIL'}] {'default_no_w4_auto_load':42s} exit={rc:3d}")

    # 2. Incompatible prefill precision + compressed residency
    for pp in ("mxfp8-mlp", "mxfp8-all", "fp8-frontier"):
        rc, out, err = run_cli([
            "--w4-policy", str(M1),
            "--w4-residency", "compressed",
            "--prefill-precision", pp,
            "--prompt", "Hi",
            "--max-new-tokens", "1",
        ])
        record(f"reject_compressed_with_{pp}", True, rc, out, err)

    # 3. Incompatible calibration/eval/benchmark flags with --w4-policy
    for flag, val in [
        ("--calibrate-fp8", "docs/campaign_vi/m41_datasets.json"),
        ("--benchmark-fp8", "docs/benchmarks/fp8/selected-policy.json"),
    ]:
        rc, out, err = run_cli(["--w4-policy", str(Q1), flag, val])
        record(f"reject_w4_with_{flag.lstrip('-')}", True, rc, out, err)

    # 4. Malformed / provenance-violating / unsupported policy JSONs
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        # 4a. Malformed JSON
        p = td_path / "malformed.json"
        p.write_text("{not valid json")
        rc, out, err = run_cli(["--w4-policy", str(p), "--prompt", "Hi", "--max-new-tokens", "1"])
        record("reject_malformed_json", True, rc, out, err)

        # 4b. Wrong schema_version
        bad = dict(base_pol, schema_version=2)
        p = td_path / "bad_schema.json"
        p.write_text(json.dumps(bad))
        rc, out, err = run_cli(["--w4-policy", str(p), "--prompt", "Hi", "--max-new-tokens", "1"])
        record("reject_bad_schema_version", True, rc, out, err)

        # 4c. Legacy bf16 scale_zero recipe
        bad = dict(base_pol, quantization_recipe="w4a16_asymmetric_bf16_scale_zero_mse_clip")
        p = td_path / "bad_recipe.json"
        p.write_text(json.dumps(bad))
        rc, out, err = run_cli(["--w4-policy", str(p), "--prompt", "Hi", "--max-new-tokens", "1"])
        record("reject_wrong_quantization_recipe", True, rc, out, err)

        # 4d. Mismatched model SHA-256 prefix
        bad = dict(base_pol, model_weights_sha256_prefix="deadbeef")
        p = td_path / "bad_sha.json"
        p.write_text(json.dumps(bad))
        rc, out, err = run_cli(["--w4-policy", str(p), "--prompt", "Hi", "--max-new-tokens", "1"])
        record("reject_mismatched_model_sha256", True, rc, out, err)

        # 4e. Short (<8 char) SHA-256 prefix
        bad = dict(base_pol, tokenizer_sha256_prefix="df1d")
        p = td_path / "short_sha.json"
        p.write_text(json.dumps(bad))
        rc, out, err = run_cli(["--w4-policy", str(p), "--prompt", "Hi", "--max-new-tokens", "1"])
        record("reject_short_sha256_prefix", True, rc, out, err)

        # 4f. Unsupported mse_clip_grid
        bad = dict(base_pol, mse_clip_grid=16)
        p = td_path / "bad_grid.json"
        p.write_text(json.dumps(bad))
        rc, out, err = run_cli(["--w4-policy", str(p), "--prompt", "Hi", "--max-new-tokens", "1"])
        record("reject_unsupported_mse_clip_grid", True, rc, out, err)

        # 4g. Unknown projection site name
        bad = dict(base_pol, site_assignments={"layers.99.feed_forward.w2": "w4_asym_g32"})
        p = td_path / "bad_site.json"
        p.write_text(json.dumps(bad))
        rc, out, err = run_cli(["--w4-policy", str(p), "--prompt", "Hi", "--max-new-tokens", "1"])
        record("reject_unknown_site_name", True, rc, out, err)

        # 4h. Explicit opt-in W4 run succeeds and reports policy/residency
        rc, out, err = run_cli(["--w4-policy", str(Q1), "--prompt", "Hello", "--max-new-tokens", "2"])
        record("explicit_opt_in_q1_succeeds", False, rc, out, err)
        q1_stderr_lines = [ln for ln in err.splitlines() if "w4" in ln.lower() or "policy" in ln.lower() or "bf16" in ln.lower()]

    passed = sum(1 for r in results if r["passed"])
    out_doc = {
        "binary": BIN,
        "total_checks": len(results),
        "passed": passed,
        "all_passed": passed == len(results),
        "q1_startup_banner_lines": q1_stderr_lines,
        "checks": results,
    }
    out_path = ROOT / "docs/campaign_vi/m47_safeguards_audit.json"
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n")
    print(f"Summary: {passed}/{len(results)} safeguard checks passed. Saved {out_path}")
    if q1_stderr_lines:
        print("Q1 startup diagnostics:")
        for ln in q1_stderr_lines[:6]:
            print(" ", ln)
    assert passed == len(results), "One or more safeguard checks failed!"


if __name__ == "__main__":
    main()
