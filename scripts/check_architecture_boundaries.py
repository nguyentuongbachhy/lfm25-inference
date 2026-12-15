#!/usr/bin/env python3
"""
Automated architectural boundary & acyclic dependency checker for lfm25-inference.

Inspects production source files under `src/` (excluding `*_tests.rs` and
`#[cfg(test)]` test blocks) to verify:
  1. Zero textual `include!()` module coupling.
  2. Acyclic production module dependency DAG.
  3. Strict upward-dependency prohibition (e.g., cuda/ops/cache/scheduler/model
     never import engine/server/benchmark; pure-CPU core modules never import
     cudarc or cuda).
"""

import pathlib
import re
import sys
from collections import defaultdict

# Explicit allowed production cross-module dependencies (exact, honest DAG).
ALLOWED_DEPS = {
    "config": set(),
    "precision": set(),
    "tensor": set(),
    "tokenizer": set(),
    "cuda": {"tensor"},
    "weights": {"cuda", "tensor"},
    "cache": {"cuda", "tensor"},
    "scheduler": {"cuda", "precision", "tensor"},
    "ops": {"cache", "cuda", "precision", "tensor"},
    "generation": {"cuda", "ops", "tensor", "tokenizer"},
    "model": {"cache", "config", "cuda", "ops", "precision", "scheduler", "tensor", "weights"},
    "engine": {"cache", "config", "cuda", "generation", "model", "ops", "precision", "scheduler", "tensor", "tokenizer"},
    "server": {"cache", "engine", "generation", "scheduler", "tokenizer"},
    "benchmark": {"cache", "engine", "generation", "scheduler"},
}

# Pure-CPU modules compiled under `--no-default-features` must never touch cudarc/cuda.
PURE_CPU_FILES = [
    "src/config.rs",
    "src/precision.rs",
    "src/tokenizer.rs",
    "src/cache/allocator.rs",
    "src/cache/block_table.rs",
    "src/cache/page_size.rs",
    "src/cache/radix.rs",
    "src/scheduler/request.rs",
    "src/scheduler/slots.rs",
    "src/scheduler/cost_model.rs",
    "src/scheduler/planner.rs",
    "src/generation/grammar.rs",
]


def strip_cfg_test_tail(text: str) -> str:
    """Truncate trailing `#[cfg(test)] mod tests` blocks when auditing production imports."""
    m = re.search(r"^\s*#\[cfg\(test\)\]\s*mod\s+\w+", text, re.M)
    return text[: m.start()] if m else text


def extract_crate_deps(text: str, self_mod: str) -> set[str]:
    found = set()
    for m in re.finditer(r"crate::([a-zA-Z0-9_]+)", text):
        t = m.group(1)
        if t != self_mod:
            found.add(t)
    for m in re.finditer(r"use\s+crate::\{([^;]+)\};", text, re.S):
        body = m.group(1)
        depth = 0
        top = []
        for ch in body:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif depth == 0:
                top.append(ch)
        for item in "".join(top).split(","):
            item = item.strip()
            if not item:
                continue
            name = re.split(r"::|\s+", item)[0].strip()
            if name and name != self_mod and name != "self":
                found.add(name)
    return found


def find_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    visited: dict[str, int] = {}
    stack: list[str] = []
    cycles: list[list[str]] = []

    def dfs(node: str):
        visited[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            state = visited.get(nxt, 0)
            if state == 1:
                idx = stack.index(nxt)
                cycles.append(stack[idx:] + [nxt])
            elif state == 0:
                dfs(nxt)
        stack.pop()
        visited[node] = 2

    for n in sorted(graph):
        if visited.get(n, 0) == 0:
            dfs(n)
    return cycles


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent
    src_dir = root / "src"
    errors: list[str] = []
    observed: dict[str, set[str]] = defaultdict(set)

    for path in sorted(src_dir.rglob("*.rs")):
        rel = path.relative_to(src_dir)
        if any(part == "tests" for part in rel.parts) or path.name.endswith("_tests.rs"):
            continue
        mod = rel.parts[0].replace(".rs", "")
        raw = path.read_text(encoding="utf-8")
        if re.search(r"\binclude!\s*\(", raw):
            errors.append(f"forbidden include!() macro found in src/{rel}")
        if mod in ("lib", "main"):
            continue
        prod_text = strip_cfg_test_tail(raw)
        deps = extract_crate_deps(prod_text, mod)
        observed[mod].update(deps)

    # 1. Verify every observed edge is in the explicit allowed DAG.
    for mod, deps in sorted(observed.items()):
        if mod not in ALLOWED_DEPS:
            errors.append(f"unclassified top-level module 'src/{mod}' (update ALLOWED_DEPS)")
            continue
        illegal = deps - ALLOWED_DEPS[mod]
        if illegal:
            errors.append(f"boundary violation: {mod} -> {sorted(illegal)} (allowed: {sorted(ALLOWED_DEPS[mod])})")

    # 2. Verify acyclicity of production graph.
    cycles = find_cycles(observed)
    for cyc in cycles:
        errors.append(f"production dependency cycle detected: {' -> '.join(cyc)}")

    # 3. Verify pure-CPU modules never import cudarc or crate::cuda.
    for rel_file in PURE_CPU_FILES:
        p = root / rel_file
        if not p.exists():
            errors.append(f"expected pure-CPU file missing: {rel_file}")
            continue
        prod = strip_cfg_test_tail(p.read_text(encoding="utf-8"))
        if re.search(r"\bcudarc\b|crate::cuda\b", prod):
            errors.append(f"pure-CPU module {rel_file} references cudarc or crate::cuda")

    if errors:
        print("ARCHITECTURE BOUNDARY CHECK FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("ARCHITECTURE BOUNDARY CHECK PASSED (acyclic production DAG, 0 include!(), pure-CPU isolation verified):")
    for mod in sorted(ALLOWED_DEPS):
        print(f"  {mod:12s} -> {sorted(observed.get(mod, set()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
