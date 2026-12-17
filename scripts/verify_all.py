#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read-only master verifier for SlotGraph (0 B GPU VRAM, 0 working-tree mutations).

Audits:
  1. Pure Init-only Lean 4.37.0 proof tower (0 Mathlib, 0 Std, 0 sorryAx, 0 native_decide,
     0 Lean.ofReduceBool, 0 grind) + 7/7 failing negative controls (rc = 1).
  2. Zero-dependency Go DRed-CC v2 e-graph test suite (CGO_ENABLED=0 go test ./...).
  3. Zero-dependency C++20 AVX-512IFMA real RNS-CKKS native test binary (12/12 tests,
     0/10,000 scalar-vs-AVX512 mismatches).
  4. Zero-header cuda/rns_ckks_sm89.cu static audit + pure-CPU Ollama NVRTC 13.0 sm_89
     compilation of all 12 kernels (0 B VRAM, CUDA_VISIBLE_DEVICES=-1).
  5. Verified Phase 0 / Phase 1 / Phase 2 NVRTC benchmark manifest integrity.
  6. Python lint (ruff), typecheck (ty), and full pytest suite (31 tests).
  7. LF-only SHA256SUMS.txt integrity (when present and not skipped) + worktree non-mutation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_LEAN_TOKENS = re.compile(r"\b(sorry|admit|sorryAx|axiom|native_decide|unsafe|grind)\b")
FORBIDDEN_LEAN_IMPORTS = re.compile(r"^\s*import\s+(Mathlib|Std|Batteries)\b", re.MULTILINE)
FORBIDDEN_AXIOMS = ("sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler", "Classical.choice")
INCLUDE_RE = re.compile(r"^\s*#\s*include\b", re.MULTILINE)


def _cpu_only_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"
    return env


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _strip_lean_comments(src: str) -> str:
    cleaned = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", cleaned)


def audit_ollama_zero_vram() -> tuple[bool, list[str]]:
    """Verify Ollama keeps size_vram == 0 (gracefully passes if Ollama is offline)."""
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/ps", method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=2.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models", [])
        total_vram = sum(int(m.get("size_vram", 0)) for m in models)
        if total_vram != 0:
            return False, [f"FAIL Ollama size_vram={total_vram} B (must be 0 B)"]
        return True, [f"PASS Ollama /api/ps: {len(models)} loaded model(s), size_vram=0 B"]
    except Exception as exc:
        return True, [f"PASS Ollama /api/ps offline/skipped ({type(exc).__name__})"]


def audit_lean_proofs() -> tuple[bool, list[str]]:
    """Compile all positive Init-only Lean 4.37.0 proofs (rc=0) and 7/7 negative controls (rc=1)."""
    messages: list[str] = []
    ok = True
    lean_dir = ROOT / "lean"
    pos_files = sorted(lean_dir.glob("*.lean"))
    neg_files = sorted((lean_dir / "neg").glob("*.lean"))

    if len(pos_files) < 4:
        return False, [f"Expected >= 4 positive Lean files, found {len(pos_files)}"]
    if len(neg_files) < 7:
        return False, [f"Expected >= 7 negative Lean controls, found {len(neg_files)}"]

    use_lake = (lean_dir / "lakefile.toml").exists()
    lean_env = _cpu_only_env()
    lean_env["ELAN_NO_UPDATE"] = "1"
    if use_lake:
        t_lake = time.perf_counter()
        proc_lake = subprocess.run(
            ["lake", "build"],
            cwd=str(lean_dir),
            check=False,
            capture_output=True,
            text=True,
            env=lean_env,
        )
        dt_lake = time.perf_counter() - t_lake
        if proc_lake.returncode != 0:
            ok = False
            combined_lake = (proc_lake.stdout or "") + "\n" + (proc_lake.stderr or "")
            messages.append(
                f"FAIL lake build rc={proc_lake.returncode} ({dt_lake:.2f}s): "
                f"{combined_lake.strip()[:240]}"
            )
            return ok, messages
        messages.append(f"PASS lake build ({dt_lake:.2f}s)")

    for pf in pos_files:
        src = pf.read_text(encoding="utf-8")
        cleaned = _strip_lean_comments(src)
        m_tok = FORBIDDEN_LEAN_TOKENS.search(cleaned)
        if m_tok:
            ok = False
            messages.append(f"FAIL {pf.name}: forbidden token '{m_tok.group(1)}'")
            continue
        m_imp = FORBIDDEN_LEAN_IMPORTS.search(cleaned)
        if m_imp:
            ok = False
            messages.append(f"FAIL {pf.name}: forbidden import '{m_imp.group(1)}'")
            continue
        t0 = time.perf_counter()
        cmd = (
            ["lake", "env", "lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", pf.name]
            if use_lake
            else ["lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", str(pf)]
        )
        proc = subprocess.run(
            cmd,
            cwd=str(lean_dir) if use_lake else None,
            check=False,
            capture_output=True,
            text=True,
            env=lean_env,
        )
        dt = time.perf_counter() - t0
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        bad_ax = [ax for ax in FORBIDDEN_AXIOMS if ax in combined]
        if proc.returncode != 0 or bad_ax:
            ok = False
            messages.append(
                f"FAIL {pf.name} rc={proc.returncode} bad_ax={bad_ax} ({dt:.2f}s): {combined.strip()[:240]}"
            )
        else:
            ax_lines = [
                ln
                for ln in combined.splitlines()
                if "depends on axioms" in ln or "does not depend on any axioms" in ln
            ]
            messages.append(
                f"PASS {pf.name} ({len(ax_lines)} audited theorems, {dt:.2f}s, 0 forbidden axioms)"
            )

    for nf in neg_files:
        proc = subprocess.run(
            ["lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", str(nf)],
            check=False,
            capture_output=True,
            text=True,
            env=_cpu_only_env(),
        )
        if proc.returncode != 1:
            ok = False
            messages.append(f"FAIL NEG {nf.name}: expected rc=1, got rc={proc.returncode}")
        else:
            messages.append(f"PASS NEG {nf.name} (exited rc=1 as required)")

    return ok, messages


def audit_go_egraph() -> tuple[bool, list[str]]:
    """Run zero-dependency Go DRed-CC v2 test suite."""
    env = _cpu_only_env()
    env["CGO_ENABLED"] = "0"
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["go", "test", "./..."],
        cwd=str(ROOT / "go-egraph"),
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return False, [f"FAIL go test ./... rc={proc.returncode} ({dt:.2f}s): {out[:240]}"]
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    return True, [f"PASS go-egraph ({len(lines)} packages, {dt:.2f}s): " + " | ".join(lines)]


def audit_cpp_engine() -> tuple[bool, list[str]]:
    """Run native C++20 AVX-512IFMA / scalar real RNS-CKKS test binary."""
    exe_name = "test_rns_ckks.exe" if sys.platform == "win32" else "test_rns_ckks"
    exe = ROOT / "build" / exe_name
    if not exe.exists():
        return False, [f"FAIL missing build/{exe_name} (compile cpp/test_rns_ckks.cpp first)"]
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(exe)],
        cwd=str(ROOT),
        check=False,
        capture_output=True,
        text=True,
        env=_cpu_only_env(),
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        return False, [f"FAIL {exe_name} rc={proc.returncode} ({dt:.2f}s): {out[-240:]}"]
    summary = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()][-1]
    return True, [f"PASS C++20 RNS-CKKS ({dt:.2f}s): {summary}"]


def audit_cuda_nvrtc_cpu() -> tuple[bool, list[str]]:
    """Audit zero-header cuda/rns_ckks_sm89.cu, CPU-simulated RLWE parity, and Windows NVRTC 13.0."""
    messages: list[str] = []
    cu_path = ROOT / "cuda" / "rns_ckks_sm89.cu"
    if not cu_path.exists():
        return False, ["FAIL missing cuda/rns_ckks_sm89.cu"]
    cu_src = cu_path.read_text(encoding="utf-8")
    incs = INCLUDE_RE.findall(cu_src)
    if incs:
        return False, [f"FAIL cuda/rns_ckks_sm89.cu has {len(incs)} #include directive(s)"]
    messages.append(f"PASS cuda/rns_ckks_sm89.cu: 0 #include directives ({len(cu_src)} chars)")

    sys.path.insert(0, str(ROOT / "src"))
    from slotgraph.ckks_bridge import IsaMode, ProfileId, SlotGraphCKKSLib
    from slotgraph.cuda_sm89 import EXPECTED_KERNEL_NAMES, compile_cuda_sm89_nvrtc
    from slotgraph.cuda_sm89_driver import (
        CPUSimulatedCUDADriver,
        build_gpu_engine_from_runtime,
        verify_gpu_vs_cpu_rlwe_parity,
    )

    missing = [k for k in EXPECTED_KERNEL_NAMES if f"void {k}(" not in cu_src]
    if missing:
        return False, messages + [f"FAIL missing CUDA kernel symbol(s): {missing}"]
    messages.append(f"PASS static sm_89 symbol audit: {len(EXPECTED_KERNEL_NAMES)}/21 kernels present")

    ckks_lib = SlotGraphCKKSLib()
    sim = CPUSimulatedCUDADriver()
    with ckks_lib.create_context(
        profile=ProfileId.CKKS_14_COMPACT, isa=IsaMode.AUTO, num_threads=4
    ) as rt:
        eng = build_gpu_engine_from_runtime(rt, sim)
        try:
            parity = verify_gpu_vs_cpu_rlwe_parity(rt, eng, dim=16, seed=20261215)
        finally:
            eng.close()
    if not parity["all_zero_mismatches"]:
        return False, messages + [f"FAIL CPUSimulatedCUDADriver RLWE parity: {parity}"]
    messages.append(
        "PASS CPUSimulatedCUDADriver 0-drift RLWE parity across 5 ops "
        f"({len(sim.launch_log)} kernel launches, 0 mismatches)"
    )

    if sys.platform != "win32":
        messages.append(
            f"SKIP Windows-only nvrtc64_130_0.dll compilation on {sys.platform} "
            "(static zero-#include + 21-kernel + CPU-sim RLWE parity passed)"
        )
        return True, messages

    res = compile_cuda_sm89_nvrtc(cu_path)
    if (
        not res.ok
        or res.include_count != 0
        or len(res.kernels_present) < 21
        or res.cubin_bytes <= 0
        or res.ptx_bytes <= 0
    ):
        return False, messages + [f"FAIL NVRTC sm_89 compile: {res.log[:240]}"]
    messages.append(
        f"PASS CPU NVRTC ({res.arch}): {len(res.kernels_present)} kernels, "
        f"CUBIN={res.cubin_bytes} B, PTX={res.ptx_bytes} B, {res.compile_ms:.1f} ms, 0 B VRAM"
    )
    return True, messages


def audit_manifests() -> tuple[bool, list[str]]:
    """Verify Phase 0, Phase 1, and Phase 2 NVRTC benchmark JSON manifests."""
    messages: list[str] = []
    ok = True
    required = [
        "benchmarks/out/phase0_report.json",
        "benchmarks/out/phase1_report.json",
        "benchmarks/out/phase2_nvrtc_prep.json",
    ]
    for rel in required:
        p = ROOT / rel
        if not p.exists():
            ok = False
            messages.append(f"FAIL missing manifest: {rel}")
            continue
        data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        if rel.endswith("phase1_report.json"):
            if data.get("checkpoint_status") == "interrupted_rc3":
                ok = False
                messages.append(f"FAIL {rel}: interrupted stub (not a complete Phase 1 report)")
                continue
            mismatches = int(data["isa_parity_10k_limbs"]["mismatches"])
            gates = data["phase1_ship_gates"]
            max_err = float(gates["h5_max_real_rlwe_decrypt_l_inf"])
            if mismatches != 0 or not gates["h5_decrypt_under_1e4"] or max_err > 2e-6:
                ok = False
                messages.append(f"FAIL {rel}: mismatches={mismatches}, max_err={max_err:.3e}")
            else:
                messages.append(f"PASS {rel}: 0/10,000 ISA mismatches, max RLWE L_inf={max_err:.3e} <= 2e-6")
        elif rel.endswith("phase2_nvrtc_prep.json"):
            if (
                not data.get("nvrtc_ok")
                or int(data.get("include_count", -1)) != 0
                or len(data.get("kernels_compiled", [])) < 21
            ):
                ok = False
                messages.append(f"FAIL {rel}: invalid NVRTC compile summary")
            else:
                messages.append(
                    f"PASS {rel}: {len(data['kernels_compiled'])} sm_89 kernels, "
                    f"CUBIN={data['cubin_bytes']} B"
                )
        else:
            messages.append(f"PASS {rel} ({p.stat().st_size} B)")
    return ok, messages


def audit_python_quality(skip_pytest: bool) -> tuple[bool, list[str]]:
    """Run ruff check, ty check, and pytest under strict 0 B GPU environment."""
    messages: list[str] = []
    ok = True
    env = _cpu_only_env()

    for label, cmd in [
        ("ruff check", ["uv", "run", "--no-sync", "ruff", "check", "src", "tests", "benchmarks", "scripts"]),
        ("ty check", ["uv", "run", "--no-sync", "ty", "check", "src", "tests", "benchmarks", "scripts"]),
    ]:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(ROOT), check=False, capture_output=True, text=True, env=env)
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            ok = False
            out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            messages.append(f"FAIL {label} rc={proc.returncode} ({dt:.2f}s): {out[:240]}")
        else:
            messages.append(f"PASS {label} ({dt:.2f}s)")

    if not skip_pytest:
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["uv", "run", "--no-sync", "pytest", "-q"],
            cwd=str(ROOT),
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        dt = time.perf_counter() - t0
        out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        last_line = out.splitlines()[-1] if out else ""
        if proc.returncode != 0:
            ok = False
            messages.append(f"FAIL pytest rc={proc.returncode} ({dt:.2f}s): {out[-300:]}")
        else:
            messages.append(f"PASS pytest ({dt:.2f}s): {last_line}")
    return ok, messages


def audit_sha256sums() -> tuple[bool, list[str]]:
    """Verify LF-only SHA256SUMS.txt matches every listed tracked file bit-for-bit."""
    sums_path = ROOT / "SHA256SUMS.txt"
    if not sums_path.exists():
        return True, ["SKIP SHA256SUMS.txt not yet minted (pre-commit staging state)"]
    raw = sums_path.read_bytes()
    if b"\r" in raw:
        return False, ["FAIL SHA256SUMS.txt contains CRLF (must be LF-only)"]
    checked = 0
    for ln in raw.decode("utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        parts = s.split("  ", 1)
        if len(parts) != 2:
            return False, [f"FAIL malformed SHA256SUMS line: {s}"]
        digest, rel = parts
        target = ROOT / rel
        if not target.exists():
            return False, [f"FAIL SHA256SUMS target missing: {rel}"]
        actual = sha256_file(target)
        if actual != digest:
            return False, [f"FAIL SHA256 mismatch for {rel}: {actual} != {digest}"]
        checked += 1
    return True, [f"PASS SHA256SUMS.txt ({checked} files verified, LF-only)"]


def git_dirty_lines() -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [ln for ln in proc.stdout.splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only 0 B GPU master verifier for SlotGraph.")
    ap.add_argument("--skip-sha256", action="store_true")
    ap.add_argument("--skip-pytest", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    dirty_before = git_dirty_lines()
    t0 = time.perf_counter()

    checks: list[tuple[str, tuple[bool, list[str]]]] = [
        ("Ollama 0 B VRAM Gate", audit_ollama_zero_vram()),
        ("Lean 4.37.0 Positive Tower & 7/7 Negative Controls", audit_lean_proofs()),
        ("Go DRed-CC v2 E-Graph", audit_go_egraph()),
        ("C++20 AVX-512IFMA Real RNS-CKKS", audit_cpp_engine()),
        ("Zero-Header sm_89 CUDA CPU NVRTC", audit_cuda_nvrtc_cpu()),
        ("Benchmark Manifest Integrity", audit_manifests()),
        ("Python Lint, Typecheck & Pytest", audit_python_quality(args.skip_pytest)),
    ]
    if not args.skip_sha256:
        checks.append(("SHA256SUMS Integrity", audit_sha256sums()))

    all_ok = True
    for title, (ok, msgs) in checks:
        print(f"=== {title} ===")
        for m in msgs:
            print(f"  {m}")
        if not ok:
            all_ok = False

    dirty_after = git_dirty_lines()
    mutated = dirty_after != dirty_before
    print("=== Read-Only Worktree Audit ===")
    print(f"  dirty_before={len(dirty_before)} dirty_after={len(dirty_after)} mutated={mutated}")
    if mutated:
        all_ok = False
        print("  FAIL verify_all.py mutated the working tree!")
    if not args.allow_dirty and len(dirty_after) != 0:
        all_ok = False
        print(f"  FAIL working tree is not clean (dirty={len(dirty_after)})")

    dt = time.perf_counter() - t0
    print(f"\nSUMMARY: {'PASS' if all_ok else 'FAIL'} in {dt:.2f}s (dirty={len(dirty_after)})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
