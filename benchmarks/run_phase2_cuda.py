"""Phase 2 Quiescent RTX 4070 Ti SUPER (sm_89) NVRTC Compile & Gated Execution Runner.

- `--compile-only`: Runs strictly on CPU (0 B GPU VRAM) via Ollama NVRTC 13.0 and records
  exact sm_89 CUBIN size + zero-#include audit to `benchmarks/out/phase2_nvrtc_prep.json`.
- Default (live GPU execution): Enforces the two-sample GPU quiescence gate (>= 3 s apart,
  free >= 14,000 MiB, SM < 25%, power < 70 W, Ollama size_vram == 0, zero competing apps)
  and exits cleanly with `rc = 3` (fail-closed) whenever the GPU is busy or `--stop-file` exists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from slotgraph.cuda_sm89 import (
    CUDA_KERNEL_PATH,
    check_two_sample_gpu_quiescence,
    compile_cuda_sm89_nvrtc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PREP_OUT = REPO_ROOT / "benchmarks" / "out" / "phase2_nvrtc_prep.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="SlotGraph Phase 2 sm_89 NVRTC Compile & Quiescence Runner")
    parser.add_argument(
        "--compile-only", action="store_true", help="Pure-CPU NVRTC 13.0 compile check (0 B VRAM)"
    )
    parser.add_argument("--stop-file", type=Path, default=None, help="Clean rc=3 stop file")
    parser.add_argument("--gap-sec", type=float, default=3.0, help="Two-sample GPU quiescence gap (seconds)")
    parser.add_argument("--out", type=Path, default=PREP_OUT, help="Prep JSON output path")
    args = parser.parse_args()
    out_path: Path = args.out

    if args.stop_file is not None and args.stop_file.exists():
        print("[rc=3] Stop file present; halting cleanly before CUDA launch.")
        return 3

    # Step 1: Always run pure-CPU NVRTC 13.0 compilation first (0 B GPU VRAM!).
    comp = compile_cuda_sm89_nvrtc(CUDA_KERNEL_PATH, arch="sm_89")
    prep_report: dict[str, Any] = {
        "phase": "Phase 2 Prep (Pure-CPU NVRTC 13.0 sm_89 Compilation, 0 B GPU VRAM)",
        "kernel_file": "cuda/rns_ckks_sm89.cu",
        "arch": comp.arch,
        "include_count": comp.include_count,
        "nvrtc_ok": comp.ok,
        "cubin_bytes": comp.cubin_bytes,
        "ptx_bytes": comp.ptx_bytes,
        "compile_ms": comp.compile_ms,
        "kernels_compiled": list(comp.kernels_present),
        "compiler_log": comp.log,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(prep_report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if not comp.ok:
        print(f"[FAIL] NVRTC sm_89 compile failed:\n{comp.log}", file=sys.stderr)
        return 1
    print(
        f"[PASS] Pure-CPU NVRTC 13.0 compiled {len(comp.kernels_present)} sm_89 kernels "
        f"(CUBIN={comp.cubin_bytes} B, PTX={comp.ptx_bytes} B, 0 #includes, "
        f"{comp.compile_ms:.1f} ms, 0 B VRAM)"
    )

    if args.compile_only:
        return 0

    # Step 2: Fail-closed Two-Sample GPU Quiescence Gate before touching nvcuda.dll!
    if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "-1":
        print("[rc=3] CUDA_VISIBLE_DEVICES=-1 set; refusing GPU execution (fail-closed).")
        return 3

    verdict = check_two_sample_gpu_quiescence(min_gap_sec=args.gap_sec)
    if not verdict.quiescent:
        print(f"[rc=3] GPU not quiescent — deferring sm_89 execution: {verdict.reason}")
        return 3

    print(f"[READY] {verdict.reason}. Ready for quiescent sm_89 parity & benchmark dispatch.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
