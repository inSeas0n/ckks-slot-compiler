"""Phase 2 Quiescent RTX 4070 Ti SUPER (sm_89) NVRTC Compile, Parity & Calibration Runner.

Modes:
  - `--compile-only`: Strictly CPU (0 B GPU VRAM) via Ollama NVRTC 13.0 -> writes `phase2_nvrtc_prep.json`.
  - `--simulate-cpu`: Strictly CPU (0 B GPU VRAM) running the full `SlotGraphGPUEngine` through
    `CPUSimulatedCUDADriver` against live C++20 `AVX-512IFMA` `CKKSRuntime` (`0` mod-q_j mismatches).
  - Default (live GPU): Enforces the fail-closed two-sample GPU quiescence gate (>= 3 s apart,
    free >= 14,000 MiB, SM < 25%, power < 70 W, Ollama size_vram == 0, zero competing compute apps;
    exits rc=3 cleanly if busy), then runs `WinNVCUDADriver` (`nvcuda.dll`) for bit-exact RLWE parity,
    CUDA-event primitive microbenchmarks at N=2^15 L=12 and N=2^16 L=24, and closed-loop GPU
    `CostModel` -> `HiGHS == CP-SAT` calibration (`benchmarks/out/phase2_gpu_report.json`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from slotgraph.ckks_bridge import IsaMode, ProfileId, SlotGraphCKKSLib
from slotgraph.cost_model import CostModel
from slotgraph.cuda_sm89 import (
    CUDA_KERNEL_PATH,
    EXPECTED_KERNEL_NAMES,
    audit_zero_headers,
    check_two_sample_gpu_quiescence,
    compile_cuda_sm89_nvrtc,
)
from slotgraph.cuda_sm89_driver import (
    CPUSimulatedCUDADriver,
    WinNVCUDADriver,
    build_gpu_engine_from_runtime,
    verify_gpu_vs_cpu_rlwe_parity,
)
from slotgraph.workloads import (
    run_workload_a_bert_base,
    run_workload_b_qwen25_swiglu,
    run_workload_c_aespa_resnet20_evalmod,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PREP_OUT = REPO_ROOT / "benchmarks" / "out" / "phase2_nvrtc_prep.json"
GPU_REPORT_OUT = REPO_ROOT / "benchmarks" / "out" / "phase2_gpu_report.json"


def _run_live_sm89_suite(cubin: bytes, *, repeats: int = 15) -> dict[str, Any]:
    """Execute full sm_89 RLWE parity, CUDA-event microbenches, and GPU-calibrated ILP."""
    ckks_lib = SlotGraphCKKSLib()
    report: dict[str, Any] = {
        "phase": "Phase 2 (RTX 4070 Ti SUPER sm_89 Zero-Toolkit NVRTC 13.0 + nvcuda.dll)",
        "kernel_file": "cuda/rns_ckks_sm89.cu",
        "profiles": {},
        "gpu_calibrated_ilp": {},
    }

    with WinNVCUDADriver(cubin) as drv:
        for label, prof in [
            ("n15_sm89", ProfileId.CKKS_15_QWEN_TILE),
            ("n16_sm89", ProfileId.CKKS_16_THOR_RESNET),
        ]:
            print(f"[GPU] Running {label} exact RLWE parity & CUDA-event microbenchmarks...")
            with ckks_lib.create_context(profile=prof, isa=IsaMode.AVX512_IFMA, num_threads=8) as rt:
                info = rt.info()
                engine = build_gpu_engine_from_runtime(rt, drv)
                try:
                    parity = verify_gpu_vs_cpu_rlwe_parity(rt, engine, dim=16, seed=20261215)
                    if not parity["all_zero_mismatches"]:
                        raise RuntimeError(
                            f"H4 GPU PARITY FAILURE on {label}: {parity['total_limb_mismatches']} mismatches"
                        )
                    import numpy as np

                    rng = np.random.default_rng(77)
                    ct_a = rt.encrypt_raw_ct(rng.uniform(-0.5, 0.5, 16), rng.uniform(-0.5, 0.5, 16), seed=101)
                    ct_b = rt.cpu_reference_op(1, ct_a)
                    timings = engine.bench_primitives(ct_a, ct_b, repeats=repeats)
                    report["profiles"][label] = {
                        "context": {
                            "ring_degree": info.ring_degree,
                            "num_slots": info.num_slots,
                            "max_level": info.max_level,
                            "log2_qp": info.log2_qp,
                            "dnum": info.dnum,
                            "security_bits": info.security_bits,
                        },
                        "rlwe_parity_vs_avx512": parity,
                        "timings_us": timings,
                    }
                finally:
                    engine.close()

    # Closed-loop GPU silicon calibration -> HiGHS == CP-SAT re-extraction!
    cm_gpu_n15 = CostModel.from_measured_primitives(
        report["profiles"]["n15_sm89"]["timings_us"],
        name="measured_sm89_n15",
        source="measured_rtx4070tisuper_phase2",
    )
    cm_gpu_n16 = CostModel.from_measured_primitives(
        report["profiles"]["n16_sm89"]["timings_us"],
        name="measured_sm89_n16",
        source="measured_rtx4070tisuper_phase2",
    )
    bert_cal = run_workload_a_bert_base(cm_gpu_n16)
    qwen_cal = run_workload_b_qwen25_swiglu(cm_gpu_n15)
    aespa_cal = run_workload_c_aespa_resnet20_evalmod(cm_gpu_n16)

    report["gpu_calibrated_ilp"] = {
        "bert_base_n16": {
            "highs_cpsat_gap": bert_cal["highs_cpsat_gap"],
            "speedup_vs_rotom": bert_cal["speedup_vs_rotom"],
            "speedup_vs_thor": bert_cal["speedup_vs_thor"],
            "speedup_vs_duetfhe": bert_cal["speedup_vs_duetfhe"],
            "speedup_vs_moai": bert_cal["speedup_vs_moai_same_col_regime"],
            "selected_ops": bert_cal["selected_ops"],
        },
        "qwen_swiglu_n15": {
            "wide_n64_root_op": qwen_cal["wide_n64_ilp_choice"]["selected_root_op"],
            "wide_n64_gap": qwen_cal["wide_n64_ilp_choice"]["highs_cpsat_gap"],
            "narrow_n4_root_op": qwen_cal["narrow_n4_fallback_control"]["selected_root_op"],
            "narrow_n4_fell_back_to_real": qwen_cal["narrow_n4_fallback_control"]["fell_back_to_real_slot"],
            "narrow_n4_gap": qwen_cal["narrow_n4_fallback_control"]["highs_cpsat_gap"],
        },
        "aespa_resnet20_n16": {
            "evalmod_gap": aespa_cal["evalmod_4stage_ilp"]["highs_cpsat_gap"],
            "speedup_vs_independent_real": aespa_cal["two_image_aespa_resnet20"][
                "speedup_vs_independent_real"
            ],
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="SlotGraph Phase 2 sm_89 NVRTC Compile & Quiescence Runner")
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Pure-CPU NVRTC 13.0 compile check (0 B VRAM)",
    )
    parser.add_argument(
        "--simulate-cpu",
        action="store_true",
        help="Verify full SlotGraphGPUEngine bit-exact RLWE parity on CPU simulator (0 B VRAM)",
    )
    parser.add_argument("--stop-file", type=Path, default=None, help="Clean rc=3 stop file")
    parser.add_argument("--gap-sec", type=float, default=3.0, help="Two-sample GPU quiescence gap (seconds)")
    parser.add_argument("--repeats", type=int, default=15, help="CUDA event microbenchmark repeats")
    parser.add_argument("--out", type=Path, default=PREP_OUT, help="Prep JSON output path")
    parser.add_argument(
        "--gpu-out", type=Path, default=GPU_REPORT_OUT, help="Live GPU report JSON output path"
    )
    args = parser.parse_args()
    out_path: Path = args.out

    if args.stop_file is not None and args.stop_file.exists():
        print("[rc=3] Stop file present; halting cleanly before CUDA launch.")
        return 3

    # Step 1: Run pure-CPU NVRTC 13.0 compilation on Windows (0 B GPU VRAM), or static CUDA audit on POSIX.
    cubin_bytes_raw = b""
    if sys.platform == "win32":
        comp = compile_cuda_sm89_nvrtc(CUDA_KERNEL_PATH, arch="sm_89")
        cubin_bytes_raw = comp.cubin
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
    else:
        src = CUDA_KERNEL_PATH.read_text(encoding="utf-8")
        inc_cnt = audit_zero_headers(CUDA_KERNEL_PATH)
        present = [k for k in EXPECTED_KERNEL_NAMES if f"void {k}(" in src]
        prep_report = {
            "phase": "Phase 2 Prep (POSIX Static Zero-Header sm_89 Audit, 0 B GPU VRAM)",
            "kernel_file": "cuda/rns_ckks_sm89.cu",
            "arch": "sm_89",
            "include_count": inc_cnt,
            "nvrtc_skipped_platform": sys.platform,
            "kernels_present": present,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(prep_report, indent=2) + "\n", encoding="utf-8", newline="\n")
        if inc_cnt != 0 or len(present) != len(EXPECTED_KERNEL_NAMES):
            print(
                f"[FAIL] Static CUDA audit failed: includes={inc_cnt}, "
                f"kernels={len(present)}/{len(EXPECTED_KERNEL_NAMES)}",
                file=sys.stderr,
            )
            return 1
        print(
            f"[PASS] POSIX static CUDA audit: {len(present)}/21 sm_89 kernels, 0 #includes "
            "(Windows NVRTC DLL skipped on POSIX)"
        )

    if args.simulate_cpu:
        ckks_lib = SlotGraphCKKSLib()
        sim = CPUSimulatedCUDADriver()
        with ckks_lib.create_context(
            profile=ProfileId.CKKS_14_COMPACT, isa=IsaMode.AVX512_IFMA, num_threads=4
        ) as rt:
            eng = build_gpu_engine_from_runtime(rt, sim)
            try:
                parity = verify_gpu_vs_cpu_rlwe_parity(rt, eng, dim=16, seed=20261215)
            finally:
                eng.close()
        print(
            f"[{'PASS' if parity['all_zero_mismatches'] else 'FAIL'}] CPU-simulated sm_89 RLWE parity "
            f"across 5 real ops (rot1, conj, hmult, dsq, crossprod_b): "
            f"total_mismatches={parity['total_limb_mismatches']}, launches={len(sim.launch_log)}"
        )
        return 0 if parity["all_zero_mismatches"] else 1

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

    print(f"[QUIESCENT] {verdict.reason}. Launching sm_89 RLWE parity & calibration...")
    gpu_report = _run_live_sm89_suite(cubin_bytes_raw, repeats=args.repeats)
    gpu_report["nvrtc_compile"] = prep_report
    gpu_report["quiescence_verdict"] = verdict.reason
    args.gpu_out.parent.mkdir(parents=True, exist_ok=True)
    args.gpu_out.write_text(json.dumps(gpu_report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[DONE] Wrote Phase 2 live sm_89 GPU report to {args.gpu_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
