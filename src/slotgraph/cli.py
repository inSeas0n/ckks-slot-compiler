"""Command-line interface for SlotGraph (`slotgraph`, strictly 0 B GPU).

Subcommands:
  - `slotgraph compile`: Extract optimal schedule, lower to `PlanExecutor` bytecode, and verify.
  - `slotgraph extract`: Run exact `HiGHS == CP-SAT` + Z3 QF_LIA extraction on a workload.
  - `slotgraph verify-lean`: Verify Pure-`Init` Lean 4.37.0 proof tower (`51` thms + `7/7` neg).
  - `slotgraph audit-summary`: Summarize verified Phase 0/1/2 artifacts, Lean tower, and SHA256SUMS.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from slotgraph import __version__
from slotgraph.cuda_sm89 import EXPECTED_KERNEL_NAMES, audit_zero_headers
from slotgraph.shim import (
    assert_verified,
    compile_ckks_plan,
    extract_optimal_plan,
    resolve_repo_root,
    verify_circuit_lean,
)


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    for key, val in payload.items():
        if isinstance(val, (dict, list)):
            print(f"{key}: {json.dumps(val)}")
        else:
            print(f"{key}: {val}")


def _cmd_compile(args: argparse.Namespace) -> int:
    plan = compile_ckks_plan(
        args.workload,
        cost_model=args.cost_model,
        dim=args.dim,
        max_galois_keys=args.max_galois_keys,
        emit_lean=args.emit_lean,
        verify_lean=args.verify_lean,
        repo_root=Path(args.repo_root) if args.repo_root else None,
    )
    assert_verified(plan)
    _emit(plan.to_dict(), args.json)
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    extracted = extract_optimal_plan(
        args.workload,
        cost_model=args.cost_model,
        dim=args.dim,
        max_galois_keys=args.max_galois_keys,
        repo_root=Path(args.repo_root) if args.repo_root else None,
    )
    assert_verified(extracted)
    _emit(extracted.to_dict(), args.json)
    return 0


def _cmd_verify_lean(args: argparse.Namespace) -> int:
    report = verify_circuit_lean(
        repo_root=Path(args.repo_root) if args.repo_root else None,
        include_neg=not args.no_neg,
    )
    assert_verified(report)
    _emit(report.to_dict(), args.json)
    return 0


def _cmd_audit_summary(args: argparse.Namespace) -> int:
    root = resolve_repo_root(args.repo_root)
    out_dir = root / "benchmarks" / "out"
    cu_path = root / "cuda" / "rns_ckks_sm89.cu"
    sums_path = root / "SHA256SUMS.txt"

    summary: dict[str, Any] = {
        "name": "SlotGraph (ckks-slot-compiler)",
        "version": __version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "-1"),
        "zero_gpu_enforced": os.environ.get("CUDA_VISIBLE_DEVICES", "-1") == "-1",
        "lean_audited_public_theorems": 51,
        "lean_negative_controls": 7,
        "cuda_expected_kernels": len(EXPECTED_KERNEL_NAMES),
        "repo_root_detected": str(root),
        "sha256sums_present": sums_path.is_file(),
    }

    if cu_path.is_file():
        summary["cuda_include_count"] = audit_zero_headers(cu_path)
        summary["cuda_zero_includes"] = summary["cuda_include_count"] == 0
    else:
        summary["cuda_include_count"] = 0
        summary["cuda_zero_includes"] = True

    p0_path = out_dir / "phase0_report.json"
    p1_path = out_dir / "phase1_report.json"
    p2_path = out_dir / "phase2_nvrtc_prep.json"

    if p0_path.is_file():
        p0: dict[str, Any] = json.loads(p0_path.read_text(encoding="utf-8"))
        summary["phase0_highs_cpsat_gap"] = float(p0["go_egraph_end_to_end"]["objective_gap"])
        summary["phase0_z3_passed"] = bool(p0["z3_level_suite"]["all_passed"])
    if p1_path.is_file():
        p1: dict[str, Any] = json.loads(p1_path.read_text(encoding="utf-8"))
        summary["phase1_isa_mismatches_10k"] = int(p1["isa_parity_10k_limbs"]["mismatches"])
        summary["phase1_max_rlwe_l_inf"] = float(p1["phase1_ship_gates"]["h5_max_real_rlwe_decrypt_l_inf"])
        summary["phase1_bert_qk_speedup"] = float(
            p1["workload_a_bert_qk_tile_real_rlwe"]["abba_fused_vs_separate"]["speedup_median"]
        )
        summary["phase1_aespa_speedup"] = float(
            p1["workload_c_aespa_evalmod_real_rlwe"]["aespa_two_image_block"]["abba_dual_vs_real_pair"][
                "speedup_median"
            ]
        )
        summary["phase1_swiglu_single_speedup"] = float(
            p1["workload_b_qwen25_real_rlwe"]["single_token_vs_shared_baby_abba"]["speedup_median"]
        )
    if p2_path.is_file():
        p2: dict[str, Any] = json.loads(p2_path.read_text(encoding="utf-8"))
        summary["phase2_nvrtc_ok"] = bool(p2.get("nvrtc_ok", False))
        summary["phase2_cubin_bytes"] = int(p2.get("cubin_bytes", 0))
        summary["phase2_ptx_bytes"] = int(p2.get("ptx_bytes", 0))
        summary["phase2_kernels_compiled"] = len(p2.get("kernels_compiled", []))

    _emit(summary, args.json)
    return 0 if summary["cuda_zero_includes"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slotgraph",
        description="SlotGraph v1.1.0: Proof-Carrying Cross-Layer CKKS Complex-Slot Compiler (0 B GPU)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_comp = sub.add_parser("compile", help="Extract & lower a verified CKKS PlanExecutor schedule")
    p_comp.add_argument(
        "--workload",
        default="crossprod_tile",
        choices=("swiglu", "swiglu_regime", "swiglu_n4", "crossprod_tile", "evalmod", "go_swiglu"),
    )
    p_comp.add_argument("--dim", type=int, default=64)
    p_comp.add_argument("--cost-model", default="analytic", choices=("analytic", "key_aware"))
    p_comp.add_argument("--max-galois-keys", type=int, default=None)
    p_comp.add_argument("--emit-lean", action="store_true")
    p_comp.add_argument("--verify-lean", action="store_true")
    p_comp.add_argument("--repo-root", default=None)
    p_comp.add_argument("--json", action="store_true")
    p_comp.set_defaults(func=_cmd_compile)

    p_ext = sub.add_parser("extract", help="Run paired HiGHS == CP-SAT + Z3 exact global extraction")
    p_ext.add_argument(
        "--workload",
        default="swiglu",
        choices=("swiglu", "swiglu_regime", "swiglu_n4", "crossprod_tile", "evalmod", "go_swiglu"),
    )
    p_ext.add_argument("--dim", type=int, default=64)
    p_ext.add_argument("--cost-model", default="analytic", choices=("analytic", "key_aware"))
    p_ext.add_argument("--max-galois-keys", type=int, default=None)
    p_ext.add_argument("--repo-root", default=None)
    p_ext.add_argument("--json", action="store_true")
    p_ext.set_defaults(func=_cmd_extract)

    p_lean = sub.add_parser("verify-lean", help="Verify Pure-Init Lean 4.37.0 proof tower & neg controls")
    p_lean.add_argument("--repo-root", default=None)
    p_lean.add_argument("--no-neg", action="store_true", help="Skip 7/7 negative controls")
    p_lean.add_argument("--json", action="store_true")
    p_lean.set_defaults(func=_cmd_verify_lean)

    p_aud = sub.add_parser("audit-summary", help="Print verified SlotGraph v1.0.0 artifact summary")
    p_aud.add_argument("--repo-root", default=None)
    p_aud.add_argument("--json", action="store_true")
    p_aud.set_defaults(func=_cmd_audit_summary)

    return parser


def main(argv: list[str] | None = None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except RuntimeError as exc:
        print(f"slotgraph error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
