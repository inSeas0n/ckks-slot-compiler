"""Phase 0 End-to-End Verification & Analytic Benchmark Runner (Strictly 0 B GPU).

Runs:
  1. Z3 QF_LIA schedule feasibility + negative control
  2. SymPy + canonical-slot numerical grounding & negative controls
  3. End-to-end Go DRed-CC v2 saturation -> Python HiGHS/CP-SAT dual extraction
  4. Unified 3-Workload SOTA suite (BERT-base, Real-Weight Qwen2.5-0.5B, AESPA ResNet-20 + EvalMod)
  5. Narrow-width (n=4) real-slot fallback control
  6. DRed-CC v2 decremental ablations (-ComplexFusion, -CrossProd, -ConjHoist, -THBSGS3D, -ILP)
  7. Writes reproducible JSON report to benchmarks/out/phase0_report.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from pathlib import Path
from typing import Any

from slotgraph.cost_model import CostModel
from slotgraph.verify_z3 import verify_sympy_and_slot_grounding, verify_z3_level_schedule_suite
from slotgraph.workloads import (
    extract_live_go_saturated_swiglu,
    run_dred_decremental_ablations,
    run_workload_a_bert_base,
    run_workload_b_qwen25_swiglu,
    run_workload_c_aespa_resnet20_evalmod,
)


def run_all_phase0(out_path: Path | None = None) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    cm = CostModel.analytic_spec_v1()

    z3_suite = verify_z3_level_schedule_suite()
    alg_audit = verify_sympy_and_slot_grounding()
    go_eg, go_parity, _ = extract_live_go_saturated_swiglu(cm)
    wl_a = run_workload_a_bert_base(cm)
    wl_b = run_workload_b_qwen25_swiglu(cm)
    wl_c = run_workload_c_aespa_resnet20_evalmod(cm)
    ablations = run_dred_decremental_ablations(cm)

    report: dict[str, Any] = {
        "phase": "Phase 0 (Strictly 0 B GPU)",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "cost_model": cm.name,
        "z3_level_suite": dataclasses.asdict(z3_suite) | {"all_passed": z3_suite.all_passed},
        "algebraic_audit": dataclasses.asdict(alg_audit) | {"all_passed": alg_audit.all_passed},
        "go_egraph_end_to_end": {
            "circuit_name": go_eg.circuit_name,
            "num_classes": len(go_eg.classes),
            "num_enodes": sum(len(c.nodes) for c in go_eg.classes),
            "highs_objective": go_parity.highs.objective,
            "cpsat_objective": go_parity.cpsat.objective,
            "objective_gap": go_parity.objective_gap,
            "parity_exact": go_parity.parity_exact,
        },
        "workload_a_bert_base": wl_a,
        "workload_b_qwen25_swiglu": wl_b,
        "workload_c_aespa_resnet20": wl_c,
        "dred_decremental_ablations": ablations,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_path)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="SlotGraph Phase 0 Benchmark & Audit Suite")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmarks/out/phase0_report.json"),
        help="Path to write JSON benchmark report",
    )
    args = parser.parse_args()
    rep = run_all_phase0(args.out)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
