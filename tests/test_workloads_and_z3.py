"""Unified 3-Workload SOTA Suite, Z3/SymPy Verification, Narrow n=4 Fallback & DRed Ablations."""

from __future__ import annotations

from pathlib import Path

import pytest

from slotgraph.cost_model import CostModel
from slotgraph.verify_z3 import verify_sympy_and_slot_grounding, verify_z3_level_schedule_suite
from slotgraph.workloads import (
    run_dred_decremental_ablations,
    run_workload_a_bert_base,
    run_workload_b_qwen25_swiglu,
    run_workload_c_aespa_resnet20_evalmod,
)


def test_z3_qf_lia_level_schedule_and_negative_control() -> None:
    res = verify_z3_level_schedule_suite()
    assert res.all_passed
    assert res.hypotheses_sat
    assert res.valid_l12_underflow_unsat
    assert res.neg_l5_missing_boot_sat
    assert res.neg_l5_witness["l0"] == 5
    assert res.neg_l5_witness["l7"] == -2
    assert res.boot_l5_recovery_unsat


def test_sympy_and_canonical_slot_algebraic_grounding() -> None:
    res = verify_sympy_and_slot_grounding()
    assert res.all_passed
    assert res.galois_comm_ok
    assert res.rot_mulm_phase_ok
    assert res.rot_mulm_neg_fails_odd
    assert res.conj_mulm_phase_ok
    assert res.conj_mulm_neg_fails
    assert res.dsq_symbolic_ok
    assert res.dsq_slot_max_err < 1e-12
    assert res.naive_sq_err > 1.0
    assert res.crossprod_symbolic_ok
    assert res.crossprod_slot_max_err < 1e-12
    assert res.dual_const_poly_err < 1e-12
    assert res.naive_dual_const_err > 0.1
    assert res.bsgs2d_nonsym_max_asym > 1.0
    assert res.bsgs2d_fusion_err < 1e-12
    assert res.thbsgs3d_fusion_err < 1e-12
    assert res.complex_input_fusion_neg_err > 1.0


def test_workload_a_bert_base_exact_ilp_beats_baselines() -> None:
    rep = run_workload_a_bert_base(CostModel.analytic_spec_v1())
    sg = rep["slotgraph_exact_ilp"]
    assert sg["highs_cpsat_gap"] == 0.0
    assert sg["z3_verified"] is True
    assert sg["tight_key_ram_parity_exact"] is True
    assert sg["speedup_vs_rotom"] > 1.5
    assert sg["speedup_vs_thor"] > 1.3
    assert sg["speedup_vs_duetfhe"] > 1.2
    assert sg["speedup_vs_moai_same_col_regime"] > 1.10


def test_workload_b_qwen25_real_weights_and_narrow_n4_fallback() -> None:
    rep = run_workload_b_qwen25_swiglu(CostModel.analytic_spec_v1())
    qwen_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B" / "snapshots"
    if qwen_cache.is_dir():
        assert rep["weights_source"] == "qwen2.5-0.5b-safetensors"
    else:
        assert rep["weights_source"] in {"qwen2.5-0.5b-safetensors", "synthetic_fallback"}

    num = rep["real_weight_numeric_audit"]
    assert num["gate_asymmetry"] > 0.05
    assert num["bsgs2d_fusion_max_err"] < 1e-12
    assert num["thbsgs3d_fusion_max_err"] < 1e-12
    assert num["swiglu_crossprod_max_err"] < 1e-12
    assert num["gqa_kv_fusion_max_err"] < 1e-12

    tbl = rep["swiglu_tile_n64_table"]
    assert tbl["baseline1_unhoisted_bsgs"]["cost"] == pytest.approx(34.50)
    assert tbl["baseline2_shared_baby"]["cost"] == pytest.approx(27.50)
    assert tbl["slotgraph_single_token_fused"]["cost"] == pytest.approx(21.50)
    assert tbl["slotgraph_dual_stream_per_tok"]["cost"] == pytest.approx(15.90)

    # Wide n=64 selects Complex Fusion; Narrow n=4 MUST fall back to Real-Slot SharedBaby2D (H5)!
    assert rep["wide_n64_ilp_choice"]["selected_root_op"] == "ComplexSwiGLUNonlinear"
    assert rep["wide_n64_ilp_choice"]["highs_cpsat_gap"] == 0.0
    assert rep["wide_n64_ilp_choice"]["z3_verified"] is True

    narrow = rep["narrow_n4_fallback_control"]
    assert narrow["fell_back_to_real_slot"] is True
    assert narrow["selected_root_op"] == "RealSwiGLUNonlinear"
    assert narrow["highs_cpsat_gap"] == 0.0
    assert narrow["z3_verified"] is True


def test_workload_c_aespa_resnet20_and_evalmod() -> None:
    rep = run_workload_c_aespa_resnet20_evalmod(CostModel.analytic_spec_v1())
    em = rep["evalmod_4stage_exact_ilp"]
    assert em["highs_cpsat_gap"] == 0.0
    assert em["z3_verified"] is True
    assert em["hmults"] == 4.0
    assert em["real_baseline_hmults"] == 8.0

    rn = rep["resnet20_two_image_summary"]
    assert rn["speedup_vs_independent_real"] > 1.85
    assert rn["slotgraph_ilp_conjs"] < rn["duetfhe_greedy_conjs"]


def test_dred_decremental_ablations_and_ilp_beats_greedy() -> None:
    rep = run_dred_decremental_ablations(CostModel.analytic_spec_v1())
    assert rep["full_highs_cpsat_gap"] == 0.0
    by_name = {row["ablation"]: row for row in rep["ablations"]}

    for name in ("-ComplexFusion", "-CrossProd", "-ConjHoist", "-THBSGS3D"):
        row = by_name[name]
        assert row["quotient_matches_rebuild"] is True
        assert row["h3_safe"] is True
        assert row["invariants_clean"] is True
        assert row["highs_cpsat_gap"] == 0.0
        assert row["enodes_after"] < row["enodes_before"]
        assert row["delta_objective"] > 0.0, f"Expected positive cost delta for {name}: {row}"

    greedy_row = by_name["-ILP(greedy)"]
    assert greedy_row["ilp_strictly_better_than_greedy"] is True
    assert greedy_row["delta_objective"] > 0.0
