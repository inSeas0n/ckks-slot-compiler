"""End-to-End Go DRed-CC v2 E-Graph, Exact HiGHS/CP-SAT Parity, H3 Guard, and Level/Key Tests."""

from __future__ import annotations

import pytest

from slotgraph.cost_model import CKKSParams, CostModel
from slotgraph.ilp_extractor import (
    ExtractionConfig,
    extract_joint_verified,
    solve_cpsat,
    solve_highs,
)
from slotgraph.ir import (
    CircuitIR,
    CircuitNode,
    EClass,
    ENode,
    GoEGraphBridge,
    Packing,
    SaturatedEGraph,
)
from slotgraph.verify_z3 import verify_extraction_in_z3
from slotgraph.workloads import (
    build_swiglu_go_circuit,
    build_swiglu_tile_egraph,
    extract_live_go_saturated_swiglu,
)


def test_live_go_egraph_to_dual_ilp_zero_gap_and_lean_cert() -> None:
    cm = CostModel.analytic_spec_v1()
    bridge = GoEGraphBridge()
    eg, parity, _ = extract_live_go_saturated_swiglu(cm, bridge=bridge)
    assert len(eg.classes) >= 10
    assert parity.parity_exact
    assert parity.objective_gap == 0.0
    assert parity.objective_int_gap == 0

    # Live Lean 4.37.0 certificate emission & verification via Go CLI
    circuit = build_swiglu_go_circuit()
    lean_cert = bridge.emit_lean_cert(
        circuit,
        lhs="paired_gu",
        rhs_op="THBSGS3DComplex",
        namespace="PyTestSwiGLUCert",
        theorem="paired_eq_thbsgs3d_cert",
        verify=True,
    )
    assert "theorem paired_eq_thbsgs3d_cert" in lean_cert
    assert "#print axioms PyTestSwiGLUCert.paired_eq_thbsgs3d_cert" in lean_cert


def test_h3_fail_closed_rejects_complex_fusion_on_complex_input() -> None:
    bad_ir = CircuitIR(
        name="bad_h3_complex_fusion",
        nodes=(
            CircuitNode("z_in", "InputComplex", packing=Packing.COMPLEX_DUAL),
            CircuitNode("w12", "Weight"),
            CircuitNode("bad_fuse", "MatVecComplex", args=("w12", "z_in")),
        ),
        roots=("bad_fuse",),
    )
    with pytest.raises(ValueError, match="H3 violation"):
        bad_ir.validate_h3()

    # Also test Go e-graph saturation on a legal Pair(MatVec(W1, z_complex), MatVec(W2, z_complex)):
    # ComplexFusion MUST NOT fire!
    legal_complex_ir = CircuitIR(
        name="complex_input_no_fusion",
        nodes=(
            CircuitNode("z_in", "InputComplex", packing=Packing.COMPLEX_DUAL),
            CircuitNode("w1", "Weight"),
            CircuitNode("w2", "Weight"),
            CircuitNode("y1", "MatVec", args=("w1", "z_in")),
            CircuitNode("y2", "MatVec", args=("w2", "z_in")),
            CircuitNode("p_out", "Pair", args=("y1", "y2")),
        ),
        roots=("p_out",),
    )
    eg = GoEGraphBridge().saturate(legal_complex_ir, default_dim=64)
    all_ops = {en.op for ec in eg.classes for en in ec.nodes}
    assert "MatVecComplex" not in all_ops
    assert "BSGS2DComplex" not in all_ops
    assert "THBSGS3DComplex" not in all_ops
    assert "SharedBaby2D" in all_ops


def test_level_underflow_forces_bootstrap_and_z3_certifies() -> None:
    # Build a 7-step multiplicative chain under L_max = 5, L_boot = 10:
    # - Without bootstrap: MUST be infeasible in BOTH HiGHS and CP-SAT!
    # - With bootstrap: MUST insert exactly 1 bootstrap with 0.0 gap and pass Z3 QF_LIA!
    classes: list[EClass] = [
        EClass(0, Packing.COMPLEX_DUAL, (ENode(1, 0, "InputComplex", (), dim=64, depth_cost=0),), "in")
    ]
    for step in range(1, 8):
        classes.append(
            EClass(
                step,
                Packing.COMPLEX_DUAL,
                (ENode(step + 1, step, "PMultReal", (step - 1,), dim=64, depth_cost=1),),
                f"mul_{step}",
            )
        )
    eg = SaturatedEGraph("depth7_chain", tuple(classes), {"out": 7})
    params_l5 = CKKSParams(
        name="Test_L5",
        log2_n=14,
        dnum=3,
        log2_qp=440,
        max_level=5,
        boot_refresh_level=10,
        min_boot_level=1,
        scale_bits=40,
    )
    cm = CostModel.analytic_spec_v1()

    cfg_noboot = ExtractionConfig(ckks_params=params_l5, allow_bootstrap=False)
    assert solve_highs(eg, cm, cfg_noboot).status != "OPTIMAL"
    assert solve_cpsat(eg, cm, cfg_noboot).status != "OPTIMAL"

    cfg_boot = ExtractionConfig(ckks_params=params_l5, allow_bootstrap=True)
    parity = extract_joint_verified(eg, cm, cfg_boot)
    assert parity.parity_exact
    assert parity.highs.total_bootstraps == 1
    assert parity.cpsat.total_bootstraps == 1
    z3_res = verify_extraction_in_z3(eg, parity.highs, cfg_boot)
    assert z3_res["passed"]


def test_galois_key_ram_cap_forces_3d_thbsgs_with_zero_gap() -> None:
    eg = build_swiglu_tile_egraph(
        dim=64,
        allow_complex_fusion=True,
        allow_crossprod_form_b=True,
        allow_conj_hoist=True,
        allow_thbsgs3d=True,
    )
    cm = CostModel.analytic_spec_v1()
    # Cap distinct Galois keys at 10: 2D BSGS (8x8) needs 14 keys (infeasible),
    # 3D TH-BSGS (4x4x4) needs 9 keys (feasible!).
    cfg = ExtractionConfig(max_galois_keys=10, allow_bootstrap=True)
    parity = extract_joint_verified(eg, cm, cfg)
    assert parity.parity_exact
    assert parity.highs.selected_nodes[1].op == "THBSGS3DComplex"
    assert parity.cpsat.selected_nodes[1].op == "THBSGS3DComplex"
    assert len(parity.highs.used_galois_keys) == 9


def test_cyclic_egraph_extracts_strict_acyclic_dag() -> None:
    # Construct an e-graph with a cheap 2-cycle (class 1 <-> class 2) and an acyclic fallback (class 1 -> 0).
    # Both HiGHS and CP-SAT must break the cycle via topological order constraints (T3.3b).
    c0 = EClass(0, Packing.REAL_ONLY, (ENode(1, 0, "InputReal", (), depth_cost=0),), "x")
    c1 = EClass(
        1,
        Packing.REAL_ONLY,
        (
            ENode(2, 1, "Add", (0,), depth_cost=0, custom_cost=5.0),
            ENode(3, 1, "Add", (2,), depth_cost=0, custom_cost=0.1),  # cyclic shortcut!
        ),
        "a",
    )
    c2 = EClass(
        2,
        Packing.REAL_ONLY,
        (
            ENode(4, 2, "Add", (1,), depth_cost=0, custom_cost=0.1),  # closes cycle 1 <-> 2!
        ),
        "b",
    )
    eg = SaturatedEGraph("cyclic_egraph", (c0, c1, c2), {"root": 1})
    parity = extract_joint_verified(eg, CostModel.analytic_spec_v1())
    assert parity.parity_exact
    assert parity.highs.selected_nodes[1].raw_id == 2
    assert parity.highs.objective == pytest.approx(5.0)
