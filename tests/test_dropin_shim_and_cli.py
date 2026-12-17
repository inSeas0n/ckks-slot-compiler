"""Drop-In Shim, Fail-Closed Negative Controls & Outside-CWD Installed `slotgraph` CLI Tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from slotgraph import (
    CompiledCKKSPlan,
    ExtractedPlan,
    LeanVerificationReport,
    __version__,
    assert_verified,
    compile_ckks_plan,
    extract_optimal_plan,
    verify_circuit_lean,
)
from slotgraph.ir import CircuitIR, CircuitNode, Packing


def test_version_and_shim_reexports() -> None:
    assert __version__ == "1.1.0"
    assert callable(compile_ckks_plan)
    assert callable(extract_optimal_plan)
    assert callable(verify_circuit_lean)
    assert callable(assert_verified)


def test_extract_and_compile_ckks_plan_positive_controls() -> None:
    # 1. Exact extraction with tight 10-key Galois RAM cap forces 3D TH-BSGS (9 keys) at 0.0 gap.
    ext = extract_optimal_plan("swiglu", dim=64, max_galois_keys=10)
    assert isinstance(ext, ExtractedPlan)
    assert ext.parity_exact and ext.highs_cpsat_gap == 0.0 and ext.z3_verified
    assert ext.selected_ops[1] == "THBSGS3DComplex"
    assert len(ext.used_galois_keys) == 9
    assert_verified(ext)

    # 2. Narrow n=4 fallback automatically chooses RealSwiGLUNonlinear.
    ext_n4 = extract_optimal_plan("swiglu_n4")
    assert ext_n4.selected_ops[4] == "RealSwiGLUNonlinear"
    assert_verified(ext_n4)

    # 3. End-to-end compile_ckks_plan lowers verified DAG into PlanExecutor bytecode.
    plan = compile_ckks_plan("crossprod_tile", dim=64, max_galois_keys=10)
    assert isinstance(plan, CompiledCKKSPlan)
    assert plan.verified and len(plan.instructions) >= 3
    assert_verified(plan)


def test_fail_closed_shim_negative_controls() -> None:
    # Negative Control 1: Illegal complex-plaintext fusion on a COMPLEX_DUAL input (Wall H3).
    bad_ir = CircuitIR(
        name="illegal_complex_fusion",
        nodes=(
            CircuitNode("z_in", "InputComplex", packing=Packing.COMPLEX_DUAL),
            CircuitNode("w12", "Weight"),
            CircuitNode("bad_fuse", "MatVecComplex", args=("w12", "z_in")),
        ),
        roots=("bad_fuse",),
    )
    with pytest.raises(RuntimeError, match="H3"):
        assert_verified(bad_ir)
    with pytest.raises(RuntimeError, match="H3"):
        extract_optimal_plan(bad_ir)
    with pytest.raises(RuntimeError, match="H3"):
        compile_ckks_plan(bad_ir)
    with pytest.raises(RuntimeError, match="H3"):
        verify_circuit_lean(bad_ir)

    # Negative Control 2: Forged level-underflowing schedule MUST fail closed in assert_verified.
    good = extract_optimal_plan("crossprod_tile", dim=64)
    bad_levels = dict(good.extraction.levels)
    bad_levels[3] = good.config.ckks_params.max_level + 1  # out-of-range level
    forged_extraction = replace(good.extraction, levels=bad_levels)
    forged_plan = replace(good, extraction=forged_extraction)
    with pytest.raises(RuntimeError, match="Level out of range|verification failed"):
        assert_verified(forged_plan)

    # Negative Control 3: Forged cyclic topological order MUST fail closed in assert_verified.
    bad_topo = {cid: 0 for cid in good.extraction.topo_order}
    cyclic_plan = replace(good, extraction=replace(good.extraction, topo_order=bad_topo))
    with pytest.raises(RuntimeError, match="Topological order|verification failed"):
        assert_verified(cyclic_plan)

    # Negative Control 4: Failed Lean report MUST fail closed in assert_verified.
    bad_lean = LeanVerificationReport(
        passed=False,
        positive_modules=(),
        audited_theorems=0,
        axiom_print_checks=0,
        negative_controls_passed=0,
        negative_controls_total=7,
        forbidden_axioms=("CyclotomicPhase.lean:sorryAx",),
        emitted_cert_verified=False,
        details=("FAIL synthetic negative control",),
    )
    with pytest.raises(RuntimeError, match="Lean verification failed"):
        assert_verified(bad_lean)


def test_verify_circuit_lean_tower_positive_and_neg_controls() -> None:
    rep = verify_circuit_lean(include_neg=True)
    assert rep.passed
    assert rep.audited_theorems == 51
    assert rep.axiom_print_checks == 35
    assert rep.negative_controls_passed == 7
    assert rep.negative_controls_total == 7
    assert not rep.forbidden_axioms
    assert_verified(rep)


def test_installed_slotgraph_cli_outside_cwd_without_pythonpath(tmp_path: Path) -> None:
    """Hard-Negative Control (W4): installed `slotgraph` runs from tmp_path with PYTHONPATH stripped."""
    cli_bin = shutil.which("slotgraph")
    assert cli_bin is not None, "Installed `slotgraph` script not found on PATH (run `uv sync`)"

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"

    # 1. audit-summary
    p_audit = subprocess.run(
        [cli_bin, "audit-summary", "--json"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_audit.returncode == 0, f"audit-summary failed: {p_audit.stderr}\n{p_audit.stdout}"
    d_audit = json.loads(p_audit.stdout)
    assert d_audit["version"] == "1.1.0"
    assert d_audit["zero_gpu_enforced"] is True
    assert d_audit["cuda_zero_includes"] is True
    assert d_audit["lean_audited_public_theorems"] == 51

    # 2. extract
    p_ext = subprocess.run(
        [cli_bin, "extract", "--workload", "swiglu", "--max-galois-keys", "10", "--json"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_ext.returncode == 0, f"extract failed: {p_ext.stderr}\n{p_ext.stdout}"
    d_ext = json.loads(p_ext.stdout)
    assert d_ext["parity_exact"] is True
    assert d_ext["highs_cpsat_gap"] == 0.0
    assert d_ext["z3_verified"] is True
    assert d_ext["selected_ops"]["1"] == "THBSGS3DComplex"
    assert d_ext["num_galois_keys"] == 9

    # 3. compile
    p_comp = subprocess.run(
        [cli_bin, "compile", "--workload", "crossprod_tile", "--max-galois-keys", "10", "--json"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_comp.returncode == 0, f"compile failed: {p_comp.stderr}\n{p_comp.stdout}"
    d_comp = json.loads(p_comp.stdout)
    assert d_comp["verified"] is True
    assert d_comp["num_instructions"] >= 3
