"""Phase 1 Real RNS-CKKS (C++20 AVX-512IFMA, 0 B GPU) Verification & Negative-Control Suite.

Validates Mechanical Walls H1, H3, H4, H5 and Branch 6 PlanExecutor + Cost Calibration.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotgraph.ckks_bridge import (
    IsaMode,
    PlanInstruction,
    PlanOpcode,
    ProfileId,
    SlotGraphCKKSLib,
    SwiGLUMode,
    compile_extraction_to_plan,
)
from slotgraph.cost_model import CKKS_QWEN_TILE, CostModel
from slotgraph.ilp_extractor import ExtractionConfig, extract_joint_verified
from slotgraph.ir import EClass, ENode, Packing, SaturatedEGraph
from slotgraph.workloads import load_qwen25_layer0_slices, run_workload_b_qwen25_swiglu

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ckks_lib() -> SlotGraphCKKSLib:
    return SlotGraphCKKSLib()


def test_h4_10k_limb_scalar_vs_avx512ifma_zero_mismatches(ckks_lib: SlotGraphCKKSLib) -> None:
    if sys.platform == "win32" or os.environ.get("SLOTGRAPH_REQUIRE_IFMA") == "1":
        assert ckks_lib.cpu_has_avx512ifma(), "Expected AVX-512IFMA support on Ryzen 7 9800X3D"
    mismatches = ckks_lib.verify_isa_parity(log2_n=10, num_limbs=10000, seed=20261215)
    assert mismatches == 0


def test_real_rlwe_plan_executor_algebra_and_negative_controls(ckks_lib: SlotGraphCKKSLib) -> None:
    dim = 16
    rng = np.random.default_rng(7)
    x = rng.uniform(-0.5, 0.5, size=dim)
    y = rng.uniform(-0.5, 0.5, size=dim)

    with ckks_lib.create_context(
        profile=ProfileId.CKKS_14_COMPACT, isa=IsaMode.AVX512_IFMA, num_threads=4
    ) as rt:
        # 1. DSq & CrossProdB sharing a SINGLE Conj(z) e-class!
        prog_dsq = [
            PlanInstruction(PlanOpcode.INPUT, arg0=0),
            PlanInstruction(PlanOpcode.CONJ, arg0=0),
            PlanInstruction(PlanOpcode.DSQ, arg0=0, arg1=1),
        ]
        res_dsq = rt.execute_plan(dim=dim, inputs_re=x[None, :], inputs_im=y[None, :], instrs=prog_dsq)
        assert res_dsq.counters.conjugations == 1
        assert res_dsq.counters.hmults == 1
        assert float(np.max(np.abs(res_dsq.dec_re - x**2))) < 1e-6
        assert float(np.max(np.abs(res_dsq.dec_im - y**2))) < 1e-6

        prog_xpb = [
            PlanInstruction(PlanOpcode.INPUT, arg0=0),
            PlanInstruction(PlanOpcode.CONJ, arg0=0),
            PlanInstruction(PlanOpcode.CROSSPROD_B, arg0=0, arg1=1),
        ]
        res_xpb = rt.execute_plan(dim=dim, inputs_re=x[None, :], inputs_im=y[None, :], instrs=prog_xpb)
        assert res_xpb.counters.conjugations == 1
        assert res_xpb.counters.hmults == 1
        assert float(np.max(np.abs(res_xpb.dec_re - x * y))) < 1e-6

        # 2. Dual-const conjugate propagation: conj(z + c*(1+i)) == conj(z) + c*(1-i) vs broken c*(1+i)!
        c_val = 0.4
        prog_ref = [
            PlanInstruction(PlanOpcode.INPUT, arg0=0),
            PlanInstruction(PlanOpcode.ADD_DUAL_CONST, arg0=0, param_f=c_val),
            PlanInstruction(PlanOpcode.CONJ, arg0=1),
        ]
        prog_good = [
            PlanInstruction(PlanOpcode.INPUT, arg0=0),
            PlanInstruction(PlanOpcode.CONJ, arg0=0),
            PlanInstruction(PlanOpcode.ADD_DUAL_CONST_CONJ, arg0=1, param_f=c_val),
        ]
        prog_bad = [
            PlanInstruction(PlanOpcode.INPUT, arg0=0),
            PlanInstruction(PlanOpcode.CONJ, arg0=0),
            PlanInstruction(PlanOpcode.ADD_DUAL_CONST, arg0=1, param_f=c_val),
        ]
        r_ref = rt.execute_plan(dim=dim, inputs_re=x[None, :], inputs_im=y[None, :], instrs=prog_ref)
        r_good = rt.execute_plan(dim=dim, inputs_re=x[None, :], inputs_im=y[None, :], instrs=prog_good)
        r_bad = rt.execute_plan(dim=dim, inputs_re=x[None, :], inputs_im=y[None, :], instrs=prog_bad)
        err_good = float(
            np.max(np.abs((r_good.dec_re + 1j * r_good.dec_im) - (r_ref.dec_re + 1j * r_ref.dec_im)))
        )
        err_bad = float(
            np.max(np.abs((r_bad.dec_re + 1j * r_bad.dec_im) - (r_ref.dec_re + 1j * r_ref.dec_im)))
        )
        assert err_good < 1e-7
        assert err_bad > 0.75  # 2 * c_val = 0.8 imaginary-lane corruption caught!

        # 3. Odd rotation across M = X^(N/4): Rot_1(M*z) == -M*Rot_1(z), dropping minus fails!
        prog_rot_lhs = [
            PlanInstruction(PlanOpcode.INPUT, arg0=0),
            PlanInstruction(PlanOpcode.PHASE_M, arg0=0, param_i=1),
            PlanInstruction(PlanOpcode.ROT, arg0=1, param_i=1),
        ]
        prog_rot_good = [
            PlanInstruction(PlanOpcode.INPUT, arg0=0),
            PlanInstruction(PlanOpcode.ROT, arg0=0, param_i=1),
            PlanInstruction(PlanOpcode.PHASE_M, arg0=1, param_i=1),
            PlanInstruction(PlanOpcode.NEG, arg0=2),
        ]
        prog_rot_bad = [
            PlanInstruction(PlanOpcode.INPUT, arg0=0),
            PlanInstruction(PlanOpcode.ROT, arg0=0, param_i=1),
            PlanInstruction(PlanOpcode.PHASE_M, arg0=1, param_i=1),
        ]
        rl = rt.execute_plan(dim=dim, inputs_re=x[None, :], inputs_im=y[None, :], instrs=prog_rot_lhs)
        rg = rt.execute_plan(dim=dim, inputs_re=x[None, :], inputs_im=y[None, :], instrs=prog_rot_good)
        rb = rt.execute_plan(dim=dim, inputs_re=x[None, :], inputs_im=y[None, :], instrs=prog_rot_bad)
        assert float(np.max(np.abs((rl.dec_re + 1j * rl.dec_im) - (rg.dec_re + 1j * rg.dec_im)))) < 1e-7
        assert float(np.max(np.abs((rl.dec_re + 1j * rl.dec_im) - (rb.dec_re + 1j * rb.dec_im)))) > 0.4


def test_branch6_compiler_to_plan_executor_and_key_ram_switch(ckks_lib: SlotGraphCKKSLib) -> None:
    bundle = load_qwen25_layer0_slices(tile_dim=64)
    rng = np.random.default_rng(123)
    x_real = rng.normal(0.0, 0.4, size=64)
    ref_gu = (bundle.w_gate @ x_real) * (bundle.w_up @ x_real)

    eg = SaturatedEGraph(
        circuit_name="test_key_budget_switch",
        root_classes={"root": 3},
        classes=(
            EClass(0, Packing.REAL_ONLY, (ENode(0, 0, "InputReal", (), dim=64),)),
            EClass(10, Packing.UNKNOWN, (ENode(10, 10, "PairWeights", (), dim=64),)),
            EClass(
                1,
                Packing.COMPLEX_DUAL,
                (
                    ENode(1, 1, "BSGS2DComplex", (10, 0), dim=64),
                    ENode(2, 1, "THBSGS3DComplex", (10, 0), dim=64),
                ),
            ),
            EClass(2, Packing.COMPLEX_DUAL, (ENode(3, 2, "Conj", (1,), dim=64),)),
            EClass(
                3,
                Packing.REAL_ONLY,
                (
                    ENode(4, 3, "CrossProdA", (1,), dim=64),
                    ENode(5, 3, "CrossProdB", (1, 2), dim=64),
                ),
            ),
        ),
    )

    with ckks_lib.create_context(
        profile=ProfileId.CKKS_15_QWEN_TILE, isa=IsaMode.AVX512_IFMA, num_threads=8
    ) as rt:
        timings = rt.bench_primitives(repeats=3)
        cm = CostModel.from_measured_primitives(timings.to_dict())

        # Unconstrained -> BSGS2DComplex (14 keys); tight 10-key budget -> THBSGS3DComplex (9 keys)!
        p_free = extract_joint_verified(
            eg, cm, ExtractionConfig(ckks_params=CKKS_QWEN_TILE, max_galois_keys=None)
        )
        p_tight = extract_joint_verified(
            eg, cm, ExtractionConfig(ckks_params=CKKS_QWEN_TILE, max_galois_keys=10)
        )
        assert p_free.parity_exact and p_tight.parity_exact
        assert p_tight.highs.selected_nodes[1].op == "THBSGS3DComplex"
        assert len(p_tight.highs.used_galois_keys) == 9

        plan_3d = compile_extraction_to_plan(p_tight.highs, matrix_3d_slots={1: 0})
        res = rt.execute_plan(
            dim=64,
            inputs_re=x_real[None, :],
            instrs=plan_3d,
            mats_3d_re=bundle.w_gate[None, :, :],
            mats_3d_im=bundle.w_up[None, :, :],
        )
        assert float(np.max(np.abs(res.dec_re - ref_gu))) < 1e-5

        # Verify hardware-calibrated wide vs narrow fallback on measured 9800X3D baseline ratios
        # (and exact HiGHS == CP-SAT 0.0 gap on live microbench-calibrated cost model).
        qwen_live = run_workload_b_qwen25_swiglu(cm)
        assert qwen_live["wide_n64_ilp_choice"]["selected_root_op"] == "ComplexSwiGLUNonlinear"
        assert qwen_live["wide_n64_ilp_choice"]["highs_cpsat_gap"] == 0.0
        assert qwen_live["narrow_n4_fallback_control"]["highs_cpsat_gap"] == 0.0

        cm_9800x3d = CostModel.from_measured_primitives(
            {
                "rot_us": 48557.4,
                "hoisted_baby_rot_us": 28247.3,
                "decompose_us": 28349.6,
                "moddown_us": 7893.6,
                "conj_us": 64498.3,
                "hmult_us": 78113.4,
                "pmult_us": 3005.3,
                "add_us": 1059.2,
                "phase_m_us": 1727.6,
            }
        )
        qwen_cal = run_workload_b_qwen25_swiglu(cm_9800x3d)
        assert qwen_cal["wide_n64_ilp_choice"]["selected_root_op"] == "ComplexSwiGLUNonlinear"
        assert qwen_cal["narrow_n4_fallback_control"]["fell_back_to_real_slot"] is True


def test_real_weight_swiglu_1t_vs_8t_and_counters(ckks_lib: SlotGraphCKKSLib) -> None:
    bundle = load_qwen25_layer0_slices(tile_dim=16)
    rng = np.random.default_rng(99)
    x1 = rng.normal(0.0, 0.4, size=16)
    x2 = rng.normal(0.0, 0.4, size=16)

    def ref_swiglu(x: np.ndarray) -> np.ndarray:
        g = bundle.w_gate @ x
        u = bundle.w_up @ x
        sg = 0.0156 + 0.5 * g + 0.2385 * g**2 - 0.0148 * g**4 + 0.00045 * g**6
        return sg * u

    with ckks_lib.create_context(
        profile=ProfileId.CKKS_15_QWEN_TILE, isa=IsaMode.AVX512_IFMA, num_threads=1
    ) as rt1:
        r_1t = rt1.run_swiglu(
            mode=SwiGLUMode.SLOTGRAPH_SINGLE_2D, x1=x1, w_gate=bundle.w_gate, w_up=bundle.w_up, repeats=1
        )
    with ckks_lib.create_context(
        profile=ProfileId.CKKS_15_QWEN_TILE, isa=IsaMode.AVX512_IFMA, num_threads=8
    ) as rt8:
        r_8t = rt8.run_swiglu(
            mode=SwiGLUMode.SLOTGRAPH_SINGLE_2D, x1=x1, w_gate=bundle.w_gate, w_up=bundle.w_up, repeats=1
        )
        r_dual = rt8.run_swiglu(
            mode=SwiGLUMode.SLOTGRAPH_DUAL_STREAM_B2,
            x1=x1,
            x2=x2,
            w_gate=bundle.w_gate,
            w_up=bundle.w_up,
            repeats=1,
        )
        r_b2 = rt8.run_swiglu(
            mode=SwiGLUMode.SHARED_BABY_REAL, x1=x1, w_gate=bundle.w_gate, w_up=bundle.w_up, repeats=1
        )

    assert float(np.max(np.abs(r_1t.dec_re - r_8t.dec_re))) == 0.0
    assert float(np.max(np.abs(r_8t.dec_re - ref_swiglu(x1)))) < 1e-5
    assert float(np.max(np.abs(r_dual.dec_re - ref_swiglu(x1)))) < 1e-5
    assert float(np.max(np.abs(r_dual.dec_im - ref_swiglu(x2)))) < 1e-5
    # Verify exact op-count reductions (dim=16 -> 4x4: single=6 rots vs shared-baby=9 rots).
    assert (r_8t.counters.rotations + r_8t.counters.hoisted_rots) == 6
    assert (r_b2.counters.rotations + r_b2.counters.hoisted_rots) == 9
    assert r_8t.counters.conjugations == 1


def test_h4_stop_file_rc3_checkpoint(tmp_path: Path) -> None:
    stop = tmp_path / "stop.flag"
    stop.write_text("halt", encoding="utf-8")
    out_file = tmp_path / "phase1_stop.json"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "run_phase1_suite.py"),
            "--blocks",
            "2",
            "--prim-repeats",
            "2",
            "--stop-file",
            str(stop),
            "--out",
            str(out_file),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 3
    assert out_file.is_file()
    assert '"interrupted_rc3"' in out_file.read_text(encoding="utf-8")
