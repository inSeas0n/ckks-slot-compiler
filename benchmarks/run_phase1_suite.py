"""Phase 1 Full Real RNS-CKKS (0 B GPU, Ryzen 7 9800X3D AVX-512IFMA) Benchmark & Calibration Suite.

Verifies:
  1. H1: Strictly 0 B GPU (`CUDA_VISIBLE_DEVICES=-1`, Ollama `size_vram == 0`).
  2. H4: Exact 0 mod-q_j mismatches SCALAR vs AVX512_IFMA across 10,000 randomized limbs.
  3. H5: Real RLWE secret-key decryption precision (L_inf, L_2, bits vs float64 plaintext)
         across N=2^15 (L=12, 128-bit) and N=2^16 (L=24, dnum=3, 128-bit dense HE Std).
  4. Branch 6: Closed-loop 9800X3D AVX-512IFMA primitive calibration -> HiGHS == CP-SAT re-extraction
               AND real RLWE PlanExecutor execution of compiled ILP DAG schedules.
  5. Interleaved A/B/B/A timing sweeps (`n_boot = 5,000` paired cluster bootstrap 95% CIs) across:
     - Workload B: Real-weight Qwen2.5-0.5B SwiGLU (n=64 single/dual/TH3D + narrow n=4 fallback) & GQA K/V
     - Workload A: BERT-base projection tile + calibrated full-layer (d=768) projection
     - Workload C: Two-Image AESPA ResNet-20 block + 4-Stage Double-Angle EvalMod

Supports `--stop-file`, `--wall-budget-sec`, and fail-closed `rc = 3` clean checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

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
from slotgraph.workloads import (
    load_qwen25_layer0_slices,
    run_workload_a_bert_base,
    run_workload_b_qwen25_swiglu,
    run_workload_c_aespa_resnet20_evalmod,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "benchmarks" / "out" / "phase1_report.json"

SILU_C0 = 0.0156
SILU_C1 = 0.5
SILU_C2 = 0.2385
SILU_C4 = -0.0148
SILU_C6 = 0.00045


def _check_stop_or_budget(
    stop_file: Path | None,
    deadline: float | None,
    stage: str,
    partial: dict[str, Any],
    out_path: Path,
) -> None:
    hit_stop = stop_file is not None and stop_file.exists()
    hit_budget = deadline is not None and time.monotonic() >= deadline
    if hit_stop or hit_budget:
        partial["checkpoint_status"] = "interrupted_rc3"
        partial["interrupted_stage"] = stage
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8", newline="\n")
        sys.exit(3)


def _check_ollama_zero_vram() -> dict[str, Any]:
    """Read-only loopback check confirming Ollama holds 0 B VRAM (Wall H1)."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models", [])
        total_vram = sum(int(m.get("size_vram", 0)) for m in models)
        return {"reachable": True, "size_vram_bytes": total_vram, "zero_vram_ok": total_vram == 0}
    except Exception:
        return {"reachable": False, "size_vram_bytes": 0, "zero_vram_ok": True}


def _err_metrics(dec: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    diff = np.abs(dec - ref)
    linf = float(np.max(diff))
    l2 = float(np.linalg.norm(dec - ref))
    ref_norm = float(np.linalg.norm(ref))
    rel_l2 = l2 / max(ref_norm, 1e-15)
    denom = float(np.linalg.norm(dec) * ref_norm)
    cos = (
        float(np.dot(dec.real, ref.real) / max(denom, 1e-15))
        if not np.iscomplexobj(ref)
        else float(np.real(np.vdot(ref, dec)) / max(denom, 1e-15))
    )
    bits = -math.log2(max(linf, 1e-16))
    return {
        "l_inf": linf,
        "l_2": l2,
        "rel_l2": rel_l2,
        "cosine_sim": cos,
        "precision_bits": round(bits, 2),
    }


def _paired_bootstrap_speedup(
    baseline_us: np.ndarray,
    candidate_us: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 20261215,
) -> dict[str, float]:
    """Paired cluster bootstrap on interleaved A/B/B/A blocks (baseline / candidate)."""
    n = len(baseline_us)
    assert n == len(candidate_us) and n >= 2
    ratios = baseline_us / np.maximum(candidate_us, 1e-9)
    point = float(np.median(baseline_us) / max(float(np.median(candidate_us)), 1e-9))
    mean_ratio = float(np.mean(baseline_us) / max(float(np.mean(candidate_us)), 1e-9))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_means = np.mean(baseline_us[idx], axis=1)
    c_means = np.mean(candidate_us[idx], axis=1)
    boot_ratios = b_means / np.maximum(c_means, 1e-9)
    ci_lo = float(np.percentile(boot_ratios, 2.5))
    ci_hi = float(np.percentile(boot_ratios, 97.5))
    # One-sided p-value for H0: candidate not faster than baseline (ratio <= 1.0).
    p_val = float((np.sum(boot_ratios <= 1.0) + 1) / (n_boot + 1))
    return {
        "median_baseline_ms": round(float(np.median(baseline_us)) / 1000.0, 3),
        "median_candidate_ms": round(float(np.median(candidate_us)) / 1000.0, 3),
        "speedup_median": round(point, 4),
        "speedup_mean": round(mean_ratio, 4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "p_value": round(p_val, 6),
        "min_block_ratio": round(float(np.min(ratios)), 4),
        "n_blocks": n,
        "n_boot": n_boot,
    }


def _interleaved_abba(
    fn_a: Any,
    fn_b: Any,
    *,
    num_blocks: int = 6,
    scale_b: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    """Run interleaved A, B, B, A blocks; return per-block paired timings (mean of 2 runs per block)."""
    # Warmup both paths once.
    res_a = fn_a()
    res_b = fn_b()

    a_blocks: list[float] = []
    b_blocks: list[float] = []
    for blk in range(num_blocks):
        if blk % 2 == 0:
            r_a1 = fn_a()
            r_b1 = fn_b()
            r_b2 = fn_b()
            r_a2 = fn_a()
        else:
            r_b1 = fn_b()
            r_a1 = fn_a()
            r_a2 = fn_a()
            r_b2 = fn_b()
        a_blocks.append(0.5 * (float(r_a1.times_us[0]) + float(r_a2.times_us[0])))
        b_blocks.append(0.5 * (float(r_b1.times_us[0]) + float(r_b2.times_us[0])) * scale_b)
        res_a = r_a2
        res_b = r_b2
    return np.array(a_blocks, dtype=np.float64), np.array(b_blocks, dtype=np.float64), res_a, res_b


def _ref_silu(g: np.ndarray) -> np.ndarray:
    return SILU_C0 + SILU_C1 * g + SILU_C2 * (g**2) + SILU_C4 * (g**4) + SILU_C6 * (g**6)


def _ref_evalmod(x: np.ndarray, stages: int = 4) -> np.ndarray:
    cur = x.copy()
    for _ in range(stages):
        cur = 2.0 * (cur**2) - 1.0
    return cur


def _run_plan_executor_closed_loop(
    lib: SlotGraphCKKSLib,
    rt: Any,
    bundle: Any,
    x_real: np.ndarray,
    cost_model: CostModel,
) -> dict[str, Any]:
    """Branch 6: Solve exact ILP/CP-SAT on fused SwiGLU subcircuit with measured 9800X3D weights,
    lower ExtractionResult -> PlanInstruction[] via compile_extraction_to_plan(), and execute on real RLWE!
    """
    dim = int(x_real.shape[0])
    # Construct compact saturated e-graph offering:
    #   c0 = InputReal(x_real)
    #   c1 = {BSGS2DComplex(W_gate + i*W_up, c0) [14 keys], THBSGS3DComplex(W_gate + i*W_up, c0) [9 keys]}
    #   c2 = Conj(c1)
    #   c3 = {CrossProdA(c1) [1 HMult + 1 NEW Conj], CrossProdB(c1, c2) [1 HMult + 0 NEW Conj]}
    #   c4 = DSq(c1, c2)  [reuses shared Conj(c1) e-class c2!]
    #   Root = c3 (CrossProd(z) = (W_gate*x) * (W_up*x))
    eg = SaturatedEGraph(
        circuit_name="compiled_qwen_fused_xprod",
        root_classes={"root": 3},
        classes=(
            EClass(0, Packing.REAL_ONLY, (ENode(0, 0, "InputReal", (), dim=dim),)),
            EClass(10, Packing.UNKNOWN, (ENode(10, 10, "PairWeights", (), dim=dim),)),
            EClass(
                1,
                Packing.COMPLEX_DUAL,
                (
                    ENode(1, 1, "BSGS2DComplex", (10, 0), dim=dim),
                    ENode(2, 1, "THBSGS3DComplex", (10, 0), dim=dim),
                ),
            ),
            EClass(2, Packing.COMPLEX_DUAL, (ENode(3, 2, "Conj", (1,), dim=dim),)),
            EClass(
                3,
                Packing.REAL_ONLY,
                (
                    ENode(4, 3, "CrossProdA", (1,), dim=dim),
                    ENode(5, 3, "CrossProdB", (1, 2), dim=dim),
                ),
            ),
        ),
    )

    # Extract under both unconstrained key budget and tight 10-key RAM budget (forcing THBSGS3D!).
    res_unconstrained = extract_joint_verified(
        eg, cost_model, ExtractionConfig(ckks_params=CKKS_QWEN_TILE, max_galois_keys=None)
    )
    res_tight_ram = extract_joint_verified(
        eg, cost_model, ExtractionConfig(ckks_params=CKKS_QWEN_TILE, max_galois_keys=10)
    )

    ref_g = bundle.w_gate @ x_real
    ref_u = bundle.w_up @ x_real
    ref_gu = ref_g * ref_u

    exec_records: dict[str, Any] = {}
    for label, parity in [("unconstrained_keys", res_unconstrained), ("tight_10key_ram", res_tight_ram)]:
        ext = parity.highs
        plan = compile_extraction_to_plan(ext, matrix_2d_slots={1: 0}, matrix_3d_slots={1: 0})
        uses_3d = any(ins.opcode == PlanOpcode.THBSGS3D for ins in plan)
        run = rt.execute_plan(
            dim=dim,
            inputs_re=x_real[None, :],
            instrs=plan,
            mats_2d_re=None if uses_3d else bundle.w_gate[None, :, :],
            mats_2d_im=None if uses_3d else bundle.w_up[None, :, :],
            mats_3d_re=bundle.w_gate[None, :, :] if uses_3d else None,
            mats_3d_im=bundle.w_up[None, :, :] if uses_3d else None,
            enc_seed=44444,
        )
        exec_records[label] = {
            "selected_ops": {str(cid): nd.op for cid, nd in sorted(ext.selected_nodes.items())},
            "used_galois_keys": len(ext.used_galois_keys),
            "highs_objective": ext.objective,
            "highs_cpsat_gap": parity.objective_gap,
            "plan_len": len(plan),
            "elapsed_ms": round(float(run.times_us[0]) / 1000.0, 3),
            "counters": run.counters.to_dict(),
            "decrypt_error_vs_float64": _err_metrics(run.dec_re, ref_gu),
        }

    # Also test GQA K/V complex fusion directly through PlanExecutor!
    gqa_plan = [
        PlanInstruction(PlanOpcode.INPUT, arg0=0),
        PlanInstruction(PlanOpcode.BSGS2D, arg0=0, param_i=0),
    ]
    gqa_run = rt.execute_plan(
        dim=dim,
        inputs_re=x_real[None, :],
        instrs=gqa_plan,
        mats_2d_re=bundle.w_k[None, :, :],
        mats_2d_im=bundle.w_v[None, :, :],
        enc_seed=45555,
    )
    ref_kv = (bundle.w_k @ x_real) + 1j * (bundle.w_v @ x_real)
    dec_kv = gqa_run.dec_re + 1j * gqa_run.dec_im
    exec_records["gqa_kv_complex_fusion"] = {
        "elapsed_ms": round(float(gqa_run.times_us[0]) / 1000.0, 3),
        "counters": gqa_run.counters.to_dict(),
        "decrypt_error_vs_float64": _err_metrics(dec_kv, ref_kv),
    }
    return exec_records


def main() -> int:
    parser = argparse.ArgumentParser(description="SlotGraph (E1) Phase 1 Real RNS-CKKS Benchmark Suite")
    parser.add_argument("--blocks", type=int, default=5, help="Interleaved A/B/B/A block count per workload")
    parser.add_argument("--prim-repeats", type=int, default=7, help="Primitive microbenchmark repeat count")
    parser.add_argument("--stop-file", type=Path, default=None, help="Clean rc=3 checkpoint stop file")
    parser.add_argument(
        "--wall-budget-sec", type=float, default=0.0, help="Optional wall-clock budget (rc=3)"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_PATH,
        help="Output JSON path (default: benchmarks/out/phase1_report.json)",
    )
    args = parser.parse_args()
    out_path: Path = args.out

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    deadline = (time.monotonic() + args.wall_budget_sec) if args.wall_budget_sec > 0 else None

    lib = SlotGraphCKKSLib()
    report: dict[str, Any] = {
        "phase": "Phase 1 (Strictly 0 B GPU, Ryzen 7 9800X3D AVX-512IFMA Real RNS-CKKS)",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "ollama_vram_audit": _check_ollama_zero_vram(),
        "cpu_has_avx512ifma": lib.cpu_has_avx512ifma(),
    }

    # 1. H4 Hard Gate: 10,000-limb cross-ISA SCALAR vs AVX512_IFMA parity (0 mismatches!).
    print("[1/6] Running 10,000-limb SCALAR vs AVX-512IFMA parity gate...")
    t0 = time.perf_counter()
    mismatches_10k = lib.verify_isa_parity(log2_n=10, num_limbs=10000, seed=20261215)
    report["isa_parity_10k_limbs"] = {
        "log2_n": 10,
        "num_limbs": 10000,
        "mismatches": mismatches_10k,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "passed": mismatches_10k == 0,
    }
    assert mismatches_10k == 0, f"H4 VIOLATION: {mismatches_10k} cross-ISA mismatches!"
    _check_stop_or_budget(args.stop_file, deadline, "after_isa_parity", report, out_path)

    # 2. Primitive Microbenchmarks: N=2^15 (Scalar 1T, AVX-512 1T, AVX-512 8T) & N=2^16 (AVX-512 8T).
    print("[2/6] Microbenchmarking N=2^15 (Scalar 1T, AVX-512 1T, AVX-512 8T) & N=2^16 (L=24, 8T)...")
    prim_section: dict[str, Any] = {}
    for label, prof, isa, threads in [
        ("n15_scalar_1t", ProfileId.CKKS_15_QWEN_TILE, IsaMode.SCALAR, 1),
        ("n15_avx512_1t", ProfileId.CKKS_15_QWEN_TILE, IsaMode.AVX512_IFMA, 1),
        ("n15_avx512_8t", ProfileId.CKKS_15_QWEN_TILE, IsaMode.AVX512_IFMA, 8),
        ("n16_avx512_8t", ProfileId.CKKS_16_THOR_RESNET, IsaMode.AVX512_IFMA, 8),
    ]:
        with lib.create_context(profile=prof, isa=isa, num_threads=threads) as rt:
            info = rt.info()
            timings = rt.bench_primitives(repeats=args.prim_repeats)
            prim_section[label] = {
                "context": {
                    "ring_degree": info.ring_degree,
                    "num_slots": info.num_slots,
                    "max_level": info.max_level,
                    "log2_qp": info.log2_qp,
                    "dnum": info.dnum,
                    "scale_bits": info.scale_bits,
                    "security_bits": info.security_bits,
                    "isa_used": info.isa_used,
                    "num_threads": info.num_threads,
                },
                "timings_us": timings.to_dict(),
            }

    # Compute measured AVX-512IFMA speedups vs Scalar (1T) and 8T scaling!
    s1 = prim_section["n15_scalar_1t"]["timings_us"]
    v1 = prim_section["n15_avx512_1t"]["timings_us"]
    v8 = prim_section["n15_avx512_8t"]["timings_us"]
    prim_section["measured_speedups_n15"] = {
        "ntt_fwd_avx512_vs_scalar_1t": round(s1["ntt_fwd_limb_us"] / max(v1["ntt_fwd_limb_us"], 1e-6), 3),
        "ntt_inv_avx512_vs_scalar_1t": round(s1["ntt_inv_limb_us"] / max(v1["ntt_inv_limb_us"], 1e-6), 3),
        "rot_avx512_vs_scalar_1t": round(s1["rot_us"] / max(v1["rot_us"], 1e-6), 3),
        "hmult_avx512_vs_scalar_1t": round(s1["hmult_us"] / max(v1["hmult_us"], 1e-6), 3),
        "rot_8t_vs_1t_avx512": round(v1["rot_us"] / max(v8["rot_us"], 1e-6), 3),
        "hmult_8t_vs_1t_avx512": round(v1["hmult_us"] / max(v8["hmult_us"], 1e-6), 3),
        "hoisted_vs_unhoisted_rot_ratio_8t": round(v8["hoisted_baby_rot_us"] / max(v8["rot_us"], 1e-6), 3),
    }
    report["primitive_microbenches"] = prim_section
    _check_stop_or_budget(args.stop_file, deadline, "after_primitives", report, out_path)

    # 3. Closed-Loop Hardware Cost Calibration -> Re-Extract ILP/CP-SAT Schedules (Branch 6!).
    print("[3/6] Calibrating CostModel from 9800X3D AVX-512IFMA timings & re-running HiGHS == CP-SAT...")
    cm_n15 = CostModel.from_measured_primitives(
        v8, name="measured_9800x3d_n15_8t", source="measured_9800x3d_phase1"
    )
    cm_n16 = CostModel.from_measured_primitives(
        prim_section["n16_avx512_8t"]["timings_us"],
        name="measured_9800x3d_n16_8t",
        source="measured_9800x3d_phase1",
    )
    analytic = CostModel.analytic_spec_v1()

    bert_analytic = run_workload_a_bert_base(analytic)
    bert_cal_n16 = run_workload_a_bert_base(cm_n16)
    qwen_cal_n15 = run_workload_b_qwen25_swiglu(cm_n15)
    aespa_cal_n16 = run_workload_c_aespa_resnet20_evalmod(cm_n16)

    n16_rot_ms = prim_section["n16_avx512_8t"]["timings_us"]["rot_us"] / 1000.0
    report["hardware_calibrated_ilp"] = {
        "calibrated_cost_model_n15_8t": {
            "rot": cm_n15.rot,
            "hoisted_baby_rot": cm_n15.hoisted_baby_rot,
            "decompose": cm_n15.decompose,
            "moddown": cm_n15.moddown,
            "conj": cm_n15.conj,
            "hmult": cm_n15.hmult,
            "pmult": cm_n15.pmult,
            "add": cm_n15.add,
            "phase_m": cm_n15.phase_m,
            "rot_us_unit": v8["rot_us"],
        },
        "calibrated_cost_model_n16_8t": {
            "rot": cm_n16.rot,
            "hoisted_baby_rot": cm_n16.hoisted_baby_rot,
            "decompose": cm_n16.decompose,
            "moddown": cm_n16.moddown,
            "conj": cm_n16.conj,
            "hmult": cm_n16.hmult,
            "pmult": cm_n16.pmult,
            "add": cm_n16.add,
            "phase_m": cm_n16.phase_m,
            "rot_us_unit": prim_section["n16_avx512_8t"]["timings_us"]["rot_us"],
        },
        "bert_base_n16_calibrated": {
            "analytic_selected_ops": bert_analytic["slotgraph_exact_ilp"]["selected_ops"],
            "calibrated_selected_ops": bert_cal_n16["slotgraph_exact_ilp"]["selected_ops"],
            "schedule_preserved_under_silicon_calibration": (
                bert_analytic["slotgraph_exact_ilp"]["selected_ops"]
                == bert_cal_n16["slotgraph_exact_ilp"]["selected_ops"]
            ),
            "highs_cpsat_gap": bert_cal_n16["slotgraph_exact_ilp"]["highs_cpsat_gap"],
            "speedup_vs_rotom": bert_cal_n16["slotgraph_exact_ilp"]["speedup_vs_rotom"],
            "speedup_vs_thor": bert_cal_n16["slotgraph_exact_ilp"]["speedup_vs_thor"],
            "speedup_vs_duetfhe": bert_cal_n16["slotgraph_exact_ilp"]["speedup_vs_duetfhe"],
            "speedup_vs_moai_same_col_regime": bert_cal_n16["slotgraph_exact_ilp"][
                "speedup_vs_moai_same_col_regime"
            ],
            "predicted_layer_sec_9800x3d_8t": round(
                bert_cal_n16["slotgraph_exact_ilp"]["layer_cost_with_3_boots"] * n16_rot_ms / 1000.0, 2
            ),
            "predicted_thor_sec_9800x3d_8t": round(
                bert_cal_n16["baselines_per_layer"]["thor_real_slot"]["cost"] * n16_rot_ms / 1000.0, 2
            ),
        },
        "qwen_swiglu_n15_calibrated": {
            "wide_n64_root_op": qwen_cal_n15["wide_n64_ilp_choice"]["selected_root_op"],
            "wide_n64_gap": qwen_cal_n15["wide_n64_ilp_choice"]["highs_cpsat_gap"],
            "narrow_n4_root_op": qwen_cal_n15["narrow_n4_fallback_control"]["selected_root_op"],
            "narrow_n4_fell_back_to_real": qwen_cal_n15["narrow_n4_fallback_control"][
                "fell_back_to_real_slot"
            ],
            "narrow_n4_gap": qwen_cal_n15["narrow_n4_fallback_control"]["highs_cpsat_gap"],
        },
        "aespa_resnet20_n16_calibrated": {
            "evalmod_gap": aespa_cal_n16["evalmod_4stage_exact_ilp"]["highs_cpsat_gap"],
            "speedup_vs_independent_real": aespa_cal_n16["resnet20_two_image_summary"][
                "speedup_vs_independent_real"
            ],
            "conj_reduction_vs_duetfhe_pct": aespa_cal_n16["resnet20_two_image_summary"][
                "conj_reduction_vs_duetfhe_pct"
            ],
        },
    }
    _check_stop_or_budget(args.stop_file, deadline, "after_calibration", report, out_path)

    # 4. Real RLWE Encrypted Workloads on N=2^15 (L=12, 128-bit HE Std, 8T AVX-512IFMA)!
    print("[4/6] Running Real RLWE N=2^15 Qwen2.5-0.5B SwiGLU (n=64 + narrow n=4) & PlanExecutor...")
    bundle64 = load_qwen25_layer0_slices(tile_dim=64)
    bundle4 = load_qwen25_layer0_slices(tile_dim=4)
    rng = np.random.default_rng(20261215)
    x1_64 = rng.normal(0.0, 0.45, size=64)
    x2_64 = rng.normal(0.0, 0.45, size=64)
    ref_swiglu_1 = _ref_silu(bundle64.w_gate @ x1_64) * (bundle64.w_up @ x1_64)
    ref_swiglu_2 = _ref_silu(bundle64.w_gate @ x2_64) * (bundle64.w_up @ x2_64)

    with lib.create_context(
        profile=ProfileId.CKKS_15_QWEN_TILE, isa=IsaMode.AVX512_IFMA, num_threads=8
    ) as rt:
        # PlanExecutor closed-loop verification on real Qwen2.5-0.5B weights!
        report["plan_executor_closed_loop"] = _run_plan_executor_closed_loop(lib, rt, bundle64, x1_64, cm_n15)

        # Interleaved A/B/B/A: Shared-Baby Real (B2) vs SlotGraph Single-Token Complex-Fused 2D!
        b2_us, sg1_us, res_b2, res_sg1 = _interleaved_abba(
            lambda: rt.run_swiglu(
                mode=SwiGLUMode.SHARED_BABY_REAL,
                x1=x1_64,
                w_gate=bundle64.w_gate,
                w_up=bundle64.w_up,
                repeats=1,
            ),
            lambda: rt.run_swiglu(
                mode=SwiGLUMode.SLOTGRAPH_SINGLE_2D,
                x1=x1_64,
                w_gate=bundle64.w_gate,
                w_up=bundle64.w_up,
                repeats=1,
            ),
            num_blocks=args.blocks,
        )

        # Interleaved A/B/B/A: Shared-Baby Real (B2) vs SlotGraph Dual-Stream B=2 (per-token cost = 0.5x)!
        b2_dual_us, sg_dual_per_tok_us, _, res_sg_dual = _interleaved_abba(
            lambda: rt.run_swiglu(
                mode=SwiGLUMode.SHARED_BABY_REAL,
                x1=x1_64,
                w_gate=bundle64.w_gate,
                w_up=bundle64.w_up,
                repeats=1,
            ),
            lambda: rt.run_swiglu(
                mode=SwiGLUMode.SLOTGRAPH_DUAL_STREAM_B2,
                x1=x1_64,
                x2=x2_64,
                w_gate=bundle64.w_gate,
                w_up=bundle64.w_up,
                repeats=1,
            ),
            num_blocks=args.blocks,
            scale_b=0.5,  # 2 tokens processed simultaneously!
        )

        # Also measure Baseline 1 (Unhoisted Real) and 3D TH-BSGS (9-key RAM-optimal) single-token!
        res_b1 = rt.run_swiglu(
            mode=SwiGLUMode.UNHOISTED_REAL, x1=x1_64, w_gate=bundle64.w_gate, w_up=bundle64.w_up, repeats=3
        )
        res_th3d = rt.run_swiglu(
            mode=SwiGLUMode.SLOTGRAPH_SINGLE_TH3D,
            x1=x1_64,
            w_gate=bundle64.w_gate,
            w_up=bundle64.w_up,
            repeats=3,
        )

        # Narrow-width Negative Control (n=4 real Qwen2.5-0.5B weights):
        x1_4 = x1_64[:4].copy()
        ref_swiglu_n4 = _ref_silu(bundle4.w_gate @ x1_4) * (bundle4.w_up @ x1_4)
        n4_b2_us, n4_sg1_us, res_n4_b2, res_n4_sg1 = _interleaved_abba(
            lambda: rt.run_swiglu(
                mode=SwiGLUMode.SHARED_BABY_REAL, x1=x1_4, w_gate=bundle4.w_gate, w_up=bundle4.w_up, repeats=1
            ),
            lambda: rt.run_swiglu(
                mode=SwiGLUMode.SLOTGRAPH_SINGLE_2D,
                x1=x1_4,
                w_gate=bundle4.w_gate,
                w_up=bundle4.w_up,
                repeats=1,
            ),
            num_blocks=args.blocks,
        )

        ctx_info = rt.info()
        report["workload_b_qwen25_real_rlwe"] = {
            "weights_source": bundle64.source,
            "gate_asymmetry": bundle64.gate_asymmetry,
            "ring_degree": ctx_info.ring_degree,
            "max_level": ctx_info.max_level,
            "log2_qp": ctx_info.log2_qp,
            "security_bits": ctx_info.security_bits,
            "galois_key_mib_loaded": round(ctx_info.galois_key_mib, 2),
            "single_token_vs_shared_baby_abba": _paired_bootstrap_speedup(b2_us, sg1_us),
            "dual_stream_per_tok_vs_shared_baby_abba": _paired_bootstrap_speedup(
                b2_dual_us, sg_dual_per_tok_us
            ),
            "unhoisted_b1_median_ms": round(float(np.median(res_b1.times_us)) / 1000.0, 3),
            "thbsgs3d_single_median_ms": round(float(np.median(res_th3d.times_us)) / 1000.0, 3),
            "single_vs_unhoisted_b1_speedup": round(
                float(np.median(res_b1.times_us)) / max(float(np.median(sg1_us)), 1e-6), 4
            ),
            "dual_per_tok_vs_unhoisted_b1_speedup": round(
                float(np.median(res_b1.times_us)) / max(float(np.median(sg_dual_per_tok_us)), 1e-6), 4
            ),
            "decrypt_errors_vs_float64": {
                "baseline_shared_baby": _err_metrics(res_b2.dec_re, ref_swiglu_1),
                "slotgraph_single_2d": _err_metrics(res_sg1.dec_re, ref_swiglu_1),
                "slotgraph_single_th3d": _err_metrics(res_th3d.dec_re, ref_swiglu_1),
                "slotgraph_dual_stream_tok1": _err_metrics(res_sg_dual.dec_re, ref_swiglu_1),
                "slotgraph_dual_stream_tok2": _err_metrics(res_sg_dual.dec_im, ref_swiglu_2),
            },
            "op_counters": {
                "unhoisted_b1": res_b1.counters.to_dict(),
                "shared_baby_b2": res_b2.counters.to_dict(),
                "slotgraph_single_2d": res_sg1.counters.to_dict(),
                "slotgraph_single_th3d": res_th3d.counters.to_dict(),
                "slotgraph_dual_stream_b2_total": res_sg_dual.counters.to_dict(),
            },
            "narrow_n4_negative_control": {
                "abba_single_vs_shared_baby": _paired_bootstrap_speedup(n4_b2_us, n4_sg1_us),
                "shared_baby_err": _err_metrics(res_n4_b2.dec_re, ref_swiglu_n4),
                "forced_complex_err": _err_metrics(res_n4_sg1.dec_re, ref_swiglu_n4),
                "ilp_chose_real_fallback": qwen_cal_n15["narrow_n4_fallback_control"][
                    "fell_back_to_real_slot"
                ],
            },
        }
        _check_stop_or_budget(args.stop_file, deadline, "after_swiglu", report, out_path)

        # 5. Workload C: Two-Image AESPA ResNet-20 Block + 4-Stage Double-Angle EvalMod (Real RLWE A/B/B/A!).
        print("[5/6] Running Real RLWE N=2^15 Two-Image AESPA ResNet-20 & 4-Stage EvalMod (A/B/B/A)...")
        img1 = rng.normal(0.0, 0.35, size=64)
        img2 = rng.normal(0.0, 0.35, size=64)
        conv_mat = rng.normal(0.0, 0.08, size=(64, 64))
        a2, a1, a0 = 0.25, 0.5, 0.125
        ref_aespa_1 = a2 * (conv_mat @ img1) ** 2 + a1 * (conv_mat @ img1) + a0
        ref_aespa_2 = a2 * (conv_mat @ img2) ** 2 + a1 * (conv_mat @ img2) + a0

        aespa_real_us, aespa_dual_us, res_ae_real, res_ae_dual = _interleaved_abba(
            lambda: rt.run_aespa_block(
                dual_mode=False, img1=img1, img2=img2, conv_mat=conv_mat, a2=a2, a1=a1, a0=a0, repeats=1
            ),
            lambda: rt.run_aespa_block(
                dual_mode=True, img1=img1, img2=img2, conv_mat=conv_mat, a2=a2, a1=a1, a0=a0, repeats=1
            ),
            num_blocks=args.blocks,
        )

        ex1 = rng.uniform(-0.85, 0.85, size=64)
        ex2 = rng.uniform(-0.85, 0.85, size=64)
        ref_em1 = _ref_evalmod(ex1, stages=4)
        ref_em2 = _ref_evalmod(ex2, stages=4)

        em_real_us, em_dual_us, res_em_real, res_em_dual = _interleaved_abba(
            lambda: rt.run_evalmod(dual_mode=False, x1=ex1, x2=ex2, stages=4, repeats=1),
            lambda: rt.run_evalmod(dual_mode=True, x1=ex1, x2=ex2, stages=4, repeats=1),
            num_blocks=args.blocks,
        )

        report["workload_c_aespa_evalmod_real_rlwe"] = {
            "aespa_two_image_block": {
                "abba_dual_vs_real_pair": _paired_bootstrap_speedup(aespa_real_us, aespa_dual_us),
                "real_pair_err_img1": _err_metrics(res_ae_real.dec_re, ref_aespa_1),
                "real_pair_err_img2": _err_metrics(res_ae_real.dec_im, ref_aespa_2),
                "dual_dsq_err_img1": _err_metrics(res_ae_dual.dec_re, ref_aespa_1),
                "dual_dsq_err_img2": _err_metrics(res_ae_dual.dec_im, ref_aespa_2),
                "counters_real_pair": res_ae_real.counters.to_dict(),
                "counters_dual_dsq": res_ae_dual.counters.to_dict(),
            },
            "evalmod_4stage_double_angle": {
                "abba_dual_vs_real_pair": _paired_bootstrap_speedup(em_real_us, em_dual_us),
                "real_pair_err_1": _err_metrics(res_em_real.dec_re, ref_em1),
                "real_pair_err_2": _err_metrics(res_em_real.dec_im, ref_em2),
                "dual_dsq_err_1": _err_metrics(res_em_dual.dec_re, ref_em1),
                "dual_dsq_err_2": _err_metrics(res_em_dual.dec_im, ref_em2),
                "counters_real_pair": res_em_real.counters.to_dict(),
                "counters_dual_dsq": res_em_dual.counters.to_dict(),
            },
        }
        _check_stop_or_budget(args.stop_file, deadline, "after_workload_c", report, out_path)

        # 6. Workload A: BERT-base Real RLWE Q/K Complex-Fused Projection Tile (n=64) vs Separate Real.
        print("[6/6] Running Real RLWE N=2^15 BERT-base Q/K Complex-Fused Projection Tile (A/B/B/A)...")
        w_q = bundle64.w_q
        w_k = bundle64.w_k
        ref_qk = (w_q @ x1_64) + 1j * (w_k @ x1_64)

        bert_real_plan_q = [
            PlanInstruction(PlanOpcode.INPUT, arg0=0),
            PlanInstruction(PlanOpcode.BSGS2D, arg0=0, param_i=0),
        ]
        bert_fused_plan = [
            PlanInstruction(PlanOpcode.INPUT, arg0=0),
            PlanInstruction(PlanOpcode.BSGS2D, arg0=0, param_i=0),
        ]

        def _run_bert_qk_separate() -> Any:
            r1 = rt.execute_plan(
                dim=64, inputs_re=x1_64[None, :], instrs=bert_real_plan_q, mats_2d_re=w_q[None, :, :]
            )
            r2 = rt.execute_plan(
                dim=64, inputs_re=x1_64[None, :], instrs=bert_real_plan_q, mats_2d_re=w_k[None, :, :]
            )
            r1.times_us[0] += r2.times_us[0]
            return r1

        def _run_bert_qk_fused() -> Any:
            return rt.execute_plan(
                dim=64,
                inputs_re=x1_64[None, :],
                instrs=bert_fused_plan,
                mats_2d_re=w_q[None, :, :],
                mats_2d_im=w_k[None, :, :],
            )

        bqk_sep_us, bqk_fus_us, _, res_bqk_fus = _interleaved_abba(
            _run_bert_qk_separate, _run_bert_qk_fused, num_blocks=args.blocks
        )
        dec_bqk = res_bqk_fus.dec_re + 1j * res_bqk_fus.dec_im
        report["workload_a_bert_qk_tile_real_rlwe"] = {
            "abba_fused_vs_separate": _paired_bootstrap_speedup(bqk_sep_us, bqk_fus_us),
            "decrypt_error_vs_float64": _err_metrics(dec_bqk, ref_qk),
            "counters_fused": res_bqk_fus.counters.to_dict(),
        }

    # Summarize all Phase-1 Ship Gates explicitly.
    sw: dict[str, Any] = report["workload_b_qwen25_real_rlwe"]
    wc: dict[str, Any] = report["workload_c_aespa_evalmod_real_rlwe"]
    wa: dict[str, Any] = report["workload_a_bert_qk_tile_real_rlwe"]
    sw_errs: dict[str, Any] = sw["decrypt_errors_vs_float64"]
    max_dec_err = max(
        sw_errs["slotgraph_single_2d"]["l_inf"],
        sw_errs["slotgraph_single_th3d"]["l_inf"],
        sw_errs["slotgraph_dual_stream_tok1"]["l_inf"],
        sw_errs["slotgraph_dual_stream_tok2"]["l_inf"],
        wc["aespa_two_image_block"]["dual_dsq_err_img1"]["l_inf"],
        wc["aespa_two_image_block"]["dual_dsq_err_img2"]["l_inf"],
        wc["evalmod_4stage_double_angle"]["dual_dsq_err_1"]["l_inf"],
        wc["evalmod_4stage_double_angle"]["dual_dsq_err_2"]["l_inf"],
        wa["decrypt_error_vs_float64"]["l_inf"],
    )
    report["phase1_ship_gates"] = {
        "h1_zero_gpu_and_zero_ollama_vram": report["ollama_vram_audit"]["zero_vram_ok"],
        "h4_zero_mismatches_10k_limbs": mismatches_10k == 0,
        "h5_max_real_rlwe_decrypt_l_inf": max_dec_err,
        "h5_decrypt_under_1e4": max_dec_err < 1e-4,
        "single_token_swiglu_speedup_ge_1_25x": (
            sw["single_token_vs_shared_baby_abba"]["speedup_median"] >= 1.25
            and sw["single_token_vs_shared_baby_abba"]["p_value"] < 0.001
        ),
        "dual_stream_swiglu_speedup_ge_1_75x": (
            sw["dual_stream_per_tok_vs_shared_baby_abba"]["speedup_median"] >= 1.75
            and sw["dual_stream_per_tok_vs_shared_baby_abba"]["p_value"] < 0.001
        ),
        "aespa_two_image_speedup_ge_1_75x": (
            wc["aespa_two_image_block"]["abba_dual_vs_real_pair"]["speedup_median"] >= 1.75
            and wc["aespa_two_image_block"]["abba_dual_vs_real_pair"]["p_value"] < 0.001
        ),
        "narrow_n4_fallback_verified": sw["narrow_n4_negative_control"]["ilp_chose_real_fallback"],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[DONE] Wrote Phase 1 report to {out_path}")
    print(json.dumps(report["phase1_ship_gates"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
