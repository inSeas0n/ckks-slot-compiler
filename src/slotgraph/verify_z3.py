"""Deterministic Z3 (QF_LIA) & SymPy/NumPy algebraic verification suite.

Reproduces and hardens every Phase 0 formal & numerical check in Spec §2.2:
  1. Z3 QF_LIA multiplicative-level schedule feasibility (with anti-vacuity sat check!):
     - Valid L=12 depth-7 schedule: underflow check is UNSAT (proved safe)
     - Missing-bootstrap L=5 depth-7 negative control: SAT with concrete underflow witness (l0=5 -> l7=-2)
     - Bootstrapped L=5 depth-7 schedule: underflow check is UNSAT (proved safe)
  2. Z3 QF_LIA post-extraction verifier on any `ExtractionResult` (acyclicity + non-underflow)
  3. SymPy symbolic cyclotomic ring Z[X]/(X^16 + 1) & Z[M]/(M^4 + 1) proofs + negative controls
  4. Canonical complex-slot float64 numerical probes:
     - DSq vs naive z^2 lane coupling error
     - CrossProd Form A == Form B == 4*x*y
     - Shifted non-even degree-6 dual-lane polynomial + c*(1-i) conjugate propagation vs naive c*(1+i) bug
    - Non-symmetric (A != A^T) 2D BSGS (8x8) & 3D TH-BSGS (4x4x4) complex fusion vs complex-input bug
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp
import z3

from slotgraph.ilp_extractor import ExtractionConfig, ExtractionResult
from slotgraph.ir import NON_CIPHERTEXT_OPS, SaturatedEGraph


@dataclass(frozen=True)
class Z3LevelCheckResult:
    """Result of Z3 QF_LIA multiplicative-level feasibility & negative-control checks."""

    hypotheses_sat: bool
    valid_l12_underflow_unsat: bool
    neg_l5_missing_boot_sat: bool
    neg_l5_witness: dict[str, int]
    boot_l5_recovery_unsat: bool

    @property
    def all_passed(self) -> bool:
        return (
            self.hypotheses_sat
            and self.valid_l12_underflow_unsat
            and self.neg_l5_missing_boot_sat
            and self.boot_l5_recovery_unsat
        )


@dataclass(frozen=True)
class AlgebraicAuditResult:
    """Complete SymPy + canonical-slot numerical grounding & negative-control audit."""

    galois_comm_ok: bool
    rot_mulm_phase_ok: bool
    rot_mulm_neg_fails_odd: bool
    conj_mulm_phase_ok: bool
    conj_mulm_neg_fails: bool
    dsq_symbolic_ok: bool
    dsq_slot_max_err: float
    naive_sq_err: float
    crossprod_symbolic_ok: bool
    crossprod_slot_max_err: float
    dual_const_poly_err: float
    naive_dual_const_err: float
    bsgs2d_nonsym_max_asym: float
    bsgs2d_fusion_err: float
    thbsgs3d_fusion_err: float
    complex_input_fusion_neg_err: float

    @property
    def all_passed(self) -> bool:
        return (
            self.galois_comm_ok
            and self.rot_mulm_phase_ok
            and self.rot_mulm_neg_fails_odd
            and self.conj_mulm_phase_ok
            and self.conj_mulm_neg_fails
            and self.dsq_symbolic_ok
            and self.dsq_slot_max_err < 1e-12
            and self.naive_sq_err > 1.0
            and self.crossprod_symbolic_ok
            and self.crossprod_slot_max_err < 1e-12
            and self.dual_const_poly_err < 1e-12
            and self.naive_dual_const_err > 0.1
            and self.bsgs2d_nonsym_max_asym > 1.0
            and self.bsgs2d_fusion_err < 1e-12
            and self.thbsgs3d_fusion_err < 1e-12
            and self.complex_input_fusion_neg_err > 1.0
        )


def verify_z3_level_schedule_suite() -> Z3LevelCheckResult:
    """Run Z3 QF_LIA level-schedule proofs + L=5 missing-bootstrap negative control."""
    ctx = z3.Context()

    # 1. Valid L=12 depth-7 chain (exact consumption l_{i+1} = l_i - 1, l_0 = 12).
    ls12 = [z3.Int(f"l_{i}", ctx) for i in range(8)]
    hyps12 = z3.And(
        ls12[0] == 12,
        *[ls12[i + 1] == ls12[i] - 1 for i in range(7)],
    )
    # Anti-vacuity gate: hypotheses MUST be satisfiable!
    s_vac = z3.Solver(ctx=ctx)
    s_vac.set("timeout", 5_000)
    s_vac.add(hyps12)
    hyp_sat = s_vac.check() == z3.sat

    # Negated claim: can any level underflow (< 0)? Must be UNSAT!
    s_valid = z3.Solver(ctx=ctx)
    s_valid.set("timeout", 5_000)
    s_valid.add(hyps12, z3.Or(*[lv < 0 for lv in ls12]))
    valid_unsat = s_valid.check() == z3.unsat

    # 2. Negative control: L=5 depth-7 chain WITHOUT bootstrap -> underflow MUST be SAT!
    ls5 = [z3.Int(f"m_{i}", ctx) for i in range(8)]
    hyps5 = z3.And(
        ls5[0] == 5,
        *[ls5[i + 1] == ls5[i] - 1 for i in range(7)],
    )
    s_neg = z3.Solver(ctx=ctx)
    s_neg.set("timeout", 5_000)
    s_neg.add(hyps5, z3.Or(*[lv < 0 for lv in ls5]))
    neg_res = s_neg.check()
    neg_sat = neg_res == z3.sat
    witness: dict[str, int] = {}
    if neg_sat:
        model = s_neg.model()
        for i, lv in enumerate(ls5):
            val = model.evaluate(lv, model_completion=True)
            witness[f"l{i}"] = int(str(val))

    # 3. Bootstrapped L=5 depth-7 chain (1 bootstrap before step 4 refreshes to L_boot = 10):
    lb5 = [z3.Int(f"b_{i}", ctx) for i in range(8)]
    hyps_boot = z3.And(
        lb5[0] == 5,
        lb5[1] == lb5[0] - 1,
        lb5[2] == lb5[1] - 1,
        lb5[3] == lb5[2] - 1,
        lb5[4] == lb5[3] - 1,  # level = 1 >= min_boot_level
        lb5[4] >= 1,
        lb5[5] == 10 - 1,  # refreshed to L_boot = 10 then consumes 1
        lb5[6] == lb5[5] - 1,
        lb5[7] == lb5[6] - 1,
    )
    s_boot = z3.Solver(ctx=ctx)
    s_boot.set("timeout", 5_000)
    s_boot.add(hyps_boot, z3.Or(*[lv < 0 for lv in lb5]))
    boot_unsat = s_boot.check() == z3.unsat

    return Z3LevelCheckResult(
        hypotheses_sat=hyp_sat,
        valid_l12_underflow_unsat=valid_unsat,
        neg_l5_missing_boot_sat=neg_sat,
        neg_l5_witness=witness,
        boot_l5_recovery_unsat=boot_unsat,
    )


def verify_extraction_in_z3(
    egraph: SaturatedEGraph,
    res: ExtractionResult,
    config: ExtractionConfig,
) -> dict[str, Any]:
    """Independently certify an extracted ILP/CP-SAT schedule in Z3 QF_LIA.

    Proves:
      1. Assigned levels & topological ranks satisfy all schedule invariants (`sat` anti-vacuity),
      2. No level underflow (`l_c < 0` or `l_c > L_max`) or topological cycle edge is reachable (`unsat`).
    """
    ctx = z3.Context()
    p = config.ckks_params
    sel = res.selected_nodes
    boot_set = set(res.bootstraps)

    l_vars = {cid: z3.Int(f"l_{cid}", ctx) for cid in sel}
    t_vars = {cid: z3.Int(f"t_{cid}", ctx) for cid in sel}

    constraints: list[Any] = []
    violation_disjuncts: list[Any] = []

    for cid, en in sel.items():
        constraints.append(l_vars[cid] == res.levels[cid])
        constraints.append(t_vars[cid] == res.topo_order[cid])
        violation_disjuncts.append(l_vars[cid] < 0)
        violation_disjuncts.append(l_vars[cid] > p.max_level)

        for ch_cid in en.children:
            violation_disjuncts.append(t_vars[ch_cid] >= t_vars[cid])
            ch_node = sel[ch_cid]
            if ch_node.op not in NON_CIPHERTEXT_OPS and en.op not in NON_CIPHERTEXT_OPS:
                if cid in boot_set:
                    violation_disjuncts.append(l_vars[ch_cid] < p.min_boot_level)
                    violation_disjuncts.append(l_vars[cid] + en.depth_cost > p.boot_refresh_level)
                else:
                    violation_disjuncts.append(l_vars[cid] + en.depth_cost > l_vars[ch_cid])

    s_hyps = z3.Solver(ctx=ctx)
    s_hyps.set("timeout", 5_000)
    s_hyps.add(constraints)
    hyps_sat = s_hyps.check() == z3.sat

    s_check = z3.Solver(ctx=ctx)
    s_check.set("timeout", 5_000)
    s_check.add(constraints)
    s_check.add(z3.Or(*violation_disjuncts) if violation_disjuncts else z3.BoolVal(False, ctx))
    res_check = s_check.check()

    if res_check == z3.unknown:
        raise RuntimeError("Z3 returned unknown (fail-closed)")

    return {
        "hypotheses_sat": hyps_sat,
        "violations_unsat": res_check == z3.unsat,
        "num_nodes": len(sel),
        "num_bootstraps": len(boot_set),
        "passed": hyps_sat and (res_check == z3.unsat),
    }


def _reduce_cyclotomic(poly_expr: sp.Expr, x_sym: sp.Symbol, n: int) -> sp.Poly:
    """Exact reduction of polynomial in Z[c0..c7][X]/(X^N + 1)."""
    p = sp.Poly(sp.expand(poly_expr), x_sym)
    mod = sp.Poly(x_sym**n + 1, x_sym)
    _, rem = sp.div(p, mod)
    return rem


def verify_sympy_and_slot_grounding(seed: int = 20261215) -> AlgebraicAuditResult:
    """Run exact SymPy cyclotomic/ZM4 proofs + canonical-slot float64 numerical grounding."""
    # 1. Cyclotomic ring Z[X]/(X^16 + 1) exact symbolic verification
    n = 16
    x_sym = sp.Symbol("X")
    coeffs = sp.symbols("c0:8")
    p_expr = sum(coeffs[j] * x_sym**j for j in range(8))
    m_mono = x_sym ** (n // 4)  # M = X^4
    m3_mono = x_sym ** (3 * n // 4)  # M^3 = X^12

    def galois_sub(expr: sp.Expr, g: int) -> sp.Poly:
        return _reduce_cyclotomic(expr.subs(x_sym, x_sym**g), x_sym, n)

    galois_comm_ok = True
    rot_mulm_ok = True
    rot_mulm_neg_fails_odd = True
    for k in range(1, 8):
        g = pow(5, k, 2 * n)
        g_conj = 2 * n - 1
        # Rot_k(Conj(P)) == Conj(Rot_k(P))
        lhs_c = galois_sub(galois_sub(p_expr, g_conj).as_expr(), g)
        rhs_c = galois_sub(galois_sub(p_expr, g).as_expr(), g_conj)
        if lhs_c != rhs_c:
            galois_comm_ok = False

        # Rot_k(M * P) == (-1)^k * M * Rot_k(P)
        sign = -1 if (k % 2 == 1) else 1
        lhs_m = galois_sub(m_mono * p_expr, g)
        rhs_m = _reduce_cyclotomic(sign * m_mono * galois_sub(p_expr, g).as_expr(), x_sym, n)
        if lhs_m != rhs_m:
            rot_mulm_ok = False
        if k % 2 == 1:
            wrong_rhs = _reduce_cyclotomic(m_mono * galois_sub(p_expr, g).as_expr(), x_sym, n)
            if lhs_m == wrong_rhs:
                rot_mulm_neg_fails_odd = False

    # Conj(M * P) == -M^3 * Conj(P)
    lhs_cm = galois_sub(m_mono * p_expr, 2 * n - 1)
    rhs_cm = _reduce_cyclotomic(-m3_mono * galois_sub(p_expr, 2 * n - 1).as_expr(), x_sym, n)
    wrong_cm = _reduce_cyclotomic(m_mono * galois_sub(p_expr, 2 * n - 1).as_expr(), x_sym, n)
    conj_mulm_ok = lhs_cm == rhs_cm
    conj_mulm_neg_fails = lhs_cm != wrong_cm

    # 2. Exact Z[M]/(M^4 + 1) symbolic DSq & CrossProd Form A == Form B == 4*x*y
    m_sym = sp.Symbol("M")
    xv, yv = sp.symbols("x y", real=True)
    z = xv + m_sym**2 * yv
    z_bar = xv - m_sym**2 * yv

    def mod_m4(expr: sp.Expr) -> sp.Expr:
        _, rem = sp.div(sp.Poly(sp.expand(expr), m_sym), sp.Poly(m_sym**4 + 1, m_sym))
        return sp.expand(rem.as_expr())

    a_term = z + z_bar
    b_term = z - z_bar
    dsq_expr = mod_m4((a_term + m_sym * b_term) * (a_term - m_sym * b_term))
    dsq_target = sp.expand(4 * (xv**2 + m_sym**2 * yv**2))
    dsq_symbolic_ok = dsq_expr == dsq_target

    z2 = mod_m4(z * z)
    z2_bar = mod_m4(z2.subs(m_sym, -(m_sym**3)))
    xp_a = mod_m4(-(m_sym**2) * (z2 - z2_bar))
    xp_b = mod_m4(-(m_sym**2) * (z + z_bar) * (z - z_bar))
    crossprod_symbolic_ok = (xp_a == sp.expand(4 * xv * yv)) and (xp_b == sp.expand(4 * xv * yv))

    # 3. Canonical complex slot embedding float64 numerical verification
    rng = np.random.default_rng(seed)
    n_slots = 64
    x_num = rng.uniform(-2.0, 2.0, size=n_slots)
    y_num = rng.uniform(-2.0, 2.0, size=n_slots)
    z_num = x_num + 1j * y_num
    m_slot = np.exp(1j * np.pi / 4.0)  # M(zeta_j) = exp(i*pi/4), M^2 = i!

    a_num = z_num + np.conj(z_num)
    b_num = z_num - np.conj(z_num)
    dsq_num = ((a_num + m_slot * b_num) * (a_num - m_slot * b_num)) / 4.0
    dsq_ref = x_num**2 + 1j * (y_num**2)
    dsq_slot_max_err = float(np.max(np.abs(dsq_num - dsq_ref)))
    naive_sq_err = float(np.max(np.abs(z_num**2 - dsq_ref)))

    xp_a_num = (-1j * (z_num**2 - np.conj(z_num**2))) / 4.0
    xp_b_num = (-1j * (z_num + np.conj(z_num)) * (z_num - np.conj(z_num))) / 4.0
    crossprod_slot_max_err = float(
        max(np.max(np.abs(xp_a_num - x_num * y_num)), np.max(np.abs(xp_b_num - x_num * y_num)))
    )

    # 4. Shifted non-even degree-6 dual-lane polynomial + c*(1-i) conjugate propagation
    c_shift = 0.2815
    z_shifted = z_num + c_shift * (1.0 + 1.0j)
    z_shifted_conj_exact = np.conj(z_num) + c_shift * (1.0 - 1.0j)
    z_shifted_conj_buggy = np.conj(z_num) + c_shift * (1.0 + 1.0j)

    def dsq_with_conj(val: np.ndarray, val_conj: np.ndarray) -> np.ndarray:
        aa = val + val_conj
        bb = val - val_conj
        return ((aa + m_slot * bb) * (aa - m_slot * bb)) / 4.0

    # Evaluate shifted non-even polynomial p(t) = c0 + c1*t + c2*t^2 + c3*t^3 + c4*t^4 + c5*t^5 + c6*t^6
    # using exact dual-lane product D_x and DSq with propagated conjugate!
    poly_c = np.array([0.15, -0.42, 0.31, 0.27, -0.18, 0.09, -0.04])

    def dual_mul(u: np.ndarray, u_bar: np.ndarray, v: np.ndarray, v_bar: np.ndarray) -> np.ndarray:
        return ((u + u_bar) * (v + v_bar) - 1j * (u - u_bar) * (v - v_bar)) / 4.0

    def eval_deg6_dual(val: np.ndarray, val_bar: np.ndarray) -> np.ndarray:
        v2 = dsq_with_conj(val, val_bar)
        v2_bar = np.conj(v2)
        v3 = dual_mul(v2, v2_bar, val, val_bar)
        v4 = dsq_with_conj(v2, v2_bar)
        v4_bar = np.conj(v4)
        v5 = dual_mul(v4, v4_bar, val, val_bar)
        v6 = dual_mul(v4, v4_bar, v2, v2_bar)
        return (
            poly_c[0] * (1.0 + 1.0j)
            + poly_c[1] * val
            + poly_c[2] * v2
            + poly_c[3] * v3
            + poly_c[4] * v4
            + poly_c[5] * v5
            + poly_c[6] * v6
        )

    def eval_deg6_real(t: np.ndarray) -> np.ndarray:
        res_t = np.zeros_like(t)
        for pwr, coeff in enumerate(poly_c):
            res_t = res_t + coeff * (t**pwr)
        return res_t

    ref_poly = eval_deg6_real(x_num + c_shift) + 1j * eval_deg6_real(y_num + c_shift)
    dual_const_poly_err = float(np.max(np.abs(eval_deg6_dual(z_shifted, z_shifted_conj_exact) - ref_poly)))
    naive_dual_const_err = float(np.max(np.abs(z_shifted_conj_buggy - np.conj(z_shifted))))

    # 5. Non-symmetric (A != A^T) 2D BSGS (8x8) & 3D Triple-Hoisted BSGS (4x4x4) complex fusion
    dim = 64
    w1 = rng.uniform(-1.0, 1.0, size=(dim, dim))
    w2 = rng.uniform(-1.0, 1.0, size=(dim, dim))
    max_asym = float(np.max(np.abs(w1 - w1.T)))
    a_c = w1 + 1j * w2
    x_vec = rng.uniform(-1.0, 1.0, size=dim)
    y_vec = rng.uniform(-1.0, 1.0, size=dim)
    ref_fused = (w1 @ x_vec) + 1j * (w2 @ x_vec)

    def diag_of(mat: np.ndarray, d: int) -> np.ndarray:
        idx = np.arange(dim)
        return mat[idx, (idx + d) % dim]

    def rot_l(vec: np.ndarray, k: int) -> np.ndarray:
        return np.roll(vec, -k)

    # 2D BSGS (8 x 8)
    n1, n2 = 8, 8
    babies_2d = [rot_l(x_vec.astype(np.complex128), i) for i in range(n1)]
    out_2d = np.zeros(dim, dtype=np.complex128)
    for j in range(n2):
        acc = np.zeros(dim, dtype=np.complex128)
        for i in range(n1):
            d_hat = rot_l(diag_of(a_c, n1 * j + i), -(n1 * j))
            acc += d_hat * babies_2d[i]
        out_2d += rot_l(acc, n1 * j)
    bsgs2d_err = float(np.max(np.abs(out_2d - ref_fused)))

    # 3D Triple-Hoisted BSGS (4 x 4 x 4, arXiv:2605.17222 Alg. 2)
    m1, m2, m3 = 4, 4, 4
    b1 = [rot_l(x_vec.astype(np.complex128), i) for i in range(m1)]
    b2 = [[rot_l(b1[i], m1 * j) for i in range(m1)] for j in range(m2)]
    out_3d = np.zeros(dim, dtype=np.complex128)
    for k in range(m3):
        acc = np.zeros(dim, dtype=np.complex128)
        for j in range(m2):
            for i in range(m1):
                d_idx = m1 * m2 * k + m1 * j + i
                d_hat = rot_l(diag_of(a_c, d_idx), -(m1 * m2 * k))
                acc += d_hat * b2[j][i]
        out_3d += rot_l(acc, m1 * m2 * k)
    thbsgs3d_err = float(np.max(np.abs(out_3d - ref_fused)))

    # Negative control: complex fusion on COMPLEX_DUAL input z = x + i*y
    z_in = x_vec + 1j * y_vec
    bad_out = a_c @ z_in
    complex_in_err = float(np.max(np.abs(bad_out - ref_fused)))

    return AlgebraicAuditResult(
        galois_comm_ok=galois_comm_ok,
        rot_mulm_phase_ok=rot_mulm_ok,
        rot_mulm_neg_fails_odd=rot_mulm_neg_fails_odd,
        conj_mulm_phase_ok=conj_mulm_ok,
        conj_mulm_neg_fails=conj_mulm_neg_fails,
        dsq_symbolic_ok=dsq_symbolic_ok,
        dsq_slot_max_err=dsq_slot_max_err,
        naive_sq_err=naive_sq_err,
        crossprod_symbolic_ok=crossprod_symbolic_ok,
        crossprod_slot_max_err=crossprod_slot_max_err,
        dual_const_poly_err=dual_const_poly_err,
        naive_dual_const_err=naive_dual_const_err,
        bsgs2d_nonsym_max_asym=max_asym,
        bsgs2d_fusion_err=bsgs2d_err,
        thbsgs3d_fusion_err=thbsgs3d_err,
        complex_input_fusion_neg_err=complex_in_err,
    )
