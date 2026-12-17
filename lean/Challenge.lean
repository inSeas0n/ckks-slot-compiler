import SlotGraph

/-!
# The Theorems of SlotGraph, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how every predicate and operator used by the main
  theorems unfolds into primitive Lean `Init` types (`Nat`, `Int`, `Bool`, `List`, `Prop`).
- Each theorem `example` restates all 28 curated headline theorems across all four core paper
  theorem families (`T1`–`T4`) with their full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext, Quot.sound}` (`10` zero-axiom, `14` `[propext]`-only,
  `4` `[propext, Quot.sound]`; `0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`,
  `0` `Lean.trustCompiler`, `0` custom axioms).
-/

namespace SlotGraph.Challenge

/-! ## Section 1: Theorem Family T1 — Cyclotomic Ring Galois-Phase & Dual-Lane Algebra -/

section T1
open SlotGraph.CyclotomicPhase

/-! ### T1 Definitions (Definitional Unfolding Checks) -/

example (q : Nat) : signedBit q = if q % 2 == 0 then 1 else -1 := rfl

example (N : Nat) (c : Int) (e idx : Nat) :
    monoCoeff N c e idx = if e % N == idx then c * signedBit (e / N) else 0 := rfl

example (N idx : Nat) : polyCoeff N [] idx = 0 := rfl
example (N : Nat) (c : Int) (e : Nat) (rest : Poly) (idx : Nat) :
    polyCoeff N ((c, e) :: rest) idx = monoCoeff N c e idx + polyCoeff N rest idx := rfl

example (N : Nat) (p q : Poly) :
    PolyEq N p q = (∀ idx : Nat, polyCoeff N p idx = polyCoeff N q idx) := rfl

example (g : Nat) : galois g [] = [] := rfl
example (g : Nat) (c : Int) (e : Nat) (rest : Poly) :
    galois g ((c, e) :: rest) = (c, g * e) :: galois g rest := rfl

example (k : Nat) (p : Poly) : rot k p = galois (5 ^ k) p := rfl
example (N : Nat) (p : Poly) : conjPoly N p = galois (2 * N - 1) p := rfl

example (s : Nat) : mulShift s [] = [] := rfl
example (s : Nat) (c : Int) (e : Nat) (rest : Poly) :
    mulShift s ((c, e) :: rest) = (c, s + e) :: mulShift s rest := rfl

example (Q : Nat) (p : Poly) : mulM Q p = mulShift Q p := rfl
example (Q : Nat) (p : Poly) : mulM3 Q p = mulShift (3 * Q) p := rfl
example (Q : Nat) (p : Poly) : mulM4 Q p = mulShift (4 * Q) p := rfl

example (s : Int) : scalePoly s [] = [] := rfl
example (s c : Int) (e : Nat) (rest : Poly) :
    scalePoly s ((c, e) :: rest) = (s * c, e) :: scalePoly s rest := rfl
example (p : Poly) : negPoly p = scalePoly (-1) p := rfl

example : ZM4.M = ⟨0, 1, 0, 0⟩ ∧ ZM4.M2 = ⟨0, 0, 1, 0⟩ ∧ ZM4.M3 = ⟨0, 0, 0, 1⟩ :=
  ⟨rfl, rfl, rfl⟩

example (x y : Int) : ZM4.pack x y = ⟨x, 0, y, 0⟩ := rfl
example (c : Int) : ZM4.dualConst c = ⟨c, 0, c, 0⟩ ∧ ZM4.dualConstConj c = ⟨c, 0, -c, 0⟩ :=
  ⟨rfl, rfl⟩

example (a : ZM4) : ZM4.conj a = ⟨a.c0, -a.c3, -a.c2, -a.c1⟩ := rfl

example (a b : ZM4) :
    ZM4.mul a b =
      ⟨a.c0 * b.c0 - a.c1 * b.c3 - a.c2 * b.c2 - a.c3 * b.c1,
       a.c0 * b.c1 + a.c1 * b.c0 - a.c2 * b.c3 - a.c3 * b.c2,
       a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0 - a.c3 * b.c3,
       a.c0 * b.c3 + a.c1 * b.c2 + a.c2 * b.c1 + a.c3 * b.c0⟩ := rfl

example (z : ZM4) :
    ZM4.dsq z =
      ((z + ZM4.conj z) + ZM4.M * (z - ZM4.conj z)) *
      ((z + ZM4.conj z) - ZM4.M * (z - ZM4.conj z)) := rfl

example (z : ZM4) :
    ZM4.crossProdA z = (-ZM4.M2) * (z * z - ZM4.conj (z * z)) := rfl

example (z : ZM4) :
    ZM4.crossProdB z = (-ZM4.M2) * ((z + ZM4.conj z) * (z - ZM4.conj z)) := rfl

/-! ### T1 Headline Theorems -/

example (N k : Nat) (p : Poly) :
    PolyEq N (rot k (conjPoly N p)) (conjPoly N (rot k p)) :=
  galois_comm N k p

example {Q : Nat} (hQ : 0 < Q) (k : Nat) (p : Poly) :
    PolyEq (4 * Q) (rot k (mulM Q p)) (scalePoly (signedBit k) (mulM Q (rot k p))) :=
  rot_mulM_phase_law hQ k p

example {Q : Nat} (hQ : 0 < Q) (p : Poly) :
    PolyEq (4 * Q) (conjPoly (4 * Q) (mulM Q p)) (negPoly (mulM3 Q (conjPoly (4 * Q) p))) :=
  conj_mulM_phase_law hQ p

example {Q : Nat} (hQ : 0 < Q) (p : Poly) :
    PolyEq (4 * Q) (mulM4 Q p) (negPoly p) :=
  mulM4_eq_neg hQ p

example (z : ZM4) (c : Int) :
    ZM4.conj (z + ZM4.dualConst c) = ZM4.conj z + ZM4.dualConstConj c :=
  ZM4.conj_add_dual_const z c

example (x y : Int) :
    ZM4.dsq (ZM4.pack x y) = ZM4.pack (4 * x * x) (4 * y * y) :=
  ZM4.dsq_exact x y

example (x y : Int) :
    ZM4.crossProdA (ZM4.pack x y) = ZM4.pack (4 * x * y) 0 :=
  ZM4.crossProdA_exact x y

example (x y : Int) :
    ZM4.crossProdB (ZM4.pack x y) = ZM4.pack (4 * x * y) 0 :=
  ZM4.crossProdB_exact x y

example (x y : Int) :
    ZM4.crossProdA (ZM4.pack x y) = ZM4.crossProdB (ZM4.pack x y) :=
  ZM4.crossProd_formA_eq_formB x y

end T1

/-! ## Section 2: Theorem Family T2 — Non-Symmetric Complex-Fused 2D & 3D Triple-Hoisted BSGS -/

section T2
open SlotGraph.BSGSFusion

/-! ### T2 Definitions (Definitional Unfolding Checks) -/

example : CInt.zero = ⟨0, 0⟩ ∧ CInt.one = ⟨1, 0⟩ := ⟨rfl, rfl⟩
example (x : Int) : CInt.ofReal x = ⟨x, 0⟩ := rfl
example (x y : Int) : CInt.pack x y = ⟨x, y⟩ := rfl
example (a b : CInt) : CInt.add a b = ⟨a.re + b.re, a.im + b.im⟩ := rfl
example (a b : CInt) :
    CInt.mul a b = ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩ := rfl

example (f : Nat → CInt) (start : Nat) : sumFrom f start 0 = CInt.zero := rfl
example (f : Nat → CInt) (start len : Nat) :
    sumFrom f start (len + 1) = sumFrom f start len + f (start + len) := rfl

example (f : Nat → Int) (start : Nat) : sumIntFrom f start 0 = 0 := rfl
example (f : Nat → Int) (start len : Nat) :
    sumIntFrom f start (len + 1) = sumIntFrom f start len + f (start + len) := rfl

example (n : Nat) (W : Nat → Nat → Int) (x : Nat → Int) (r : Nat) :
    matVecInt n W x r = sumIntFrom (fun c => W r c * x c) 0 n := rfl

example (n : Nat) (A : Nat → Nat → CInt) (z : Nat → CInt) (r : Nat) :
    matVecC n A z r = sumFrom (fun c => A r c * z c) 0 n := rfl

example (W1 W2 : Nat → Nat → Int) (r c : Nat) :
    packMat W1 W2 r c = CInt.pack (W1 r c) (W2 r c) := rfl

example (x : Nat → Int) (c : Nat) : realVec x c = CInt.ofReal (x c) := rfl

example (n k : Nat) (x : Nat → CInt) (r : Nat) :
    rotVec n k x r = x ((r + k) % n) := rfl

example (n : Nat) (A : Nat → Nat → CInt) (d r : Nat) :
    diag n A d r = A r ((r + d) % n) := rfl

example (n : Nat) (A : Nat → Nat → CInt) (n1 j i u : Nat) :
    hatDiag2D n A n1 j i u = diag n A (n1 * j + i) ((u + (n - (n1 * j) % n)) % n) := rfl

example (n1 n2 : Nat) (A : Nat → Nat → CInt) (x : Nat → CInt) (r : Nat) :
    bsgs2d n1 n2 A x r =
      sumFrom
        (fun j =>
          rotVec (n1 * n2) (n1 * j)
            (fun u => sumFrom (fun i => hatDiag2D (n1 * n2) A n1 j i u * rotVec (n1 * n2) i x u) 0 n1)
            r)
        0 n2 := rfl

example (n : Nat) (A : Nat → Nat → CInt) (n1 n2 k j i u : Nat) :
    hatDiag3D n A n1 n2 k j i u =
      diag n A (n1 * n2 * k + n1 * j + i) ((u + (n - (n1 * n2 * k) % n)) % n) := rfl

example (n1 n2 n3 : Nat) (A : Nat → Nat → CInt) (x : Nat → CInt) (r : Nat) :
    thbsgs3d n1 n2 n3 A x r =
      let n := n1 * n2 * n3
      sumFrom
        (fun k =>
          rotVec n (n1 * n2 * k)
            (fun u =>
              sumFrom
                (fun j =>
                  sumFrom
                    (fun i => hatDiag3D n A n1 n2 k j i u * rotVec n (n1 * j) (rotVec n i x) u)
                    0 n1)
                0 n2)
            r)
        0 n3 := rfl

/-! ### T2 Headline Theorems -/

example (n : Nat) (W1 W2 : Nat → Nat → Int) (x : Nat → Int) (r : Nat) :
    matVecC n (packMat W1 W2) (realVec x) r
      = CInt.pack (matVecInt n W1 x r) (matVecInt n W2 x r) :=
  complex_fusion_real_input_exact n W1 W2 x r

example :
    let W1 : Nat → Nat → Int := fun _ _ => 2
    let W2 : Nat → Nat → Int := fun _ _ => 3
    let x : Nat → Int := fun _ => 1
    let y : Nat → Int := fun _ => 1
    let z : Nat → CInt := fun c => CInt.pack (x c) (y c)
    matVecC 1 (packMat W1 W2) z 0 ≠ CInt.pack (matVecInt 1 W1 x 0) (matVecInt 1 W2 x 0) :=
  complex_fusion_fails_on_complex_input_witness

example {n : Nat} (A : Nat → Nat → CInt) (x : Nat → CInt) {r : Nat} (hr : r < n) :
    sumFrom (fun d => diag n A d r * rotVec n d x r) 0 n = matVecC n A x r :=
  diag_method_eq_matvec A x hr

example {n1 n2 : Nat} (A : Nat → Nat → CInt) (x : Nat → CInt) {r : Nat} (hr : r < n1 * n2) :
    bsgs2d n1 n2 A x r = matVecC (n1 * n2) A x r :=
  bsgs2d_eq_matvec A x hr

example {n1 n2 : Nat} (W1 W2 : Nat → Nat → Int) (x : Nat → Int) {r : Nat} (hr : r < n1 * n2) :
    bsgs2d n1 n2 (packMat W1 W2) (realVec x) r
      = CInt.pack (matVecInt (n1 * n2) W1 x r) (matVecInt (n1 * n2) W2 x r) :=
  bsgs2d_complex_fusion_exact W1 W2 x hr

example {n1 n2 n3 : Nat} (A : Nat → Nat → CInt) (x : Nat → CInt)
    {r : Nat} (hr : r < n1 * n2 * n3) :
    thbsgs3d n1 n2 n3 A x r = matVecC (n1 * n2 * n3) A x r :=
  thbsgs3d_eq_matvec A x hr

example {n1 n2 n3 : Nat} (W1 W2 : Nat → Nat → Int) (x : Nat → Int)
    {r : Nat} (hr : r < n1 * n2 * n3) :
    thbsgs3d n1 n2 n3 (packMat W1 W2) (realVec x) r
      = CInt.pack (matVecInt (n1 * n2 * n3) W1 x r) (matVecInt (n1 * n2 * n3) W2 x r) :=
  thbsgs3d_complex_fusion_exact W1 W2 x hr

example : (4 - 1) + (4 - 1) + (4 - 1) < (8 - 1) + (8 - 1) :=
  thbsgs3d_key_savings_n64

end T2

/-! ## Section 3: Theorem Family T3 — Typed Packing, Rewrite Preservation & ILP Schedule Soundness -/

section T3
open SlotGraph.ExtractorSoundness

/-! ### T3 Definitions (Definitional Unfolding Checks) -/

example (z : SlotVal) : SlotVal.IsPacked z = (z.c1 = 0 ∧ z.c3 = 0) := rfl
example (env : Nat → SlotVal) (e : CkksExpr) :
    ProducesPacked env e = SlotVal.IsPacked (eval env e) := rfl

example (env : Nat → SlotVal) (id : Nat) : eval env (.var id) = env id := rfl
example (env : Nat → SlotVal) (a b : CkksExpr) :
    eval env (.add a b) = SlotVal.add (eval env a) (eval env b) := rfl
example (env : Nat → SlotVal) (a : CkksExpr) :
    eval env (.conj a) = SlotVal.conj (eval env a) := rfl
example (env : Nat → SlotVal) (a : CkksExpr) :
    eval env (.phaseM a) = SlotVal.mul SlotVal.M (eval env a) := rfl

example (S : Schedule) :
    TopoValid S = (∀ v u, u ∈ S.deps v → S.topo u < S.topo v) := rfl

example (Lmax Lboot minBootLevel : Nat) (S : Schedule) :
    LevelValid Lmax Lboot minBootLevel S =
      ((∀ v, v < S.numNodes → S.level v ≤ Lmax) ∧
       (∀ v u, v < S.numNodes → u ∈ S.deps v →
         if S.boot v = true then
           minBootLevel ≤ S.level u ∧ S.level v + S.depthCost v ≤ Lboot
         else
           S.level v + S.depthCost v ≤ S.level u)) := rfl

example (S : Schedule) (isAdd : Nat → Bool) :
    ScaleAligned S isAdd =
      (∀ v u1 u2, isAdd v = true → u1 ∈ S.deps v → u2 ∈ S.deps v →
        S.scaleBits u1 = S.scaleBits u2) := rfl

/-! ### T3 Headline Theorems -/

example (pIn pOut : Packing) (h : ValidPackingRule .matVecComplexFusion [pIn] pOut) :
    pIn = .realOnly ∧ pOut = .complexDual :=
  complex_fusion_requires_real_only pIn pOut h

example (pOut : Packing) :
    ¬ ValidPackingRule .matVecComplexFusion [.complexDual] pOut :=
  complex_fusion_rejects_complex_input pOut

example {env : Nat → SlotVal} {e1 e2 : CkksExpr} (h : RewriteEquiv env e1 e2) :
    eval env e1 = eval env e2 :=
  rewrite_equiv_sound h

example {S : Schedule} (ht : TopoValid S) (v : Nat) :
    ¬ Reach S.deps v v :=
  topo_valid_implies_acyclic ht v

example {Lmax Lboot minBoot : Nat} {S : Schedule}
    (hv : LevelValid Lmax Lboot minBoot S) {src dst D : Nat}
    (hc : NoBootChain S src dst D) :
    S.level dst + D ≤ S.level src :=
  no_boot_chain_level_bound hv hc

example {Lmax Lboot minBoot : Nat} {S : Schedule}
    (hv : LevelValid Lmax Lboot minBoot S) {src dst D : Nat}
    (hdeep : S.level src < D) :
    ¬ NoBootChain S src dst D :=
  depth_exceeds_level_requires_bootstrap hv hdeep

example {S : Schedule} {isAdd : Nat → Bool}
    (hsa : ScaleAligned S isAdd) {v u1 u2 : Nat}
    (hadd : isAdd v = true) (h1 : u1 ∈ S.deps v) (h2 : u2 ∈ S.deps v) :
    S.scaleBits u1 = S.scaleBits u2 :=
  scale_aligned_zero_drift hsa hadd h1 h2

end T3

/-! ## Section 4: Theorem Family T4 — Emitted Go DRed-CC v2 Circuit Equivalence Certificates -/

section T4

example
    (α : Type)
    (op_50_2 op_51_2 op_52_2 op_53_2 op_58_2 : α → α → α)
    (t_1 t_2 t_3 : α) :
    let t_6 : α := op_50_2 t_2 t_1
    let t_7 : α := op_50_2 t_3 t_1
    let t_22 : α := op_52_2 t_2 t_3
    let t_8 : α := op_51_2 t_6 t_7
    let t_23 : α := op_53_2 t_22 t_1
    let t_30 : α := op_58_2 t_22 t_1
    (ax_rule_complex_fusion_real_only_d40 : t_8 = t_23) →
    (ax_rule_linear_matvec_complex_to_thbsgs3d_d67 : t_23 = t_30) →
    t_8 = t_30 :=
  SlotGraph.CertVerify.SwiGLUFusion.paired_matvec_eq_thbsgs3d_complex
    α op_50_2 op_51_2 op_52_2 op_53_2 op_58_2 t_1 t_2 t_3

example
    (α : Type)
    (op_26_1 op_42_1 : α → α)
    (op_43_2 op_50_2 op_51_2 : α → α → α)
    (t_1 t_2 t_3 : α) :
    let t_6 : α := op_50_2 t_2 t_1
    let t_7 : α := op_50_2 t_3 t_1
    let t_8 : α := op_51_2 t_6 t_7
    let t_12 : α := op_42_1 t_8
    let t_18 : α := op_26_1 t_8
    let t_21 : α := op_43_2 t_8 t_18
    (ax_rule_crossprod_formA_to_formB_d34 : t_12 = t_21) →
    t_12 = t_21 :=
  SlotGraph.CertVerify.CrossProdHoist.crossprod_formA_eq_formB_cert
    α op_26_1 op_42_1 op_43_2 op_50_2 op_51_2 t_1 t_2 t_3

example
    (α : Type)
    (op_24_2 op_25_2 : α → α → α)
    (op_26_1 : α → α)
    (op_50_2 op_51_2 : α → α → α)
    (t_1 t_2 t_3 t_4 : α) :
    let t_6 : α := op_50_2 t_2 t_1
    let t_7 : α := op_50_2 t_3 t_1
    let t_8 : α := op_51_2 t_6 t_7
    let t_9 : α := op_24_2 t_8 t_4
    let t_18 : α := op_26_1 t_8
    let t_10 : α := op_26_1 t_9
    let t_19 : α := op_25_2 t_18 t_4
    (ax_rule_conj_hoist_dual_const_d22 : t_10 = t_19) →
    t_10 = t_19 :=
  SlotGraph.CertVerify.DualConstConj.conj_dual_const_hoist_cert
    α op_24_2 op_25_2 op_26_1 op_50_2 op_51_2 t_1 t_2 t_3 t_4

example
    (α : Type)
    (op_22_1 : α → α)
    (op_28_2 : α → α → α)
    (op_29_1 : α → α)
    (op_50_2 op_51_2 : α → α → α)
    (t_1 t_2 t_3 t_5 : α) :
    let t_6 : α := op_50_2 t_2 t_1
    let t_7 : α := op_50_2 t_3 t_1
    let t_8 : α := op_51_2 t_6 t_7
    let t_13 : α := op_29_1 t_8
    let t_15 : α := op_28_2 t_5 t_8
    let t_14 : α := op_28_2 t_5 t_13
    let t_16 : α := op_29_1 t_15
    let t_17 : α := op_22_1 t_16
    (ax_rule_phase_rot_odd_mulM_neg_d15 : t_14 = t_17) →
    t_14 = t_17 :=
  SlotGraph.CertVerify.PostRetractPhase.odd_rot_phaseM_post_retract_cert
    α op_22_1 op_28_2 op_29_1 op_50_2 op_51_2 t_1 t_2 t_3 t_5

end T4

/-! ## Strict Exact Axiom Pinning (`⊆ {propext, Quot.sound}`, `0 Classical.choice`, `0 sorryAx`) -/

/-- info: 'SlotGraph.CyclotomicPhase.galois_comm' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CyclotomicPhase.galois_comm

/-- info: 'SlotGraph.CyclotomicPhase.rot_mulM_phase_law' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CyclotomicPhase.rot_mulM_phase_law

/-- info: 'SlotGraph.CyclotomicPhase.conj_mulM_phase_law' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CyclotomicPhase.conj_mulM_phase_law

/-- info: 'SlotGraph.CyclotomicPhase.mulM4_eq_neg' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CyclotomicPhase.mulM4_eq_neg

/-- info: 'SlotGraph.CyclotomicPhase.ZM4.conj_add_dual_const' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CyclotomicPhase.ZM4.conj_add_dual_const

/-- info: 'SlotGraph.CyclotomicPhase.ZM4.dsq_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CyclotomicPhase.ZM4.dsq_exact

/-- info: 'SlotGraph.CyclotomicPhase.ZM4.crossProdA_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CyclotomicPhase.ZM4.crossProdA_exact

/-- info: 'SlotGraph.CyclotomicPhase.ZM4.crossProdB_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CyclotomicPhase.ZM4.crossProdB_exact

/-- info: 'SlotGraph.CyclotomicPhase.ZM4.crossProd_formA_eq_formB' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CyclotomicPhase.ZM4.crossProd_formA_eq_formB

/-- info: 'SlotGraph.BSGSFusion.complex_fusion_real_input_exact' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.BSGSFusion.complex_fusion_real_input_exact

/-- info: 'SlotGraph.BSGSFusion.complex_fusion_fails_on_complex_input_witness' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.BSGSFusion.complex_fusion_fails_on_complex_input_witness

/-- info: 'SlotGraph.BSGSFusion.diag_method_eq_matvec' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.BSGSFusion.diag_method_eq_matvec

/-- info: 'SlotGraph.BSGSFusion.bsgs2d_eq_matvec' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.BSGSFusion.bsgs2d_eq_matvec

/-- info: 'SlotGraph.BSGSFusion.bsgs2d_complex_fusion_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.BSGSFusion.bsgs2d_complex_fusion_exact

/-- info: 'SlotGraph.BSGSFusion.thbsgs3d_eq_matvec' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.BSGSFusion.thbsgs3d_eq_matvec

/-- info: 'SlotGraph.BSGSFusion.thbsgs3d_complex_fusion_exact' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.BSGSFusion.thbsgs3d_complex_fusion_exact

/-- info: 'SlotGraph.BSGSFusion.thbsgs3d_key_savings_n64' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.BSGSFusion.thbsgs3d_key_savings_n64

/-- info: 'SlotGraph.ExtractorSoundness.complex_fusion_requires_real_only' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.ExtractorSoundness.complex_fusion_requires_real_only

/-- info: 'SlotGraph.ExtractorSoundness.complex_fusion_rejects_complex_input' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.ExtractorSoundness.complex_fusion_rejects_complex_input

/-- info: 'SlotGraph.ExtractorSoundness.rewrite_equiv_sound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.ExtractorSoundness.rewrite_equiv_sound

/-- info: 'SlotGraph.ExtractorSoundness.topo_valid_implies_acyclic' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.ExtractorSoundness.topo_valid_implies_acyclic

/-- info: 'SlotGraph.ExtractorSoundness.no_boot_chain_level_bound' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.ExtractorSoundness.no_boot_chain_level_bound

/-- info: 'SlotGraph.ExtractorSoundness.depth_exceeds_level_requires_bootstrap' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.ExtractorSoundness.depth_exceeds_level_requires_bootstrap

/-- info: 'SlotGraph.ExtractorSoundness.scale_aligned_zero_drift' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.ExtractorSoundness.scale_aligned_zero_drift

/-- info: 'SlotGraph.CertVerify.SwiGLUFusion.paired_matvec_eq_thbsgs3d_complex' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CertVerify.SwiGLUFusion.paired_matvec_eq_thbsgs3d_complex

/-- info: 'SlotGraph.CertVerify.CrossProdHoist.crossprod_formA_eq_formB_cert' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CertVerify.CrossProdHoist.crossprod_formA_eq_formB_cert

/-- info: 'SlotGraph.CertVerify.DualConstConj.conj_dual_const_hoist_cert' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CertVerify.DualConstConj.conj_dual_const_hoist_cert

/-- info: 'SlotGraph.CertVerify.PostRetractPhase.odd_rot_phaseM_post_retract_cert' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms SlotGraph.CertVerify.PostRetractPhase.odd_rot_phaseM_post_retract_cert

end SlotGraph.Challenge
