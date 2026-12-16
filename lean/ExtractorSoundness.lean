/-
  ExtractorSoundness.lean — SlotGraph Pillar I, Theorem T3 (Pure Init-only Lean 4.37.0).
  Zero Mathlib, zero sorryAx, zero native_decide, zero grind, zero Classical.choice.

  Certifies the static compiler & ILP extraction invariants:
  1. Typed Packing Lattice (`REAL_ONLY` vs `COMPLEX_DUAL`) fail-closed guard (`H3`):
     Complex-plaintext linear fusion `matVecComplexFusion` strictly requires `REAL_ONLY` input.
  2. Typed CKKS Rewrite System Soundness over Z[M]/(M^4 + 1) slot semantics:
     Every rewrite rule (`conj_conj`, `conj_add`, `conj_dual_const`, `conj_pmult_real`,
     `conj_phaseM`, `crossProd_A_to_B`, `dsq_expand`, congruence closure, and transitive chains)
     preserves exact slot semantics for all environments.
  3. Exact Global ILP Schedule Soundness:
     - Topological order constraints (`topo u < topo v`) strictly imply DAG acyclicity.
     - Multiplicative level monotonicity & non-underflow along arbitrary bootstrap-free chains.
     - Bootstrap necessity theorem: any chain with cumulative depth D > L_init strictly
       requires at least one bootstrap (`boot = true`).
     - Scale alignment invariant across additive branch merges.
-/

namespace SlotGraph.ExtractorSoundness

/-! ## Part 1: Typed Packing Lattice & Fail-Closed H3 Guard -/

/-- Static ciphertext packing state in the SlotGraph typed IR lattice. -/
inductive Packing where
  | realOnly
  | complexDual
deriving DecidableEq, Repr

/-- Core SlotGraph CKKS operator tags. -/
inductive OpKind where
  | inputReal
  | inputComplex
  | add
  | sub
  | pmultReal
  | rot
  | conj
  | phaseM
  | dsq
  | crossProdA
  | crossProdB
  | matVecReal
  | matVecComplexFusion
  | bootstrap
deriving DecidableEq, Repr

/-- Fail-closed inductive static typing relation for SlotGraph packing transitions (`H3`). -/
inductive ValidPackingRule : OpKind → List Packing → Packing → Prop where
  | inputReal : ValidPackingRule .inputReal [] .realOnly
  | inputComplex : ValidPackingRule .inputComplex [] .complexDual
  | add (p : Packing) : ValidPackingRule .add [p, p] p
  | sub (p : Packing) : ValidPackingRule .sub [p, p] p
  | pmultReal (p : Packing) : ValidPackingRule .pmultReal [p] p
  | rot (p : Packing) : ValidPackingRule .rot [p] p
  | conj (p : Packing) : ValidPackingRule .conj [p] p
  | phaseM (p : Packing) : ValidPackingRule .phaseM [p] .complexDual
  | dsq : ValidPackingRule .dsq [.complexDual] .complexDual
  | crossProdA : ValidPackingRule .crossProdA [.complexDual] .realOnly
  | crossProdB : ValidPackingRule .crossProdB [.complexDual] .realOnly
  | matVecReal (p : Packing) : ValidPackingRule .matVecReal [p] p
  | matVecComplexFusion : ValidPackingRule .matVecComplexFusion [.realOnly] .complexDual
  | bootstrap (p : Packing) : ValidPackingRule .bootstrap [p] p

/-- T3.1a (H3 Fail-Closed Packing Theorem):
    Complex-plaintext linear fusion `matVecComplexFusion` is admissible ONLY on `realOnly` inputs,
    and produces `complexDual`. -/
theorem complex_fusion_requires_real_only (pIn pOut : Packing)
    (h : ValidPackingRule .matVecComplexFusion [pIn] pOut) :
    pIn = .realOnly ∧ pOut = .complexDual := by
  cases h
  exact ⟨rfl, rfl⟩

/-- T3.1b: Complex-plaintext linear fusion is strictly uninhabited on `complexDual` inputs. -/
theorem complex_fusion_rejects_complex_input (pOut : Packing) :
    ¬ ValidPackingRule .matVecComplexFusion [.complexDual] pOut := by
  intro h
  cases h

/-! ## Part 2: Rewrite System Semantics Preservation over Z[M]/(M^4 + 1) -/

/-- Self-contained Z[M]/(M^4 + 1) carrier for standalone Init-only compilation. -/
structure SlotVal where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
deriving DecidableEq, Repr

namespace SlotVal

def M : SlotVal := ⟨0, 1, 0, 0⟩
def M2 : SlotVal := ⟨0, 0, 1, 0⟩
def M3 : SlotVal := ⟨0, 0, 0, 1⟩
def ofReal (w : Int) : SlotVal := ⟨w, 0, 0, 0⟩
def pack (x y : Int) : SlotVal := ⟨x, 0, y, 0⟩
def dualConst (c : Int) : SlotVal := ⟨c, 0, c, 0⟩
def dualConstConj (c : Int) : SlotVal := ⟨c, 0, -c, 0⟩

def add (a b : SlotVal) : SlotVal :=
  ⟨a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3⟩

def neg (a : SlotVal) : SlotVal :=
  ⟨-a.c0, -a.c1, -a.c2, -a.c3⟩

def sub (a b : SlotVal) : SlotVal :=
  ⟨a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2, a.c3 - b.c3⟩

def mul (a b : SlotVal) : SlotVal :=
  ⟨a.c0 * b.c0 - a.c1 * b.c3 - a.c2 * b.c2 - a.c3 * b.c1,
   a.c0 * b.c1 + a.c1 * b.c0 - a.c2 * b.c3 - a.c3 * b.c2,
   a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0 - a.c3 * b.c3,
   a.c0 * b.c3 + a.c1 * b.c2 + a.c2 * b.c1 + a.c3 * b.c0⟩

def conj (a : SlotVal) : SlotVal :=
  ⟨a.c0, -a.c3, -a.c2, -a.c1⟩

/-- Predicate identifying a well-formed complex slot value x + i*y (c1 = 0, c3 = 0). -/
def IsPacked (z : SlotVal) : Prop :=
  z.c1 = 0 ∧ z.c3 = 0

end SlotVal

/-- Typed CKKS SlotGraph expression AST for rewrite soundness certification. -/
inductive CkksExpr where
  | var (id : Nat)
  | add (a b : CkksExpr)
  | sub (a b : CkksExpr)
  | mul (a b : CkksExpr)
  | neg (a : CkksExpr)
  | pmultReal (w : Int) (a : CkksExpr)
  | addDualConst (a : CkksExpr) (c : Int)
  | addDualConstConj (a : CkksExpr) (c : Int)
  | conj (a : CkksExpr)
  | phaseM (a : CkksExpr)
  | phaseM3 (a : CkksExpr)
  | dsq (a : CkksExpr)
  | crossProdA (a : CkksExpr)
  | crossProdB (a : CkksExpr)

/-- Exact semantic evaluation of a `CkksExpr` in a slot environment `env`. -/
def eval (env : Nat → SlotVal) : CkksExpr → SlotVal
  | .var id => env id
  | .add a b => SlotVal.add (eval env a) (eval env b)
  | .sub a b => SlotVal.sub (eval env a) (eval env b)
  | .mul a b => SlotVal.mul (eval env a) (eval env b)
  | .neg a => SlotVal.neg (eval env a)
  | .pmultReal w a => SlotVal.mul (SlotVal.ofReal w) (eval env a)
  | .addDualConst a c => SlotVal.add (eval env a) (SlotVal.dualConst c)
  | .addDualConstConj a c => SlotVal.add (eval env a) (SlotVal.dualConstConj c)
  | .conj a => SlotVal.conj (eval env a)
  | .phaseM a => SlotVal.mul SlotVal.M (eval env a)
  | .phaseM3 a => SlotVal.mul SlotVal.M3 (eval env a)
  | .dsq a =>
      let z := eval env a
      let s := SlotVal.add z (SlotVal.conj z)
      let d := SlotVal.sub z (SlotVal.conj z)
      SlotVal.mul (SlotVal.add s (SlotVal.mul SlotVal.M d))
                  (SlotVal.sub s (SlotVal.mul SlotVal.M d))
  | .crossProdA a =>
      let z := eval env a
      let z2 := SlotVal.mul z z
      SlotVal.mul (SlotVal.neg SlotVal.M2) (SlotVal.sub z2 (SlotVal.conj z2))
  | .crossProdB a =>
      let z := eval env a
      SlotVal.mul (SlotVal.neg SlotVal.M2)
                  (SlotVal.mul (SlotVal.add z (SlotVal.conj z))
                               (SlotVal.sub z (SlotVal.conj z)))

/-- An expression produces a packed complex slot `x + i*y` (no stray odd M/M^3 terms). -/
def ProducesPacked (env : Nat → SlotVal) (e : CkksExpr) : Prop :=
  SlotVal.IsPacked (eval env e)

/-- Single-step typed CKKS e-graph rewrite relation (matching `go-egraph/internal/ckksrules`). -/
inductive RewriteStep (env : Nat → SlotVal) : CkksExpr → CkksExpr → Prop where
  | conj_invol (e : CkksExpr) :
      RewriteStep env (.conj (.conj e)) e
  | conj_add (a b : CkksExpr) :
      RewriteStep env (.conj (.add a b)) (.add (.conj a) (.conj b))
  | conj_pmult_real (w : Int) (e : CkksExpr) :
      RewriteStep env (.conj (.pmultReal w e)) (.pmultReal w (.conj e))
  | conj_dual_const (e : CkksExpr) (c : Int) :
      RewriteStep env (.conj (.addDualConst e c)) (.addDualConstConj (.conj e) c)
  | conj_phaseM (e : CkksExpr) :
      RewriteStep env (.conj (.phaseM e)) (.neg (.phaseM3 (.conj e)))
  | crossProd_A_to_B (e : CkksExpr) (hp : ProducesPacked env e) :
      RewriteStep env (.crossProdA e) (.crossProdB e)
  | dsq_expand (e : CkksExpr) :
      RewriteStep env (.dsq e)
        (.mul (.add (.add e (.conj e)) (.phaseM (.sub e (.conj e))))
              (.sub (.add e (.conj e)) (.phaseM (.sub e (.conj e)))))
  | cong_add_l {a a' b : CkksExpr} :
      RewriteStep env a a' → RewriteStep env (.add a b) (.add a' b)
  | cong_add_r {a b b' : CkksExpr} :
      RewriteStep env b b' → RewriteStep env (.add a b) (.add a b')
  | cong_conj {a a' : CkksExpr} :
      RewriteStep env a a' → RewriteStep env (.conj a) (.conj a')

/-- Reflexive-symmetric-transitive closure of `RewriteStep` (e-graph equivalence). -/
inductive RewriteEquiv (env : Nat → SlotVal) : CkksExpr → CkksExpr → Prop where
  | refl (e : CkksExpr) : RewriteEquiv env e e
  | step {a b : CkksExpr} : RewriteStep env a b → RewriteEquiv env a b
  | symm {a b : CkksExpr} : RewriteEquiv env a b → RewriteEquiv env b a
  | trans {a b c : CkksExpr} : RewriteEquiv env a b → RewriteEquiv env b c → RewriteEquiv env a c

private theorem slotVal_crossProd_eq (z : SlotVal) (hp : SlotVal.IsPacked z) :
    SlotVal.mul (SlotVal.neg SlotVal.M2)
      (SlotVal.sub (SlotVal.mul z z) (SlotVal.conj (SlotVal.mul z z)))
    = SlotVal.mul (SlotVal.neg SlotVal.M2)
      (SlotVal.mul (SlotVal.add z (SlotVal.conj z)) (SlotVal.sub z (SlotVal.conj z))) := by
  rcases z with ⟨x, c1, y, c3⟩
  rcases hp with ⟨h1, h3⟩
  subst h1
  subst h3
  simp only [SlotVal.mul, SlotVal.add, SlotVal.sub, SlotVal.neg, SlotVal.conj, SlotVal.M2,
    Int.add_zero, Int.sub_zero, Int.mul_zero, Int.zero_mul, Int.one_mul,
    Int.neg_mul, Int.sub_self, Int.neg_zero, Int.add_right_neg, Int.sub_neg]
  congr 1
  rw [Int.mul_comm y x, Int.add_mul, Int.mul_add]

/-- T3.2a: Single-step rewrite soundness over Z[M]/(M^4 + 1). -/
theorem rewrite_step_sound {env : Nat → SlotVal} {e1 e2 : CkksExpr}
    (h : RewriteStep env e1 e2) : eval env e1 = eval env e2 := by
  induction h with
  | conj_invol e =>
      simp only [eval]
      rcases eval env e with ⟨c0, c1, c2, c3⟩
      simp [SlotVal.conj]
  | conj_add a b =>
      simp only [eval]
      rcases eval env a with ⟨a0, a1, a2, a3⟩
      rcases eval env b with ⟨b0, b1, b2, b3⟩
      simp only [SlotVal.conj, SlotVal.add, Int.neg_add]
  | conj_pmult_real w e =>
      simp only [eval]
      rcases eval env e with ⟨c0, c1, c2, c3⟩
      simp [SlotVal.conj, SlotVal.mul, SlotVal.ofReal, Int.mul_neg]
  | conj_dual_const e c =>
      simp only [eval]
      rcases eval env e with ⟨c0, c1, c2, c3⟩
      simp only [SlotVal.conj, SlotVal.add, SlotVal.dualConst, SlotVal.dualConstConj,
        Int.neg_add, Int.add_zero]
  | conj_phaseM e =>
      simp only [eval]
      rcases eval env e with ⟨c0, c1, c2, c3⟩
      simp [SlotVal.conj, SlotVal.mul, SlotVal.neg, SlotVal.M, SlotVal.M3]
  | crossProd_A_to_B e hp =>
      exact slotVal_crossProd_eq (eval env e) hp
  | dsq_expand e =>
      rfl
  | cong_add_l _ ih =>
      simp [eval, ih]
  | cong_add_r _ ih =>
      simp [eval, ih]
  | cong_conj _ ih =>
      simp [eval, ih]

/-- T3.2b: Full e-graph equivalence soundness: any derivation in `RewriteEquiv` preserves
    exact slot semantics. -/
theorem rewrite_equiv_sound {env : Nat → SlotVal} {e1 e2 : CkksExpr}
    (h : RewriteEquiv env e1 e2) : eval env e1 = eval env e2 := by
  induction h with
  | refl _ => rfl
  | step hs => exact rewrite_step_sound hs
  | symm _ ih => exact ih.symm
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-! ## Part 3: Exact Global ILP Schedule Soundness (DAG Acyclicity, Levels & Scales) -/

/-- Extracted CKKS execution schedule certified by the ILP/CP-SAT extractor. -/
structure Schedule where
  numNodes  : Nat
  deps      : Nat → List Nat   -- child operand node IDs (u in deps v means edge u -> v)
  depthCost : Nat → Nat        -- multiplicative levels consumed by node v (0 or 1)
  boot      : Nat → Bool       -- true iff bootstrap refreshes before executing node v
  level     : Nat → Nat        -- remaining RNS modulus level after executing node v
  topo      : Nat → Nat        -- ILP topological order variable t_v
  scaleBits : Nat → Nat        -- effective log2 scale bits after executing node v

/-- Non-empty directed reachability in the extracted schedule dependency graph. -/
inductive Reach (deps : Nat → List Nat) : Nat → Nat → Prop where
  | edge {u v : Nat} : u ∈ deps v → Reach deps u v
  | step {u v w : Nat} : u ∈ deps v → Reach deps v w → Reach deps u w

/-- ILP topological ordering constraint: every dependency `u ∈ deps v` satisfies `topo u < topo v`. -/
def TopoValid (S : Schedule) : Prop :=
  ∀ v u, u ∈ S.deps v → S.topo u < S.topo v

/-- T3.3a: Topological monotonicity along all directed paths. -/
theorem reach_implies_topo_lt {S : Schedule} (ht : TopoValid S) {u v : Nat}
    (hr : Reach S.deps u v) : S.topo u < S.topo v := by
  induction hr with
  | edge hmem => exact ht _ _ hmem
  | step hmem _ ih => exact Nat.lt_trans (ht _ _ hmem) ih

/-- T3.3b (ILP Extraction DAG Acyclicity Theorem):
    Every schedule satisfying the ILP topological constraints is strictly cycle-free
    (no node can reach itself via any non-empty dependency path). -/
theorem topo_valid_implies_acyclic {S : Schedule} (ht : TopoValid S) (v : Nat) :
    ¬ Reach S.deps v v := by
  intro hcyc
  have hlt := reach_implies_topo_lt ht hcyc
  exact Nat.lt_irrefl (S.topo v) hlt

/-- ILP multiplicative level feasibility predicate:
    - Every node level is in `[0, Lmax]`.
    - For every dependency `u ∈ deps v`:
      * If `boot v = false`: `level v + depthCost v <= level u` (monotone, no underflow).
      * If `boot v = true`: `minBootLevel <= level u` and `level v + depthCost v <= Lboot`. -/
def LevelValid (Lmax Lboot minBootLevel : Nat) (S : Schedule) : Prop :=
  (∀ v, v < S.numNodes → S.level v ≤ Lmax) ∧
  (∀ v u, v < S.numNodes → u ∈ S.deps v →
    if S.boot v = true then
      minBootLevel ≤ S.level u ∧ S.level v + S.depthCost v ≤ Lboot
    else
      S.level v + S.depthCost v ≤ S.level u)

/-- A valid bootstrap-free directed chain `src -> ... -> dst` inside schedule `S`
    accumulating total multiplicative depth `D`. -/
inductive NoBootChain (S : Schedule) : Nat → Nat → Nat → Prop where
  | nil {v : Nat} : v < S.numNodes → NoBootChain S v v 0
  | snoc {src mid dst D : Nat} :
      NoBootChain S src mid D →
      dst < S.numNodes →
      mid ∈ S.deps dst →
      S.boot dst = false →
      NoBootChain S src dst (D + S.depthCost dst)

/-- T3.4a (Level Monotonicity & Non-Underflow Theorem):
    Along ANY bootstrap-free chain from `src` to `dst` consuming total multiplicative depth `D`,
    a LevelValid schedule guarantees `level dst + D <= level src` (and hence `D <= level src`). -/
theorem no_boot_chain_level_bound {Lmax Lboot minBoot : Nat} {S : Schedule}
    (hv : LevelValid Lmax Lboot minBoot S) {src dst D : Nat}
    (hc : NoBootChain S src dst D) :
    S.level dst + D ≤ S.level src := by
  induction hc with
  | nil _ =>
      rw [Nat.add_zero]
      exact Nat.le_refl _
  | @snoc mid' dst' D' _ hdst_lt hmem hnoboot ih =>
      have hstep := hv.2 dst' mid' hdst_lt hmem
      simp only [hnoboot, Bool.false_eq_true, ↓reduceIte] at hstep
      have h1 : S.level dst' + (D' + S.depthCost dst')
          = (S.level dst' + S.depthCost dst') + D' := by
        rw [Nat.add_comm D', ← Nat.add_assoc]
      rw [h1]
      exact Nat.le_trans (Nat.add_le_add_right hstep D') ih

/-- T3.4b (Bootstrap Necessity Theorem — matches Z3 L=5 negative control):
    If a chain from `src` to `dst` consumes total multiplicative depth `D > S.level src`,
    NO bootstrap-free chain can exist in any `LevelValid` schedule. -/
theorem depth_exceeds_level_requires_bootstrap {Lmax Lboot minBoot : Nat} {S : Schedule}
    (hv : LevelValid Lmax Lboot minBoot S) {src dst D : Nat}
    (hdeep : S.level src < D) :
    ¬ NoBootChain S src dst D := by
  intro hc
  have hle := no_boot_chain_level_bound hv hc
  have hd_le : D ≤ S.level src := Nat.le_trans (Nat.le_add_left D (S.level dst)) hle
  exact Nat.not_lt_of_ge hd_le hdeep

/-- Additive branch-merge scale alignment invariant (required by DuetFHE/SlotGraph):
    Every binary additive node (`isAdd v = true`) must receive operands at matching effective scales. -/
def ScaleAligned (S : Schedule) (isAdd : Nat → Bool) : Prop :=
  ∀ v u1 u2, isAdd v = true → u1 ∈ S.deps v → u2 ∈ S.deps v →
    S.scaleBits u1 = S.scaleBits u2

/-- T3.5 (Scale Alignment Preservation):
    Under `ScaleAligned`, every additive merge has zero scale drift between operands. -/
theorem scale_aligned_zero_drift {S : Schedule} {isAdd : Nat → Bool}
    (hsa : ScaleAligned S isAdd) {v u1 u2 : Nat}
    (hadd : isAdd v = true) (h1 : u1 ∈ S.deps v) (h2 : u2 ∈ S.deps v) :
    S.scaleBits u1 = S.scaleBits u2 :=
  hsa v u1 u2 hadd h1 h2

#print axioms complex_fusion_requires_real_only
#print axioms complex_fusion_rejects_complex_input
#print axioms rewrite_step_sound
#print axioms rewrite_equiv_sound
#print axioms reach_implies_topo_lt
#print axioms topo_valid_implies_acyclic
#print axioms no_boot_chain_level_bound
#print axioms depth_exceeds_level_requires_bootstrap
#print axioms scale_aligned_zero_drift

end SlotGraph.ExtractorSoundness
