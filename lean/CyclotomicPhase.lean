/-
  CyclotomicPhase.lean — SlotGraph Pillar I, Theorem T1 (Pure Init-only Lean 4.37.0).
  Zero Mathlib, zero sorryAx, zero native_decide, zero grind, zero Classical.choice.

  Certifies exact algebraic identities over:
  1. The CKKS cyclotomic polynomial ring R_N = Z[X]/(X^N + 1) for arbitrary N = 4 * Q (Q >= 1):
     - Galois commutativity: Rot_k (Conj P) = Conj (Rot_k P) for all N, k, P.
     - Phase-shift rotation law (M = X^(N/4)): Rot_k (M * P) = (-1)^k * (M * Rot_k P).
     - Phase-shift conjugate law: Conj (M * P) = -(M^3 * Conj P).
     - Monomial quartic law: M^4 * P = -P.
  2. The canonical slot phase ring Z[M]/(M^4 + 1) (where M^2 = i across all slots zeta_j = omega^(5^j)):
     - Conj ring involution, additivity, real plaintext commutativity, phase law.
     - Exact Dual-Lane Squaring (DSq): (a + M*b)*(a - M*b) = 4*(x^2 + M^2*y^2).
     - Exact 1-HMult CrossProd Form A == Form B == 4*x*y.
     - Exact dual-lane constant conjugate propagation: conj(z + c*(1+i)) = conj(z) + c*(1-i).
     - Paired non-vacuous counterexample witnesses for negative controls.
-/

namespace SlotGraph.CyclotomicPhase

/-! ## Part 1: Cyclotomic Ring Z[X]/(X^(4Q) + 1) Semantics -/

/-- Exact sign (-1)^q for quotient q under X^N = -1. -/
def signedBit (q : Nat) : Int :=
  if q % 2 == 0 then 1 else -1

/-- Formal polynomial as list of (coefficient, exponent) terms. -/
abbrev Poly := List (Int × Nat)

/-- Contribution of a single monomial c * X^e to coefficient `idx` modulo (X^N + 1). -/
def monoCoeff (N : Nat) (c : Int) (e : Nat) (idx : Nat) : Int :=
  if e % N == idx then c * signedBit (e / N) else 0

/-- Coefficient of X^idx in polynomial `p` reduced modulo (X^N + 1). -/
def polyCoeff (N : Nat) (p : Poly) (idx : Nat) : Int :=
  match p with
  | [] => 0
  | (c, e) :: rest => monoCoeff N c e idx + polyCoeff N rest idx

/-- Semantic equality in Z[X]/(X^N + 1): every reduced coefficient agrees. -/
def PolyEq (N : Nat) (p q : Poly) : Prop :=
  ∀ idx : Nat, polyCoeff N p idx = polyCoeff N q idx

/-- Galois automorphism sigma_g : X |-> X^g (well-defined for odd g). -/
def galois (g : Nat) (p : Poly) : Poly :=
  match p with
  | [] => []
  | (c, e) :: rest => (c, g * e) :: galois g rest

/-- CKKS slot rotation Rot_k = sigma_(5^k). -/
def rot (k : Nat) (p : Poly) : Poly :=
  galois (5 ^ k) p

/-- CKKS complex conjugation Conj = sigma_(2N - 1). -/
def conjPoly (N : Nat) (p : Poly) : Poly :=
  galois (2 * N - 1) p

/-- Multiplication by monomial X^s (exact 0-level cyclic signed shift in Z[X]/(X^N + 1)). -/
def mulShift (s : Nat) (p : Poly) : Poly :=
  match p with
  | [] => []
  | (c, e) :: rest => (c, s + e) :: mulShift s rest

/-- Multiplication by M = X^(N/4) = X^Q where N = 4 * Q. -/
def mulM (Q : Nat) (p : Poly) : Poly :=
  mulShift Q p

/-- Multiplication by M^3 = X^(3Q) where N = 4 * Q. -/
def mulM3 (Q : Nat) (p : Poly) : Poly :=
  mulShift (3 * Q) p

/-- Multiplication by M^4 = X^(4Q) = X^N. -/
def mulM4 (Q : Nat) (p : Poly) : Poly :=
  mulShift (4 * Q) p

/-- Scalar multiplication on formal polynomials. -/
def scalePoly (s : Int) (p : Poly) : Poly :=
  match p with
  | [] => []
  | (c, e) :: rest => (s * c, e) :: scalePoly s rest

/-- Negation of a formal polynomial. -/
def negPoly (p : Poly) : Poly :=
  scalePoly (-1) p

private theorem signedBit_add (a b : Nat) :
    signedBit (a + b) = signedBit a * signedBit b := by
  unfold signedBit
  rcases Nat.mod_two_eq_zero_or_one a with ha | ha <;>
  rcases Nat.mod_two_eq_zero_or_one b with hb | hb
  · have h : (a + b) % 2 = 0 := by rw [Nat.add_mod, ha, hb]
    rw [ha, hb, h]; rfl
  · have h : (a + b) % 2 = 1 := by rw [Nat.add_mod, ha, hb]
    rw [ha, hb, h]; rfl
  · have h : (a + b) % 2 = 1 := by rw [Nat.add_mod, ha, hb]
    rw [ha, hb, h]; rfl
  · have h : (a + b) % 2 = 0 := by rw [Nat.add_mod, ha, hb]
    rw [ha, hb, h]; rfl

private theorem signedBit_two_mul (m : Nat) :
    signedBit (2 * m) = 1 := by
  unfold signedBit
  have h : (2 * m) % 2 = 0 := Nat.mul_mod_right 2 m
  rw [h]; rfl

private theorem signedBit_odd (m : Nat) :
    signedBit (2 * m + 1) = -1 := by
  unfold signedBit
  have h : (2 * m + 1) % 2 = 1 := by
    rw [Nat.add_comm, Nat.mul_comm, Nat.add_mul_mod_self_right]
  rw [h]; rfl

private theorem pow5_mod8 (k : Nat) :
    (k % 2 = 0 ∧ 5 ^ k % 8 = 1) ∨ (k % 2 = 1 ∧ 5 ^ k % 8 = 5) := by
  induction k with
  | zero =>
      exact Or.inl ⟨rfl, rfl⟩
  | succ k ih =>
      rcases ih with ⟨heven, hmod1⟩ | ⟨hodd, hmod5⟩
      · right
        constructor
        · rw [Nat.add_mod, heven]
        · rw [Nat.pow_succ, Nat.mul_mod, hmod1]
      · left
        constructor
        · rw [Nat.add_mod, hodd]
        · rw [Nat.pow_succ, Nat.mul_mod, hmod5]

private theorem monoCoeff_add_mul_N {N : Nat} (hN : 0 < N) (c : Int) (m e idx : Nat) :
    monoCoeff N c (m * N + e) idx = signedBit m * monoCoeff N c e idx := by
  unfold monoCoeff
  have hmod : (m * N + e) % N = e % N := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right]
  have hdiv : (m * N + e) / N = m + e / N := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hN, Nat.add_comm]
  rw [hmod, hdiv, signedBit_add]
  cases h : (e % N == idx)
  · simp
  · simp only [↓reduceIte]
    rw [Int.mul_left_comm]

private theorem polyCoeff_scale (N : Nat) (s : Int) (p : Poly) (idx : Nat) :
    polyCoeff N (scalePoly s p) idx = s * polyCoeff N p idx := by
  induction p with
  | nil => simp [scalePoly, polyCoeff]
  | cons hd tl ih =>
      rcases hd with ⟨c, e⟩
      simp only [scalePoly, polyCoeff, ih, Int.mul_add]
      unfold monoCoeff
      cases h : (e % N == idx)
      · simp
      · simp only [↓reduceIte]
        rw [Int.mul_assoc]

private theorem galois_comm_coeff (N g h : Nat) (p : Poly) (idx : Nat) :
    polyCoeff N (galois g (galois h p)) idx = polyCoeff N (galois h (galois g p)) idx := by
  induction p with
  | nil => rfl
  | cons hd tl ih =>
      rcases hd with ⟨c, e⟩
      simp only [galois, polyCoeff]
      rw [Nat.mul_left_comm g h e, ih]

/-- T1.1: Galois Commutativity: Rot_k (Conj P) = Conj (Rot_k P) in Z[X]/(X^N + 1)
    for all ring degrees N, all rotation steps k, and all polynomials P. -/
theorem galois_comm (N k : Nat) (p : Poly) :
    PolyEq N (rot k (conjPoly N p)) (conjPoly N (rot k p)) := by
  intro idx
  exact galois_comm_coeff N (5 ^ k) (2 * N - 1) p idx

private theorem mul_four_pos {Q : Nat} (hQ : 0 < Q) : 0 < 4 * Q :=
  Nat.mul_pos (Nat.succ_pos 3) hQ

private theorem rot_mulM_coeff {Q : Nat} (hQ : 0 < Q) (k : Nat) (p : Poly) (idx : Nat) :
    polyCoeff (4 * Q) (galois (5 ^ k) (mulShift Q p)) idx
      = signedBit k * polyCoeff (4 * Q) (mulShift Q (galois (5 ^ k) p)) idx := by
  have hN : 0 < 4 * Q := mul_four_pos hQ
  let q5 : Nat := 5 ^ k / 8
  have h5_decomp : 8 * q5 + 5 ^ k % 8 = 5 ^ k := Nat.div_add_mod (5 ^ k) 8
  induction p with
  | nil => simp [galois, mulShift, polyCoeff]
  | cons hd tl ih =>
      rcases hd with ⟨c, e⟩
      simp only [galois, mulShift, polyCoeff, Int.mul_add]
      rw [ih]
      congr 1
      rcases pow5_mod8 k with ⟨hk0, hm1⟩ | ⟨hk1, hm5⟩
      · have h5eq : 5 ^ k = 8 * q5 + 1 := by
          have h := h5_decomp
          rw [hm1] at h
          exact h.symm
        have hsbk : signedBit k = 1 := by unfold signedBit; rw [hk0]; rfl
        have hq : 5 ^ k * Q = (2 * q5) * (4 * Q) + Q := by
          calc
            5 ^ k * Q = (8 * q5 + 1) * Q := by rw [h5eq]
            _ = 8 * q5 * Q + 1 * Q := Nat.add_mul _ _ _
            _ = (2 * q5) * (4 * Q) + Q := by
                rw [Nat.one_mul]
                have h8 : 8 * q5 * Q = (2 * q5) * (4 * Q) := by
                  calc
                    8 * q5 * Q = (2 * 4) * q5 * Q := rfl
                    _ = 2 * (4 * q5) * Q := by rw [Nat.mul_assoc 2 4]
                    _ = 2 * (q5 * 4) * Q := by rw [Nat.mul_comm 4 q5]
                    _ = (2 * q5) * 4 * Q := by rw [Nat.mul_assoc 2 q5 4]
                    _ = (2 * q5) * (4 * Q) := by rw [Nat.mul_assoc]
                rw [h8]
        have hexp : 5 ^ k * (Q + e) = (2 * q5) * (4 * Q) + (Q + 5 ^ k * e) := by
          rw [Nat.mul_add, hq, Nat.add_assoc]
        rw [hexp, monoCoeff_add_mul_N hN, signedBit_two_mul, hsbk]
      · have h5eq : 5 ^ k = 8 * q5 + 5 := by
          have h := h5_decomp
          rw [hm5] at h
          exact h.symm
        have hsbk : signedBit k = -1 := by unfold signedBit; rw [hk1]; rfl
        have hq : 5 ^ k * Q = (2 * q5 + 1) * (4 * Q) + Q := by
          calc
            5 ^ k * Q = (8 * q5 + 5) * Q := by rw [h5eq]
            _ = 8 * q5 * Q + 5 * Q := Nat.add_mul _ _ _
            _ = (2 * q5) * (4 * Q) + (4 * Q + Q) := by
                have h8 : 8 * q5 * Q = (2 * q5) * (4 * Q) := by
                  calc
                    8 * q5 * Q = (2 * 4) * q5 * Q := rfl
                    _ = 2 * (4 * q5) * Q := by rw [Nat.mul_assoc 2 4]
                    _ = 2 * (q5 * 4) * Q := by rw [Nat.mul_comm 4 q5]
                    _ = (2 * q5) * 4 * Q := by rw [Nat.mul_assoc 2 q5 4]
                    _ = (2 * q5) * (4 * Q) := by rw [Nat.mul_assoc]
                have h5q : 5 * Q = 4 * Q + Q := by
                  change (4 + 1) * Q = 4 * Q + Q
                  rw [Nat.add_mul, Nat.one_mul]
                rw [h8, h5q]
            _ = ((2 * q5) * (4 * Q) + 4 * Q) + Q := by rw [← Nat.add_assoc]
            _ = (2 * q5 + 1) * (4 * Q) + Q := by rw [Nat.add_mul, Nat.one_mul]
        have hexp : 5 ^ k * (Q + e) = (2 * q5 + 1) * (4 * Q) + (Q + 5 ^ k * e) := by
          rw [Nat.mul_add, hq, Nat.add_assoc]
        rw [hexp, monoCoeff_add_mul_N hN, signedBit_odd, hsbk]

/-- T1.2: Phase-Shift Rotation Law for M = X^(N/4) = X^Q (N = 4*Q, Q >= 1):
    Rot_k (M * P) = (-1)^k * (M * Rot_k P) in Z[X]/(X^(4Q) + 1). -/
theorem rot_mulM_phase_law {Q : Nat} (hQ : 0 < Q) (k : Nat) (p : Poly) :
    PolyEq (4 * Q) (rot k (mulM Q p)) (scalePoly (signedBit k) (mulM Q (rot k p))) := by
  intro idx
  rw [polyCoeff_scale]
  exact rot_mulM_coeff hQ k p idx

private theorem two_mul_four_succ_sub_one (q : Nat) :
    2 * (4 * (q + 1)) - 1 = 8 * q + 7 := by
  calc
    2 * (4 * (q + 1)) - 1 = (2 * 4) * (q + 1) - 1 := by rw [Nat.mul_assoc]
    _ = 8 * q + 8 - 1 := by rw [Nat.mul_add, Nat.mul_one]
    _ = 8 * q + (8 - 1) := Nat.add_sub_assoc (Nat.succ_le_succ (Nat.zero_le 7)) (8 * q)
    _ = 8 * q + 7 := rfl

private theorem conj_mulM_coeff (q : Nat) (p : Poly) (idx : Nat) :
    let Q := q + 1
    polyCoeff (4 * Q) (galois (2 * (4 * Q) - 1) (mulShift Q p)) idx
      = -1 * polyCoeff (4 * Q) (mulShift (3 * Q) (galois (2 * (4 * Q) - 1) p)) idx := by
  intro Q
  have hN : 0 < 4 * Q := mul_four_pos (Nat.succ_pos q)
  have hsub : 2 * (4 * Q) - 1 = 8 * q + 7 := two_mul_four_succ_sub_one q
  have hq : (2 * (4 * Q) - 1) * Q = (2 * q + 1) * (4 * Q) + 3 * Q := by
    rw [hsub]
    calc
      (8 * q + 7) * Q = 8 * q * Q + 7 * Q := Nat.add_mul _ _ _
      _ = (2 * q) * (4 * Q) + (4 * Q + 3 * Q) := by
          have h8 : 8 * q * Q = (2 * q) * (4 * Q) := by
            calc
              8 * q * Q = (2 * 4) * q * Q := rfl
              _ = 2 * (4 * q) * Q := by rw [Nat.mul_assoc 2 4]
              _ = 2 * (q * 4) * Q := by rw [Nat.mul_comm 4 q]
              _ = (2 * q) * 4 * Q := by rw [Nat.mul_assoc 2 q 4]
              _ = (2 * q) * (4 * Q) := by rw [Nat.mul_assoc]
          have h7 : 7 * Q = 4 * Q + 3 * Q := by
            change (4 + 3) * Q = 4 * Q + 3 * Q
            rw [Nat.add_mul]
          rw [h8, h7]
      _ = ((2 * q) * (4 * Q) + 4 * Q) + 3 * Q := by rw [← Nat.add_assoc]
      _ = (2 * q + 1) * (4 * Q) + 3 * Q := by rw [Nat.add_mul, Nat.one_mul]
  induction p with
  | nil => simp [galois, mulShift, polyCoeff]
  | cons hd tl ih =>
      rcases hd with ⟨c, e⟩
      simp only [galois, mulShift, polyCoeff, Int.mul_add]
      rw [ih]
      congr 1
      have hexp : (2 * (4 * Q) - 1) * (Q + e)
          = (2 * q + 1) * (4 * Q) + (3 * Q + (2 * (4 * Q) - 1) * e) := by
        rw [Nat.mul_add, hq, Nat.add_assoc]
      rw [hexp, monoCoeff_add_mul_N hN, signedBit_odd]

/-- T1.3: Phase-Shift Conjugate Law for M = X^(N/4) = X^Q (N = 4*Q, Q >= 1):
    Conj (M * P) = -(M^3 * Conj P) in Z[X]/(X^(4Q) + 1). -/
theorem conj_mulM_phase_law {Q : Nat} (hQ : 0 < Q) (p : Poly) :
    PolyEq (4 * Q) (conjPoly (4 * Q) (mulM Q p)) (negPoly (mulM3 Q (conjPoly (4 * Q) p))) := by
  cases Q with
  | zero => cases hQ
  | succ q =>
      intro idx
      unfold negPoly conjPoly mulM mulM3
      rw [polyCoeff_scale]
      exact conj_mulM_coeff q p idx

private theorem mulM4_coeff {Q : Nat} (hQ : 0 < Q) (p : Poly) (idx : Nat) :
    polyCoeff (4 * Q) (mulShift (4 * Q) p) idx = -1 * polyCoeff (4 * Q) p idx := by
  have hN : 0 < 4 * Q := mul_four_pos hQ
  induction p with
  | nil => simp [mulShift, polyCoeff]
  | cons hd tl ih =>
      rcases hd with ⟨c, e⟩
      simp only [mulShift, polyCoeff, Int.mul_add]
      rw [ih]
      congr 1
      have h1 : 4 * Q + e = 1 * (4 * Q) + e := by rw [Nat.one_mul]
      rw [h1, monoCoeff_add_mul_N hN]
      rfl

/-- T1.4: Exact Quartic Law M^4 * P = -P in Z[X]/(X^(4Q) + 1) for all Q >= 1. -/
theorem mulM4_eq_neg {Q : Nat} (hQ : 0 < Q) (p : Poly) :
    PolyEq (4 * Q) (mulM4 Q p) (negPoly p) := by
  intro idx
  unfold negPoly mulM4
  rw [polyCoeff_scale]
  exact mulM4_coeff hQ p idx

/-! ## Part 2: Exact Phase Ring Z[M]/(M^4 + 1) & Dual-Lane Slot Identities -/

/-- Element c0 + c1*M + c2*M^2 + c3*M^3 of Z[M]/(M^4 + 1), where M^2 = i on all CKKS slots. -/
structure ZM4 where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
deriving DecidableEq, Repr

namespace ZM4

def zero : ZM4 := ⟨0, 0, 0, 0⟩
def one : ZM4 := ⟨1, 0, 0, 0⟩
def M : ZM4 := ⟨0, 1, 0, 0⟩
def M2 : ZM4 := ⟨0, 0, 1, 0⟩
def M3 : ZM4 := ⟨0, 0, 0, 1⟩

/-- Complex slot packing P(x, y) = x + M^2 * y = x + i * y. -/
def pack (x y : Int) : ZM4 := ⟨x, 0, y, 0⟩

/-- Real-only slot embedding P(x, 0) = x. -/
def ofReal (x : Int) : ZM4 := ⟨x, 0, 0, 0⟩

/-- Dual-lane constant c*(1 + i) = c + c*M^2. -/
def dualConst (c : Int) : ZM4 := ⟨c, 0, c, 0⟩

/-- Conjugated dual-lane constant c*(1 - i) = c - c*M^2. -/
def dualConstConj (c : Int) : ZM4 := ⟨c, 0, -c, 0⟩

def add (a b : ZM4) : ZM4 :=
  ⟨a.c0 + b.c0, a.c1 + b.c1, a.c2 + b.c2, a.c3 + b.c3⟩

def neg (a : ZM4) : ZM4 :=
  ⟨-a.c0, -a.c1, -a.c2, -a.c3⟩

def sub (a b : ZM4) : ZM4 :=
  ⟨a.c0 - b.c0, a.c1 - b.c1, a.c2 - b.c2, a.c3 - b.c3⟩

/-- Multiplication modulo M^4 + 1 = 0 (so M^4 = -1, M^5 = -M, M^6 = -M^2). -/
def mul (a b : ZM4) : ZM4 :=
  ⟨a.c0 * b.c0 - a.c1 * b.c3 - a.c2 * b.c2 - a.c3 * b.c1,
   a.c0 * b.c1 + a.c1 * b.c0 - a.c2 * b.c3 - a.c3 * b.c2,
   a.c0 * b.c2 + a.c1 * b.c1 + a.c2 * b.c0 - a.c3 * b.c3,
   a.c0 * b.c3 + a.c1 * b.c2 + a.c2 * b.c1 + a.c3 * b.c0⟩

/-- Galois conjugation in Z[M]/(M^4 + 1): M |-> -M^3, M^2 |-> -M^2, M^3 |-> -M. -/
def conj (a : ZM4) : ZM4 :=
  ⟨a.c0, -a.c3, -a.c2, -a.c1⟩

instance : Add ZM4 := ⟨ZM4.add⟩
instance : Neg ZM4 := ⟨ZM4.neg⟩
instance : Sub ZM4 := ⟨ZM4.sub⟩
instance : Mul ZM4 := ⟨ZM4.mul⟩

/-- Dual-Lane Squaring primitive: DSq(z) = (a + M*b) * (a - M*b) = 4*(x^2 + i*y^2). -/
def dsq (z : ZM4) : ZM4 :=
  let a := z + conj z
  let b := z - conj z
  (a + M * b) * (a - M * b)

/-- CrossProd Form A: -M^2 * (z^2 - conj(z^2)) = 4*x*y (uses Sq(z) and Conj(Sq(z))). -/
def crossProdA (z : ZM4) : ZM4 :=
  let z2 := z * z
  (-M2) * (z2 - conj z2)

/-- CrossProd Form B: -M^2 * (z + conj z) * (z - conj z) = 4*x*y (reuses live Conj(z)!). -/
def crossProdB (z : ZM4) : ZM4 :=
  (-M2) * ((z + conj z) * (z - conj z))

theorem m2_sq_eq_neg_one : M2 * M2 = -one := by
  decide

theorem m4_eq_neg_one : M * M * M * M = -one := by
  decide

private theorem int_four_mul (a b : Int) :
    a * b + a * b + (a * b + a * b) = 4 * a * b := by
  have h1 : (4 : Int) = (1 + 1) + (1 + 1) := rfl
  rw [h1, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul, Int.one_mul]

private theorem int_double_mul_double (a b : Int) :
    (a + a) * (b + b) = 4 * a * b := by
  rw [Int.add_mul, Int.mul_add]
  exact int_four_mul a b

/-- T1.5: Conjugation involution: Conj (Conj z) = z. -/
theorem conj_involutive (z : ZM4) : conj (conj z) = z := by
  rcases z with ⟨c0, c1, c2, c3⟩
  simp [conj]

/-- T1.6: Conjugation additivity: Conj (u + v) = Conj u + Conj v. -/
theorem conj_add (u v : ZM4) : conj (u + v) = conj u + conj v := by
  rcases u with ⟨u0, u1, u2, u3⟩
  rcases v with ⟨v0, v1, v2, v3⟩
  change conj (add ⟨u0, u1, u2, u3⟩ ⟨v0, v1, v2, v3⟩)
       = add (conj ⟨u0, u1, u2, u3⟩) (conj ⟨v0, v1, v2, v3⟩)
  simp only [conj, add, Int.neg_add]

/-- T1.7: Conjugation of real plaintext scale: Conj (w * z) = w * Conj z. -/
theorem conj_pmult_real (w : Int) (z : ZM4) :
    conj (ofReal w * z) = ofReal w * conj z := by
  rcases z with ⟨c0, c1, c2, c3⟩
  change conj (mul (ofReal w) ⟨c0, c1, c2, c3⟩)
       = mul (ofReal w) (conj ⟨c0, c1, c2, c3⟩)
  simp [conj, mul, ofReal, Int.mul_neg]

/-- T1.8: Conjugation phase law in Z[M]/(M^4 + 1): Conj (M * z) = -(M^3 * Conj z). -/
theorem conj_mulM (z : ZM4) : conj (M * z) = -(M3 * conj z) := by
  rcases z with ⟨c0, c1, c2, c3⟩
  change conj (mul M ⟨c0, c1, c2, c3⟩)
       = neg (mul M3 (conj ⟨c0, c1, c2, c3⟩))
  simp [conj, mul, neg, M, M3]

/-- T1.9: Exact Dual-Lane Constant Conjugate Law:
    Conj (z + c*(1 + i)) = Conj z + c*(1 - i). -/
theorem conj_add_dual_const (z : ZM4) (c : Int) :
    conj (z + dualConst c) = conj z + dualConstConj c := by
  rcases z with ⟨c0, c1, c2, c3⟩
  change conj (add ⟨c0, c1, c2, c3⟩ (dualConst c))
       = add (conj ⟨c0, c1, c2, c3⟩) (dualConstConj c)
  simp only [conj, add, dualConst, dualConstConj, Int.neg_add, Int.add_zero]

/-- T1.10: Exact Dual-Lane Squaring (DSq) Identity in Z[M]/(M^4 + 1):
    For all x, y : Int, DSq (pack x y) = pack (4 * x * x) (4 * y * y). -/
theorem dsq_exact (x y : Int) :
    dsq (pack x y) = pack (4 * x * x) (4 * y * y) := by
  unfold dsq pack conj M
  change mul (add (add ⟨x, 0, y, 0⟩ ⟨x, 0, -y, 0⟩) (mul ⟨0, 1, 0, 0⟩ (sub ⟨x, 0, y, 0⟩ ⟨x, 0, -y, 0⟩)))
             (sub (add ⟨x, 0, y, 0⟩ ⟨x, 0, -y, 0⟩) (mul ⟨0, 1, 0, 0⟩ (sub ⟨x, 0, y, 0⟩ ⟨x, 0, -y, 0⟩)))
       = ⟨4 * x * x, 0, 4 * y * y, 0⟩
  simp only [add, sub, mul, Int.add_zero, Int.zero_add, Int.sub_zero, Int.zero_sub,
    Int.mul_zero, Int.zero_mul, Int.one_mul, Int.add_right_neg, Int.sub_self, Int.sub_neg]
  have hx : (x + x) * (x + x) = 4 * x * x := int_double_mul_double x x
  have hy : -((y + y) * -(y + y)) = 4 * y * y := by
    rw [Int.mul_neg, Int.neg_neg]
    exact int_double_mul_double y y
  have hcross : (x + x) * -(y + y) + (y + y) * (x + x) = 0 := by
    rw [Int.mul_neg, Int.mul_comm (y + y) (x + x), Int.add_left_neg]
  rw [hx, hy, hcross]

/-- T1.11a: Exact 1-HMult CrossProd Form A Identity:
    -M^2 * (z^2 - conj(z^2)) = pack (4 * x * y) 0. -/
theorem crossProdA_exact (x y : Int) :
    crossProdA (pack x y) = pack (4 * x * y) 0 := by
  unfold crossProdA pack conj M2
  change mul (neg ⟨0, 0, 1, 0⟩)
             (sub (mul ⟨x, 0, y, 0⟩ ⟨x, 0, y, 0⟩) (conj (mul ⟨x, 0, y, 0⟩ ⟨x, 0, y, 0⟩)))
       = ⟨4 * x * y, 0, 0, 0⟩
  simp only [mul, sub, neg, conj, Int.add_zero, Int.zero_add, Int.sub_zero,
    Int.mul_zero, Int.zero_mul, Int.one_mul, Int.neg_mul, Int.sub_self, Int.neg_zero,
    Int.sub_neg]
  have hxy : x * y + y * x + (x * y + y * x) = 4 * x * y := by
    rw [Int.mul_comm y x]
    exact int_four_mul x y
  rw [hxy]

/-- T1.11b: Exact 1-HMult CrossProd Form B Identity (Conjugate-Hoisting Rewrite):
    -M^2 * (z + conj z) * (z - conj z) = pack (4 * x * y) 0. -/
theorem crossProdB_exact (x y : Int) :
    crossProdB (pack x y) = pack (4 * x * y) 0 := by
  unfold crossProdB pack conj M2
  change mul (neg ⟨0, 0, 1, 0⟩)
             (mul (add ⟨x, 0, y, 0⟩ ⟨x, 0, -y, 0⟩) (sub ⟨x, 0, y, 0⟩ ⟨x, 0, -y, 0⟩))
       = ⟨4 * x * y, 0, 0, 0⟩
  simp only [mul, add, sub, neg, Int.add_zero, Int.zero_add, Int.sub_zero,
    Int.mul_zero, Int.zero_mul, Int.one_mul, Int.neg_mul, Int.neg_zero, Int.add_right_neg,
    Int.sub_self, Int.sub_neg]
  rw [int_double_mul_double x y]

/-- T1.11c: Exact Form A == Form B Equivalence for all packed complex slots z = P(x, y). -/
theorem crossProd_formA_eq_formB (x y : Int) :
    crossProdA (pack x y) = crossProdB (pack x y) := by
  rw [crossProdA_exact, crossProdB_exact]

/-! ## Part 3: Sharpness Counterexample Witnesses (Non-Vacuity) -/

/-- Counterexample witness: naive complex square z^2 couples lanes (x=1, y=1 => 2i != 1+i). -/
theorem naive_square_couples_lanes_witness :
    pack 1 1 * pack 1 1 ≠ pack (1 * 1) (1 * 1) := by
  decide

/-- Counterexample witness: naive conj(z + c*(1+i)) = conj(z) + c*(1+i) is FALSE at c=1. -/
theorem naive_dual_const_conj_false_witness :
    conj (pack 0 0 + dualConst 1) ≠ conj (pack 0 0) + dualConst 1 := by
  decide

/-- Counterexample witness: naive Conj(M) = M is FALSE. -/
theorem naive_conj_M_false_witness :
    conj M ≠ M := by
  decide

end ZM4

/-- Counterexample witness: omitting (-1)^k on Rot_1(M * 1) fails in Z[X]/(X^4 + 1). -/
theorem odd_rot_missing_sign_witness :
    polyCoeff 4 (rot 1 (mulM 1 [(1, 0)])) 1 ≠ polyCoeff 4 (mulM 1 (rot 1 [(1, 0)])) 1 := by
  decide

#print axioms galois_comm
#print axioms rot_mulM_phase_law
#print axioms conj_mulM_phase_law
#print axioms mulM4_eq_neg
#print axioms ZM4.conj_involutive
#print axioms ZM4.conj_add
#print axioms ZM4.conj_pmult_real
#print axioms ZM4.conj_mulM
#print axioms ZM4.conj_add_dual_const
#print axioms ZM4.dsq_exact
#print axioms ZM4.crossProdA_exact
#print axioms ZM4.crossProdB_exact
#print axioms ZM4.crossProd_formA_eq_formB

end SlotGraph.CyclotomicPhase
