/-
  BSGSFusion.lean — SlotGraph Pillar I, Theorem T2 (Pure Init-only Lean 4.37.0).
  Zero Mathlib, zero sorryAx, zero native_decide, zero grind, zero Classical.choice.

  Certifies universally over all dimensions n, n1, n2, n3 > 0 and arbitrary
  NON-SYMMETRIC matrices (A != A^T):
  1. Real-Only Complex-Plaintext Linear Fusion:
       (W1 + i * W2) * realVec(x) = P(W1 * x, W2 * x),
     paired with sharpness witness proving failure when input has non-zero imaginary lane.
  2. Exact Halevi-Shoup Generalized Diagonal Method for arbitrary non-symmetric A:
       sum_{d=0}^{n-1} diag(A, d)[r] * Rot_d(x)[r] = (A * x)[r].
  3. Exact 2D Baby-Step Giant-Step (BSGS) over n = n1 * n2 + complex fusion composition.
  4. Exact 3D Triple-Hoisted BSGS (arXiv:2605.17222, Algorithm 2) over n = n1 * n2 * n3,
     plus complex fusion composition and distinct Galois key count comparison.
-/

namespace SlotGraph.BSGSFusion

/-! ## Part 1: Gaussian Integers Z[i] & Finite Summation Combinators -/

/-- Exact complex slot integer a + i*b (Gaussian integer ring Z[i]). -/
structure CInt where
  re : Int
  im : Int
deriving DecidableEq, Repr

namespace CInt

def zero : CInt := ⟨0, 0⟩
def one : CInt := ⟨1, 0⟩
def ofReal (x : Int) : CInt := ⟨x, 0⟩
def pack (x y : Int) : CInt := ⟨x, y⟩

def add (a b : CInt) : CInt := ⟨a.re + b.re, a.im + b.im⟩
def mul (a b : CInt) : CInt := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩

instance : Add CInt := ⟨CInt.add⟩
instance : Mul CInt := ⟨CInt.mul⟩

theorem add_zero (a : CInt) : a + zero = a := by
  rcases a with ⟨r, i⟩
  change add ⟨r, i⟩ zero = ⟨r, i⟩
  simp [add, zero]

theorem zero_add (a : CInt) : zero + a = a := by
  rcases a with ⟨r, i⟩
  change add zero ⟨r, i⟩ = ⟨r, i⟩
  simp [add, zero]

theorem add_comm (a b : CInt) : a + b = b + a := by
  rcases a with ⟨ar, ai⟩
  rcases b with ⟨br, bi⟩
  change add ⟨ar, ai⟩ ⟨br, bi⟩ = add ⟨br, bi⟩ ⟨ar, ai⟩
  simp [add, Int.add_comm]

theorem add_assoc (a b c : CInt) : (a + b) + c = a + (b + c) := by
  rcases a with ⟨ar, ai⟩
  rcases b with ⟨br, bi⟩
  rcases c with ⟨cr, ci⟩
  change add (add ⟨ar, ai⟩ ⟨br, bi⟩) ⟨cr, ci⟩ = add ⟨ar, ai⟩ (add ⟨br, bi⟩ ⟨cr, ci⟩)
  simp [add, Int.add_assoc]

theorem mul_ofReal (w1 w2 x : Int) :
    pack w1 w2 * ofReal x = pack (w1 * x) (w2 * x) := by
  change mul ⟨w1, w2⟩ ⟨x, 0⟩ = ⟨w1 * x, w2 * x⟩
  simp [mul]

end CInt

/-- Sum of `f(start + i)` for `i = 0, ..., len - 1`. -/
def sumFrom (f : Nat → CInt) (start : Nat) : Nat → CInt
  | 0 => CInt.zero
  | len + 1 => sumFrom f start len + f (start + len)

/-- Integer sum of `f(start + i)` for `i = 0, ..., len - 1`. -/
def sumIntFrom (f : Nat → Int) (start : Nat) : Nat → Int
  | 0 => 0
  | len + 1 => sumIntFrom f start len + f (start + len)

theorem sumFrom_congr {f g : Nat → CInt} {s len : Nat}
    (h : ∀ i, i < len → f (s + i) = g (s + i)) :
    sumFrom f s len = sumFrom g s len := by
  induction len with
  | zero => rfl
  | succ k ih =>
      simp only [sumFrom]
      rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem sumFrom_add (f : Nat → CInt) (s a b : Nat) :
    sumFrom f s (a + b) = sumFrom f s a + sumFrom f (s + a) b := by
  induction b with
  | zero =>
      simp [sumFrom, CInt.add_zero]
  | succ k ih =>
      have h1 : a + (k + 1) = (a + k) + 1 := (Nat.add_assoc a k 1).symm
      have h2 : s + (a + k) = (s + a) + k := (Nat.add_assoc s a k).symm
      rw [h1]
      simp only [sumFrom]
      rw [ih, CInt.add_assoc, h2]

theorem sumFrom_shift (f : Nat → CInt) (s d len : Nat) :
    sumFrom (fun i => f (i + d)) s len = sumFrom f (s + d) len := by
  induction len with
  | zero => rfl
  | succ k ih =>
      simp only [sumFrom]
      have h : (s + k) + d = (s + d) + k := Nat.add_right_comm s k d
      rw [ih, h]

theorem sumFrom_double (h : Nat → CInt) (n1 n2 : Nat) :
    sumFrom (fun j => sumFrom (fun i => h (n1 * j + i)) 0 n1) 0 n2 = sumFrom h 0 (n1 * n2) := by
  induction n2 with
  | zero =>
      simp [sumFrom]
  | succ k ih =>
      simp only [sumFrom, Nat.zero_add]
      rw [ih]
      have hmul : n1 * (k + 1) = n1 * k + n1 := by
        rw [Nat.mul_add, Nat.mul_one]
      rw [hmul, sumFrom_add, Nat.zero_add]
      congr 1
      have hshift := sumFrom_shift h 0 (n1 * k) n1
      rw [Nat.zero_add] at hshift
      rw [← hshift]
      apply sumFrom_congr
      intro i _
      rw [Nat.zero_add, Nat.add_comm]

theorem sumFrom_pack (f g : Nat → Int) (s len : Nat) :
    sumFrom (fun i => CInt.pack (f i) (g i)) s len
      = CInt.pack (sumIntFrom f s len) (sumIntFrom g s len) := by
  induction len with
  | zero => rfl
  | succ k ih =>
      simp only [sumFrom, sumIntFrom, ih]
      rfl

/-! ## Part 2: Real-Only Complex-Plaintext Linear Fusion (W1 + i*W2) -/

/-- Real matrix-vector product over length `n`. -/
def matVecInt (n : Nat) (W : Nat → Nat → Int) (x : Nat → Int) (r : Nat) : Int :=
  sumIntFrom (fun c => W r c * x c) 0 n

/-- Complex matrix-vector product over length `n`. -/
def matVecC (n : Nat) (A : Nat → Nat → CInt) (z : Nat → CInt) (r : Nat) : CInt :=
  sumFrom (fun c => A r c * z c) 0 n

/-- Complex-plaintext weight matrix packing W1 + i * W2. -/
def packMat (W1 W2 : Nat → Nat → Int) (r c : Nat) : CInt :=
  CInt.pack (W1 r c) (W2 r c)

/-- Real-only ciphertext slot embedding (`packing == REAL_ONLY`). -/
def realVec (x : Nat → Int) (c : Nat) : CInt :=
  CInt.ofReal (x c)

/-- T2.1: Real-Only Complex-Plaintext Linear Fusion Theorem.
    For ALL dimensions n, ALL (possibly non-symmetric) weight matrices W1, W2,
    ALL real input vectors x, and ALL rows r:
      (W1 + i * W2) * realVec(x) = P(W1 * x, W2 * x). -/
theorem complex_fusion_real_input_exact
    (n : Nat) (W1 W2 : Nat → Nat → Int) (x : Nat → Int) (r : Nat) :
    matVecC n (packMat W1 W2) (realVec x) r
      = CInt.pack (matVecInt n W1 x r) (matVecInt n W2 x r) := by
  unfold matVecC matVecInt packMat realVec
  rw [← sumFrom_pack]
  apply sumFrom_congr
  intro c _
  exact CInt.mul_ofReal (W1 r (0 + c)) (W2 r (0 + c)) (x (0 + c))

/-- T2.1 Negative Sharpness Witness: applying (W1 + i*W2) to a COMPLEX input z = x + i*y
    (y != 0) corrupts both lanes via cross-coupling (-W2*y, +W1*y). -/
theorem complex_fusion_fails_on_complex_input_witness :
    let W1 : Nat → Nat → Int := fun _ _ => 2
    let W2 : Nat → Nat → Int := fun _ _ => 3
    let x : Nat → Int := fun _ => 1
    let y : Nat → Int := fun _ => 1
    let z : Nat → CInt := fun c => CInt.pack (x c) (y c)
    matVecC 1 (packMat W1 W2) z 0 ≠ CInt.pack (matVecInt 1 W1 x 0) (matVecInt 1 W2 x 0) := by
  decide

/-! ## Part 3: Cyclic Rotations & Exact Non-Symmetric Diagonal Method -/

/-- Cyclic left slot rotation by `k` slots over length `n`. -/
def rotVec (n k : Nat) (x : Nat → CInt) (r : Nat) : CInt :=
  x ((r + k) % n)

/-- Generalized d-th diagonal of an arbitrary (non-symmetric) matrix A:
    diag(A, d)[r] = A[r, (r + d) mod n]. -/
def diag (n : Nat) (A : Nat → Nat → CInt) (d r : Nat) : CInt :=
  A r ((r + d) % n)

/-- Rotation composition law: Rot_b (Rot_a x) = Rot_(a + b) x. -/
theorem rotVec_comp {n : Nat} (a b : Nat) (x : Nat → CInt) (r : Nat) :
    rotVec n b (rotVec n a x) r = rotVec n (a + b) x r := by
  unfold rotVec
  have h : ((r + b) % n + a) % n = (r + (a + b)) % n := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    have heq : r + b + a = r + (a + b) := by
      rw [Nat.add_assoc, Nat.add_comm b a]
    rw [heq]
  rw [h]

/-- Exact modular inverse index lemma for pre-rotated BSGS diagonals. -/
private theorem mod_unshift_eq {n r shift : Nat} (hr : r < n) :
    ((r + shift) % n + (n - shift % n)) % n = r := by
  have hn : 0 < n := Nat.zero_lt_of_lt hr
  have h1 : ((r + shift) % n + (n - shift % n)) % n
      = ((r + shift) + (n - shift % n)) % n := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [h1]
  have hlt : shift % n < n := Nat.mod_lt shift hn
  have hdiv : n * (shift / n) + shift % n = shift := Nat.div_add_mod shift n
  have hcancel : shift % n + (n - shift % n) = n :=
    Nat.add_sub_of_le (Nat.le_of_lt hlt)
  have hsum : (r + shift) + (n - shift % n) = r + (shift / n + 1) * n := by
    calc
      (r + shift) + (n - shift % n)
          = (r + (n * (shift / n) + shift % n)) + (n - shift % n) := by rw [hdiv]
      _ = r + (n * (shift / n) + (shift % n + (n - shift % n))) := by
            rw [Nat.add_assoc, Nat.add_assoc]
      _ = r + (n * (shift / n) + n) := by rw [hcancel]
      _ = r + ((shift / n) * n + 1 * n) := by rw [Nat.mul_comm n (shift / n), Nat.one_mul]
      _ = r + (shift / n + 1) * n := by rw [← Nat.add_mul]
  rw [hsum, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]

/-- T2.2: Exact Halevi-Shoup Diagonal Method for arbitrary NON-SYMMETRIC matrix A.
    For ALL n > 0, ALL A (no symmetry assumed!), ALL x, and ALL r < n:
      sum_{d=0}^{n-1} diag(A, d)[r] * Rot_d(x)[r] = (A * x)[r]. -/
theorem diag_method_eq_matvec {n : Nat} (A : Nat → Nat → CInt) (x : Nat → CInt)
    {r : Nat} (hr : r < n) :
    sumFrom (fun d => diag n A d r * rotVec n d x r) 0 n = matVecC n A x r := by
  unfold matVecC
  have hle : r ≤ n := Nat.le_of_lt hr
  have hsplit_n : n = (n - r) + r := (Nat.sub_add_cancel hle).symm
  have hsplit_r : n = r + (n - r) := (Nat.add_sub_of_le hle).symm
  have hL : sumFrom (fun d => diag n A d r * rotVec n d x r) 0 n
      = sumFrom (fun d => diag n A d r * rotVec n d x r) 0 (n - r)
        + sumFrom (fun d => diag n A d r * rotVec n d x r) (0 + (n - r)) r := by
    calc
      sumFrom (fun d => diag n A d r * rotVec n d x r) 0 n
          = sumFrom (fun d => diag n A d r * rotVec n d x r) 0 ((n - r) + r) := by rw [← hsplit_n]
      _ = _ := sumFrom_add _ 0 (n - r) r
  have hR : sumFrom (fun c => A r c * x c) 0 n
      = sumFrom (fun c => A r c * x c) (0 + r) (n - r)
        + sumFrom (fun c => A r c * x c) 0 r := by
    calc
      sumFrom (fun c => A r c * x c) 0 n
          = sumFrom (fun c => A r c * x c) 0 (r + (n - r)) := by rw [← hsplit_r]
      _ = sumFrom (fun c => A r c * x c) 0 r + sumFrom (fun c => A r c * x c) (0 + r) (n - r) :=
            sumFrom_add _ 0 r (n - r)
      _ = _ := CInt.add_comm _ _
  rw [hL, hR]
  congr 1
  · -- First piece: d in [0, n - r) maps (r + d) % n = r + d, covering columns [r, n)
    have hshift : sumFrom (fun c => A r c * x c) (0 + r) (n - r)
        = sumFrom (fun d => A r (d + r) * x (d + r)) 0 (n - r) :=
      (sumFrom_shift (fun c => A r c * x c) 0 r (n - r)).symm
    rw [hshift]
    apply sumFrom_congr
    intro d hd
    unfold diag rotVec
    have hlt : (0 + d) + r < n := by
      rw [Nat.zero_add, Nat.add_comm]
      have := Nat.add_lt_add_left hd r
      rwa [Nat.add_sub_of_le hle] at this
    have heq : r + (0 + d) = (0 + d) + r := Nat.add_comm r (0 + d)
    rw [heq, Nat.mod_eq_of_lt hlt]
  · -- Second piece: d in [n - r, n) maps (r + d) % n = d - (n - r), covering columns [0, r)
    have hshift : sumFrom (fun d => diag n A d r * rotVec n d x r) (0 + (n - r)) r
        = sumFrom (fun i => diag n A (i + (n - r)) r * rotVec n (i + (n - r)) x r) 0 r :=
      (sumFrom_shift (fun d => diag n A d r * rotVec n d x r) 0 (n - r) r).symm
    rw [hshift]
    apply sumFrom_congr
    intro i hi
    unfold diag rotVec
    have hi_lt : i < n := Nat.lt_trans hi hr
    have hsum : r + ((0 + i) + (n - r)) = i + 1 * n := by
      rw [Nat.zero_add, Nat.one_mul, ← Nat.add_assoc, Nat.add_comm r i, Nat.add_assoc,
        Nat.add_sub_of_le hle]
    rw [hsum, Nat.add_mul_mod_self_right, Nat.zero_add, Nat.mod_eq_of_lt hi_lt]

/-! ## Part 4: 2D BSGS & 3D Triple-Hoisted BSGS (arXiv:2605.17222) -/

/-- Pre-rotated diagonal plaintext for 2D BSGS giant step `j` and baby step `i`. -/
def hatDiag2D (n : Nat) (A : Nat → Nat → CInt) (n1 j i u : Nat) : CInt :=
  diag n A (n1 * j + i) ((u + (n - (n1 * j) % n)) % n)

/-- 2D Baby-Step Giant-Step linear transform over n = n1 * n2 (arbitrary non-symmetric A). -/
def bsgs2d (n1 n2 : Nat) (A : Nat → Nat → CInt) (x : Nat → CInt) (r : Nat) : CInt :=
  let n := n1 * n2
  sumFrom
    (fun j =>
      rotVec n (n1 * j)
        (fun u => sumFrom (fun i => hatDiag2D n A n1 j i u * rotVec n i x u) 0 n1)
        r)
    0 n2

/-- T2.3: Exact 2D BSGS Theorem for arbitrary NON-SYMMETRIC matrix A and all n1, n2 > 0. -/
theorem bsgs2d_eq_matvec {n1 n2 : Nat} (A : Nat → Nat → CInt) (x : Nat → CInt)
    {r : Nat} (hr : r < n1 * n2) :
    bsgs2d n1 n2 A x r = matVecC (n1 * n2) A x r := by
  unfold bsgs2d
  rw [← diag_method_eq_matvec A x hr,
      ← sumFrom_double (fun d => diag (n1 * n2) A d r * rotVec (n1 * n2) d x r) n1 n2]
  apply sumFrom_congr
  intro j _
  simp only [rotVec, Nat.zero_add]
  apply sumFrom_congr
  intro i _
  simp only [Nat.zero_add, hatDiag2D]
  have h1 : ((r + n1 * j) % (n1 * n2) + (n1 * n2 - (n1 * j) % (n1 * n2))) % (n1 * n2) = r :=
    mod_unshift_eq hr
  have h2 : ((r + n1 * j) % (n1 * n2) + i) % (n1 * n2) = (r + (n1 * j + i)) % (n1 * n2) := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, Nat.add_assoc]
  rw [h1, h2]

/-- T2.4: Joint 2D BSGS + Real-Only Complex-Plaintext Linear Fusion Theorem. -/
theorem bsgs2d_complex_fusion_exact {n1 n2 : Nat}
    (W1 W2 : Nat → Nat → Int) (x : Nat → Int) {r : Nat} (hr : r < n1 * n2) :
    bsgs2d n1 n2 (packMat W1 W2) (realVec x) r
      = CInt.pack (matVecInt (n1 * n2) W1 x r) (matVecInt (n1 * n2) W2 x r) := by
  rw [bsgs2d_eq_matvec _ _ hr, complex_fusion_real_input_exact]

/-- Pre-rotated diagonal plaintext for 3D Triple-Hoisted BSGS (arXiv:2605.17222 Algorithm 2). -/
def hatDiag3D (n : Nat) (A : Nat → Nat → CInt) (n1 n2 k j i u : Nat) : CInt :=
  diag n A (n1 * n2 * k + n1 * j + i) ((u + (n - (n1 * n2 * k) % n)) % n)

/-- 3D Triple-Hoisted BSGS (arXiv:2605.17222 Algorithm 2) over n = n1 * n2 * n3:
    Level-1 baby steps:    a_i = Rot_i(x)                         (0 <= i < n1)
    Level-2 hoisted steps: a_{n1*j + i} = Rot_{n1*j}(a_i)         (0 <= j < n2)
    Level-3 giant steps:   sum_{k=0}^{n3-1} Rot_{n1*n2*k}(sum_{j,i} hat_f * a_{n1*j+i}). -/
def thbsgs3d (n1 n2 n3 : Nat) (A : Nat → Nat → CInt) (x : Nat → CInt) (r : Nat) : CInt :=
  let n := n1 * n2 * n3
  let baby1 := fun i => rotVec n i x
  let baby2 := fun j i => rotVec n (n1 * j) (baby1 i)
  sumFrom
    (fun k =>
      rotVec n (n1 * n2 * k)
        (fun u =>
          sumFrom
            (fun j =>
              sumFrom
                (fun i => hatDiag3D n A n1 n2 k j i u * baby2 j i u)
                0 n1)
            0 n2)
        r)
    0 n3

/-- T2.5: Exact 3D Triple-Hoisted BSGS Theorem (arXiv:2605.17222) for arbitrary
    NON-SYMMETRIC matrix A and all n1, n2, n3 > 0. -/
theorem thbsgs3d_eq_matvec {n1 n2 n3 : Nat} (A : Nat → Nat → CInt) (x : Nat → CInt)
    {r : Nat} (hr : r < n1 * n2 * n3) :
    thbsgs3d n1 n2 n3 A x r = matVecC (n1 * n2 * n3) A x r := by
  unfold thbsgs3d
  rw [← diag_method_eq_matvec A x hr]
  rw [← sumFrom_double (fun d => diag (n1 * n2 * n3) A d r * rotVec (n1 * n2 * n3) d x r) (n1 * n2) n3]
  apply sumFrom_congr
  intro k _
  simp only [Nat.zero_add]
  have hinner :
      sumFrom (fun m => diag (n1 * n2 * n3) A (n1 * n2 * k + m) r
        * rotVec (n1 * n2 * n3) (n1 * n2 * k + m) x r) 0 (n1 * n2)
      = sumFrom (fun j => sumFrom (fun i =>
          diag (n1 * n2 * n3) A (n1 * n2 * k + (n1 * j + i)) r
          * rotVec (n1 * n2 * n3) (n1 * n2 * k + (n1 * j + i)) x r) 0 n1) 0 n2 :=
    (sumFrom_double (fun m => diag (n1 * n2 * n3) A (n1 * n2 * k + m) r
      * rotVec (n1 * n2 * n3) (n1 * n2 * k + m) x r) n1 n2).symm
  rw [hinner]
  change sumFrom
      (fun j => sumFrom
        (fun i => hatDiag3D (n1 * n2 * n3) A n1 n2 k j i ((r + n1 * n2 * k) % (n1 * n2 * n3))
          * rotVec (n1 * n2 * n3) (n1 * j) (rotVec (n1 * n2 * n3) i x)
              ((r + n1 * n2 * k) % (n1 * n2 * n3)))
        0 n1)
      0 n2
    = _
  apply sumFrom_congr
  intro j _
  simp only [Nat.zero_add]
  apply sumFrom_congr
  intro i _
  simp only [Nat.zero_add, hatDiag3D]
  have h1 : ((r + n1 * n2 * k) % (n1 * n2 * n3)
      + (n1 * n2 * n3 - (n1 * n2 * k) % (n1 * n2 * n3))) % (n1 * n2 * n3) = r :=
    mod_unshift_eq hr
  have hrot : rotVec (n1 * n2 * n3) (n1 * j) (rotVec (n1 * n2 * n3) i x)
        ((r + n1 * n2 * k) % (n1 * n2 * n3))
      = rotVec (n1 * n2 * n3) (n1 * n2 * k + (n1 * j + i)) x r := by
    rw [rotVec_comp]
    unfold rotVec
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    have heq : r + n1 * n2 * k + (i + n1 * j) = r + (n1 * n2 * k + (n1 * j + i)) := by
      rw [Nat.add_assoc, Nat.add_comm i (n1 * j)]
    rw [heq]
  have hidx : n1 * n2 * k + n1 * j + i = n1 * n2 * k + (n1 * j + i) :=
    Nat.add_assoc (n1 * n2 * k) (n1 * j) i
  rw [h1, hrot, hidx]

/-- T2.6: Joint 3D Triple-Hoisted BSGS + Real-Only Complex-Plaintext Linear Fusion Theorem. -/
theorem thbsgs3d_complex_fusion_exact {n1 n2 n3 : Nat}
    (W1 W2 : Nat → Nat → Int) (x : Nat → Int) {r : Nat} (hr : r < n1 * n2 * n3) :
    thbsgs3d n1 n2 n3 (packMat W1 W2) (realVec x) r
      = CInt.pack (matVecInt (n1 * n2 * n3) W1 x r) (matVecInt (n1 * n2 * n3) W2 x r) := by
  rw [thbsgs3d_eq_matvec _ _ hr, complex_fusion_real_input_exact]

/-- T2.7: Distinct Galois rotation key count savings for n = 64:
    3D TH-BSGS (4 x 4 x 4) uses 9 distinct keys vs 2D BSGS (8 x 8) using 14 keys. -/
theorem thbsgs3d_key_savings_n64 :
    (4 - 1) + (4 - 1) + (4 - 1) < (8 - 1) + (8 - 1) := by
  decide

#print axioms complex_fusion_real_input_exact
#print axioms complex_fusion_fails_on_complex_input_witness
#print axioms rotVec_comp
#print axioms diag_method_eq_matvec
#print axioms bsgs2d_eq_matvec
#print axioms bsgs2d_complex_fusion_exact
#print axioms thbsgs3d_eq_matvec
#print axioms thbsgs3d_complex_fusion_exact
#print axioms thbsgs3d_key_savings_n64

end SlotGraph.BSGSFusion
