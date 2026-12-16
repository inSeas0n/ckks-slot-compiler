/-
  neg_bsgs_nonsym_transpose_bug.lean — Failing Negative Control 6/7 (Theorem T2.2 / T2.3).
  MUST FAIL Lean 4.37.0 elaboration with rc = 1 (zero grind, zero sorry, valid syntax).

  Fault injected: uses transposed diagonal indexing A[(r + d) mod n, r] instead of
  A[r, (r + d) mod n] on a NON-SYMMETRIC 2x2 matrix A = [[1, 5], [2, 3]] (A != A^T).
-/

namespace SlotGraph.Neg.BsgsNonsymTransposeBug

def A : Nat → Nat → Int
  | 0, 0 => 1
  | 0, 1 => 5
  | 1, 0 => 2
  | 1, 1 => 3
  | _, _ => 0

def x : Nat → Int
  | 0 => 1
  | 1 => 10
  | _ => 0

def matVecRow0 : Int := A 0 0 * x 0 + A 0 1 * x 1

-- Buggy transposed diagonal formula: uses A[(r + d) % 2, r] instead of A[r, (r + d) % 2].
def buggyTransposedDiagRow0 : Int :=
  A ((0 + 0) % 2) 0 * x ((0 + 0) % 2) + A ((0 + 1) % 2) 0 * x ((0 + 1) % 2)

-- Deliberately false claim: transposed diagonal matches matVec on non-symmetric A (21 != 51).
theorem bsgs_nonsym_transpose_bug_must_fail :
    buggyTransposedDiagRow0 = matVecRow0 := by
  decide

end SlotGraph.Neg.BsgsNonsymTransposeBug
