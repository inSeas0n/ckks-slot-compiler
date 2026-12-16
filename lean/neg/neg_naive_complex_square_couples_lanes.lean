/-
  neg_naive_complex_square_couples_lanes.lean — Failing Negative Control 4/7 (Theorem T1.10).
  MUST FAIL Lean 4.37.0 elaboration with rc = 1 (zero grind, zero sorry, valid syntax).

  Fault injected: claims direct complex squaring (x + i*y)^2 equals independent
  lane-wise squaring x^2 + i*y^2 without DSq phase cancellation.
-/

namespace SlotGraph.Neg.NaiveComplexSquareCouplesLanes

structure CInt where
  re : Int
  im : Int
deriving DecidableEq

def mul (a b : CInt) : CInt := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩

-- Deliberately false claim: (2 + 3i)^2 = 4 + 9i (actual value is -5 + 12i).
theorem naive_complex_square_must_fail :
    mul ⟨2, 3⟩ ⟨2, 3⟩ = ⟨2 * 2, 3 * 3⟩ := by
  decide

end SlotGraph.Neg.NaiveComplexSquareCouplesLanes
