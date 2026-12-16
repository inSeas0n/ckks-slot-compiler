/-
  neg_conj_dual_const_sign_bug.lean — Failing Negative Control 3/7 (Theorem T1.9).
  MUST FAIL Lean 4.37.0 elaboration with rc = 1 (zero grind, zero sorry, valid syntax).

  Fault injected: propagates Conj(z + c*(1+i)) as Conj(z) + c*(1+i) instead of
  Conj(z) + c*(1-i), corrupting the imaginary lane by -2c.
-/

namespace SlotGraph.Neg.ConjDualConstSignBug

structure CInt where
  re : Int
  im : Int
deriving DecidableEq

def add (a b : CInt) : CInt := ⟨a.re + b.re, a.im + b.im⟩
def conj (a : CInt) : CInt := ⟨a.re, -a.im⟩
def dualConst (c : Int) : CInt := ⟨c, c⟩

-- Deliberately false claim: conj(z + 1*(1+i)) = conj(z) + 1*(1+i) at z = 2 + 3i.
theorem conj_dual_const_sign_bug_must_fail :
    conj (add ⟨2, 3⟩ (dualConst 1)) = add (conj ⟨2, 3⟩) (dualConst 1) := by
  decide

end SlotGraph.Neg.ConjDualConstSignBug
