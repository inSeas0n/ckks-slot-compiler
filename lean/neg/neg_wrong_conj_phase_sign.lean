/-
  neg_wrong_conj_phase_sign.lean — Failing Negative Control 2/7 (Theorem T1.3 / T1.8).
  MUST FAIL Lean 4.37.0 elaboration with rc = 1 (zero grind, zero sorry, valid syntax).

  Fault injected: claims Conj(M) = +M instead of Conj(M) = -M^3 in Z[M]/(M^4 + 1).
-/

namespace SlotGraph.Neg.WrongConjPhaseSign

structure ZM4 where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
deriving DecidableEq

def M : ZM4 := ⟨0, 1, 0, 0⟩
def conj (a : ZM4) : ZM4 := ⟨a.c0, -a.c3, -a.c2, -a.c1⟩

-- Deliberately false claim: Conj(M) = +M (true value is -M^3 = ⟨0, 0, 0, -1⟩).
theorem wrong_conj_phase_sign_must_fail :
    conj M = M := by
  decide

end SlotGraph.Neg.WrongConjPhaseSign
