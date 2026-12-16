/-
  neg_missing_odd_rot_phase_flip.lean — Failing Negative Control 1/7 (Theorem T1.2).
  MUST FAIL Lean 4.37.0 elaboration with rc = 1 (zero grind, zero sorry, valid syntax).

  Fault injected: omits the (-1)^k sign flip when commuting odd rotation Rot_1 past
  M = X^(N/4) in Z[X]/(X^4 + 1) (claiming Rot_1(M * 1) = +M * Rot_1(1)).
-/

namespace SlotGraph.Neg.MissingOddRotPhaseFlip

def signedBit (q : Nat) : Int := if q % 2 == 0 then 1 else -1

def monoCoeff (N : Nat) (c : Int) (e : Nat) (idx : Nat) : Int :=
  if e % N == idx then c * signedBit (e / N) else 0

-- In Z[X]/(X^4 + 1), M = X^1, Rot_1(M) = X^5 = -X^1 (coeff of X^1 is -1, NOT +1).
theorem missing_odd_rot_phase_flip_must_fail :
    monoCoeff 4 1 (5 * 1) 1 = monoCoeff 4 1 1 1 := by
  decide

end SlotGraph.Neg.MissingOddRotPhaseFlip
