/-
  neg_level_underflow_schedule.lean — Failing Negative Control 7/7 (Theorem T3.4).
  MUST FAIL Lean 4.37.0 elaboration with rc = 1 (zero grind, zero sorry, valid syntax).

  Fault injected: claims a bootstrap-free 7-step multiplicative chain (total depth D = 7)
  is feasible starting from initial level L_0 = 5 (underflows to -2 without bootstrap).
-/

namespace SlotGraph.Neg.LevelUnderflowSchedule

/-- Decidable check that a level vector `ls` satisfies bootstrap-free depth-1 edges
    `ls[i+1] + 1 <= ls[i]` across a 7-step chain starting from `L0 = 5`. -/
def validNoBootDepth7 (l0 l1 l2 l3 l4 l5 l6 l7 : Nat) : Bool :=
  (l0 == 5) &&
  (l1 + 1 <= l0) &&
  (l2 + 1 <= l1) &&
  (l3 + 1 <= l2) &&
  (l4 + 1 <= l3) &&
  (l5 + 1 <= l4) &&
  (l6 + 1 <= l5) &&
  (l7 + 1 <= l6)

-- Deliberately false claim: starting at L0 = 5, there exists a non-underflowing depth-7 schedule
-- (attempts l0=5, l1=4, l2=3, l3=2, l4=1, l5=0, l6=0, l7=0 which fails at l6 + 1 <= l5).
theorem level_underflow_schedule_must_fail :
    validNoBootDepth7 5 4 3 2 1 0 0 0 = true := by
  decide

end SlotGraph.Neg.LevelUnderflowSchedule
