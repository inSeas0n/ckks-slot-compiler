/-
  neg_complex_fusion_on_complex_input.lean — Failing Negative Control 5/7 (Theorems T2.1 & T3.1 / H3).
  MUST FAIL Lean 4.37.0 elaboration with rc = 1 (zero grind, zero sorry, valid syntax).

  Fault injected: applies complex-plaintext linear fusion (W1 + i*W2) to a COMPLEX_DUAL
  ciphertext z = x + i*y (y != 0), claiming independent output P(W1*x, W2*x).
-/

namespace SlotGraph.Neg.ComplexFusionOnComplexInput

structure CInt where
  re : Int
  im : Int
deriving DecidableEq

def mul (a b : CInt) : CInt := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩

-- Deliberately false claim: (2 + 3i) * (1 + 1i) = (2*1) + i*(3*1) (actual is -1 + 5i).
theorem complex_fusion_on_complex_input_must_fail :
    mul ⟨2, 3⟩ ⟨1, 1⟩ = ⟨2 * 1, 3 * 1⟩ := by
  decide

end SlotGraph.Neg.ComplexFusionOnComplexInput
