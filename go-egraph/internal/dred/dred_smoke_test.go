package dred

import "testing"

func TestDRedCoreDiamondRetractionAndLeanCert(t *testing.T) {
	e := NewEngine(Config{
		PromoteThreshold:   16,
		DemoteThreshold:    8,
		CircuitBreakerFrac: 0.35,
		MaxTermDepth:       4,
	})
	a := e.InternConst(1, "a")
	b := e.InternConst(1, "b")
	c := e.InternConst(1, "c")
	fa := e.InternApp(2, a)
	fc := e.InternApp(2, c)

	e.ApplyFileEdits(nil, map[FileID]FileSnapshot{
		1: {Terms: []RawID{a, b, c, fa, fc}, Unions: []UnionPair{{a, b}, {b, c}}},
		2: {Unions: []UnionPair{{a, c}}},
	})
	if err := e.CheckInvariants(); err != nil {
		t.Fatalf("CheckInvariants before retract: %v", err)
	}

	e.Retract(2)
	if err := e.CheckInvariants(); err != nil {
		t.Fatalf("CheckInvariants after retract: %v", err)
	}
	if !e.Equivalent(fa, fc) {
		t.Fatalf("expected fa ~ fc via surviving path a ~ b ~ c")
	}

	dag, err := e.ExplainDAG(fa, fc)
	if err != nil {
		t.Fatalf("ExplainDAG failed: %v", err)
	}
	if err := e.ValidateProofDAG(dag); err != nil {
		t.Fatalf("ValidateProofDAG failed: %v", err)
	}
	src, err := EmitLeanProof(dag, LeanEmitOptions{
		Namespace:       "DRedCoreSmoke",
		TheoremName:     "fa_eq_fc_post_retract",
		RetractedAxioms: []string{"file_2_shortcut"},
	})
	if err != nil {
		t.Fatalf("EmitLeanProof failed: %v", err)
	}
	if _, err := VerifyLeanProof(src); err != nil {
		t.Fatalf("VerifyLeanProof failed: %v", err)
	}
}
