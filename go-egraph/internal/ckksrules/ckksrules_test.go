package ckksrules

import (
	"strings"
	"sync"
	"testing"

	"github.com/inSeas0n/ckks-slot-compiler/go-egraph/internal/dred"
)

func buildSwiGLUCircuit() CircuitInput {
	return CircuitInput{
		Name:         "swiglu_tile_n64",
		MaxTermDepth: 8,
		Nodes: []CircuitNodeSpec{
			{Name: "x_real", Op: "InputReal", Packing: "REAL_ONLY"},
			{Name: "w_gate", Op: "Weight"},
			{Name: "w_up", Op: "Weight"},
			{Name: "c_shift", Op: "Const", Const: "half"},
			{Name: "k_even", Op: "RotStep", Const: "k2"},
			{Name: "k_odd", Op: "RotStep", Const: "k1"},
			{Name: "g_lin", Op: "MatVec", Args: []string{"w_gate", "x_real"}},
			{Name: "u_lin", Op: "MatVec", Args: []string{"w_up", "x_real"}},
			{Name: "paired_gu", Op: "Pair", Args: []string{"g_lin", "u_lin"}},
			{Name: "shifted_gu", Op: "AddDualConst", Args: []string{"paired_gu", "c_shift"}},
			{Name: "conj_shifted", Op: "Conj", Args: []string{"shifted_gu"}},
			{Name: "sq_gu", Op: "LaneSq", Args: []string{"paired_gu"}},
			{Name: "xprod_gu", Op: "CrossProdA", Args: []string{"paired_gu"}},
			{Name: "phase_gu", Op: "PhaseM", Args: []string{"paired_gu"}},
			{Name: "rot_even_m", Op: "RotEven", Args: []string{"k_even", "phase_gu"}},
			{Name: "rot_odd_m", Op: "RotOdd", Args: []string{"k_odd", "phase_gu"}},
			{Name: "conj_m", Op: "Conj", Args: []string{"phase_gu"}},
		},
		Roots: []string{"paired_gu", "conj_shifted", "sq_gu", "xprod_gu", "rot_even_m", "rot_odd_m", "conj_m"},
	}
}

func TestSwiGLUSaturationAndRewriteCoverage(t *testing.T) {
	comp := NewCompiler(8)
	if err := comp.LoadAndSaturate(buildSwiGLUCircuit()); err != nil {
		t.Fatalf("LoadAndSaturate failed: %v", err)
	}
	if err := comp.Engine().CheckInvariants(); err != nil {
		t.Fatalf("DRed-CC v2 invariants failed: %v", err)
	}
	if err := comp.CheckH3PackingSafety(); err != nil {
		t.Fatalf("H3 packing safety failed: %v", err)
	}

	// 1. Complex fusion + 2D BSGS + 3D TH-BSGS + SharedBaby2D all live in paired_gu's e-class!
	pairedID, _ := comp.RawIDOf("paired_gu")
	for _, wantOp := range []dred.OpID{OpMatVecComplex, OpBSGS2DComplex, OpTHBSGS3DComplex, OpSharedBaby2D} {
		if _, ok := comp.FindEquivalentByOp(pairedID, wantOp); !ok {
			t.Fatalf("expected %s in paired_gu e-class", OpName(wantOp))
		}
	}

	// 2. DSq and CrossProdB both fire AND share the SAME Conj(paired_gu) e-class!
	sqID, _ := comp.RawIDOf("sq_gu")
	dsqID, ok := comp.FindEquivalentByOp(sqID, OpDSq)
	if !ok {
		t.Fatalf("expected DSq in sq_gu e-class")
	}
	xpID, _ := comp.RawIDOf("xprod_gu")
	xpbID, ok := comp.FindEquivalentByOp(xpID, OpCrossProdB)
	if !ok {
		t.Fatalf("expected CrossProdB in xprod_gu e-class")
	}
	dsqTK, _ := comp.Engine().TermOf(dsqID)
	xpbTK, _ := comp.Engine().TermOf(xpbID)
	if !comp.Engine().Equivalent(dsqTK.Children[1], xpbTK.Children[1]) {
		t.Fatalf("expected DSq and CrossProdB to share Conj(paired_gu) e-class")
	}

	// 3. Conj(AddDualConst(z, c)) -> AddDualConstConj(Conj(z), c) [c*(1-i)]
	conjShiftedID, _ := comp.RawIDOf("conj_shifted")
	if _, ok := comp.FindEquivalentByOp(conjShiftedID, OpAddDualConstConj); !ok {
		t.Fatalf("expected AddDualConstConj in conj_shifted e-class")
	}

	// 4. PhaseM rotation parity: even keeps +PhaseM, odd inserts Neg(PhaseM(...))
	rotEvenID, _ := comp.RawIDOf("rot_even_m")
	if _, ok := comp.FindEquivalentByOp(rotEvenID, OpPhaseM); !ok {
		t.Fatalf("expected PhaseM in rot_even_m e-class")
	}
	if _, ok := comp.FindEquivalentByOp(rotEvenID, OpNeg); ok {
		t.Fatalf("unexpected Neg in even rotation rot_even_m e-class")
	}
	rotOddID, _ := comp.RawIDOf("rot_odd_m")
	if _, ok := comp.FindEquivalentByOp(rotOddID, OpNeg); !ok {
		t.Fatalf("expected Neg(PhaseM(RotOdd(...))) in rot_odd_m e-class")
	}

	// 5. Conj(PhaseM(z)) -> Neg(PhaseM3(Conj(z)))
	conjMID, _ := comp.RawIDOf("conj_m")
	negID, ok := comp.FindEquivalentByOp(conjMID, OpNeg)
	if !ok {
		t.Fatalf("expected Neg in conj_m e-class")
	}
	negTK, _ := comp.Engine().TermOf(negID)
	m3TK, _ := comp.Engine().TermOf(negTK.Children[0])
	if m3TK.Op != OpPhaseM3 {
		t.Fatalf("expected PhaseM3 under Neg for Conj(PhaseM), got %s", OpName(m3TK.Op))
	}
}

func TestH3RejectsComplexFusionOnComplexInput(t *testing.T) {
	// Negative control for H3: applying Pair(MatVec(W1, z), MatVec(W2, z)) to COMPLEX_DUAL input z
	// MUST NOT fire ComplexFusion (zero OpMatVecComplex / OpBSGS2DComplex / OpTHBSGS3DComplex terms!).
	in := CircuitInput{
		Name:         "h3_complex_input_neg_control",
		MaxTermDepth: 8,
		Nodes: []CircuitNodeSpec{
			{Name: "z_complex", Op: "InputComplex", Packing: "COMPLEX_DUAL"},
			{Name: "w1", Op: "Weight"},
			{Name: "w2", Op: "Weight"},
			{Name: "y1", Op: "MatVec", Args: []string{"w1", "z_complex"}},
			{Name: "y2", Op: "MatVec", Args: []string{"w2", "z_complex"}},
			{Name: "paired_bad", Op: "Pair", Args: []string{"y1", "y2"}},
		},
		Roots: []string{"paired_bad"},
	}

	comp := NewCompiler(8)
	if err := comp.LoadAndSaturate(in); err != nil {
		t.Fatalf("LoadAndSaturate failed: %v", err)
	}
	if err := comp.CheckH3PackingSafety(); err != nil {
		t.Fatalf("CheckH3PackingSafety failed: %v", err)
	}

	pairedID, _ := comp.RawIDOf("paired_bad")
	for _, forbidden := range []dred.OpID{OpMatVecComplex, OpBSGS2DComplex, OpTHBSGS3DComplex} {
		if _, found := comp.FindEquivalentByOp(pairedID, forbidden); found {
			t.Fatalf("H3 VIOLATION: %s fired on COMPLEX_DUAL input!", OpName(forbidden))
		}
	}
	// SharedBaby2D (real-slot baby-step sharing, no complex plaintext mixing) IS still legal!
	if _, found := comp.FindEquivalentByOp(pairedID, OpSharedBaby2D); !found {
		t.Fatalf("expected legal SharedBaby2D to still fire on complex input")
	}
}

func TestDRedDecrementalAblationsMatchFullRebuild(t *testing.T) {
	circuit := buildSwiGLUCircuit()
	for _, group := range []string{GroupComplexFusion, GroupCrossProd, GroupConjHoist, GroupTHBSGS3D} {
		t.Run("Retract_"+group, func(t *testing.T) {
			rep, err := BenchmarkDecrementalRetract(circuit, group)
			if err != nil {
				t.Fatalf("BenchmarkDecrementalRetract(%s) failed: %v", group, err)
			}
			if !rep.QuotientMatches {
				t.Fatalf("DRed-CC v2 decremental retraction for %s diverged from fresh rebuild", group)
			}
			if !rep.H3Safe {
				t.Fatalf("H3 packing safety violated after retracting %s", group)
			}
			if !rep.InvariantsClean {
				t.Fatalf("DRed-CC v2 invariants broken after retracting %s", group)
			}
			if rep.ENodesAfter >= rep.ENodesBefore {
				t.Fatalf("expected retracting %s to prune derived e-nodes (before=%d, after=%d)",
					group, rep.ENodesBefore, rep.ENodesAfter)
			}
		})
	}
}

func TestEmitAndVerifyLean437CertificatesLive(t *testing.T) {
	if _, err := dred.FindLeanBinary(); err != nil {
		t.Fatalf("lean binary required for Phase 0 T4 verification: %v", err)
	}

	comp := NewCompiler(8)
	if err := comp.LoadAndSaturate(buildSwiGLUCircuit()); err != nil {
		t.Fatalf("LoadAndSaturate failed: %v", err)
	}

	// 1. Certify ComplexFusion + THBSGS3DComplex equivalence in Lean 4.37.0!
	pairedID, _ := comp.RawIDOf("paired_gu")
	thID, ok := comp.FindEquivalentByOp(pairedID, OpTHBSGS3DComplex)
	if !ok {
		t.Fatalf("missing THBSGS3DComplex equivalent")
	}
	dag1, leanSrc1, err := comp.EmitProofCertificate(pairedID, thID, dred.LeanEmitOptions{
		Namespace:   "SlotGraphTestCert1",
		TheoremName: "paired_eq_thbsgs3d_complex",
	})
	if err != nil {
		t.Fatalf("EmitProofCertificate(1) failed: %v", err)
	}
	res1, err := dred.VerifyLeanProof(leanSrc1)
	if err != nil {
		t.Fatalf("VerifyLeanProof(1) failed: %v\nsource:\n%s", err, leanSrc1)
	}
	if len(res1.AxiomLines) == 0 || !strings.Contains(res1.AxiomLines[0], "does not depend on any axioms") {
		t.Fatalf("expected zero-axiom Lean certificate, got: %v", res1.AxiomLines)
	}

	// 2. Retract ComplexFusion decrementally via DRed-CC v2!
	//    The retracted THBSGS3DComplex term must become inactive/disconnected, while
	//    surviving CrossProd Form A == Form B MUST still emit a zero-ghost Lean certificate!
	if err := comp.RetractRuleGroup(GroupComplexFusion); err != nil {
		t.Fatalf("RetractRuleGroup failed: %v", err)
	}
	if _, err := comp.Engine().ExplainDAG(pairedID, thID); err == nil {
		t.Fatalf("expected retracted ComplexFusion proof ExplainDAG to fail, but it succeeded")
	}
	// Existing stale ProofDAG from before retraction MUST be rejected by ValidateProofDAG!
	if err := comp.Engine().ValidateProofDAG(dag1); err == nil {
		t.Fatalf("expected ValidateProofDAG to reject stale proof after retracting ComplexFusion")
	}

	xpID, _ := comp.RawIDOf("xprod_gu")
	xpbID, ok := comp.FindEquivalentByOp(xpID, OpCrossProdB)
	if !ok {
		t.Fatalf("expected surviving CrossProdB after retracting ComplexFusion")
	}
	_, leanSrc2, err := comp.EmitProofCertificate(xpID, xpbID, dred.LeanEmitOptions{
		Namespace:       "SlotGraphTestCert2",
		TheoremName:     "crossprod_survives_retract",
		RetractedAxioms: []string{GroupComplexFusion},
	})
	if err != nil {
		t.Fatalf("EmitProofCertificate(2) failed: %v", err)
	}
	res2, err := dred.VerifyLeanProof(leanSrc2)
	if err != nil {
		t.Fatalf("VerifyLeanProof(2) failed: %v\nsource:\n%s", err, leanSrc2)
	}
	if len(res2.AxiomLines) == 0 || !strings.Contains(res2.AxiomLines[0], "does not depend on any axioms") {
		t.Fatalf("expected zero-axiom post-retraction certificate, got: %v", res2.AxiomLines)
	}

	// 3. Negative mutation control: removing a surviving axiom hypothesis from emitted Lean proof
	//    MUST fail lean elaboration (exit code != 0)!
	mutated := strings.Replace(leanSrc2, "h_n0", "h_bogus_missing", 1)
	if mutated == leanSrc2 {
		t.Fatalf("mutation failed to alter certificate")
	}
	if _, err := dred.VerifyLeanProof(mutated); err == nil {
		t.Fatalf("expected mutated Lean certificate to fail verification, but it passed")
	}
}

func TestConcurrentReadOnlyQueriesRaceSafe(t *testing.T) {
	circuit := buildSwiGLUCircuit()
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			comp := NewCompiler(8)
			if err := comp.LoadAndSaturate(circuit); err != nil {
				errs <- err
				return
			}
			exp := comp.ExportEGraph()
			if exp.NumClasses == 0 || exp.NumENodes == 0 {
				errs <- dred.ErrInvalidProof
				return
			}
			if err := comp.RetractRuleGroup(GroupTHBSGS3D); err != nil {
				errs <- err
				return
			}
			if err := comp.Engine().CheckInvariants(); err != nil {
				errs <- err
				return
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent compiler error: %v", err)
	}
}
