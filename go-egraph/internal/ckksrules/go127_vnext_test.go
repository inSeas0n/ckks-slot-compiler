package ckksrules

import (
	"fmt"
	"strings"
	"testing"

	"github.com/inSeas0n/ckks-slot-compiler/go-egraph/internal/dred"
)

func buildCyclicRotationRingCircuit(nChains, ringMod int) CircuitInput {
	nodes := make([]CircuitNodeSpec, 0, ringMod+nChains*5)
	for k := 0; k < ringMod; k++ {
		nodes = append(nodes, CircuitNodeSpec{
			Name:  fmt.Sprintf("k_%d", k),
			Op:    "RotStep",
			Const: fmt.Sprintf("step_%d", k),
		})
	}
	composes := make([]RotComposeSpec, 0, ringMod*ringMod)
	for a := 0; a < ringMod; a++ {
		for b := 0; b < ringMod; b++ {
			composes = append(composes, RotComposeSpec{
				StepA:   fmt.Sprintf("k_%d", a),
				StepB:   fmt.Sprintf("k_%d", b),
				StepSum: fmt.Sprintf("k_%d", (a+b)%ringMod),
			})
		}
	}
	roots := make([]string, 0, nChains)
	for c := 0; c < nChains; c++ {
		inName := fmt.Sprintf("x_%d", c)
		nodes = append(nodes, CircuitNodeSpec{Name: inName, Op: "InputReal", Packing: "REAL_ONLY"})
		pmName := fmt.Sprintf("pm_%d", c)
		nodes = append(nodes, CircuitNodeSpec{Name: pmName, Op: "PhaseM", Args: []string{inName}})
		r1 := fmt.Sprintf("rot1_%d", c)
		r2 := fmt.Sprintf("rot2_%d", c)
		k1 := fmt.Sprintf("k_%d", (c*2)%ringMod)
		k2 := fmt.Sprintf("k_%d", (c*3+1)%ringMod)
		nodes = append(nodes,
			CircuitNodeSpec{Name: r1, Op: "RotEven", Args: []string{k1, pmName}},
			CircuitNodeSpec{Name: r2, Op: "RotEven", Args: []string{k2, r1}},
		)
		roots = append(roots, r2)
	}
	return CircuitInput{
		Name:         fmt.Sprintf("rot_ring_%dx%d", nChains, ringMod),
		MaxTermDepth: 6,
		Nodes:        nodes,
		RotComposes:  composes,
		Roots:        roots,
	}
}

func buildMultiLayerSwiGLUFusionCircuit(nHeads int) CircuitInput {
	nodes := []CircuitNodeSpec{
		{Name: "c_half", Op: "Const", Const: "half"},
		{Name: "k_even", Op: "RotStep", Const: "k2"},
		{Name: "k_odd", Op: "RotStep", Const: "k1"},
	}
	roots := make([]string, 0, nHeads*2)
	for h := 0; h < nHeads; h++ {
		xName := fmt.Sprintf("x_%d", h)
		if h%8 == 7 {
			// Negative control head for H3 packing safety: COMPLEX_DUAL must NEVER fire ComplexFusion.
			nodes = append(nodes, CircuitNodeSpec{Name: xName, Op: "InputComplex", Packing: "COMPLEX_DUAL"})
		} else {
			nodes = append(nodes, CircuitNodeSpec{Name: xName, Op: "InputReal", Packing: "REAL_ONLY"})
		}
		wg := fmt.Sprintf("wg_%d", h)
		wu := fmt.Sprintf("wu_%d", h)
		g := fmt.Sprintf("g_%d", h)
		u := fmt.Sprintf("u_%d", h)
		p := fmt.Sprintf("pair_%d", h)
		sh := fmt.Sprintf("sh_%d", h)
		cj := fmt.Sprintf("conj_%d", h)
		sq := fmt.Sprintf("sq_%d", h)
		xp := fmt.Sprintf("xp_%d", h)
		nodes = append(nodes,
			CircuitNodeSpec{Name: wg, Op: "Weight"},
			CircuitNodeSpec{Name: wu, Op: "Weight"},
			CircuitNodeSpec{Name: g, Op: "MatVec", Args: []string{wg, xName}},
			CircuitNodeSpec{Name: u, Op: "MatVec", Args: []string{wu, xName}},
			CircuitNodeSpec{Name: p, Op: "Pair", Args: []string{g, u}},
			CircuitNodeSpec{Name: sh, Op: "AddDualConst", Args: []string{p, "c_half"}},
			CircuitNodeSpec{Name: cj, Op: "Conj", Args: []string{sh}},
			CircuitNodeSpec{Name: sq, Op: "LaneSq", Args: []string{p}},
			CircuitNodeSpec{Name: xp, Op: "CrossProdA", Args: []string{p}},
		)
		roots = append(roots, p, cj)
	}
	return CircuitInput{
		Name:         fmt.Sprintf("swiglu_multihead_%d", nHeads),
		MaxTermDepth: 8,
		Nodes:        nodes,
		Roots:        roots,
	}
}

func TestGo127VNextCKKSParityAndLeanCerts(t *testing.T) {
	// 1. Cyclic rotation ring parity + decremental retraction vs fresh rebuild.
	ring := buildCyclicRotationRingCircuit(10, 8)
	repRing, err := BenchmarkDecrementalRetract(ring, GroupGaloisPhase)
	if err != nil {
		t.Fatalf("ring BenchmarkDecrementalRetract failed: %v", err)
	}
	if !repRing.QuotientMatches || !repRing.H3Safe || !repRing.InvariantsClean {
		t.Fatalf("ring retract parity failed: %+v", repRing)
	}
	if repRing.ENodesAfter >= repRing.ENodesBefore {
		t.Fatalf("expected GaloisPhase retraction to prune derived nodes: before=%d after=%d",
			repRing.ENodesBefore, repRing.ENodesAfter)
	}

	// 2. Multi-head SwiGLU diamond parity + H3 safety + restore + live Lean 4.37.0 cert.
	swiglu := buildMultiLayerSwiGLUFusionCircuit(24)
	repSwiGLU, err := BenchmarkDecrementalRetract(swiglu, GroupComplexFusion)
	if err != nil {
		t.Fatalf("swiglu BenchmarkDecrementalRetract failed: %v", err)
	}
	if !repSwiGLU.QuotientMatches || !repSwiGLU.H3Safe || !repSwiGLU.InvariantsClean {
		t.Fatalf("swiglu retract parity failed: %+v", repSwiGLU)
	}

	comp := NewCompiler(8)
	if err := comp.LoadAndSaturate(swiglu); err != nil {
		t.Fatalf("LoadAndSaturate failed: %v", err)
	}
	// Verify H3: REAL_ONLY head 0 gets ComplexFusion; COMPLEX_DUAL head 7 gets SharedBaby2D only.
	p0, _ := comp.RawIDOf("pair_0")
	th0, ok := comp.FindEquivalentByOp(p0, OpTHBSGS3DComplex)
	if !ok {
		t.Fatalf("expected THBSGS3DComplex on REAL_ONLY head 0")
	}
	p7, _ := comp.RawIDOf("pair_7")
	if _, bad := comp.FindEquivalentByOp(p7, OpMatVecComplex); bad {
		t.Fatalf("H3 violation: MatVecComplex fired on COMPLEX_DUAL head 7")
	}
	if _, ok := comp.FindEquivalentByOp(p7, OpSharedBaby2D); !ok {
		t.Fatalf("expected SharedBaby2D on COMPLEX_DUAL head 7")
	}

	// Retract + Restore round-trip preserves exact equivalence & zero-axiom Lean proof emission!
	if err := comp.RetractRuleGroup(GroupComplexFusion); err != nil {
		t.Fatalf("RetractRuleGroup failed: %v", err)
	}
	if err := comp.RestoreRuleGroup(GroupComplexFusion); err != nil {
		t.Fatalf("RestoreRuleGroup failed: %v", err)
	}
	if err := comp.Engine().CheckInvariants(); err != nil {
		t.Fatalf("invariants failed after restore: %v", err)
	}
	th0Restored, ok := comp.FindEquivalentByOp(p0, OpTHBSGS3DComplex)
	if !ok || th0Restored != th0 {
		t.Fatalf("restored THBSGS3DComplex mismatch: got=(%d,%v) want=%d", th0Restored, ok, th0)
	}
	if _, err := dred.FindLeanBinary(); err == nil {
		_, leanSrc, err := comp.EmitProofCertificate(p0, th0Restored, dred.LeanEmitOptions{
			Namespace:   "SlotGraphVNextCert",
			TheoremName: "head0_restored_thbsgs3d_complex",
		})
		if err != nil {
			t.Fatalf("EmitProofCertificate failed: %v", err)
		}
		res, err := dred.VerifyLeanProof(leanSrc)
		if err != nil {
			t.Fatalf("VerifyLeanProof failed: %v", err)
		}
		if len(res.AxiomLines) == 0 || !strings.Contains(res.AxiomLines[0], "does not depend on any axioms") {
			t.Fatalf("expected zero-axiom Lean certificate, got: %v", res.AxiomLines)
		}
	}
}

func BenchmarkCKKS_CyclicRotationRingSaturateRetract(b *testing.B) {
	ring := buildCyclicRotationRingCircuit(16, 12)
	comp := NewCompiler(6)
	if err := comp.LoadAndSaturate(ring); err != nil {
		b.Fatalf("LoadAndSaturate failed: %v", err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if err := comp.RetractRuleGroup(GroupGaloisPhase); err != nil {
			b.Fatalf("retract: %v", err)
		}
		if err := comp.RestoreRuleGroup(GroupGaloisPhase); err != nil {
			b.Fatalf("restore: %v", err)
		}
	}
}

func BenchmarkCKKS_ComplexFusionDiamondSaturateRetract(b *testing.B) {
	swiglu := buildMultiLayerSwiGLUFusionCircuit(48)
	comp := NewCompiler(8)
	if err := comp.LoadAndSaturate(swiglu); err != nil {
		b.Fatalf("LoadAndSaturate failed: %v", err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if err := comp.RetractRuleGroup(GroupComplexFusion); err != nil {
			b.Fatalf("retract: %v", err)
		}
		if err := comp.RestoreRuleGroup(GroupComplexFusion); err != nil {
			b.Fatalf("restore: %v", err)
		}
	}
}

func BenchmarkCKKS_FullLoadAndSaturateSwiGLU48(b *testing.B) {
	swiglu := buildMultiLayerSwiGLUFusionCircuit(48)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		comp := NewCompiler(8)
		if err := comp.LoadAndSaturate(swiglu); err != nil {
			b.Fatalf("LoadAndSaturate: %v", err)
		}
	}
}
