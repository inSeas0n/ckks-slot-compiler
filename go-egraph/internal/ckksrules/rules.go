package ckksrules

import (
	"fmt"
	"slices"

	"github.com/inSeas0n/ckks-slot-compiler/go-egraph/internal/dred"
)

// Typed CKKS SlotGraph Operator IDs (all arities <= dred.MaxTermArity = 4).
const (
	OpGroupTok dred.OpID = 1 // arity 0: singleton rule-group token

	// Arity-0 atoms / leaves
	OpInputReal    dred.OpID = 10 // real-only ciphertext input (packing = REAL_ONLY)
	OpInputComplex dred.OpID = 11 // complex dual-lane ciphertext input (packing = COMPLEX_DUAL)
	OpWeight       dred.OpID = 12 // real weight matrix / vector plaintext
	OpConst        dred.OpID = 13 // scalar constant c
	OpRotStep      dred.OpID = 14 // rotation offset k
	OpLayoutTag    dred.OpID = 15 // slot layout tag (ROW, COL, DIAG, BICYCLIC, DUP)

	// Algebraic & Galois-Phase operators
	OpAdd              dred.OpID = 20 // arity 2: a + b
	OpSub              dred.OpID = 21 // arity 2: a - b
	OpNeg              dred.OpID = 22 // arity 1: -a
	OpPMultReal        dred.OpID = 23 // arity 2: w * x (real plaintext scale)
	OpAddDualConst     dred.OpID = 24 // arity 2: x + c*(1 + i)
	OpAddDualConstConj dred.OpID = 25 // arity 2: x + c*(1 - i)
	OpConj             dred.OpID = 26 // arity 1: Conj(x) = sigma_{-1}(x)
	OpRotEven          dred.OpID = 27 // arity 2: Rot_k(x), k even
	OpRotOdd           dred.OpID = 28 // arity 2: Rot_k(x), k odd (flips sign across M = X^{N/4})
	OpPhaseM           dred.OpID = 29 // arity 1: M * x (0-level cyclic signed shift)
	OpPhaseM3          dred.OpID = 30 // arity 1: M^3 * x (0-level cyclic signed shift)

	// Dual-Lane Nonlinear & Cross-Lane operators
	OpLaneSq                dred.OpID = 40 // arity 1: independent lane-wise square x^2 + i*y^2
	OpDSq                   dred.OpID = 41 // arity 2: DSq(z, Conj(z)) = 4*(x^2 + i*y^2) [1 HMult]
	OpCrossProdA            dred.OpID = 42 // arity 1: Form A: -M^2*(z^2 - Conj(z^2)) [1 HMult + 1 Conj]
	OpCrossProdB            dred.OpID = 43 // arity 2: Form B: -M^2*(z+Conj(z))*(z-Conj(z)) [1 HMult, shares Conj(z)]
	OpChebyshevDual         dred.OpID = 44 // arity 2: dual-lane Chebyshev polynomial(z, deg)
	OpChebyshevDualSharedSq dred.OpID = 45 // arity 2: shared-DSq Chebyshev(z, DSq(z, Conj(z)))
	OpEvalModStep           dred.OpID = 46 // arity 1: EvalMod double-angle step(z)
	OpEvalModDualStep       dred.OpID = 47 // arity 2: dual-lane EvalMod double-angle(z, DSq(z, Conj(z)))

	// Matrix Packing, Linear Fusion & Hoisted BSGS operators
	OpMatVec          dred.OpID = 50 // arity 2: MatVec(W, x)
	OpPair            dred.OpID = 51 // arity 2: Pair(y1, y2) -> P(y1, y2) = y1 + i*y2
	OpPairWeights     dred.OpID = 52 // arity 2: PairWeights(W1, W2) = W1 + i*W2
	OpMatVecComplex   dred.OpID = 53 // arity 2: MatVecComplex(W1+i*W2, x_real) [H3: strictly REAL_ONLY x]
	OpBSGS2D          dred.OpID = 54 // arity 2: 2D BSGS(W, x)
	OpBSGS2DComplex   dred.OpID = 55 // arity 2: 2D BSGS with complex fusion(W12, x_real)
	OpSharedBaby2D    dred.OpID = 56 // arity 3: SharedBaby2D(W1, W2, x) shared baby-step hoisting
	OpTHBSGS3D        dred.OpID = 57 // arity 2: 3D Triple-Hoisted BSGS(W, x) [arXiv:2605.17222]
	OpTHBSGS3DComplex dred.OpID = 58 // arity 2: 3D TH-BSGS with complex fusion(W12, x_real)
	OpApplyRoll       dred.OpID = 59 // arity 3: ApplyRoll(srcLayout, dstLayout, x)
	OpBootstrap       dred.OpID = 60 // arity 1: CKKS Refresh/Bootstrap(x)
)

// OpInfo describes operator metadata for JSON serialization and validation.
type OpInfo struct {
	ID    dred.OpID
	Name  string
	Arity uint8
}

var allOps = []OpInfo{
	{OpGroupTok, "GroupTok", 0},
	{OpInputReal, "InputReal", 0},
	{OpInputComplex, "InputComplex", 0},
	{OpWeight, "Weight", 0},
	{OpConst, "Const", 0},
	{OpRotStep, "RotStep", 0},
	{OpLayoutTag, "LayoutTag", 0},
	{OpAdd, "Add", 2},
	{OpSub, "Sub", 2},
	{OpNeg, "Neg", 1},
	{OpPMultReal, "PMultReal", 2},
	{OpAddDualConst, "AddDualConst", 2},
	{OpAddDualConstConj, "AddDualConstConj", 2},
	{OpConj, "Conj", 1},
	{OpRotEven, "RotEven", 2},
	{OpRotOdd, "RotOdd", 2},
	{OpPhaseM, "PhaseM", 1},
	{OpPhaseM3, "PhaseM3", 1},
	{OpLaneSq, "LaneSq", 1},
	{OpDSq, "DSq", 2},
	{OpCrossProdA, "CrossProdA", 1},
	{OpCrossProdB, "CrossProdB", 2},
	{OpChebyshevDual, "ChebyshevDual", 2},
	{OpChebyshevDualSharedSq, "ChebyshevDualSharedSq", 2},
	{OpEvalModStep, "EvalModStep", 1},
	{OpEvalModDualStep, "EvalModDualStep", 2},
	{OpMatVec, "MatVec", 2},
	{OpPair, "Pair", 2},
	{OpPairWeights, "PairWeights", 2},
	{OpMatVecComplex, "MatVecComplex", 2},
	{OpBSGS2D, "BSGS2D", 2},
	{OpBSGS2DComplex, "BSGS2DComplex", 2},
	{OpSharedBaby2D, "SharedBaby2D", 3},
	{OpTHBSGS3D, "THBSGS3D", 2},
	{OpTHBSGS3DComplex, "THBSGS3DComplex", 2},
	{OpApplyRoll, "ApplyRoll", 3},
	{OpBootstrap, "Bootstrap", 1},
}

var opByName map[string]OpInfo
var opByID map[dred.OpID]OpInfo

func init() {
	opByName = make(map[string]OpInfo, len(allOps))
	opByID = make(map[dred.OpID]OpInfo, len(allOps))
	for _, info := range allOps {
		opByName[info.Name] = info
		opByID[info.ID] = info
	}
}

// LookupOpByName returns the OpInfo for a canonical SlotGraph operator name.
func LookupOpByName(name string) (OpInfo, bool) {
	info, ok := opByName[name]
	return info, ok
}

// OpName returns the human-readable name for an OpID.
func OpName(id dred.OpID) string {
	if info, ok := opByID[id]; ok {
		return info.Name
	}
	return fmt.Sprintf("Op_%d", id)
}

// Relational fact IDs for typed SlotGraph invariants and rule-group activation.
const (
	RelRuleGroup     dred.RelID = 1 // RelRuleGroup(tok) with Tag = groupTag
	RelIsRealOnly    dred.RelID = 2 // RelIsRealOnly(x): H3 static guard — x has zero imaginary lane
	RelIsComplexDual dred.RelID = 3 // RelIsComplexDual(z): z carries dual real+imag lanes
	RelRotCompose    dred.RelID = 4 // RelRotCompose(stepA, stepB, stepSum): (a+b) mod S
)

// Immutable attribute keys (NodeAttr) enforcing static metadata.
const (
	AttrPacking uint8 = 1 // 1 = REAL_ONLY, 2 = COMPLEX_DUAL
)

const (
	PackingUnknown     uint32 = 0
	PackingRealOnly    uint32 = 1
	PackingComplexDual uint32 = 2
)

// Lattice IDs for monotone e-class metadata propagation.
const (
	LatPacking dred.LatID = 0
)

const (
	LatBitRealOnly    uint64 = 1 << 0
	LatBitComplexDual uint64 = 1 << 1
)

// RuleGroup identifies a toggleable rewrite pack backed by a dedicated DRed-CC v2 FileID.
type RuleGroup struct {
	Name   string
	Tag    uint32
	FileID dred.FileID
}

const (
	BaseCircuitFileID dred.FileID = 1
	GroupBaseFileID   dred.FileID = 1000
)

// Canonical SlotGraph rewrite rule groups (directly addressable for DRed-CC v2 Retract ablations).
const (
	GroupGaloisPhase   = "GaloisPhase"
	GroupConjHoist     = "ConjHoist"
	GroupDualLaneNL    = "DualLaneNL"
	GroupCrossProd     = "CrossProd"
	GroupComplexFusion = "ComplexFusion"
	GroupBSGS          = "BSGS"
	GroupTHBSGS3D      = "THBSGS3D"
)

var allRuleGroups = []RuleGroup{
	{Name: GroupGaloisPhase, Tag: 1, FileID: GroupBaseFileID + 1},
	{Name: GroupConjHoist, Tag: 2, FileID: GroupBaseFileID + 2},
	{Name: GroupDualLaneNL, Tag: 3, FileID: GroupBaseFileID + 3},
	{Name: GroupCrossProd, Tag: 4, FileID: GroupBaseFileID + 4},
	{Name: GroupComplexFusion, Tag: 5, FileID: GroupBaseFileID + 5},
	{Name: GroupBSGS, Tag: 6, FileID: GroupBaseFileID + 6},
	{Name: GroupTHBSGS3D, Tag: 7, FileID: GroupBaseFileID + 7},
}

// AllRuleGroups returns a copy of the ordered list of all SlotGraph rule groups.
func AllRuleGroups() []RuleGroup {
	return slices.Clone(allRuleGroups)
}

// LookupRuleGroup finds a RuleGroup by canonical name.
func LookupRuleGroup(name string) (RuleGroup, bool) {
	for _, g := range allRuleGroups {
		if g.Name == name {
			return g, true
		}
	}
	return RuleGroup{}, false
}

// Helper constructors for concise, readable rule specifications.
const tokVar uint8 = 15

func groupAtom(tag uint32) dred.BodyAtom {
	return dred.BodyAtom{
		Kind:     dred.AtomRel,
		Rel:      RelRuleGroup,
		Arity:    1,
		Vars:     [dred.MaxTermArity + 1]uint8{tokVar},
		Tag:      tag,
		MatchTag: true,
	}
}

func rel1(rel dred.RelID, v0 uint8) dred.BodyAtom {
	return dred.BodyAtom{
		Kind:  dred.AtomRel,
		Rel:   rel,
		Arity: 1,
		Vars:  [dred.MaxTermArity + 1]uint8{v0},
	}
}

func term1(op dred.OpID, res, a0 uint8) dred.BodyAtom {
	return dred.BodyAtom{
		Kind:  dred.AtomTerm,
		Op:    op,
		Arity: 1,
		Vars:  [dred.MaxTermArity + 1]uint8{res, a0},
	}
}

func term2(op dred.OpID, res, a0, a1 uint8) dred.BodyAtom {
	return dred.BodyAtom{
		Kind:  dred.AtomTerm,
		Op:    op,
		Arity: 2,
		Vars:  [dred.MaxTermArity + 1]uint8{res, a0, a1},
	}
}

func skolem1(op dred.OpID, out, a0 uint8) dred.HeadAction {
	return dred.HeadAction{
		Kind:  dred.ActionSkolem,
		Op:    op,
		Arity: 1,
		Vars:  [dred.MaxTermArity + 1]uint8{out, a0},
	}
}

func skolem2(op dred.OpID, out, a0, a1 uint8) dred.HeadAction {
	return dred.HeadAction{
		Kind:  dred.ActionSkolem,
		Op:    op,
		Arity: 2,
		Vars:  [dred.MaxTermArity + 1]uint8{out, a0, a1},
	}
}

func skolem3(op dred.OpID, out, a0, a1, a2 uint8) dred.HeadAction {
	return dred.HeadAction{
		Kind:  dred.ActionSkolem,
		Op:    op,
		Arity: 3,
		Vars:  [dred.MaxTermArity + 1]uint8{out, a0, a1, a2},
	}
}

func unionAction(a, b uint8) dred.HeadAction {
	return dred.HeadAction{
		Kind: dred.ActionUnion,
		Vars: [dred.MaxTermArity + 1]uint8{a, b},
	}
}

func fact1(rel dred.RelID, v0 uint8) dred.HeadAction {
	return dred.HeadAction{
		Kind:  dred.ActionFact,
		Rel:   rel,
		Arity: 1,
		Vars:  [dred.MaxTermArity + 1]uint8{v0},
	}
}

func latAction(v0 uint8, bits uint64) dred.HeadAction {
	return dred.HeadAction{
		Kind: dred.ActionLat,
		Lat:  LatPacking,
		Vars: [dred.MaxTermArity + 1]uint8{v0},
		Bits: bits,
	}
}

// RegisterAllRules installs the complete typed SlotGraph CKKS rewrite system on a DRed-CC v2 Engine.
func RegisterAllRules(e *dred.Engine) {
	// -------------------------------------------------------------------------
	// 0. Always-on static typing propagation rules (H3 fail-closed packing lattice)
	//    Strictly preserves REAL_ONLY through real-preserving ops; NEVER lifts COMPLEX_DUAL to REAL_ONLY.
	// -------------------------------------------------------------------------
	e.AddRule(dred.Rule{
		Name: "type_real_pmult",
		Body: []dred.BodyAtom{
			term2(OpPMultReal, 0, 1, 2),
			rel1(RelIsRealOnly, 2),
		},
		Actions: []dred.HeadAction{
			fact1(RelIsRealOnly, 0),
			latAction(0, LatBitRealOnly),
		},
	})
	e.AddRule(dred.Rule{
		Name: "type_real_add",
		Body: []dred.BodyAtom{
			term2(OpAdd, 0, 1, 2),
			rel1(RelIsRealOnly, 1),
			rel1(RelIsRealOnly, 2),
		},
		Actions: []dred.HeadAction{
			fact1(RelIsRealOnly, 0),
			latAction(0, LatBitRealOnly),
		},
	})
	e.AddRule(dred.Rule{
		Name: "type_real_matvec",
		Body: []dred.BodyAtom{
			term2(OpMatVec, 0, 1, 2),
			rel1(RelIsRealOnly, 2),
		},
		Actions: []dred.HeadAction{
			fact1(RelIsRealOnly, 0),
			latAction(0, LatBitRealOnly),
		},
	})
	e.AddRule(dred.Rule{
		Name: "type_real_crossprod_a",
		Body: []dred.BodyAtom{
			term1(OpCrossProdA, 0, 1),
			rel1(RelIsComplexDual, 1),
		},
		Actions: []dred.HeadAction{
			fact1(RelIsRealOnly, 0),
			latAction(0, LatBitRealOnly),
		},
	})
	e.AddRule(dred.Rule{
		Name: "type_real_crossprod_b",
		Body: []dred.BodyAtom{
			term2(OpCrossProdB, 0, 1, 2),
			rel1(RelIsComplexDual, 1),
		},
		Actions: []dred.HeadAction{
			fact1(RelIsRealOnly, 0),
			latAction(0, LatBitRealOnly),
		},
	})
	e.AddRule(dred.Rule{
		Name: "type_complex_pair",
		Body: []dred.BodyAtom{
			term2(OpPair, 0, 1, 2),
		},
		Actions: []dred.HeadAction{
			fact1(RelIsComplexDual, 0),
			latAction(0, LatBitComplexDual),
		},
	})
	e.AddRule(dred.Rule{
		Name: "type_complex_matvec_complex",
		Body: []dred.BodyAtom{
			term2(OpMatVecComplex, 0, 1, 2),
		},
		Actions: []dred.HeadAction{
			fact1(RelIsComplexDual, 0),
			latAction(0, LatBitComplexDual),
		},
	})
	e.AddRule(dred.Rule{
		Name: "type_complex_dsq",
		Body: []dred.BodyAtom{
			term2(OpDSq, 0, 1, 2),
		},
		Actions: []dred.HeadAction{
			fact1(RelIsComplexDual, 0),
			latAction(0, LatBitComplexDual),
		},
	})
	e.AddRule(dred.Rule{
		Name: "type_complex_lanesq",
		Body: []dred.BodyAtom{
			term1(OpLaneSq, 0, 1),
			rel1(RelIsComplexDual, 1),
		},
		Actions: []dred.HeadAction{
			fact1(RelIsComplexDual, 0),
			latAction(0, LatBitComplexDual),
		},
	})
	e.AddRule(dred.Rule{
		Name: "type_complex_add_dual_const",
		Body: []dred.BodyAtom{
			term2(OpAddDualConst, 0, 1, 2),
			rel1(RelIsComplexDual, 1),
		},
		Actions: []dred.HeadAction{
			fact1(RelIsComplexDual, 0),
			latAction(0, LatBitComplexDual),
		},
	})
	e.AddRule(dred.Rule{
		Name: "type_complex_conj",
		Body: []dred.BodyAtom{
			term1(OpConj, 0, 1),
			rel1(RelIsComplexDual, 1),
		},
		Actions: []dred.HeadAction{
			fact1(RelIsComplexDual, 0),
			latAction(0, LatBitComplexDual),
		},
	})

	// -------------------------------------------------------------------------
	// 1. GroupGaloisPhase (Tag = 1): Cyclotomic Galois & M = X^{N/4} Phase Laws
	// -------------------------------------------------------------------------
	const tagGalois uint32 = 1

	// Conj(Conj(x)) -> x
	e.AddRule(dred.Rule{
		Name: "galois_conj_invol",
		Body: []dred.BodyAtom{
			groupAtom(tagGalois),
			term1(OpConj, 0, 1),
			term1(OpConj, 1, 2),
		},
		Actions: []dred.HeadAction{
			unionAction(0, 2),
		},
	})

	// RotEven(k, Conj(x)) -> Conj(RotEven(k, x))
	e.AddRule(dred.Rule{
		Name: "galois_rot_even_conj_comm",
		Body: []dred.BodyAtom{
			groupAtom(tagGalois),
			term2(OpRotEven, 0, 1, 2),
			term1(OpConj, 2, 3),
		},
		Actions: []dred.HeadAction{
			skolem2(OpRotEven, 4, 1, 3),
			skolem1(OpConj, 5, 4),
			unionAction(0, 5),
		},
	})

	// RotOdd(k, Conj(x)) -> Conj(RotOdd(k, x))
	e.AddRule(dred.Rule{
		Name: "galois_rot_odd_conj_comm",
		Body: []dred.BodyAtom{
			groupAtom(tagGalois),
			term2(OpRotOdd, 0, 1, 2),
			term1(OpConj, 2, 3),
		},
		Actions: []dred.HeadAction{
			skolem2(OpRotOdd, 4, 1, 3),
			skolem1(OpConj, 5, 4),
			unionAction(0, 5),
		},
	})

	// RotEven(k, PhaseM(x)) -> PhaseM(RotEven(k, x))  [(-1)^k = +1]
	e.AddRule(dred.Rule{
		Name: "phase_rot_even_mulM",
		Body: []dred.BodyAtom{
			groupAtom(tagGalois),
			term2(OpRotEven, 0, 1, 2),
			term1(OpPhaseM, 2, 3),
		},
		Actions: []dred.HeadAction{
			skolem2(OpRotEven, 4, 1, 3),
			skolem1(OpPhaseM, 5, 4),
			unionAction(0, 5),
		},
	})

	// RotOdd(k, PhaseM(x)) -> Neg(PhaseM(RotOdd(k, x)))  [H3: mandatory (-1)^k = -1 sign flip!]
	e.AddRule(dred.Rule{
		Name: "phase_rot_odd_mulM_neg",
		Body: []dred.BodyAtom{
			groupAtom(tagGalois),
			term2(OpRotOdd, 0, 1, 2),
			term1(OpPhaseM, 2, 3),
		},
		Actions: []dred.HeadAction{
			skolem2(OpRotOdd, 4, 1, 3),
			skolem1(OpPhaseM, 5, 4),
			skolem1(OpNeg, 6, 5),
			unionAction(0, 6),
		},
	})

	// Conj(PhaseM(x)) -> Neg(PhaseM3(Conj(x)))  [H3: Conj(M) = -M^3]
	e.AddRule(dred.Rule{
		Name: "phase_conj_mulM",
		Body: []dred.BodyAtom{
			groupAtom(tagGalois),
			term1(OpConj, 0, 1),
			term1(OpPhaseM, 1, 2),
		},
		Actions: []dred.HeadAction{
			skolem1(OpConj, 3, 2),
			skolem1(OpPhaseM3, 4, 3),
			skolem1(OpNeg, 5, 4),
			unionAction(0, 5),
		},
	})

	// RotEven(a, RotEven(b, x)) -> RotEven(a+b, x) when RelRotCompose(a, b, sum) holds
	e.AddRule(dred.Rule{
		Name: "galois_rot_even_compose",
		Body: []dred.BodyAtom{
			groupAtom(tagGalois),
			term2(OpRotEven, 0, 1, 2),
			term2(OpRotEven, 2, 3, 4),
			{
				Kind:  dred.AtomRel,
				Rel:   RelRotCompose,
				Arity: 3,
				Vars:  [dred.MaxTermArity + 1]uint8{1, 3, 5},
			},
		},
		Actions: []dred.HeadAction{
			skolem2(OpRotEven, 6, 5, 4),
			unionAction(0, 6),
		},
	})

	// -------------------------------------------------------------------------
	// 2. GroupConjHoist (Tag = 2): Exact Linear & Dual-Lane Constant Conjugate Propagation
	// -------------------------------------------------------------------------
	const tagConjHoist uint32 = 2

	// Conj(Add(x, y)) -> Add(Conj(x), Conj(y))
	e.AddRule(dred.Rule{
		Name: "conj_hoist_add",
		Body: []dred.BodyAtom{
			groupAtom(tagConjHoist),
			term1(OpConj, 0, 1),
			term2(OpAdd, 1, 2, 3),
		},
		Actions: []dred.HeadAction{
			skolem1(OpConj, 4, 2),
			skolem1(OpConj, 5, 3),
			skolem2(OpAdd, 6, 4, 5),
			unionAction(0, 6),
		},
	})

	// Conj(Sub(x, y)) -> Sub(Conj(x), Conj(y))
	e.AddRule(dred.Rule{
		Name: "conj_hoist_sub",
		Body: []dred.BodyAtom{
			groupAtom(tagConjHoist),
			term1(OpConj, 0, 1),
			term2(OpSub, 1, 2, 3),
		},
		Actions: []dred.HeadAction{
			skolem1(OpConj, 4, 2),
			skolem1(OpConj, 5, 3),
			skolem2(OpSub, 6, 4, 5),
			unionAction(0, 6),
		},
	})

	// Conj(AddDualConst(x, c)) -> AddDualConstConj(Conj(x), c)  [H3: c*(1+i) -> c*(1-i)]
	e.AddRule(dred.Rule{
		Name: "conj_hoist_dual_const",
		Body: []dred.BodyAtom{
			groupAtom(tagConjHoist),
			term1(OpConj, 0, 1),
			term2(OpAddDualConst, 1, 2, 3),
		},
		Actions: []dred.HeadAction{
			skolem1(OpConj, 4, 2),
			skolem2(OpAddDualConstConj, 5, 4, 3),
			unionAction(0, 5),
		},
	})

	// Conj(PMultReal(w, x)) -> PMultReal(w, Conj(x))
	e.AddRule(dred.Rule{
		Name: "conj_hoist_pmult_real",
		Body: []dred.BodyAtom{
			groupAtom(tagConjHoist),
			term1(OpConj, 0, 1),
			term2(OpPMultReal, 1, 2, 3),
		},
		Actions: []dred.HeadAction{
			skolem1(OpConj, 4, 3),
			skolem2(OpPMultReal, 5, 2, 4),
			unionAction(0, 5),
		},
	})

	// -------------------------------------------------------------------------
	// 3. GroupDualLaneNL (Tag = 3): Dual-Lane Squaring (DSq), Shared-Sq Chebyshev & EvalMod
	// -------------------------------------------------------------------------
	const tagDualNL uint32 = 3

	// LaneSq(z) -> DSq(z, Conj(z)) [1 HMult]
	e.AddRule(dred.Rule{
		Name: "duallane_lanesq_to_dsq",
		Body: []dred.BodyAtom{
			groupAtom(tagDualNL),
			term1(OpLaneSq, 0, 1),
			rel1(RelIsComplexDual, 1),
		},
		Actions: []dred.HeadAction{
			skolem1(OpConj, 2, 1),
			skolem2(OpDSq, 3, 1, 2),
			unionAction(0, 3),
		},
	})

	// ChebyshevDual(z, deg) -> ChebyshevDualSharedSq(z, DSq(z, Conj(z)))
	e.AddRule(dred.Rule{
		Name: "duallane_chebyshev_shared_dsq",
		Body: []dred.BodyAtom{
			groupAtom(tagDualNL),
			term2(OpChebyshevDual, 0, 1, 2),
			rel1(RelIsComplexDual, 1),
		},
		Actions: []dred.HeadAction{
			skolem1(OpConj, 3, 1),
			skolem2(OpDSq, 4, 1, 3),
			skolem2(OpChebyshevDualSharedSq, 5, 1, 4),
			unionAction(0, 5),
		},
	})

	// EvalModStep(z) -> EvalModDualStep(z, DSq(z, Conj(z)))
	e.AddRule(dred.Rule{
		Name: "duallane_evalmod_shared_dsq",
		Body: []dred.BodyAtom{
			groupAtom(tagDualNL),
			term1(OpEvalModStep, 0, 1),
			rel1(RelIsComplexDual, 1),
		},
		Actions: []dred.HeadAction{
			skolem1(OpConj, 2, 1),
			skolem2(OpDSq, 3, 1, 2),
			skolem2(OpEvalModDualStep, 4, 1, 3),
			unionAction(0, 4),
		},
	})

	// -------------------------------------------------------------------------
	// 4. GroupCrossProd (Tag = 4): 1-HMult CrossProd Form A -> Form B (Conj Hoist Sharing)
	// -------------------------------------------------------------------------
	const tagCrossProd uint32 = 4

	// CrossProdA(z) -> CrossProdB(z, Conj(z)) [shares Conj(z) e-class with DSq(z, Conj(z))!]
	e.AddRule(dred.Rule{
		Name: "crossprod_formA_to_formB",
		Body: []dred.BodyAtom{
			groupAtom(tagCrossProd),
			term1(OpCrossProdA, 0, 1),
			rel1(RelIsComplexDual, 1),
		},
		Actions: []dred.HeadAction{
			skolem1(OpConj, 2, 1),
			skolem2(OpCrossProdB, 3, 1, 2),
			unionAction(0, 3),
		},
	})

	// -------------------------------------------------------------------------
	// 5. GroupComplexFusion (Tag = 5): H3 Fail-Closed Real-Only Complex Linear Fusion
	// -------------------------------------------------------------------------
	const tagComplexFusion uint32 = 5

	// Pair(MatVec(W1, x), MatVec(W2, x)) -> MatVecComplex(PairWeights(W1, W2), x)
	// STRICT H3 GUARD: RelIsRealOnly(x) MUST hold! Complex inputs z NEVER match this rule!
	e.AddRule(dred.Rule{
		Name: "complex_fusion_real_only",
		Body: []dred.BodyAtom{
			groupAtom(tagComplexFusion),
			term2(OpPair, 0, 1, 2),
			term2(OpMatVec, 1, 3, 4),
			term2(OpMatVec, 2, 5, 4),
			rel1(RelIsRealOnly, 4),
		},
		Actions: []dred.HeadAction{
			skolem2(OpPairWeights, 6, 3, 5),
			skolem2(OpMatVecComplex, 7, 6, 4),
			unionAction(0, 7),
		},
	})

	// -------------------------------------------------------------------------
	// 6. GroupBSGS (Tag = 6): 2D BSGS & Shared-Input Baby-Step Hoisting
	// -------------------------------------------------------------------------
	const tagBSGS uint32 = 6

	// MatVec(W, x) -> BSGS2D(W, x)
	e.AddRule(dred.Rule{
		Name: "linear_matvec_to_bsgs2d",
		Body: []dred.BodyAtom{
			groupAtom(tagBSGS),
			term2(OpMatVec, 0, 1, 2),
		},
		Actions: []dred.HeadAction{
			skolem2(OpBSGS2D, 3, 1, 2),
			unionAction(0, 3),
		},
	})

	// MatVecComplex(W12, x) -> BSGS2DComplex(W12, x)
	e.AddRule(dred.Rule{
		Name: "linear_matvec_complex_to_bsgs2d",
		Body: []dred.BodyAtom{
			groupAtom(tagBSGS),
			term2(OpMatVecComplex, 0, 1, 2),
		},
		Actions: []dred.HeadAction{
			skolem2(OpBSGS2DComplex, 3, 1, 2),
			unionAction(0, 3),
		},
	})

	// Pair(MatVec(W1, x), MatVec(W2, x)) -> SharedBaby2D(W1, W2, x) (real-slot shared baby-step baseline)
	e.AddRule(dred.Rule{
		Name: "linear_pair_to_shared_baby2d",
		Body: []dred.BodyAtom{
			groupAtom(tagBSGS),
			term2(OpPair, 0, 1, 2),
			term2(OpMatVec, 1, 3, 4),
			term2(OpMatVec, 2, 5, 4),
		},
		Actions: []dred.HeadAction{
			skolem3(OpSharedBaby2D, 6, 3, 5, 4),
			unionAction(0, 6),
		},
	})

	// -------------------------------------------------------------------------
	// 7. GroupTHBSGS3D (Tag = 7): 3D Triple-Hoisted BSGS (arXiv:2605.17222)
	// -------------------------------------------------------------------------
	const tagTHBSGS3D uint32 = 7

	// MatVec(W, x) -> THBSGS3D(W, x)
	e.AddRule(dred.Rule{
		Name: "linear_matvec_to_thbsgs3d",
		Body: []dred.BodyAtom{
			groupAtom(tagTHBSGS3D),
			term2(OpMatVec, 0, 1, 2),
		},
		Actions: []dred.HeadAction{
			skolem2(OpTHBSGS3D, 3, 1, 2),
			unionAction(0, 3),
		},
	})

	// MatVecComplex(W12, x) -> THBSGS3DComplex(W12, x)
	e.AddRule(dred.Rule{
		Name: "linear_matvec_complex_to_thbsgs3d",
		Body: []dred.BodyAtom{
			groupAtom(tagTHBSGS3D),
			term2(OpMatVecComplex, 0, 1, 2),
		},
		Actions: []dred.HeadAction{
			skolem2(OpTHBSGS3DComplex, 3, 1, 2),
			unionAction(0, 3),
		},
	})
}
