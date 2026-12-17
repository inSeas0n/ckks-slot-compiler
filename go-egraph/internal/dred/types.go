// Adapted cleanly from DRed-CC v2 (MIT License, Jordan D. Endres, Zenodo DOI 10.5281/zenodo.25168015).
package dred

import "math"

// Core compact identifier types for the pure-stdlib decremental egglog engine.
type RawID uint32
type ClassID uint32
type EdgeID uint32
type DerivID uint32
type FileID uint32
type OpID uint16
type RelID uint16
type LatID uint8

const (
	InvalidRaw   RawID   = ^RawID(0)
	InvalidClass ClassID = ^ClassID(0)
	InvalidEdge  EdgeID  = ^EdgeID(0)
	InvalidDeriv DerivID = ^DerivID(0)
	MaxLattices          = 4
	MaxTermArity         = 4

	infRank uint32 = math.MaxUint32
)

// TermKey is the immutable, content-anchored syntactic key for an e-node.
// Children always reference original base/Skolem RawIDs, never mutable e-class reps.
type TermKey struct {
	Op       OpID
	Arity    uint8
	Children [MaxTermArity]RawID
	ConstKey string // non-empty for Arity==0 content-anchored constants/entities
}

// FactKey is a concrete relational tuple over RawIDs with an optional primitive tag.
type FactKey struct {
	Rel   RelID
	Arity uint8
	Args  [MaxTermArity]RawID
	Tag   uint32
}

// LatticeContrib represents a monotone bitwise-OR contribution to a join-semilattice.
type LatticeContrib struct {
	Lat    LatID
	Target RawID
	Bits   uint64
}

// UnionPair represents an undirected base equality assertion between two terms.
type UnionPair struct {
	A, B RawID
}

// NodeAttr attaches an immutable primitive attribute (Key -> Val) to a concrete term.
type NodeAttr struct {
	Term RawID
	Key  uint8
	Val  uint32
}

// FileSnapshot is the complete base EDB state contributed by one source file.
type FileSnapshot struct {
	Terms    []RawID // interned base RawIDs owned by this file (use Engine.InternConst / Engine.InternApp)
	Unions   []UnionPair
	Facts    []FactKey
	Lattices []LatticeContrib
	Attrs    []NodeAttr
}

// EdgeProvenance records the origin metadata carried by every connectivity edge
// stored in the Rank-MSF Link-Cut Tree / Tier-S forest.
type EdgeProvenance struct {
	EdgeID             EdgeID
	Kind               string // "base" | "congruence" | "rule"
	RuleName           string // "base" | "congruence" | <Rule.Name>
	Epoch              uint64 // monotonic engine edit epoch when this edge became active
	Rank               uint32
	AxiomID            string      // deterministic surviving axiom identifier
	EndpointA          RawID       // canonical endpoint A of the stored edge
	EndpointB          RawID       // canonical endpoint B of the stored edge
	Op                 OpID        // operator ID for congruence edges
	Arity              uint8       // arity for congruence edges
	CongruenceChildren []UnionPair // child pairs (c_i(EndpointA), c_i(EndpointB)) for congruence edges
}

// ProofStep is one edge in a well-founded, acyclic equality explanation tree.
type ProofStep struct {
	From               RawID
	To                 RawID
	Rank               uint32
	Kind               string // "base" | "congruence" | "rule"
	Rule               string
	EdgeID             EdgeID
	Epoch              uint64
	AxiomID            string
	EndpointA          RawID
	EndpointB          RawID
	Op                 OpID
	CongruenceChildren []UnionPair
	SubProofs          [][]ProofStep
}

// ProofNodeKind identifies the inference rule of a node in a deduplicated ProofDAG.
type ProofNodeKind uint8

const (
	ProofRefl  ProofNodeKind = iota // reflexivity: a = a
	ProofBase                       // surviving base EDB equality axiom (optionally flipped via Eq.symm)
	ProofCong                       // congruence closure: op(c_0..c_{k-1}) = op(d_0..d_{k-1})
	ProofRule                       // surviving monotone rule derivation (with premise equality subproofs)
	ProofTrans                      // transitivity chain combining ordered proof nodes
)

func (k ProofNodeKind) String() string {
	switch k {
	case ProofRefl:
		return "refl"
	case ProofBase:
		return "base"
	case ProofCong:
		return "congruence"
	case ProofRule:
		return "rule"
	case ProofTrans:
		return "trans"
	default:
		return "unknown"
	}
}

// ProofNode is one deduplicated, immutable inference step in a topologically ordered ProofDAG.
// Every index in Children is strictly less than ID, guaranteeing structural acyclicity.
type ProofNode struct {
	ID                 int
	Kind               ProofNodeKind
	Left               RawID
	Right              RawID
	Rank               uint32 // bottleneck rank of this equality proof (0 for refl/base)
	EdgeID             EdgeID // InvalidEdge for ProofRefl / ProofTrans
	Epoch              uint64
	AxiomID            string
	RuleName           string
	EndpointA          RawID
	EndpointB          RawID
	Reversed           bool // true when Left==EndpointB and Right==EndpointA (requires Eq.symm)
	Op                 OpID
	Arity              uint8
	CongruenceChildren []UnionPair
	Children           []int
}

// AxiomRef identifies a surviving base or rule hypothesis referenced by a ProofDAG.
type AxiomRef struct {
	AxiomID   string
	Kind      string // "base" | "rule"
	RuleName  string
	Epoch     uint64
	Rank      uint32
	EndpointA RawID
	EndpointB RawID
	Premises  []UnionPair // premise equalities for rule axioms (empty for base axioms)
}

// ProofDAG is a minimal, cycle-free, topologically sorted equality witness DAG
// extracted from the surviving Rank-MSF Link-Cut Tree after arbitrary deletions.
type ProofDAG struct {
	TargetA    RawID
	TargetB    RawID
	Epoch      uint64
	RootID     int
	Nodes      []ProofNode
	UsedAxioms []AxiomRef
	UsedEdges  []EdgeID
	Terms      map[RawID]TermKey
}

// Config controls adaptive connectivity thresholds, circuit-breaking, and Skolem bounds.
type Config struct {
	PromoteThreshold   int     // default 64
	DemoteThreshold    int     // default 32
	CircuitBreakerFrac float64 // default 0.35; <0 disables
	DisableTierL       bool
	SingleWitnessBF    bool
	MaxTermDepth       uint32 // 0 = term-closed F0; >0 allows F1 Skolem constructors up to structural depth
}

func normalizeConfig(cfg Config) Config {
	if cfg.PromoteThreshold <= 0 {
		cfg.PromoteThreshold = 64
	}
	if cfg.DemoteThreshold <= 0 {
		cfg.DemoteThreshold = 32
	}
	if cfg.DemoteThreshold >= cfg.PromoteThreshold {
		cfg.DemoteThreshold = cfg.PromoteThreshold / 2
		if cfg.DemoteThreshold < 1 {
			cfg.DemoteThreshold = 1
		}
	}
	if cfg.CircuitBreakerFrac == 0 {
		cfg.CircuitBreakerFrac = 0.35
	}
	return cfg
}

// Stats exposes white-box operational counters for testing, auditing, and benchmarks.
type Stats struct {
	TotalApplies           uint64
	NoOpApplies            uint64
	Merges                 uint64
	Splits                 uint64
	NonTreeO1Deletes       uint64
	ZeroCascadeSwaps       uint64
	MSFEvictions           uint64
	Phase2EdgeRescues      uint64
	Phase2FactRescues      uint64
	Phase2BridgeSplices    uint64
	CircuitBreakerRebuilds uint64
	TierLPromotions        uint64
	TierLDemotions         uint64
	BFWitnessRepairs       uint64
	LastAffectedNodes      int
}

// AtomKind identifies the form of a monotone Stratum-0 rule body atom.
type AtomKind uint8

const (
	AtomRel       AtomKind = iota // Rel(Vars[0..Arity-1]) [optional Tag match if MatchTag]
	AtomTerm                      // Vars[0] = Op(Vars[1..Arity])
	AtomEq                        // Vars[0] == Vars[1] (canonical equality join)
	AtomLatGuard                  // (LatVal(Lat, Vars[0]) & Mask) == Mask (upward-closed!)
	AtomAttrNotEq                 // Attr(AttrKey, Vars[0]) != Attr(AttrKey, Vars[1]) (immutable!)
	AtomAttrEq                    // Attr(AttrKey, Vars[0]) == AttrVal (immutable!)
)

// BodyAtom is one conjunctive condition in a Stratum-0 monotone rule.
type BodyAtom struct {
	Kind     AtomKind
	Rel      RelID
	Op       OpID
	Lat      LatID
	Arity    uint8
	Vars     [MaxTermArity + 1]uint8 // variable indices 0..15
	Mask     uint64                  // for AtomLatGuard
	AttrKey  uint8
	AttrVal  uint32
	Tag      uint32
	MatchTag bool
}

// ActionKind identifies the head action emitted by a Stratum-0 rule.
type ActionKind uint8

const (
	ActionUnion  ActionKind = iota // union(Vars[0], Vars[1])
	ActionFact                     // assert Fact(Rel, Vars[0..Arity-1], Tag)
	ActionLat                      // lat(Lat, Vars[0]) |= Bits (or LatTransfer(lat(SrcLat, SrcVar)) if LatTransfer != nil)
	ActionSkolem                   // intern/activate Op(Vars[1..Arity]) -> bind Vars[0] (F1 guarded by termRank & MaxTermDepth)
)

// HeadAction is one monotone conclusion emitted when a rule body matches.
type HeadAction struct {
	Kind        ActionKind
	Rel         RelID
	Op          OpID
	Lat         LatID
	SrcLat      LatID
	SrcVar      uint8
	Arity       uint8
	Vars        [MaxTermArity + 1]uint8
	Tag         uint32
	Bits        uint64
	LatTransfer func(inMask uint64) uint64 // optional pure monotone transfer for ActionLat
}

// Rule defines a declarative monotone Stratum-0 egglog rule.
type Rule struct {
	Name    string
	Body    []BodyAtom
	Actions []HeadAction
}

// appTermKey is the strictly pointer-free, zero-padding intern key for InternApp terms.
type appTermKey struct {
	OpArity  uint32 // (uint32(Op) << 8) | uint32(Arity)
	Children [MaxTermArity]RawID
}

// constTermKey is the intern key for Arity==0 content-anchored constants/entities.
type constTermKey struct {
	Op  OpID
	Key string
}

// packedFactKey is the zero-padding internal map key equivalent of FactKey.
type packedFactKey struct {
	RelArity uint32 // (uint32(Rel) << 8) | uint32(Arity)
	Tag      uint32
	Args     [MaxTermArity]RawID
}

func packOpArity(op OpID, arity uint8) uint32 {
	return (uint32(op) << 8) | uint32(arity)
}

func packRelArity(rel RelID, arity uint8) uint32 {
	return (uint32(rel) << 8) | uint32(arity)
}

func packFactKey(fk FactKey) packedFactKey {
	return packedFactKey{
		RelArity: packRelArity(fk.Rel, fk.Arity),
		Tag:      fk.Tag,
		Args:     fk.Args,
	}
}

func (pk packedFactKey) unpack() FactKey {
	return FactKey{
		Rel:   RelID(pk.RelArity >> 8),
		Arity: uint8(pk.RelArity),
		Args:  pk.Args,
		Tag:   pk.Tag,
	}
}

// sigKey is the canonical congruence signature (Op, Arity, canon(c_0), ..., canon(c_{k-1})).
// Packed with zero padding so Go hashes and compares it as a single contiguous 20-byte block.
type sigKey struct {
	OpArity uint32 // (uint32(Op) << 8) | uint32(Arity)
	Args    [MaxTermArity]ClassID
}

func makeSigKey(op OpID, arity uint8) sigKey {
	return sigKey{OpArity: packOpArity(op, arity)}
}

func (sk sigKey) op() OpID     { return OpID(sk.OpArity >> 8) }
func (sk sigKey) arity() uint8 { return uint8(sk.OpArity) }

// canonFactKey is the canonical quotient key of a FactKey under current e-classes.
// Packed with zero padding so Go hashes and compares it as a single contiguous 24-byte block.
type canonFactKey struct {
	RelArity uint32 // (uint32(Rel) << 8) | uint32(Arity)
	Tag      uint32
	Args     [MaxTermArity]ClassID
}

func makeCanonFactKey(rel RelID, arity uint8, tag uint32) canonFactKey {
	return canonFactKey{RelArity: packRelArity(rel, arity), Tag: tag}
}

func (ck canonFactKey) rel() RelID   { return RelID(ck.RelArity >> 8) }
func (ck canonFactKey) arity() uint8 { return uint8(ck.RelArity) }

// edgeKind distinguishes base EDB, congruence chain, and rule-derived union edges.
type edgeKind uint8

const (
	edgeBase edgeKind = iota
	edgeCong
	edgeRule
)

func canonicalUnionPair(a, b RawID) UnionPair {
	if a > b {
		return UnionPair{A: b, B: a}
	}
	return UnionPair{A: a, B: b}
}

func maxU32(a, b uint32) uint32 {
	if a > b {
		return a
	}
	return b
}
