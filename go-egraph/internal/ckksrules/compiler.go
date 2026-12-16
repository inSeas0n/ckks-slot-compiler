package ckksrules

import (
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/inSeas0n/ckks-slot-compiler/go-egraph/internal/dred"
)

// CircuitNodeSpec is one typed node in a JSON-IR SlotGraph circuit input.
type CircuitNodeSpec struct {
	Name    string   `json:"name"`
	Op      string   `json:"op"`
	Args    []string `json:"args,omitempty"`
	Const   string   `json:"const,omitempty"`
	Packing string   `json:"packing,omitempty"` // "REAL_ONLY" | "COMPLEX_DUAL" | ""
}

// RotComposeSpec declares a modular rotation composition (stepA + stepB) mod S = stepSum.
type RotComposeSpec struct {
	StepA   string `json:"step_a"`
	StepB   string `json:"step_b"`
	StepSum string `json:"step_sum"`
}

// UnionSpec declares an optional base equality assertion between two named terms.
type UnionSpec struct {
	A string `json:"a"`
	B string `json:"b"`
}

// CircuitInput is the JSON-IR schema consumed by slotgraph-egraph.
type CircuitInput struct {
	Name           string            `json:"name"`
	MaxTermDepth   uint32            `json:"max_term_depth,omitempty"`
	DisabledGroups []string          `json:"disabled_groups,omitempty"`
	Nodes          []CircuitNodeSpec `json:"nodes"`
	RotComposes    []RotComposeSpec  `json:"rot_composes,omitempty"`
	BaseUnions     []UnionSpec       `json:"base_unions,omitempty"`
	Roots          []string          `json:"roots"`
}

// ExportedENode is one concrete e-node inside an exported e-class for Python ILP extraction.
type ExportedENode struct {
	RawID    uint32   `json:"raw_id"`
	Op       string   `json:"op"`
	ConstKey string   `json:"const_key,omitempty"`
	Children []uint32 `json:"children"` // canonical child ClassIDs
	RawArgs  []uint32 `json:"raw_args"` // original child RawIDs
}

// ExportedEClass is one equivalence class in the saturated e-graph.
type ExportedEClass struct {
	ClassID  uint32          `json:"class_id"`
	Packing  string          `json:"packing"` // "REAL_ONLY" | "COMPLEX_DUAL" | "UNKNOWN"
	Nodes    []ExportedENode `json:"nodes"`
	MemberID []uint32        `json:"member_ids"`
}

// ExportedEGraph is the JSON payload passed from Go DRed-CC v2 to Python ILP/CP-SAT extraction.
type ExportedEGraph struct {
	CircuitName  string            `json:"circuit_name"`
	Epoch        uint64            `json:"epoch"`
	ActiveGroups []string          `json:"active_groups"`
	NamedTerms   map[string]uint32 `json:"named_terms"` // nodeName -> RawID
	RootClasses  map[string]uint32 `json:"root_classes"`
	Classes      []ExportedEClass  `json:"classes"`
	NumClasses   int               `json:"num_classes"`
	NumENodes    int               `json:"num_enodes"`
	Stats        dred.Stats        `json:"stats"`
}

// AblationReport captures exact DRed-CC v2 decremental retraction vs full rebuild metrics.
type AblationReport struct {
	CircuitName       string   `json:"circuit_name"`
	RetractedGroup    string   `json:"retracted_group"`
	ActiveGroupsAfter []string `json:"active_groups_after"`
	ClassesBefore     int      `json:"classes_before"`
	ENodesBefore      int      `json:"enodes_before"`
	ClassesAfter      int      `json:"classes_after"`
	ENodesAfter       int      `json:"enodes_after"`
	RetractMicros     float64  `json:"retract_us"`
	FullRebuildMicros float64  `json:"full_rebuild_us"`
	QuotientMatches   bool     `json:"quotient_matches"`
	H3Safe            bool     `json:"h3_safe"`
	InvariantsClean   bool     `json:"invariants_clean"`
}

// Compiler manages a typed SlotGraph DRed-CC v2 e-graph session.
type Compiler struct {
	engine       *dred.Engine
	groupTok     dred.RawID
	activeGroups map[string]bool
	nameToRaw    map[string]dred.RawID
	circuitName  string
	roots        []string
	maxDepth     uint32
	baseSnapshot dred.FileSnapshot
}

// NewCompiler creates a fresh SlotGraph compiler instance with all typed CKKS rules registered.
func NewCompiler(maxTermDepth uint32) *Compiler {
	if maxTermDepth == 0 {
		maxTermDepth = 8
	}
	eng := dred.NewEngine(dred.Config{
		PromoteThreshold:   64,
		DemoteThreshold:    32,
		CircuitBreakerFrac: 0.35,
		MaxTermDepth:       maxTermDepth,
	})
	RegisterAllRules(eng)
	tok := eng.InternConst(OpGroupTok, "slotgraph_rule_group_tok")
	return &Compiler{
		engine:       eng,
		groupTok:     tok,
		activeGroups: make(map[string]bool),
		nameToRaw:    make(map[string]dred.RawID),
		maxDepth:     maxTermDepth,
	}
}

// Engine returns the underlying DRed-CC v2 engine.
func (c *Compiler) Engine() *dred.Engine {
	return c.engine
}

// RawIDOf resolves a named circuit node to its interned RawID.
func (c *Compiler) RawIDOf(name string) (dred.RawID, bool) {
	id, ok := c.nameToRaw[name]
	return id, ok
}

// LoadAndSaturate interns a typed JSON-IR circuit, activates all non-disabled rule groups,
// saturates via DRed-CC v2, and enforces H3 packing safety.
func (c *Compiler) LoadAndSaturate(in CircuitInput) error {
	if len(in.Nodes) == 0 {
		return errors.New("ckksrules: circuit has no nodes")
	}
	c.circuitName = in.Name
	c.roots = slices.Clone(in.Roots)

	disabled := make(map[string]bool, len(in.DisabledGroups))
	for _, g := range in.DisabledGroups {
		if _, ok := LookupRuleGroup(g); !ok {
			return fmt.Errorf("ckksrules: unknown disabled rule group %q", g)
		}
		disabled[g] = true
	}

	snap := dred.FileSnapshot{
		Terms: []dred.RawID{c.groupTok},
	}

	for _, nd := range in.Nodes {
		if nd.Name == "" {
			return errors.New("ckksrules: node missing name")
		}
		if _, dup := c.nameToRaw[nd.Name]; dup {
			return fmt.Errorf("ckksrules: duplicate node name %q", nd.Name)
		}
		info, ok := LookupOpByName(nd.Op)
		if !ok {
			return fmt.Errorf("ckksrules: unknown operator %q on node %q", nd.Op, nd.Name)
		}
		if len(nd.Args) != int(info.Arity) {
			return fmt.Errorf("ckksrules: node %q (%s) has %d args, want %d", nd.Name, nd.Op, len(nd.Args), info.Arity)
		}

		var id dred.RawID
		if info.Arity == 0 {
			key := nd.Const
			if key == "" {
				key = nd.Name
			}
			id = c.engine.InternConst(info.ID, key)
		} else {
			children := make([]dred.RawID, len(nd.Args))
			for i, argName := range nd.Args {
				cid, exists := c.nameToRaw[argName]
				if !exists {
					return fmt.Errorf("ckksrules: node %q references undefined arg %q", nd.Name, argName)
				}
				children[i] = cid
			}
			id = c.engine.InternApp(info.ID, children...)
		}

		c.nameToRaw[nd.Name] = id
		snap.Terms = append(snap.Terms, id)

		// Attach static typing facts & immutable NodeAttr (H3 wall).
		packing := nd.Packing
		if packing == "" {
			switch info.ID {
			case OpInputReal:
				packing = "REAL_ONLY"
			case OpInputComplex:
				packing = "COMPLEX_DUAL"
			}
		}
		switch packing {
		case "REAL_ONLY":
			snap.Facts = append(snap.Facts, dred.FactKey{
				Rel:   RelIsRealOnly,
				Arity: 1,
				Args:  [dred.MaxTermArity]dred.RawID{id},
			})
			snap.Attrs = append(snap.Attrs, dred.NodeAttr{
				Term: id,
				Key:  AttrPacking,
				Val:  PackingRealOnly,
			})
			snap.Lattices = append(snap.Lattices, dred.LatticeContrib{
				Lat:    LatPacking,
				Target: id,
				Bits:   LatBitRealOnly,
			})
		case "COMPLEX_DUAL":
			snap.Facts = append(snap.Facts, dred.FactKey{
				Rel:   RelIsComplexDual,
				Arity: 1,
				Args:  [dred.MaxTermArity]dred.RawID{id},
			})
			snap.Attrs = append(snap.Attrs, dred.NodeAttr{
				Term: id,
				Key:  AttrPacking,
				Val:  PackingComplexDual,
			})
			snap.Lattices = append(snap.Lattices, dred.LatticeContrib{
				Lat:    LatPacking,
				Target: id,
				Bits:   LatBitComplexDual,
			})
		case "":
			// Derived terms infer packing monotonically via always-on typing rules.
		default:
			return fmt.Errorf("ckksrules: invalid packing %q on node %q", packing, nd.Name)
		}
	}

	for _, rc := range in.RotComposes {
		a, okA := c.nameToRaw[rc.StepA]
		b, okB := c.nameToRaw[rc.StepB]
		s, okS := c.nameToRaw[rc.StepSum]
		if !okA || !okB || !okS {
			return fmt.Errorf("ckksrules: rot_compose references undefined step (%q, %q, %q)", rc.StepA, rc.StepB, rc.StepSum)
		}
		snap.Facts = append(snap.Facts, dred.FactKey{
			Rel:   RelRotCompose,
			Arity: 3,
			Args:  [dred.MaxTermArity]dred.RawID{a, b, s},
		})
	}

	for _, u := range in.BaseUnions {
		a, okA := c.nameToRaw[u.A]
		b, okB := c.nameToRaw[u.B]
		if !okA || !okB {
			return fmt.Errorf("ckksrules: base_union references undefined term (%q, %q)", u.A, u.B)
		}
		snap.Unions = append(snap.Unions, dred.UnionPair{A: a, B: b})
	}

	c.baseSnapshot = snap
	updates := map[dred.FileID]dred.FileSnapshot{
		BaseCircuitFileID: snap,
	}

	for _, g := range allRuleGroups {
		if disabled[g.Name] {
			c.activeGroups[g.Name] = false
			continue
		}
		c.activeGroups[g.Name] = true
		updates[g.FileID] = dred.FileSnapshot{
			Facts: []dred.FactKey{{
				Rel:   RelRuleGroup,
				Arity: 1,
				Args:  [dred.MaxTermArity]dred.RawID{c.groupTok},
				Tag:   g.Tag,
			}},
		}
	}

	c.engine.ApplyFileEdits(nil, updates)
	return c.CheckH3PackingSafety()
}

// RetractRuleGroup decrementally disables a rule group via DRed-CC v2's Engine.Retract
// without rebuilding the e-graph from scratch.
func (c *Compiler) RetractRuleGroup(name string) error {
	g, ok := LookupRuleGroup(name)
	if !ok {
		return fmt.Errorf("ckksrules: unknown rule group %q", name)
	}
	c.engine.Retract(g.FileID)
	c.activeGroups[name] = false
	return c.CheckH3PackingSafety()
}

// RestoreRuleGroup re-enables a previously retracted rule group incrementally.
func (c *Compiler) RestoreRuleGroup(name string) error {
	g, ok := LookupRuleGroup(name)
	if !ok {
		return fmt.Errorf("ckksrules: unknown rule group %q", name)
	}
	c.engine.ApplyFileEdits(nil, map[dred.FileID]dred.FileSnapshot{
		g.FileID: {
			Facts: []dred.FactKey{{
				Rel:   RelRuleGroup,
				Arity: 1,
				Args:  [dred.MaxTermArity]dred.RawID{c.groupTok},
				Tag:   g.Tag,
			}},
		},
	})
	c.activeGroups[name] = true
	return c.CheckH3PackingSafety()
}

// ActiveRuleGroups returns the sorted names of currently enabled rule groups.
func (c *Compiler) ActiveRuleGroups() []string {
	var out []string
	for _, g := range allRuleGroups {
		if c.activeGroups[g.Name] {
			out = append(out, g.Name)
		}
	}
	return out
}

// CheckH3PackingSafety verifies fail-closed mechanical wall H3 across all live e-nodes:
//  1. No e-class carries BOTH REAL_ONLY and COMPLEX_DUAL packing facts simultaneously.
//  2. Every OpMatVecComplex / OpBSGS2DComplex / OpTHBSGS3DComplex node has strictly
//     a REAL_ONLY ciphertext input (never COMPLEX_DUAL).
func (c *Compiler) CheckH3PackingSafety() error {
	live := c.engine.LiveTerms()
	for _, id := range live {
		if id == c.groupTok {
			continue
		}
		isReal := c.engine.HasFact(dred.FactKey{Rel: RelIsRealOnly, Arity: 1, Args: [dred.MaxTermArity]dred.RawID{id}})
		isComplex := c.engine.HasFact(dred.FactKey{Rel: RelIsComplexDual, Arity: 1, Args: [dred.MaxTermArity]dred.RawID{id}})
		if isReal && isComplex {
			return fmt.Errorf("ckksrules: H3 violation: term %d has both REAL_ONLY and COMPLEX_DUAL packing", id)
		}
		tk, ok := c.engine.TermOf(id)
		if !ok {
			continue
		}
		switch tk.Op {
		case OpMatVecComplex, OpBSGS2DComplex, OpTHBSGS3DComplex:
			x := tk.Children[1]
			xReal := c.engine.HasFact(dred.FactKey{Rel: RelIsRealOnly, Arity: 1, Args: [dred.MaxTermArity]dred.RawID{x}})
			xComplex := c.engine.HasFact(dred.FactKey{Rel: RelIsComplexDual, Arity: 1, Args: [dred.MaxTermArity]dred.RawID{x}})
			if xComplex || !xReal {
				return fmt.Errorf("ckksrules: H3 violation: %s (raw=%d) applied to non-REAL_ONLY input raw=%d (real=%v complex=%v)",
					OpName(tk.Op), id, x, xReal, xComplex)
			}
		}
	}
	return nil
}

// ExportEGraph snapshots the current saturated e-graph into canonical JSON-ready structures.
func (c *Compiler) ExportEGraph() ExportedEGraph {
	live := c.engine.LiveTerms()
	byClass := make(map[dred.ClassID][]dred.RawID)
	for _, id := range live {
		if id == c.groupTok {
			continue
		}
		cid := c.engine.Find(id)
		if cid == dred.InvalidClass {
			continue
		}
		byClass[cid] = append(byClass[cid], id)
	}

	classIDs := make([]dred.ClassID, 0, len(byClass))
	for cid := range byClass {
		classIDs = append(classIDs, cid)
	}
	slices.Sort(classIDs)

	classes := make([]ExportedEClass, 0, len(classIDs))
	totalENodes := 0
	for _, cid := range classIDs {
		members := byClass[cid]
		slices.Sort(members)

		packing := "UNKNOWN"
		if len(members) > 0 {
			rep := members[0]
			if c.engine.HasFact(dred.FactKey{Rel: RelIsRealOnly, Arity: 1, Args: [dred.MaxTermArity]dred.RawID{rep}}) {
				packing = "REAL_ONLY"
			} else if c.engine.HasFact(dred.FactKey{Rel: RelIsComplexDual, Arity: 1, Args: [dred.MaxTermArity]dred.RawID{rep}}) {
				packing = "COMPLEX_DUAL"
			}
		}

		nodes := make([]ExportedENode, 0, len(members))
		memIDs := make([]uint32, 0, len(members))
		for _, id := range members {
			tk, ok := c.engine.TermOf(id)
			if !ok {
				continue
			}
			memIDs = append(memIDs, uint32(id))
			children := make([]uint32, tk.Arity)
			rawArgs := make([]uint32, tk.Arity)
			for i := uint8(0); i < tk.Arity; i++ {
				rawArgs[i] = uint32(tk.Children[i])
				children[i] = uint32(c.engine.Find(tk.Children[i]))
			}
			nodes = append(nodes, ExportedENode{
				RawID:    uint32(id),
				Op:       OpName(tk.Op),
				ConstKey: tk.ConstKey,
				Children: children,
				RawArgs:  rawArgs,
			})
		}
		totalENodes += len(nodes)
		classes = append(classes, ExportedEClass{
			ClassID:  uint32(cid),
			Packing:  packing,
			Nodes:    nodes,
			MemberID: memIDs,
		})
	}

	named := make(map[string]uint32, len(c.nameToRaw))
	for k, v := range c.nameToRaw {
		named[k] = uint32(v)
	}
	rootClasses := make(map[string]uint32, len(c.roots))
	for _, r := range c.roots {
		if id, ok := c.nameToRaw[r]; ok && c.engine.IsActiveTerm(id) {
			rootClasses[r] = uint32(c.engine.Find(id))
		}
	}

	return ExportedEGraph{
		CircuitName:  c.circuitName,
		Epoch:        c.engine.Epoch(),
		ActiveGroups: c.ActiveRuleGroups(),
		NamedTerms:   named,
		RootClasses:  rootClasses,
		Classes:      classes,
		NumClasses:   len(classes),
		NumENodes:    totalENodes,
		Stats:        c.engine.Stats(),
	}
}

// FindEquivalentByOp finds a live term in the same e-class as `target` whose top-level operator is `op`.
func (c *Compiler) FindEquivalentByOp(target dred.RawID, op dred.OpID) (dred.RawID, bool) {
	if !c.engine.IsActiveTerm(target) {
		return dred.InvalidRaw, false
	}
	cid := c.engine.Find(target)
	members := c.engine.ClassMembers(cid)
	slices.Sort(members)
	for _, id := range members {
		if tk, ok := c.engine.TermOf(id); ok && tk.Op == op {
			return id, true
		}
	}
	return dred.InvalidRaw, false
}

// EmitProofCertificate extracts a zero-ghost ProofDAG witnessing `a = b` and compiles it into
// a standalone pure Init-only Lean 4.37.0 certificate.
func (c *Compiler) EmitProofCertificate(a, b dred.RawID, opts dred.LeanEmitOptions) (*dred.ProofDAG, string, error) {
	dag, err := c.engine.ExplainDAG(a, b)
	if err != nil {
		return nil, "", err
	}
	if err := c.engine.ValidateProofDAG(dag); err != nil {
		return nil, "", err
	}
	src, err := dred.EmitLeanProof(dag, opts)
	if err != nil {
		return dag, "", err
	}
	return dag, src, nil
}

// BenchmarkDecrementalRetract runs a paired DRed-CC v2 decremental retraction vs fresh full rebuild
// for `groupName` and verifies exact quotient isomorphism across all named circuit terms.
func BenchmarkDecrementalRetract(in CircuitInput, groupName string) (AblationReport, error) {
	if _, ok := LookupRuleGroup(groupName); !ok {
		return AblationReport{}, fmt.Errorf("ckksrules: unknown rule group %q", groupName)
	}

	comp := NewCompiler(in.MaxTermDepth)
	if err := comp.LoadAndSaturate(in); err != nil {
		return AblationReport{}, err
	}
	before := comp.ExportEGraph()

	const benchIters = 100
	t0 := time.Now()
	for iter := 0; iter < benchIters; iter++ {
		if err := comp.RetractRuleGroup(groupName); err != nil {
			return AblationReport{}, err
		}
		if iter+1 < benchIters {
			if err := comp.RestoreRuleGroup(groupName); err != nil {
				return AblationReport{}, err
			}
		}
	}
	retractDur := time.Since(t0)
	invErr := comp.Engine().CheckInvariants()
	after := comp.ExportEGraph()

	// Independent ground-truth fresh rebuild with `groupName` disabled from scratch.
	inDisabled := in
	inDisabled.DisabledGroups = append(slices.Clone(in.DisabledGroups), groupName)
	var fresh *Compiler
	t1 := time.Now()
	for iter := 0; iter < benchIters; iter++ {
		fresh = NewCompiler(in.MaxTermDepth)
		if err := fresh.LoadAndSaturate(inDisabled); err != nil {
			return AblationReport{}, err
		}
	}
	rebuildDur := time.Since(t1)

	// Verify exact quotient isomorphism over all named terms!
	names := make([]string, 0, len(in.Nodes))
	for _, nd := range in.Nodes {
		names = append(names, nd.Name)
	}
	quotientMatches := true
	for i := 0; i < len(names) && quotientMatches; i++ {
		a1, _ := comp.RawIDOf(names[i])
		a2, _ := fresh.RawIDOf(names[i])
		for j := i + 1; j < len(names); j++ {
			b1, _ := comp.RawIDOf(names[j])
			b2, _ := fresh.RawIDOf(names[j])
			if comp.Engine().Equivalent(a1, b1) != fresh.Engine().Equivalent(a2, b2) {
				quotientMatches = false
				break
			}
		}
	}

	return AblationReport{
		CircuitName:       in.Name,
		RetractedGroup:    groupName,
		ActiveGroupsAfter: after.ActiveGroups,
		ClassesBefore:     before.NumClasses,
		ENodesBefore:      before.NumENodes,
		ClassesAfter:      after.NumClasses,
		ENodesAfter:       after.NumENodes,
		RetractMicros:     float64(retractDur.Nanoseconds()) / (float64(benchIters) * 1000.0),
		FullRebuildMicros: float64(rebuildDur.Nanoseconds()) / (float64(benchIters) * 1000.0),
		QuotientMatches:   quotientMatches,
		H3Safe:            comp.CheckH3PackingSafety() == nil,
		InvariantsClean:   invErr == nil,
	}, nil
}
