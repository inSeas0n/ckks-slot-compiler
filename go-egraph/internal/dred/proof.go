// Adapted cleanly from DRed-CC v2 (MIT License, Jordan D. Endres, Zenodo DOI 10.5281/zenodo.25168015).
package dred

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

var (
	ErrInactiveTerm = errors.New("egglog: inactive or unknown term")
	ErrDisconnected = errors.New("egglog: terms are not connected in surviving MSF")
	ErrInvalidProof = errors.New("egglog: proof extraction invariant violated")
)

func formatBaseAxiomID(a, b RawID) string {
	p := canonicalUnionPair(a, b)
	var buf [40]byte
	out := append(buf[:0], "ax_eq_"...)
	out = strconv.AppendUint(out, uint64(p.A), 10)
	out = append(out, '_')
	out = strconv.AppendUint(out, uint64(p.B), 10)
	return string(out)
}

func formatCongAxiomID(u, v RawID) string {
	p := canonicalUnionPair(u, v)
	var buf [40]byte
	out := append(buf[:0], "cong_"...)
	out = strconv.AppendUint(out, uint64(p.A), 10)
	out = append(out, '_')
	out = strconv.AppendUint(out, uint64(p.B), 10)
	return string(out)
}

func sanitizeLeanIdentPart(name string) string {
	if name == "" {
		return "anon"
	}
	var b strings.Builder
	b.Grow(len(name))
	for i := 0; i < len(name); i++ {
		c := name[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' {
			b.WriteByte(c)
		} else {
			b.WriteByte('_')
		}
	}
	return b.String()
}

func formatRuleAxiomID(ruleName string, did DerivID) string {
	return "ax_rule_" + sanitizeLeanIdentPart(ruleName) + "_d" + strconv.FormatUint(uint64(did), 10)
}

func (e *Engine) allocBaseEdge(a, b RawID) EdgeID {
	p := canonicalUnionPair(a, b)
	ep := e.baseUnionEpoch[p]
	if ep == 0 {
		ep = e.epoch
	}
	return e.forest.allocEdge(p.A, p.B, 0, edgeBase, InvalidDeriv, edgeProvInit{
		epoch:    ep,
		ruleName: "base",
		axiomID:  formatBaseAxiomID(p.A, p.B),
	})
}

func (e *Engine) allocCongEdge(u, v RawID, rank uint32) EdgeID {
	tkU := e.terms[u]
	tkV := e.terms[v]
	prov := edgeProvInit{
		epoch:      e.epoch,
		ruleName:   "congruence",
		axiomID:    formatCongAxiomID(u, v),
		op:         tkU.Op,
		childCount: tkU.Arity,
	}
	for i := uint8(0); i < tkU.Arity && i < tkV.Arity && i < MaxTermArity; i++ {
		prov.children[i] = UnionPair{A: tkU.Children[i], B: tkV.Children[i]}
	}
	return e.forest.allocEdge(u, v, rank, edgeCong, InvalidDeriv, prov)
}

func (e *Engine) allocRuleEdge(u, v RawID, rank uint32, did DerivID, ruleName string) EdgeID {
	p := canonicalUnionPair(u, v)
	return e.forest.allocEdge(p.A, p.B, rank, edgeRule, did, edgeProvInit{
		epoch:    e.epoch,
		ruleName: ruleName,
		axiomID:  formatRuleAxiomID(ruleName, did),
	})
}

// ExplainDAG extracts a minimal, deduplicated, topologically ordered, cycle-free ProofDAG
// witnessing equality a = b directly from the surviving Rank-MSF Link-Cut Tree.
// It uses ONLY surviving (non-deleted, non-suspended, non-ghost) edges (Theorem T1 & T4)
// and expands every congruence and rule edge recursively with strictly decreasing rank.
func (e *Engine) ExplainDAG(a, b RawID) (*ProofDAG, error) {
	if !e.IsActiveTerm(a) || !e.IsActiveTerm(b) {
		return nil, fmt.Errorf("%w: (%d, %d)", ErrInactiveTerm, a, b)
	}
	if a != b && e.forest.find(a) != e.forest.find(b) {
		return nil, fmt.Errorf("%w: (%d, %d)", ErrDisconnected, a, b)
	}

	bldr := &proofDAGBuilder{
		e:           e,
		memo:        make(map[UnionPair]int),
		visiting:    make(map[UnionPair]bool),
		usedAxioms:  make(map[string]AxiomRef),
		usedEdgeSet: make(map[EdgeID]struct{}),
		terms:       make(map[RawID]TermKey),
	}
	bldr.recordTermClosure(a)
	bldr.recordTermClosure(b)

	rootID, err := bldr.build(a, b, infRank)
	if err != nil {
		return nil, err
	}

	axioms := make([]AxiomRef, 0, len(bldr.usedAxioms))
	for _, ax := range bldr.usedAxioms {
		axioms = append(axioms, ax)
	}
	slices.SortFunc(axioms, func(x, y AxiomRef) int {
		if x.Kind != y.Kind {
			if x.Kind == "base" {
				return -1
			}
			if y.Kind == "base" {
				return 1
			}
		}
		return strings.Compare(x.AxiomID, y.AxiomID)
	})

	edges := make([]EdgeID, 0, len(bldr.usedEdgeSet))
	for eid := range bldr.usedEdgeSet {
		edges = append(edges, eid)
	}
	slices.Sort(edges)

	return &ProofDAG{
		TargetA:    a,
		TargetB:    b,
		Epoch:      e.epoch,
		RootID:     rootID,
		Nodes:      bldr.nodes,
		UsedAxioms: axioms,
		UsedEdges:  edges,
		Terms:      bldr.terms,
	}, nil
}

type proofDAGBuilder struct {
	e           *Engine
	nodes       []ProofNode
	memo        map[UnionPair]int // ordered pair (Left, Right) -> ProofNode ID
	visiting    map[UnionPair]bool
	usedAxioms  map[string]AxiomRef
	usedEdgeSet map[EdgeID]struct{}
	terms       map[RawID]TermKey
}

func (b *proofDAGBuilder) recordTermClosure(id RawID) {
	if _, seen := b.terms[id]; seen {
		return
	}
	tk, ok := b.e.TermOf(id)
	if !ok {
		return
	}
	b.terms[id] = tk
	for i := uint8(0); i < tk.Arity; i++ {
		b.recordTermClosure(tk.Children[i])
	}
}

func (b *proofDAGBuilder) addNode(nd ProofNode) int {
	nd.ID = len(b.nodes)
	b.nodes = append(b.nodes, nd)
	b.recordTermClosure(nd.Left)
	b.recordTermClosure(nd.Right)
	return nd.ID
}

func (b *proofDAGBuilder) build(from, to RawID, maxRank uint32) (int, error) {
	if from == to {
		dirKey := UnionPair{A: from, B: to}
		if id, ok := b.memo[dirKey]; ok {
			return id, nil
		}
		id := b.addNode(ProofNode{
			Kind:     ProofRefl,
			Left:     from,
			Right:    to,
			Rank:     0,
			EdgeID:   InvalidEdge,
			Epoch:    b.e.epoch,
			RuleName: "refl",
		})
		b.memo[dirKey] = id
		return id, nil
	}

	dirKey := UnionPair{A: from, B: to}
	if id, ok := b.memo[dirKey]; ok {
		if b.nodes[id].Rank < maxRank {
			return id, nil
		}
	}

	visitKey := canonicalUnionPair(from, to)
	if b.visiting[visitKey] {
		return -1, fmt.Errorf("%w: cycle detected explaining (%d, %d)", ErrInvalidProof, from, to)
	}
	b.visiting[visitKey] = true
	defer delete(b.visiting, visitKey)

	edges, ok := b.e.forest.treePathEdges(from, to)
	if !ok {
		return -1, fmt.Errorf("%w: (%d, %d)", ErrDisconnected, from, to)
	}
	if len(edges) == 0 {
		return -1, fmt.Errorf("%w: empty MSF path for distinct (%d, %d)", ErrInvalidProof, from, to)
	}

	stepIDs := make([]int, 0, len(edges))
	var pathMaxRank uint32
	cur := from
	for _, eid := range edges {
		er := &b.e.forest.edges[eid]
		if !er.alive || er.suspended || !er.inTree {
			return -1, fmt.Errorf("%w: non-surviving edge %d on MSF path", ErrInvalidProof, eid)
		}
		if er.rank >= maxRank {
			return -1, fmt.Errorf("%w: edge %d rank %d violates strict bound < %d", ErrInvalidProof, eid, er.rank, maxRank)
		}
		var next RawID
		var reversed bool
		if er.u == cur {
			next = er.v
			reversed = false
		} else if er.v == cur {
			next = er.u
			reversed = true
		} else {
			return -1, fmt.Errorf("%w: discontinuous edge %d (%d-%d) at vertex %d", ErrInvalidProof, eid, er.u, er.v, cur)
		}

		stepID, err := b.buildEdgeStep(eid, er, cur, next, reversed)
		if err != nil {
			return -1, err
		}
		b.usedEdgeSet[eid] = struct{}{}
		stepIDs = append(stepIDs, stepID)
		if er.rank > pathMaxRank {
			pathMaxRank = er.rank
		}
		cur = next
	}
	if cur != to {
		return -1, fmt.Errorf("%w: MSF path ended at %d, want %d", ErrInvalidProof, cur, to)
	}

	var resultID int
	if len(stepIDs) == 1 {
		resultID = stepIDs[0]
	} else {
		resultID = b.addNode(ProofNode{
			Kind:     ProofTrans,
			Left:     from,
			Right:    to,
			Rank:     pathMaxRank,
			EdgeID:   InvalidEdge,
			Epoch:    b.e.epoch,
			RuleName: "trans",
			Children: stepIDs,
		})
	}
	b.memo[dirKey] = resultID
	return resultID, nil
}

func (b *proofDAGBuilder) buildEdgeStep(eid EdgeID, er *edgeRec, from, to RawID, reversed bool) (int, error) {
	dirKey := UnionPair{A: from, B: to}
	if id, ok := b.memo[dirKey]; ok && b.nodes[id].Rank <= er.rank {
		return id, nil
	}

	switch er.kind {
	case edgeBase:
		p := canonicalUnionPair(er.u, er.v)
		if b.e.baseUnionCount[p] <= 0 {
			return -1, fmt.Errorf("%w: retracted base edge %d (%d, %d) leaked into MSF", ErrInvalidProof, eid, er.u, er.v)
		}
		axID := er.axiomID
		if axID == "" {
			axID = formatBaseAxiomID(er.u, er.v)
		}
		b.usedAxioms[axID] = AxiomRef{
			AxiomID:   axID,
			Kind:      "base",
			RuleName:  "base",
			Epoch:     er.epoch,
			Rank:      0,
			EndpointA: er.u,
			EndpointB: er.v,
		}
		id := b.addNode(ProofNode{
			Kind:      ProofBase,
			Left:      from,
			Right:     to,
			Rank:      0,
			EdgeID:    eid,
			Epoch:     er.epoch,
			AxiomID:   axID,
			RuleName:  "base",
			EndpointA: er.u,
			EndpointB: er.v,
			Reversed:  reversed,
		})
		b.memo[dirKey] = id
		return id, nil

	case edgeCong:
		tkFrom := b.e.terms[from]
		tkTo := b.e.terms[to]
		if tkFrom.Op != tkTo.Op || tkFrom.Arity != tkTo.Arity || tkFrom.Arity == 0 {
			return -1, fmt.Errorf("%w: congruence edge %d op/arity mismatch between %d and %d", ErrInvalidProof, eid, from, to)
		}
		childNodes := make([]int, tkFrom.Arity)
		congChildren := make([]UnionPair, tkFrom.Arity)
		for i := uint8(0); i < tkFrom.Arity; i++ {
			cA, cB := tkFrom.Children[i], tkTo.Children[i]
			congChildren[i] = UnionPair{A: cA, B: cB}
			cid, err := b.build(cA, cB, er.rank)
			if err != nil {
				return -1, fmt.Errorf("%w: congruence child %d (%d=%d) for edge %d: %v", ErrInvalidProof, i, cA, cB, eid, err)
			}
			childNodes[i] = cid
		}
		axID := er.axiomID
		if axID == "" {
			axID = formatCongAxiomID(er.u, er.v)
		}
		id := b.addNode(ProofNode{
			Kind:               ProofCong,
			Left:               from,
			Right:              to,
			Rank:               er.rank,
			EdgeID:             eid,
			Epoch:              er.epoch,
			AxiomID:            axID,
			RuleName:           "congruence",
			EndpointA:          er.u,
			EndpointB:          er.v,
			Reversed:           reversed,
			Op:                 tkFrom.Op,
			Arity:              tkFrom.Arity,
			CongruenceChildren: congChildren,
			Children:           childNodes,
		})
		b.memo[dirKey] = id
		return id, nil

	case edgeRule:
		if er.derivID == InvalidDeriv || int(er.derivID) >= len(b.e.derivs) {
			return -1, fmt.Errorf("%w: rule edge %d missing derivID", ErrInvalidProof, eid)
		}
		d := &b.e.derivs[er.derivID]
		if !d.alive {
			return -1, fmt.Errorf("%w: retracted rule derivation %d on edge %d", ErrInvalidProof, er.derivID, eid)
		}
		ruleName := er.ruleName
		if ruleName == "" && d.ruleIdx >= 0 && d.ruleIdx < len(b.e.rules) {
			ruleName = b.e.rules[d.ruleIdx].Name
		}
		axID := er.axiomID
		if axID == "" {
			axID = formatRuleAxiomID(ruleName, er.derivID)
		}
		var childNodes []int
		var premises []UnionPair
		for _, ep := range d.eqPairs {
			if ep.A == ep.B {
				continue
			}
			cid, err := b.build(ep.A, ep.B, er.rank)
			if err != nil {
				return -1, fmt.Errorf("%w: rule %q premise (%d=%d) for edge %d: %v", ErrInvalidProof, ruleName, ep.A, ep.B, eid, err)
			}
			childNodes = append(childNodes, cid)
			premises = append(premises, ep)
		}
		b.usedAxioms[axID] = AxiomRef{
			AxiomID:   axID,
			Kind:      "rule",
			RuleName:  ruleName,
			Epoch:     er.epoch,
			Rank:      er.rank,
			EndpointA: er.u,
			EndpointB: er.v,
			Premises:  premises,
		}
		id := b.addNode(ProofNode{
			Kind:      ProofRule,
			Left:      from,
			Right:     to,
			Rank:      er.rank,
			EdgeID:    eid,
			Epoch:     er.epoch,
			AxiomID:   axID,
			RuleName:  ruleName,
			EndpointA: er.u,
			EndpointB: er.v,
			Reversed:  reversed,
			Children:  childNodes,
		})
		b.memo[dirKey] = id
		return id, nil

	default:
		return -1, fmt.Errorf("%w: unknown edge kind %d on edge %d", ErrInvalidProof, er.kind, eid)
	}
}

// VerifyStructure independently audits a ProofDAG for topological acyclicity, endpoint soundness,
// strict rank decrease across congruence/rule premises, and congruence signature fidelity.
func (dag *ProofDAG) VerifyStructure() error {
	if dag == nil {
		return fmt.Errorf("%w: nil ProofDAG", ErrInvalidProof)
	}
	if len(dag.Nodes) == 0 {
		return fmt.Errorf("%w: empty ProofDAG", ErrInvalidProof)
	}
	if dag.RootID < 0 || dag.RootID >= len(dag.Nodes) {
		return fmt.Errorf("%w: RootID %d out of range [0,%d)", ErrInvalidProof, dag.RootID, len(dag.Nodes))
	}
	root := dag.Nodes[dag.RootID]
	if root.Left != dag.TargetA || root.Right != dag.TargetB {
		return fmt.Errorf("%w: root proves (%d=%d), want (%d=%d)", ErrInvalidProof, root.Left, root.Right, dag.TargetA, dag.TargetB)
	}

	axiomSet := make(map[string]AxiomRef, len(dag.UsedAxioms))
	for _, ax := range dag.UsedAxioms {
		axiomSet[ax.AxiomID] = ax
	}

	// Verify strict topological order (every child ID < parent ID) + explicit DFS acyclicity + local rule soundness.
	for i, nd := range dag.Nodes {
		if nd.ID != i {
			return fmt.Errorf("%w: node[%d].ID = %d", ErrInvalidProof, i, nd.ID)
		}
		for _, cid := range nd.Children {
			if cid < 0 || cid >= i {
				return fmt.Errorf("%w: node %d references non-topological child %d (possible cycle)", ErrInvalidProof, i, cid)
			}
		}
		switch nd.Kind {
		case ProofRefl:
			if nd.Left != nd.Right {
				return fmt.Errorf("%w: ProofRefl node %d has distinct endpoints (%d, %d)", ErrInvalidProof, i, nd.Left, nd.Right)
			}
		case ProofBase:
			if nd.Rank != 0 {
				return fmt.Errorf("%w: ProofBase node %d has non-zero rank %d", ErrInvalidProof, i, nd.Rank)
			}
			if _, ok := axiomSet[nd.AxiomID]; !ok {
				return fmt.Errorf("%w: ProofBase node %d cites undeclared axiom %q", ErrInvalidProof, i, nd.AxiomID)
			}
			if nd.Reversed {
				if nd.Left != nd.EndpointB || nd.Right != nd.EndpointA {
					return fmt.Errorf("%w: reversed ProofBase node %d endpoints mismatch", ErrInvalidProof, i)
				}
			} else if nd.Left != nd.EndpointA || nd.Right != nd.EndpointB {
				return fmt.Errorf("%w: ProofBase node %d endpoints mismatch", ErrInvalidProof, i)
			}
		case ProofCong:
			tkL, okL := dag.Terms[nd.Left]
			tkR, okR := dag.Terms[nd.Right]
			if !okL || !okR || tkL.Op != nd.Op || tkR.Op != nd.Op || tkL.Arity != nd.Arity || tkR.Arity != nd.Arity {
				return fmt.Errorf("%w: ProofCong node %d term signature mismatch", ErrInvalidProof, i)
			}
			if len(nd.Children) != int(nd.Arity) {
				return fmt.Errorf("%w: ProofCong node %d has %d children, want arity %d", ErrInvalidProof, i, len(nd.Children), nd.Arity)
			}
			for argIdx := uint8(0); argIdx < nd.Arity; argIdx++ {
				ch := dag.Nodes[nd.Children[argIdx]]
				if ch.Left != tkL.Children[argIdx] || ch.Right != tkR.Children[argIdx] {
					return fmt.Errorf("%w: ProofCong node %d child %d proves (%d=%d), want (%d=%d)",
						ErrInvalidProof, i, argIdx, ch.Left, ch.Right, tkL.Children[argIdx], tkR.Children[argIdx])
				}
				if ch.Rank >= nd.Rank {
					return fmt.Errorf("%w: ProofCong node %d child %d rank %d >= parent rank %d", ErrInvalidProof, i, argIdx, ch.Rank, nd.Rank)
				}
			}
		case ProofRule:
			if _, ok := axiomSet[nd.AxiomID]; !ok {
				return fmt.Errorf("%w: ProofRule node %d cites undeclared axiom %q", ErrInvalidProof, i, nd.AxiomID)
			}
			if nd.Reversed {
				if nd.Left != nd.EndpointB || nd.Right != nd.EndpointA {
					return fmt.Errorf("%w: reversed ProofRule node %d endpoints mismatch", ErrInvalidProof, i)
				}
			} else if nd.Left != nd.EndpointA || nd.Right != nd.EndpointB {
				return fmt.Errorf("%w: ProofRule node %d endpoints mismatch", ErrInvalidProof, i)
			}
			for _, cid := range nd.Children {
				if dag.Nodes[cid].Rank >= nd.Rank {
					return fmt.Errorf("%w: ProofRule node %d premise %d rank %d >= parent rank %d", ErrInvalidProof, i, cid, dag.Nodes[cid].Rank, nd.Rank)
				}
			}
		case ProofTrans:
			if len(nd.Children) < 2 {
				return fmt.Errorf("%w: ProofTrans node %d has %d steps (need >= 2)", ErrInvalidProof, i, len(nd.Children))
			}
			cur := nd.Left
			for k, cid := range nd.Children {
				ch := dag.Nodes[cid]
				if ch.Left != cur {
					return fmt.Errorf("%w: ProofTrans node %d step %d starts at %d, want %d", ErrInvalidProof, i, k, ch.Left, cur)
				}
				if ch.Rank > nd.Rank {
					return fmt.Errorf("%w: ProofTrans node %d step %d rank %d > chain rank %d", ErrInvalidProof, i, k, ch.Rank, nd.Rank)
				}
				cur = ch.Right
			}
			if cur != nd.Right {
				return fmt.Errorf("%w: ProofTrans node %d ends at %d, want %d", ErrInvalidProof, i, cur, nd.Right)
			}
		default:
			return fmt.Errorf("%w: unknown ProofNodeKind %d", ErrInvalidProof, nd.Kind)
		}
	}

	// Explicit 3-color DFS acyclicity audit from RootID.
	color := make([]uint8, len(dag.Nodes)) // 0=white, 1=gray, 2=black
	var dfs func(int) error
	dfs = func(u int) error {
		color[u] = 1
		for _, v := range dag.Nodes[u].Children {
			if color[v] == 1 {
				return fmt.Errorf("%w: DFS cycle detected at node %d -> %d", ErrInvalidProof, u, v)
			}
			if color[v] == 0 {
				if err := dfs(v); err != nil {
					return err
				}
			}
		}
		color[u] = 2
		return nil
	}
	return dfs(dag.RootID)
}

// ValidateProofDAG checks both structural acyclicity/soundness AND live zero-ghost validity
// against the Engine's current surviving base EDB, MSF edges, and rule derivations.
func (e *Engine) ValidateProofDAG(dag *ProofDAG) error {
	if err := dag.VerifyStructure(); err != nil {
		return err
	}
	if !e.IsActiveTerm(dag.TargetA) || !e.IsActiveTerm(dag.TargetB) {
		return fmt.Errorf("%w: target terms (%d, %d) inactive", ErrInvalidProof, dag.TargetA, dag.TargetB)
	}
	if !e.Equivalent(dag.TargetA, dag.TargetB) {
		return fmt.Errorf("%w: target terms (%d, %d) are disconnected in current state", ErrInvalidProof, dag.TargetA, dag.TargetB)
	}
	for _, eid := range dag.UsedEdges {
		if !e.IsEdgeAlive(eid) {
			return fmt.Errorf("%w: proof cites dead/retracted edge %d", ErrInvalidProof, eid)
		}
	}
	for _, nd := range dag.Nodes {
		if !e.IsActiveTerm(nd.Left) || !e.IsActiveTerm(nd.Right) {
			return fmt.Errorf("%w: node %d references inactive term (%d, %d)", ErrInvalidProof, nd.ID, nd.Left, nd.Right)
		}
		if nd.EdgeID != InvalidEdge {
			if !e.IsEdgeAlive(nd.EdgeID) {
				return fmt.Errorf("%w: node %d cites dead/retracted edge %d", ErrInvalidProof, nd.ID, nd.EdgeID)
			}
		}
		switch nd.Kind {
		case ProofBase:
			if e.baseUnionCount[canonicalUnionPair(nd.EndpointA, nd.EndpointB)] <= 0 {
				return fmt.Errorf("%w: node %d cites retracted base axiom %s", ErrInvalidProof, nd.ID, nd.AxiomID)
			}
		case ProofRule:
			er := &e.forest.edges[nd.EdgeID]
			if er.derivID == InvalidDeriv || !e.derivs[er.derivID].alive {
				return fmt.Errorf("%w: node %d cites retracted rule derivation %s", ErrInvalidProof, nd.ID, nd.AxiomID)
			}
		}
	}
	return nil
}
