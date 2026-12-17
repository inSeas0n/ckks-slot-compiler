// Adapted cleanly from DRed-CC v2 (MIT License, Jordan D. Endres, Zenodo DOI 10.5281/zenodo.25168015).
package dred

import "fmt"

type adjEntry struct {
	eid    EdgeID
	to     RawID
	rank   uint32
	isBase bool
}

type edgeRec struct {
	u, v       RawID
	rank       uint32
	kind       edgeKind
	alive      bool
	inTree     bool
	suspended  bool
	derivID    DerivID
	epoch      uint64
	ruleName   string
	axiomID    string
	op         OpID
	childCount uint8
	children   [MaxTermArity]UnionPair

	lctEdge uint32
	heUV    uint32
	heVU    uint32
}

type edgeProvInit struct {
	epoch      uint64
	ruleName   string
	axiomID    string
	op         OpID
	childCount uint8
	children   [MaxTermArity]UnionPair
}

type vData struct {
	active     bool
	inTierL    bool
	tierSClass ClassID
	lct        uint32
	ett        uint32

	treeAdj    []adjEntry
	nonTreeAdj []adjEntry
	valLat     [MaxLattices]uint64
	activeUse  bool
	derivedDeg uint32
}

type tierSComp struct {
	id         ClassID
	members    []RawID
	inlineMem  [4]RawID
	subLat     [MaxLattices]uint64
	derivedDeg uint32
}

const maxTierSPool = 4096

// addEdgeResult describes the outcome of inserting an edge into the MSF.
type addEdgeResult struct {
	merged        bool
	keptClass     ClassID
	droppedClass  ClassID
	smallMembers  []RawID // populated only when merged == true (members that moved from droppedClass -> keptClass)
	evictedEdge   EdgeID  // != InvalidEdge if MSF cycle-max eviction occurred
	preKeptLat    [MaxLattices]uint64
	preDroppedLat [MaxLattices]uint64
}

// cutResult describes the outcome of cutting an MSF tree edge at maxRepairRank.
type cutResult struct {
	repaired          bool
	replacementEdge   EdgeID
	largeClass        ClassID
	smallClass        ClassID
	smallMembers      []RawID
	suspendedCrossing []EdgeID // higher-rank (> maxRepairRank) non-tree edges crossing the cut, removed from active nonTreeAdj
	preSplitLat       [MaxLattices]uint64
}

// connForest implements Adaptive Two-Tier Minimum-Rank Spanning Forest dynamic connectivity:
//   - Tier-S (|C| <= PromoteThreshold): flat slice members, O(1) Find, cache-hot tree BFS & dual-BFS
//   - Tier-L (|C| > PromoteThreshold, demote <= DemoteThreshold): Sleator-Tarjan LCT + Treap ETT
//     with O(1) root subSize/subLat/subDerivedDeg and stable *ComponentHeader classIDs.
type connForest struct {
	cfg          Config
	stats        *Stats
	nextClass    ClassID
	prioSeq      uint64
	verts        []vData
	edges        []edgeRec
	tierS        map[ClassID]*tierSComp
	tierL        map[ClassID]uint32
	tierSPool    []*tierSComp
	mergeScratch []RawID
	bfsStamp     uint32
	bfsSide      []uint32 // reusable stamp arrays for zero-alloc Tier-S BFS / dual-BFS
	bfsParentV   []RawID
	bfsParentE   []EdgeID
	bfsParentR   []uint32

	// Strictly noscan flat uint32 arenas + intrusive free-lists for Tier-L LCT/ETT/Header nodes.
	// Index 0 is reserved as the nil sentinel (nilLCT / nilETT / nilHdr).
	lctArena []lctNode
	lctFree  uint32
	ettArena []ettNode
	ettFree  uint32
	hdrArena []ComponentHeader
	hdrFree  []uint32
}

func (f *connForest) allocLCTVertex(v RawID) uint32 {
	idx := f.allocLCTNode()
	f.lctArena[idx] = lctNode{
		raw:     v,
		eid:     InvalidEdge,
		maxEdge: InvalidEdge,
	}
	return idx
}

func (f *connForest) allocLCTEdge(eid EdgeID, rank uint32, epoch uint64) uint32 {
	idx := f.allocLCTNode()
	f.lctArena[idx] = lctNode{
		epoch:   epoch,
		raw:     InvalidRaw,
		eid:     eid,
		rank:    rank,
		maxRank: rank,
		maxEdge: eid,
		flags:   lctFlagIsEdge,
	}
	return idx
}

func (f *connForest) allocLCTNode() uint32 {
	if f.lctFree != nilLCT {
		idx := f.lctFree
		f.lctFree = f.lctArena[idx].parent
		return idx
	}
	idx := uint32(len(f.lctArena))
	f.lctArena = append(f.lctArena, lctNode{})
	return idx
}

func (f *connForest) freeLCT(idx uint32) {
	if idx == nilLCT {
		return
	}
	f.lctArena[idx] = lctNode{parent: f.lctFree}
	f.lctFree = idx
}

func (f *connForest) allocETTNode() uint32 {
	if f.ettFree != nilETT {
		idx := f.ettFree
		f.ettFree = f.ettArena[idx].parent
		return idx
	}
	idx := uint32(len(f.ettArena))
	f.ettArena = append(f.ettArena, ettNode{})
	return idx
}

func (f *connForest) allocETTEdge(eid EdgeID) uint32 {
	idx := f.allocETTNode()
	f.ettArena[idx] = ettNode{
		prio:      f.nextPrio(),
		nodeCount: 1,
		raw:       InvalidRaw,
		eid:       eid,
	}
	return idx
}

func (f *connForest) freeETT(idx uint32) {
	if idx == nilETT {
		return
	}
	f.ettArena[idx] = ettNode{parent: f.ettFree}
	f.ettFree = idx
}

func (f *connForest) allocHeader(cid ClassID) uint32 {
	if n := len(f.hdrFree); n > 0 {
		idx := f.hdrFree[n-1]
		f.hdrFree = f.hdrFree[:n-1]
		f.hdrArena[idx] = ComponentHeader{classID: cid}
		return idx
	}
	idx := uint32(len(f.hdrArena))
	f.hdrArena = append(f.hdrArena, ComponentHeader{classID: cid})
	return idx
}

func (f *connForest) freeHeader(idx uint32) {
	if idx == nilHdr {
		return
	}
	f.hdrArena[idx] = ComponentHeader{}
	f.hdrFree = append(f.hdrFree, idx)
}

func newConnForest(cfg Config, stats *Stats) *connForest {
	return &connForest{
		cfg:      cfg,
		stats:    stats,
		tierS:    make(map[ClassID]*tierSComp),
		tierL:    make(map[ClassID]uint32),
		lctArena: make([]lctNode, 1, 64),
		ettArena: make([]ettNode, 1, 64),
		hdrArena: make([]ComponentHeader, 1, 16),
	}
}

func (f *connForest) allocTierSComp(cid ClassID, first RawID) *tierSComp {
	var sc *tierSComp
	if n := len(f.tierSPool); n > 0 {
		sc = f.tierSPool[n-1]
		f.tierSPool[n-1] = nil
		f.tierSPool = f.tierSPool[:n-1]
		sc.id = cid
		sc.subLat = [MaxLattices]uint64{}
		sc.derivedDeg = 0
	} else {
		sc = &tierSComp{id: cid}
	}
	sc.inlineMem[0] = first
	sc.members = sc.inlineMem[:1]
	return sc
}

func (f *connForest) allocTierSCompSlice(cid ClassID, members []RawID, subLat [MaxLattices]uint64, derivedDeg uint32) *tierSComp {
	var sc *tierSComp
	if n := len(f.tierSPool); n > 0 {
		sc = f.tierSPool[n-1]
		f.tierSPool[n-1] = nil
		f.tierSPool = f.tierSPool[:n-1]
		sc.id = cid
		sc.members = members
		sc.subLat = subLat
		sc.derivedDeg = derivedDeg
		return sc
	}
	return &tierSComp{
		id:         cid,
		members:    members,
		subLat:     subLat,
		derivedDeg: derivedDeg,
	}
}

func (f *connForest) freeTierSComp(sc *tierSComp) {
	if sc == nil || len(f.tierSPool) >= maxTierSPool {
		return
	}
	sc.members = nil
	f.tierSPool = append(f.tierSPool, sc)
}

func (f *connForest) reset(numTerms int) {
	f.nextClass = 0
	f.prioSeq = 0
	if cap(f.verts) >= numTerms {
		oldLen := len(f.verts)
		f.verts = f.verts[:numTerms]
		for i := range f.verts {
			var ta, nta []adjEntry
			if i < oldLen {
				ta = f.verts[i].treeAdj[:0]
				nta = f.verts[i].nonTreeAdj[:0]
			}
			f.verts[i] = vData{
				tierSClass: InvalidClass,
				treeAdj:    ta,
				nonTreeAdj: nta,
			}
		}
	} else {
		f.verts = make([]vData, numTerms)
		for i := range f.verts {
			f.verts[i].tierSClass = InvalidClass
		}
	}
	clear(f.edges)
	f.edges = f.edges[:0]
	if f.tierS == nil {
		f.tierS = make(map[ClassID]*tierSComp)
	} else {
		for _, sc := range f.tierS {
			f.freeTierSComp(sc)
		}
		clear(f.tierS)
	}
	if f.tierL == nil {
		f.tierL = make(map[ClassID]uint32)
	} else {
		clear(f.tierL)
	}
	if len(f.lctArena) == 0 {
		f.lctArena = make([]lctNode, 1, 64)
	} else {
		f.lctArena = f.lctArena[:1]
	}
	f.lctFree = nilLCT
	if len(f.ettArena) == 0 {
		f.ettArena = make([]ettNode, 1, 64)
	} else {
		f.ettArena = f.ettArena[:1]
	}
	f.ettFree = nilETT
	if len(f.hdrArena) == 0 {
		f.hdrArena = make([]ComponentHeader, 1, 16)
	} else {
		f.hdrArena = f.hdrArena[:1]
	}
	f.hdrFree = f.hdrFree[:0]
	f.bfsStamp = 0
	if cap(f.bfsSide) >= numTerms {
		f.bfsSide = f.bfsSide[:numTerms]
		clear(f.bfsSide)
	} else {
		f.bfsSide = make([]uint32, numTerms)
	}
	if cap(f.bfsParentV) >= numTerms {
		f.bfsParentV = f.bfsParentV[:numTerms]
		clear(f.bfsParentV)
	} else {
		f.bfsParentV = make([]RawID, numTerms)
	}
	if cap(f.bfsParentE) >= numTerms {
		f.bfsParentE = f.bfsParentE[:numTerms]
		clear(f.bfsParentE)
	} else {
		f.bfsParentE = make([]EdgeID, numTerms)
	}
	if cap(f.bfsParentR) >= numTerms {
		f.bfsParentR = f.bfsParentR[:numTerms]
		clear(f.bfsParentR)
	} else {
		f.bfsParentR = make([]uint32, numTerms)
	}
}

func (f *connForest) nextPrio() uint64 {
	f.prioSeq++
	return splitmix64(f.prioSeq)
}

func (f *connForest) allocClassID() ClassID {
	id := f.nextClass
	f.nextClass++
	return id
}

func (f *connForest) ensureVertCapacity(id RawID) {
	need := int(id) + 1
	if need <= len(f.verts) {
		return
	}
	oldLen := len(f.verts)
	if need <= cap(f.verts) {
		f.verts = f.verts[:need]
		for i := oldLen; i < need; i++ {
			f.verts[i] = vData{tierSClass: InvalidClass}
		}
		f.bfsSide = f.bfsSide[:need]
		clear(f.bfsSide[oldLen:need])
		f.bfsParentV = f.bfsParentV[:need]
		clear(f.bfsParentV[oldLen:need])
		f.bfsParentE = f.bfsParentE[:need]
		clear(f.bfsParentE[oldLen:need])
		f.bfsParentR = f.bfsParentR[:need]
		clear(f.bfsParentR[oldLen:need])
		return
	}
	newCap := cap(f.verts) * 2
	if newCap < need {
		newCap = need
	}
	if newCap < 64 {
		newCap = 64
	}
	gv := make([]vData, need, newCap)
	copy(gv, f.verts)
	for i := oldLen; i < need; i++ {
		gv[i].tierSClass = InvalidClass
	}
	f.verts = gv

	gs := make([]uint32, need, newCap)
	copy(gs, f.bfsSide)
	f.bfsSide = gs

	gpv := make([]RawID, need, newCap)
	copy(gpv, f.bfsParentV)
	f.bfsParentV = gpv

	gpe := make([]EdgeID, need, newCap)
	copy(gpe, f.bfsParentE)
	f.bfsParentE = gpe

	gpr := make([]uint32, need, newCap)
	copy(gpr, f.bfsParentR)
	f.bfsParentR = gpr
}

func (f *connForest) nextStamp() uint32 {
	f.bfsStamp += 2
	if f.bfsStamp >= ^uint32(0)-4 {
		clear(f.bfsSide)
		f.bfsStamp = 2
	}
	return f.bfsStamp
}

func (f *connForest) ensureVertex(id RawID) ClassID {
	f.ensureVertCapacity(id)
	vd := &f.verts[id]
	if vd.active {
		return f.find(id)
	}
	cid := f.allocClassID()
	vd.active = true
	vd.inTierL = false
	vd.tierSClass = cid
	vd.lct = nilLCT
	vd.ett = nilETT
	vd.treeAdj = vd.treeAdj[:0]
	vd.nonTreeAdj = vd.nonTreeAdj[:0]
	vd.valLat = [MaxLattices]uint64{}
	vd.activeUse = false
	vd.derivedDeg = 0
	f.tierS[cid] = f.allocTierSComp(cid, id)
	return cid
}

// removeIsolatedVertex deactivates a dead vertex after all its incident edges are removed.
func (f *connForest) removeIsolatedVertex(id RawID) {
	if int(id) >= len(f.verts) || !f.verts[id].active {
		return
	}
	vd := &f.verts[id]
	if len(vd.treeAdj) > 0 || len(vd.nonTreeAdj) > 0 {
		panic(fmt.Sprintf("egglog: removeIsolatedVertex(%d) with live edges (tree=%d nonTree=%d)", id, len(vd.treeAdj), len(vd.nonTreeAdj)))
	}
	if vd.inTierL {
		root := ettFindRoot(f.ettArena, vd.ett)
		if root != nilETT {
			if hIdx := f.ettArena[root].headerIdx; hIdx != nilHdr {
				delete(f.tierL, f.hdrArena[hIdx].classID)
				f.freeHeader(hIdx)
			}
		}
		f.freeLCT(vd.lct)
		f.freeETT(vd.ett)
	} else if vd.tierSClass != InvalidClass {
		sc := f.tierS[vd.tierSClass]
		delete(f.tierS, vd.tierSClass)
		f.freeTierSComp(sc)
	}
	vd.active = false
	vd.inTierL = false
	vd.tierSClass = InvalidClass
	vd.lct = nilLCT
	vd.ett = nilETT
	vd.valLat = [MaxLattices]uint64{}
	vd.activeUse = false
	vd.derivedDeg = 0
}

func (f *connForest) isActiveVertex(id RawID) bool {
	return int(id) < len(f.verts) && f.verts[id].active
}

func (f *connForest) find(id RawID) ClassID {
	if int(id) >= len(f.verts) || !f.verts[id].active {
		return InvalidClass
	}
	vd := &f.verts[id]
	if !vd.inTierL {
		return vd.tierSClass
	}
	root := ettFindRoot(f.ettArena, vd.ett)
	return f.hdrArena[f.ettArena[root].headerIdx].classID
}

func (f *connForest) classSize(c ClassID) int {
	if sc, ok := f.tierS[c]; ok {
		return len(sc.members)
	}
	if hIdx, ok := f.tierL[c]; ok {
		if root := f.hdrArena[hIdx].ettRoot; root != nilETT {
			return int(f.ettArena[root].subSize)
		}
	}
	return 0
}

func (f *connForest) classMembers(c ClassID) []RawID {
	if sc, ok := f.tierS[c]; ok {
		out := make([]RawID, len(sc.members))
		copy(out, sc.members)
		return out
	}
	if hIdx, ok := f.tierL[c]; ok {
		if root := f.hdrArena[hIdx].ettRoot; root != nilETT {
			out := make([]RawID, 0, f.ettArena[root].subSize)
			ettForEachVertex(f.ettArena, root, func(v RawID) {
				out = append(out, v)
			})
			return out
		}
	}
	return nil
}

// forEachClassMember visits every vertex in class c without allocating a member copy.
// Callers must not mutate class membership during traversal.
func (f *connForest) forEachClassMember(c ClassID, fn func(RawID)) {
	if sc, ok := f.tierS[c]; ok {
		for _, m := range sc.members {
			fn(m)
		}
		return
	}
	if hIdx, ok := f.tierL[c]; ok {
		if root := f.hdrArena[hIdx].ettRoot; root != nilETT {
			ettForEachVertex(f.ettArena, root, fn)
		}
	}
}

func (f *connForest) classRepVertex(c ClassID) RawID {
	if sc, ok := f.tierS[c]; ok && len(sc.members) > 0 {
		return sc.members[0]
	}
	if hIdx, ok := f.tierL[c]; ok {
		cur := f.hdrArena[hIdx].ettRoot
		for cur != nilETT {
			n := &f.ettArena[cur]
			if n.left != nilETT && f.ettArena[n.left].subSize > 0 {
				cur = n.left
				continue
			}
			if (n.flags & ettFlagVertex) != 0 {
				return n.raw
			}
			cur = n.right
		}
	}
	return InvalidRaw
}

func (f *connForest) classLattices(c ClassID) [MaxLattices]uint64 {
	if sc, ok := f.tierS[c]; ok {
		return sc.subLat
	}
	if hIdx, ok := f.tierL[c]; ok {
		if root := f.hdrArena[hIdx].ettRoot; root != nilETT {
			return f.ettArena[root].subLat
		}
	}
	return [MaxLattices]uint64{}
}

func (f *connForest) classDerivedEdgeCount(c ClassID) uint32 {
	if sc, ok := f.tierS[c]; ok {
		return sc.derivedDeg / 2
	}
	if hIdx, ok := f.tierL[c]; ok {
		if root := f.hdrArena[hIdx].ettRoot; root != nilETT {
			return f.ettArena[root].subDerivedD / 2
		}
	}
	return 0
}

func (f *connForest) setVertexLat(v RawID, lat LatID, bits uint64) {
	if int(v) >= len(f.verts) || !f.verts[v].active {
		return
	}
	vd := &f.verts[v]
	old := vd.valLat[lat]
	if old == bits {
		return
	}
	vd.valLat[lat] = bits
	if vd.inTierL {
		f.ettArena[vd.ett].valLat[lat] = bits
		ettUpdateUp(f.ettArena, vd.ett)
		return
	}
	sc := f.tierS[vd.tierSClass]
	if sc == nil {
		return
	}
	if (old &^ bits) == 0 {
		sc.subLat[lat] |= bits
		return
	}
	var acc uint64
	for _, m := range sc.members {
		acc |= f.verts[m].valLat[lat]
	}
	sc.subLat[lat] = acc
}

func (f *connForest) setVertexActiveUse(v RawID, active bool) {
	if int(v) >= len(f.verts) || !f.verts[v].active {
		return
	}
	vd := &f.verts[v]
	if vd.activeUse == active {
		return
	}
	vd.activeUse = active
	if vd.inTierL {
		if active {
			f.ettArena[vd.ett].flags |= ettFlagSelfActive
		} else {
			f.ettArena[vd.ett].flags &^= ettFlagSelfActive
		}
		ettUpdateUp(f.ettArena, vd.ett)
	}
}

func (f *connForest) updateDerivedDeg(v RawID, delta int) {
	vd := &f.verts[v]
	if delta > 0 {
		vd.derivedDeg += uint32(delta)
	} else {
		vd.derivedDeg -= uint32(-delta)
	}
	if vd.inTierL {
		f.ettArena[vd.ett].selfDerivedD = vd.derivedDeg
		ettUpdateUp(f.ettArena, vd.ett)
	} else if sc := f.tierS[vd.tierSClass]; sc != nil {
		if delta > 0 {
			sc.derivedDeg += uint32(delta)
		} else {
			sc.derivedDeg -= uint32(-delta)
		}
	}
}

func (f *connForest) syncNonTreeFlag(v RawID) {
	vd := &f.verts[v]
	if vd.inTierL {
		has := len(vd.nonTreeAdj) > 0
		cur := (f.ettArena[vd.ett].flags & ettFlagSelfNonTree) != 0
		if cur != has {
			if has {
				f.ettArena[vd.ett].flags |= ettFlagSelfNonTree
			} else {
				f.ettArena[vd.ett].flags &^= ettFlagSelfNonTree
			}
			ettUpdateUp(f.ettArena, vd.ett)
		}
	}
}

func (f *connForest) allocEdge(u, v RawID, rank uint32, kind edgeKind, derivID DerivID, prov edgeProvInit) EdgeID {
	eid := EdgeID(len(f.edges))
	f.edges = append(f.edges, edgeRec{
		u:          u,
		v:          v,
		rank:       rank,
		kind:       kind,
		alive:      true,
		derivID:    derivID,
		epoch:      prov.epoch,
		ruleName:   prov.ruleName,
		axiomID:    prov.axiomID,
		op:         prov.op,
		childCount: prov.childCount,
		children:   prov.children,
	})
	return eid
}

func (f *connForest) isEdgeAlive(eid EdgeID) bool {
	if int(eid) >= len(f.edges) {
		return false
	}
	er := &f.edges[eid]
	return er.alive && !er.suspended
}

func (f *connForest) edgeProvenance(eid EdgeID) (EdgeProvenance, bool) {
	if int(eid) >= len(f.edges) {
		return EdgeProvenance{}, false
	}
	er := &f.edges[eid]
	if !er.alive || er.suspended {
		return EdgeProvenance{}, false
	}
	kindStr := "base"
	switch er.kind {
	case edgeCong:
		kindStr = "congruence"
	case edgeRule:
		kindStr = "rule"
	}
	var ch []UnionPair
	if er.childCount > 0 {
		ch = make([]UnionPair, er.childCount)
		copy(ch, er.children[:er.childCount])
	}
	axID := er.axiomID
	if axID == "" {
		switch er.kind {
		case edgeBase:
			axID = formatBaseAxiomID(er.u, er.v)
		case edgeCong:
			axID = formatCongAxiomID(er.u, er.v)
		case edgeRule:
			axID = formatRuleAxiomID(er.ruleName, er.derivID)
		}
	}
	return EdgeProvenance{
		EdgeID:             eid,
		Kind:               kindStr,
		RuleName:           er.ruleName,
		Epoch:              er.epoch,
		Rank:               er.rank,
		AxiomID:            axID,
		EndpointA:          er.u,
		EndpointB:          er.v,
		Op:                 er.op,
		Arity:              er.childCount,
		CongruenceChildren: ch,
	}, true
}

func appendAdj(list []adjEntry, e adjEntry) []adjEntry {
	return append(list, e)
}

func removeAdj(list []adjEntry, eid EdgeID) []adjEntry {
	for i := len(list) - 1; i >= 0; i-- {
		if list[i].eid == eid {
			last := len(list) - 1
			list[i] = list[last]
			return list[:last]
		}
	}
	return list
}

// bottleneckRank returns (max rank along unique MSF tree path u..v, true) if connected,
// (0, true) if u == v, or (0, false) if disconnected.
func (f *connForest) bottleneckRank(u, v RawID) (uint32, bool) {
	if !f.isActiveVertex(u) || !f.isActiveVertex(v) {
		return 0, false
	}
	if u == v {
		return 0, true
	}
	cu := f.find(u)
	cv := f.find(v)
	if cu != cv || cu == InvalidClass {
		return 0, false
	}
	if f.verts[u].inTierL {
		r, _ := lctPathMaxEdge(f.lctArena, f.verts[u].lct, f.verts[v].lct)
		return r, true
	}
	r, _ := f.tierSPathMaxEdge(u, v)
	return r, true
}

// pathMaxEdge returns (maxRank, maxEdgeID) along unique MSF tree path u..v (caller guarantees Find(u)==Find(v) && u!=v).
func (f *connForest) pathMaxEdge(u, v RawID) (uint32, EdgeID) {
	if f.verts[u].inTierL {
		return lctPathMaxEdge(f.lctArena, f.verts[u].lct, f.verts[v].lct)
	}
	return f.tierSPathMaxEdge(u, v)
}

func (f *connForest) tierSPathMaxEdge(u, v RawID) (uint32, EdgeID) {
	stamp := f.nextStamp()
	var qBuf [64]RawID
	q := qBuf[:0]
	f.bfsSide[u] = stamp
	f.bfsParentV[u] = InvalidRaw
	f.bfsParentE[u] = InvalidEdge
	q = append(q, u)
	found := false
	for head := 0; head < len(q); head++ {
		cur := q[head]
		if cur == v {
			found = true
			break
		}
		for _, ae := range f.verts[cur].treeAdj {
			if f.bfsSide[ae.to] != stamp {
				f.bfsSide[ae.to] = stamp
				f.bfsParentV[ae.to] = cur
				f.bfsParentE[ae.to] = ae.eid
				f.bfsParentR[ae.to] = ae.rank
				q = append(q, ae.to)
			}
		}
	}
	if !found {
		panic(fmt.Sprintf("egglog: tierSPathMaxEdge disconnected (%d, %d)", u, v))
	}
	var maxR uint32
	maxE := InvalidEdge
	for cur := v; cur != u; cur = f.bfsParentV[cur] {
		r := f.bfsParentR[cur]
		e := f.bfsParentE[cur]
		if maxE == InvalidEdge || r > maxR || (r == maxR && e > maxE) {
			maxR = r
			maxE = e
		}
	}
	return maxR, maxE
}

// treePathEdges returns exact MSF tree EdgeIDs along u..v in order from u to v.
func (f *connForest) treePathEdges(u, v RawID) ([]EdgeID, bool) {
	if !f.isActiveVertex(u) || !f.isActiveVertex(v) {
		return nil, false
	}
	if u == v {
		return nil, true
	}
	if f.find(u) != f.find(v) {
		return nil, false
	}
	if f.verts[u].inTierL {
		return lctPathEdges(f.lctArena, f.verts[u].lct, f.verts[v].lct), true
	}
	stamp := f.nextStamp()
	var qBuf [64]RawID
	q := qBuf[:0]
	f.bfsSide[u] = stamp
	f.bfsParentV[u] = InvalidRaw
	f.bfsParentE[u] = InvalidEdge
	q = append(q, u)
	found := false
	for head := 0; head < len(q); head++ {
		cur := q[head]
		if cur == v {
			found = true
			break
		}
		for _, ae := range f.verts[cur].treeAdj {
			if f.bfsSide[ae.to] != stamp {
				f.bfsSide[ae.to] = stamp
				f.bfsParentV[ae.to] = cur
				f.bfsParentE[ae.to] = ae.eid
				q = append(q, ae.to)
			}
		}
	}
	if !found {
		return nil, false
	}
	var rev []EdgeID
	for cur := v; cur != u; cur = f.bfsParentV[cur] {
		rev = append(rev, f.bfsParentE[cur])
	}
	for i, j := 0, len(rev)-1; i < j; i, j = i+1, j-1 {
		rev[i], rev[j] = rev[j], rev[i]
	}
	return rev, true
}

// forEachReachableAtRankLe visits every vertex reachable from anchor via MSF tree edges of rank <= maxRank.
// Returning false from fn stops traversal early.
func (f *connForest) forEachReachableAtRankLe(anchor RawID, maxRank uint32, fn func(RawID) bool) {
	if !f.isActiveVertex(anchor) {
		return
	}
	stamp := f.nextStamp()
	var qBuf [64]RawID
	q := qBuf[:0]
	f.bfsSide[anchor] = stamp
	q = append(q, anchor)
	for head := 0; head < len(q); head++ {
		cur := q[head]
		if !fn(cur) {
			return
		}
		for _, ae := range f.verts[cur].treeAdj {
			if ae.rank <= maxRank && f.bfsSide[ae.to] != stamp {
				f.bfsSide[ae.to] = stamp
				q = append(q, ae.to)
			}
		}
	}
}

// buildTierLStructures creates LCT & ETT nodes for a Tier-S component and links its existing tree edges,
// attaching targetHdrIdx (if != nilHdr) to the resulting ETT root.
func (f *connForest) buildTierLStructures(sc *tierSComp, targetHdrIdx uint32) {
	for _, v := range sc.members {
		vd := &f.verts[v]
		vd.inTierL = true
		vd.tierSClass = InvalidClass
		vd.lct = f.allocLCTVertex(v)
		enIdx := f.allocETTNode()
		flags := ettFlagVertex
		if vd.activeUse {
			flags |= ettFlagSelfActive | ettFlagSubActive
		}
		if len(vd.nonTreeAdj) > 0 {
			flags |= ettFlagSelfNonTree | ettFlagSubNonTree
		}
		f.ettArena[enIdx] = ettNode{
			prio:         f.nextPrio(),
			valLat:       vd.valLat,
			subLat:       vd.valLat,
			nodeCount:    1,
			subSize:      1,
			raw:          v,
			eid:          InvalidEdge,
			selfDerivedD: vd.derivedDeg,
			subDerivedD:  vd.derivedDeg,
			flags:        flags,
		}
		vd.ett = enIdx
	}
	// Link all existing tree edges once each (canonical orientation u < v).
	for _, v := range sc.members {
		for _, ae := range f.verts[v].treeAdj {
			if v < ae.to {
				er := &f.edges[ae.eid]
				eLCT := f.allocLCTEdge(ae.eid, er.rank, er.epoch)
				er.lctEdge = eLCT
				lctLinkEdge(f.lctArena, f.verts[er.u].lct, f.verts[er.v].lct, eLCT)

				heUV := f.allocETTEdge(ae.eid)
				heVU := f.allocETTEdge(ae.eid)
				er.heUV = heUV
				er.heVU = heVU
				ettLink(f.ettArena, f.hdrArena, f.verts[er.u].ett, f.verts[er.v].ett, heUV, heVU, nilHdr)
			}
		}
	}
	root := ettFindRoot(f.ettArena, f.verts[sc.members[0]].ett)
	if targetHdrIdx != nilHdr {
		attachHeader(f.ettArena, f.hdrArena, root, targetHdrIdx)
	}
}

func (f *connForest) promoteTierSToTierL(cid ClassID) uint32 {
	sc := f.tierS[cid]
	delete(f.tierS, cid)
	hdrIdx := f.allocHeader(cid)
	f.buildTierLStructures(sc, hdrIdx)
	f.freeTierSComp(sc)
	f.tierL[cid] = hdrIdx
	f.stats.TierLPromotions++
	return hdrIdx
}

func (f *connForest) demoteTierLToTierS(hdrIdx uint32) *tierSComp {
	cid := f.hdrArena[hdrIdx].classID
	root := f.hdrArena[hdrIdx].ettRoot
	rn := &f.ettArena[root]
	members := make([]RawID, 0, rn.subSize)
	ettForEachVertex(f.ettArena, root, func(v RawID) {
		members = append(members, v)
	})
	subLat := rn.subLat
	derivedDeg := rn.subDerivedD
	rn.headerIdx = nilHdr
	delete(f.tierL, cid)
	f.freeHeader(hdrIdx)
	for _, v := range members {
		vd := &f.verts[v]
		for _, ae := range vd.treeAdj {
			er := &f.edges[ae.eid]
			if er.lctEdge != nilLCT {
				f.freeLCT(er.lctEdge)
				er.lctEdge = nilLCT
			}
			if er.heUV != nilETT {
				f.freeETT(er.heUV)
				er.heUV = nilETT
			}
			if er.heVU != nilETT {
				f.freeETT(er.heVU)
				er.heVU = nilETT
			}
		}
		f.freeLCT(vd.lct)
		f.freeETT(vd.ett)
		vd.inTierL = false
		vd.tierSClass = cid
		vd.lct = nilLCT
		vd.ett = nilETT
	}
	sc := f.allocTierSCompSlice(cid, members, subLat, derivedDeg)
	f.tierS[cid] = sc
	f.stats.TierLDemotions++
	return sc
}

func (f *connForest) attachTreeEdge(eid EdgeID) {
	er := &f.edges[eid]
	isBase := er.kind == edgeBase
	f.verts[er.u].treeAdj = appendAdj(f.verts[er.u].treeAdj, adjEntry{eid: eid, to: er.v, rank: er.rank, isBase: isBase})
	f.verts[er.v].treeAdj = appendAdj(f.verts[er.v].treeAdj, adjEntry{eid: eid, to: er.u, rank: er.rank, isBase: isBase})
	er.inTree = true
	er.suspended = false
}

func (f *connForest) attachNonTreeEdge(eid EdgeID) {
	er := &f.edges[eid]
	isBase := er.kind == edgeBase
	f.verts[er.u].nonTreeAdj = appendAdj(f.verts[er.u].nonTreeAdj, adjEntry{eid: eid, to: er.v, rank: er.rank, isBase: isBase})
	f.verts[er.v].nonTreeAdj = appendAdj(f.verts[er.v].nonTreeAdj, adjEntry{eid: eid, to: er.u, rank: er.rank, isBase: isBase})
	er.inTree = false
	er.suspended = false
	f.syncNonTreeFlag(er.u)
	f.syncNonTreeFlag(er.v)
}

// addEdge inserts edge eid into the MSF, performing either:
//   - a small-to-large merge (linking eid as tree edge, preserving larger ClassID),
//   - an MSF cycle-max eviction if eid.rank < bottleneckRank(u, v), or
//   - an O(1) non-tree edge attachment.
func (f *connForest) addEdge(eid EdgeID) addEdgeResult {
	er := &f.edges[eid]
	u, v := er.u, er.v
	if er.kind != edgeBase {
		f.updateDerivedDeg(u, 1)
		f.updateDerivedDeg(v, 1)
	}
	cu := f.find(u)
	cv := f.find(v)
	if cu == cv {
		// Same component: check MSF Cycle Property!
		maxR, maxE := f.pathMaxEdge(u, v)
		if maxE != InvalidEdge && er.rank < maxR {
			// Evict maxE from MSF tree -> non-tree, insert eid into MSF tree!
			f.evictTreeEdgeForLower(maxE, eid)
			f.stats.MSFEvictions++
			return addEdgeResult{evictedEdge: maxE}
		}
		f.attachNonTreeEdge(eid)
		return addEdgeResult{evictedEdge: InvalidEdge}
	}

	// Distinct components -> MERGE! Preserve larger ClassID.
	szU := f.classSize(cu)
	szV := f.classSize(cv)
	keepC, dropC := cu, cv
	if szV > szU {
		keepC, dropC = cv, cu
	}
	preKeptLat := f.classLattices(keepC)
	preDropLat := f.classLattices(dropC)

	keepL := f.tierL[keepC]
	dropL := f.tierL[dropC]
	keepS := f.tierS[keepC]
	dropS := f.tierS[dropC]

	// Populate reusable mergeScratch with dropC members (zero heap alloc per merge!).
	f.mergeScratch = f.mergeScratch[:0]
	if dropS != nil {
		f.mergeScratch = append(f.mergeScratch, dropS.members...)
	} else if dropL != nilHdr {
		if root := f.hdrArena[dropL].ettRoot; root != nilETT {
			ettForEachVertex(f.ettArena, root, func(v RawID) {
				f.mergeScratch = append(f.mergeScratch, v)
			})
		}
	}
	smallMembers := f.mergeScratch

	totalSize := szU + szV
	needTierL := !f.cfg.DisableTierL && (keepL != nilHdr || dropL != nilHdr || totalSize > f.cfg.PromoteThreshold)

	if !needTierL {
		// Fast path: Tier-S + Tier-S -> Tier-S.
		f.attachTreeEdge(eid)
		delete(f.tierS, dropC)
		for _, m := range dropS.members {
			f.verts[m].tierSClass = keepC
		}
		keepS.members = append(keepS.members, dropS.members...)
		for i := 0; i < MaxLattices; i++ {
			keepS.subLat[i] |= dropS.subLat[i]
		}
		keepS.derivedDeg += dropS.derivedDeg
		f.freeTierSComp(dropS)
	} else {
		// Tier-L merge: ensure both sides have Tier-L LCT/ETT nodes before linking eid.
		keepHdrIdx := keepL
		if keepHdrIdx == nilHdr {
			keepHdrIdx = f.allocHeader(keepC)
			delete(f.tierS, keepC)
			f.buildTierLStructures(keepS, keepHdrIdx)
			f.freeTierSComp(keepS)
			f.tierL[keepC] = keepHdrIdx
			if dropL == nilHdr {
				f.stats.TierLPromotions++
			}
		}
		if dropL != nilHdr {
			delete(f.tierL, dropC)
			f.freeHeader(dropL)
		} else {
			delete(f.tierS, dropC)
			f.buildTierLStructures(dropS, nilHdr)
			f.freeTierSComp(dropS)
		}
		// Link bridging edge eid in treeAdj, LCT, and ETT!
		f.attachTreeEdge(eid)
		eLCT := f.allocLCTEdge(eid, er.rank, er.epoch)
		er.lctEdge = eLCT
		lctLinkEdge(f.lctArena, f.verts[u].lct, f.verts[v].lct, eLCT)

		heUV := f.allocETTEdge(eid)
		heVU := f.allocETTEdge(eid)
		er.heUV = heUV
		er.heVU = heVU
		ettLink(f.ettArena, f.hdrArena, f.verts[u].ett, f.verts[v].ett, heUV, heVU, keepHdrIdx)
	}

	f.stats.Merges++
	return addEdgeResult{
		merged:        true,
		keptClass:     keepC,
		droppedClass:  dropC,
		smallMembers:  smallMembers,
		evictedEdge:   InvalidEdge,
		preKeptLat:    preKeptLat,
		preDroppedLat: preDropLat,
	}
}

// evictTreeEdgeForLower swaps higher-rank tree edge evictE out to non-tree and inserts newE into MSF tree.
func (f *connForest) evictTreeEdgeForLower(evictE, newE EdgeID) {
	oldRec := &f.edges[evictE]
	newRec := &f.edges[newE]
	inL := f.verts[oldRec.u].inTierL

	// Detach oldRec from treeAdj.
	f.verts[oldRec.u].treeAdj = removeAdj(f.verts[oldRec.u].treeAdj, evictE)
	f.verts[oldRec.v].treeAdj = removeAdj(f.verts[oldRec.v].treeAdj, evictE)
	oldRec.inTree = false

	if inL {
		root := ettFindRoot(f.ettArena, f.verts[oldRec.u].ett)
		hdrIdx := f.ettArena[root].headerIdx
		// Cut oldRec in LCT & ETT, then immediately link newRec in LCT & ETT preserving hdrIdx.
		lctCutEdge(f.lctArena, f.verts[oldRec.u].lct, f.verts[oldRec.v].lct, oldRec.lctEdge)
		f.freeLCT(oldRec.lctEdge)
		oldRec.lctEdge = nilLCT

		ettCut(f.ettArena, f.hdrArena, oldRec.heUV, oldRec.heVU, hdrIdx, nilHdr)
		f.freeETT(oldRec.heUV)
		f.freeETT(oldRec.heVU)
		oldRec.heUV = nilETT
		oldRec.heVU = nilETT

		f.attachTreeEdge(newE)
		eLCT := f.allocLCTEdge(newE, newRec.rank, newRec.epoch)
		newRec.lctEdge = eLCT
		lctLinkEdge(f.lctArena, f.verts[newRec.u].lct, f.verts[newRec.v].lct, eLCT)

		heUV := f.allocETTEdge(newE)
		heVU := f.allocETTEdge(newE)
		newRec.heUV = heUV
		newRec.heVU = heVU
		ettLink(f.ettArena, f.hdrArena, f.verts[newRec.u].ett, f.verts[newRec.v].ett, heUV, heVU, hdrIdx)
	} else {
		f.attachTreeEdge(newE)
	}

	// Re-attach oldRec as a non-tree edge.
	f.attachNonTreeEdge(evictE)
}

// removeNonTreeEdge removes an active non-tree (or already suspended) edge in O(1).
func (f *connForest) removeNonTreeEdge(eid EdgeID) {
	er := &f.edges[eid]
	if !er.alive {
		return
	}
	if er.inTree {
		panic(fmt.Sprintf("egglog: removeNonTreeEdge called on tree edge %d", eid))
	}
	if !er.suspended {
		f.verts[er.u].nonTreeAdj = removeAdj(f.verts[er.u].nonTreeAdj, eid)
		f.verts[er.v].nonTreeAdj = removeAdj(f.verts[er.v].nonTreeAdj, eid)
		f.syncNonTreeFlag(er.u)
		f.syncNonTreeFlag(er.v)
		if er.kind != edgeBase {
			f.updateDerivedDeg(er.u, -1)
			f.updateDerivedDeg(er.v, -1)
		}
		f.stats.NonTreeO1Deletes++
	}
	er.alive = false
	er.suspended = false
}

// cutTreeEdge removes tree edge eid from MSF and searches for a minimum-rank surviving non-tree
// replacement edge of rank <= maxRepairRank across the cut. If none exists, cleanly splits
// the component preserving old ClassID on the larger side and suspending higher-rank crossing edges.
func (f *connForest) cutTreeEdge(eid EdgeID, maxRepairRank uint32) cutResult {
	er := &f.edges[eid]
	if !er.alive || !er.inTree {
		panic(fmt.Sprintf("egglog: cutTreeEdge on non-tree/dead edge %d", eid))
	}
	u, v := er.u, er.v
	oldC := f.find(u)
	preLat := f.classLattices(oldC)

	// Detach eid from treeAdj and mark dead.
	f.verts[u].treeAdj = removeAdj(f.verts[u].treeAdj, eid)
	f.verts[v].treeAdj = removeAdj(f.verts[v].treeAdj, eid)
	er.inTree = false
	er.alive = false
	if er.kind != edgeBase {
		f.updateDerivedDeg(u, -1)
		f.updateDerivedDeg(v, -1)
	}

	if f.verts[u].inTierL {
		return f.cutTreeEdgeTierL(eid, u, v, oldC, preLat, maxRepairRank)
	}
	return f.cutTreeEdgeTierS(u, v, oldC, preLat, maxRepairRank)
}

func (f *connForest) cutTreeEdgeTierS(u, v RawID, oldC ClassID, preLat [MaxLattices]uint64, maxRepairRank uint32) cutResult {
	// Lock-step interleaved bidirectional BFS on the tree from u and v simultaneously.
	// Whichever frontier exhausts first is guaranteed to be the smaller side (|small| <= |C|/2)!
	stampU := f.nextStamp()
	stampV := stampU + 1

	var qUBuf, qVBuf [64]RawID
	qU := append(qUBuf[:0], u)
	qV := append(qVBuf[:0], v)
	f.bfsSide[u] = stampU
	f.bfsSide[v] = stampV
	headU, headV := 0, 0
	for headU < len(qU) && headV < len(qV) {
		curU := qU[headU]
		headU++
		for _, ae := range f.verts[curU].treeAdj {
			if f.bfsSide[ae.to] != stampU {
				f.bfsSide[ae.to] = stampU
				qU = append(qU, ae.to)
			}
		}
		if headU >= len(qU) {
			break
		}
		curV := qV[headV]
		headV++
		for _, ae := range f.verts[curV].treeAdj {
			if f.bfsSide[ae.to] != stampV {
				f.bfsSide[ae.to] = stampV
				qV = append(qV, ae.to)
			}
		}
	}

	var smallVerts []RawID
	var smallStamp uint32
	if headU >= len(qU) {
		smallVerts = qU
		smallStamp = stampU
	} else {
		smallVerts = qV
		smallStamp = stampV
	}

	// Scan non-tree edges incident to smallVerts: find minimum-rank crossing edge + collect all crossing edges.
	bestRep := InvalidEdge
	bestRank := infRank
	var crossing []EdgeID
	for _, x := range smallVerts {
		for _, ae := range f.verts[x].nonTreeAdj {
			if f.bfsSide[ae.to] != smallStamp {
				crossing = append(crossing, ae.eid)
				if ae.rank < bestRank || (ae.rank == bestRank && ae.eid < bestRep) {
					bestRank = ae.rank
					bestRep = ae.eid
				}
			}
		}
	}

	if bestRep != InvalidEdge && bestRank <= maxRepairRank {
		// ZERO-CASCADE SWAP! Promote bestRep from non-tree to MSF tree edge.
		rep := &f.edges[bestRep]
		f.verts[rep.u].nonTreeAdj = removeAdj(f.verts[rep.u].nonTreeAdj, bestRep)
		f.verts[rep.v].nonTreeAdj = removeAdj(f.verts[rep.v].nonTreeAdj, bestRep)
		f.attachTreeEdge(bestRep)
		f.stats.ZeroCascadeSwaps++
		return cutResult{
			repaired:        true,
			replacementEdge: bestRep,
			largeClass:      oldC,
			smallClass:      InvalidClass,
			preSplitLat:     preLat,
		}
	}

	// TRUE SPLIT! Suspend all crossing higher-rank non-tree edges.
	for _, ce := range crossing {
		f.suspendNonTreeEdge(ce)
	}

	// Mint new ClassID for smallVerts, keep oldC for large side.
	newC := f.allocClassID()
	oldSC := f.tierS[oldC]
	smallCopy := make([]RawID, len(smallVerts))
	copy(smallCopy, smallVerts)
	var smallLat [MaxLattices]uint64
	var smallDerDeg uint32
	for _, x := range smallCopy {
		f.verts[x].tierSClass = newC
		for i := 0; i < MaxLattices; i++ {
			smallLat[i] |= f.verts[x].valLat[i]
		}
		smallDerDeg += f.verts[x].derivedDeg
	}
	f.tierS[newC] = f.allocTierSCompSlice(newC, smallCopy, smallLat, smallDerDeg)

	// Rebuild large side slice & lattice aggregate from surviving members of oldSC.
	kept := oldSC.members[:0]
	var largeLat [MaxLattices]uint64
	var largeDerDeg uint32
	for _, x := range oldSC.members {
		if f.bfsSide[x] != smallStamp {
			kept = append(kept, x)
			for i := 0; i < MaxLattices; i++ {
				largeLat[i] |= f.verts[x].valLat[i]
			}
			largeDerDeg += f.verts[x].derivedDeg
		}
	}
	oldSC.members = kept
	oldSC.subLat = largeLat
	oldSC.derivedDeg = largeDerDeg

	f.stats.Splits++
	return cutResult{
		repaired:          false,
		replacementEdge:   InvalidEdge,
		largeClass:        oldC,
		smallClass:        newC,
		smallMembers:      smallCopy,
		suspendedCrossing: crossing,
		preSplitLat:       preLat,
	}
}

func (f *connForest) cutTreeEdgeTierL(eid EdgeID, u, v RawID, oldC ClassID, preLat [MaxLattices]uint64, maxRepairRank uint32) cutResult {
	er := &f.edges[eid]
	oldHdrIdx := f.tierL[oldC]

	// Cut in LCT and ETT.
	lctCutEdge(f.lctArena, f.verts[u].lct, f.verts[v].lct, er.lctEdge)
	f.freeLCT(er.lctEdge)
	er.lctEdge = nilLCT

	largeRoot, smallRoot := ettCut(f.ettArena, f.hdrArena, er.heUV, er.heVU, oldHdrIdx, nilHdr)
	f.freeETT(er.heUV)
	f.freeETT(er.heVU)
	er.heUV = nilETT
	er.heVU = nilETT

	// Sparse ETT scan over ONLY vertices in smallRoot that have non-tree edges!
	bestRep := InvalidEdge
	bestRank := infRank
	var crossing []EdgeID
	ettForEachNonTree(f.ettArena, smallRoot, func(x RawID) {
		for _, ae := range f.verts[x].nonTreeAdj {
			if ettFindRoot(f.ettArena, f.verts[ae.to].ett) == largeRoot {
				crossing = append(crossing, ae.eid)
				if ae.rank < bestRank || (ae.rank == bestRank && ae.eid < bestRep) {
					bestRank = ae.rank
					bestRep = ae.eid
				}
			}
		}
	})

	if bestRep != InvalidEdge && bestRank <= maxRepairRank {
		// ZERO-CASCADE SWAP! Re-link largeRoot and smallRoot via bestRep under oldHdrIdx.
		rep := &f.edges[bestRep]
		f.verts[rep.u].nonTreeAdj = removeAdj(f.verts[rep.u].nonTreeAdj, bestRep)
		f.verts[rep.v].nonTreeAdj = removeAdj(f.verts[rep.v].nonTreeAdj, bestRep)
		f.syncNonTreeFlag(rep.u)
		f.syncNonTreeFlag(rep.v)

		f.attachTreeEdge(bestRep)
		eLCT := f.allocLCTEdge(bestRep, rep.rank, rep.epoch)
		rep.lctEdge = eLCT
		lctLinkEdge(f.lctArena, f.verts[rep.u].lct, f.verts[rep.v].lct, eLCT)

		heUV := f.allocETTEdge(bestRep)
		heVU := f.allocETTEdge(bestRep)
		rep.heUV = heUV
		rep.heVU = heVU
		ettLink(f.ettArena, f.hdrArena, f.verts[rep.u].ett, f.verts[rep.v].ett, heUV, heVU, oldHdrIdx)

		f.stats.ZeroCascadeSwaps++
		return cutResult{
			repaired:        true,
			replacementEdge: bestRep,
			largeClass:      oldC,
			smallClass:      InvalidClass,
			preSplitLat:     preLat,
		}
	}

	// TRUE SPLIT! Allocate & attach newHdrIdx, suspend all crossing higher-rank non-tree edges.
	newC := f.allocClassID()
	newHdrIdx := f.allocHeader(newC)
	attachHeader(f.ettArena, f.hdrArena, smallRoot, newHdrIdx)
	f.tierL[newC] = newHdrIdx
	for _, ce := range crossing {
		f.suspendNonTreeEdge(ce)
	}
	smallSize := int(f.ettArena[smallRoot].subSize)
	largeSize := int(f.ettArena[largeRoot].subSize)
	smallMembers := make([]RawID, 0, smallSize)
	ettForEachVertex(f.ettArena, smallRoot, func(x RawID) {
		smallMembers = append(smallMembers, x)
	})

	// Hysteresis demotion back to Tier-S for any split half with size <= DemoteThreshold!
	if smallSize <= f.cfg.DemoteThreshold {
		f.demoteTierLToTierS(newHdrIdx)
	}
	if largeSize <= f.cfg.DemoteThreshold {
		f.demoteTierLToTierS(oldHdrIdx)
	}

	f.stats.Splits++
	return cutResult{
		repaired:          false,
		replacementEdge:   InvalidEdge,
		largeClass:        oldC,
		smallClass:        newC,
		smallMembers:      smallMembers,
		suspendedCrossing: crossing,
		preSplitLat:       preLat,
	}
}

// suspendNonTreeEdge temporarily detaches a higher-rank crossing non-tree edge from active adjacency
// during a Phase-1 split while keeping er.alive = true so Phase 2A can rescue it if its premises survive.
func (f *connForest) suspendNonTreeEdge(eid EdgeID) {
	er := &f.edges[eid]
	if !er.alive || er.inTree || er.suspended {
		return
	}
	f.verts[er.u].nonTreeAdj = removeAdj(f.verts[er.u].nonTreeAdj, eid)
	f.verts[er.v].nonTreeAdj = removeAdj(f.verts[er.v].nonTreeAdj, eid)
	f.syncNonTreeFlag(er.u)
	f.syncNonTreeFlag(er.v)
	if er.kind != edgeBase {
		f.updateDerivedDeg(er.u, -1)
		f.updateDerivedDeg(er.v, -1)
	}
	er.suspended = true
}

// forEachActiveUseInClass visits all active-use vertices in class c (O(p_aff log |C|) in Tier-L!).
func (f *connForest) forEachActiveUseInClass(c ClassID, fn func(RawID)) {
	if sc, ok := f.tierS[c]; ok {
		for _, v := range sc.members {
			if f.verts[v].activeUse {
				fn(v)
			}
		}
		return
	}
	if hIdx, ok := f.tierL[c]; ok {
		if root := f.hdrArena[hIdx].ettRoot; root != nilETT {
			ettForEachActiveUse(f.ettArena, root, fn)
		}
	}
}

// checkInvariants thoroughly audits Tier-S, Tier-L ETTs, MSF Cycle Property, and lattice monoid parity.
func (f *connForest) checkInvariants() error {
	seenVerts := make(map[RawID]ClassID)
	for cid, sc := range f.tierS {
		if _, dup := f.tierL[cid]; dup {
			return fmt.Errorf("class %d present in both tierS and tierL", cid)
		}
		if sc.id != cid || len(sc.members) == 0 {
			return fmt.Errorf("invalid tierS comp %d (id=%d len=%d)", cid, sc.id, len(sc.members))
		}
		var lat [MaxLattices]uint64
		var derDeg uint32
		for _, v := range sc.members {
			if prev, dup := seenVerts[v]; dup {
				return fmt.Errorf("vertex %d in multiple classes (%d and %d)", v, prev, cid)
			}
			seenVerts[v] = cid
			vd := &f.verts[v]
			if !vd.active || vd.inTierL || vd.tierSClass != cid {
				return fmt.Errorf("vertex %d tierS mismatch", v)
			}
			for i := 0; i < MaxLattices; i++ {
				lat[i] |= vd.valLat[i]
			}
			derDeg += vd.derivedDeg
		}
		if sc.subLat != lat {
			return fmt.Errorf("tierS class %d subLat mismatch: got=%v want=%v", cid, sc.subLat, lat)
		}
		if sc.derivedDeg != derDeg {
			return fmt.Errorf("tierS class %d derivedDeg mismatch: got=%d want=%d", cid, sc.derivedDeg, derDeg)
		}
	}

	for cid, hIdx := range f.tierL {
		hdr := &f.hdrArena[hIdx]
		if hdr.classID != cid {
			return fmt.Errorf("tierL header classID mismatch: map=%d hdr=%d", cid, hdr.classID)
		}
		if err := ettVerifyTree(f.ettArena, f.hdrArena, hdr.ettRoot, hIdx); err != nil {
			return fmt.Errorf("tierL class %d ETT invalid: %w", cid, err)
		}
		ettForEachVertex(f.ettArena, hdr.ettRoot, func(v RawID) {
			seenVerts[v] = cid
		})
	}

	for id := RawID(0); int(id) < len(f.verts); id++ {
		vd := &f.verts[id]
		if vd.active {
			if _, ok := seenVerts[id]; !ok {
				return fmt.Errorf("active vertex %d missing from tierS/tierL", id)
			}
		} else {
			if len(vd.treeAdj) > 0 || len(vd.nonTreeAdj) > 0 {
				return fmt.Errorf("inactive vertex %d retains edges", id)
			}
		}
	}

	// Verify MSF Cycle Property: every live non-tree edge (u, v) satisfies bottleneckRank(u, v) <= edge.rank!
	for eid := EdgeID(0); int(eid) < len(f.edges); eid++ {
		er := &f.edges[eid]
		if !er.alive {
			continue
		}
		if er.suspended {
			return fmt.Errorf("edge %d still suspended after quiescence", eid)
		}
		cu, cv := f.find(er.u), f.find(er.v)
		if cu == InvalidClass || cu != cv {
			return fmt.Errorf("live edge %d (%d-%d) spans distinct/invalid classes (%d, %d)", eid, er.u, er.v, cu, cv)
		}
		if !er.inTree {
			br, ok := f.bottleneckRank(er.u, er.v)
			if !ok {
				return fmt.Errorf("non-tree edge %d endpoints disconnected", eid)
			}
			if br > er.rank {
				return fmt.Errorf("MSF Cycle Property violated on edge %d (rank=%d < bottleneck=%d)", eid, er.rank, br)
			}
		}
	}
	return nil
}
