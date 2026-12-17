// Adapted cleanly from DRed-CC v2 (MIT License, Jordan D. Endres, Zenodo DOI 10.5281/zenodo.25168015).
package dred

import "fmt"

const (
	nilLCT uint32 = 0
	nilETT uint32 = 0
	nilHdr uint32 = 0
)

const (
	lctFlagRev    uint8 = 1 << 0
	lctFlagIsEdge uint8 = 1 << 1
)

// lctNode is a strictly pointer-free (noscan) Sleator-Tarjan Link-Cut Tree node stored in a flat
// uint32 arena (index 0 = nil sentinel). Eliminating Go pointers removes GC scanning and all GC
// write barriers from lctRotate, lctSplay, and lctAccess.
type lctNode struct {
	epoch   uint64
	left    uint32
	right   uint32
	parent  uint32
	raw     RawID
	eid     EdgeID
	rank    uint32
	maxRank uint32
	maxEdge EdgeID
	flags   uint8
	_       [3]byte
}

func lctIsRoot(nodes []lctNode, x uint32) bool {
	p := nodes[x].parent
	return p == nilLCT || (nodes[p].left != x && nodes[p].right != x)
}

func lctPush(nodes []lctNode, x uint32) {
	nx := &nodes[x]
	if (nx.flags & lctFlagRev) == 0 {
		return
	}
	l, r := nx.left, nx.right
	nx.left, nx.right = r, l
	if r != nilLCT {
		nodes[r].flags ^= lctFlagRev
	}
	if l != nilLCT {
		nodes[l].flags ^= lctFlagRev
	}
	nx.flags &^= lctFlagRev
}

func lctPull(nodes []lctNode, x uint32) {
	nx := &nodes[x]
	if (nx.flags & lctFlagIsEdge) != 0 {
		nx.maxRank = nx.rank
		nx.maxEdge = nx.eid
	} else {
		nx.maxRank = 0
		nx.maxEdge = InvalidEdge
	}
	if l := nx.left; l != nilLCT {
		nl := &nodes[l]
		if nl.maxEdge != InvalidEdge {
			if nx.maxEdge == InvalidEdge || nl.maxRank > nx.maxRank ||
				(nl.maxRank == nx.maxRank && nl.maxEdge > nx.maxEdge) {
				nx.maxRank = nl.maxRank
				nx.maxEdge = nl.maxEdge
			}
		}
	}
	if r := nx.right; r != nilLCT {
		nr := &nodes[r]
		if nr.maxEdge != InvalidEdge {
			if nx.maxEdge == InvalidEdge || nr.maxRank > nx.maxRank ||
				(nr.maxRank == nx.maxRank && nr.maxEdge > nx.maxEdge) {
				nx.maxRank = nr.maxRank
				nx.maxEdge = nr.maxEdge
			}
		}
	}
}

func lctRotate(nodes []lctNode, x uint32) {
	p := nodes[x].parent
	g := nodes[p].parent
	pWasRoot := lctIsRoot(nodes, p)
	if nodes[p].left == x {
		xr := nodes[x].right
		nodes[p].left = xr
		if xr != nilLCT {
			nodes[xr].parent = p
		}
		nodes[x].right = p
	} else {
		xl := nodes[x].left
		nodes[p].right = xl
		if xl != nilLCT {
			nodes[xl].parent = p
		}
		nodes[x].left = p
	}
	nodes[p].parent = x
	nodes[x].parent = g
	if !pWasRoot {
		if nodes[g].left == p {
			nodes[g].left = x
		} else {
			nodes[g].right = x
		}
	}
	lctPull(nodes, p)
	lctPull(nodes, x)
}

func lctSplay(nodes []lctNode, x uint32) {
	var stack [64]uint32
	anc := stack[:0]
	cur := x
	anc = append(anc, cur)
	for !lctIsRoot(nodes, cur) {
		cur = nodes[cur].parent
		anc = append(anc, cur)
	}
	for i := len(anc) - 1; i >= 0; i-- {
		lctPush(nodes, anc[i])
	}
	for !lctIsRoot(nodes, x) {
		p := nodes[x].parent
		if !lctIsRoot(nodes, p) {
			g := nodes[p].parent
			if (nodes[g].left == p) == (nodes[p].left == x) {
				lctRotate(nodes, p)
			} else {
				lctRotate(nodes, x)
			}
		}
		lctRotate(nodes, x)
	}
}

func lctAccess(nodes []lctNode, x uint32) {
	last := nilLCT
	for y := x; y != nilLCT; y = nodes[y].parent {
		lctSplay(nodes, y)
		nodes[y].right = last
		lctPull(nodes, y)
		last = y
	}
	lctSplay(nodes, x)
}

func lctMakeRoot(nodes []lctNode, x uint32) {
	lctAccess(nodes, x)
	nodes[x].flags ^= lctFlagRev
	lctPush(nodes, x)
}

func lctLinkDirect(nodes []lctNode, a, b uint32) {
	lctMakeRoot(nodes, a)
	nodes[a].parent = b
}

func lctCutDirect(nodes []lctNode, a, b uint32) {
	lctMakeRoot(nodes, a)
	lctAccess(nodes, b)
	if nodes[b].left != a || nodes[a].right != nilLCT {
		panic("egglog: lctCutDirect on non-adjacent nodes")
	}
	nodes[b].left = nilLCT
	nodes[a].parent = nilLCT
	lctPull(nodes, b)
}

func lctLinkEdge(nodes []lctNode, u, v, eNode uint32) {
	lctLinkDirect(nodes, u, eNode)
	lctLinkDirect(nodes, eNode, v)
}

func lctCutEdge(nodes []lctNode, u, v, eNode uint32) {
	lctCutDirect(nodes, u, eNode)
	lctCutDirect(nodes, eNode, v)
}

// lctPathMaxEdge returns (maxRank, maxEdgeID) on the unique tree path u..v.
// Caller must ensure u and v are in the same LCT component and u != v.
func lctPathMaxEdge(nodes []lctNode, u, v uint32) (uint32, EdgeID) {
	lctMakeRoot(nodes, u)
	lctAccess(nodes, v)
	return nodes[v].maxRank, nodes[v].maxEdge
}

// lctPathEdges extracts all EdgeIDs along the unique tree path u..v in exact order from u to v.
func lctPathEdges(nodes []lctNode, u, v uint32) []EdgeID {
	lctMakeRoot(nodes, u)
	lctAccess(nodes, v)
	var out []EdgeID
	var walk func(n uint32)
	walk = func(n uint32) {
		if n == nilLCT {
			return
		}
		lctPush(nodes, n)
		walk(nodes[n].left)
		if (nodes[n].flags & lctFlagIsEdge) != 0 {
			out = append(out, nodes[n].eid)
		}
		walk(nodes[n].right)
	}
	walk(v)
	return out
}

// ComponentHeader is a strictly pointer-free (noscan) stable header owned by a Tier-L component's
// ETT root, stored in a flat uint32 arena (hdrArena).
type ComponentHeader struct {
	classID ClassID
	ettRoot uint32
}

const (
	ettFlagVertex      uint8 = 1 << 0
	ettFlagSelfActive  uint8 = 1 << 1
	ettFlagSubActive   uint8 = 1 << 2
	ettFlagSelfNonTree uint8 = 1 << 3
	ettFlagSubNonTree  uint8 = 1 << 4
	ettSubPropagate          = ettFlagSubActive | ettFlagSubNonTree
)

// ettNode is a strictly pointer-free (noscan) deterministic Treap node in a Tier-L Euler-Tour Tree,
// stored in a flat uint32 arena (index 0 = nil sentinel).
type ettNode struct {
	prio         uint64
	valLat       [MaxLattices]uint64
	subLat       [MaxLattices]uint64
	left         uint32
	right        uint32
	parent       uint32
	headerIdx    uint32 // 1-based index into hdrArena (0 = none; non-zero ONLY on Treap root)
	nodeCount    int32
	subSize      int32
	raw          RawID
	eid          EdgeID
	selfDerivedD uint32
	subDerivedD  uint32
	flags        uint8
	_            [3]byte
}

// splitmix64 provides fast, 100% deterministic priorities for balanced Treap ETTs.
func splitmix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

func ettPull(nodes []ettNode, idx uint32) {
	n := &nodes[idx]
	n.nodeCount = 1
	f := n.flags &^ ettSubPropagate
	if (f & ettFlagVertex) != 0 {
		n.subSize = 1
		n.subLat = n.valLat
		if (f & ettFlagSelfActive) != 0 {
			f |= ettFlagSubActive
		}
		if (f & ettFlagSelfNonTree) != 0 {
			f |= ettFlagSubNonTree
		}
		n.subDerivedD = n.selfDerivedD
	} else {
		n.subSize = 0
		n.subLat = [MaxLattices]uint64{}
		n.subDerivedD = 0
	}
	if l := n.left; l != nilETT {
		nl := &nodes[l]
		nl.parent = idx
		n.nodeCount += nl.nodeCount
		n.subSize += nl.subSize
		n.subLat[0] |= nl.subLat[0]
		n.subLat[1] |= nl.subLat[1]
		n.subLat[2] |= nl.subLat[2]
		n.subLat[3] |= nl.subLat[3]
		f |= nl.flags & ettSubPropagate
		n.subDerivedD += nl.subDerivedD
	}
	if r := n.right; r != nilETT {
		nr := &nodes[r]
		nr.parent = idx
		n.nodeCount += nr.nodeCount
		n.subSize += nr.subSize
		n.subLat[0] |= nr.subLat[0]
		n.subLat[1] |= nr.subLat[1]
		n.subLat[2] |= nr.subLat[2]
		n.subLat[3] |= nr.subLat[3]
		f |= nr.flags & ettSubPropagate
		n.subDerivedD += nr.subDerivedD
	}
	n.flags = f
}

func ettUpdateUp(nodes []ettNode, idx uint32) {
	for cur := idx; cur != nilETT; cur = nodes[cur].parent {
		ettPull(nodes, cur)
	}
}

func ettFindRoot(nodes []ettNode, idx uint32) uint32 {
	for nodes[idx].parent != nilETT {
		idx = nodes[idx].parent
	}
	return idx
}

func ettRankOf(nodes []ettNode, idx uint32) int32 {
	var pos int32
	if l := nodes[idx].left; l != nilETT {
		pos = nodes[l].nodeCount
	}
	for cur := idx; nodes[cur].parent != nilETT; cur = nodes[cur].parent {
		p := nodes[cur].parent
		if cur == nodes[p].right {
			pos++
			if pl := nodes[p].left; pl != nilETT {
				pos += nodes[pl].nodeCount
			}
		}
	}
	return pos
}

func treapMerge(nodes []ettNode, a, b uint32) uint32 {
	if a == nilETT {
		if b != nilETT {
			nodes[b].parent = nilETT
		}
		return b
	}
	if b == nilETT {
		nodes[a].parent = nilETT
		return a
	}
	if nodes[a].prio > nodes[b].prio {
		nodes[a].right = treapMerge(nodes, nodes[a].right, b)
		ettPull(nodes, a)
		nodes[a].parent = nilETT
		return a
	}
	nodes[b].left = treapMerge(nodes, a, nodes[b].left)
	ettPull(nodes, b)
	nodes[b].parent = nilETT
	return b
}

// treapSplit splits t into (l, r) where l has exactly k nodes.
func treapSplit(nodes []ettNode, t uint32, k int32) (uint32, uint32) {
	if t == nilETT {
		return nilETT, nilETT
	}
	if k <= 0 {
		nodes[t].parent = nilETT
		return nilETT, t
	}
	if k >= nodes[t].nodeCount {
		nodes[t].parent = nilETT
		return t, nilETT
	}
	var leftCnt int32
	if tl := nodes[t].left; tl != nilETT {
		leftCnt = nodes[tl].nodeCount
	}
	if k <= leftCnt {
		l, r := treapSplit(nodes, nodes[t].left, k)
		nodes[t].left = r
		ettPull(nodes, t)
		nodes[t].parent = nilETT
		if l != nilETT {
			nodes[l].parent = nilETT
		}
		return l, t
	}
	l, r := treapSplit(nodes, nodes[t].right, k-leftCnt-1)
	nodes[t].right = l
	ettPull(nodes, t)
	nodes[t].parent = nilETT
	if r != nilETT {
		nodes[r].parent = nilETT
	}
	return t, r
}

func attachHeader(nodes []ettNode, hdrs []ComponentHeader, root uint32, hdrIdx uint32) {
	if root == nilETT {
		panic("egglog: attachHeader on nil ETT root")
	}
	nodes[root].parent = nilETT
	nodes[root].headerIdx = hdrIdx
	if hdrIdx != nilHdr {
		hdrs[hdrIdx].ettRoot = root
	}
}

// ettReroot cyclically rotates vNode's Euler tour so vNode is at index 0, preserving ComponentHeader.
func ettReroot(nodes []ettNode, hdrs []ComponentHeader, vNode uint32) uint32 {
	root := ettFindRoot(nodes, vNode)
	pos := ettRankOf(nodes, vNode)
	if pos == 0 {
		return root
	}
	hIdx := nodes[root].headerIdx
	nodes[root].headerIdx = nilHdr
	l, r := treapSplit(nodes, root, pos)
	newRoot := treapMerge(nodes, r, l)
	if hIdx != nilHdr {
		attachHeader(nodes, hdrs, newRoot, hIdx)
	}
	return newRoot
}

// ettLink merges uNode's and vNode's Euler tours via half-edges heUV and heVU under keepHdrIdx.
func ettLink(nodes []ettNode, hdrs []ComponentHeader, uNode, vNode, heUV, heVU uint32, keepHdrIdx uint32) uint32 {
	tu := ettReroot(nodes, hdrs, uNode)
	tv := ettReroot(nodes, hdrs, vNode)
	nodes[tu].headerIdx = nilHdr
	nodes[tv].headerIdx = nilHdr
	merged := treapMerge(nodes, treapMerge(nodes, tu, heUV), treapMerge(nodes, tv, heVU))
	if keepHdrIdx != nilHdr {
		attachHeader(nodes, hdrs, merged, keepHdrIdx)
	}
	return merged
}

// ettCut removes tree edge half-edges (he1, he2) and returns (largeRoot, smallRoot),
// keeping oldHdrIdx on largeRoot and assigning newHdrIdx (which may be nilHdr) to smallRoot.
func ettCut(nodes []ettNode, hdrs []ComponentHeader, he1, he2 uint32, oldHdrIdx, newHdrIdx uint32) (uint32, uint32) {
	root := ettFindRoot(nodes, he1)
	nodes[root].headerIdx = nilHdr
	p1 := ettRankOf(nodes, he1)
	p2 := ettRankOf(nodes, he2)
	if p1 > p2 {
		p1, p2 = p2, p1
	}
	a, rest := treapSplit(nodes, root, p1)
	_, rest2 := treapSplit(nodes, rest, 1)
	b, rest3 := treapSplit(nodes, rest2, p2-p1-1)
	_, c := treapSplit(nodes, rest3, 1)
	t1 := treapMerge(nodes, a, c)
	t2 := b
	if t1 == nilETT || t2 == nilETT {
		panic(fmt.Sprintf("egglog: ettCut produced nil side (p1=%d p2=%d)", p1, p2))
	}
	if nodes[t1].subSize >= nodes[t2].subSize {
		attachHeader(nodes, hdrs, t1, oldHdrIdx)
		attachHeader(nodes, hdrs, t2, newHdrIdx)
		return t1, t2
	}
	attachHeader(nodes, hdrs, t2, oldHdrIdx)
	attachHeader(nodes, hdrs, t1, newHdrIdx)
	return t2, t1
}

func ettForEachVertex(nodes []ettNode, root uint32, fn func(RawID)) {
	if root == nilETT {
		return
	}
	n := &nodes[root]
	ettForEachVertex(nodes, n.left, fn)
	if (n.flags & ettFlagVertex) != 0 {
		fn(n.raw)
	}
	ettForEachVertex(nodes, n.right, fn)
}

func ettForEachActiveUse(nodes []ettNode, root uint32, fn func(RawID)) {
	if root == nilETT || (nodes[root].flags&ettFlagSubActive) == 0 {
		return
	}
	n := &nodes[root]
	ettForEachActiveUse(nodes, n.left, fn)
	if (n.flags & (ettFlagVertex | ettFlagSelfActive)) == (ettFlagVertex | ettFlagSelfActive) {
		fn(n.raw)
	}
	ettForEachActiveUse(nodes, n.right, fn)
}

func ettForEachNonTree(nodes []ettNode, root uint32, fn func(RawID)) {
	if root == nilETT || (nodes[root].flags&ettFlagSubNonTree) == 0 {
		return
	}
	n := &nodes[root]
	ettForEachNonTree(nodes, n.left, fn)
	if (n.flags & (ettFlagVertex | ettFlagSelfNonTree)) == (ettFlagVertex | ettFlagSelfNonTree) {
		fn(n.raw)
	}
	ettForEachNonTree(nodes, n.right, fn)
}

// ettVerifyTree checks all structural invariants on a Tier-L ETT rooted at root.
func ettVerifyTree(nodes []ettNode, hdrs []ComponentHeader, root uint32, wantHdrIdx uint32) error {
	wantClass := hdrs[wantHdrIdx].classID
	if root == nilETT {
		return fmt.Errorf("nil ETT root for class %d", wantClass)
	}
	if nodes[root].parent != nilETT {
		return fmt.Errorf("ETT root for class %d has non-nil parent", wantClass)
	}
	if nodes[root].headerIdx != wantHdrIdx {
		return fmt.Errorf("ETT root header mismatch for class %d", wantClass)
	}
	var walk func(idx, parent uint32) (int32, int32, [MaxLattices]uint64, bool, bool, uint32, error)
	walk = func(idx, parent uint32) (int32, int32, [MaxLattices]uint64, bool, bool, uint32, error) {
		if idx == nilETT {
			return 0, 0, [MaxLattices]uint64{}, false, false, 0, nil
		}
		n := &nodes[idx]
		if n.parent != parent {
			return 0, 0, [MaxLattices]uint64{}, false, false, 0, fmt.Errorf("ETT parent pointer mismatch")
		}
		if parent != nilETT && n.headerIdx != nilHdr {
			return 0, 0, [MaxLattices]uint64{}, false, false, 0, fmt.Errorf("non-root ETT node has non-nil header")
		}
		lc, ls, ll, la, lnt, ld, err := walk(n.left, idx)
		if err != nil {
			return 0, 0, [MaxLattices]uint64{}, false, false, 0, err
		}
		rc, rs, rl, ra, rnt, rd, err := walk(n.right, idx)
		if err != nil {
			return 0, 0, [MaxLattices]uint64{}, false, false, 0, err
		}
		cnt := 1 + lc + rc
		sz := ls + rs
		var lat [MaxLattices]uint64
		for i := 0; i < MaxLattices; i++ {
			lat[i] = ll[i] | rl[i]
		}
		au := la || ra
		nt := lnt || rnt
		dd := ld + rd
		if (n.flags & ettFlagVertex) != 0 {
			sz++
			for i := 0; i < MaxLattices; i++ {
				lat[i] |= n.valLat[i]
			}
			au = au || (n.flags&ettFlagSelfActive) != 0
			nt = nt || (n.flags&ettFlagSelfNonTree) != 0
			dd += n.selfDerivedD
		}
		gotAU := (n.flags & ettFlagSubActive) != 0
		gotNT := (n.flags & ettFlagSubNonTree) != 0
		if n.nodeCount != cnt || n.subSize != sz || n.subLat != lat || gotAU != au || gotNT != nt || n.subDerivedD != dd {
			return 0, 0, [MaxLattices]uint64{}, false, false, 0, fmt.Errorf("ETT aggregate mismatch on node raw=%d", n.raw)
		}
		return cnt, sz, lat, au, nt, dd, nil
	}
	_, _, _, _, _, _, err := walk(root, nilETT)
	return err
}
