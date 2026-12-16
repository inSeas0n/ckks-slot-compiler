// Adapted cleanly from DRed-CC v2 (MIT License, Jordan D. Endres, Zenodo DOI 10.5281/zenodo.25168015).
package dred

import "fmt"

// lctNode is a Sleator-Tarjan Link-Cut Tree node representing either a vertex (isEdge=false)
// or an explicit MSF tree edge (isEdge=true, carrying weight=rank and eid).
// Explicit edge nodes avoid vertex-weight inversion bugs and provide exact O(log |C|)
// PathMaxEdge(u, v) for MSF bottleneck rank queries and cycle-max evictions.
type lctNode struct {
	left, right, parent *lctNode
	rev                 bool

	isEdge  bool
	raw     RawID
	eid     EdgeID
	rank    uint32
	epoch   uint64
	maxRank uint32
	maxEdge EdgeID
}

func newLCTVertex(v RawID) *lctNode {
	return &lctNode{
		isEdge:  false,
		raw:     v,
		eid:     InvalidEdge,
		maxEdge: InvalidEdge,
	}
}

func newLCTEdge(eid EdgeID, rank uint32, epoch uint64) *lctNode {
	return &lctNode{
		isEdge:  true,
		raw:     InvalidRaw,
		eid:     eid,
		rank:    rank,
		epoch:   epoch,
		maxRank: rank,
		maxEdge: eid,
	}
}

func (x *lctNode) isRoot() bool {
	return x.parent == nil || (x.parent.left != x && x.parent.right != x)
}

func (x *lctNode) push() {
	if !x.rev {
		return
	}
	x.left, x.right = x.right, x.left
	if x.left != nil {
		x.left.rev = !x.left.rev
	}
	if x.right != nil {
		x.right.rev = !x.right.rev
	}
	x.rev = false
}

func (x *lctNode) pull() {
	if x.isEdge {
		x.maxRank = x.rank
		x.maxEdge = x.eid
	} else {
		x.maxRank = 0
		x.maxEdge = InvalidEdge
	}
	if x.left != nil && x.left.maxEdge != InvalidEdge {
		if x.maxEdge == InvalidEdge || x.left.maxRank > x.maxRank ||
			(x.left.maxRank == x.maxRank && x.left.maxEdge > x.maxEdge) {
			x.maxRank = x.left.maxRank
			x.maxEdge = x.left.maxEdge
		}
	}
	if x.right != nil && x.right.maxEdge != InvalidEdge {
		if x.maxEdge == InvalidEdge || x.right.maxRank > x.maxRank ||
			(x.right.maxRank == x.maxRank && x.right.maxEdge > x.maxEdge) {
			x.maxRank = x.right.maxRank
			x.maxEdge = x.right.maxEdge
		}
	}
}

func lctRotate(x *lctNode) {
	p := x.parent
	g := p.parent
	pWasRoot := p.isRoot()
	if p.left == x {
		p.left = x.right
		if x.right != nil {
			x.right.parent = p
		}
		x.right = p
	} else {
		p.right = x.left
		if x.left != nil {
			x.left.parent = p
		}
		x.left = p
	}
	p.parent = x
	x.parent = g
	if !pWasRoot {
		if g.left == p {
			g.left = x
		} else {
			g.right = x
		}
	}
	p.pull()
	x.pull()
}

func lctSplay(x *lctNode) {
	var stack [64]*lctNode
	anc := stack[:0]
	cur := x
	anc = append(anc, cur)
	for !cur.isRoot() {
		cur = cur.parent
		anc = append(anc, cur)
	}
	for i := len(anc) - 1; i >= 0; i-- {
		anc[i].push()
	}
	for !x.isRoot() {
		p := x.parent
		if !p.isRoot() {
			g := p.parent
			if (g.left == p) == (p.left == x) {
				lctRotate(p)
			} else {
				lctRotate(x)
			}
		}
		lctRotate(x)
	}
}

func lctAccess(x *lctNode) {
	var last *lctNode
	for y := x; y != nil; y = y.parent {
		lctSplay(y)
		y.right = last
		y.pull()
		last = y
	}
	lctSplay(x)
}

func lctMakeRoot(x *lctNode) {
	lctAccess(x)
	x.rev = !x.rev
	x.push()
}

func lctLinkDirect(a, b *lctNode) {
	lctMakeRoot(a)
	a.parent = b
}

func lctCutDirect(a, b *lctNode) {
	lctMakeRoot(a)
	lctAccess(b)
	if b.left != a || a.right != nil {
		panic("egglog: lctCutDirect on non-adjacent nodes")
	}
	b.left = nil
	a.parent = nil
	b.pull()
}

func lctLinkEdge(u, v, eNode *lctNode) {
	lctLinkDirect(u, eNode)
	lctLinkDirect(eNode, v)
}

func lctCutEdge(u, v, eNode *lctNode) {
	lctCutDirect(u, eNode)
	lctCutDirect(eNode, v)
}

// lctPathMaxEdge returns (maxRank, maxEdgeID) on the unique tree path u..v.
// Caller must ensure u and v are in the same LCT component and u != v.
func lctPathMaxEdge(u, v *lctNode) (uint32, EdgeID) {
	lctMakeRoot(u)
	lctAccess(v)
	return v.maxRank, v.maxEdge
}

// lctPathEdges extracts all EdgeIDs along the unique tree path u..v in exact order from u to v.
func lctPathEdges(u, v *lctNode) []EdgeID {
	lctMakeRoot(u)
	lctAccess(v)
	var out []EdgeID
	var walk func(n *lctNode)
	walk = func(n *lctNode) {
		if n == nil {
			return
		}
		n.push()
		walk(n.left)
		if n.isEdge {
			out = append(out, n.eid)
		}
		walk(n.right)
	}
	walk(v)
	return out
}

// ComponentHeader is the stable mutable header owned by a Tier-L component's ETT root.
// Storing classID here prevents treap rotations/rerootings from ever changing or losing classID.
type ComponentHeader struct {
	classID ClassID
	ettRoot *ettNode
}

// ettNode is a deterministic Treap node in a Tier-L component's Euler-Tour Tree.
// It maintains O(1)-queryable subSize, non-invertible bitwise-OR subLat monoid folds,
// subActiveUse / subNonTree sparse scan bits, and subDerivedDeg (exact derived edge count * 2).
type ettNode struct {
	left, right, parent *ettNode
	prio                uint64
	header              *ComponentHeader // non-nil ONLY on the Treap root

	nodeCount int
	subSize   int
	isVertex  bool
	raw       RawID
	eid       EdgeID

	valLat        [MaxLattices]uint64
	subLat        [MaxLattices]uint64
	selfActiveUse bool
	subActiveUse  bool
	selfNonTree   bool
	subNonTree    bool
	selfDerivedD  uint32
	subDerivedD   uint32
}

// splitmix64 provides fast, 100% deterministic priorities for balanced Treap ETTs.
func splitmix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

func (n *ettNode) pull() {
	n.nodeCount = 1
	if n.isVertex {
		n.subSize = 1
		n.subLat = n.valLat
		n.subActiveUse = n.selfActiveUse
		n.subNonTree = n.selfNonTree
		n.subDerivedD = n.selfDerivedD
	} else {
		n.subSize = 0
		n.subLat = [MaxLattices]uint64{}
		n.subActiveUse = false
		n.subNonTree = false
		n.subDerivedD = 0
	}
	if l := n.left; l != nil {
		l.parent = n
		n.nodeCount += l.nodeCount
		n.subSize += l.subSize
		for i := 0; i < MaxLattices; i++ {
			n.subLat[i] |= l.subLat[i]
		}
		if l.subActiveUse {
			n.subActiveUse = true
		}
		if l.subNonTree {
			n.subNonTree = true
		}
		n.subDerivedD += l.subDerivedD
	}
	if r := n.right; r != nil {
		r.parent = n
		n.nodeCount += r.nodeCount
		n.subSize += r.subSize
		for i := 0; i < MaxLattices; i++ {
			n.subLat[i] |= r.subLat[i]
		}
		if r.subActiveUse {
			n.subActiveUse = true
		}
		if r.subNonTree {
			n.subNonTree = true
		}
		n.subDerivedD += r.subDerivedD
	}
}

func ettUpdateUp(n *ettNode) {
	for cur := n; cur != nil; cur = cur.parent {
		cur.pull()
	}
}

func ettFindRoot(n *ettNode) *ettNode {
	for n.parent != nil {
		n = n.parent
	}
	return n
}

func ettRankOf(n *ettNode) int {
	pos := 0
	if n.left != nil {
		pos = n.left.nodeCount
	}
	for cur := n; cur.parent != nil; cur = cur.parent {
		if cur == cur.parent.right {
			pos++
			if cur.parent.left != nil {
				pos += cur.parent.left.nodeCount
			}
		}
	}
	return pos
}

func treapMerge(a, b *ettNode) *ettNode {
	if a == nil {
		if b != nil {
			b.parent = nil
		}
		return b
	}
	if b == nil {
		a.parent = nil
		return a
	}
	if a.prio > b.prio {
		a.right = treapMerge(a.right, b)
		a.pull()
		a.parent = nil
		return a
	}
	b.left = treapMerge(a, b.left)
	b.pull()
	b.parent = nil
	return b
}

// treapSplit splits t into (l, r) where l has exactly k nodes.
func treapSplit(t *ettNode, k int) (*ettNode, *ettNode) {
	if t == nil {
		return nil, nil
	}
	if k <= 0 {
		t.parent = nil
		return nil, t
	}
	if k >= t.nodeCount {
		t.parent = nil
		return t, nil
	}
	leftCnt := 0
	if t.left != nil {
		leftCnt = t.left.nodeCount
	}
	if k <= leftCnt {
		l, r := treapSplit(t.left, k)
		t.left = r
		t.pull()
		t.parent = nil
		if l != nil {
			l.parent = nil
		}
		return l, t
	}
	l, r := treapSplit(t.right, k-leftCnt-1)
	t.right = l
	t.pull()
	t.parent = nil
	if r != nil {
		r.parent = nil
	}
	return t, r
}

func attachHeader(root *ettNode, h *ComponentHeader) {
	if root == nil {
		panic("egglog: attachHeader on nil ETT root")
	}
	root.parent = nil
	root.header = h
	h.ettRoot = root
}

// ettReroot cyclically rotates vNode's Euler tour so vNode is at index 0, preserving ComponentHeader.
func ettReroot(vNode *ettNode) *ettNode {
	root := ettFindRoot(vNode)
	pos := ettRankOf(vNode)
	if pos == 0 {
		return root
	}
	h := root.header
	root.header = nil
	l, r := treapSplit(root, pos)
	newRoot := treapMerge(r, l)
	if h != nil {
		attachHeader(newRoot, h)
	}
	return newRoot
}

// ettLink merges uNode's and vNode's Euler tours via half-edges heUV and heVU under keepHeader.
func ettLink(uNode, vNode, heUV, heVU *ettNode, keepHeader *ComponentHeader) *ettNode {
	tu := ettReroot(uNode)
	tv := ettReroot(vNode)
	tu.header = nil
	tv.header = nil
	merged := treapMerge(treapMerge(tu, heUV), treapMerge(tv, heVU))
	if keepHeader != nil {
		attachHeader(merged, keepHeader)
	}
	return merged
}

// ettCut removes tree edge half-edges (he1, he2) and returns (largeRoot, smallRoot),
// keeping oldHeader on largeRoot and assigning newHeader to smallRoot.
func ettCut(he1, he2 *ettNode, oldHeader, newHeader *ComponentHeader) (*ettNode, *ettNode) {
	root := ettFindRoot(he1)
	root.header = nil
	p1 := ettRankOf(he1)
	p2 := ettRankOf(he2)
	if p1 > p2 {
		p1, p2 = p2, p1
	}
	a, rest := treapSplit(root, p1)
	_, rest2 := treapSplit(rest, 1)
	b, rest3 := treapSplit(rest2, p2-p1-1)
	_, c := treapSplit(rest3, 1)
	t1 := treapMerge(a, c)
	t2 := b
	if t1 == nil || t2 == nil {
		panic(fmt.Sprintf("egglog: ettCut produced nil side (p1=%d p2=%d)", p1, p2))
	}
	if t1.subSize >= t2.subSize {
		attachHeader(t1, oldHeader)
		attachHeader(t2, newHeader)
		return t1, t2
	}
	attachHeader(t2, oldHeader)
	attachHeader(t1, newHeader)
	return t2, t1
}

func ettForEachVertex(root *ettNode, fn func(RawID)) {
	if root == nil {
		return
	}
	ettForEachVertex(root.left, fn)
	if root.isVertex {
		fn(root.raw)
	}
	ettForEachVertex(root.right, fn)
}

func ettForEachActiveUse(root *ettNode, fn func(RawID)) {
	if root == nil || !root.subActiveUse {
		return
	}
	ettForEachActiveUse(root.left, fn)
	if root.isVertex && root.selfActiveUse {
		fn(root.raw)
	}
	ettForEachActiveUse(root.right, fn)
}

func ettForEachNonTree(root *ettNode, fn func(RawID)) {
	if root == nil || !root.subNonTree {
		return
	}
	ettForEachNonTree(root.left, fn)
	if root.isVertex && root.selfNonTree {
		fn(root.raw)
	}
	ettForEachNonTree(root.right, fn)
}

// ettVerifyTree checks all structural invariants on a Tier-L ETT rooted at root.
func ettVerifyTree(root *ettNode, wantHeader *ComponentHeader) error {
	if root == nil {
		return fmt.Errorf("nil ETT root for class %d", wantHeader.classID)
	}
	if root.parent != nil {
		return fmt.Errorf("ETT root for class %d has non-nil parent", wantHeader.classID)
	}
	if root.header != wantHeader {
		return fmt.Errorf("ETT root header mismatch for class %d", wantHeader.classID)
	}
	var walk func(n, parent *ettNode) (int, int, [MaxLattices]uint64, bool, bool, uint32, error)
	walk = func(n, parent *ettNode) (int, int, [MaxLattices]uint64, bool, bool, uint32, error) {
		if n == nil {
			return 0, 0, [MaxLattices]uint64{}, false, false, 0, nil
		}
		if n.parent != parent {
			return 0, 0, [MaxLattices]uint64{}, false, false, 0, fmt.Errorf("ETT parent pointer mismatch")
		}
		if parent != nil && n.header != nil {
			return 0, 0, [MaxLattices]uint64{}, false, false, 0, fmt.Errorf("non-root ETT node has non-nil header")
		}
		lc, ls, ll, la, lnt, ld, err := walk(n.left, n)
		if err != nil {
			return 0, 0, [MaxLattices]uint64{}, false, false, 0, err
		}
		rc, rs, rl, ra, rnt, rd, err := walk(n.right, n)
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
		if n.isVertex {
			sz++
			for i := 0; i < MaxLattices; i++ {
				lat[i] |= n.valLat[i]
			}
			au = au || n.selfActiveUse
			nt = nt || n.selfNonTree
			dd += n.selfDerivedD
		}
		if n.nodeCount != cnt || n.subSize != sz || n.subLat != lat || n.subActiveUse != au || n.subNonTree != nt || n.subDerivedD != dd {
			return 0, 0, [MaxLattices]uint64{}, false, false, 0, fmt.Errorf("ETT aggregate mismatch on node raw=%d", n.raw)
		}
		return cnt, sz, lat, au, nt, dd, nil
	}
	_, _, _, _, _, _, err := walk(root, nil)
	return err
}
