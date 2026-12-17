// Adapted cleanly from DRed-CC v2 (MIT License, Jordan D. Endres, Zenodo DOI 10.5281/zenodo.25168015).
package dred

import "fmt"

// dllNode stores intrusive doubly-linked list links for a composite term inside its sigBucket.
// Keeping bucket chains degree <= 2 gives O(1) edge mutation on departure without star-anchor
// shattering or O(m^2) clique edges. Strictly pointer-free (noscan).
type dllNode struct {
	sig      sigKey
	prev     RawID
	next     RawID
	prevEdge EdgeID // congruence edge connecting (prev, self) if != InvalidEdge
	nextEdge EdgeID // congruence edge connecting (self, next) if != InvalidEdge
	inBucket bool
	_        [3]byte
}

// sigBucket holds the head and tail of a doubly-linked chain of congruent terms sharing one sigKey.
// Strictly pointer-free (noscan), stored in bucketStore.bucketArena (index 0 = nil sentinel).
type sigBucket struct {
	head  RawID
	tail  RawID
	count uint32
}

// pendingSplice records a gap (u, v) left in a sigBucket when an intermediate term departed during
// Phase 1 and could not be safely spliced at <= current rank r (killing CE-12 ghost cycles).
type pendingSplice struct {
	sig sigKey
	u   RawID
	v   RawID
}

// parentNode is a strictly pointer-free (noscan) intrusive singly-linked list node
// storing one active parent term for a child RawID in bucketStore.parentPool.
type parentNode struct {
	parent RawID
	next   uint32 // 1-based next index in parentPool (0 = end)
}

// bucketStore manages canonical signature buckets, per-child parent indices, and DLL congruence chains.
// All sigBucket and parentNode structs live in flat noscan uint32 arenas so bucketStore has zero
// per-child slice allocations and zero heap-pointer map values.
type bucketStore struct {
	buckets     map[sigKey]uint32 // 1-based index into bucketArena (0 = absent)
	bucketArena []sigBucket       // index 0 reserved as nil sentinel
	bucketFree  []uint32          // reusable 1-based indices
	nodes       []dllNode         // indexed by RawID
	parentHead  []uint32          // indexed by child RawID (1-based head into parentPool)
	parentPool  []parentNode      // index 0 reserved as nil sentinel
	parentFree  uint32            // 1-based free-list head (threaded via next)
}

func newBucketStore() *bucketStore {
	return &bucketStore{
		buckets:     make(map[sigKey]uint32),
		bucketArena: make([]sigBucket, 1, 64),
		parentPool:  make([]parentNode, 1, 64),
	}
}

func (bs *bucketStore) reset(numTerms int) {
	if bs.buckets == nil || len(bs.buckets) > 64 {
		bs.buckets = make(map[sigKey]uint32)
	} else {
		clear(bs.buckets)
	}
	if len(bs.bucketArena) == 0 {
		bs.bucketArena = make([]sigBucket, 1, 64)
	} else {
		bs.bucketArena = bs.bucketArena[:1]
	}
	bs.bucketFree = bs.bucketFree[:0]

	if cap(bs.nodes) >= numTerms {
		bs.nodes = bs.nodes[:numTerms]
	} else {
		bs.nodes = make([]dllNode, numTerms)
	}
	for i := range bs.nodes {
		bs.nodes[i] = dllNode{
			prev:     InvalidRaw,
			next:     InvalidRaw,
			prevEdge: InvalidEdge,
			nextEdge: InvalidEdge,
		}
	}
	if cap(bs.parentHead) >= numTerms {
		bs.parentHead = bs.parentHead[:numTerms]
		clear(bs.parentHead)
	} else {
		bs.parentHead = make([]uint32, numTerms)
	}
	if len(bs.parentPool) == 0 {
		bs.parentPool = make([]parentNode, 1, 64)
	} else {
		bs.parentPool = bs.parentPool[:1]
	}
	bs.parentFree = 0
}

func (bs *bucketStore) lookupHead(sig sigKey) (RawID, bool) {
	idx := bs.buckets[sig]
	if idx == 0 {
		return InvalidRaw, false
	}
	return bs.bucketArena[idx].head, true
}

func (bs *bucketStore) ensureTerm(id RawID) {
	need := int(id) + 1
	if need <= len(bs.nodes) {
		return
	}
	oldLen := len(bs.nodes)
	if need <= cap(bs.nodes) {
		bs.nodes = bs.nodes[:need]
		for i := oldLen; i < need; i++ {
			bs.nodes[i] = dllNode{
				prev:     InvalidRaw,
				next:     InvalidRaw,
				prevEdge: InvalidEdge,
				nextEdge: InvalidEdge,
			}
		}
		bs.parentHead = bs.parentHead[:need]
		clear(bs.parentHead[oldLen:need])
		return
	}
	newCap := cap(bs.nodes) * 2
	if newCap < need {
		newCap = need
	}
	if newCap < 64 {
		newCap = 64
	}
	grownNodes := make([]dllNode, need, newCap)
	copy(grownNodes, bs.nodes)
	for i := oldLen; i < need; i++ {
		grownNodes[i] = dllNode{
			prev:     InvalidRaw,
			next:     InvalidRaw,
			prevEdge: InvalidEdge,
			nextEdge: InvalidEdge,
		}
	}
	bs.nodes = grownNodes

	grownParents := make([]uint32, need, newCap)
	copy(grownParents, bs.parentHead)
	bs.parentHead = grownParents
}

// registerParents registers parent term p on each unique child in tk.Children[0..Arity-1].
func (bs *bucketStore) registerParents(p RawID, tk TermKey) {
	bs.ensureTerm(p)
	for i := uint8(0); i < tk.Arity; i++ {
		c := tk.Children[i]
		bs.ensureTerm(c)
		// Deduplicate repeated child references within the same term (e.g., f(x, x)).
		dup := false
		for j := uint8(0); j < i; j++ {
			if tk.Children[j] == c {
				dup = true
				break
			}
		}
		if dup {
			continue
		}
		var idx uint32
		if bs.parentFree != 0 {
			idx = bs.parentFree
			bs.parentFree = bs.parentPool[idx].next
			bs.parentPool[idx] = parentNode{parent: p, next: bs.parentHead[c]}
		} else {
			if len(bs.parentPool) == 0 {
				bs.parentPool = append(bs.parentPool, parentNode{})
			}
			idx = uint32(len(bs.parentPool))
			bs.parentPool = append(bs.parentPool, parentNode{parent: p, next: bs.parentHead[c]})
		}
		bs.parentHead[c] = idx
	}
}

// unregisterParents removes parent term p from each unique child's parent list.
func (bs *bucketStore) unregisterParents(p RawID, tk TermKey) {
	for i := uint8(0); i < tk.Arity; i++ {
		c := tk.Children[i]
		if int(c) >= len(bs.parentHead) {
			continue
		}
		dup := false
		for j := uint8(0); j < i; j++ {
			if tk.Children[j] == c {
				dup = true
				break
			}
		}
		if dup {
			continue
		}
		prev := uint32(0)
		for idx := bs.parentHead[c]; idx != 0; {
			next := bs.parentPool[idx].next
			if bs.parentPool[idx].parent == p {
				if prev == 0 {
					bs.parentHead[c] = next
				} else {
					bs.parentPool[prev].next = next
				}
				bs.parentPool[idx] = parentNode{next: bs.parentFree}
				bs.parentFree = idx
				break
			}
			prev = idx
			idx = next
		}
	}
}

func (bs *bucketStore) hasParents(c RawID) bool {
	return int(c) < len(bs.parentHead) && bs.parentHead[c] != 0
}

// insert appends term u to sigBuckets[sig]. Returns the previous tail (or InvalidRaw if singleton).
// Caller creates the congruence edge (prevTail, u) and calls setLinkEdge(prevTail, u, eid).
func (bs *bucketStore) insert(u RawID, sig sigKey) RawID {
	bs.ensureTerm(u)
	nd := &bs.nodes[u]
	if nd.inBucket {
		panic(fmt.Sprintf("egglog: term %d inserted into bucket twice", u))
	}
	idx := bs.buckets[sig]
	if idx == 0 {
		if n := len(bs.bucketFree); n > 0 {
			idx = bs.bucketFree[n-1]
			bs.bucketFree = bs.bucketFree[:n-1]
			bs.bucketArena[idx] = sigBucket{head: u, tail: u, count: 1}
		} else {
			idx = uint32(len(bs.bucketArena))
			bs.bucketArena = append(bs.bucketArena, sigBucket{head: u, tail: u, count: 1})
		}
		bs.buckets[sig] = idx
		*nd = dllNode{
			inBucket: true,
			sig:      sig,
			prev:     InvalidRaw,
			next:     InvalidRaw,
			prevEdge: InvalidEdge,
			nextEdge: InvalidEdge,
		}
		return InvalidRaw
	}
	b := &bs.bucketArena[idx]
	prevTail := b.tail
	bs.nodes[prevTail].next = u
	b.tail = u
	b.count++
	*nd = dllNode{
		inBucket: true,
		sig:      sig,
		prev:     prevTail,
		next:     InvalidRaw,
		prevEdge: InvalidEdge,
		nextEdge: InvalidEdge,
	}
	return prevTail
}

// setLinkEdge records congruence edge eid between adjacent bucket members (u, v) where u.next == v.
func (bs *bucketStore) setLinkEdge(u, v RawID, eid EdgeID) {
	if int(u) >= len(bs.nodes) || int(v) >= len(bs.nodes) {
		return
	}
	if bs.nodes[u].inBucket && bs.nodes[v].inBucket && bs.nodes[u].next == v && bs.nodes[v].prev == u {
		bs.nodes[u].nextEdge = eid
		bs.nodes[v].prevEdge = eid
	}
}

// clearLinkEdge detaches congruence edge eid from its DLL endpoints if still attached.
func (bs *bucketStore) clearLinkEdge(u, v RawID, eid EdgeID) {
	if int(u) < len(bs.nodes) {
		if bs.nodes[u].nextEdge == eid {
			bs.nodes[u].nextEdge = InvalidEdge
		}
		if bs.nodes[u].prevEdge == eid {
			bs.nodes[u].prevEdge = InvalidEdge
		}
	}
	if int(v) < len(bs.nodes) {
		if bs.nodes[v].nextEdge == eid {
			bs.nodes[v].nextEdge = InvalidEdge
		}
		if bs.nodes[v].prevEdge == eid {
			bs.nodes[v].prevEdge = InvalidEdge
		}
	}
}

// unlinkResult reports the removed incident edges and any resulting neighbor gap (prev, next).
type unlinkResult struct {
	oldSig   sigKey
	prev     RawID
	next     RawID
	prevEdge EdgeID
	nextEdge EdgeID
}

// unlink removes u from its current sigBucket, relinks prev <-> next in the DLL (leaving their
// link edge as InvalidEdge until spliced), and returns removed incident edges + gap endpoints.
func (bs *bucketStore) unlink(u RawID) (unlinkResult, bool) {
	if int(u) >= len(bs.nodes) || !bs.nodes[u].inBucket {
		return unlinkResult{}, false
	}
	nd := &bs.nodes[u]
	res := unlinkResult{
		oldSig:   nd.sig,
		prev:     nd.prev,
		next:     nd.next,
		prevEdge: nd.prevEdge,
		nextEdge: nd.nextEdge,
	}
	idx := bs.buckets[nd.sig]
	var b *sigBucket
	if idx != 0 {
		b = &bs.bucketArena[idx]
	}
	if res.prev != InvalidRaw {
		bs.nodes[res.prev].next = res.next
		bs.nodes[res.prev].nextEdge = InvalidEdge
	} else if b != nil {
		b.head = res.next
	}
	if res.next != InvalidRaw {
		bs.nodes[res.next].prev = res.prev
		bs.nodes[res.next].prevEdge = InvalidEdge
	} else if b != nil {
		b.tail = res.prev
	}
	if b != nil {
		b.count--
		if b.count == 0 {
			delete(bs.buckets, nd.sig)
			bs.bucketFree = append(bs.bucketFree, idx)
		}
	}
	*nd = dllNode{
		inBucket: false,
		prev:     InvalidRaw,
		next:     InvalidRaw,
		prevEdge: InvalidEdge,
		nextEdge: InvalidEdge,
	}
	return res, true
}

// areAdjacentUnlinked reports whether u and v are currently adjacent in the same sigBucket
// with no congruence edge linking them yet.
func (bs *bucketStore) areAdjacentUnlinked(u, v RawID) (sigKey, bool) {
	if int(u) >= len(bs.nodes) || int(v) >= len(bs.nodes) {
		return sigKey{}, false
	}
	nu := &bs.nodes[u]
	nv := &bs.nodes[v]
	if !nu.inBucket || !nv.inBucket || nu.sig != nv.sig {
		return sigKey{}, false
	}
	if nu.next == v && nv.prev == u && nu.nextEdge == InvalidEdge && nv.prevEdge == InvalidEdge {
		return nu.sig, true
	}
	return sigKey{}, false
}

// checkInvariants verifies structural integrity of all DLL buckets and congruence edge pointers.
func (bs *bucketStore) checkInvariants(
	activeTerm func(RawID) bool,
	canonSig func(RawID) (sigKey, bool),
	validCongEdge func(EdgeID, RawID, RawID) bool,
) error {
	seen := make(map[RawID]bool)
	for sig, idx := range bs.buckets {
		if idx == 0 || int(idx) >= len(bs.bucketArena) {
			return fmt.Errorf("sigBucket %+v has invalid arena idx %d", sig, idx)
		}
		b := &bs.bucketArena[idx]
		if b.count == 0 || b.head == InvalidRaw || b.tail == InvalidRaw {
			return fmt.Errorf("sigBucket %+v has invalid count=%d head=%d tail=%d", sig, b.count, b.head, b.tail)
		}
		cur := b.head
		prev := InvalidRaw
		var cnt uint32
		for cur != InvalidRaw {
			if seen[cur] {
				return fmt.Errorf("sigBucket cycle or duplicate term %d", cur)
			}
			seen[cur] = true
			if !activeTerm(cur) {
				return fmt.Errorf("inactive term %d leaked in sigBucket", cur)
			}
			nd := bs.nodes[cur]
			if !nd.inBucket || nd.sig != sig || nd.prev != prev {
				return fmt.Errorf("dllNode mismatch on term %d: inBucket=%v sig=%+v prev=%d wantPrev=%d", cur, nd.inBucket, nd.sig, nd.prev, prev)
			}
			gotSig, ok := canonSig(cur)
			if !ok || gotSig != sig {
				return fmt.Errorf("stale sig on term %d: bucket=%+v actual=%+v", cur, sig, gotSig)
			}
			if prev != InvalidRaw {
				if nd.prevEdge == InvalidEdge || bs.nodes[prev].nextEdge != nd.prevEdge {
					return fmt.Errorf("missing or asymmetric DLL edge between %d and %d", prev, cur)
				}
				if !validCongEdge(nd.prevEdge, prev, cur) {
					return fmt.Errorf("invalid congruence edge %d between %d and %d", nd.prevEdge, prev, cur)
				}
			} else if nd.prevEdge != InvalidEdge {
				return fmt.Errorf("head term %d has non-invalid prevEdge %d", cur, nd.prevEdge)
			}
			prev = cur
			cur = nd.next
			cnt++
		}
		if prev != b.tail || cnt != b.count {
			return fmt.Errorf("sigBucket %+v tail/count mismatch: tail=%d want=%d cnt=%d want=%d", sig, prev, b.tail, cnt, b.count)
		}
		if bs.nodes[b.tail].nextEdge != InvalidEdge {
			return fmt.Errorf("tail term %d has non-invalid nextEdge %d", b.tail, bs.nodes[b.tail].nextEdge)
		}
	}
	for id := RawID(0); int(id) < len(bs.nodes); id++ {
		if activeTerm(id) {
			if _, isComposite := canonSig(id); isComposite && !seen[id] {
				return fmt.Errorf("active composite term %d missing from sigBuckets", id)
			}
		} else if bs.nodes[id].inBucket {
			return fmt.Errorf("inactive term %d marked inBucket", id)
		}
	}
	return nil
}
