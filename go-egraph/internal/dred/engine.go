// Adapted cleanly from DRed-CC v2 (MIT License, Jordan D. Endres, Zenodo DOI 10.5281/zenodo.25168015).
package dred

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math/bits"
	"slices"
)

type normFile struct {
	terms    []RawID
	unions   []UnionPair
	facts    []FactKey
	lattices []LatticeContrib
	attrs    []NodeAttr
}

func packTermAttrKey(term RawID, key uint8) uint64 {
	return (uint64(key) << 32) | uint64(term)
}

func packOpClassKey(op OpID, cid ClassID) uint64 {
	return (uint64(op) << 32) | uint64(cid)
}

func packRelColKey(rel RelID, col uint8, cid ClassID) uint64 {
	return (uint64(rel) << 40) | (uint64(col) << 32) | uint64(cid)
}

func packAttrValKey(key uint8, val uint32) uint64 {
	return (uint64(key) << 32) | uint64(val)
}

type latGuardWitness struct {
	lat        LatID
	anchor     RawID
	mask       uint64
	isTransfer bool
	actionIdx  int
}

type termUseNode struct {
	term      RawID
	deriv     DerivID
	prev      uint32 // 1-based prev in term's DLL (0 = head)
	next      uint32 // 1-based next in term's DLL (0 = tail)
	derivNext uint32 // 1-based next in deriv's singly-linked list (0 = end)
}

type derivRec struct {
	alive        bool
	hasHeadEdge0 bool
	ruleIdx      int
	actionIdx    int
	rank         uint32
	dedupHash    uint64
	dedupKeyOff  uint32
	dedupKeyLen  uint32
	dedupNext    uint32 // 1-based next DerivID in derivDedupBuckets chain (0 = end)
	termUseHead  uint32 // 1-based head index in termUsePool (0 = empty)

	termOff uint32
	termLen uint32
	factOff uint32
	factLen uint32
	eqOff   uint32
	eqLen   uint32
	attrOff uint32
	attrLen uint32
	latOff  uint32
	latLen  uint32

	headKind   ActionKind
	headEdge0  EdgeID
	headFact   FactKey
	headLat    LatID
	headTarget RawID
	headBits   uint64
	headTerm   RawID
}

type latDropItem struct {
	v   RawID
	cid ClassID
	lat LatID
}

type rankBucket struct {
	checkDerivs []DerivID
	deadTerms   []RawID
	deadFacts   []FactKey
	latDrops    []latDropItem
	deadAttrs   []NodeAttr
	deadEdges   []EdgeID
}

type rankQueue struct {
	buckets    map[uint32]*rankBucket
	bucketPool []*rankBucket
	ranks      []uint32
}

const maxRankBucketPool = 64

func (rq *rankQueue) reset() {
	if rq.buckets == nil {
		rq.buckets = make(map[uint32]*rankBucket)
	} else {
		for _, b := range rq.buckets {
			rq.recycleBucket(b)
		}
		clear(rq.buckets)
	}
	rq.ranks = rq.ranks[:0]
}

func (rq *rankQueue) recycleBucket(b *rankBucket) {
	if b == nil || len(rq.bucketPool) >= maxRankBucketPool {
		return
	}
	b.checkDerivs = b.checkDerivs[:0]
	b.deadTerms = b.deadTerms[:0]
	b.deadFacts = b.deadFacts[:0]
	b.latDrops = b.latDrops[:0]
	b.deadAttrs = b.deadAttrs[:0]
	b.deadEdges = b.deadEdges[:0]
	rq.bucketPool = append(rq.bucketPool, b)
}

func (rq *rankQueue) pushRank(r uint32) {
	rq.ranks = append(rq.ranks, r)
	i := len(rq.ranks) - 1
	for i > 0 {
		p := (i - 1) >> 1
		if rq.ranks[p] <= rq.ranks[i] {
			break
		}
		rq.ranks[p], rq.ranks[i] = rq.ranks[i], rq.ranks[p]
		i = p
	}
}

func (rq *rankQueue) popRank() uint32 {
	top := rq.ranks[0]
	last := len(rq.ranks) - 1
	rq.ranks[0] = rq.ranks[last]
	rq.ranks = rq.ranks[:last]
	i := 0
	for {
		l := (i << 1) + 1
		if l >= last {
			break
		}
		smallest := l
		if r := l + 1; r < last && rq.ranks[r] < rq.ranks[l] {
			smallest = r
		}
		if rq.ranks[i] <= rq.ranks[smallest] {
			break
		}
		rq.ranks[i], rq.ranks[smallest] = rq.ranks[smallest], rq.ranks[i]
		i = smallest
	}
	return top
}

func (rq *rankQueue) bucket(r uint32) *rankBucket {
	b := rq.buckets[r]
	if b == nil {
		if n := len(rq.bucketPool); n > 0 {
			b = rq.bucketPool[n-1]
			rq.bucketPool[n-1] = nil
			rq.bucketPool = rq.bucketPool[:n-1]
		} else {
			b = &rankBucket{}
		}
		rq.buckets[r] = b
		rq.pushRank(r)
	}
	return b
}

func (rq *rankQueue) popMinRank() (uint32, *rankBucket, bool) {
	for len(rq.ranks) > 0 {
		r := rq.popRank()
		b := rq.buckets[r]
		if b == nil {
			continue
		}
		return r, b, true
	}
	return 0, nil, false
}

func growSlice[T any](s []T, need int) []T {
	if need <= len(s) {
		return s
	}
	if need <= cap(s) {
		oldLen := len(s)
		s = s[:need]
		clear(s[oldLen:need])
		return s
	}
	newCap := cap(s) * 2
	if newCap < need {
		newCap = need
	}
	if newCap < 64 {
		newCap = 64
	}
	grown := make([]T, need, newCap)
	copy(grown, s)
	return grown
}

// Engine is the pure-stdlib, history-independent Decremental Egglog engine combining
// Adaptive Two-Tier MSF Dynamic Connectivity, DLL Congruence Buckets, Rank-Stratified
// WF-DRed-CC Over-Deletion, Single-Witness Rank-Bounded B/F, and Non-Invertible ETT Lattices.
type Engine struct {
	cfg         Config
	stats       Stats
	rules       []Rule
	ruleCanWCOJ []bool

	// Global immutable interning tables (preserved across RebuildFromBase).
	terms     []TermKey
	termIndex map[TermKey]RawID
	termDepth []uint32

	// Multi-provenance per-file base EDB store.
	epoch           uint64
	files           map[FileID]*normFile
	baseTermCount   []int // indexed by RawID
	baseUnionCount  map[UnionPair]int
	baseUnionEpoch  map[UnionPair]uint64
	baseFactCount   map[FactKey]int
	baseLatCount    map[LatticeContrib]int
	baseLatContribs [][MaxLattices]map[uint64]int // indexed by RawID
	baseAttrCount   map[NodeAttr]int

	// Live runtime state (reconstructed cleanly on RebuildFromBase).
	forest         *connForest
	buckets        *bucketStore
	baseUnionEdge  map[UnionPair]EdgeID
	termActive     []bool
	termRank       []uint32
	liveTermCount  int
	termSkolems    []map[DerivID]struct{} // indexed by RawID
	activeTermByOp map[OpID]map[RawID]struct{}
	termOpClass    []ClassID // indexed by RawID; InvalidClass when unset
	termsByOpClass map[uint64]map[RawID]struct{}

	activeAttrsByTK map[uint64]map[uint32]struct{}
	activeAttrTerms map[uint64]map[RawID]struct{}

	factRank       map[FactKey]uint32
	factSupports   map[FactKey]map[DerivID]struct{}
	factCanonKey   map[FactKey]canonFactKey
	quotIndex      map[RelID]map[canonFactKey]map[FactKey]struct{}
	quotByCol      map[uint64]map[canonFactKey]struct{}
	vertexFactUses []map[FactKey]struct{} // indexed by RawID

	vertexDerivedLats [][MaxLattices]map[DerivID]uint64 // indexed by RawID

	derivs            []derivRec
	derivExtraEdges   map[DerivID][]EdgeID // overflow only when >1 edge on one derivation
	derivTermPool     []RawID
	derivFactPool     []FactKey
	derivEqPool       []UnionPair
	derivAttrPool     []NodeAttr
	derivLatPool      []latGuardWitness
	derivKeyPool      []byte
	derivDedupBuckets []uint32 // 1-based DerivID chain head per hash bucket (power-of-2 len)
	derivDedupCount   int
	termUsePool       []termUseNode // index 0 = nil sentinel
	termUseFree       uint32        // 1-based free-list head (threaded via next)
	termUseHead       []uint32      // indexed by RawID (1-based head in termUsePool)
	termUseCount      []uint32      // indexed by RawID
	termUseMark       []uint32      // indexed by RawID (O(1) dedup stamp during indexDeriv)
	termUseStamp      uint32
	factDerivUses     map[FactKey]map[DerivID]struct{}
	attrDerivUses     map[NodeAttr]map[DerivID]struct{}
	latWatchers       [MaxLattices]map[ClassID]map[DerivID]struct{}

	// Phase-3 saturation worklists & reusable scratch state (zero-alloc incremental semi-naive).
	pendingUnions []EdgeID
	deltaFacts    map[FactKey]struct{}
	deltaTerms    map[RawID]struct{}
	deltaClasses  map[ClassID]struct{}
	deltaAttrs    map[NodeAttr]struct{}
	matchScratch  matchState
	deltaScratch  semiNaiveDelta
	wcoj          wcojCache

	// Reusable per-Engine scratch buffers for zero-alloc diffing, merge/split, and Phase-1 over-deletion.
	scratchStamp         uint32
	scratchSeen          []uint32
	dirtyParentsBuf      []RawID
	dirtyFactsScratch    map[FactKey]struct{}
	pendingRehashScratch map[RawID]struct{}
	rqScratch            rankQueue
	termDeltaScratch     map[RawID]int
	unionDeltaScratch    map[UnionPair]int
	factDeltaScratch     map[FactKey]int
	latDeltaScratch      map[LatticeContrib]int
	attrDeltaScratch     map[NodeAttr]int

	// Bounded pools for short-lived small set maps churned during splits, merges, and rebuilds.
	factBucketPool []map[FactKey]struct{}
	canonSetPool   []map[canonFactKey]struct{}
	rawSetPool     []map[RawID]struct{}
	derivSetPool   []map[DerivID]struct{}
}

const maxSmallMapPool = 4096

func (e *Engine) allocFactBucket() map[FactKey]struct{} {
	if n := len(e.factBucketPool); n > 0 {
		m := e.factBucketPool[n-1]
		e.factBucketPool[n-1] = nil
		e.factBucketPool = e.factBucketPool[:n-1]
		return m
	}
	return make(map[FactKey]struct{})
}

func (e *Engine) freeFactBucket(m map[FactKey]struct{}) {
	if m == nil || len(e.factBucketPool) >= maxSmallMapPool {
		return
	}
	if len(m) > 0 {
		clear(m)
	}
	e.factBucketPool = append(e.factBucketPool, m)
}

func (e *Engine) allocCanonSet() map[canonFactKey]struct{} {
	if n := len(e.canonSetPool); n > 0 {
		m := e.canonSetPool[n-1]
		e.canonSetPool[n-1] = nil
		e.canonSetPool = e.canonSetPool[:n-1]
		return m
	}
	return make(map[canonFactKey]struct{})
}

func (e *Engine) freeCanonSet(m map[canonFactKey]struct{}) {
	if m == nil || len(e.canonSetPool) >= maxSmallMapPool {
		return
	}
	if len(m) > 0 {
		clear(m)
	}
	e.canonSetPool = append(e.canonSetPool, m)
}

func (e *Engine) allocRawSet() map[RawID]struct{} {
	if n := len(e.rawSetPool); n > 0 {
		m := e.rawSetPool[n-1]
		e.rawSetPool[n-1] = nil
		e.rawSetPool = e.rawSetPool[:n-1]
		return m
	}
	return make(map[RawID]struct{})
}

func (e *Engine) freeRawSet(m map[RawID]struct{}) {
	if m == nil || len(e.rawSetPool) >= maxSmallMapPool {
		return
	}
	if len(m) > 0 {
		clear(m)
	}
	e.rawSetPool = append(e.rawSetPool, m)
}

func (e *Engine) allocDerivSet() map[DerivID]struct{} {
	if n := len(e.derivSetPool); n > 0 {
		m := e.derivSetPool[n-1]
		e.derivSetPool[n-1] = nil
		e.derivSetPool = e.derivSetPool[:n-1]
		return m
	}
	return make(map[DerivID]struct{})
}

func (e *Engine) freeDerivSet(m map[DerivID]struct{}) {
	if m == nil || len(e.derivSetPool) >= maxSmallMapPool {
		return
	}
	if len(m) > 0 {
		clear(m)
	}
	e.derivSetPool = append(e.derivSetPool, m)
}

// NewEngine creates a new Decremental Egglog engine with normalized Config defaults.
func NewEngine(cfg Config) *Engine {
	cfg = normalizeConfig(cfg)
	e := &Engine{
		cfg:            cfg,
		termIndex:      make(map[TermKey]RawID),
		files:          make(map[FileID]*normFile),
		baseUnionCount: make(map[UnionPair]int),
		baseUnionEpoch: make(map[UnionPair]uint64),
		baseFactCount:  make(map[FactKey]int),
		baseLatCount:   make(map[LatticeContrib]int),
		baseAttrCount:  make(map[NodeAttr]int),
	}
	e.forest = newConnForest(cfg, &e.stats)
	e.buckets = newBucketStore()
	e.resetDerivedState()
	return e
}

func (e *Engine) nextScratchStamp() uint32 {
	e.scratchStamp++
	if e.scratchStamp == 0 {
		clear(e.scratchSeen)
		e.scratchStamp = 1
	}
	return e.scratchStamp
}

func (e *Engine) resetDerivedState() {
	n := len(e.terms)
	e.forest.reset(n)
	e.buckets.reset(n)
	if e.baseUnionEdge == nil {
		e.baseUnionEdge = make(map[UnionPair]EdgeID)
	} else {
		clear(e.baseUnionEdge)
	}
	if cap(e.termActive) >= n {
		e.termActive = e.termActive[:n]
		clear(e.termActive)
	} else {
		e.termActive = make([]bool, n)
	}
	if cap(e.termRank) >= n {
		e.termRank = e.termRank[:n]
	} else {
		e.termRank = make([]uint32, n)
	}
	for i := range e.termRank {
		e.termRank[i] = infRank
	}
	e.liveTermCount = 0

	if cap(e.termSkolems) >= n {
		oldLen := len(e.termSkolems)
		e.termSkolems = e.termSkolems[:n]
		for i := range e.termSkolems {
			if i < oldLen {
				if len(e.termSkolems[i]) > 0 {
					clear(e.termSkolems[i])
				}
			} else {
				e.termSkolems[i] = nil
			}
		}
	} else {
		e.termSkolems = make([]map[DerivID]struct{}, n)
	}
	if e.activeTermByOp == nil {
		e.activeTermByOp = make(map[OpID]map[RawID]struct{})
	} else {
		clear(e.activeTermByOp)
	}
	if cap(e.termOpClass) >= n {
		e.termOpClass = e.termOpClass[:n]
	} else {
		e.termOpClass = make([]ClassID, n)
	}
	for i := range e.termOpClass {
		e.termOpClass[i] = InvalidClass
	}
	if e.termsByOpClass == nil {
		e.termsByOpClass = make(map[uint64]map[RawID]struct{})
	} else {
		for _, m := range e.termsByOpClass {
			e.freeRawSet(m)
		}
		clear(e.termsByOpClass)
	}

	if e.activeAttrsByTK == nil {
		e.activeAttrsByTK = make(map[uint64]map[uint32]struct{})
	} else {
		clear(e.activeAttrsByTK)
	}
	if e.activeAttrTerms == nil {
		e.activeAttrTerms = make(map[uint64]map[RawID]struct{})
	} else {
		clear(e.activeAttrTerms)
	}

	if e.factRank == nil {
		e.factRank = make(map[FactKey]uint32)
	} else {
		clear(e.factRank)
	}
	if e.factSupports == nil {
		e.factSupports = make(map[FactKey]map[DerivID]struct{})
	} else {
		for _, m := range e.factSupports {
			e.freeDerivSet(m)
		}
		clear(e.factSupports)
	}
	if e.factCanonKey == nil {
		e.factCanonKey = make(map[FactKey]canonFactKey)
	} else {
		clear(e.factCanonKey)
	}
	if e.quotIndex == nil {
		e.quotIndex = make(map[RelID]map[canonFactKey]map[FactKey]struct{})
	} else {
		for _, byRel := range e.quotIndex {
			for _, bucket := range byRel {
				e.freeFactBucket(bucket)
			}
			clear(byRel)
		}
	}
	if e.quotByCol == nil {
		e.quotByCol = make(map[uint64]map[canonFactKey]struct{})
	} else {
		for _, m := range e.quotByCol {
			e.freeCanonSet(m)
		}
		clear(e.quotByCol)
	}
	e.wcoj.reset()
	if cap(e.vertexFactUses) >= n {
		oldLen := len(e.vertexFactUses)
		e.vertexFactUses = e.vertexFactUses[:n]
		for i := range e.vertexFactUses {
			if i < oldLen {
				if len(e.vertexFactUses[i]) > 0 {
					clear(e.vertexFactUses[i])
				}
			} else {
				e.vertexFactUses[i] = nil
			}
		}
	} else {
		e.vertexFactUses = make([]map[FactKey]struct{}, n)
	}

	if cap(e.vertexDerivedLats) >= n {
		oldLen := len(e.vertexDerivedLats)
		e.vertexDerivedLats = e.vertexDerivedLats[:n]
		for i := range e.vertexDerivedLats {
			if i < oldLen {
				for lat := 0; lat < MaxLattices; lat++ {
					if len(e.vertexDerivedLats[i][lat]) > 0 {
						clear(e.vertexDerivedLats[i][lat])
					}
				}
			} else {
				e.vertexDerivedLats[i] = [MaxLattices]map[DerivID]uint64{}
			}
		}
	} else {
		e.vertexDerivedLats = make([][MaxLattices]map[DerivID]uint64, n)
	}

	e.derivs = e.derivs[:0]
	if e.derivExtraEdges != nil {
		clear(e.derivExtraEdges)
	}
	e.derivTermPool = e.derivTermPool[:0]
	e.derivFactPool = e.derivFactPool[:0]
	e.derivEqPool = e.derivEqPool[:0]
	e.derivAttrPool = e.derivAttrPool[:0]
	e.derivLatPool = e.derivLatPool[:0]
	e.derivKeyPool = e.derivKeyPool[:0]
	if len(e.derivDedupBuckets) > 0 {
		clear(e.derivDedupBuckets)
	}
	e.derivDedupCount = 0
	e.termUsePool = append(e.termUsePool[:0], termUseNode{}) // index 0 = nil sentinel
	e.termUseFree = 0
	if cap(e.termUseHead) >= n {
		e.termUseHead = e.termUseHead[:n]
		clear(e.termUseHead)
		e.termUseCount = e.termUseCount[:n]
		clear(e.termUseCount)
		e.termUseMark = e.termUseMark[:n]
		clear(e.termUseMark)
	} else {
		e.termUseHead = make([]uint32, n)
		e.termUseCount = make([]uint32, n)
		e.termUseMark = make([]uint32, n)
	}
	e.termUseStamp = 0
	if e.factDerivUses == nil {
		e.factDerivUses = make(map[FactKey]map[DerivID]struct{})
	} else {
		for _, m := range e.factDerivUses {
			e.freeDerivSet(m)
		}
		clear(e.factDerivUses)
	}
	if e.attrDerivUses == nil {
		e.attrDerivUses = make(map[NodeAttr]map[DerivID]struct{})
	} else {
		for _, m := range e.attrDerivUses {
			e.freeDerivSet(m)
		}
		clear(e.attrDerivUses)
	}
	for i := 0; i < MaxLattices; i++ {
		if e.latWatchers[i] == nil {
			e.latWatchers[i] = make(map[ClassID]map[DerivID]struct{})
		} else {
			for _, m := range e.latWatchers[i] {
				e.freeDerivSet(m)
			}
			clear(e.latWatchers[i])
		}
	}
	e.pendingUnions = e.pendingUnions[:0]
	if e.deltaFacts == nil {
		e.deltaFacts = make(map[FactKey]struct{})
	} else {
		clear(e.deltaFacts)
	}
	if e.deltaTerms == nil {
		e.deltaTerms = make(map[RawID]struct{})
	} else {
		clear(e.deltaTerms)
	}
	if e.deltaClasses == nil {
		e.deltaClasses = make(map[ClassID]struct{})
	} else {
		clear(e.deltaClasses)
	}
	if e.deltaAttrs == nil {
		e.deltaAttrs = make(map[NodeAttr]struct{})
	} else {
		clear(e.deltaAttrs)
	}
	if cap(e.scratchSeen) >= n {
		e.scratchSeen = e.scratchSeen[:n]
		clear(e.scratchSeen)
	} else {
		e.scratchSeen = make([]uint32, n)
	}
	e.scratchStamp = 0
}

func (e *Engine) ensureTermSlots(id RawID) {
	need := int(id) + 1
	if need <= len(e.termActive) && need <= len(e.baseTermCount) {
		return
	}
	oldAct := len(e.termActive)
	if need > oldAct {
		e.termActive = growSlice(e.termActive, need)
		e.termRank = growSlice(e.termRank, need)
		for i := oldAct; i < need; i++ {
			e.termRank[i] = infRank
		}
		e.termOpClass = growSlice(e.termOpClass, need)
		for i := oldAct; i < need; i++ {
			e.termOpClass[i] = InvalidClass
		}
		e.termSkolems = growSlice(e.termSkolems, need)
		e.vertexFactUses = growSlice(e.vertexFactUses, need)
		e.vertexDerivedLats = growSlice(e.vertexDerivedLats, need)
		e.termUseHead = growSlice(e.termUseHead, need)
		e.termUseCount = growSlice(e.termUseCount, need)
		e.termUseMark = growSlice(e.termUseMark, need)
		e.scratchSeen = growSlice(e.scratchSeen, need)
	}
	if need > len(e.baseTermCount) {
		e.baseTermCount = growSlice(e.baseTermCount, need)
		e.baseLatContribs = growSlice(e.baseLatContribs, need)
	}
	e.buckets.ensureTerm(id)
	e.forest.ensureVertCapacity(id)
}

// AddRule registers a monotone Stratum-0 rule and saturates any existing state against it.
func (e *Engine) AddRule(r Rule) {
	e.rules = append(e.rules, r)
	multiRel := 0
	for _, a := range r.Body {
		if a.Kind == AtomRel && a.Arity >= 2 {
			multiRel++
		}
	}
	e.ruleCanWCOJ = append(e.ruleCanWCOJ, multiRel >= 2)
	if e.liveTermCount > 0 {
		e.seedAllToDelta()
		e.saturatePhase3()
	}
}

// LookupConst looks up an already-interned Arity==0 constant/entity term without mutating the engine.
func (e *Engine) LookupConst(op OpID, key string) (RawID, bool) {
	if id, ok := e.termIndex[TermKey{Op: op, Arity: 0, ConstKey: key}]; ok {
		return id, true
	}
	return InvalidRaw, false
}

// InternConst interns an Arity==0 content-anchored constant/entity term.
func (e *Engine) InternConst(op OpID, key string) RawID {
	tk := TermKey{Op: op, Arity: 0, ConstKey: key}
	if id, ok := e.termIndex[tk]; ok {
		return id
	}
	id := RawID(len(e.terms))
	e.terms = append(e.terms, tk)
	e.termDepth = append(e.termDepth, 0)
	e.termIndex[tk] = id
	e.ensureTermSlots(id)
	return id
}

// InternApp interns an Arity>=0 function application e-node over original base/Skolem child RawIDs.
func (e *Engine) InternApp(op OpID, children ...RawID) RawID {
	if len(children) > MaxTermArity {
		panic(fmt.Sprintf("egglog: InternApp arity %d exceeds MaxTermArity=%d", len(children), MaxTermArity))
	}
	tk := TermKey{Op: op, Arity: uint8(len(children))}
	var maxChildDepth uint32
	for i, c := range children {
		tk.Children[i] = c
		if int(c) < len(e.termDepth) && e.termDepth[c] > maxChildDepth {
			maxChildDepth = e.termDepth[c]
		}
	}
	if id, ok := e.termIndex[tk]; ok {
		return id
	}
	id := RawID(len(e.terms))
	e.terms = append(e.terms, tk)
	var depth uint32
	if len(children) > 0 {
		depth = maxChildDepth + 1
	}
	e.termDepth = append(e.termDepth, depth)
	e.termIndex[tk] = id
	e.ensureTermSlots(id)
	return id
}

// TermOf returns the immutable TermKey for an interned RawID.
func (e *Engine) TermOf(id RawID) (TermKey, bool) {
	if int(id) >= len(e.terms) {
		return TermKey{}, false
	}
	return e.terms[id], true
}

// IsActiveTerm reports whether id is currently live (base-owned or active Skolem).
func (e *Engine) IsActiveTerm(id RawID) bool {
	return int(id) < len(e.termActive) && e.termActive[id]
}

// Find returns the current canonical ClassID of term id (InvalidClass if inactive).
func (e *Engine) Find(id RawID) ClassID {
	if !e.IsActiveTerm(id) {
		return InvalidClass
	}
	return e.forest.find(id)
}

// Equivalent reports whether active terms a and b belong to the same equivalence class.
func (e *Engine) Equivalent(a, b RawID) bool {
	ca := e.Find(a)
	return ca != InvalidClass && ca == e.Find(b)
}

// Connected reports whether active terms a and b are connected in the surviving Rank-MSF.
// It is an alias for Equivalent(a, b).
func (e *Engine) Connected(a, b RawID) bool {
	return e.Equivalent(a, b)
}

// Epoch returns the engine's current monotonic edit epoch.
func (e *Engine) Epoch() uint64 {
	return e.epoch
}

// Retract removes one or more files from the base EDB and incrementally restores exact fixpoint state.
func (e *Engine) Retract(fids ...FileID) {
	if len(fids) == 0 {
		return
	}
	e.ApplyFileEdits(fids, nil)
}

// DeleteFile removes a single file from the base EDB and incrementally restores exact fixpoint state.
func (e *Engine) DeleteFile(fid FileID) {
	e.ApplyFileEdits([]FileID{fid}, nil)
}

// IsEdgeAlive reports whether connectivity edge eid is currently surviving (non-deleted, non-suspended).
func (e *Engine) IsEdgeAlive(eid EdgeID) bool {
	return e.forest.isEdgeAlive(eid)
}

// EdgeProvenance returns the full provenance metadata for a live connectivity edge.
func (e *Engine) EdgeProvenance(eid EdgeID) (EdgeProvenance, bool) {
	return e.forest.edgeProvenance(eid)
}

// SurvivingBaseAxioms returns a deterministically sorted slice of all currently surviving
// base EDB equality axioms.
func (e *Engine) SurvivingBaseAxioms() []AxiomRef {
	out := make([]AxiomRef, 0, len(e.baseUnionCount))
	for p, cnt := range e.baseUnionCount {
		if cnt <= 0 {
			continue
		}
		out = append(out, AxiomRef{
			AxiomID:   formatBaseAxiomID(p.A, p.B),
			Kind:      "base",
			RuleName:  "base",
			Epoch:     e.baseUnionEpoch[p],
			Rank:      0,
			EndpointA: p.A,
			EndpointB: p.B,
		})
	}
	slices.SortFunc(out, func(a, b AxiomRef) int {
		if a.EndpointA != b.EndpointA {
			if a.EndpointA < b.EndpointA {
				return -1
			}
			return 1
		}
		if a.EndpointB != b.EndpointB {
			if a.EndpointB < b.EndpointB {
				return -1
			}
			return 1
		}
		return 0
	})
	return out
}

// ClassMembers returns all active RawIDs in equivalence class c.
func (e *Engine) ClassMembers(c ClassID) []RawID {
	return e.forest.classMembers(c)
}

// ForEachClassMember visits every active RawID in equivalence class c without allocating a slice copy.
// Callers must not mutate class membership during traversal.
func (e *Engine) ForEachClassMember(c ClassID, fn func(RawID)) {
	e.forest.forEachClassMember(c, fn)
}

// ClassSize returns the cardinality of equivalence class c.
func (e *Engine) ClassSize(c ClassID) int {
	return e.forest.classSize(c)
}

// LatticeValue returns the exact join-semilattice bitmask of id's equivalence class for lat.
func (e *Engine) LatticeValue(lat LatID, id RawID) uint64 {
	if lat >= MaxLattices || !e.IsActiveTerm(id) {
		return 0
	}
	c := e.forest.find(id)
	if c == InvalidClass {
		return 0
	}
	return e.forest.classLattices(c)[lat]
}

// HasFact reports canonical membership of f modulo current equivalence classes.
func (e *Engine) HasFact(f FactKey) bool {
	ck, ok := e.canonicalizeFact(f)
	if !ok {
		return false
	}
	byRel := e.quotIndex[f.Rel]
	if byRel == nil {
		return false
	}
	return len(byRel[ck]) > 0
}

// QueryFacts returns all live concrete base+derived tuples in relation rel.
func (e *Engine) QueryFacts(rel RelID) []FactKey {
	byRel := e.quotIndex[rel]
	if len(byRel) == 0 {
		return nil
	}
	var out []FactKey
	for _, bucket := range byRel {
		for fk := range bucket {
			out = append(out, fk)
		}
	}
	return out
}

// ForEachFactByCol invokes fn for every live concrete FactKey in rel whose col-th argument
// belongs to canonical equivalence class cid. Returning false from fn stops iteration early.
// Uses the maintained quotByCol + quotIndex tables in O(|matches|) without scanning rel.
func (e *Engine) ForEachFactByCol(rel RelID, col uint8, cid ClassID, fn func(FactKey) bool) {
	if cid == InvalidClass {
		return
	}
	cks := e.quotByCol[packRelColKey(rel, col, cid)]
	if len(cks) == 0 {
		return
	}
	byRel := e.quotIndex[rel]
	if len(byRel) == 0 {
		return
	}
	for ck := range cks {
		for fk := range byRel[ck] {
			if !fn(fk) {
				return
			}
		}
	}
}

// QueryFactsByCol returns all live concrete base+derived tuples in relation rel
// whose col-th argument belongs to canonical equivalence class cid.
func (e *Engine) QueryFactsByCol(rel RelID, col uint8, cid ClassID) []FactKey {
	if cid == InvalidClass {
		return nil
	}
	cks := e.quotByCol[packRelColKey(rel, col, cid)]
	if len(cks) == 0 {
		return nil
	}
	byRel := e.quotIndex[rel]
	if len(byRel) == 0 {
		return nil
	}
	out := make([]FactKey, 0, len(cks))
	for ck := range cks {
		for fk := range byRel[ck] {
			out = append(out, fk)
		}
	}
	return out
}

// LiveTerms returns all currently active RawIDs in ascending order.
func (e *Engine) LiveTerms() []RawID {
	out := make([]RawID, 0, e.liveTermCount)
	for id, active := range e.termActive {
		if active {
			out = append(out, RawID(id))
		}
	}
	return out
}

// Stats returns a snapshot of the engine's operational metrics.
func (e *Engine) Stats() Stats {
	return e.stats
}

// Explain constructs an acyclic, well-founded equality proof tree between active equivalent terms a and b
// using strictly surviving (non-deleted, non-ghost) edges in the Rank-MSF.
func (e *Engine) Explain(a, b RawID) ([]ProofStep, bool) {
	if !e.IsActiveTerm(a) || !e.IsActiveTerm(b) {
		return nil, false
	}
	if a == b {
		return nil, true
	}
	if e.forest.find(a) != e.forest.find(b) {
		return nil, false
	}
	return e.explainRec(a, b, infRank, make(map[UnionPair]bool))
}

func (e *Engine) explainRec(a, b RawID, maxRank uint32, visiting map[UnionPair]bool) ([]ProofStep, bool) {
	if a == b {
		return nil, true
	}
	key := canonicalUnionPair(a, b)
	if visiting[key] {
		return nil, false
	}
	visiting[key] = true
	defer delete(visiting, key)

	edges, ok := e.forest.treePathEdges(a, b)
	if !ok {
		return nil, false
	}
	steps := make([]ProofStep, 0, len(edges))
	cur := a
	for _, eid := range edges {
		er := &e.forest.edges[eid]
		if !er.alive || er.suspended || !er.inTree || er.rank >= maxRank {
			return nil, false
		}
		next := er.v
		if er.v == cur {
			next = er.u
		} else if er.u != cur {
			return nil, false
		}
		step := ProofStep{
			From:      cur,
			To:        next,
			Rank:      er.rank,
			EdgeID:    eid,
			Epoch:     er.epoch,
			AxiomID:   er.axiomID,
			Rule:      er.ruleName,
			EndpointA: er.u,
			EndpointB: er.v,
		}
		switch er.kind {
		case edgeBase:
			if e.baseUnionCount[canonicalUnionPair(er.u, er.v)] <= 0 {
				return nil, false
			}
			step.Kind = "base"
			if step.Rule == "" {
				step.Rule = "base"
			}
			if step.AxiomID == "" {
				step.AxiomID = formatBaseAxiomID(er.u, er.v)
			}
		case edgeCong:
			step.Kind = "congruence"
			if step.Rule == "" {
				step.Rule = "congruence"
			}
			if step.AxiomID == "" {
				step.AxiomID = formatCongAxiomID(er.u, er.v)
			}
			tkU := e.terms[cur]
			tkV := e.terms[next]
			if tkU.Op != tkV.Op || tkU.Arity != tkV.Arity || tkU.Arity == 0 {
				return nil, false
			}
			step.Op = tkU.Op
			step.CongruenceChildren = make([]UnionPair, tkU.Arity)
			step.SubProofs = make([][]ProofStep, tkU.Arity)
			for i := uint8(0); i < tkU.Arity; i++ {
				cFrom, cTo := tkU.Children[i], tkV.Children[i]
				step.CongruenceChildren[i] = UnionPair{A: cFrom, B: cTo}
				if cFrom != cTo {
					sub, subOK := e.explainRec(cFrom, cTo, er.rank, visiting)
					if !subOK {
						return nil, false
					}
					step.SubProofs[i] = sub
				}
			}
		case edgeRule:
			step.Kind = "rule"
			if er.derivID == InvalidDeriv || int(er.derivID) >= len(e.derivs) {
				return nil, false
			}
			d := &e.derivs[er.derivID]
			if !d.alive {
				return nil, false
			}
			if d.ruleIdx >= 0 && d.ruleIdx < len(e.rules) {
				step.Rule = e.rules[d.ruleIdx].Name
			}
			if step.AxiomID == "" {
				step.AxiomID = formatRuleAxiomID(step.Rule, er.derivID)
			}
			for _, ep := range e.derivEqPairs(d) {
				if ep.A != ep.B {
					sub, subOK := e.explainRec(ep.A, ep.B, er.rank, visiting)
					if !subOK {
						return nil, false
					}
					step.SubProofs = append(step.SubProofs, sub)
				}
			}
		default:
			return nil, false
		}
		steps = append(steps, step)
		cur = next
	}
	if cur != b {
		return nil, false
	}
	return steps, true
}

func appendUniqueSmall[T comparable](dst []T, item T) []T {
	for i := range dst {
		if dst[i] == item {
			return dst
		}
	}
	return append(dst, item)
}

func resetDeltaScratchMap[K comparable](m map[K]int) map[K]int {
	if len(m) > 256 {
		return nil
	}
	if len(m) > 0 {
		clear(m)
	}
	return m
}

func (e *Engine) addNormTermRec(id RawID, stamp uint32, dst *[]RawID) {
	if id == InvalidRaw || int(id) >= len(e.terms) {
		return
	}
	if e.scratchSeen[id] == stamp {
		return
	}
	e.scratchSeen[id] = stamp
	*dst = append(*dst, id)
	tk := e.terms[id]
	for i := uint8(0); i < tk.Arity; i++ {
		e.addNormTermRec(tk.Children[i], stamp, dst)
	}
}

// normalizeSnapshot deduplicates a FileSnapshot and closes terms over all referenced subterms
// into compact pointer-free slices using the reusable Engine stamp array (zero map allocs on small files).
func (e *Engine) normalizeSnapshot(snap FileSnapshot) *normFile {
	nf := &normFile{}
	stamp := e.nextScratchStamp()
	if n := len(snap.Terms); n > 0 {
		nf.terms = make([]RawID, 0, n)
		for _, t := range snap.Terms {
			e.addNormTermRec(t, stamp, &nf.terms)
		}
	}
	if n := len(snap.Unions); n > 0 {
		nf.unions = make([]UnionPair, 0, n)
		var seen map[UnionPair]struct{}
		if n > 12 {
			seen = make(map[UnionPair]struct{}, n)
		}
		for _, u := range snap.Unions {
			if u.A == InvalidRaw || u.B == InvalidRaw || int(u.A) >= len(e.terms) || int(u.B) >= len(e.terms) {
				continue
			}
			e.addNormTermRec(u.A, stamp, &nf.terms)
			e.addNormTermRec(u.B, stamp, &nf.terms)
			if u.A != u.B {
				p := canonicalUnionPair(u.A, u.B)
				if seen != nil {
					if _, dup := seen[p]; !dup {
						seen[p] = struct{}{}
						nf.unions = append(nf.unions, p)
					}
				} else {
					nf.unions = appendUniqueSmall(nf.unions, p)
				}
			}
		}
	}
	if n := len(snap.Facts); n > 0 {
		nf.facts = make([]FactKey, 0, n)
		var seen map[FactKey]struct{}
		if n > 12 {
			seen = make(map[FactKey]struct{}, n)
		}
		for _, f := range snap.Facts {
			valid := true
			for i := uint8(0); i < f.Arity; i++ {
				if f.Args[i] == InvalidRaw || int(f.Args[i]) >= len(e.terms) {
					valid = false
					break
				}
			}
			if !valid {
				continue
			}
			for i := uint8(0); i < f.Arity; i++ {
				e.addNormTermRec(f.Args[i], stamp, &nf.terms)
			}
			if seen != nil {
				if _, dup := seen[f]; !dup {
					seen[f] = struct{}{}
					nf.facts = append(nf.facts, f)
				}
			} else {
				nf.facts = appendUniqueSmall(nf.facts, f)
			}
		}
	}
	if n := len(snap.Lattices); n > 0 {
		nf.lattices = make([]LatticeContrib, 0, n)
		var seen map[LatticeContrib]struct{}
		if n > 12 {
			seen = make(map[LatticeContrib]struct{}, n)
		}
		for _, lc := range snap.Lattices {
			if lc.Lat >= MaxLattices || lc.Bits == 0 || lc.Target == InvalidRaw || int(lc.Target) >= len(e.terms) {
				continue
			}
			e.addNormTermRec(lc.Target, stamp, &nf.terms)
			if seen != nil {
				if _, dup := seen[lc]; !dup {
					seen[lc] = struct{}{}
					nf.lattices = append(nf.lattices, lc)
				}
			} else {
				nf.lattices = appendUniqueSmall(nf.lattices, lc)
			}
		}
	}
	if n := len(snap.Attrs); n > 0 {
		nf.attrs = make([]NodeAttr, 0, n)
		var seen map[NodeAttr]struct{}
		if n > 12 {
			seen = make(map[NodeAttr]struct{}, n)
		}
		for _, a := range snap.Attrs {
			if a.Term == InvalidRaw || int(a.Term) >= len(e.terms) {
				continue
			}
			e.addNormTermRec(a.Term, stamp, &nf.terms)
			if seen != nil {
				if _, dup := seen[a]; !dup {
					seen[a] = struct{}{}
					nf.attrs = append(nf.attrs, a)
				}
			} else {
				nf.attrs = appendUniqueSmall(nf.attrs, a)
			}
		}
	}
	return nf
}

// ApplyFileEdits atomically applies an arbitrary coalesced batch of file removals and updates,
// maintaining exact quotient-isomorphism with a full from-scratch egglog fixpoint.
func (e *Engine) ApplyFileEdits(removed []FileID, updated map[FileID]FileSnapshot) {
	e.stats.TotalApplies++
	e.stats.LastAffectedNodes = 0

	if len(removed) == 0 && len(updated) == 0 {
		e.stats.NoOpApplies++
		return
	}

	// Build net base provenance deltas across the entire coalesced batch using reusable scratch maps.
	var termDelta map[RawID]int
	var unionDelta map[UnionPair]int
	var factDelta map[FactKey]int
	var latDelta map[LatticeContrib]int
	var attrDelta map[NodeAttr]int

	addNorm := func(nf *normFile, delta int) {
		if len(nf.terms) > 0 {
			if termDelta == nil {
				if e.termDeltaScratch == nil {
					e.termDeltaScratch = make(map[RawID]int, len(nf.terms))
				}
				termDelta = e.termDeltaScratch
			}
			for _, t := range nf.terms {
				termDelta[t] += delta
			}
		}
		if len(nf.unions) > 0 {
			if unionDelta == nil {
				if e.unionDeltaScratch == nil {
					e.unionDeltaScratch = make(map[UnionPair]int, len(nf.unions))
				}
				unionDelta = e.unionDeltaScratch
			}
			for _, u := range nf.unions {
				unionDelta[u] += delta
			}
		}
		if len(nf.facts) > 0 {
			if factDelta == nil {
				if e.factDeltaScratch == nil {
					e.factDeltaScratch = make(map[FactKey]int, len(nf.facts))
				}
				factDelta = e.factDeltaScratch
			}
			for _, f := range nf.facts {
				factDelta[f] += delta
			}
		}
		if len(nf.lattices) > 0 {
			if latDelta == nil {
				if e.latDeltaScratch == nil {
					e.latDeltaScratch = make(map[LatticeContrib]int, len(nf.lattices))
				}
				latDelta = e.latDeltaScratch
			}
			for _, lc := range nf.lattices {
				latDelta[lc] += delta
			}
		}
		if len(nf.attrs) > 0 {
			if attrDelta == nil {
				if e.attrDeltaScratch == nil {
					e.attrDeltaScratch = make(map[NodeAttr]int, len(nf.attrs))
				}
				attrDelta = e.attrDeltaScratch
			}
			for _, a := range nf.attrs {
				attrDelta[a] += delta
			}
		}
	}

	if len(removed) == 0 && len(updated) == 1 {
		// Fast path for single-file updates: zero touched/newNorms map allocations.
		for fid, snap := range updated {
			if oldNF := e.files[fid]; oldNF != nil {
				addNorm(oldNF, -1)
			}
			nf := e.normalizeSnapshot(snap)
			addNorm(nf, +1)
			e.files[fid] = nf
		}
	} else {
		touched := make(map[FileID]struct{}, len(removed)+len(updated))
		for _, fid := range removed {
			if _, ok := e.files[fid]; ok {
				touched[fid] = struct{}{}
			}
		}
		for fid := range updated {
			touched[fid] = struct{}{}
		}
		if len(touched) == 0 {
			e.stats.NoOpApplies++
			return
		}
		newNorms := make(map[FileID]*normFile, len(updated))
		for fid := range touched {
			if oldNF := e.files[fid]; oldNF != nil {
				addNorm(oldNF, -1)
			}
			if snap, ok := updated[fid]; ok {
				nf := e.normalizeSnapshot(snap)
				newNorms[fid] = nf
				addNorm(nf, +1)
			}
		}
		// Update per-file snapshot map.
		for fid := range touched {
			if nf, ok := newNorms[fid]; ok {
				e.files[fid] = nf
			} else {
				delete(e.files, fid)
			}
		}
	}

	// Partition net base changes into strict Step-0 Purges (old>0 -> new==0) and Phase-2B Additions (old==0 -> new>0).
	var purgedTerms, addedTerms []RawID
	var purgedUnions, addedUnions []UnionPair
	var purgedFacts, addedFacts []FactKey
	var purgedLats, addedLats []LatticeContrib
	var purgedAttrs, addedAttrs []NodeAttr

	for t, d := range termDelta {
		if d == 0 {
			continue
		}
		e.ensureTermSlots(t)
		oldC := e.baseTermCount[t]
		newC := oldC + d
		if newC <= 0 {
			e.baseTermCount[t] = 0
			if oldC > 0 {
				purgedTerms = append(purgedTerms, t)
			}
		} else {
			e.baseTermCount[t] = newC
			if oldC == 0 {
				addedTerms = append(addedTerms, t)
			}
		}
	}
	e.termDeltaScratch = resetDeltaScratchMap(e.termDeltaScratch)

	for u, d := range unionDelta {
		if d == 0 {
			continue
		}
		oldC := e.baseUnionCount[u]
		newC := oldC + d
		if newC <= 0 {
			delete(e.baseUnionCount, u)
			if oldC > 0 {
				purgedUnions = append(purgedUnions, u)
			}
		} else {
			e.baseUnionCount[u] = newC
			if oldC == 0 {
				addedUnions = append(addedUnions, u)
			}
		}
	}
	e.unionDeltaScratch = resetDeltaScratchMap(e.unionDeltaScratch)

	for f, d := range factDelta {
		if d == 0 {
			continue
		}
		oldC := e.baseFactCount[f]
		newC := oldC + d
		if newC <= 0 {
			delete(e.baseFactCount, f)
			if oldC > 0 {
				purgedFacts = append(purgedFacts, f)
			}
		} else {
			e.baseFactCount[f] = newC
			if oldC == 0 {
				addedFacts = append(addedFacts, f)
			}
		}
	}
	e.factDeltaScratch = resetDeltaScratchMap(e.factDeltaScratch)

	for lc, d := range latDelta {
		if d == 0 {
			continue
		}
		oldC := e.baseLatCount[lc]
		newC := oldC + d
		if newC <= 0 {
			delete(e.baseLatCount, lc)
			if oldC > 0 {
				purgedLats = append(purgedLats, lc)
			}
		} else {
			e.baseLatCount[lc] = newC
			if oldC == 0 {
				addedLats = append(addedLats, lc)
			}
		}
	}
	e.latDeltaScratch = resetDeltaScratchMap(e.latDeltaScratch)

	for a, d := range attrDelta {
		if d == 0 {
			continue
		}
		oldC := e.baseAttrCount[a]
		newC := oldC + d
		if newC <= 0 {
			delete(e.baseAttrCount, a)
			if oldC > 0 {
				purgedAttrs = append(purgedAttrs, a)
			}
		} else {
			e.baseAttrCount[a] = newC
			if oldC == 0 {
				addedAttrs = append(addedAttrs, a)
			}
		}
	}
	e.attrDeltaScratch = resetDeltaScratchMap(e.attrDeltaScratch)

	// Body-only no-op fast path: zero net EDB change!
	hasPurges := len(purgedTerms) > 0 || len(purgedUnions) > 0 || len(purgedFacts) > 0 || len(purgedLats) > 0 || len(purgedAttrs) > 0
	hasAdds := len(addedTerms) > 0 || len(addedUnions) > 0 || len(addedFacts) > 0 || len(addedLats) > 0 || len(addedAttrs) > 0
	if !hasPurges && !hasAdds {
		e.stats.NoOpApplies++
		return
	}

	e.epoch++
	for _, u := range purgedUnions {
		delete(e.baseUnionEpoch, u)
	}
	for _, u := range addedUnions {
		e.baseUnionEpoch[u] = e.epoch
	}

	// Pre-sort deterministic purge/add slices for reproducible tie-breaking.
	if len(purgedTerms) > 1 {
		slices.Sort(purgedTerms)
	}
	if len(addedTerms) > 1 {
		slices.Sort(addedTerms)
	}

	// STEP 0 + PHASE 1: Strict Pre-Purge Barrier & Rank-Stratified Over-Deletion.
	var suspendedEdges []EdgeID
	var pendingSplices []pendingSplice
	var pendingRehash map[RawID]struct{}
	var rescuedFactCandidates []FactKey

	if hasPurges {
		if e.pendingRehashScratch == nil {
			e.pendingRehashScratch = make(map[RawID]struct{})
		} else {
			clear(e.pendingRehashScratch)
		}
		pendingRehash = e.pendingRehashScratch

		rq := &e.rqScratch
		rq.reset()
		b0 := rq.bucket(0)

		// STRICT PRE-PURGE BARRIER:
		// All removed base attributes, base lattices, base unions, base facts, and base terms
		// are purged from base EDB structures BEFORE any Phase-1 rank survival check runs!
		for _, a := range purgedAttrs {
			e.removeActiveAttr(a)
			b0.deadAttrs = append(b0.deadAttrs, a)
		}
		for _, lc := range purgedLats {
			cid := e.forest.find(lc.Target)
			e.decBaseLatContrib(lc)
			e.syncVertexLatToForest(lc.Target, lc.Lat)
			b0.latDrops = append(b0.latDrops, latDropItem{v: lc.Target, cid: cid, lat: lc.Lat})
		}
		for _, u := range purgedUnions {
			if eid, ok := e.baseUnionEdge[u]; ok {
				delete(e.baseUnionEdge, u)
				b0.deadEdges = append(b0.deadEdges, eid)
			}
		}
		for _, fk := range purgedFacts {
			b0.deadFacts = append(b0.deadFacts, fk)
		}
		for _, t := range purgedTerms {
			b0.deadTerms = append(b0.deadTerms, t)
		}

		aborted, aff := e.runPhase1(rq, &suspendedEdges, &pendingSplices, pendingRehash, &rescuedFactCandidates)
		e.stats.LastAffectedNodes = aff
		if aborted {
			// Circuit breaker tripped! Base provenance maps already reflect the full batch (purges + adds),
			// so RebuildFromBase() cleanly materializes the exact new fixpoint.
			if len(e.pendingRehashScratch) > 256 {
				e.pendingRehashScratch = nil
			} else {
				clear(e.pendingRehashScratch)
			}
			e.stats.CircuitBreakerRebuilds++
			e.RebuildFromBase()
			return
		}
	}

	// PHASE 2A: Rescue surviving Phase-1 deferred bridge splices, rehash dirty composite terms,
	// rescue surviving suspended higher-rank edges, and track surviving rescued facts.
	if hasPurges {
		e.runPhase2A(suspendedEdges, pendingSplices, pendingRehash, rescuedFactCandidates)
		if len(e.pendingRehashScratch) > 256 {
			e.pendingRehashScratch = nil
		} else {
			clear(e.pendingRehashScratch)
		}
	}

	// PHASE 2B: Insert newly added base EDB facts (ΔE+).
	e.runPhase2B(addedTerms, addedUnions, addedFacts, addedLats, addedAttrs)

	// PHASE 3: Delta-Driven Semi-Naive Re-Saturation to exact least fixpoint.
	e.saturatePhase3()
}

// RebuildFromBase wipes all derived/connectivity state and cleanly rebuilds the exact
// least fixpoint from the surviving multi-provenance base EDB (preserving RawIDs and Rules).
func (e *Engine) RebuildFromBase() {
	e.resetDerivedState()

	// Re-sync baseLatContribs from baseLatCount cleanly, reusing per-vertex map allocations.
	for i := range e.baseLatContribs {
		for lat := 0; lat < MaxLattices; lat++ {
			if len(e.baseLatContribs[i][lat]) > 0 {
				clear(e.baseLatContribs[i][lat])
			}
		}
	}
	for lc, cnt := range e.baseLatCount {
		if cnt > 0 {
			e.ensureTermSlots(lc.Target)
			if e.baseLatContribs[lc.Target][lc.Lat] == nil {
				e.baseLatContribs[lc.Target][lc.Lat] = make(map[uint64]int)
			}
			e.baseLatContribs[lc.Target][lc.Lat][lc.Bits] = cnt
		}
	}

	addedTerms := make([]RawID, 0, len(e.baseTermCount))
	for t, cnt := range e.baseTermCount {
		if cnt > 0 {
			addedTerms = append(addedTerms, RawID(t))
		}
	}

	addedUnions := make([]UnionPair, 0, len(e.baseUnionCount))
	for u, cnt := range e.baseUnionCount {
		if cnt > 0 {
			addedUnions = append(addedUnions, u)
		}
	}
	addedFacts := make([]FactKey, 0, len(e.baseFactCount))
	for fk, cnt := range e.baseFactCount {
		if cnt > 0 {
			addedFacts = append(addedFacts, fk)
		}
	}
	addedLats := make([]LatticeContrib, 0, len(e.baseLatCount))
	for lc, cnt := range e.baseLatCount {
		if cnt > 0 {
			addedLats = append(addedLats, lc)
		}
	}
	addedAttrs := make([]NodeAttr, 0, len(e.baseAttrCount))
	for a, cnt := range e.baseAttrCount {
		if cnt > 0 {
			addedAttrs = append(addedAttrs, a)
		}
	}

	e.runPhase2B(addedTerms, addedUnions, addedFacts, addedLats, addedAttrs)
	e.saturatePhase3()
}

func (e *Engine) decBaseLatContrib(lc LatticeContrib) {
	if int(lc.Target) >= len(e.baseLatContribs) {
		return
	}
	if m := e.baseLatContribs[lc.Target][lc.Lat]; m != nil {
		delete(m, lc.Bits)
	}
}

func (e *Engine) incBaseLatContrib(lc LatticeContrib) {
	e.ensureTermSlots(lc.Target)
	if e.baseLatContribs[lc.Target][lc.Lat] == nil {
		e.baseLatContribs[lc.Target][lc.Lat] = make(map[uint64]int)
	}
	e.baseLatContribs[lc.Target][lc.Lat][lc.Bits] = e.baseLatCount[lc]
}

func (e *Engine) baseLatBits(v RawID, lat LatID) uint64 {
	if int(v) >= len(e.baseLatContribs) {
		return 0
	}
	m := e.baseLatContribs[v][lat]
	if len(m) == 0 {
		return 0
	}
	var acc uint64
	for bits, cnt := range m {
		if cnt > 0 {
			acc |= bits
		}
	}
	return acc
}

func (e *Engine) derivedLatBits(v RawID, lat LatID) uint64 {
	if int(v) >= len(e.vertexDerivedLats) {
		return 0
	}
	m := e.vertexDerivedLats[v][lat]
	if len(m) == 0 {
		return 0
	}
	var acc uint64
	for _, bits := range m {
		acc |= bits
	}
	return acc
}

func (e *Engine) syncVertexLatToForest(v RawID, lat LatID) {
	if !e.IsActiveTerm(v) {
		return
	}
	total := e.baseLatBits(v, lat) | e.derivedLatBits(v, lat)
	e.forest.setVertexLat(v, lat, total)
}

func (e *Engine) syncVertexActiveUse(v RawID) {
	if !e.IsActiveTerm(v) {
		return
	}
	active := e.buckets.hasParents(v) ||
		len(e.vertexFactUses[v]) > 0 ||
		e.termUseCount[v] > 0
	e.forest.setVertexActiveUse(v, active)
}

func (e *Engine) addActiveAttr(a NodeAttr) {
	tk := packTermAttrKey(a.Term, a.Key)
	if e.activeAttrsByTK[tk] == nil {
		e.activeAttrsByTK[tk] = make(map[uint32]struct{})
	}
	e.activeAttrsByTK[tk][a.Val] = struct{}{}

	avk := packAttrValKey(a.Key, a.Val)
	if e.activeAttrTerms[avk] == nil {
		e.activeAttrTerms[avk] = make(map[RawID]struct{})
	}
	e.activeAttrTerms[avk][a.Term] = struct{}{}
}

func (e *Engine) removeActiveAttr(a NodeAttr) {
	tk := packTermAttrKey(a.Term, a.Key)
	if m := e.activeAttrsByTK[tk]; m != nil {
		delete(m, a.Val)
		if len(m) == 0 {
			delete(e.activeAttrsByTK, tk)
		}
	}
	avk := packAttrValKey(a.Key, a.Val)
	if m := e.activeAttrTerms[avk]; m != nil {
		delete(m, a.Term)
		if len(m) == 0 {
			delete(e.activeAttrTerms, avk)
		}
	}
}

func (e *Engine) hasActiveAttr(a NodeAttr) bool {
	m := e.activeAttrsByTK[packTermAttrKey(a.Term, a.Key)]
	if m == nil {
		return false
	}
	_, ok := m[a.Val]
	return ok
}

func (e *Engine) canonicalSig(id RawID) (sigKey, bool) {
	if !e.IsActiveTerm(id) {
		return sigKey{}, false
	}
	tk := e.terms[id]
	if tk.Arity == 0 {
		return sigKey{}, false
	}
	sk := sigKey{Op: tk.Op, Arity: tk.Arity}
	for i := uint8(0); i < tk.Arity; i++ {
		c := e.forest.find(tk.Children[i])
		if c == InvalidClass {
			return sigKey{}, false
		}
		sk.Args[i] = c
	}
	return sk, true
}

func (e *Engine) canonicalizeFact(f FactKey) (canonFactKey, bool) {
	ck := canonFactKey{Rel: f.Rel, Arity: f.Arity, Tag: f.Tag}
	for i := uint8(0); i < f.Arity; i++ {
		c := e.Find(f.Args[i])
		if c == InvalidClass {
			return canonFactKey{}, false
		}
		ck.Args[i] = c
	}
	return ck, true
}

// congRank computes the exact well-founded congruence rank (Invariant #1 — kills Skolem termRank inversion!):
//
//	rank(cong(u, v)) = 1 + max(termRank(u), termRank(v), max_i bottleneckRank(c_i(u), c_i(v)))
func (e *Engine) congRank(u, v RawID) (uint32, bool) {
	if !e.IsActiveTerm(u) || !e.IsActiveTerm(v) {
		return 0, false
	}
	tkU := e.terms[u]
	tkV := e.terms[v]
	if tkU.Op != tkV.Op || tkU.Arity != tkV.Arity || tkU.Arity == 0 {
		return 0, false
	}
	ru := e.termRank[u]
	rv := e.termRank[v]
	if ru == infRank || rv == infRank {
		return 0, false
	}
	maxP := maxU32(ru, rv)
	for i := uint8(0); i < tkU.Arity; i++ {
		br, ok := e.forest.bottleneckRank(tkU.Children[i], tkV.Children[i])
		if !ok {
			return 0, false
		}
		maxP = maxU32(maxP, br)
	}
	return maxP + 1, true
}

// latBitsAtRankLe returns all bits of lat reachable from anchor using ONLY MSF edges of rank <= maxRank
// and base (rank 0) or derived (rank <= maxRank) lattice contributions.
func (e *Engine) latBitsAtRankLe(lat LatID, anchor RawID, maxRank uint32, stopMask uint64) uint64 {
	if lat >= MaxLattices || !e.IsActiveTerm(anchor) {
		return 0
	}
	var acc uint64
	e.forest.forEachReachableAtRankLe(anchor, maxRank, func(z RawID) bool {
		acc |= e.baseLatBits(z, lat)
		if m := e.vertexDerivedLats[z][lat]; len(m) > 0 {
			for did, bits := range m {
				if e.derivs[did].alive && e.derivs[did].rank <= maxRank {
					acc |= bits
				}
			}
		}
		if stopMask != 0 && (acc&stopMask) == stopMask {
			return false
		}
		return true
	})
	return acc
}

// latMaskMinRank returns the exact minimum rank r at which all bits of mask reach anchor on lat.
func (e *Engine) latMaskMinRank(lat LatID, anchor RawID, mask uint64) (uint32, bool) {
	if mask == 0 {
		return 0, true
	}
	if lat >= MaxLattices || !e.IsActiveTerm(anchor) {
		return 0, false
	}
	if (e.LatticeValue(lat, anchor) & mask) != mask {
		return 0, false
	}
	if (e.latBitsAtRankLe(lat, anchor, 0, mask) & mask) == mask {
		return 0, true
	}
	// Single MSF tree BFS from anchor computing exact per-bit minimum arrival rank (zero-alloc stamp BFS)!
	var bitMin [64]uint32
	for b := 0; b < 64; b++ {
		if (mask & (1 << uint(b))) != 0 {
			bitMin[b] = infRank
		}
	}
	type qItem struct {
		v  RawID
		br uint32
	}
	stamp := e.forest.nextStamp()
	e.forest.bfsSide[anchor] = stamp
	var qBuf [32]qItem
	queue := append(qBuf[:0], qItem{v: anchor, br: 0})
	for head := 0; head < len(queue); head++ {
		cur := queue[head]
		baseB := e.baseLatBits(cur.v, lat) & mask
		for rem := baseB; rem != 0; {
			b := trailingZeros64(rem)
			if cur.br < bitMin[b] {
				bitMin[b] = cur.br
			}
			rem &= rem - 1
		}
		if m := e.vertexDerivedLats[cur.v][lat]; len(m) > 0 {
			for did, bits := range m {
				if !e.derivs[did].alive {
					continue
				}
				eff := maxU32(cur.br, e.derivs[did].rank)
				for rem := bits & mask; rem != 0; {
					b := trailingZeros64(rem)
					if eff < bitMin[b] {
						bitMin[b] = eff
					}
					rem &= rem - 1
				}
			}
		}
		for _, ae := range e.forest.verts[cur.v].treeAdj {
			if e.forest.bfsSide[ae.to] != stamp {
				e.forest.bfsSide[ae.to] = stamp
				queue = append(queue, qItem{v: ae.to, br: maxU32(cur.br, ae.rank)})
			}
		}
	}
	var ans uint32
	for rem := mask; rem != 0; {
		b := trailingZeros64(rem)
		if bitMin[b] == infRank {
			return 0, false
		}
		if bitMin[b] > ans {
			ans = bitMin[b]
		}
		rem &= rem - 1
	}
	return ans, true
}

// latTransferMinRank finds the smallest rank r such that (transfer(latBitsAtRankLe(lat, anchor, r)) & wantBits) == wantBits.
func (e *Engine) latTransferMinRank(lat LatID, anchor RawID, transfer func(uint64) uint64, wantBits uint64) (uint32, bool) {
	if wantBits == 0 {
		return 0, true
	}
	if (transfer(e.latBitsAtRankLe(lat, anchor, 0, 0)) & wantBits) == wantBits {
		return 0, true
	}
	// Collect exact minimum arrival rank of every bit currently present in the class.
	full := e.LatticeValue(lat, anchor)
	if (transfer(full) & wantBits) != wantBits {
		return 0, false
	}
	var bitMin [64]uint32
	for b := 0; b < 64; b++ {
		bitMin[b] = infRank
	}
	type qItem struct {
		v  RawID
		br uint32
	}
	stamp := e.forest.nextStamp()
	e.forest.bfsSide[anchor] = stamp
	var qBuf [32]qItem
	queue := append(qBuf[:0], qItem{v: anchor, br: 0})
	for head := 0; head < len(queue); head++ {
		cur := queue[head]
		for rem := e.baseLatBits(cur.v, lat); rem != 0; {
			b := trailingZeros64(rem)
			if cur.br < bitMin[b] {
				bitMin[b] = cur.br
			}
			rem &= rem - 1
		}
		if m := e.vertexDerivedLats[cur.v][lat]; len(m) > 0 {
			for did, bits := range m {
				if !e.derivs[did].alive {
					continue
				}
				eff := maxU32(cur.br, e.derivs[did].rank)
				for rem := bits; rem != 0; {
					b := trailingZeros64(rem)
					if eff < bitMin[b] {
						bitMin[b] = eff
					}
					rem &= rem - 1
				}
			}
		}
		for _, ae := range e.forest.verts[cur.v].treeAdj {
			if e.forest.bfsSide[ae.to] != stamp {
				e.forest.bfsSide[ae.to] = stamp
				queue = append(queue, qItem{v: ae.to, br: maxU32(cur.br, ae.rank)})
			}
		}
	}
	var ranksBuf [64]uint32
	ranks := ranksBuf[:0]
	for rem := full; rem != 0; {
		b := trailingZeros64(rem)
		if bitMin[b] != infRank {
			ranks = appendUniqueSmall(ranks, bitMin[b])
		}
		rem &= rem - 1
	}
	slices.Sort(ranks)
	var mask uint64
	for _, r := range ranks {
		for rem := full; rem != 0; {
			b := trailingZeros64(rem)
			if bitMin[b] <= r {
				mask |= 1 << uint(b)
			}
			rem &= rem - 1
		}
		if (transfer(mask) & wantBits) == wantBits {
			return r, true
		}
	}
	return 0, false
}

func trailingZeros64(x uint64) int {
	if x == 0 {
		return 64
	}
	n := 0
	if (x & 0xFFFFFFFF) == 0 {
		n += 32
		x >>= 32
	}
	if (x & 0xFFFF) == 0 {
		n += 16
		x >>= 16
	}
	if (x & 0xFF) == 0 {
		n += 8
		x >>= 8
	}
	if (x & 0xF) == 0 {
		n += 4
		x >>= 4
	}
	if (x & 0x3) == 0 {
		n += 2
		x >>= 2
	}
	if (x & 0x1) == 0 {
		n++
	}
	return n
}

// =========================================================================
// PHASE 1: Rank-Stratified Min-Heap Over-Deletion
// =========================================================================

func (e *Engine) runPhase1(
	rq *rankQueue,
	suspendedEdges *[]EdgeID,
	pendingSplices *[]pendingSplice,
	pendingRehash map[RawID]struct{},
	rescuedFactCandidates *[]FactKey,
) (aborted bool, affected int) {
	initLive := e.liveTermCount
	cbLimit := -1
	if e.cfg.CircuitBreakerFrac > 0 && initLive >= 64 {
		cbLimit = int(e.cfg.CircuitBreakerFrac * float64(initLive))
		if cbLimit < 32 {
			cbLimit = 32
		}
	}

	var deadIsolatedTerms []RawID
	var deferredTreeEdges []EdgeID

	for {
		r, b, ok := rq.popMinRank()
		if !ok {
			break
		}
		deferredTreeEdges = deferredTreeEdges[:0]

		// Drain ALL non-tree edges, derivations, terms, facts, attrs, and lattice drops at rank r FIRST
		// before cutting any tree edge at rank r (kills Failure Mode 3!).
		for {
			progressed := false

			// 1. Dead base attributes (r == 0).
			if len(b.deadAttrs) > 0 {
				attrs := b.deadAttrs
				b.deadAttrs = nil
				progressed = true
				for _, a := range attrs {
					if ds := e.attrDerivUses[a]; len(ds) > 0 {
						for did := range ds {
							if e.derivs[did].alive {
								rq.bucket(maxU32(r, e.derivs[did].rank)).checkDerivs = append(rq.bucket(maxU32(r, e.derivs[did].rank)).checkDerivs, did)
							}
						}
					}
				}
			}

			// 2. Check queued derivations at rank r.
			if len(b.checkDerivs) > 0 {
				checks := b.checkDerivs
				b.checkDerivs = nil
				progressed = true
				for _, did := range checks {
					d := &e.derivs[did]
					if !d.alive || d.rank == 0 {
						continue
					}
					if e.derivValidAtRank(d, d.rank-1) {
						continue
					}
					if e.cfg.SingleWitnessBF && e.tryRepairSingleWitnessBF(did, d.rank-1) {
						e.stats.BFWitnessRepairs++
						continue
					}
					affected++
					e.retractDeriv(did, r, rq)
				}
			}

			// 2b. Lattice bit drops at rank r BEFORE deadTerms so killed terms never skip watcher notification!
			if len(b.latDrops) > 0 {
				drops := b.latDrops
				b.latDrops = nil
				progressed = true
				for _, ld := range drops {
					cids := [2]ClassID{ld.cid, InvalidClass}
					if e.forest.isActiveVertex(ld.v) {
						cids[1] = e.forest.find(ld.v)
					}
					for idx, cid := range cids {
						if cid == InvalidClass || (idx == 1 && cid == cids[0]) {
							continue
						}
						if ws := e.latWatchers[ld.lat][cid]; len(ws) > 0 {
							for did := range ws {
								if e.derivs[did].alive {
									dr := maxU32(r, e.derivs[did].rank)
									rq.bucket(dr).checkDerivs = append(rq.bucket(dr).checkDerivs, did)
								}
							}
						}
					}
				}
			}

			// 3. Dead / rank-increased terms at rank r.
			if len(b.deadTerms) > 0 {
				ts := b.deadTerms
				b.deadTerms = nil
				progressed = true
				for _, t := range ts {
					if !e.IsActiveTerm(t) {
						continue
					}
					newRank := e.computeMinTermRank(t)
					if newRank <= r {
						e.termRank[t] = newRank
						continue
					}
					affected++
					if newRank == infRank {
						// Term died completely!
						e.killTermInPhase1(t, r, rq, pendingSplices, pendingRehash)
						deadIsolatedTerms = append(deadIsolatedTerms, t)
					} else {
						// Term survived at a strictly higher Skolem rank -> invalidate dependents at rank <= newRank!
						e.termRank[t] = newRank
						e.invalidateTermDependents(t, r, rq)
					}
				}
			}

			// 4. Dead / rank-increased facts at rank r.
			if len(b.deadFacts) > 0 {
				fs := b.deadFacts
				b.deadFacts = nil
				progressed = true
				for _, fk := range fs {
					if _, active := e.factRank[fk]; !active {
						continue
					}
					newRank := e.computeMinFactRank(fk)
					if newRank <= r {
						e.factRank[fk] = newRank
						continue
					}
					affected++
					// Queue every derivation using fk at its derivation rank!
					if ds := e.factDerivUses[fk]; len(ds) > 0 {
						for did := range ds {
							if e.derivs[did].alive {
								dr := maxU32(r, e.derivs[did].rank)
								rq.bucket(dr).checkDerivs = append(rq.bucket(dr).checkDerivs, did)
							}
						}
					}
					if newRank == infRank {
						e.removeActiveFact(fk, true)
					} else {
						e.factRank[fk] = newRank
						*rescuedFactCandidates = append(*rescuedFactCandidates, fk)
					}
				}
			}

			// 5. Non-tree dead edges at rank r removed IMMEDIATELY; tree edges held for Step 1.2!
			if len(b.deadEdges) > 0 {
				eds := b.deadEdges
				b.deadEdges = nil
				progressed = true
				for _, eid := range eds {
					er := &e.forest.edges[eid]
					if !er.alive {
						continue
					}
					if !er.inTree {
						if er.kind == edgeCong {
							e.recordAdjacentSpliceBeforeClear(er.u, er.v, pendingSplices)
							e.buckets.clearLinkEdge(er.u, er.v, eid)
						}
						e.forest.removeNonTreeEdge(eid)
						affected++
					} else {
						deferredTreeEdges = append(deferredTreeEdges, eid)
					}
				}
			}

			if cbLimit > 0 && affected > cbLimit {
				return true, affected
			}

			if !progressed {
				// Step 1.2: Pop ONE tree edge at rank r and cut it!
				cutOne := false
				for len(deferredTreeEdges) > 0 {
					eid := deferredTreeEdges[0]
					deferredTreeEdges = deferredTreeEdges[1:]
					er := &e.forest.edges[eid]
					if !er.alive {
						continue
					}
					if !er.inTree {
						if er.kind == edgeCong {
							e.recordAdjacentSpliceBeforeClear(er.u, er.v, pendingSplices)
							e.buckets.clearLinkEdge(er.u, er.v, eid)
						}
						e.forest.removeNonTreeEdge(eid)
						affected++
						continue
					}
					if er.kind == edgeCong {
						e.recordAdjacentSpliceBeforeClear(er.u, er.v, pendingSplices)
						e.buckets.clearLinkEdge(er.u, er.v, eid)
					}
					affected++
					edgeRank := er.rank
					cutRes := e.forest.cutTreeEdge(eid, edgeRank)
					cutOne = true
					if !cutRes.repaired {
						affected += len(cutRes.smallMembers)
						if cbLimit > 0 && affected > cbLimit {
							return true, affected
						}
						e.handleSplitInPhase1(cutRes, r, edgeRank, rq, suspendedEdges, pendingSplices, pendingRehash)
					}
					break
				}
				if !cutOne {
					break
				}
			}
		}
		delete(rq.buckets, r)
		rq.recycleBucket(b)
	}

	// Clean up isolated dead vertices once all incident edges have been removed.
	for _, t := range deadIsolatedTerms {
		if !e.IsActiveTerm(t) && e.forest.isActiveVertex(t) {
			e.forest.removeIsolatedVertex(t)
		}
	}

	return false, affected
}

func (e *Engine) computeMinTermRank(t RawID) uint32 {
	if e.baseTermCount[t] > 0 {
		return 0
	}
	best := infRank
	for did := range e.termSkolems[t] {
		if e.derivs[did].alive && e.derivs[did].rank < best {
			best = e.derivs[did].rank
		}
	}
	return best
}

func (e *Engine) computeMinFactRank(fk FactKey) uint32 {
	if e.baseFactCount[fk] > 0 {
		return 0
	}
	best := infRank
	for did := range e.factSupports[fk] {
		if e.derivs[did].alive && e.derivs[did].rank < best {
			best = e.derivs[did].rank
		}
	}
	return best
}

// derivValidAtRank checks if derivation d is still strictly justified at rank <= maxPremRank.
func (e *Engine) derivValidAtRank(d *derivRec, maxPremRank uint32) bool {
	for _, t := range e.derivTerms(d) {
		if !e.IsActiveTerm(t) || e.termRank[t] > maxPremRank {
			return false
		}
	}
	for _, fk := range e.derivFacts(d) {
		fr, ok := e.factRank[fk]
		if !ok || fr > maxPremRank {
			return false
		}
	}
	for _, a := range e.derivAttrs(d) {
		if !e.hasActiveAttr(a) {
			return false
		}
	}
	for _, ep := range e.derivEqPairs(d) {
		br, ok := e.forest.bottleneckRank(ep.A, ep.B)
		if !ok || br > maxPremRank {
			return false
		}
	}
	for _, gw := range e.derivLatGuards(d) {
		if !e.IsActiveTerm(gw.anchor) {
			return false
		}
		if gw.isTransfer {
			act := e.rules[d.ruleIdx].Actions[gw.actionIdx]
			bits := e.latBitsAtRankLe(gw.lat, gw.anchor, maxPremRank, 0)
			if (act.LatTransfer(bits) & d.headBits) != d.headBits {
				return false
			}
		} else {
			bits := e.latBitsAtRankLe(gw.lat, gw.anchor, maxPremRank, gw.mask)
			if (bits & gw.mask) != gw.mask {
				return false
			}
		}
	}
	return true
}

// tryRepairSingleWitnessBF attempts in-place rank-bounded witness replacement when a single fact
// witness in d failed while another surviving concrete fact in the same canonical bucket has rank <= maxPremRank.
// Any concrete arg delta between cand and oldFK MUST be recorded in d.eqPairs and indexed in termDerivUses
// so subsequent splits invalidate d cleanly.
func (e *Engine) tryRepairSingleWitnessBF(did DerivID, maxPremRank uint32) bool {
	d := &e.derivs[did]
	if d.factLen != 1 || d.eqLen > 0 {
		return false
	}
	oldFK := e.derivFactPool[d.factOff]
	ck, ok := e.canonicalizeFact(oldFK)
	if !ok {
		return false
	}
	bucket := e.quotIndex[oldFK.Rel][ck]
	if len(bucket) == 0 {
		return false
	}
	var addedEqBuf [MaxTermArity]UnionPair
	for cand := range bucket {
		if cand == oldFK {
			continue
		}
		fr, active := e.factRank[cand]
		if !active || fr > maxPremRank {
			continue
		}
		// Ensure every arg of cand connects to oldFK's corresponding arg at rank <= maxPremRank,
		// and collect the exact concrete eqPairs bridging cand to d's anchored head/terms!
		okJoin := true
		addedEq := addedEqBuf[:0]
		for i := uint8(0); i < cand.Arity; i++ {
			if cand.Args[i] != oldFK.Args[i] {
				br, conn := e.forest.bottleneckRank(cand.Args[i], oldFK.Args[i])
				if !conn || br > maxPremRank {
					okJoin = false
					break
				}
				addedEq = append(addedEq, canonicalUnionPair(cand.Args[i], oldFK.Args[i]))
			}
		}
		if !okJoin {
			continue
		}
		savedFactOff, savedFactLen := d.factOff, d.factLen
		savedEqOff, savedEqLen := d.eqOff, d.eqLen
		savedFactPoolLen := len(e.derivFactPool)
		savedEqPoolLen := len(e.derivEqPool)

		d.factOff = uint32(savedFactPoolLen)
		d.factLen = 1
		e.derivFactPool = append(e.derivFactPool, cand)
		d.eqOff = uint32(savedEqPoolLen)
		d.eqLen = uint32(len(addedEq))
		e.derivEqPool = append(e.derivEqPool, addedEq...)

		valid := e.derivValidAtRank(d, maxPremRank)

		d.factOff, d.factLen = savedFactOff, savedFactLen
		d.eqOff, d.eqLen = savedEqOff, savedEqLen
		e.derivFactPool = e.derivFactPool[:savedFactPoolLen]
		e.derivEqPool = e.derivEqPool[:savedEqPoolLen]

		if valid {
			candSlice := [1]FactKey{cand}
			e.updateDerivWitness(did, d.rank, e.derivTerms(d), candSlice[:], addedEq, e.derivAttrs(d), e.derivLatGuards(d))
			return true
		}
	}
	return false
}

func (e *Engine) recordAdjacentSpliceBeforeClear(u, v RawID, pendingSplices *[]pendingSplice) {
	if int(u) >= len(e.buckets.nodes) || int(v) >= len(e.buckets.nodes) {
		return
	}
	nu := &e.buckets.nodes[u]
	nv := &e.buckets.nodes[v]
	if !nu.inBucket || !nv.inBucket || nu.sig != nv.sig {
		return
	}
	if nu.next == v && nv.prev == u {
		*pendingSplices = append(*pendingSplices, pendingSplice{sig: nu.sig, u: u, v: v})
	} else if nv.next == u && nu.prev == v {
		*pendingSplices = append(*pendingSplices, pendingSplice{sig: nv.sig, u: v, v: u})
	}
}

func (e *Engine) retractDeriv(did DerivID, curRank uint32, rq *rankQueue) {
	d := &e.derivs[did]
	if !d.alive {
		return
	}
	d.alive = false
	e.deleteDerivDedup(did)
	e.unindexDeriv(did)

	// Seed surviving premises into Phase-3 deltas so any derivation retracted solely because
	// a premise shifted to a higher surviving rank (>= curRank) re-derives cleanly even with 0 splits!
	for _, gw := range e.derivLatGuards(d) {
		if cid := e.Find(gw.anchor); cid != InvalidClass {
			e.deltaClasses[cid] = struct{}{}
		}
	}
	for _, fk := range e.derivFacts(d) {
		if _, active := e.factRank[fk]; active {
			e.deltaFacts[fk] = struct{}{}
		}
	}
	for _, t := range e.derivTerms(d) {
		if e.IsActiveTerm(t) {
			e.deltaTerms[t] = struct{}{}
		}
	}

	switch d.headKind {
	case ActionUnion:
		if d.hasHeadEdge0 && d.headEdge0 != InvalidEdge && e.forest.edges[d.headEdge0].alive {
			er := &e.forest.edges[d.headEdge0]
			targetR := maxU32(curRank, er.rank)
			rq.bucket(targetR).deadEdges = append(rq.bucket(targetR).deadEdges, d.headEdge0)
		}
		if extras := e.derivExtraEdges[did]; len(extras) > 0 {
			for _, eid := range extras {
				if eid != InvalidEdge && e.forest.edges[eid].alive {
					er := &e.forest.edges[eid]
					targetR := maxU32(curRank, er.rank)
					rq.bucket(targetR).deadEdges = append(rq.bucket(targetR).deadEdges, eid)
				}
			}
			delete(e.derivExtraEdges, did)
		}
	case ActionFact:
		if sup := e.factSupports[d.headFact]; sup != nil {
			delete(sup, did)
			if len(sup) == 0 {
				delete(e.factSupports, d.headFact)
				e.freeDerivSet(sup)
			}
		}
		rq.bucket(curRank).deadFacts = append(rq.bucket(curRank).deadFacts, d.headFact)
	case ActionLat:
		cid := e.forest.find(d.headTarget)
		if m := e.vertexDerivedLats[d.headTarget][d.headLat]; m != nil {
			delete(m, did)
		}
		e.syncVertexLatToForest(d.headTarget, d.headLat)
		if cid != InvalidClass {
			e.deltaClasses[cid] = struct{}{}
		}
		rq.bucket(curRank).latDrops = append(rq.bucket(curRank).latDrops, latDropItem{v: d.headTarget, cid: cid, lat: d.headLat})
	case ActionSkolem:
		if sup := e.termSkolems[d.headTerm]; sup != nil {
			delete(sup, did)
		}
		rq.bucket(curRank).deadTerms = append(rq.bucket(curRank).deadTerms, d.headTerm)
	}
}

func (e *Engine) invalidateTermDependents(t RawID, r uint32, rq *rankQueue) {
	// Queue derivations indexed on t.
	for idx := e.termUseHead[t]; idx != 0; idx = e.termUsePool[idx].next {
		did := e.termUsePool[idx].deriv
		if e.derivs[did].alive {
			dr := maxU32(r, e.derivs[did].rank)
			rq.bucket(dr).checkDerivs = append(rq.bucket(dr).checkDerivs, did)
		}
	}
	// Check ALL live congruence edges incident to t (both DLL and retained tree congruence edges)!
	if e.forest.isActiveVertex(t) {
		vd := &e.forest.verts[t]
		for _, ae := range vd.treeAdj {
			er := &e.forest.edges[ae.eid]
			if er.alive && er.kind == edgeCong {
				if cr, ok := e.congRank(er.u, er.v); !ok || cr > er.rank {
					dr := maxU32(r, er.rank)
					rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ae.eid)
				}
			}
		}
		for _, ae := range vd.nonTreeAdj {
			er := &e.forest.edges[ae.eid]
			if er.alive && er.kind == edgeCong {
				if cr, ok := e.congRank(er.u, er.v); !ok || cr > er.rank {
					dr := maxU32(r, er.rank)
					rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ae.eid)
				}
			}
		}
	}
}

func (e *Engine) killTermInPhase1(
	t RawID,
	r uint32,
	rq *rankQueue,
	pendingSplices *[]pendingSplice,
	pendingRehash map[RawID]struct{},
) {
	tk := e.terms[t]
	delete(pendingRehash, t)

	// CE-8: Over-delete all rule derivations referencing t (or children of t via termUseHead).
	for idx := e.termUseHead[t]; idx != 0; idx = e.termUsePool[idx].next {
		did := e.termUsePool[idx].deriv
		if e.derivs[did].alive {
			dr := maxU32(r, e.derivs[did].rank)
			rq.bucket(dr).checkDerivs = append(rq.bucket(dr).checkDerivs, did)
		}
	}
	// Remove from op/class term indices.
	if m := e.activeTermByOp[tk.Op]; m != nil {
		delete(m, t)
	}
	e.wcoj.invalidateOp(tk.Op)
	if oldC := e.termOpClass[t]; oldC != InvalidClass {
		k := packOpClassKey(tk.Op, oldC)
		if m := e.termsByOpClass[k]; m != nil {
			delete(m, t)
			if len(m) == 0 {
				delete(e.termsByOpClass, k)
				e.freeRawSet(m)
			}
		}
		e.termOpClass[t] = InvalidClass
	}

	// Unlink from sigBucket (defer bridge splice to Phase 2A unless unconditionally <= r, killing CE-12!).
	if ur, wasIn := e.buckets.unlink(t); wasIn {
		if ur.prevEdge != InvalidEdge && e.forest.edges[ur.prevEdge].alive {
			dr := maxU32(r, e.forest.edges[ur.prevEdge].rank)
			rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ur.prevEdge)
		}
		if ur.nextEdge != InvalidEdge && e.forest.edges[ur.nextEdge].alive {
			dr := maxU32(r, e.forest.edges[ur.nextEdge].rank)
			rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ur.nextEdge)
		}
		if ur.prev != InvalidRaw && ur.next != InvalidRaw {
			*pendingSplices = append(*pendingSplices, pendingSplice{sig: ur.oldSig, u: ur.prev, v: ur.next})
		}
	}

	// Unlink any still-active parent terms of t from sigBuckets before removing t.
	if int(t) < len(e.buckets.parentTerms) && len(e.buckets.parentTerms[t]) > 0 {
		parentsCopy := append([]RawID(nil), e.buckets.parentTerms[t]...)
		for _, p := range parentsCopy {
			if !e.IsActiveTerm(p) {
				continue
			}
			if ur, wasIn := e.buckets.unlink(p); wasIn {
				if ur.prevEdge != InvalidEdge && e.forest.edges[ur.prevEdge].alive {
					dr := maxU32(r, e.forest.edges[ur.prevEdge].rank)
					rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ur.prevEdge)
				}
				if ur.nextEdge != InvalidEdge && e.forest.edges[ur.nextEdge].alive {
					dr := maxU32(r, e.forest.edges[ur.nextEdge].rank)
					rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ur.nextEdge)
				}
				if ur.prev != InvalidRaw && ur.next != InvalidRaw {
					*pendingSplices = append(*pendingSplices, pendingSplice{sig: ur.oldSig, u: ur.prev, v: ur.next})
				}
			}
		}
	}

	// Unregister from children's parentTerms.
	if tk.Arity > 0 {
		e.buckets.unregisterParents(t, tk)
		for i := uint8(0); i < tk.Arity; i++ {
			e.syncVertexActiveUse(tk.Children[i])
		}
	}

	// Queue any remaining active facts using t!
	if fs := e.vertexFactUses[t]; len(fs) > 0 {
		for fk := range fs {
			fr := e.factRank[fk]
			rq.bucket(maxU32(r, fr)).deadFacts = append(rq.bucket(maxU32(r, fr)).deadFacts, fk)
		}
	}

	// Queue all remaining live edges incident to t!
	if e.forest.isActiveVertex(t) {
		vd := &e.forest.verts[t]
		for _, ae := range vd.nonTreeAdj {
			if e.forest.edges[ae.eid].alive {
				dr := maxU32(r, ae.rank)
				rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ae.eid)
			}
		}
		for _, ae := range vd.treeAdj {
			if e.forest.edges[ae.eid].alive {
				dr := maxU32(r, ae.rank)
				rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ae.eid)
			}
		}
		// Zero out vertex lattices and queue latDrop for the remaining class.
		cid := e.forest.find(t)
		for lat := LatID(0); lat < MaxLattices; lat++ {
			if vd.valLat[lat] != 0 {
				e.forest.setVertexLat(t, lat, 0)
				if cid != InvalidClass {
					if ws := e.latWatchers[lat][cid]; len(ws) > 0 {
						for did := range ws {
							if e.derivs[did].alive {
								dr := maxU32(r, e.derivs[did].rank)
								rq.bucket(dr).checkDerivs = append(rq.bucket(dr).checkDerivs, did)
							}
						}
					}
				}
			}
		}
	}

	// Mark term inactive!
	e.termActive[t] = false
	e.termRank[t] = infRank
	e.liveTermCount--
	for lat := LatID(0); lat < MaxLattices; lat++ {
		if m := e.vertexDerivedLats[t][lat]; len(m) > 0 {
			clear(m)
		}
	}
}

func (e *Engine) handleSplitInPhase1(
	cutRes cutResult,
	r uint32,
	edgeRank uint32,
	rq *rankQueue,
	suspendedEdges *[]EdgeID,
	pendingSplices *[]pendingSplice,
	pendingRehash map[RawID]struct{},
) {
	cLarge := cutRes.largeClass
	cSmall := cutRes.smallClass

	// Record suspended higher-rank crossing edges for Phase 2A rescue!
	*suspendedEdges = append(*suspendedEdges, cutRes.suspendedCrossing...)

	// 1. Snapshot-compared lattice checks & latWatcher migration (CE-10, CE-4c & Step-386!).
	postLargeLat := e.forest.classLattices(cLarge)
	postSmallLat := e.forest.classLattices(cSmall)

	for lat := LatID(0); lat < MaxLattices; lat++ {
		if ws := e.latWatchers[lat][cLarge]; len(ws) > 0 {
			var toMove []DerivID
			for did := range ws {
				if !e.derivs[did].alive {
					delete(ws, did)
					continue
				}
				d := &e.derivs[did]
				inSmall := false
				inLarge := false
				for _, gw := range e.derivLatGuards(d) {
					if gw.lat != lat {
						continue
					}
					fc := e.forest.find(gw.anchor)
					if fc == cSmall {
						inSmall = true
					} else if fc == cLarge {
						inLarge = true
					}
				}
				if inSmall && !inLarge {
					toMove = append(toMove, did)
				} else if inSmall && inLarge {
					if e.latWatchers[lat][cSmall] == nil {
						e.latWatchers[lat][cSmall] = e.allocDerivSet()
					}
					e.latWatchers[lat][cSmall][did] = struct{}{}
				}
			}
			for _, did := range toMove {
				delete(ws, did)
				if e.latWatchers[lat][cSmall] == nil {
					e.latWatchers[lat][cSmall] = e.allocDerivSet()
				}
				e.latWatchers[lat][cSmall][did] = struct{}{}
			}
			if len(ws) == 0 {
				delete(e.latWatchers[lat], cLarge)
				e.freeDerivSet(ws)
			}
		}

		// Queue watchers on cLarge whenever lattice shrank OR cSmall carried away ANY bit for lat
		// (a higher-rank derived edge or derived lattice bit on cLarge could shadow the departed bit!).
		if (postLargeLat[lat] != cutRes.preSplitLat[lat]) || (postSmallLat[lat] != 0) {
			for did := range e.latWatchers[lat][cLarge] {
				if e.derivs[did].alive && e.derivs[did].rank > edgeRank {
					dr := maxU32(r, e.derivs[did].rank)
					rq.bucket(dr).checkDerivs = append(rq.bucket(dr).checkDerivs, did)
				}
			}
		}
		if (postSmallLat[lat] != cutRes.preSplitLat[lat]) || (postLargeLat[lat] != 0) {
			for did := range e.latWatchers[lat][cSmall] {
				if e.derivs[did].alive && e.derivs[did].rank > edgeRank {
					dr := maxU32(r, e.derivs[did].rank)
					rq.bucket(dr).checkDerivs = append(rq.bucket(dr).checkDerivs, did)
				}
			}
		}
	}

	// Both cLarge and cSmall enter Phase-3 deltaClasses (fixes split lattice-only rule re-anchoring!).
	e.deltaClasses[cLarge] = struct{}{}
	e.deltaClasses[cSmall] = struct{}{}

	// 2. Update termsByOpClass for smallMembers and collect dirty parent terms + concrete derivations + facts.
	pStamp := e.nextScratchStamp()
	dirtyParents := e.dirtyParentsBuf[:0]
	var dirtyFacts map[FactKey]struct{}

	for _, v := range cutRes.smallMembers {
		if !e.IsActiveTerm(v) {
			continue
		}
		e.moveTermOpClass(v, cSmall)
		e.deltaTerms[v] = struct{}{}

		if int(v) < len(e.buckets.parentTerms) {
			for _, p := range e.buckets.parentTerms[v] {
				if e.IsActiveTerm(p) && e.scratchSeen[p] != pStamp {
					e.scratchSeen[p] = pStamp
					dirtyParents = append(dirtyParents, p)
				}
			}
		}
		for idx := e.termUseHead[v]; idx != 0; idx = e.termUsePool[idx].next {
			did := e.termUsePool[idx].deriv
			if e.derivs[did].alive && e.derivs[did].rank > edgeRank {
				dr := maxU32(r, e.derivs[did].rank)
				rq.bucket(dr).checkDerivs = append(rq.bucket(dr).checkDerivs, did)
			}
		}
		if fs := e.vertexFactUses[v]; len(fs) > 0 {
			if dirtyFacts == nil {
				if e.dirtyFactsScratch == nil {
					e.dirtyFactsScratch = make(map[FactKey]struct{}, len(fs))
				}
				dirtyFacts = e.dirtyFactsScratch
			}
			for fk := range fs {
				dirtyFacts[fk] = struct{}{}
			}
		}
	}
	e.dirtyParentsBuf = dirtyParents[:0]

	// 3. Two-Pass Congruence Bucket Update (Invariant #4 / CE-12!) + scan any retained congruence edges!
	for _, p := range dirtyParents {
		if ur, wasIn := e.buckets.unlink(p); wasIn {
			if ur.prevEdge != InvalidEdge && e.forest.edges[ur.prevEdge].alive {
				dr := maxU32(r, e.forest.edges[ur.prevEdge].rank)
				rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ur.prevEdge)
			}
			if ur.nextEdge != InvalidEdge && e.forest.edges[ur.nextEdge].alive {
				dr := maxU32(r, e.forest.edges[ur.nextEdge].rank)
				rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ur.nextEdge)
			}
			if ur.prev != InvalidRaw && ur.next != InvalidRaw {
				// Strictly monotonic Phase-1 shrink: always defer DLL bridge splices to Phase 2A
				// so Phase 1 never performs silent merges or resurrects ghost cycles (kills CE-12!).
				*pendingSplices = append(*pendingSplices, pendingSplice{sig: ur.oldSig, u: ur.prev, v: ur.next})
			}
		}
		// Also invalidate any retained (non-DLL) congruence edges incident to p whose children split!
		if e.forest.isActiveVertex(p) {
			vd := &e.forest.verts[p]
			for _, ae := range vd.treeAdj {
				er := &e.forest.edges[ae.eid]
				if er.alive && er.kind == edgeCong {
					if cr, ok := e.congRank(er.u, er.v); !ok || cr > er.rank {
						dr := maxU32(r, er.rank)
						rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ae.eid)
					}
				}
			}
			for _, ae := range vd.nonTreeAdj {
				er := &e.forest.edges[ae.eid]
				if er.alive && er.kind == edgeCong {
					if cr, ok := e.congRank(er.u, er.v); !ok || cr > er.rank {
						dr := maxU32(r, er.rank)
						rq.bucket(dr).deadEdges = append(rq.bucket(dr).deadEdges, ae.eid)
					}
				}
			}
		}
		pendingRehash[p] = struct{}{}
		e.deltaTerms[p] = struct{}{}
	}

	// 4. Re-key dirty facts in quotIndex (CE-13: seed surviving cLarge bucket witness AND fresh cSmall fact!).
	if len(dirtyFacts) > 0 {
		for fk := range dirtyFacts {
			oldCK := e.factCanonKey[fk]
			newCK, ok := e.canonicalizeFact(fk)
			if !ok || newCK == oldCK {
				continue
			}
			e.moveFactCanonKey(fk, oldCK, newCK)
			e.deltaFacts[fk] = struct{}{}
			// CE-13: If oldCK still holds a surviving concrete fact in cLarge, seed one witness into Phase 3!
			if rem := e.quotIndex[fk.Rel][oldCK]; len(rem) > 0 {
				for survivingFK := range rem {
					e.deltaFacts[survivingFK] = struct{}{}
					break
				}
			}
		}
		if len(dirtyFacts) > 256 {
			e.dirtyFactsScratch = nil
		} else {
			clear(dirtyFacts)
		}
	}
}

// =========================================================================
// PHASE 2A (Rescue & Re-Hashcons) & PHASE 2B (Insert ΔE+)
// =========================================================================

func (e *Engine) runPhase2A(
	suspendedEdges []EdgeID,
	pendingSplices []pendingSplice,
	pendingRehash map[RawID]struct{},
	rescuedFactCandidates []FactKey,
) {
	// 1. Apply deferred DLL bridge splices whose endpoints are still adjacent and unlinked in the same bucket!
	for _, ps := range pendingSplices {
		if _, ok := e.buckets.areAdjacentUnlinked(ps.u, ps.v); !ok {
			continue
		}
		if cr, ok := e.congRank(ps.u, ps.v); ok {
			eid := e.allocCongEdge(ps.u, ps.v, cr)
			e.buckets.setLinkEdge(ps.u, ps.v, eid)
			e.pendingUnions = append(e.pendingUnions, eid)
			e.stats.Phase2BridgeSplices++
		}
	}

	// 2. Re-hashcons dirty composite terms from Phase 1 into their current sigBuckets.
	if len(pendingRehash) > 0 {
		rehashList := e.dirtyParentsBuf[:0]
		for t := range pendingRehash {
			if e.IsActiveTerm(t) && !e.buckets.nodes[t].inBucket {
				rehashList = append(rehashList, t)
			}
		}
		if len(rehashList) > 1 {
			slices.Sort(rehashList)
		}
		for _, t := range rehashList {
			sig, ok := e.canonicalSig(t)
			if !ok {
				continue
			}
			prevTail := e.buckets.insert(t, sig)
			if prevTail != InvalidRaw {
				if cr, ok := e.congRank(prevTail, t); ok {
					eid := e.allocCongEdge(prevTail, t, cr)
					e.buckets.setLinkEdge(prevTail, t, eid)
					e.pendingUnions = append(e.pendingUnions, eid)
				}
			}
			e.deltaTerms[t] = struct{}{}
		}
		e.dirtyParentsBuf = rehashList[:0]
	}

	// 3. Rescue suspended higher-rank edges whose derivation survived Phase 1!
	for _, eid := range suspendedEdges {
		er := &e.forest.edges[eid]
		if !er.alive || !er.suspended {
			continue
		}
		valid := false
		var newRank uint32
		switch er.kind {
		case edgeBase:
			valid = e.IsActiveTerm(er.u) && e.IsActiveTerm(er.v)
			newRank = 0
		case edgeCong:
			cr, ok := e.congRank(er.u, er.v)
			if ok {
				valid = true
				newRank = cr
			}
		case edgeRule:
			if er.derivID != InvalidDeriv && e.derivs[er.derivID].alive && e.IsActiveTerm(er.u) && e.IsActiveTerm(er.v) {
				if pr, ok := e.computeDerivPremiseRank(&e.derivs[er.derivID]); ok {
					valid = true
					newRank = pr + 1
					e.derivs[er.derivID].rank = newRank
				}
			}
		}
		if valid {
			er.rank = newRank
			er.suspended = false
			e.pendingUnions = append(e.pendingUnions, eid)
			e.stats.Phase2EdgeRescues++
		} else {
			er.alive = false
			er.suspended = false
			if er.kind == edgeCong {
				e.buckets.clearLinkEdge(er.u, er.v, eid)
			}
		}
	}

	// 4. Count and seed facts that survived Phase 1 at a higher independent rank!
	for _, fk := range rescuedFactCandidates {
		if _, active := e.factRank[fk]; active {
			e.stats.Phase2FactRescues++
			e.deltaFacts[fk] = struct{}{}
		}
	}
}

func (e *Engine) runPhase2B(
	addedTerms []RawID,
	addedUnions []UnionPair,
	addedFacts []FactKey,
	addedLats []LatticeContrib,
	addedAttrs []NodeAttr,
) {
	// 1. Activate newly added base terms (at rank 0) in structural depth order (children before parents!).
	if len(addedTerms) > 1 {
		slices.SortFunc(addedTerms, func(a, b RawID) int {
			da, db := e.termDepth[a], e.termDepth[b]
			if da < db {
				return -1
			}
			if da > db {
				return 1
			}
			if a < b {
				return -1
			}
			if a > b {
				return 1
			}
			return 0
		})
	}
	for _, t := range addedTerms {
		e.activateTerm(t, 0)
	}

	// 2. Insert base attributes.
	for _, a := range addedAttrs {
		e.addActiveAttr(a)
		e.deltaAttrs[a] = struct{}{}
		e.deltaTerms[a.Term] = struct{}{}
	}

	// 3. Insert base lattice contributions (rank 0).
	for _, lc := range addedLats {
		e.incBaseLatContrib(lc)
		e.syncVertexLatToForest(lc.Target, lc.Lat)
		if c := e.Find(lc.Target); c != InvalidClass {
			e.deltaClasses[c] = struct{}{}
		}
	}

	// 4. Insert base union edges (rank 0).
	for _, u := range addedUnions {
		if !e.IsActiveTerm(u.A) || !e.IsActiveTerm(u.B) || u.A == u.B {
			continue
		}
		if _, exists := e.baseUnionEdge[u]; exists {
			continue
		}
		eid := e.allocBaseEdge(u.A, u.B)
		e.baseUnionEdge[u] = eid
		e.pendingUnions = append(e.pendingUnions, eid)
	}

	// 5. Insert base facts (rank 0).
	for _, fk := range addedFacts {
		e.activateFact(fk, 0)
	}
}

func (e *Engine) activateTerm(t RawID, rank uint32) {
	e.ensureTermSlots(t)
	if e.termActive[t] {
		if rank < e.termRank[t] {
			e.termRank[t] = rank
		}
		return
	}
	tk := e.terms[t]
	cid := e.forest.ensureVertex(t)
	e.termActive[t] = true
	e.termRank[t] = rank
	e.liveTermCount++

	if e.activeTermByOp[tk.Op] == nil {
		e.activeTermByOp[tk.Op] = make(map[RawID]struct{})
	}
	e.activeTermByOp[tk.Op][t] = struct{}{}
	e.setTermOpClass(t, cid)

	// Sync any base lattice values already present on t.
	for lat := LatID(0); lat < MaxLattices; lat++ {
		if bits := e.baseLatBits(t, lat); bits != 0 {
			e.forest.setVertexLat(t, lat, bits)
			e.deltaClasses[cid] = struct{}{}
		}
	}

	if tk.Arity > 0 {
		e.buckets.registerParents(t, tk)
		for i := uint8(0); i < tk.Arity; i++ {
			e.syncVertexActiveUse(tk.Children[i])
		}
		if sig, ok := e.canonicalSig(t); ok {
			prevTail := e.buckets.insert(t, sig)
			if prevTail != InvalidRaw {
				if cr, ok := e.congRank(prevTail, t); ok {
					eid := e.allocCongEdge(prevTail, t, cr)
					e.buckets.setLinkEdge(prevTail, t, eid)
					e.pendingUnions = append(e.pendingUnions, eid)
				}
			}
		}
	}
	e.deltaTerms[t] = struct{}{}
}

func (e *Engine) setTermOpClass(t RawID, cid ClassID) {
	op := e.terms[t].Op
	e.termOpClass[t] = cid
	k := packOpClassKey(op, cid)
	if e.termsByOpClass[k] == nil {
		e.termsByOpClass[k] = e.allocRawSet()
	}
	e.termsByOpClass[k][t] = struct{}{}
	e.wcojOnAddTerm(t)
}

func (e *Engine) moveTermOpClass(t RawID, newC ClassID) {
	op := e.terms[t].Op
	if oldC := e.termOpClass[t]; oldC != InvalidClass {
		if oldC == newC {
			return
		}
		okKey := packOpClassKey(op, oldC)
		if m := e.termsByOpClass[okKey]; m != nil {
			delete(m, t)
			if len(m) == 0 {
				delete(e.termsByOpClass, okKey)
				e.freeRawSet(m)
			}
		}
	}
	e.setTermOpClass(t, newC)
}

func (e *Engine) activateFact(fk FactKey, rank uint32) bool {
	if oldR, exists := e.factRank[fk]; exists {
		if rank < oldR {
			e.factRank[fk] = rank
		}
		return false
	}
	ck, ok := e.canonicalizeFact(fk)
	if !ok {
		return false
	}
	e.factRank[fk] = rank
	e.factCanonKey[fk] = ck
	e.insertFactQuotIndex(fk, ck)
	for i := uint8(0); i < fk.Arity; i++ {
		v := fk.Args[i]
		if e.vertexFactUses[v] == nil {
			e.vertexFactUses[v] = make(map[FactKey]struct{})
		}
		e.vertexFactUses[v][fk] = struct{}{}
		e.syncVertexActiveUse(v)
	}
	e.deltaFacts[fk] = struct{}{}
	return true
}

func (e *Engine) removeActiveFact(fk FactKey, seedSurvivor bool) {
	ck, exists := e.factCanonKey[fk]
	if !exists {
		return
	}
	delete(e.factRank, fk)
	delete(e.factCanonKey, fk)
	e.removeFactQuotIndex(fk, ck)
	for i := uint8(0); i < fk.Arity; i++ {
		v := fk.Args[i]
		if m := e.vertexFactUses[v]; m != nil {
			delete(m, fk)
		}
		e.syncVertexActiveUse(v)
	}
	if seedSurvivor {
		if rem := e.quotIndex[fk.Rel][ck]; len(rem) > 0 {
			for survivingFK := range rem {
				e.deltaFacts[survivingFK] = struct{}{}
				break
			}
		}
	}
}

func (e *Engine) insertFactQuotIndex(fk FactKey, ck canonFactKey) {
	byRel := e.quotIndex[fk.Rel]
	if byRel == nil {
		byRel = make(map[canonFactKey]map[FactKey]struct{})
		e.quotIndex[fk.Rel] = byRel
	}
	bucket := byRel[ck]
	if bucket == nil {
		bucket = e.allocFactBucket()
		byRel[ck] = bucket
		for col := uint8(0); col < ck.Arity; col++ {
			rck := packRelColKey(ck.Rel, col, ck.Args[col])
			if e.quotByCol[rck] == nil {
				e.quotByCol[rck] = e.allocCanonSet()
			}
			e.quotByCol[rck][ck] = struct{}{}
		}
		e.wcoj.bumpRel(ck.Rel)
	}
	bucket[fk] = struct{}{}
}

func (e *Engine) removeFactQuotIndex(fk FactKey, ck canonFactKey) {
	byRel := e.quotIndex[fk.Rel]
	if byRel == nil {
		return
	}
	bucket := byRel[ck]
	if bucket == nil {
		return
	}
	delete(bucket, fk)
	if len(bucket) == 0 {
		delete(byRel, ck)
		e.freeFactBucket(bucket)
		for col := uint8(0); col < ck.Arity; col++ {
			rck := packRelColKey(ck.Rel, col, ck.Args[col])
			if m := e.quotByCol[rck]; m != nil {
				delete(m, ck)
				if len(m) == 0 {
					delete(e.quotByCol, rck)
					e.freeCanonSet(m)
				}
			}
		}
		e.wcoj.bumpRel(ck.Rel)
	}
}

func (e *Engine) moveFactCanonKey(fk FactKey, oldCK, newCK canonFactKey) {
	e.removeFactQuotIndex(fk, oldCK)
	e.factCanonKey[fk] = newCK
	e.insertFactQuotIndex(fk, newCK)
}

// =========================================================================
// PHASE 3: Delta-Driven Semi-Naive Saturation
// =========================================================================

func (e *Engine) seedAllToDelta() {
	for id, active := range e.termActive {
		if active {
			e.deltaTerms[RawID(id)] = struct{}{}
		}
	}
	for fk := range e.factRank {
		e.deltaFacts[fk] = struct{}{}
	}
	for cid := range e.forest.tierS {
		e.deltaClasses[cid] = struct{}{}
	}
	for cid := range e.forest.tierL {
		e.deltaClasses[cid] = struct{}{}
	}
}

func (e *Engine) saturatePhase3() {
	e.wcoj.bumpGlobal()
	for len(e.pendingUnions) > 0 || len(e.deltaFacts) > 0 || len(e.deltaTerms) > 0 || len(e.deltaClasses) > 0 || len(e.deltaAttrs) > 0 {
		// 1. Drain all pending unions & congruence merges to congruence closure first!
		for len(e.pendingUnions) > 0 {
			queue := e.pendingUnions
			e.pendingUnions = nil
			for _, eid := range queue {
				er := &e.forest.edges[eid]
				if !er.alive || er.inTree || er.suspended {
					continue
				}
				if !e.IsActiveTerm(er.u) || !e.IsActiveTerm(er.v) || er.u == er.v {
					er.alive = false
					continue
				}
				// Recompute exact congruence rank on current MSF right before adding!
				if er.kind == edgeCong {
					cr, ok := e.congRank(er.u, er.v)
					if !ok {
						er.alive = false
						e.buckets.clearLinkEdge(er.u, er.v, eid)
						continue
					}
					er.rank = cr
				}
				res := e.forest.addEdge(eid)
				if res.merged {
					e.handleMergeInPhase3(res)
				}
			}
		}

		// 2. Drain delta sets into reusable per-Engine buckets so incremental iterations allocate
		// zero maps and each rule/atom iterates only matching relation/op/attr slices.
		if len(e.deltaFacts) == 0 && len(e.deltaTerms) == 0 && len(e.deltaClasses) == 0 && len(e.deltaAttrs) == 0 {
			break
		}
		delta := &e.deltaScratch
		delta.reset()
		if len(e.deltaFacts) > 0 {
			if delta.factsByRel == nil {
				delta.factsByRel = make(map[RelID][]FactKey, 8)
			}
			for fk := range e.deltaFacts {
				delta.factsByRel[fk.Rel] = append(delta.factsByRel[fk.Rel], fk)
			}
			if len(e.deltaFacts) > 64 {
				e.deltaFacts = make(map[FactKey]struct{})
			} else {
				clear(e.deltaFacts)
			}
		}
		if len(e.deltaTerms) > 0 {
			if delta.termsByOp == nil {
				delta.termsByOp = make(map[OpID][]RawID, 8)
			}
			for t := range e.deltaTerms {
				if e.IsActiveTerm(t) {
					op := e.terms[t].Op
					delta.termsByOp[op] = append(delta.termsByOp[op], t)
				}
			}
			if len(e.deltaTerms) > 64 {
				e.deltaTerms = make(map[RawID]struct{})
			} else {
				clear(e.deltaTerms)
			}
		}
		if len(e.deltaClasses) > 0 {
			for cid := range e.deltaClasses {
				delta.classes = append(delta.classes, cid)
			}
			if len(e.deltaClasses) > 64 {
				e.deltaClasses = make(map[ClassID]struct{})
			} else {
				clear(e.deltaClasses)
			}
		}
		if len(e.deltaAttrs) > 0 {
			if delta.attrsByKey == nil {
				delta.attrsByKey = make(map[uint8][]NodeAttr, 4)
			}
			for a := range e.deltaAttrs {
				delta.attrsByKey[a.Key] = append(delta.attrsByKey[a.Key], a)
			}
			if len(e.deltaAttrs) > 64 {
				e.deltaAttrs = make(map[NodeAttr]struct{})
			} else {
				clear(e.deltaAttrs)
			}
		}

		for rIdx := range e.rules {
			e.fireRuleSemiNaive(rIdx, delta)
		}
	}
}

func (e *Engine) handleMergeInPhase3(res addEdgeResult) {
	e.wcoj.bumpGlobal()
	keptC := res.keptClass
	dropC := res.droppedClass

	// Merge latWatchers from dropC -> keptC.
	for lat := LatID(0); lat < MaxLattices; lat++ {
		if ws := e.latWatchers[lat][dropC]; len(ws) > 0 {
			if e.latWatchers[lat][keptC] == nil {
				e.latWatchers[lat][keptC] = ws
				delete(e.latWatchers[lat], dropC)
			} else {
				for did := range ws {
					e.latWatchers[lat][keptC][did] = struct{}{}
				}
				delete(e.latWatchers[lat], dropC)
				e.freeDerivSet(ws)
			}
		}
	}

	// If lattice grew relative to either side (or either side had watchers), mark keptC in deltaClasses.
	postLat := e.forest.classLattices(keptC)
	for lat := LatID(0); lat < MaxLattices; lat++ {
		if postLat[lat] != res.preKeptLat[lat] || postLat[lat] != res.preDroppedLat[lat] {
			e.deltaClasses[keptC] = struct{}{}
			break
		}
	}
	e.deltaClasses[keptC] = struct{}{}

	// Collect dirty parent composite terms & dirty facts strictly from smallMembers (moved from dropC -> keptC)!
	pStamp := e.nextScratchStamp()
	pList := e.dirtyParentsBuf[:0]
	var dirtyFacts map[FactKey]struct{}

	for _, v := range res.smallMembers {
		if !e.IsActiveTerm(v) {
			continue
		}
		e.moveTermOpClass(v, keptC)
		e.deltaTerms[v] = struct{}{}

		if int(v) < len(e.buckets.parentTerms) {
			for _, p := range e.buckets.parentTerms[v] {
				if e.IsActiveTerm(p) && e.scratchSeen[p] != pStamp {
					e.scratchSeen[p] = pStamp
					pList = append(pList, p)
				}
			}
		}
		if fs := e.vertexFactUses[v]; len(fs) > 0 {
			if dirtyFacts == nil {
				if e.dirtyFactsScratch == nil {
					e.dirtyFactsScratch = make(map[FactKey]struct{}, len(fs))
				}
				dirtyFacts = e.dirtyFactsScratch
			}
			for fk := range fs {
				dirtyFacts[fk] = struct{}{}
			}
		}
	}

	// Re-hashcons dirty parents (Phase 3 is monotonically growing, so DLL splice is unconditionally safe!).
	if len(pList) > 1 {
		slices.Sort(pList)
	}

	for _, p := range pList {
		newSig, ok := e.canonicalSig(p)
		if !ok {
			continue
		}
		if e.buckets.nodes[p].inBucket && e.buckets.nodes[p].sig == newSig {
			continue
		}
		if ur, wasIn := e.buckets.unlink(p); wasIn {
			// Detach old congruence edges from p; remove immediately if non-tree (if tree, kept until Phase-1 split checks congRank).
			if ur.prevEdge != InvalidEdge {
				e.buckets.clearLinkEdge(ur.prev, p, ur.prevEdge)
				if e.forest.edges[ur.prevEdge].alive && !e.forest.edges[ur.prevEdge].inTree {
					e.forest.removeNonTreeEdge(ur.prevEdge)
				}
			}
			if ur.nextEdge != InvalidEdge {
				e.buckets.clearLinkEdge(p, ur.next, ur.nextEdge)
				if e.forest.edges[ur.nextEdge].alive && !e.forest.edges[ur.nextEdge].inTree {
					e.forest.removeNonTreeEdge(ur.nextEdge)
				}
			}
			if ur.prev != InvalidRaw && ur.next != InvalidRaw {
				if cr, ok := e.congRank(ur.prev, ur.next); ok {
					seid := e.allocCongEdge(ur.prev, ur.next, cr)
					e.buckets.setLinkEdge(ur.prev, ur.next, seid)
					e.pendingUnions = append(e.pendingUnions, seid)
				}
			}
		}
		prevTail := e.buckets.insert(p, newSig)
		if prevTail != InvalidRaw {
			if cr, ok := e.congRank(prevTail, p); ok {
				eid := e.allocCongEdge(prevTail, p, cr)
				e.buckets.setLinkEdge(prevTail, p, eid)
				e.pendingUnions = append(e.pendingUnions, eid)
			}
		}
		e.deltaTerms[p] = struct{}{}
	}
	e.dirtyParentsBuf = pList[:0]

	// Re-key dirty facts from dropC -> keptC in quotIndex and seed into deltaFacts!
	if len(dirtyFacts) > 0 {
		for fk := range dirtyFacts {
			oldCK := e.factCanonKey[fk]
			newCK, ok := e.canonicalizeFact(fk)
			if !ok || newCK == oldCK {
				continue
			}
			e.moveFactCanonKey(fk, oldCK, newCK)
			e.deltaFacts[fk] = struct{}{}
		}
		if len(dirtyFacts) > 256 {
			e.dirtyFactsScratch = nil
		} else {
			clear(dirtyFacts)
		}
	}
}

// =========================================================================
// DECLARATIVE MONOTONE RULE MATCHER & ACTION EXECUTOR
// =========================================================================

type semiNaiveDelta struct {
	factsByRel map[RelID][]FactKey
	termsByOp  map[OpID][]RawID
	classes    []ClassID
	attrsByKey map[uint8][]NodeAttr
}

func (d *semiNaiveDelta) reset() {
	for k, s := range d.factsByRel {
		if len(s) > 0 {
			d.factsByRel[k] = s[:0]
		}
	}
	for k, s := range d.termsByOp {
		if len(s) > 0 {
			d.termsByOp[k] = s[:0]
		}
	}
	d.classes = d.classes[:0]
	for k, s := range d.attrsByKey {
		if len(s) > 0 {
			d.attrsByKey[k] = s[:0]
		}
	}
}

type matchState struct {
	bound        uint16
	vars         [16]RawID
	terms        []RawID
	facts        []FactKey
	eqPairs      []UnionPair
	attrs        []NodeAttr
	latGuards    []latGuardWitness
	termsBuf     [8]RawID
	factsBuf     [8]FactKey
	eqPairsBuf   [8]UnionPair
	attrsBuf     [8]NodeAttr
	latGuardsBuf [4]latGuardWitness
}

func (ms *matchState) ensureInit() {
	if cap(ms.terms) == 0 {
		ms.terms = ms.termsBuf[:0]
	}
	if cap(ms.facts) == 0 {
		ms.facts = ms.factsBuf[:0]
	}
	if cap(ms.eqPairs) == 0 {
		ms.eqPairs = ms.eqPairsBuf[:0]
	}
	if cap(ms.attrs) == 0 {
		ms.attrs = ms.attrsBuf[:0]
	}
	if cap(ms.latGuards) == 0 {
		ms.latGuards = ms.latGuardsBuf[:0]
	}
}

func (ms *matchState) reset() {
	ms.bound = 0
	ms.terms = ms.terms[:0]
	ms.facts = ms.facts[:0]
	ms.eqPairs = ms.eqPairs[:0]
	ms.attrs = ms.attrs[:0]
	ms.latGuards = ms.latGuards[:0]
}

func (e *Engine) fireRuleSemiNaive(rIdx int, delta *semiNaiveDelta) {
	r := &e.rules[rIdx]
	if len(r.Body) == 0 {
		return
	}
	// O(1) rule-level fail-fast: if any required relation or operator is completely empty,
	// this rule cannot match ANY delta item (instantly skips disabled rule groups!).
	for i := range r.Body {
		atom := r.Body[i]
		switch atom.Kind {
		case AtomRel:
			byRel := e.quotIndex[atom.Rel]
			if len(byRel) == 0 {
				return
			}
			if atom.Arity == 0 && atom.MatchTag {
				if len(byRel[canonFactKey{Rel: atom.Rel, Arity: 0, Tag: atom.Tag}]) == 0 {
					return
				}
			}
		case AtomTerm:
			if len(e.activeTermByOp[atom.Op]) == 0 {
				return
			}
		}
	}

	// Reuse per-Engine matchScratch (zero heap allocs per rule firing on incremental & full builds).
	ms := &e.matchScratch
	ms.ensureInit()

	// Anchor matching on each body atom that matches a delta item!
	for anchorIdx, atom := range r.Body {
		switch atom.Kind {
		case AtomRel:
			for _, fk := range delta.factsByRel[atom.Rel] {
				if fk.Arity != atom.Arity {
					continue
				}
				if atom.MatchTag && fk.Tag != atom.Tag {
					continue
				}
				if _, active := e.factRank[fk]; !active {
					continue
				}
				ms.reset()
				if e.bindFactAtom(ms, atom, fk) {
					e.matchRemainingAtoms(rIdx, anchorIdx, ms)
				}
			}
		case AtomTerm:
			for _, t := range delta.termsByOp[atom.Op] {
				if !e.IsActiveTerm(t) {
					continue
				}
				if e.terms[t].Arity != atom.Arity {
					continue
				}
				ms.reset()
				if e.bindTermAtom(ms, atom, t) {
					e.matchRemainingAtoms(rIdx, anchorIdx, ms)
				}
			}
		case AtomLatGuard:
			for _, cid := range delta.classes {
				if e.forest.classSize(cid) == 0 {
					continue
				}
				if (e.forest.classLattices(cid)[atom.Lat] & atom.Mask) != atom.Mask {
					continue
				}
				rep := e.forest.classRepVertex(cid)
				if rep == InvalidRaw {
					continue
				}
				ms.reset()
				vIdx := atom.Vars[0]
				ms.bound |= 1 << vIdx
				ms.vars[vIdx] = rep
				ms.latGuards = append(ms.latGuards, latGuardWitness{lat: atom.Lat, anchor: rep, mask: atom.Mask})
				e.matchRemainingAtoms(rIdx, anchorIdx, ms)
			}
		case AtomAttrEq:
			for _, a := range delta.attrsByKey[atom.AttrKey] {
				if a.Val != atom.AttrVal || !e.IsActiveTerm(a.Term) {
					continue
				}
				ms.reset()
				vIdx := atom.Vars[0]
				ms.bound |= 1 << vIdx
				ms.vars[vIdx] = a.Term
				ms.attrs = append(ms.attrs, a)
				e.matchRemainingAtoms(rIdx, anchorIdx, ms)
			}
		case AtomAttrNotEq:
			for _, a := range delta.attrsByKey[atom.AttrKey] {
				if !e.IsActiveTerm(a.Term) {
					continue
				}
				// Try binding either Vars[0] or Vars[1] to a.Term (other bound by remaining atoms!).
				for side := 0; side < 2; side++ {
					ms.reset()
					vIdx := atom.Vars[side]
					ms.bound |= 1 << vIdx
					ms.vars[vIdx] = a.Term
					e.matchRemainingAtoms(rIdx, -1, ms)
				}
			}
		}
	}

	// Also anchor on deltaClasses for any ActionLat with LatTransfer != nil (handles lattice-only updates!).
	if len(delta.classes) > 0 {
		for _, act := range r.Actions {
			if act.Kind == ActionLat && act.LatTransfer != nil {
				for _, cid := range delta.classes {
					if e.forest.classSize(cid) == 0 {
						continue
					}
					inMask := e.forest.classLattices(cid)[act.SrcLat]
					if act.LatTransfer(inMask) == 0 {
						continue
					}
					rep := e.forest.classRepVertex(cid)
					if rep == InvalidRaw {
						continue
					}
					ms.reset()
					ms.bound |= 1 << act.SrcVar
					ms.vars[act.SrcVar] = rep
					e.matchRemainingAtoms(rIdx, -1, ms)
				}
			}
		}
	}
}

func (e *Engine) bindFactAtom(ms *matchState, atom BodyAtom, fk FactKey) bool {
	for i := uint8(0); i < atom.Arity; i++ {
		vIdx := atom.Vars[i]
		arg := fk.Args[i]
		if (ms.bound & (1 << vIdx)) != 0 {
			existing := ms.vars[vIdx]
			if !e.Equivalent(existing, arg) {
				return false
			}
			if existing != arg {
				ms.eqPairs = append(ms.eqPairs, canonicalUnionPair(existing, arg))
			}
		} else {
			ms.bound |= 1 << vIdx
			ms.vars[vIdx] = arg
		}
	}
	ms.facts = append(ms.facts, fk)
	return true
}

func (e *Engine) bindTermAtom(ms *matchState, atom BodyAtom, t RawID) bool {
	tk := e.terms[t]
	// Vars[0] binds to term t itself.
	v0 := atom.Vars[0]
	if (ms.bound & (1 << v0)) != 0 {
		existing := ms.vars[v0]
		if !e.Equivalent(existing, t) {
			return false
		}
		if existing != t {
			ms.eqPairs = append(ms.eqPairs, canonicalUnionPair(existing, t))
		}
	} else {
		ms.bound |= 1 << v0
		ms.vars[v0] = t
	}
	// Vars[1..Arity] bind to tk.Children[0..Arity-1].
	for i := uint8(0); i < atom.Arity; i++ {
		vIdx := atom.Vars[i+1]
		ch := tk.Children[i]
		if (ms.bound & (1 << vIdx)) != 0 {
			existing := ms.vars[vIdx]
			if !e.Equivalent(existing, ch) {
				return false
			}
			if existing != ch {
				ms.eqPairs = append(ms.eqPairs, canonicalUnionPair(existing, ch))
			}
		} else {
			ms.bound |= 1 << vIdx
			ms.vars[vIdx] = ch
		}
	}
	ms.terms = append(ms.terms, t)
	return true
}

func (e *Engine) matchRemainingAtoms(rIdx int, skipIdx int, ms *matchState) {
	r := &e.rules[rIdx]
	var used uint64
	if skipIdx >= 0 && skipIdx < 64 {
		used |= 1 << uint(skipIdx)
	}
	e.matchDFS(rIdx, used, ms)
	_ = r
}

func (e *Engine) matchDFS(rIdx int, used uint64, ms *matchState) {
	r := &e.rules[rIdx]
	n := len(r.Body)

	remMask := ((uint64(1) << uint(n)) - 1) &^ used
	if remMask == 0 {
		e.executeRuleActions(rIdx, ms)
		return
	}

	var bestIdx int
	if (remMask & (remMask - 1)) == 0 {
		// Single remaining atom: skip wcojAtomScore & WCOJ join check to avoid duplicate map lookups.
		bestIdx = bits.TrailingZeros64(remMask)
	} else {
		// Pick the best next unmatched body atom using cardinality-aware WCOJ scoring + O(1) fail-fast.
		bestIdx = -1
		bestScore := 1 << 30
		for m := remMask; m != 0; m &= m - 1 {
			i := bits.TrailingZeros64(m)
			score, ok := e.wcojAtomScore(r.Body[i], ms)
			if !ok {
				return
			}
			if score < bestScore {
				bestScore = score
				bestIdx = i
			}
		}
		if bestScore > 5 && e.ruleCanWCOJ[rIdx] && e.tryWCOJJoinVar(rIdx, used, ms) {
			return
		}
	}

	nextUsed := used | (1 << uint(bestIdx))
	atom := r.Body[bestIdx]

	switch atom.Kind {
	case AtomEq:
		v0, v1 := atom.Vars[0], atom.Vars[1]
		b0 := (ms.bound & (1 << v0)) != 0
		b1 := (ms.bound & (1 << v1)) != 0
		if b0 && b1 {
			w0, w1 := ms.vars[v0], ms.vars[v1]
			if !e.Equivalent(w0, w1) {
				return
			}
			eqLen := len(ms.eqPairs)
			if w0 != w1 {
				ms.eqPairs = append(ms.eqPairs, canonicalUnionPair(w0, w1))
			}
			e.matchDFS(rIdx, nextUsed, ms)
			ms.eqPairs = ms.eqPairs[:eqLen]
		} else if b0 {
			savedBound, savedVar := ms.bound, ms.vars[v1]
			ms.bound |= 1 << v1
			ms.vars[v1] = ms.vars[v0]
			e.matchDFS(rIdx, nextUsed, ms)
			ms.bound = savedBound
			ms.vars[v1] = savedVar
		} else if b1 {
			savedBound, savedVar := ms.bound, ms.vars[v0]
			ms.bound |= 1 << v0
			ms.vars[v0] = ms.vars[v1]
			e.matchDFS(rIdx, nextUsed, ms)
			ms.bound = savedBound
			ms.vars[v0] = savedVar
		}

	case AtomLatGuard:
		v0 := atom.Vars[0]
		if (ms.bound & (1 << v0)) != 0 {
			w0 := ms.vars[v0]
			if (e.LatticeValue(atom.Lat, w0) & atom.Mask) != atom.Mask {
				return
			}
			latLen := len(ms.latGuards)
			ms.latGuards = append(ms.latGuards, latGuardWitness{lat: atom.Lat, anchor: w0, mask: atom.Mask})
			e.matchDFS(rIdx, nextUsed, ms)
			ms.latGuards = ms.latGuards[:latLen]
		} else {
			visitClass := func(cid ClassID) {
				if (e.forest.classLattices(cid)[atom.Lat] & atom.Mask) != atom.Mask {
					return
				}
				rep := e.forest.classRepVertex(cid)
				if rep == InvalidRaw {
					return
				}
				savedBound, savedVar, latLen := ms.bound, ms.vars[v0], len(ms.latGuards)
				ms.bound |= 1 << v0
				ms.vars[v0] = rep
				ms.latGuards = append(ms.latGuards, latGuardWitness{lat: atom.Lat, anchor: rep, mask: atom.Mask})
				e.matchDFS(rIdx, nextUsed, ms)
				ms.bound = savedBound
				ms.vars[v0] = savedVar
				ms.latGuards = ms.latGuards[:latLen]
			}
			for cid := range e.forest.tierS {
				visitClass(cid)
			}
			for cid := range e.forest.tierL {
				visitClass(cid)
			}
		}

	case AtomAttrEq:
		v0 := atom.Vars[0]
		if (ms.bound & (1 << v0)) != 0 {
			w0 := ms.vars[v0]
			na := NodeAttr{Term: w0, Key: atom.AttrKey, Val: atom.AttrVal}
			if e.hasActiveAttr(na) {
				attrLen := len(ms.attrs)
				ms.attrs = append(ms.attrs, na)
				e.matchDFS(rIdx, nextUsed, ms)
				ms.attrs = ms.attrs[:attrLen]
				return
			}
			// Check class members only if non-singleton (already checked w0 directly above!).
			cid0 := e.forest.find(w0)
			if e.forest.classSize(cid0) > 1 {
				e.forest.forEachClassMember(cid0, func(m RawID) {
					if m == w0 {
						return
					}
					naM := NodeAttr{Term: m, Key: atom.AttrKey, Val: atom.AttrVal}
					if e.hasActiveAttr(naM) {
						attrLen, eqLen := len(ms.attrs), len(ms.eqPairs)
						ms.attrs = append(ms.attrs, naM)
						ms.eqPairs = append(ms.eqPairs, canonicalUnionPair(w0, m))
						e.matchDFS(rIdx, nextUsed, ms)
						ms.attrs = ms.attrs[:attrLen]
						ms.eqPairs = ms.eqPairs[:eqLen]
					}
				})
			}
		} else {
			for t := range e.activeAttrTerms[packAttrValKey(atom.AttrKey, atom.AttrVal)] {
				if !e.IsActiveTerm(t) {
					continue
				}
				savedBound, savedVar, attrLen := ms.bound, ms.vars[v0], len(ms.attrs)
				ms.bound |= 1 << v0
				ms.vars[v0] = t
				ms.attrs = append(ms.attrs, NodeAttr{Term: t, Key: atom.AttrKey, Val: atom.AttrVal})
				e.matchDFS(rIdx, nextUsed, ms)
				ms.bound = savedBound
				ms.vars[v0] = savedVar
				ms.attrs = ms.attrs[:attrLen]
			}
		}

	case AtomAttrNotEq:
		v0, v1 := atom.Vars[0], atom.Vars[1]
		if (ms.bound&(1<<v0)) == 0 || (ms.bound&(1<<v1)) == 0 {
			return
		}
		w0, w1 := ms.vars[v0], ms.vars[v1]
		vals0 := e.activeAttrsByTK[packTermAttrKey(w0, atom.AttrKey)]
		vals1 := e.activeAttrsByTK[packTermAttrKey(w1, atom.AttrKey)]
		for a0 := range vals0 {
			for a1 := range vals1 {
				if a0 != a1 {
					attrLen := len(ms.attrs)
					ms.attrs = append(ms.attrs,
						NodeAttr{Term: w0, Key: atom.AttrKey, Val: a0},
						NodeAttr{Term: w1, Key: atom.AttrKey, Val: a1},
					)
					e.matchDFS(rIdx, nextUsed, ms)
					ms.attrs = ms.attrs[:attrLen]
					return
				}
			}
		}
		// Quotient-invariant fallback: check equivalent siblings in [w0] and [w1] ONLY when non-singleton!
		cid0 := e.forest.find(w0)
		cid1 := e.forest.find(w1)
		if e.forest.classSize(cid0) <= 1 && e.forest.classSize(cid1) <= 1 {
			return
		}
		type attrCand struct {
			m   RawID
			val uint32
		}
		var c0Buf, c1Buf [8]attrCand
		c0, c1 := c0Buf[:0], c1Buf[:0]
		e.forest.forEachClassMember(cid0, func(m RawID) {
			for v := range e.activeAttrsByTK[packTermAttrKey(m, atom.AttrKey)] {
				c0 = append(c0, attrCand{m: m, val: v})
			}
		})
		if len(c0) == 0 {
			return
		}
		e.forest.forEachClassMember(cid1, func(m RawID) {
			for v := range e.activeAttrsByTK[packTermAttrKey(m, atom.AttrKey)] {
				c1 = append(c1, attrCand{m: m, val: v})
			}
		})
		for _, x := range c0 {
			for _, y := range c1 {
				if x.val != y.val {
					attrLen, eqLen := len(ms.attrs), len(ms.eqPairs)
					ms.attrs = append(ms.attrs,
						NodeAttr{Term: x.m, Key: atom.AttrKey, Val: x.val},
						NodeAttr{Term: y.m, Key: atom.AttrKey, Val: y.val},
					)
					if x.m != w0 {
						ms.eqPairs = append(ms.eqPairs, canonicalUnionPair(w0, x.m))
					}
					if y.m != w1 {
						ms.eqPairs = append(ms.eqPairs, canonicalUnionPair(w1, y.m))
					}
					e.matchDFS(rIdx, nextUsed, ms)
					ms.attrs = ms.attrs[:attrLen]
					ms.eqPairs = ms.eqPairs[:eqLen]
					return
				}
			}
		}

	case AtomRel:
		e.matchRelAtom(rIdx, nextUsed, atom, ms)

	case AtomTerm:
		e.matchTermAtom(rIdx, nextUsed, atom, ms)
	}
}

func (e *Engine) atomSelectivity(atom BodyAtom, bound uint16) int {
	switch atom.Kind {
	case AtomEq:
		if (bound&(1<<atom.Vars[0])) != 0 && (bound&(1<<atom.Vars[1])) != 0 {
			return 1
		}
		return 100
	case AtomAttrNotEq:
		if (bound&(1<<atom.Vars[0])) != 0 && (bound&(1<<atom.Vars[1])) != 0 {
			return 2
		}
		return 1000
	case AtomAttrEq:
		if (bound & (1 << atom.Vars[0])) != 0 {
			return 3
		}
		return 50
	case AtomLatGuard:
		if (bound & (1 << atom.Vars[0])) != 0 {
			return 4
		}
		return 60
	case AtomRel:
		boundCols := 0
		for i := uint8(0); i < atom.Arity; i++ {
			if (bound & (1 << atom.Vars[i])) != 0 {
				boundCols++
			}
		}
		if boundCols == int(atom.Arity) && atom.Arity > 0 {
			return 5
		}
		if boundCols > 0 {
			return 10 + int(atom.Arity) - boundCols
		}
		return 40
	case AtomTerm:
		if (bound & (1 << atom.Vars[0])) != 0 {
			return 6
		}
		for i := uint8(0); i < atom.Arity; i++ {
			if (bound & (1 << atom.Vars[i+1])) != 0 {
				return 15
			}
		}
		return 45
	}
	return 100
}

func (e *Engine) matchRelAtom(rIdx int, nextUsed uint64, atom BodyAtom, ms *matchState) {
	byRel := e.quotIndex[atom.Rel]
	if len(byRel) == 0 {
		return
	}

	visitCanonBucket := func(ck canonFactKey, bucket map[FactKey]struct{}) {
		if ck.Arity != atom.Arity || (atom.MatchTag && ck.Tag != atom.Tag) {
			return
		}
		for col := uint8(0); col < atom.Arity; col++ {
			vIdx := atom.Vars[col]
			if (ms.bound & (1 << vIdx)) != 0 {
				if ck.Args[col] != e.forest.find(ms.vars[vIdx]) {
					return
				}
			}
		}
		// Pick the minimum-rank concrete witness tuple from this canonical bucket!
		// (O(1) per canonical bucket avoids O(|C|^2) blowup while preserving exact Quotient-Isomorphism!)
		bestFK, found := e.pickBestFactWitness(atom, ms, bucket)
		if !found {
			return
		}
		savedBound, savedVars := ms.bound, ms.vars
		factsLen, eqLen := len(ms.facts), len(ms.eqPairs)
		if e.bindFactAtom(ms, atom, bestFK) {
			e.matchDFS(rIdx, nextUsed, ms)
		}
		ms.bound = savedBound
		ms.vars = savedVars
		ms.facts = ms.facts[:factsLen]
		ms.eqPairs = ms.eqPairs[:eqLen]
	}

	// Fast path: 0-arity gate fact with MatchTag -> single direct lookup (zero map iterator!).
	if atom.Arity == 0 && atom.MatchTag {
		ck := canonFactKey{Rel: atom.Rel, Arity: 0, Tag: atom.Tag}
		if bucket := byRel[ck]; len(bucket) > 0 {
			visitCanonBucket(ck, bucket)
		}
		return
	}

	// Fast path: when all columns are bound and Tag is fixed, do a single byRel[ck] lookup
	// without querying quotByCol for every column!
	if atom.Arity > 0 && atom.MatchTag {
		allBound := true
		for col := uint8(0); col < atom.Arity; col++ {
			if (ms.bound & (1 << atom.Vars[col])) == 0 {
				allBound = false
				break
			}
		}
		if allBound {
			ck := canonFactKey{Rel: atom.Rel, Arity: atom.Arity, Tag: atom.Tag}
			for col := uint8(0); col < atom.Arity; col++ {
				cid := e.forest.find(ms.vars[atom.Vars[col]])
				if cid == InvalidClass {
					return
				}
				ck.Args[col] = cid
			}
			if bucket := byRel[ck]; len(bucket) > 0 {
				visitCanonBucket(ck, bucket)
			}
			return
		}
	}

	// Pick the narrowest bound column to drive indexed lookup via quotByCol.
	var cands map[canonFactKey]struct{}
	bestCol := -1
	bestLen := 1 << 30
	for col := uint8(0); col < atom.Arity; col++ {
		vIdx := atom.Vars[col]
		if (ms.bound & (1 << vIdx)) != 0 {
			cid := e.forest.find(ms.vars[vIdx])
			if cid == InvalidClass {
				return
			}
			m := e.quotByCol[packRelColKey(atom.Rel, col, cid)]
			if len(m) == 0 {
				return
			}
			if len(m) < bestLen {
				bestLen = len(m)
				bestCol = int(col)
				cands = m
			}
		}
	}

	if bestCol >= 0 {
		for ck := range cands {
			if bucket := byRel[ck]; len(bucket) > 0 {
				visitCanonBucket(ck, bucket)
			}
		}
		return
	}
	for ck, bucket := range byRel {
		visitCanonBucket(ck, bucket)
	}
}

func (e *Engine) matchTermAtom(rIdx int, nextUsed uint64, atom BodyAtom, ms *matchState) {
	tryTerm := func(t RawID) {
		if !e.IsActiveTerm(t) {
			return
		}
		tk := e.terms[t]
		if tk.Op != atom.Op || tk.Arity != atom.Arity {
			return
		}
		savedBound, savedVars := ms.bound, ms.vars
		termsLen, eqLen := len(ms.terms), len(ms.eqPairs)
		if e.bindTermAtom(ms, atom, t) {
			e.matchDFS(rIdx, nextUsed, ms)
		}
		ms.bound = savedBound
		ms.vars = savedVars
		ms.terms = ms.terms[:termsLen]
		ms.eqPairs = ms.eqPairs[:eqLen]
	}

	// If Vars[0] is bound, look up active terms of Op in that exact e-class!
	if (ms.bound & (1 << atom.Vars[0])) != 0 {
		cid := e.forest.find(ms.vars[atom.Vars[0]])
		if cid == InvalidClass {
			return
		}
		for t := range e.termsByOpClass[packOpClassKey(atom.Op, cid)] {
			tryTerm(t)
		}
		return
	}
	// If all children are bound (Arity >= 1), look up exact sigBucket!
	// If only a subset of children are bound, use the columnar WCOJ child-class CSR inverted index
	// instead of full-table scanning activeTermByOp[atom.Op].
	if atom.Arity > 0 {
		allChBound := true
		sk := sigKey{Op: atom.Op, Arity: atom.Arity}
		hasChildBound := false
		for i := uint8(0); i < atom.Arity; i++ {
			vIdx := atom.Vars[i+1]
			if (ms.bound & (1 << vIdx)) == 0 {
				allChBound = false
				continue
			}
			c := e.forest.find(ms.vars[vIdx])
			if c == InvalidClass {
				return
			}
			sk.Args[i] = c
			hasChildBound = true
		}
		if allChBound {
			if head, ok := e.buckets.lookupHead(sk); ok {
				for cur := head; cur != InvalidRaw; cur = e.buckets.nodes[cur].next {
					tryTerm(cur)
				}
			}
			return
		}
		if hasChildBound {
			var bestOC *opArgCache
			var bestHead uint32
			bestLen := uint32(1 << 30)
			for i := uint8(0); i < atom.Arity; i++ {
				vIdx := atom.Vars[i+1]
				if (ms.bound & (1 << vIdx)) == 0 {
					continue
				}
				oc, head, cnt := e.wcojOpArgHeadCount(atom.Op, i, sk.Args[i])
				if cnt == 0 {
					return
				}
				if cnt < bestLen {
					bestLen = cnt
					bestOC = oc
					bestHead = head
				}
			}
			for idx := bestHead; idx != 0; idx = bestOC.nodes[idx].next {
				tryTerm(bestOC.nodes[idx].term)
			}
			return
		}
	}
	// Fallback: iterate active terms of Op.
	for t := range e.activeTermByOp[atom.Op] {
		tryTerm(t)
	}
}

func (e *Engine) computePremiseRankFromMatch(ms *matchState) (uint32, bool) {
	var prem uint32
	for _, t := range ms.terms {
		if !e.IsActiveTerm(t) || e.termRank[t] == infRank {
			return 0, false
		}
		prem = maxU32(prem, e.termRank[t])
	}
	for _, fk := range ms.facts {
		fr, ok := e.factRank[fk]
		if !ok || fr == infRank {
			return 0, false
		}
		prem = maxU32(prem, fr)
	}
	for _, ep := range ms.eqPairs {
		br, ok := e.forest.bottleneckRank(ep.A, ep.B)
		if !ok {
			return 0, false
		}
		prem = maxU32(prem, br)
	}
	for _, gw := range ms.latGuards {
		lr, ok := e.latMaskMinRank(gw.lat, gw.anchor, gw.mask)
		if !ok {
			return 0, false
		}
		prem = maxU32(prem, lr)
	}
	return prem, true
}

func (e *Engine) computeDerivPremiseRank(d *derivRec) (uint32, bool) {
	var prem uint32
	for _, t := range e.derivTerms(d) {
		if !e.IsActiveTerm(t) || e.termRank[t] == infRank {
			return 0, false
		}
		prem = maxU32(prem, e.termRank[t])
	}
	for _, fk := range e.derivFacts(d) {
		fr, ok := e.factRank[fk]
		if !ok || fr == infRank {
			return 0, false
		}
		prem = maxU32(prem, fr)
	}
	for _, a := range e.derivAttrs(d) {
		if !e.hasActiveAttr(a) {
			return 0, false
		}
	}
	for _, ep := range e.derivEqPairs(d) {
		br, ok := e.forest.bottleneckRank(ep.A, ep.B)
		if !ok {
			return 0, false
		}
		prem = maxU32(prem, br)
	}
	for _, gw := range e.derivLatGuards(d) {
		if gw.isTransfer {
			act := e.rules[d.ruleIdx].Actions[gw.actionIdx]
			lr, ok := e.latTransferMinRank(gw.lat, gw.anchor, act.LatTransfer, d.headBits)
			if !ok {
				return 0, false
			}
			prem = maxU32(prem, lr)
		} else {
			lr, ok := e.latMaskMinRank(gw.lat, gw.anchor, gw.mask)
			if !ok {
				return 0, false
			}
			prem = maxU32(prem, lr)
		}
	}
	return prem, true
}

func (e *Engine) executeRuleActions(rIdx int, ms *matchState) {
	basePrem, ok := e.computePremiseRankFromMatch(ms)
	if !ok {
		return
	}
	r := &e.rules[rIdx]
	localVars := ms.vars
	localBound := ms.bound
	var extraTermsBuf [16]RawID
	extraTerms := append(extraTermsBuf[:0], ms.terms...)
	var dTermsBuf [20]RawID
	var guardsBuf [8]latGuardWitness
	curPrem := basePrem
	var dedupBuf [256]byte

	for aIdx, act := range r.Actions {
		switch act.Kind {
		case ActionSkolem:
			if e.cfg.MaxTermDepth == 0 {
				return
			}
			var ch [MaxTermArity]RawID
			var maxChildDepth uint32
			for i := uint8(0); i < act.Arity; i++ {
				vIdx := act.Vars[i+1]
				if (localBound & (1 << vIdx)) == 0 {
					return
				}
				c := localVars[vIdx]
				if !e.IsActiveTerm(c) {
					return
				}
				ch[i] = c
				if e.termDepth[c] > maxChildDepth {
					maxChildDepth = e.termDepth[c]
				}
				curPrem = maxU32(curPrem, e.termRank[c])
			}
			var newDepth uint32
			if act.Arity > 0 {
				newDepth = maxChildDepth + 1
			}
			if newDepth > e.cfg.MaxTermDepth {
				return
			}
			t := e.InternApp(act.Op, ch[:act.Arity]...)
			derivRank := curPrem + 1
			kb := e.appendDerivDedupKey(dedupBuf[:0], rIdx, aIdx, ActionSkolem, t, 0, FactKey{}, 0, 0, ms)
			kh := hashDedupBytes(kb)
			if existing, dup := e.findDerivDedup(kh, kb); dup {
				if derivRank < e.derivs[existing].rank {
					dTerms := append(dTermsBuf[:0], extraTerms...)
					dTerms = append(dTerms, ch[:act.Arity]...)
					e.updateDerivWitness(existing, derivRank, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
					if derivRank < e.termRank[t] {
						e.termRank[t] = derivRank
					}
				}
			} else {
				dTerms := append(dTermsBuf[:0], extraTerms...)
				dTerms = append(dTerms, ch[:act.Arity]...)
				did := e.allocDerivWithWitness(derivRec{
					alive:     true,
					ruleIdx:   rIdx,
					actionIdx: aIdx,
					rank:      derivRank,
					headKind:  ActionSkolem,
					headTerm:  t,
				}, kh, kb, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
				if e.termSkolems[t] == nil {
					e.termSkolems[t] = make(map[DerivID]struct{})
				}
				e.termSkolems[t][did] = struct{}{}
				e.activateTerm(t, derivRank)
			}
			// Bind Vars[0] to the created/activated Skolem term for subsequent actions in the same rule!
			localVars[act.Vars[0]] = t
			localBound |= 1 << act.Vars[0]
			extraTerms = append(extraTerms, t)
			curPrem = maxU32(curPrem, e.termRank[t])

		case ActionUnion:
			v0, v1 := act.Vars[0], act.Vars[1]
			if (localBound&(1<<v0)) == 0 || (localBound&(1<<v1)) == 0 {
				continue
			}
			a, b := localVars[v0], localVars[v1]
			if a == b || !e.IsActiveTerm(a) || !e.IsActiveTerm(b) {
				continue
			}
			p := canonicalUnionPair(a, b)
			effPrem := maxU32(curPrem, maxU32(e.termRank[p.A], e.termRank[p.B]))
			derivRank := effPrem + 1
			kb := e.appendDerivDedupKey(dedupBuf[:0], rIdx, aIdx, ActionUnion, p.A, p.B, FactKey{}, 0, 0, ms)
			kh := hashDedupBytes(kb)
			if existing, dup := e.findDerivDedup(kh, kb); dup {
				if derivRank < e.derivs[existing].rank {
					dTerms := append(dTermsBuf[:0], extraTerms...)
					dTerms = append(dTerms, p.A, p.B)
					e.updateDerivWitness(existing, derivRank, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
					if br, ok := e.forest.bottleneckRank(p.A, p.B); !ok || derivRank < br {
						eid := e.allocRuleEdge(p.A, p.B, derivRank, existing, r.Name)
						ex := &e.derivs[existing]
						if !ex.hasHeadEdge0 {
							ex.headEdge0 = eid
							ex.hasHeadEdge0 = true
						} else {
							if e.derivExtraEdges == nil {
								e.derivExtraEdges = make(map[DerivID][]EdgeID)
							}
							e.derivExtraEdges[existing] = append(e.derivExtraEdges[existing], eid)
						}
						e.pendingUnions = append(e.pendingUnions, eid)
					}
				}
				continue
			}
			dTerms := append(dTermsBuf[:0], extraTerms...)
			dTerms = append(dTerms, p.A, p.B)
			did := e.allocDerivWithWitness(derivRec{
				alive:     true,
				ruleIdx:   rIdx,
				actionIdx: aIdx,
				rank:      derivRank,
				headKind:  ActionUnion,
			}, kh, kb, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
			eid := e.allocRuleEdge(p.A, p.B, derivRank, did, r.Name)
			e.derivs[did].headEdge0 = eid
			e.derivs[did].hasHeadEdge0 = true
			e.pendingUnions = append(e.pendingUnions, eid)

		case ActionFact:
			fk := FactKey{Rel: act.Rel, Arity: act.Arity, Tag: act.Tag}
			effPrem := curPrem
			okArgs := true
			for i := uint8(0); i < act.Arity; i++ {
				vIdx := act.Vars[i]
				if (localBound & (1 << vIdx)) == 0 {
					okArgs = false
					break
				}
				arg := localVars[vIdx]
				if !e.IsActiveTerm(arg) {
					okArgs = false
					break
				}
				fk.Args[i] = arg
				effPrem = maxU32(effPrem, e.termRank[arg])
			}
			if !okArgs {
				continue
			}
			derivRank := effPrem + 1
			kb := e.appendDerivDedupKey(dedupBuf[:0], rIdx, aIdx, ActionFact, 0, 0, fk, 0, 0, ms)
			kh := hashDedupBytes(kb)
			if existing, dup := e.findDerivDedup(kh, kb); dup {
				if derivRank < e.derivs[existing].rank {
					dTerms := append(dTermsBuf[:0], extraTerms...)
					dTerms = append(dTerms, fk.Args[:act.Arity]...)
					e.updateDerivWitness(existing, derivRank, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
					if fr, ok := e.factRank[fk]; ok && derivRank < fr {
						e.factRank[fk] = derivRank
					}
				}
				continue
			}
			dTerms := append(dTermsBuf[:0], extraTerms...)
			dTerms = append(dTerms, fk.Args[:act.Arity]...)
			did := e.allocDerivWithWitness(derivRec{
				alive:     true,
				ruleIdx:   rIdx,
				actionIdx: aIdx,
				rank:      derivRank,
				headKind:  ActionFact,
				headFact:  fk,
			}, kh, kb, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
			if e.factSupports[fk] == nil {
				e.factSupports[fk] = e.allocDerivSet()
			}
			e.factSupports[fk][did] = struct{}{}
			e.activateFact(fk, derivRank)

		case ActionLat:
			if act.Lat >= MaxLattices {
				continue
			}
			v0 := act.Vars[0]
			if (localBound & (1 << v0)) == 0 {
				continue
			}
			target := localVars[v0]
			if !e.IsActiveTerm(target) {
				continue
			}
			bits := act.Bits
			effPrem := maxU32(curPrem, e.termRank[target])
			var hasTransferGuard bool
			var transferGuard latGuardWitness
			if act.LatTransfer != nil {
				if (localBound & (1 << act.SrcVar)) == 0 {
					continue
				}
				srcV := localVars[act.SrcVar]
				if !e.IsActiveTerm(srcV) {
					continue
				}
				inMask := e.LatticeValue(act.SrcLat, srcV)
				tBits := act.LatTransfer(inMask)
				bits |= tBits
				if bits == 0 {
					continue
				}
				if tBits != 0 {
					lr, ok := e.latTransferMinRank(act.SrcLat, srcV, act.LatTransfer, tBits)
					if !ok {
						continue
					}
					effPrem = maxU32(effPrem, lr)
					hasTransferGuard = true
					transferGuard = latGuardWitness{
						lat:        act.SrcLat,
						anchor:     srcV,
						isTransfer: true,
						actionIdx:  aIdx,
					}
				}
			}
			if bits == 0 {
				continue
			}
			derivRank := effPrem + 1
			kb := e.appendDerivDedupKey(dedupBuf[:0], rIdx, aIdx, ActionLat, target, RawID(act.Lat), FactKey{}, bits, 0, ms)
			kh := hashDedupBytes(kb)
			if existing, dup := e.findDerivDedup(kh, kb); dup {
				if derivRank < e.derivs[existing].rank {
					dTerms := append(dTermsBuf[:0], extraTerms...)
					dTerms = append(dTerms, target)
					guards := append(guardsBuf[:0], ms.latGuards...)
					if hasTransferGuard {
						guards = append(guards, transferGuard)
					}
					e.updateDerivWitness(existing, derivRank, dTerms, ms.facts, ms.eqPairs, ms.attrs, guards)
				}
				continue
			}
			dTerms := append(dTermsBuf[:0], extraTerms...)
			dTerms = append(dTerms, target)
			guards := append(guardsBuf[:0], ms.latGuards...)
			if hasTransferGuard {
				guards = append(guards, transferGuard)
			}
			did := e.allocDerivWithWitness(derivRec{
				alive:      true,
				ruleIdx:    rIdx,
				actionIdx:  aIdx,
				rank:       derivRank,
				headKind:   ActionLat,
				headLat:    act.Lat,
				headTarget: target,
				headBits:   bits,
			}, kh, kb, dTerms, ms.facts, ms.eqPairs, ms.attrs, guards)
			prevClassLat := e.LatticeValue(act.Lat, target)
			if e.vertexDerivedLats[target][act.Lat] == nil {
				e.vertexDerivedLats[target][act.Lat] = make(map[DerivID]uint64)
			}
			e.vertexDerivedLats[target][act.Lat][did] = bits
			e.syncVertexLatToForest(target, act.Lat)
			if e.LatticeValue(act.Lat, target) != prevClassLat {
				e.deltaClasses[e.forest.find(target)] = struct{}{}
			}
		}
	}
}

func appendFactKeyBytes(buf []byte, fk FactKey) []byte {
	buf = binary.LittleEndian.AppendUint32(buf, uint32(fk.Rel))
	buf = append(buf, fk.Arity)
	buf = binary.LittleEndian.AppendUint32(buf, fk.Tag)
	for i := uint8(0); i < fk.Arity; i++ {
		buf = binary.LittleEndian.AppendUint32(buf, uint32(fk.Args[i]))
	}
	return buf
}

func (e *Engine) appendDerivDedupKey(
	buf []byte,
	rIdx, aIdx int,
	kind ActionKind,
	id1, id2 RawID,
	fk FactKey,
	bits uint64,
	tag uint32,
	ms *matchState,
) []byte {
	buf = binary.LittleEndian.AppendUint32(buf, uint32(rIdx))
	buf = binary.LittleEndian.AppendUint16(buf, uint16(aIdx))
	buf = append(buf, uint8(kind))
	buf = binary.LittleEndian.AppendUint32(buf, uint32(id1))
	buf = binary.LittleEndian.AppendUint32(buf, uint32(id2))
	buf = appendFactKeyBytes(buf, fk)
	buf = binary.LittleEndian.AppendUint64(buf, bits)
	if e.cfg.SingleWitnessBF {
		buf = binary.LittleEndian.AppendUint32(buf, tag)
		return buf
	}
	buf = binary.LittleEndian.AppendUint16(buf, uint16(len(ms.terms)))
	for _, t := range ms.terms {
		buf = binary.LittleEndian.AppendUint32(buf, uint32(t))
	}
	buf = binary.LittleEndian.AppendUint16(buf, uint16(len(ms.facts)))
	for _, f := range ms.facts {
		buf = appendFactKeyBytes(buf, f)
	}
	return buf
}

func (e *Engine) makeDerivDedupKey(
	rIdx, aIdx int,
	kind ActionKind,
	id1, id2 RawID,
	fk FactKey,
	bits uint64,
	tag uint32,
	ms *matchState,
) string {
	var stackBuf [256]byte
	return string(e.appendDerivDedupKey(stackBuf[:0], rIdx, aIdx, kind, id1, id2, fk, bits, tag, ms))
}

func (e *Engine) derivTerms(d *derivRec) []RawID {
	if d.termLen == 0 {
		return nil
	}
	return e.derivTermPool[d.termOff : d.termOff+d.termLen]
}

func (e *Engine) derivFacts(d *derivRec) []FactKey {
	if d.factLen == 0 {
		return nil
	}
	return e.derivFactPool[d.factOff : d.factOff+d.factLen]
}

func (e *Engine) derivEqPairs(d *derivRec) []UnionPair {
	if d.eqLen == 0 {
		return nil
	}
	return e.derivEqPool[d.eqOff : d.eqOff+d.eqLen]
}

func (e *Engine) derivAttrs(d *derivRec) []NodeAttr {
	if d.attrLen == 0 {
		return nil
	}
	return e.derivAttrPool[d.attrOff : d.attrOff+d.attrLen]
}

func (e *Engine) derivLatGuards(d *derivRec) []latGuardWitness {
	if d.latLen == 0 {
		return nil
	}
	return e.derivLatPool[d.latOff : d.latOff+d.latLen]
}

func (e *Engine) storeDerivWitness(
	d *derivRec,
	terms []RawID,
	facts []FactKey,
	eqPairs []UnionPair,
	attrs []NodeAttr,
	latGuards []latGuardWitness,
) {
	if len(terms) > 0 {
		d.termOff = uint32(len(e.derivTermPool))
		d.termLen = uint32(len(terms))
		e.derivTermPool = append(e.derivTermPool, terms...)
	} else {
		d.termOff, d.termLen = 0, 0
	}
	if len(facts) > 0 {
		d.factOff = uint32(len(e.derivFactPool))
		d.factLen = uint32(len(facts))
		e.derivFactPool = append(e.derivFactPool, facts...)
	} else {
		d.factOff, d.factLen = 0, 0
	}
	if len(eqPairs) > 0 {
		d.eqOff = uint32(len(e.derivEqPool))
		d.eqLen = uint32(len(eqPairs))
		e.derivEqPool = append(e.derivEqPool, eqPairs...)
	} else {
		d.eqOff, d.eqLen = 0, 0
	}
	if len(attrs) > 0 {
		d.attrOff = uint32(len(e.derivAttrPool))
		d.attrLen = uint32(len(attrs))
		e.derivAttrPool = append(e.derivAttrPool, attrs...)
	} else {
		d.attrOff, d.attrLen = 0, 0
	}
	if len(latGuards) > 0 {
		d.latOff = uint32(len(e.derivLatPool))
		d.latLen = uint32(len(latGuards))
		e.derivLatPool = append(e.derivLatPool, latGuards...)
	} else {
		d.latOff, d.latLen = 0, 0
	}
}

func (e *Engine) updateDerivWitness(
	did DerivID,
	newRank uint32,
	terms []RawID,
	facts []FactKey,
	eqPairs []UnionPair,
	attrs []NodeAttr,
	latGuards []latGuardWitness,
) {
	e.unindexDeriv(did)
	d := &e.derivs[did]
	d.rank = newRank
	e.storeDerivWitness(d, terms, facts, eqPairs, attrs, latGuards)
	e.indexDeriv(did)
}

func hashDedupBytes(b []byte) uint64 {
	const offset64 = 14695981039346656037
	const prime64 = 1099511628211
	h := uint64(offset64)
	i := 0
	for ; i+8 <= len(b); i += 8 {
		h ^= binary.LittleEndian.Uint64(b[i:])
		h *= prime64
	}
	for ; i < len(b); i++ {
		h ^= uint64(b[i])
		h *= prime64
	}
	h ^= h >> 33
	h *= 0xff51afd7ed558ccd
	h ^= h >> 33
	return h
}

func (e *Engine) findDerivDedup(h uint64, kb []byte) (DerivID, bool) {
	nb := len(e.derivDedupBuckets)
	if nb == 0 {
		return 0, false
	}
	slot := h & uint64(nb-1)
	for idx := e.derivDedupBuckets[slot]; idx != 0; {
		did := DerivID(idx - 1)
		d := &e.derivs[did]
		if d.dedupHash == h && int(d.dedupKeyLen) == len(kb) && d.alive {
			off := d.dedupKeyOff
			if bytes.Equal(e.derivKeyPool[off:off+d.dedupKeyLen], kb) {
				return did, true
			}
		}
		idx = d.dedupNext
	}
	return 0, false
}

func (e *Engine) growDerivDedup() {
	newCap := len(e.derivDedupBuckets) * 2
	if newCap < 64 {
		newCap = 64
	}
	newBuckets := make([]uint32, newCap)
	mask := uint64(newCap - 1)
	for _, head := range e.derivDedupBuckets {
		for idx := head; idx != 0; {
			d := &e.derivs[idx-1]
			next := d.dedupNext
			slot := d.dedupHash & mask
			d.dedupNext = newBuckets[slot]
			newBuckets[slot] = idx
			idx = next
		}
	}
	e.derivDedupBuckets = newBuckets
}

func (e *Engine) insertDerivDedup(did DerivID, h uint64, kb []byte) {
	if len(e.derivDedupBuckets) == 0 {
		e.derivDedupBuckets = make([]uint32, 64)
	} else if e.derivDedupCount*2 >= len(e.derivDedupBuckets) {
		e.growDerivDedup()
	}
	off := uint32(len(e.derivKeyPool))
	e.derivKeyPool = append(e.derivKeyPool, kb...)
	d := &e.derivs[did]
	d.dedupHash = h
	d.dedupKeyOff = off
	d.dedupKeyLen = uint32(len(kb))
	slot := h & uint64(len(e.derivDedupBuckets)-1)
	d.dedupNext = e.derivDedupBuckets[slot]
	e.derivDedupBuckets[slot] = uint32(did) + 1
	e.derivDedupCount++
}

func (e *Engine) deleteDerivDedup(did DerivID) {
	nb := len(e.derivDedupBuckets)
	if nb == 0 {
		return
	}
	target := uint32(did) + 1
	slot := e.derivs[did].dedupHash & uint64(nb-1)
	prev := uint32(0)
	for idx := e.derivDedupBuckets[slot]; idx != 0; {
		d := &e.derivs[idx-1]
		if idx == target {
			if prev == 0 {
				e.derivDedupBuckets[slot] = d.dedupNext
			} else {
				e.derivs[prev-1].dedupNext = d.dedupNext
			}
			d.dedupNext = 0
			e.derivDedupCount--
			return
		}
		prev = idx
		idx = d.dedupNext
	}
}

func (e *Engine) nextTermUseStamp() uint32 {
	e.termUseStamp++
	if e.termUseStamp == 0 {
		clear(e.termUseMark)
		e.termUseStamp = 1
	}
	return e.termUseStamp
}

func (e *Engine) addTermUse(v RawID, did DerivID, stamp uint32) {
	if e.termUseMark[v] == stamp {
		return
	}
	e.termUseMark[v] = stamp
	var idx uint32
	if e.termUseFree != 0 {
		idx = e.termUseFree
		e.termUseFree = e.termUsePool[idx].next
	} else {
		if len(e.termUsePool) == 0 {
			e.termUsePool = append(e.termUsePool, termUseNode{}) // index 0 sentinel
		}
		idx = uint32(len(e.termUsePool))
		e.termUsePool = append(e.termUsePool, termUseNode{})
	}
	oldHead := e.termUseHead[v]
	d := &e.derivs[did]
	e.termUsePool[idx] = termUseNode{
		term:      v,
		deriv:     did,
		prev:      0,
		next:      oldHead,
		derivNext: d.termUseHead,
	}
	if oldHead != 0 {
		e.termUsePool[oldHead].prev = idx
	}
	e.termUseHead[v] = idx
	d.termUseHead = idx
	e.termUseCount[v]++
	if e.termUseCount[v] == 1 {
		e.syncVertexActiveUse(v)
	}
}

func (e *Engine) unindexTermUses(did DerivID) {
	d := &e.derivs[did]
	for idx := d.termUseHead; idx != 0; {
		n := &e.termUsePool[idx]
		nextDeriv := n.derivNext
		v := n.term
		prev, next := n.prev, n.next
		if prev != 0 {
			e.termUsePool[prev].next = next
		} else {
			e.termUseHead[v] = next
		}
		if next != 0 {
			e.termUsePool[next].prev = prev
		}
		e.termUseCount[v]--
		if e.termUseCount[v] == 0 {
			e.syncVertexActiveUse(v)
		}
		e.termUsePool[idx] = termUseNode{next: e.termUseFree}
		e.termUseFree = idx
		idx = nextDeriv
	}
	d.termUseHead = 0
}

func (e *Engine) allocDerivWithWitness(
	d derivRec,
	dedupHash uint64,
	dedupKey []byte,
	terms []RawID,
	facts []FactKey,
	eqPairs []UnionPair,
	attrs []NodeAttr,
	latGuards []latGuardWitness,
) DerivID {
	e.storeDerivWitness(&d, terms, facts, eqPairs, attrs, latGuards)
	did := DerivID(len(e.derivs))
	e.derivs = append(e.derivs, d)
	e.insertDerivDedup(did, dedupHash, dedupKey)
	e.indexDeriv(did)
	return did
}

func (e *Engine) indexDeriv(did DerivID) {
	d := &e.derivs[did]
	stamp := e.nextTermUseStamp()
	for _, t := range e.derivTerms(d) {
		e.addTermUse(t, did, stamp)
		// CE-8: also index on children of matched composite terms!
		tk := e.terms[t]
		for i := uint8(0); i < tk.Arity; i++ {
			e.addTermUse(tk.Children[i], did, stamp)
		}
	}
	// CE-9 & CE-13: index on BOTH concrete endpoints of every equality join pair!
	for _, ep := range e.derivEqPairs(d) {
		e.addTermUse(ep.A, did, stamp)
		e.addTermUse(ep.B, did, stamp)
	}
	for _, fk := range e.derivFacts(d) {
		if e.factDerivUses[fk] == nil {
			e.factDerivUses[fk] = e.allocDerivSet()
		}
		e.factDerivUses[fk][did] = struct{}{}
		for i := uint8(0); i < fk.Arity; i++ {
			e.addTermUse(fk.Args[i], did, stamp)
		}
	}
	for _, a := range e.derivAttrs(d) {
		if e.attrDerivUses[a] == nil {
			e.attrDerivUses[a] = e.allocDerivSet()
		}
		e.attrDerivUses[a][did] = struct{}{}
	}
	for _, gw := range e.derivLatGuards(d) {
		e.addTermUse(gw.anchor, did, stamp)
		if cid := e.Find(gw.anchor); cid != InvalidClass {
			if e.latWatchers[gw.lat][cid] == nil {
				e.latWatchers[gw.lat][cid] = e.allocDerivSet()
			}
			e.latWatchers[gw.lat][cid][did] = struct{}{}
		}
	}
}

func (e *Engine) unindexDeriv(did DerivID) {
	e.unindexTermUses(did)
	d := &e.derivs[did]
	for _, fk := range e.derivFacts(d) {
		if m := e.factDerivUses[fk]; m != nil {
			delete(m, did)
			if len(m) == 0 {
				delete(e.factDerivUses, fk)
				e.freeDerivSet(m)
			}
		}
	}
	for _, a := range e.derivAttrs(d) {
		if m := e.attrDerivUses[a]; m != nil {
			delete(m, did)
			if len(m) == 0 {
				delete(e.attrDerivUses, a)
				e.freeDerivSet(m)
			}
		}
	}
	for _, gw := range e.derivLatGuards(d) {
		if cid := e.Find(gw.anchor); cid != InvalidClass {
			if m := e.latWatchers[gw.lat][cid]; m != nil {
				delete(m, did)
				if len(m) == 0 {
					delete(e.latWatchers[gw.lat], cid)
					e.freeDerivSet(m)
				}
			}
		}
	}
}

func (e *Engine) diagnoseDerivFailure(d *derivRec, maxPremRank uint32) string {
	for _, t := range e.derivTerms(d) {
		if !e.IsActiveTerm(t) || e.termRank[t] > maxPremRank {
			return fmt.Sprintf("term=%d active=%v termRank=%d > %d", t, e.IsActiveTerm(t), e.termRank[t], maxPremRank)
		}
	}
	for _, fk := range e.derivFacts(d) {
		fr, ok := e.factRank[fk]
		if !ok || fr > maxPremRank {
			return fmt.Sprintf("fact=%+v ok=%v factRank=%d > %d", fk, ok, fr, maxPremRank)
		}
	}
	for _, a := range e.derivAttrs(d) {
		if !e.hasActiveAttr(a) {
			return fmt.Sprintf("attr=%+v inactive", a)
		}
	}
	for _, ep := range e.derivEqPairs(d) {
		br, ok := e.forest.bottleneckRank(ep.A, ep.B)
		if !ok || br > maxPremRank {
			return fmt.Sprintf("eqPair=(%d,%d) ok=%v br=%d > %d", ep.A, ep.B, ok, br, maxPremRank)
		}
	}
	for _, gw := range e.derivLatGuards(d) {
		if !e.IsActiveTerm(gw.anchor) {
			return fmt.Sprintf("latGuard anchor=%d inactive", gw.anchor)
		}
		bits := e.latBitsAtRankLe(gw.lat, gw.anchor, maxPremRank, gw.mask)
		if gw.isTransfer {
			act := e.rules[d.ruleIdx].Actions[gw.actionIdx]
			if (act.LatTransfer(bits) & d.headBits) != d.headBits {
				return fmt.Sprintf("latTransfer lat=%d anchor=%d bits=%x headBits=%x", gw.lat, gw.anchor, bits, d.headBits)
			}
		} else if (bits & gw.mask) != gw.mask {
			return fmt.Sprintf("latGuard lat=%d anchor=%d mask=%x bitsAtLe(%d)=%x classLat=%x", gw.lat, gw.anchor, gw.mask, maxPremRank, bits, e.LatticeValue(gw.lat, gw.anchor))
		}
	}
	return "unknown"
}

// CheckInvariants audits MSF optimality, ETT monoid parity, DLL signature buckets,
// derivation rank well-foundedness, and zero dead leaks.
func (e *Engine) CheckInvariants() error {
	if err := e.forest.checkInvariants(); err != nil {
		return fmt.Errorf("connectivity invariant failed: %w", err)
	}
	if err := e.buckets.checkInvariants(
		e.IsActiveTerm,
		e.canonicalSig,
		func(eid EdgeID, u, v RawID) bool {
			if int(eid) >= len(e.forest.edges) {
				return false
			}
			er := &e.forest.edges[eid]
			return er.alive && er.kind == edgeCong && ((er.u == u && er.v == v) || (er.u == v && er.v == u))
		},
	); err != nil {
		return fmt.Errorf("bucket invariant failed: %w", err)
	}
	// Verify every live term is active in forest and vice versa, and liveTermCount & termOpClass match.
	actualLive := 0
	for t := RawID(0); int(t) < len(e.termActive); t++ {
		if e.termActive[t] {
			actualLive++
			if !e.forest.isActiveVertex(t) {
				return fmt.Errorf("active term %d missing from forest", t)
			}
			if gotC, wantC := e.termOpClass[t], e.forest.find(t); gotC != wantC {
				return fmt.Errorf("active term %d termOpClass=%d != forest.find=%d", t, gotC, wantC)
			}
		} else {
			if e.forest.isActiveVertex(t) {
				return fmt.Errorf("inactive term %d leaked in forest", t)
			}
			if e.termOpClass[t] != InvalidClass {
				return fmt.Errorf("inactive term %d leaked termOpClass=%d", t, e.termOpClass[t])
			}
		}
	}
	if actualLive != e.liveTermCount {
		return fmt.Errorf("liveTermCount=%d != actual active terms=%d", e.liveTermCount, actualLive)
	}
	// Verify strict well-foundedness of every live congruence edge and rule derivation!
	for eid := EdgeID(0); int(eid) < len(e.forest.edges); eid++ {
		er := &e.forest.edges[eid]
		if !er.alive {
			continue
		}
		switch er.kind {
		case edgeBase:
			if er.rank != 0 {
				return fmt.Errorf("base edge %d has non-zero rank %d", eid, er.rank)
			}
		case edgeCong:
			cr, ok := e.congRank(er.u, er.v)
			if !ok || er.rank < cr {
				return fmt.Errorf("congruence edge %d (%d-%d) rank %d violates well-founded rank %d (ok=%v)", eid, er.u, er.v, er.rank, cr, ok)
			}
		case edgeRule:
			if er.derivID == InvalidDeriv || !e.derivs[er.derivID].alive {
				return fmt.Errorf("rule edge %d has dead/invalid deriv %d", eid, er.derivID)
			}
		}
	}
	for did := DerivID(0); int(did) < len(e.derivs); did++ {
		d := &e.derivs[did]
		if !d.alive {
			continue
		}
		if d.rank == 0 || !e.derivValidAtRank(d, d.rank-1) {
			return fmt.Errorf("live deriv %d (rule=%d rank=%d) fails strict well-foundedness at rank-1: %s", did, d.ruleIdx, d.rank, e.diagnoseDerivFailure(d, d.rank-1))
		}
	}
	// Verify quotIndex & quotByCol parity with factRank!
	for fk := range e.factRank {
		ck, ok := e.canonicalizeFact(fk)
		if !ok {
			return fmt.Errorf("active fact %+v cannot canonicalize", fk)
		}
		if e.factCanonKey[fk] != ck {
			return fmt.Errorf("stale factCanonKey for %+v: stored=%+v actual=%+v", fk, e.factCanonKey[fk], ck)
		}
		if _, inQ := e.quotIndex[fk.Rel][ck][fk]; !inQ {
			return fmt.Errorf("active fact %+v missing from quotIndex", fk)
		}
		for col := uint8(0); col < ck.Arity; col++ {
			rck := packRelColKey(ck.Rel, col, ck.Args[col])
			if _, inCol := e.quotByCol[rck][ck]; !inCol {
				return fmt.Errorf("canonical fact %+v missing from quotByCol[%x]", ck, rck)
			}
		}
	}
	for rck, cks := range e.quotByCol {
		rel := RelID(rck >> 40)
		for ck := range cks {
			if len(e.quotIndex[rel][ck]) == 0 {
				return fmt.Errorf("stale canonical fact %+v in quotByCol[%x]", ck, rck)
			}
		}
	}
	return nil
}
