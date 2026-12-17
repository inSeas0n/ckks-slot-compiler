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

func packTermLatKey(term RawID, lat LatID) uint64 {
	return (uint64(lat) << 32) | uint64(term)
}

type relTagKey struct {
	relArity uint32 // (uint32(rel) << 8) | uint32(arity)
	tag      uint32
}

func makeRelTagKey(rel RelID, arity uint8, tag uint32) relTagKey {
	return relTagKey{
		relArity: (uint32(rel) << 8) | uint32(arity),
		tag:      tag,
	}
}

type relTagEntry struct {
	only  canonFactKey
	count uint32
	valid bool
	_     [3]byte
}

type attrValSet struct {
	val0  uint32
	count uint32 // 0 = empty, 1 = only val0, >1 = see activeAttrsOverflow[k]
}

type baseLatSet struct {
	bits0 uint64
	count uint32 // 0 = empty, 1 = only bits0, >1 = see baseLatOverflow[k]
	_     uint32
}

type ruleCompileInfo struct {
	gateAtomMask  uint64 // AtomRel atoms with MatchTag==true, distinct vars unused elsewhere in Body/Actions
	canWCOJ       bool
	hasAttrNotEq  bool
	latTransUnbnd bool
	_             [5]byte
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

type factUseNode struct {
	factPoolIdx uint32 // index into e.derivFactPool for this derivation's premise FactKey
	deriv       DerivID
	prev        uint32 // 1-based prev in fact's DLL (0 = head)
	next        uint32 // 1-based next in fact's DLL (0 = tail)
	derivNext   uint32 // 1-based next in deriv's singly-linked list (0 = end)
}

type vFactNode struct {
	fk   FactKey
	prev uint32 // 1-based prev in vertex's DLL (0 = head)
	next uint32 // 1-based next in vertex's DLL (0 = tail)
}

type factMeta struct {
	canon    canonFactKey
	vNodes   [MaxTermArity]uint32 // 1-based node index in vFactPool per unique arg (0 = dup/unused)
	quotNode uint32               // 1-based node index in quotFactPool (0 = unset)
}

type quotFactNode struct {
	fk   FactKey
	prev uint32 // 1-based prev in canonical bucket DLL (0 = head)
	next uint32 // 1-based next in canonical bucket DLL (0 = tail)
}

type quotColNode struct {
	ck   canonFactKey
	prev uint32 // 1-based prev in quotByCol DLL (0 = head)
	next uint32 // 1-based next in quotByCol DLL (0 = tail)
}

type quotBucket struct {
	head     uint32 // 1-based head in quotFactPool (0 = empty)
	count    uint32
	colNodes [MaxTermArity]uint32 // 1-based node index in quotColPool per col (0 = unused)
}

type colListHead struct {
	head  uint32 // 1-based head in quotColPool (0 = empty)
	count uint32
}

type opClassBucket struct {
	head  RawID
	count uint32
}

type derivRec struct {
	dedupHash uint64
	headBits  uint64

	rank        uint32
	dedupKeyOff uint32
	dedupNext   uint32 // 1-based next DerivID in derivDedupBuckets chain (0 = end)
	termUseHead uint32 // 1-based head index in termUsePool (0 = empty)
	factUseHead uint32 // 1-based head index in factUsePool (0 = empty)
	headPrev    uint32 // 1-based prev DerivID in head-support DLL (0 = head)
	headNext    uint32 // 1-based next DerivID in head-support DLL (0 = tail)
	headID      uint32 // EdgeID (Union) | RawID (Skolem/Lat) | index in derivHeadFacts (Fact)

	termOff uint32
	factOff uint32
	eqOff   uint32
	attrOff uint32
	latOff  uint32

	ruleIdx     uint16
	actionIdx   uint16
	dedupKeyLen uint16
	termLen     uint16
	factLen     uint16
	eqLen       uint16
	attrLen     uint16
	latLen      uint16

	alive        bool
	hasHeadEdge0 bool
	inHeadList   bool
	headKind     ActionKind
	headLat      LatID
	_            [3]byte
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
	cfg      Config
	stats    Stats
	rules    []Rule
	ruleMeta []ruleCompileInfo

	// Global immutable interning tables (preserved across RebuildFromBase).
	terms          []TermKey
	appTermIndex   map[appTermKey]RawID
	constTermIndex map[constTermKey]RawID
	termDepth      []uint32

	// Multi-provenance per-file base EDB store.
	epoch           uint64
	files           map[FileID]*normFile
	baseTermCount   []int // indexed by RawID
	baseUnionCount  map[UnionPair]int
	baseUnionEpoch  map[UnionPair]uint64
	baseFactCount   map[FactKey]int
	baseLatCount    map[LatticeContrib]int
	baseLatSingle   map[uint64]baseLatSet          // noscan inline single-entry per (term, lat)
	baseLatOverflow map[uint64]map[uint64]struct{} // lazy overflow only when >1 distinct bitmasks on (term, lat)
	baseAttrCount   map[NodeAttr]int

	// Live runtime state (reconstructed cleanly on RebuildFromBase).
	forest         *connForest
	buckets        *bucketStore
	baseUnionEdge  map[UnionPair]EdgeID
	termActive     []bool
	termRank       []uint32
	liveTermCount  int
	termSkolemHead []uint32 // indexed by RawID (1-based DerivID head into derivs via headPrev/headNext)
	activeTermByOp map[OpID]map[RawID]struct{}
	termOpClass    []ClassID // indexed by RawID; InvalidClass when unset
	opClassPrev    []RawID   // intrusive DLL prev inside termsByOpClass bucket (InvalidRaw = head)
	opClassNext    []RawID   // intrusive DLL next inside termsByOpClass bucket (InvalidRaw = tail)
	termsByOpClass map[uint64]opClassBucket

	activeAttrsByTK     map[uint64]attrValSet          // noscan inline single-entry per (term, key)
	activeAttrsOverflow map[uint64]map[uint32]struct{} // lazy overflow only when >1 distinct vals on (term, key)
	activeAttrTerms     map[uint64]map[RawID]struct{}

	factRank        map[packedFactKey]uint32
	factSupportHead map[packedFactKey]uint32 // 1-based DerivID head into derivs via headPrev/headNext
	factMeta        map[packedFactKey]factMeta
	quotIndex       map[RelID]map[canonFactKey]quotBucket
	quotByCol       map[uint64]colListHead
	quotTagInfo     map[relTagKey]relTagEntry // noscan O(1) index for tagged/0-arity canonical buckets
	quotFactPool    []quotFactNode            // index 0 = nil sentinel
	quotFactFree    uint32                    // 1-based free-list head (threaded via next)
	quotColPool     []quotColNode             // index 0 = nil sentinel
	quotColFree     uint32                    // 1-based free-list head (threaded via next)
	vFactPool       []vFactNode               // index 0 = nil sentinel
	vFactFree       uint32                    // 1-based free-list head (threaded via next)
	vFactHead       []uint32                  // indexed by RawID (1-based head in vFactPool)
	vFactCount      []uint32                  // indexed by RawID

	vertexDerLatHead [][MaxLattices]uint32 // indexed by RawID (1-based DerivID head into derivs)

	derivs            []derivRec
	derivHeadFacts    []FactKey            // indexed by derivRec.headID for ActionFact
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
	factUsePool       []factUseNode            // index 0 = nil sentinel
	factUseFree       uint32                   // 1-based free-list head (threaded via next)
	factUseHead       map[packedFactKey]uint32 // 1-based head in factUsePool
	attrDerivUses     map[NodeAttr]map[DerivID]struct{}
	latWatchers       [MaxLattices]map[ClassID]map[DerivID]struct{}

	// Phase-3 saturation worklists & reusable scratch state (zero-alloc incremental semi-naive).
	pendingUnions  []EdgeID
	deltaFacts     map[packedFactKey]struct{}
	deltaTermList  []RawID
	deltaTermMark  []uint32 // indexed by RawID (stamp-deduplicated deltaTerms)
	deltaTermStamp uint32
	deltaClasses   map[ClassID]struct{}
	deltaAttrs     map[NodeAttr]struct{}
	matchScratch   matchState
	deltaScratch   semiNaiveDelta
	wcoj           wcojCache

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

	// Bounded pool for short-lived small set maps churned during splits, merges, and rebuilds.
	derivSetPool []map[DerivID]struct{}
}

const maxSmallMapPool = 4096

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
		appTermIndex:   make(map[appTermKey]RawID),
		constTermIndex: make(map[constTermKey]RawID),
		files:          make(map[FileID]*normFile),
		baseUnionCount: make(map[UnionPair]int),
		baseUnionEpoch: make(map[UnionPair]uint64),
		baseFactCount:  make(map[FactKey]int),
		baseLatCount:   make(map[LatticeContrib]int),
		baseLatSingle:  make(map[uint64]baseLatSet),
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

	if cap(e.termSkolemHead) >= n {
		e.termSkolemHead = e.termSkolemHead[:n]
		clear(e.termSkolemHead)
	} else {
		e.termSkolemHead = make([]uint32, n)
	}
	if e.activeTermByOp == nil {
		e.activeTermByOp = make(map[OpID]map[RawID]struct{})
	} else {
		clear(e.activeTermByOp)
	}
	if cap(e.termOpClass) >= n {
		e.termOpClass = e.termOpClass[:n]
		e.opClassPrev = e.opClassPrev[:n]
		e.opClassNext = e.opClassNext[:n]
	} else {
		e.termOpClass = make([]ClassID, n)
		e.opClassPrev = make([]RawID, n)
		e.opClassNext = make([]RawID, n)
	}
	for i := range e.termOpClass {
		e.termOpClass[i] = InvalidClass
		e.opClassPrev[i] = InvalidRaw
		e.opClassNext[i] = InvalidRaw
	}
	if e.termsByOpClass == nil {
		e.termsByOpClass = make(map[uint64]opClassBucket)
	} else {
		clear(e.termsByOpClass)
	}

	if e.activeAttrsByTK == nil {
		e.activeAttrsByTK = make(map[uint64]attrValSet)
	} else {
		clear(e.activeAttrsByTK)
	}
	if e.activeAttrsOverflow != nil {
		clear(e.activeAttrsOverflow)
	}
	if e.activeAttrTerms == nil {
		e.activeAttrTerms = make(map[uint64]map[RawID]struct{})
	} else {
		clear(e.activeAttrTerms)
	}

	if e.factRank == nil {
		e.factRank = make(map[packedFactKey]uint32)
	} else {
		clear(e.factRank)
	}
	if e.factSupportHead == nil {
		e.factSupportHead = make(map[packedFactKey]uint32)
	} else {
		clear(e.factSupportHead)
	}
	if e.factMeta == nil {
		e.factMeta = make(map[packedFactKey]factMeta)
	} else {
		clear(e.factMeta)
	}
	if e.quotIndex == nil {
		e.quotIndex = make(map[RelID]map[canonFactKey]quotBucket)
	} else {
		for _, byRel := range e.quotIndex {
			clear(byRel)
		}
	}
	if e.quotByCol == nil {
		e.quotByCol = make(map[uint64]colListHead)
	} else {
		clear(e.quotByCol)
	}
	if e.quotTagInfo == nil {
		e.quotTagInfo = make(map[relTagKey]relTagEntry)
	} else {
		clear(e.quotTagInfo)
	}
	e.quotFactPool = append(e.quotFactPool[:0], quotFactNode{}) // index 0 = nil sentinel
	e.quotFactFree = 0
	e.quotColPool = append(e.quotColPool[:0], quotColNode{}) // index 0 = nil sentinel
	e.quotColFree = 0
	e.wcoj.reset()
	e.vFactPool = append(e.vFactPool[:0], vFactNode{}) // index 0 = nil sentinel
	e.vFactFree = 0
	if cap(e.vFactHead) >= n {
		e.vFactHead = e.vFactHead[:n]
		clear(e.vFactHead)
		e.vFactCount = e.vFactCount[:n]
		clear(e.vFactCount)
	} else {
		e.vFactHead = make([]uint32, n)
		e.vFactCount = make([]uint32, n)
	}

	if cap(e.vertexDerLatHead) >= n {
		e.vertexDerLatHead = e.vertexDerLatHead[:n]
		clear(e.vertexDerLatHead)
	} else {
		e.vertexDerLatHead = make([][MaxLattices]uint32, n)
	}

	e.derivs = e.derivs[:0]
	e.derivHeadFacts = e.derivHeadFacts[:0]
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
	e.factUsePool = append(e.factUsePool[:0], factUseNode{}) // index 0 = nil sentinel
	e.factUseFree = 0
	if e.factUseHead == nil {
		e.factUseHead = make(map[packedFactKey]uint32)
	} else {
		clear(e.factUseHead)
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
		e.deltaFacts = make(map[packedFactKey]struct{})
	} else {
		clear(e.deltaFacts)
	}
	e.deltaTermList = e.deltaTermList[:0]
	if cap(e.deltaTermMark) >= n {
		e.deltaTermMark = e.deltaTermMark[:n]
		clear(e.deltaTermMark)
	} else {
		e.deltaTermMark = make([]uint32, n)
	}
	e.deltaTermStamp = 1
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
		e.opClassPrev = growSlice(e.opClassPrev, need)
		e.opClassNext = growSlice(e.opClassNext, need)
		for i := oldAct; i < need; i++ {
			e.termOpClass[i] = InvalidClass
			e.opClassPrev[i] = InvalidRaw
			e.opClassNext[i] = InvalidRaw
		}
		e.termSkolemHead = growSlice(e.termSkolemHead, need)
		e.vFactHead = growSlice(e.vFactHead, need)
		e.vFactCount = growSlice(e.vFactCount, need)
		e.vertexDerLatHead = growSlice(e.vertexDerLatHead, need)
		e.termUseHead = growSlice(e.termUseHead, need)
		e.termUseCount = growSlice(e.termUseCount, need)
		e.termUseMark = growSlice(e.termUseMark, need)
		e.deltaTermMark = growSlice(e.deltaTermMark, need)
		e.scratchSeen = growSlice(e.scratchSeen, need)
	}
	if need > len(e.baseTermCount) {
		e.baseTermCount = growSlice(e.baseTermCount, need)
	}
	e.buckets.ensureTerm(id)
	e.forest.ensureVertCapacity(id)
}

func bodyAtomVarsMask(a BodyAtom) uint16 {
	var m uint16
	switch a.Kind {
	case AtomRel:
		for c := uint8(0); c < a.Arity; c++ {
			m |= 1 << a.Vars[c]
		}
	case AtomTerm:
		for c := uint8(0); c <= a.Arity; c++ {
			m |= 1 << a.Vars[c]
		}
	case AtomEq, AtomAttrNotEq:
		m |= (1 << a.Vars[0]) | (1 << a.Vars[1])
	case AtomLatGuard, AtomAttrEq:
		m |= 1 << a.Vars[0]
	}
	return m
}

func actionVarsMask(act HeadAction) uint16 {
	var m uint16
	switch act.Kind {
	case ActionSkolem:
		for c := uint8(0); c <= act.Arity; c++ {
			m |= 1 << act.Vars[c]
		}
	case ActionUnion:
		m |= (1 << act.Vars[0]) | (1 << act.Vars[1])
	case ActionFact:
		for c := uint8(0); c < act.Arity; c++ {
			m |= 1 << act.Vars[c]
		}
	case ActionLat:
		m |= 1 << act.Vars[0]
		if act.LatTransfer != nil {
			m |= 1 << act.SrcVar
		}
	}
	return m
}

// AddRule registers a monotone Stratum-0 rule and saturates any existing state against it.
func (e *Engine) AddRule(r Rule) {
	e.rules = append(e.rules, r)
	var meta ruleCompileInfo
	multiRel := 0
	var actVars uint16
	for _, act := range r.Actions {
		actVars |= actionVarsMask(act)
	}
	for i, a := range r.Body {
		if a.Kind == AtomRel && a.Arity >= 2 {
			multiRel++
		}
		if a.Kind == AtomAttrNotEq {
			meta.hasAttrNotEq = true
		}
		if i < 64 && a.Kind == AtomRel && a.MatchTag && (a.Tag != 0 || a.Arity == 0) {
			// Check pairwise-distinct atom vars and verify none appear in any other atom or action.
			distinct := true
			var myVars uint16
			for c := uint8(0); c < a.Arity; c++ {
				bit := uint16(1) << a.Vars[c]
				if (myVars & bit) != 0 {
					distinct = false
					break
				}
				myVars |= bit
			}
			if distinct && (myVars&actVars) == 0 {
				var otherVars uint16
				for j, b := range r.Body {
					if j != i {
						otherVars |= bodyAtomVarsMask(b)
					}
				}
				if (myVars & otherVars) == 0 {
					meta.gateAtomMask |= 1 << uint(i)
				}
			}
		}
	}
	var nonGateVars uint16
	for i, a := range r.Body {
		if i >= 64 || (meta.gateAtomMask&(1<<uint(i))) == 0 {
			nonGateVars |= bodyAtomVarsMask(a)
		}
	}
	for _, act := range r.Actions {
		if act.Kind == ActionLat && act.LatTransfer != nil && (nonGateVars&(1<<act.SrcVar)) == 0 {
			meta.latTransUnbnd = true
			break
		}
	}
	meta.canWCOJ = multiRel >= 2
	e.ruleMeta = append(e.ruleMeta, meta)
	if e.liveTermCount > 0 {
		e.seedAllToDelta()
		e.saturatePhase3()
	}
}

// LookupConst looks up an already-interned Arity==0 constant/entity term without mutating the engine.
func (e *Engine) LookupConst(op OpID, key string) (RawID, bool) {
	if key == "" {
		if id, ok := e.appTermIndex[appTermKey{OpArity: packOpArity(op, 0)}]; ok {
			return id, true
		}
		return InvalidRaw, false
	}
	if id, ok := e.constTermIndex[constTermKey{Op: op, Key: key}]; ok {
		return id, true
	}
	return InvalidRaw, false
}

// InternConst interns an Arity==0 content-anchored constant/entity term.
func (e *Engine) InternConst(op OpID, key string) RawID {
	if key == "" {
		return e.InternApp(op)
	}
	ck := constTermKey{Op: op, Key: key}
	if id, ok := e.constTermIndex[ck]; ok {
		return id
	}
	tk := TermKey{Op: op, Arity: 0, ConstKey: key}
	id := RawID(len(e.terms))
	e.terms = append(e.terms, tk)
	e.termDepth = append(e.termDepth, 0)
	e.constTermIndex[ck] = id
	e.ensureTermSlots(id)
	return id
}

// InternApp interns an Arity>=0 function application e-node over original base/Skolem child RawIDs.
func (e *Engine) InternApp(op OpID, children ...RawID) RawID {
	if len(children) > MaxTermArity {
		panic(fmt.Sprintf("egglog: InternApp arity %d exceeds MaxTermArity=%d", len(children), MaxTermArity))
	}
	ak := appTermKey{OpArity: packOpArity(op, uint8(len(children)))}
	var maxChildDepth uint32
	for i, c := range children {
		ak.Children[i] = c
		if int(c) < len(e.termDepth) && e.termDepth[c] > maxChildDepth {
			maxChildDepth = e.termDepth[c]
		}
	}
	if id, ok := e.appTermIndex[ak]; ok {
		return id
	}
	tk := TermKey{Op: op, Arity: uint8(len(children)), Children: ak.Children}
	id := RawID(len(e.terms))
	e.terms = append(e.terms, tk)
	var depth uint32
	if len(children) > 0 {
		depth = maxChildDepth + 1
	}
	e.termDepth = append(e.termDepth, depth)
	e.appTermIndex[ak] = id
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
	if int(eid) >= len(e.forest.edges) {
		return EdgeProvenance{}, false
	}
	er := &e.forest.edges[eid]
	if !er.alive || er.suspended {
		return EdgeProvenance{}, false
	}
	var (
		kindStr  string
		ruleName string
		axID     string
		op       OpID
		arity    uint8
		ch       []UnionPair
	)
	switch er.kind {
	case edgeBase:
		kindStr = "base"
		ruleName = "base"
		axID = formatBaseAxiomID(er.u, er.v)
	case edgeCong:
		kindStr = "congruence"
		ruleName = "congruence"
		axID = formatCongAxiomID(er.u, er.v)
		tkU := e.terms[er.u]
		tkV := e.terms[er.v]
		op = tkU.Op
		arity = tkU.Arity
		if arity > 0 {
			ch = make([]UnionPair, arity)
			for i := uint8(0); i < arity && i < tkV.Arity && i < MaxTermArity; i++ {
				ch[i] = UnionPair{A: tkU.Children[i], B: tkV.Children[i]}
			}
		}
	case edgeRule:
		kindStr = "rule"
		if er.derivID != InvalidDeriv && int(er.derivID) < len(e.derivs) {
			rIdx := int(e.derivs[er.derivID].ruleIdx)
			if rIdx < len(e.rules) {
				ruleName = e.rules[rIdx].Name
			}
		}
		axID = formatRuleAxiomID(ruleName, er.derivID)
	}
	return EdgeProvenance{
		EdgeID:             eid,
		Kind:               kindStr,
		RuleName:           ruleName,
		Epoch:              er.epoch,
		Rank:               er.rank,
		AxiomID:            axID,
		EndpointA:          er.u,
		EndpointB:          er.v,
		Op:                 op,
		Arity:              arity,
		CongruenceChildren: ch,
	}, true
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
	return byRel[ck].count > 0
}

// QueryFacts returns all live concrete base+derived tuples in relation rel.
func (e *Engine) QueryFacts(rel RelID) []FactKey {
	byRel := e.quotIndex[rel]
	if len(byRel) == 0 {
		return nil
	}
	var out []FactKey
	for _, bucket := range byRel {
		for idx := bucket.head; idx != 0; idx = e.quotFactPool[idx].next {
			out = append(out, e.quotFactPool[idx].fk)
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
	cl := e.quotByCol[packRelColKey(rel, col, cid)]
	if cl.count == 0 {
		return
	}
	byRel := e.quotIndex[rel]
	if len(byRel) == 0 {
		return
	}
	for cIdx := cl.head; cIdx != 0; {
		ck := e.quotColPool[cIdx].ck
		cNext := e.quotColPool[cIdx].next
		b := byRel[ck]
		for fIdx := b.head; fIdx != 0; {
			fk := e.quotFactPool[fIdx].fk
			fNext := e.quotFactPool[fIdx].next
			if !fn(fk) {
				return
			}
			fIdx = fNext
		}
		cIdx = cNext
	}
}

// QueryFactsByCol returns all live concrete base+derived tuples in relation rel
// whose col-th argument belongs to canonical equivalence class cid.
func (e *Engine) QueryFactsByCol(rel RelID, col uint8, cid ClassID) []FactKey {
	if cid == InvalidClass {
		return nil
	}
	cl := e.quotByCol[packRelColKey(rel, col, cid)]
	if cl.count == 0 {
		return nil
	}
	byRel := e.quotIndex[rel]
	if len(byRel) == 0 {
		return nil
	}
	out := make([]FactKey, 0, int(cl.count))
	for cIdx := cl.head; cIdx != 0; cIdx = e.quotColPool[cIdx].next {
		b := byRel[e.quotColPool[cIdx].ck]
		for fIdx := b.head; fIdx != 0; fIdx = e.quotFactPool[fIdx].next {
			out = append(out, e.quotFactPool[fIdx].fk)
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
			if int(d.ruleIdx) < len(e.rules) {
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

	// Re-sync baseLatSingle/baseLatOverflow from baseLatCount cleanly.
	clear(e.baseLatSingle)
	if e.baseLatOverflow != nil {
		clear(e.baseLatOverflow)
	}
	for lc, cnt := range e.baseLatCount {
		if cnt > 0 {
			e.ensureTermSlots(lc.Target)
			e.incBaseLatContrib(lc)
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
	k := packTermLatKey(lc.Target, lc.Lat)
	s := e.baseLatSingle[k]
	if s.count == 0 {
		return
	}
	if s.count == 1 {
		if s.bits0 == lc.Bits {
			delete(e.baseLatSingle, k)
		}
		return
	}
	m := e.baseLatOverflow[k]
	delete(m, lc.Bits)
	switch len(m) {
	case 0:
		delete(e.baseLatOverflow, k)
		delete(e.baseLatSingle, k)
	case 1:
		var only uint64
		for b := range m {
			only = b
		}
		delete(e.baseLatOverflow, k)
		e.baseLatSingle[k] = baseLatSet{bits0: only, count: 1}
	default:
		s.count = uint32(len(m))
		e.baseLatSingle[k] = s
	}
}

func (e *Engine) incBaseLatContrib(lc LatticeContrib) {
	if e.baseLatCount[lc] <= 0 {
		return
	}
	e.ensureTermSlots(lc.Target)
	k := packTermLatKey(lc.Target, lc.Lat)
	s := e.baseLatSingle[k]
	if s.count == 0 {
		e.baseLatSingle[k] = baseLatSet{bits0: lc.Bits, count: 1}
		return
	}
	if s.count == 1 {
		if s.bits0 == lc.Bits {
			return
		}
		if e.baseLatOverflow == nil {
			e.baseLatOverflow = make(map[uint64]map[uint64]struct{})
		}
		e.baseLatOverflow[k] = map[uint64]struct{}{s.bits0: {}, lc.Bits: {}}
		e.baseLatSingle[k] = baseLatSet{count: 2}
		return
	}
	m := e.baseLatOverflow[k]
	if _, exists := m[lc.Bits]; !exists {
		m[lc.Bits] = struct{}{}
		s.count = uint32(len(m))
		e.baseLatSingle[k] = s
	}
}

func (e *Engine) baseLatBits(v RawID, lat LatID) uint64 {
	k := packTermLatKey(v, lat)
	s := e.baseLatSingle[k]
	if s.count == 0 {
		return 0
	}
	if s.count == 1 {
		return s.bits0
	}
	var acc uint64
	for bits := range e.baseLatOverflow[k] {
		acc |= bits
	}
	return acc
}

func (e *Engine) derivedLatBits(v RawID, lat LatID) uint64 {
	if int(v) >= len(e.vertexDerLatHead) {
		return 0
	}
	head := e.vertexDerLatHead[v][lat]
	if head == 0 {
		return 0
	}
	var acc uint64
	for idx := head; idx != 0; idx = e.derivs[idx-1].headNext {
		acc |= e.derivs[idx-1].headBits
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
		e.vFactCount[v] > 0 ||
		e.termUseCount[v] > 0
	e.forest.setVertexActiveUse(v, active)
}

func (e *Engine) addActiveAttr(a NodeAttr) {
	tk := packTermAttrKey(a.Term, a.Key)
	av := e.activeAttrsByTK[tk]
	if av.count == 0 {
		e.activeAttrsByTK[tk] = attrValSet{val0: a.Val, count: 1}
	} else if av.count == 1 {
		if av.val0 != a.Val {
			if e.activeAttrsOverflow == nil {
				e.activeAttrsOverflow = make(map[uint64]map[uint32]struct{})
			}
			e.activeAttrsOverflow[tk] = map[uint32]struct{}{av.val0: {}, a.Val: {}}
			e.activeAttrsByTK[tk] = attrValSet{count: 2}
		}
	} else {
		m := e.activeAttrsOverflow[tk]
		if _, exists := m[a.Val]; !exists {
			m[a.Val] = struct{}{}
			av.count = uint32(len(m))
			e.activeAttrsByTK[tk] = av
		}
	}

	avk := packAttrValKey(a.Key, a.Val)
	if e.activeAttrTerms[avk] == nil {
		e.activeAttrTerms[avk] = make(map[RawID]struct{})
	}
	e.activeAttrTerms[avk][a.Term] = struct{}{}
}

func (e *Engine) removeActiveAttr(a NodeAttr) {
	tk := packTermAttrKey(a.Term, a.Key)
	av := e.activeAttrsByTK[tk]
	if av.count == 1 {
		if av.val0 == a.Val {
			delete(e.activeAttrsByTK, tk)
		}
	} else if av.count > 1 {
		if m := e.activeAttrsOverflow[tk]; m != nil {
			delete(m, a.Val)
			switch len(m) {
			case 0:
				delete(e.activeAttrsOverflow, tk)
				delete(e.activeAttrsByTK, tk)
			case 1:
				var only uint32
				for v := range m {
					only = v
				}
				delete(e.activeAttrsOverflow, tk)
				e.activeAttrsByTK[tk] = attrValSet{val0: only, count: 1}
			default:
				av.count = uint32(len(m))
				e.activeAttrsByTK[tk] = av
			}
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
	tk := packTermAttrKey(a.Term, a.Key)
	av := e.activeAttrsByTK[tk]
	if av.count == 0 {
		return false
	}
	if av.count == 1 {
		return av.val0 == a.Val
	}
	_, ok := e.activeAttrsOverflow[tk][a.Val]
	return ok
}

func (e *Engine) forEachTermAttrVal(term RawID, key uint8, fn func(uint32) bool) {
	tk := packTermAttrKey(term, key)
	av := e.activeAttrsByTK[tk]
	if av.count == 0 {
		return
	}
	if av.count == 1 {
		fn(av.val0)
		return
	}
	for v := range e.activeAttrsOverflow[tk] {
		if !fn(v) {
			return
		}
	}
}

func (e *Engine) canonicalSig(id RawID) (sigKey, bool) {
	if !e.IsActiveTerm(id) {
		return sigKey{}, false
	}
	tk := e.terms[id]
	if tk.Arity == 0 {
		return sigKey{}, false
	}
	sk := makeSigKey(tk.Op, tk.Arity)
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
	ck := makeCanonFactKey(f.Rel, f.Arity, f.Tag)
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
		for idx := e.vertexDerLatHead[z][lat]; idx != 0; idx = e.derivs[idx-1].headNext {
			d := &e.derivs[idx-1]
			if d.alive && d.rank <= maxRank {
				acc |= d.headBits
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
		for idx := e.vertexDerLatHead[cur.v][lat]; idx != 0; idx = e.derivs[idx-1].headNext {
			d := &e.derivs[idx-1]
			if !d.alive {
				continue
			}
			eff := maxU32(cur.br, d.rank)
			for rem := d.headBits & mask; rem != 0; {
				b := trailingZeros64(rem)
				if eff < bitMin[b] {
					bitMin[b] = eff
				}
				rem &= rem - 1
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
		for idx := e.vertexDerLatHead[cur.v][lat]; idx != 0; idx = e.derivs[idx-1].headNext {
			d := &e.derivs[idx-1]
			if !d.alive {
				continue
			}
			eff := maxU32(cur.br, d.rank)
			for rem := d.headBits; rem != 0; {
				b := trailingZeros64(rem)
				if eff < bitMin[b] {
					bitMin[b] = eff
				}
				rem &= rem - 1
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
					pfk := packFactKey(fk)
					if _, active := e.factRank[pfk]; !active {
						continue
					}
					newRank := e.computeMinFactRank(fk)
					if newRank <= r {
						e.factRank[pfk] = newRank
						continue
					}
					affected++
					// Queue every derivation using fk at its derivation rank!
					for idx := e.factUseHead[pfk]; idx != 0; idx = e.factUsePool[idx].next {
						did := e.factUsePool[idx].deriv
						if e.derivs[did].alive {
							dr := maxU32(r, e.derivs[did].rank)
							rq.bucket(dr).checkDerivs = append(rq.bucket(dr).checkDerivs, did)
						}
					}
					if newRank == infRank {
						e.removeActiveFact(fk, true)
					} else {
						e.factRank[pfk] = newRank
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
	for idx := e.termSkolemHead[t]; idx != 0; idx = e.derivs[idx-1].headNext {
		d := &e.derivs[idx-1]
		if d.alive && d.rank < best {
			best = d.rank
		}
	}
	return best
}

func (e *Engine) computeMinFactRank(fk FactKey) uint32 {
	if e.baseFactCount[fk] > 0 {
		return 0
	}
	best := infRank
	for idx := e.factSupportHead[packFactKey(fk)]; idx != 0; idx = e.derivs[idx-1].headNext {
		d := &e.derivs[idx-1]
		if d.alive && d.rank < best {
			best = d.rank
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
		fr, ok := e.factRank[packFactKey(fk)]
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
	if bucket.count == 0 {
		return false
	}
	var addedEqBuf [MaxTermArity]UnionPair
	for idx := bucket.head; idx != 0; idx = e.quotFactPool[idx].next {
		cand := e.quotFactPool[idx].fk
		if cand == oldFK {
			continue
		}
		fr, active := e.factRank[packFactKey(cand)]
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
		d.eqLen = uint16(len(addedEq))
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
		pfk := packFactKey(fk)
		if _, active := e.factRank[pfk]; active {
			e.deltaFacts[pfk] = struct{}{}
		}
	}
	for _, t := range e.derivTerms(d) {
		if e.IsActiveTerm(t) {
			e.markDeltaTerm(t)
		}
	}

	switch d.headKind {
	case ActionUnion:
		headEdge0 := EdgeID(d.headID)
		if d.hasHeadEdge0 && headEdge0 != InvalidEdge && e.forest.edges[headEdge0].alive {
			er := &e.forest.edges[headEdge0]
			targetR := maxU32(curRank, er.rank)
			rq.bucket(targetR).deadEdges = append(rq.bucket(targetR).deadEdges, headEdge0)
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
		headFact := e.derivHeadFacts[d.headID]
		e.unlinkFactSupport(packFactKey(headFact), did)
		rq.bucket(curRank).deadFacts = append(rq.bucket(curRank).deadFacts, headFact)
	case ActionLat:
		headTarget := RawID(d.headID)
		cid := e.forest.find(headTarget)
		e.unlinkVertexDerLat(headTarget, d.headLat, did)
		e.syncVertexLatToForest(headTarget, d.headLat)
		if cid != InvalidClass {
			e.deltaClasses[cid] = struct{}{}
		}
		rq.bucket(curRank).latDrops = append(rq.bucket(curRank).latDrops, latDropItem{v: headTarget, cid: cid, lat: d.headLat})
	case ActionSkolem:
		headTerm := RawID(d.headID)
		e.unlinkTermSkolem(headTerm, did)
		rq.bucket(curRank).deadTerms = append(rq.bucket(curRank).deadTerms, headTerm)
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
	if e.termOpClass[t] != InvalidClass {
		e.removeTermOpClass(t)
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
	if int(t) < len(e.buckets.parentHead) {
		for idx := e.buckets.parentHead[t]; idx != 0; idx = e.buckets.parentPool[idx].next {
			p := e.buckets.parentPool[idx].parent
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
	for idx := e.vFactHead[t]; idx != 0; idx = e.vFactPool[idx].next {
		fk := e.vFactPool[idx].fk
		fr := e.factRank[packFactKey(fk)]
		rq.bucket(maxU32(r, fr)).deadFacts = append(rq.bucket(maxU32(r, fr)).deadFacts, fk)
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
		for idx := e.vertexDerLatHead[t][lat]; idx != 0; {
			d := &e.derivs[idx-1]
			next := d.headNext
			d.headPrev = 0
			d.headNext = 0
			d.inHeadList = false
			idx = next
		}
		e.vertexDerLatHead[t][lat] = 0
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
		e.markDeltaTerm(v)

		if int(v) < len(e.buckets.parentHead) {
			for idx := e.buckets.parentHead[v]; idx != 0; idx = e.buckets.parentPool[idx].next {
				p := e.buckets.parentPool[idx].parent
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
		if e.vFactHead[v] != 0 {
			if dirtyFacts == nil {
				if e.dirtyFactsScratch == nil {
					e.dirtyFactsScratch = make(map[FactKey]struct{}, int(e.vFactCount[v]))
				}
				dirtyFacts = e.dirtyFactsScratch
			}
			for idx := e.vFactHead[v]; idx != 0; idx = e.vFactPool[idx].next {
				dirtyFacts[e.vFactPool[idx].fk] = struct{}{}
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
		e.markDeltaTerm(p)
	}

	// 4. Re-key dirty facts in quotIndex (CE-13: seed surviving cLarge bucket witness AND fresh cSmall fact!).
	if len(dirtyFacts) > 0 {
		for fk := range dirtyFacts {
			oldCK := e.factMeta[packFactKey(fk)].canon
			newCK, ok := e.canonicalizeFact(fk)
			if !ok || newCK == oldCK {
				continue
			}
			e.moveFactCanonKey(fk, oldCK, newCK)
			e.deltaFacts[packFactKey(fk)] = struct{}{}
			// CE-13: If oldCK still holds a surviving concrete fact in cLarge, seed one witness into Phase 3!
			if rem := e.quotIndex[fk.Rel][oldCK]; rem.count > 0 {
				e.deltaFacts[packFactKey(e.quotFactPool[rem.head].fk)] = struct{}{}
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
			e.markDeltaTerm(t)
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
		pfk := packFactKey(fk)
		if _, active := e.factRank[pfk]; active {
			e.stats.Phase2FactRescues++
			e.deltaFacts[pfk] = struct{}{}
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
		e.markDeltaTerm(a.Term)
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
	e.markDeltaTerm(t)
}

func (e *Engine) markDeltaTerm(t RawID) {
	if int(t) >= len(e.deltaTermMark) {
		e.deltaTermMark = growSlice(e.deltaTermMark, int(t)+1)
	}
	if e.deltaTermMark[t] == e.deltaTermStamp {
		return
	}
	e.deltaTermMark[t] = e.deltaTermStamp
	e.deltaTermList = append(e.deltaTermList, t)
}

func appendUniqueRaw(dst []RawID, v RawID) []RawID {
	for _, x := range dst {
		if x == v {
			return dst
		}
	}
	return append(dst, v)
}

func (e *Engine) setTermOpClass(t RawID, cid ClassID) {
	op := e.terms[t].Op
	e.termOpClass[t] = cid
	k := packOpClassKey(op, cid)
	b, ok := e.termsByOpClass[k]
	if !ok {
		e.opClassPrev[t] = InvalidRaw
		e.opClassNext[t] = InvalidRaw
		e.termsByOpClass[k] = opClassBucket{head: t, count: 1}
	} else {
		oldHead := b.head
		e.opClassPrev[t] = InvalidRaw
		e.opClassNext[t] = oldHead
		if oldHead != InvalidRaw {
			e.opClassPrev[oldHead] = t
		}
		b.head = t
		b.count++
		e.termsByOpClass[k] = b
	}
	e.wcojOnAddTerm(t)
}

func (e *Engine) removeTermOpClass(t RawID) {
	oldC := e.termOpClass[t]
	if oldC == InvalidClass {
		return
	}
	op := e.terms[t].Op
	k := packOpClassKey(op, oldC)
	if b, ok := e.termsByOpClass[k]; ok {
		prev := e.opClassPrev[t]
		next := e.opClassNext[t]
		if prev != InvalidRaw {
			e.opClassNext[prev] = next
		} else {
			b.head = next
		}
		if next != InvalidRaw {
			e.opClassPrev[next] = prev
		}
		b.count--
		if b.count == 0 {
			delete(e.termsByOpClass, k)
		} else {
			e.termsByOpClass[k] = b
		}
	}
	e.opClassPrev[t] = InvalidRaw
	e.opClassNext[t] = InvalidRaw
	e.termOpClass[t] = InvalidClass
}

func (e *Engine) moveTermOpClass(t RawID, newC ClassID) {
	if oldC := e.termOpClass[t]; oldC != InvalidClass {
		if oldC == newC {
			return
		}
		e.removeTermOpClass(t)
	}
	e.setTermOpClass(t, newC)
}

func (e *Engine) addVertexFactUse(v RawID, fk FactKey) uint32 {
	var idx uint32
	if e.vFactFree != 0 {
		idx = e.vFactFree
		e.vFactFree = e.vFactPool[idx].next
	} else {
		if len(e.vFactPool) == 0 {
			e.vFactPool = append(e.vFactPool, vFactNode{})
		}
		idx = uint32(len(e.vFactPool))
		e.vFactPool = append(e.vFactPool, vFactNode{})
	}
	oldHead := e.vFactHead[v]
	e.vFactPool[idx] = vFactNode{fk: fk, prev: 0, next: oldHead}
	if oldHead != 0 {
		e.vFactPool[oldHead].prev = idx
	}
	e.vFactHead[v] = idx
	e.vFactCount[v]++
	return idx
}

func (e *Engine) removeVertexFactUse(v RawID, idx uint32) {
	n := &e.vFactPool[idx]
	prev, next := n.prev, n.next
	if prev != 0 {
		e.vFactPool[prev].next = next
	} else {
		e.vFactHead[v] = next
	}
	if next != 0 {
		e.vFactPool[next].prev = prev
	}
	e.vFactCount[v]--
	e.vFactPool[idx] = vFactNode{next: e.vFactFree}
	e.vFactFree = idx
}

func (e *Engine) activateFact(fk FactKey, rank uint32) bool {
	pfk := packFactKey(fk)
	if oldR, exists := e.factRank[pfk]; exists {
		if rank < oldR {
			e.factRank[pfk] = rank
		}
		return false
	}
	ck, ok := e.canonicalizeFact(fk)
	if !ok {
		return false
	}
	e.factRank[pfk] = rank
	meta := factMeta{canon: ck}
	for i := uint8(0); i < fk.Arity; i++ {
		v := fk.Args[i]
		dup := false
		for j := uint8(0); j < i; j++ {
			if fk.Args[j] == v {
				dup = true
				break
			}
		}
		if dup {
			continue
		}
		meta.vNodes[i] = e.addVertexFactUse(v, fk)
		e.syncVertexActiveUse(v)
	}
	meta.quotNode = e.insertFactQuotIndex(fk, ck)
	e.factMeta[pfk] = meta
	e.deltaFacts[pfk] = struct{}{}
	return true
}

func (e *Engine) removeActiveFact(fk FactKey, seedSurvivor bool) {
	pfk := packFactKey(fk)
	meta, exists := e.factMeta[pfk]
	if !exists {
		return
	}
	delete(e.factRank, pfk)
	delete(e.factMeta, pfk)
	e.removeFactQuotIndex(fk, meta.canon, meta.quotNode)
	for i := uint8(0); i < fk.Arity; i++ {
		if meta.vNodes[i] != 0 {
			v := fk.Args[i]
			e.removeVertexFactUse(v, meta.vNodes[i])
			e.syncVertexActiveUse(v)
		}
	}
	if seedSurvivor {
		if rem := e.quotIndex[fk.Rel][meta.canon]; rem.count > 0 {
			e.deltaFacts[packFactKey(e.quotFactPool[rem.head].fk)] = struct{}{}
		}
	}
}

func (e *Engine) allocQuotFactNode(fk FactKey, next uint32) uint32 {
	var idx uint32
	if e.quotFactFree != 0 {
		idx = e.quotFactFree
		e.quotFactFree = e.quotFactPool[idx].next
		e.quotFactPool[idx] = quotFactNode{fk: fk, next: next}
	} else {
		idx = uint32(len(e.quotFactPool))
		e.quotFactPool = append(e.quotFactPool, quotFactNode{fk: fk, next: next})
	}
	return idx
}

func (e *Engine) allocQuotColNode(ck canonFactKey, next uint32) uint32 {
	var idx uint32
	if e.quotColFree != 0 {
		idx = e.quotColFree
		e.quotColFree = e.quotColPool[idx].next
		e.quotColPool[idx] = quotColNode{ck: ck, next: next}
	} else {
		idx = uint32(len(e.quotColPool))
		e.quotColPool = append(e.quotColPool, quotColNode{ck: ck, next: next})
	}
	return idx
}

func (e *Engine) insertFactQuotIndex(fk FactKey, ck canonFactKey) uint32 {
	byRel := e.quotIndex[fk.Rel]
	if byRel == nil {
		byRel = make(map[canonFactKey]quotBucket)
		e.quotIndex[fk.Rel] = byRel
	}
	b, exists := byRel[ck]
	if !exists {
		nodeIdx := e.allocQuotFactNode(fk, 0)
		b = quotBucket{head: nodeIdx, count: 1}
		ckRel := ck.rel()
		ckArity := ck.arity()
		for col := uint8(0); col < ckArity; col++ {
			rck := packRelColKey(ckRel, col, ck.Args[col])
			cl := e.quotByCol[rck]
			cIdx := e.allocQuotColNode(ck, cl.head)
			if cl.head != 0 {
				e.quotColPool[cl.head].prev = cIdx
			}
			cl.head = cIdx
			cl.count++
			e.quotByCol[rck] = cl
			b.colNodes[col] = cIdx
		}
		byRel[ck] = b
		if ck.Tag != 0 || ckArity == 0 {
			rtk := makeRelTagKey(ckRel, ckArity, ck.Tag)
			rt := e.quotTagInfo[rtk]
			rt.count++
			if rt.count == 1 {
				rt.only = ck
				rt.valid = true
			} else {
				rt.valid = false
			}
			e.quotTagInfo[rtk] = rt
		}
		e.wcoj.bumpRel(ckRel)
		return nodeIdx
	}
	oldHead := b.head
	nodeIdx := e.allocQuotFactNode(fk, oldHead)
	if oldHead != 0 {
		e.quotFactPool[oldHead].prev = nodeIdx
	}
	b.head = nodeIdx
	b.count++
	byRel[ck] = b
	return nodeIdx
}

func (e *Engine) removeFactQuotIndex(fk FactKey, ck canonFactKey, qNode uint32) {
	if qNode == 0 {
		return
	}
	byRel := e.quotIndex[fk.Rel]
	if byRel == nil {
		return
	}
	b, exists := byRel[ck]
	if !exists || b.count == 0 {
		return
	}
	n := e.quotFactPool[qNode]
	if n.prev != 0 {
		e.quotFactPool[n.prev].next = n.next
	} else {
		b.head = n.next
	}
	if n.next != 0 {
		e.quotFactPool[n.next].prev = n.prev
	}
	e.quotFactPool[qNode] = quotFactNode{next: e.quotFactFree}
	e.quotFactFree = qNode
	b.count--
	if b.count == 0 {
		delete(byRel, ck)
		ckRel := ck.rel()
		ckArity := ck.arity()
		for col := uint8(0); col < ckArity; col++ {
			cIdx := b.colNodes[col]
			if cIdx == 0 {
				continue
			}
			rck := packRelColKey(ckRel, col, ck.Args[col])
			cl := e.quotByCol[rck]
			cn := e.quotColPool[cIdx]
			if cn.prev != 0 {
				e.quotColPool[cn.prev].next = cn.next
			} else {
				cl.head = cn.next
			}
			if cn.next != 0 {
				e.quotColPool[cn.next].prev = cn.prev
			}
			e.quotColPool[cIdx] = quotColNode{next: e.quotColFree}
			e.quotColFree = cIdx
			cl.count--
			if cl.count == 0 {
				delete(e.quotByCol, rck)
			} else {
				e.quotByCol[rck] = cl
			}
		}
		if ck.Tag != 0 || ckArity == 0 {
			rtk := makeRelTagKey(ckRel, ckArity, ck.Tag)
			rt := e.quotTagInfo[rtk]
			if rt.count <= 1 {
				delete(e.quotTagInfo, rtk)
			} else {
				rt.count--
				rt.valid = false
				e.quotTagInfo[rtk] = rt
			}
		}
		e.wcoj.bumpRel(ckRel)
	} else {
		byRel[ck] = b
	}
}

func (e *Engine) moveFactCanonKey(fk FactKey, oldCK, newCK canonFactKey) {
	pfk := packFactKey(fk)
	meta := e.factMeta[pfk]
	e.removeFactQuotIndex(fk, oldCK, meta.quotNode)
	meta.canon = newCK
	meta.quotNode = e.insertFactQuotIndex(fk, newCK)
	e.factMeta[pfk] = meta
}

// =========================================================================
// PHASE 3: Delta-Driven Semi-Naive Saturation
// =========================================================================

func (e *Engine) seedAllToDelta() {
	for id, active := range e.termActive {
		if active {
			e.markDeltaTerm(RawID(id))
		}
	}
	for pfk := range e.factRank {
		e.deltaFacts[pfk] = struct{}{}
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
	for len(e.pendingUnions) > 0 || len(e.deltaFacts) > 0 || len(e.deltaTermList) > 0 || len(e.deltaClasses) > 0 || len(e.deltaAttrs) > 0 {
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
		if len(e.deltaFacts) == 0 && len(e.deltaTermList) == 0 && len(e.deltaClasses) == 0 && len(e.deltaAttrs) == 0 {
			break
		}
		delta := &e.deltaScratch
		delta.reset()
		if len(e.deltaFacts) > 0 {
			if delta.factsByRel == nil {
				delta.factsByRel = make(map[RelID][]FactKey, 8)
			}
			for pfk := range e.deltaFacts {
				fk := pfk.unpack()
				delta.factsByRel[fk.Rel] = append(delta.factsByRel[fk.Rel], fk)
			}
			if len(e.deltaFacts) > 4096 {
				e.deltaFacts = make(map[packedFactKey]struct{})
			} else {
				clear(e.deltaFacts)
			}
		}
		if len(e.deltaTermList) > 0 {
			if delta.termsByOp == nil {
				delta.termsByOp = make(map[OpID][]RawID, 8)
			}
			for _, t := range e.deltaTermList {
				if e.IsActiveTerm(t) {
					op := e.terms[t].Op
					delta.termsByOp[op] = append(delta.termsByOp[op], t)
				}
			}
			e.deltaTermList = e.deltaTermList[:0]
			e.deltaTermStamp++
			if e.deltaTermStamp == 0 {
				clear(e.deltaTermMark)
				e.deltaTermStamp = 1
			}
		}
		if len(e.deltaClasses) > 0 {
			for cid := range e.deltaClasses {
				delta.classes = append(delta.classes, cid)
			}
			if len(e.deltaClasses) > 4096 {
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
			if len(e.deltaAttrs) > 4096 {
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
		e.markDeltaTerm(v)

		if int(v) < len(e.buckets.parentHead) {
			for idx := e.buckets.parentHead[v]; idx != 0; idx = e.buckets.parentPool[idx].next {
				p := e.buckets.parentPool[idx].parent
				if e.IsActiveTerm(p) && e.scratchSeen[p] != pStamp {
					e.scratchSeen[p] = pStamp
					pList = append(pList, p)
				}
			}
		}
		if e.vFactHead[v] != 0 {
			if dirtyFacts == nil {
				if e.dirtyFactsScratch == nil {
					e.dirtyFactsScratch = make(map[FactKey]struct{}, int(e.vFactCount[v]))
				}
				dirtyFacts = e.dirtyFactsScratch
			}
			for idx := e.vFactHead[v]; idx != 0; idx = e.vFactPool[idx].next {
				dirtyFacts[e.vFactPool[idx].fk] = struct{}{}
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
		e.markDeltaTerm(p)
	}
	e.dirtyParentsBuf = pList[:0]

	// Re-key dirty facts from dropC -> keptC in quotIndex and seed into deltaFacts!
	if len(dirtyFacts) > 0 {
		for fk := range dirtyFacts {
			oldCK := e.factMeta[packFactKey(fk)].canon
			newCK, ok := e.canonicalizeFact(fk)
			if !ok || newCK == oldCK {
				continue
			}
			e.moveFactCanonKey(fk, oldCK, newCK)
			e.deltaFacts[packFactKey(fk)] = struct{}{}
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
	rc := e.ruleMeta[rIdx]
	// O(1) rule-level fail-fast + pre-bind disconnected MatchTag guard atoms (0-arity or
	// existential single-bucket tag guards like RelRuleGroup(tok, Tag)) once per rule firing!
	// Because Phase 3 is strictly monotone (no deletions), verified singleton guard facts remain
	// active for the entire rule firing, avoiding repeated quotIndex scans & extra DFS frames on
	// every delta anchor. Moreover, when a singleton guard fact is itself in delta.factsByRel,
	// anchoring once on it enumerates 100% of current matches in a single pass.
	var gateUsed uint64
	var gateAnchorMask uint64
	var gateFactsBuf [8]FactKey
	gateFacts := gateFactsBuf[:0]
	gateInDelta := false

	// Reuse per-Engine matchScratch (zero heap allocs per rule firing on incremental & full builds).
	ms := &e.matchScratch
	ms.ensureInit()

	for i := range r.Body {
		atom := r.Body[i]
		switch atom.Kind {
		case AtomRel:
			byRel := e.quotIndex[atom.Rel]
			if len(byRel) == 0 {
				return
			}
			if i < 64 && (rc.gateAtomMask&(1<<uint(i))) != 0 {
				rt := e.quotTagInfo[makeRelTagKey(atom.Rel, atom.Arity, atom.Tag)]
				if rt.count == 0 {
					return
				}
				if rt.count == 1 && rt.valid && len(gateFacts) < len(gateFactsBuf) {
					b := byRel[rt.only]
					if b.count == 0 {
						return
					}
					ms.bound = 0
					bestFK, found := e.pickBestFactWitness(atom, ms, b)
					if !found {
						return
					}
					gateUsed |= 1 << uint(i)
					gateFacts = append(gateFacts, bestFK)
					for _, fk := range delta.factsByRel[atom.Rel] {
						if fk.Arity == atom.Arity && fk.Tag == atom.Tag {
							if _, active := e.factRank[packFactKey(fk)]; active {
								gateAnchorMask |= 1 << uint(i)
								if b.count == 1 && fk == bestFK {
									gateInDelta = true
								}
								break
							}
						}
					}
				}
			}
		case AtomTerm:
			if len(e.activeTermByOp[atom.Op]) == 0 {
				return
			}
		}
	}

	if gateInDelta && !rc.hasAttrNotEq && !rc.latTransUnbnd {
		ms.reset()
		ms.facts = append(ms.facts, gateFacts...)
		e.matchDFS(rIdx, gateUsed, ms)
		return
	}

	// Anchor matching on each body atom that matches a delta item!
	for anchorIdx, atom := range r.Body {
		var baseUsed uint64
		if anchorIdx < 64 {
			if (gateUsed & (1 << uint(anchorIdx))) != 0 {
				if (gateAnchorMask & (1 << uint(anchorIdx))) == 0 {
					continue
				}
				ms.reset()
				ms.facts = append(ms.facts, gateFacts...)
				e.matchDFS(rIdx, gateUsed, ms)
				continue
			}
			baseUsed = gateUsed | (1 << uint(anchorIdx))
		} else {
			baseUsed = gateUsed
		}
		switch atom.Kind {
		case AtomRel:
			for _, fk := range delta.factsByRel[atom.Rel] {
				if fk.Arity != atom.Arity {
					continue
				}
				if atom.MatchTag && fk.Tag != atom.Tag {
					continue
				}
				if _, active := e.factRank[packFactKey(fk)]; !active {
					continue
				}
				ms.reset()
				ms.facts = append(ms.facts, gateFacts...)
				if e.bindFactAtom(ms, atom, fk) {
					e.matchDFS(rIdx, baseUsed, ms)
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
				ms.facts = append(ms.facts, gateFacts...)
				if e.bindTermAtom(ms, atom, t) {
					e.matchDFS(rIdx, baseUsed, ms)
				}
			}
		case AtomLatGuard:
			for _, cid := range delta.classes {
				val, rep, ok := e.forest.classLatAndRep(cid, atom.Lat)
				if !ok || (val&atom.Mask) != atom.Mask {
					continue
				}
				ms.reset()
				ms.facts = append(ms.facts, gateFacts...)
				vIdx := atom.Vars[0]
				ms.bound |= 1 << vIdx
				ms.vars[vIdx] = rep
				ms.latGuards = append(ms.latGuards, latGuardWitness{lat: atom.Lat, anchor: rep, mask: atom.Mask})
				e.matchDFS(rIdx, baseUsed, ms)
			}
		case AtomAttrEq:
			for _, a := range delta.attrsByKey[atom.AttrKey] {
				if a.Val != atom.AttrVal || !e.IsActiveTerm(a.Term) {
					continue
				}
				ms.reset()
				ms.facts = append(ms.facts, gateFacts...)
				vIdx := atom.Vars[0]
				ms.bound |= 1 << vIdx
				ms.vars[vIdx] = a.Term
				ms.attrs = append(ms.attrs, a)
				e.matchDFS(rIdx, baseUsed, ms)
			}
		case AtomAttrNotEq:
			for _, a := range delta.attrsByKey[atom.AttrKey] {
				if !e.IsActiveTerm(a.Term) {
					continue
				}
				// Try binding either Vars[0] or Vars[1] to a.Term (other bound by remaining atoms!).
				for side := 0; side < 2; side++ {
					ms.reset()
					ms.facts = append(ms.facts, gateFacts...)
					vIdx := atom.Vars[side]
					ms.bound |= 1 << vIdx
					ms.vars[vIdx] = a.Term
					e.matchDFS(rIdx, gateUsed, ms)
				}
			}
		}
	}

	// Also anchor on deltaClasses for any ActionLat with LatTransfer != nil (handles lattice-only updates!).
	if len(delta.classes) > 0 {
		for _, act := range r.Actions {
			if act.Kind == ActionLat && act.LatTransfer != nil {
				for _, cid := range delta.classes {
					inMask, rep, ok := e.forest.classLatAndRep(cid, act.SrcLat)
					if !ok || act.LatTransfer(inMask) == 0 {
						continue
					}
					ms.reset()
					ms.facts = append(ms.facts, gateFacts...)
					ms.bound |= 1 << act.SrcVar
					ms.vars[act.SrcVar] = rep
					e.matchDFS(rIdx, gateUsed, ms)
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
		if bestScore > 5 && e.ruleMeta[rIdx].canWCOJ && e.tryWCOJJoinVar(rIdx, used, ms) {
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
		av0 := e.activeAttrsByTK[packTermAttrKey(w0, atom.AttrKey)]
		av1 := e.activeAttrsByTK[packTermAttrKey(w1, atom.AttrKey)]
		if av0.count == 1 && av1.count == 1 {
			if av0.val0 != av1.val0 {
				attrLen := len(ms.attrs)
				ms.attrs = append(ms.attrs,
					NodeAttr{Term: w0, Key: atom.AttrKey, Val: av0.val0},
					NodeAttr{Term: w1, Key: atom.AttrKey, Val: av1.val0},
				)
				e.matchDFS(rIdx, nextUsed, ms)
				ms.attrs = ms.attrs[:attrLen]
				return
			}
		} else if av0.count > 0 && av1.count > 0 {
			matched := false
			e.forEachTermAttrVal(w0, atom.AttrKey, func(a0 uint32) bool {
				e.forEachTermAttrVal(w1, atom.AttrKey, func(a1 uint32) bool {
					if a0 != a1 {
						attrLen := len(ms.attrs)
						ms.attrs = append(ms.attrs,
							NodeAttr{Term: w0, Key: atom.AttrKey, Val: a0},
							NodeAttr{Term: w1, Key: atom.AttrKey, Val: a1},
						)
						e.matchDFS(rIdx, nextUsed, ms)
						ms.attrs = ms.attrs[:attrLen]
						matched = true
						return false
					}
					return true
				})
				return !matched
			})
			if matched {
				return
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
			e.forEachTermAttrVal(m, atom.AttrKey, func(v uint32) bool {
				c0 = append(c0, attrCand{m: m, val: v})
				return true
			})
		})
		if len(c0) == 0 {
			return
		}
		e.forest.forEachClassMember(cid1, func(m RawID) {
			e.forEachTermAttrVal(m, atom.AttrKey, func(v uint32) bool {
				c1 = append(c1, attrCand{m: m, val: v})
				return true
			})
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

	visitCanonBucket := func(ck canonFactKey, bucket quotBucket) {
		if ck.arity() != atom.Arity || (atom.MatchTag && ck.Tag != atom.Tag) {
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
		ck := makeCanonFactKey(atom.Rel, 0, atom.Tag)
		if bucket := byRel[ck]; bucket.count > 0 {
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
			ck := makeCanonFactKey(atom.Rel, atom.Arity, atom.Tag)
			for col := uint8(0); col < atom.Arity; col++ {
				cid := e.forest.find(ms.vars[atom.Vars[col]])
				if cid == InvalidClass {
					return
				}
				ck.Args[col] = cid
			}
			if bucket := byRel[ck]; bucket.count > 0 {
				visitCanonBucket(ck, bucket)
			}
			return
		}
	}

	// Pick the narrowest bound column to drive indexed lookup via quotByCol.
	var cands colListHead
	bestCol := -1
	bestLen := uint32(1 << 30)
	for col := uint8(0); col < atom.Arity; col++ {
		vIdx := atom.Vars[col]
		if (ms.bound & (1 << vIdx)) != 0 {
			cid := e.forest.find(ms.vars[vIdx])
			if cid == InvalidClass {
				return
			}
			cl := e.quotByCol[packRelColKey(atom.Rel, col, cid)]
			if cl.count == 0 {
				return
			}
			if cl.count < bestLen {
				bestLen = cl.count
				bestCol = int(col)
				cands = cl
			}
		}
	}

	if bestCol >= 0 {
		for idx := cands.head; idx != 0; {
			ck := e.quotColPool[idx].ck
			next := e.quotColPool[idx].next
			if bucket := byRel[ck]; bucket.count > 0 {
				visitCanonBucket(ck, bucket)
			}
			idx = next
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
		if b, ok := e.termsByOpClass[packOpClassKey(atom.Op, cid)]; ok {
			for t := b.head; t != InvalidRaw; t = e.opClassNext[t] {
				tryTerm(t)
			}
		}
		return
	}
	// If all children are bound (Arity >= 1), look up exact sigBucket!
	// If only a subset of children are bound, use the columnar WCOJ child-class CSR inverted index
	// instead of full-table scanning activeTermByOp[atom.Op].
	if atom.Arity > 0 {
		allChBound := true
		sk := makeSigKey(atom.Op, atom.Arity)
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
		fr, ok := e.factRank[packFactKey(fk)]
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
		fr, ok := e.factRank[packFactKey(fk)]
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
					for i := uint8(0); i < act.Arity; i++ {
						dTerms = appendUniqueRaw(dTerms, ch[i])
					}
					e.updateDerivWitness(existing, derivRank, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
					if derivRank < e.termRank[t] {
						e.termRank[t] = derivRank
					}
				}
			} else {
				dTerms := append(dTermsBuf[:0], extraTerms...)
				for i := uint8(0); i < act.Arity; i++ {
					dTerms = appendUniqueRaw(dTerms, ch[i])
				}
				did := e.allocDerivWithWitness(derivRec{
					alive:     true,
					ruleIdx:   uint16(rIdx),
					actionIdx: uint16(aIdx),
					rank:      derivRank,
					headKind:  ActionSkolem,
					headID:    uint32(t),
				}, kh, kb, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
				e.linkTermSkolem(t, did)
				e.activateTerm(t, derivRank)
			}
			// Bind Vars[0] to the created/activated Skolem term for subsequent actions in the same rule!
			localVars[act.Vars[0]] = t
			localBound |= 1 << act.Vars[0]
			extraTerms = appendUniqueRaw(extraTerms, t)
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
					dTerms = appendUniqueRaw(dTerms, p.A)
					dTerms = appendUniqueRaw(dTerms, p.B)
					e.updateDerivWitness(existing, derivRank, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
					if br, ok := e.forest.bottleneckRank(p.A, p.B); !ok || derivRank < br {
						eid := e.allocRuleEdge(p.A, p.B, derivRank, existing, r.Name)
						ex := &e.derivs[existing]
						if !ex.hasHeadEdge0 {
							ex.headID = uint32(eid)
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
			dTerms = appendUniqueRaw(dTerms, p.A)
			dTerms = appendUniqueRaw(dTerms, p.B)
			did := e.allocDerivWithWitness(derivRec{
				alive:     true,
				ruleIdx:   uint16(rIdx),
				actionIdx: uint16(aIdx),
				rank:      derivRank,
				headKind:  ActionUnion,
			}, kh, kb, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
			eid := e.allocRuleEdge(p.A, p.B, derivRank, did, r.Name)
			e.derivs[did].headID = uint32(eid)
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
					for i := uint8(0); i < act.Arity; i++ {
						dTerms = appendUniqueRaw(dTerms, fk.Args[i])
					}
					e.updateDerivWitness(existing, derivRank, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
					pfk := packFactKey(fk)
					if fr, ok := e.factRank[pfk]; ok && derivRank < fr {
						e.factRank[pfk] = derivRank
					}
				}
				continue
			}
			dTerms := append(dTermsBuf[:0], extraTerms...)
			for i := uint8(0); i < act.Arity; i++ {
				dTerms = appendUniqueRaw(dTerms, fk.Args[i])
			}
			headFactIdx := uint32(len(e.derivHeadFacts))
			e.derivHeadFacts = append(e.derivHeadFacts, fk)
			did := e.allocDerivWithWitness(derivRec{
				alive:     true,
				ruleIdx:   uint16(rIdx),
				actionIdx: uint16(aIdx),
				rank:      derivRank,
				headKind:  ActionFact,
				headID:    headFactIdx,
			}, kh, kb, dTerms, ms.facts, ms.eqPairs, ms.attrs, ms.latGuards)
			e.linkFactSupport(packFactKey(fk), did)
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
					dTerms = appendUniqueRaw(dTerms, target)
					guards := append(guardsBuf[:0], ms.latGuards...)
					if hasTransferGuard {
						guards = append(guards, transferGuard)
					}
					e.updateDerivWitness(existing, derivRank, dTerms, ms.facts, ms.eqPairs, ms.attrs, guards)
				}
				continue
			}
			dTerms := append(dTermsBuf[:0], extraTerms...)
			dTerms = appendUniqueRaw(dTerms, target)
			guards := append(guardsBuf[:0], ms.latGuards...)
			if hasTransferGuard {
				guards = append(guards, transferGuard)
			}
			did := e.allocDerivWithWitness(derivRec{
				alive:     true,
				ruleIdx:   uint16(rIdx),
				actionIdx: uint16(aIdx),
				rank:      derivRank,
				headKind:  ActionLat,
				headLat:   act.Lat,
				headID:    uint32(target),
				headBits:  bits,
			}, kh, kb, dTerms, ms.facts, ms.eqPairs, ms.attrs, guards)
			prevClassLat := e.LatticeValue(act.Lat, target)
			e.linkVertexDerLat(target, act.Lat, did)
			e.syncVertexLatToForest(target, act.Lat)
			if e.LatticeValue(act.Lat, target) != prevClassLat {
				e.deltaClasses[e.forest.find(target)] = struct{}{}
			}
		}
	}
}

func appendFactKeyBytes(buf []byte, fk FactKey) []byte {
	buf = binary.LittleEndian.AppendUint16(buf, uint16(fk.Rel))
	if fk.Tag != 0 {
		buf = append(buf, fk.Arity|0x80)
		buf = binary.LittleEndian.AppendUint32(buf, fk.Tag)
	} else {
		buf = append(buf, fk.Arity)
	}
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
	buf = binary.LittleEndian.AppendUint16(buf, uint16(rIdx))
	buf = binary.LittleEndian.AppendUint16(buf, uint16(aIdx))
	buf = append(buf, uint8(kind))
	switch kind {
	case ActionSkolem:
		buf = binary.LittleEndian.AppendUint32(buf, uint32(id1))
	case ActionUnion:
		buf = binary.LittleEndian.AppendUint32(buf, uint32(id1))
		buf = binary.LittleEndian.AppendUint32(buf, uint32(id2))
	case ActionFact:
		buf = appendFactKeyBytes(buf, fk)
	case ActionLat:
		buf = binary.LittleEndian.AppendUint32(buf, uint32(id1))
		buf = append(buf, uint8(id2))
		buf = binary.LittleEndian.AppendUint64(buf, bits)
	default:
		buf = binary.LittleEndian.AppendUint32(buf, uint32(id1))
		buf = binary.LittleEndian.AppendUint32(buf, uint32(id2))
		buf = appendFactKeyBytes(buf, fk)
		buf = binary.LittleEndian.AppendUint64(buf, bits)
	}
	if e.cfg.SingleWitnessBF {
		buf = binary.LittleEndian.AppendUint32(buf, tag)
		return buf
	}
	buf = append(buf, uint8(len(ms.terms)))
	for _, t := range ms.terms {
		buf = binary.LittleEndian.AppendUint32(buf, uint32(t))
	}
	buf = append(buf, uint8(len(ms.facts)))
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
	return e.derivTermPool[d.termOff : d.termOff+uint32(d.termLen)]
}

func (e *Engine) derivFacts(d *derivRec) []FactKey {
	if d.factLen == 0 {
		return nil
	}
	return e.derivFactPool[d.factOff : d.factOff+uint32(d.factLen)]
}

func (e *Engine) derivEqPairs(d *derivRec) []UnionPair {
	if d.eqLen == 0 {
		return nil
	}
	return e.derivEqPool[d.eqOff : d.eqOff+uint32(d.eqLen)]
}

func (e *Engine) derivAttrs(d *derivRec) []NodeAttr {
	if d.attrLen == 0 {
		return nil
	}
	return e.derivAttrPool[d.attrOff : d.attrOff+uint32(d.attrLen)]
}

func (e *Engine) derivLatGuards(d *derivRec) []latGuardWitness {
	if d.latLen == 0 {
		return nil
	}
	return e.derivLatPool[d.latOff : d.latOff+uint32(d.latLen)]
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
		d.termLen = uint16(len(terms))
		e.derivTermPool = append(e.derivTermPool, terms...)
	} else {
		d.termOff, d.termLen = 0, 0
	}
	if len(facts) > 0 {
		d.factOff = uint32(len(e.derivFactPool))
		d.factLen = uint16(len(facts))
		e.derivFactPool = append(e.derivFactPool, facts...)
	} else {
		d.factOff, d.factLen = 0, 0
	}
	if len(eqPairs) > 0 {
		d.eqOff = uint32(len(e.derivEqPool))
		d.eqLen = uint16(len(eqPairs))
		e.derivEqPool = append(e.derivEqPool, eqPairs...)
	} else {
		d.eqOff, d.eqLen = 0, 0
	}
	if len(attrs) > 0 {
		d.attrOff = uint32(len(e.derivAttrPool))
		d.attrLen = uint16(len(attrs))
		e.derivAttrPool = append(e.derivAttrPool, attrs...)
	} else {
		d.attrOff, d.attrLen = 0, 0
	}
	if len(latGuards) > 0 {
		d.latOff = uint32(len(e.derivLatPool))
		d.latLen = uint16(len(latGuards))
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
			if bytes.Equal(e.derivKeyPool[off:off+uint32(d.dedupKeyLen)], kb) {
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
	d.dedupKeyLen = uint16(len(kb))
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

func (e *Engine) linkTermSkolem(t RawID, did DerivID) {
	idx := uint32(did) + 1
	oldHead := e.termSkolemHead[t]
	d := &e.derivs[did]
	d.headPrev = 0
	d.headNext = oldHead
	d.inHeadList = true
	if oldHead != 0 {
		e.derivs[oldHead-1].headPrev = idx
	}
	e.termSkolemHead[t] = idx
}

func (e *Engine) unlinkTermSkolem(t RawID, did DerivID) {
	d := &e.derivs[did]
	if !d.inHeadList {
		return
	}
	prev, next := d.headPrev, d.headNext
	if prev != 0 {
		e.derivs[prev-1].headNext = next
	} else {
		e.termSkolemHead[t] = next
	}
	if next != 0 {
		e.derivs[next-1].headPrev = prev
	}
	d.headPrev = 0
	d.headNext = 0
	d.inHeadList = false
}

func (e *Engine) linkVertexDerLat(v RawID, lat LatID, did DerivID) {
	idx := uint32(did) + 1
	oldHead := e.vertexDerLatHead[v][lat]
	d := &e.derivs[did]
	d.headPrev = 0
	d.headNext = oldHead
	d.inHeadList = true
	if oldHead != 0 {
		e.derivs[oldHead-1].headPrev = idx
	}
	e.vertexDerLatHead[v][lat] = idx
}

func (e *Engine) unlinkVertexDerLat(v RawID, lat LatID, did DerivID) {
	d := &e.derivs[did]
	if !d.inHeadList {
		return
	}
	prev, next := d.headPrev, d.headNext
	if prev != 0 {
		e.derivs[prev-1].headNext = next
	} else {
		e.vertexDerLatHead[v][lat] = next
	}
	if next != 0 {
		e.derivs[next-1].headPrev = prev
	}
	d.headPrev = 0
	d.headNext = 0
	d.inHeadList = false
}

func (e *Engine) linkFactSupport(pfk packedFactKey, did DerivID) {
	idx := uint32(did) + 1
	oldHead := e.factSupportHead[pfk]
	d := &e.derivs[did]
	d.headPrev = 0
	d.headNext = oldHead
	d.inHeadList = true
	if oldHead != 0 {
		e.derivs[oldHead-1].headPrev = idx
	}
	e.factSupportHead[pfk] = idx
}

func (e *Engine) unlinkFactSupport(pfk packedFactKey, did DerivID) {
	d := &e.derivs[did]
	if !d.inHeadList {
		return
	}
	prev, next := d.headPrev, d.headNext
	if prev != 0 {
		e.derivs[prev-1].headNext = next
	} else if next == 0 {
		delete(e.factSupportHead, pfk)
	} else {
		e.factSupportHead[pfk] = next
	}
	if next != 0 {
		e.derivs[next-1].headPrev = prev
	}
	d.headPrev = 0
	d.headNext = 0
	d.inHeadList = false
}

func (e *Engine) addFactUse(pfk packedFactKey, factPoolIdx uint32, did DerivID) {
	var idx uint32
	if e.factUseFree != 0 {
		idx = e.factUseFree
		e.factUseFree = e.factUsePool[idx].next
	} else {
		if len(e.factUsePool) == 0 {
			e.factUsePool = append(e.factUsePool, factUseNode{})
		}
		idx = uint32(len(e.factUsePool))
		e.factUsePool = append(e.factUsePool, factUseNode{})
	}
	oldHead := e.factUseHead[pfk]
	d := &e.derivs[did]
	e.factUsePool[idx] = factUseNode{
		factPoolIdx: factPoolIdx,
		deriv:       did,
		prev:        0,
		next:        oldHead,
		derivNext:   d.factUseHead,
	}
	if oldHead != 0 {
		e.factUsePool[oldHead].prev = idx
	}
	e.factUseHead[pfk] = idx
	d.factUseHead = idx
}

func (e *Engine) unindexFactUses(did DerivID) {
	d := &e.derivs[did]
	for idx := d.factUseHead; idx != 0; {
		n := &e.factUsePool[idx]
		nextDeriv := n.derivNext
		pfk := packFactKey(e.derivFactPool[n.factPoolIdx])
		prev, next := n.prev, n.next
		if prev != 0 {
			e.factUsePool[prev].next = next
		} else if next == 0 {
			delete(e.factUseHead, pfk)
		} else {
			e.factUseHead[pfk] = next
		}
		if next != 0 {
			e.factUsePool[next].prev = prev
		}
		e.factUsePool[idx] = factUseNode{next: e.factUseFree}
		e.factUseFree = idx
		idx = nextDeriv
	}
	d.factUseHead = 0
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
	factOff := d.factOff
	factLen := uint32(d.factLen)
	for i := uint32(0); i < factLen; i++ {
		fk := e.derivFactPool[factOff+i]
		dup := false
		for j := uint32(0); j < i; j++ {
			if e.derivFactPool[factOff+j] == fk {
				dup = true
				break
			}
		}
		if !dup {
			e.addFactUse(packFactKey(fk), factOff+i, did)
		}
		for a := uint8(0); a < fk.Arity; a++ {
			e.addTermUse(fk.Args[a], did, stamp)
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
	e.unindexFactUses(did)
	d := &e.derivs[did]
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
		fr, ok := e.factRank[packFactKey(fk)]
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
	for pfk := range e.factRank {
		fk := pfk.unpack()
		ck, ok := e.canonicalizeFact(fk)
		if !ok {
			return fmt.Errorf("active fact %+v cannot canonicalize", fk)
		}
		meta := e.factMeta[pfk]
		if meta.canon != ck {
			return fmt.Errorf("stale factCanonKey for %+v: stored=%+v actual=%+v", fk, meta.canon, ck)
		}
		b := e.quotIndex[fk.Rel][ck]
		inQ := false
		for idx := b.head; idx != 0; idx = e.quotFactPool[idx].next {
			if idx == meta.quotNode && e.quotFactPool[idx].fk == fk {
				inQ = true
				break
			}
		}
		if !inQ {
			return fmt.Errorf("active fact %+v missing from quotIndex", fk)
		}
		ckRel := ck.rel()
		ckArity := ck.arity()
		for col := uint8(0); col < ckArity; col++ {
			rck := packRelColKey(ckRel, col, ck.Args[col])
			cl := e.quotByCol[rck]
			inCol := false
			for idx := cl.head; idx != 0; idx = e.quotColPool[idx].next {
				if e.quotColPool[idx].ck == ck {
					inCol = true
					break
				}
			}
			if !inCol {
				return fmt.Errorf("canonical fact %+v missing from quotByCol[%x]", ck, rck)
			}
		}
	}
	for rck, cl := range e.quotByCol {
		rel := RelID(rck >> 40)
		var seen uint32
		for idx := cl.head; idx != 0; idx = e.quotColPool[idx].next {
			seen++
			ck := e.quotColPool[idx].ck
			if e.quotIndex[rel][ck].count == 0 {
				return fmt.Errorf("stale canonical fact %+v in quotByCol[%x]", ck, rck)
			}
		}
		if seen != cl.count {
			return fmt.Errorf("quotByCol[%x] count mismatch: seen=%d stored=%d", rck, seen, cl.count)
		}
	}
	return nil
}
