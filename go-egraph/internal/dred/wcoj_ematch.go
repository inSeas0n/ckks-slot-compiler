// Adapted cleanly from DRed-CC v2 (MIT License, Jordan D. Endres, Zenodo DOI 10.5281/zenodo.25168015).
package dred

import "math/bits"

// Strictly pointer-free (noscan) value types for the Columnar WCOJ (Leapfrog / Bitset) E-Matcher.
type opArgNode struct {
	term RawID
	next uint32 // 0 = end of chain
}

type relSliceKey struct {
	rel       RelID
	arity     uint8
	targetCol uint8
	matchTag  bool
	tag       uint32
	fixedArgs [MaxTermArity]ClassID // fixedArgs[targetCol] == InvalidClass
}

type bitSpan struct {
	off uint32
	len uint32
}

type opArgCache struct {
	epoch uint64
	heads [MaxTermArity]map[ClassID]uint64 // packed: (uint64(head) << 32) | uint64(count); mapaccess1_fast32
	nodes []opArgNode                      // index 0 reserved as nil sentinel; 100% noscan
}

type relSliceCache struct {
	stamp      uint64
	allZeroTag bool
	checkedTag bool
	spans      map[relSliceKey]bitSpan
	bitsPool   []uint64
}

const wcojOpFastSlots = 64

// wcojCache maintains lazy, coherence-stamped columnar inverted indexes and ClassID bitsets
// for Worst-Case Optimal Join (WCOJ) multi-atom relational/e-graph matching.
type wcojCache struct {
	globalEpoch uint64
	relVer      map[RelID]uint64
	opFast      [wcojOpFastSlots]*opArgCache
	opCaches    map[OpID]*opArgCache
	relCaches   map[RelID]*relSliceCache
}

func (w *wcojCache) getOpCache(op OpID) *opArgCache {
	if op < wcojOpFastSlots {
		return w.opFast[op]
	}
	return w.opCaches[op]
}

func (w *wcojCache) setOpCache(op OpID, oc *opArgCache) {
	if op < wcojOpFastSlots {
		w.opFast[op] = oc
		return
	}
	if w.opCaches == nil {
		w.opCaches = make(map[OpID]*opArgCache, 16)
	}
	w.opCaches[op] = oc
}

func (w *wcojCache) reset() {
	w.globalEpoch++
	clear(w.relVer)
	for _, oc := range w.opFast {
		if oc != nil {
			oc.epoch = 0
			for i := range oc.heads {
				clear(oc.heads[i])
			}
			oc.nodes = oc.nodes[:0]
		}
	}
	for _, oc := range w.opCaches {
		oc.epoch = 0
		for i := range oc.heads {
			clear(oc.heads[i])
		}
		oc.nodes = oc.nodes[:0]
	}
	for _, rc := range w.relCaches {
		rc.stamp = 0
		rc.checkedTag = false
		clear(rc.spans)
		rc.bitsPool = rc.bitsPool[:0]
	}
}

func (w *wcojCache) bumpGlobal() {
	w.globalEpoch++
}

func (w *wcojCache) invalidateOp(op OpID) {
	if oc := w.getOpCache(op); oc != nil {
		oc.epoch = 0
	}
}

func (w *wcojCache) bumpRel(rel RelID) {
	if w.relVer == nil {
		w.relVer = make(map[RelID]uint64, 16)
	}
	w.relVer[rel]++
}

func (w *wcojCache) currentRelStamp(rel RelID) uint64 {
	return ((w.globalEpoch + 1) << 32) | (w.relVer[rel] & 0xffffffff)
}

// wcojOnAddTerm incrementally inserts a newly activated term into op's live noscan
// opArgCache in O(Arity) when the cache is warm for the current globalEpoch (ZERO rebuilds).
func (e *Engine) wcojOnAddTerm(t RawID) {
	tk := e.terms[t]
	if tk.Arity == 0 {
		return
	}
	oc := e.wcoj.getOpCache(tk.Op)
	curEpoch := e.wcoj.globalEpoch + 1
	if oc == nil || oc.epoch != curEpoch {
		return
	}
	for i := uint8(0); i < tk.Arity; i++ {
		c := e.forest.find(tk.Children[i])
		if c == InvalidClass {
			continue
		}
		hm := oc.heads[i]
		if hm == nil {
			hm = make(map[ClassID]uint64, 16)
			oc.heads[i] = hm
		}
		hv := hm[c]
		oldHead := uint32(hv >> 32)
		cnt := uint32(hv) + 1
		idx := uint32(len(oc.nodes))
		oc.nodes = append(oc.nodes, opArgNode{term: t, next: oldHead})
		hm[c] = (uint64(idx) << 32) | uint64(cnt)
	}
}

// wcojOpArgHeadCount returns the warm opArgCache, linked-list head, and exact count of active
// terms of `op` whose child `argIdx` belongs to e-class `cid` (O(1) lookup, single-pass build).
func (e *Engine) wcojOpArgHeadCount(op OpID, argIdx uint8, cid ClassID) (*opArgCache, uint32, uint32) {
	terms := e.activeTermByOp[op]
	if len(terms) == 0 {
		return nil, 0, 0
	}
	curEpoch := e.wcoj.globalEpoch + 1
	oc := e.wcoj.getOpCache(op)
	if oc == nil {
		oc = &opArgCache{
			nodes: make([]opArgNode, 1, len(terms)*2+1),
		}
		e.wcoj.setOpCache(op, oc)
	}
	if oc.epoch != curEpoch {
		e.rebuildOpArgCache(op, curEpoch, oc, terms)
	}
	hm := oc.heads[argIdx]
	if hm == nil {
		return oc, 0, 0
	}
	hv := hm[cid]
	return oc, uint32(hv >> 32), uint32(hv)
}

func (e *Engine) rebuildOpArgCache(op OpID, curEpoch uint64, oc *opArgCache, terms map[RawID]struct{}) {
	oc.epoch = curEpoch
	for i := range oc.heads {
		if oc.heads[i] != nil {
			if len(oc.heads[i]) > 2048 && len(oc.heads[i]) > len(terms)*2 {
				oc.heads[i] = make(map[ClassID]uint64, len(terms))
			} else {
				clear(oc.heads[i])
			}
		}
	}
	oc.nodes = oc.nodes[:0]
	oc.nodes = append(oc.nodes, opArgNode{}) // index 0 = nil sentinel
	for t := range terms {
		if !e.IsActiveTerm(t) {
			continue
		}
		tk := e.terms[t]
		for i := uint8(0); i < tk.Arity; i++ {
			c := e.forest.find(tk.Children[i])
			if c == InvalidClass {
				continue
			}
			hm := oc.heads[i]
			if hm == nil {
				hm = make(map[ClassID]uint64, len(terms))
				oc.heads[i] = hm
			}
			hv := hm[c]
			oldHead := uint32(hv >> 32)
			cnt := uint32(hv) + 1
			idx := uint32(len(oc.nodes))
			oc.nodes = append(oc.nodes, opArgNode{term: t, next: oldHead})
			hm[c] = (uint64(idx) << 32) | uint64(cnt)
		}
	}
}

func (e *Engine) getRelSliceCache(rel RelID) *relSliceCache {
	stamp := e.wcoj.currentRelStamp(rel)
	rc := e.wcoj.relCaches[rel]
	if rc == nil {
		if e.wcoj.relCaches == nil {
			e.wcoj.relCaches = make(map[RelID]*relSliceCache, 16)
		}
		rc = &relSliceCache{
			spans: make(map[relSliceKey]bitSpan, 32),
		}
		e.wcoj.relCaches[rel] = rc
	}
	if rc.stamp != stamp {
		rc.stamp = stamp
		rc.checkedTag = false
		if len(rc.spans) > 4096 {
			rc.spans = make(map[relSliceKey]bitSpan, 64)
		} else {
			clear(rc.spans)
		}
		rc.bitsPool = rc.bitsPool[:0]
	}
	return rc
}

func (e *Engine) wcojRelAllZeroTag(rel RelID) bool {
	rc := e.getRelSliceCache(rel)
	if rc.checkedTag {
		return rc.allZeroTag
	}
	rc.checkedTag = true
	rc.allZeroTag = true
	for ck := range e.quotIndex[rel] {
		if ck.Tag != 0 {
			rc.allZeroTag = false
			break
		}
	}
	return rc.allZeroTag
}

// wcojRelSliceBits returns a cached ClassID bitset for column `targetCol` of relation `atom.Rel`
// restricted to tuples matching all other fixed columns in `fixedArgs` (and Tag if MatchTag).
func (e *Engine) wcojRelSliceBits(atom BodyAtom, targetCol uint8, fixedArgs [MaxTermArity]ClassID) []uint64 {
	rc := e.getRelSliceCache(atom.Rel)
	key := relSliceKey{
		rel:       atom.Rel,
		arity:     atom.Arity,
		targetCol: targetCol,
		matchTag:  atom.MatchTag,
		tag:       atom.Tag,
		fixedArgs: fixedArgs,
	}
	key.fixedArgs[targetCol] = InvalidClass
	if sp, ok := rc.spans[key]; ok {
		if sp.len == 0 {
			return nil
		}
		return rc.bitsPool[sp.off : sp.off+sp.len]
	}

	// Pick narrowest fixed column in quotByCol to materialize the bitset once per stamp.
	var cands colListHead
	bestLen := uint32(1 << 30)
	for col := uint8(0); col < atom.Arity; col++ {
		if col == targetCol {
			continue
		}
		cl := e.quotByCol[packRelColKey(atom.Rel, col, fixedArgs[col])]
		if cl.count == 0 {
			rc.spans[key] = bitSpan{}
			return nil
		}
		if cl.count < bestLen {
			bestLen = cl.count
			cands = cl
		}
	}

	var maxCID ClassID
	found := false
	for idx := cands.head; idx != 0; idx = e.quotColPool[idx].next {
		ck := e.quotColPool[idx].ck
		if ck.arity() != atom.Arity || (atom.MatchTag && ck.Tag != atom.Tag) {
			continue
		}
		ok := true
		for col := uint8(0); col < atom.Arity; col++ {
			if col != targetCol && ck.Args[col] != fixedArgs[col] {
				ok = false
				break
			}
		}
		if !ok {
			continue
		}
		c := ck.Args[targetCol]
		if !found || c > maxCID {
			maxCID = c
			found = true
		}
	}
	if !found {
		rc.spans[key] = bitSpan{}
		return nil
	}
	nWords := (uint32(maxCID) + 64) >> 6
	off := uint32(len(rc.bitsPool))
	need := int(off + nWords)
	if cap(rc.bitsPool) < need {
		newCap := max(cap(rc.bitsPool)*2, need)
		grown := make([]uint64, need, newCap)
		copy(grown, rc.bitsPool)
		rc.bitsPool = grown
	} else {
		rc.bitsPool = rc.bitsPool[:need]
		clear(rc.bitsPool[off:need])
	}
	bitsSlice := rc.bitsPool[off : off+nWords]
	for idx := cands.head; idx != 0; idx = e.quotColPool[idx].next {
		ck := e.quotColPool[idx].ck
		if ck.arity() != atom.Arity || (atom.MatchTag && ck.Tag != atom.Tag) {
			continue
		}
		ok := true
		for col := uint8(0); col < atom.Arity; col++ {
			if col != targetCol && ck.Args[col] != fixedArgs[col] {
				ok = false
				break
			}
		}
		if ok {
			c := ck.Args[targetCol]
			bitsSlice[c>>6] |= uint64(1) << uint(c&63)
		}
	}
	rc.spans[key] = bitSpan{off: off, len: nWords}
	return bitsSlice
}

// pickBestFactWitness selects the minimum-rank concrete witness FactKey from a canonical bucket,
// matching the exact tie-breaking semantics of matchRelAtom.
func (e *Engine) pickBestFactWitness(atom BodyAtom, ms *matchState, bucket quotBucket) (FactKey, bool) {
	if bucket.count == 0 {
		return FactKey{}, false
	}
	if bucket.count == 1 {
		return e.quotFactPool[bucket.head].fk, true
	}
	var bestFK FactKey
	bestR := infRank
	found := false
	for idx := bucket.head; idx != 0; idx = e.quotFactPool[idx].next {
		fk := e.quotFactPool[idx].fk
		fr := e.factRank[packFactKey(fk)]
		if !found || fr < bestR {
			bestR = fr
			bestFK = fk
			found = true
			if bestR == 0 {
				exact := true
				for col := uint8(0); col < atom.Arity; col++ {
					vIdx := atom.Vars[col]
					if (ms.bound&(1<<vIdx)) != 0 && ms.vars[vIdx] != fk.Args[col] {
						exact = false
						break
					}
				}
				if exact {
					break
				}
			}
		}
	}
	return bestFK, found
}

// tryWCOJJoinVar detects cyclic / multi-atom relational joins where >= 2 unmatched AtomRel atoms
// share the exact same single unbound variable `v` (with all other columns already bound) and
// intersects their cached ClassID bitsets via AVX-512 bitsetAndTo/bitsetAndInPlace (Leapfrog WCOJ).
// Returns true if handled (including O(1) empty-intersection pruning).
func (e *Engine) tryWCOJJoinVar(rIdx int, used uint64, ms *matchState) bool {
	r := &e.rules[rIdx]
	n := len(r.Body)
	if n < 2 {
		return false
	}

	type joinAtom struct {
		atomIdx   int
		targetCol uint8
		fixedArgs [MaxTermArity]ClassID
		tag       uint32
	}

	// Count how many single-unbound-variable AtomRel atoms constrain each unbound variable v.
	var varCount [16]uint8
	var totalEligible int
	var eligible [16]struct {
		vIdx      uint8
		atomIdx   int
		targetCol uint8
		fixedArgs [MaxTermArity]ClassID
		tag       uint32
	}

	for i := 0; i < n; i++ {
		if (used & (1 << uint(i))) != 0 {
			continue
		}
		atom := r.Body[i]
		if atom.Kind != AtomRel || atom.Arity < 2 {
			continue
		}
		if len(e.quotIndex[atom.Rel]) == 0 {
			// Empty relation -> rule cannot match at all!
			return true
		}
		unboundCount := 0
		var targetCol uint8
		var targetVar uint8
		var fixed [MaxTermArity]ClassID
		valid := true
		for col := uint8(0); col < atom.Arity; col++ {
			v := atom.Vars[col]
			if (ms.bound & (1 << v)) == 0 {
				unboundCount++
				if unboundCount > 1 {
					valid = false
					break
				}
				targetCol = col
				targetVar = v
				fixed[col] = InvalidClass
			} else {
				cid := e.forest.find(ms.vars[v])
				if cid == InvalidClass {
					return true // dead bound vertex -> 0 matches
				}
				fixed[col] = cid
			}
		}
		if !valid || unboundCount != 1 {
			continue
		}
		tag := atom.Tag
		if !atom.MatchTag {
			if !e.wcojRelAllZeroTag(atom.Rel) {
				continue
			}
			tag = 0
		}
		if totalEligible < len(eligible) {
			eligible[totalEligible] = struct {
				vIdx      uint8
				atomIdx   int
				targetCol uint8
				fixedArgs [MaxTermArity]ClassID
				tag       uint32
			}{
				vIdx:      targetVar,
				atomIdx:   i,
				targetCol: targetCol,
				fixedArgs: fixed,
				tag:       tag,
			}
			totalEligible++
			varCount[targetVar]++
		}
	}

	if totalEligible < 2 {
		return false
	}

	// Pick the unbound variable constrained by the largest number of atoms (>= 2).
	bestVar := uint8(255)
	bestCnt := uint8(1)
	for v := uint8(0); v < 16; v++ {
		if varCount[v] > bestCnt {
			bestCnt = varCount[v]
			bestVar = v
		}
	}
	if bestVar == 255 {
		return false
	}

	var atomsBuf [8]joinAtom
	atoms := atomsBuf[:0]
	var slicesBuf [8][]uint64
	slices := slicesBuf[:0]
	minWords := 1 << 30
	nextUsed := used

	for k := 0; k < totalEligible; k++ {
		el := eligible[k]
		if el.vIdx != bestVar {
			continue
		}
		atom := r.Body[el.atomIdx]
		bs := e.wcojRelSliceBits(atom, el.targetCol, el.fixedArgs)
		if len(bs) == 0 {
			return true // Empty slice -> 0 matches in O(1)!
		}
		if len(bs) < minWords {
			minWords = len(bs)
		}
		atoms = append(atoms, joinAtom{
			atomIdx:   el.atomIdx,
			targetCol: el.targetCol,
			fixedArgs: el.fixedArgs,
			tag:       el.tag,
		})
		slices = append(slices, bs)
		nextUsed |= 1 << uint(el.atomIdx)
	}
	if len(atoms) < 2 {
		return false
	}

	// Intersect all constraining bitsets into a stack-resident (recursion-safe) buffer using AVX-512.
	var candBuf [32]uint64
	var cand []uint64
	if minWords <= len(candBuf) {
		cand = candBuf[:minWords]
	} else {
		cand = make([]uint64, minWords)
	}
	if !bitsetAndTo(cand, slices[0][:minWords], slices[1][:minWords]) {
		return true // Disjoint bitsets -> 0 matches!
	}
	for j := 2; j < len(slices); j++ {
		if !bitsetAndInPlace(cand, slices[j][:minWords]) {
			return true
		}
	}

	// Iterate ONLY surviving join-variable ClassIDs in the WCOJ intersection!
	for wIdx, w := range cand {
		for w != 0 {
			tz := bits.TrailingZeros64(w)
			w &= w - 1
			cid := ClassID((wIdx << 6) + tz)

			savedBound, savedVars := ms.bound, ms.vars
			factsLen, eqLen := len(ms.facts), len(ms.eqPairs)
			allOK := true
			for j := range atoms {
				ja := atoms[j]
				atom := r.Body[ja.atomIdx]
				ck := makeCanonFactKey(atom.Rel, atom.Arity, ja.tag)
				ck.Args = ja.fixedArgs
				ck.Args[ja.targetCol] = cid
				bucket := e.quotIndex[atom.Rel][ck]
				if bucket.count == 0 {
					allOK = false
					break
				}
				bestFK, found := e.pickBestFactWitness(atom, ms, bucket)
				if !found || !e.bindFactAtom(ms, atom, bestFK) {
					allOK = false
					break
				}
			}
			if allOK {
				e.matchDFS(rIdx, nextUsed, ms)
			}
			ms.bound = savedBound
			ms.vars = savedVars
			ms.facts = ms.facts[:factsLen]
			ms.eqPairs = ms.eqPairs[:eqLen]
		}
	}
	return true
}

// wcojAtomScore computes an exact cardinality-aware selectivity score for an unmatched atom.
// Returns (score, false) when the atom is provably unsatisfiable in O(1) (fail-fast pruning).
func (e *Engine) wcojAtomScore(atom BodyAtom, ms *matchState) (int, bool) {
	switch atom.Kind {
	case AtomEq:
		if (ms.bound&(1<<atom.Vars[0])) != 0 && (ms.bound&(1<<atom.Vars[1])) != 0 {
			return 1, true
		}
		return 100000, true
	case AtomAttrNotEq:
		if (ms.bound&(1<<atom.Vars[0])) != 0 && (ms.bound&(1<<atom.Vars[1])) != 0 {
			return 2, true
		}
		return 1000000, true
	case AtomAttrEq:
		if (ms.bound & (1 << atom.Vars[0])) != 0 {
			return 3, true
		}
		return 50000, true
	case AtomLatGuard:
		if (ms.bound & (1 << atom.Vars[0])) != 0 {
			return 4, true
		}
		return 60000, true
	case AtomRel:
		byRel := e.quotIndex[atom.Rel]
		if len(byRel) == 0 {
			return 0, false
		}
		// Fast path: 0-arity gate fact -> check immediately (score 1) with zero map iteration!
		if atom.Arity == 0 {
			if atom.MatchTag {
				if byRel[makeCanonFactKey(atom.Rel, 0, atom.Tag)].count == 0 {
					return 0, false
				}
				return 1, true
			}
			return 5 + len(byRel), true
		}
		// Fast path: all columns bound + MatchTag -> single byRel[ck] lookup instead of Arity+1 lookups.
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
						return 0, false
					}
					ck.Args[col] = cid
				}
				if byRel[ck].count == 0 {
					return 0, false
				}
				return 5, true
			}
		}
		bestLen := 1 << 30
		boundCols := 0
		for col := uint8(0); col < atom.Arity; col++ {
			vIdx := atom.Vars[col]
			if (ms.bound & (1 << vIdx)) != 0 {
				boundCols++
				cid := e.forest.find(ms.vars[vIdx])
				if cid == InvalidClass {
					return 0, false
				}
				n := int(e.quotByCol[packRelColKey(atom.Rel, col, cid)].count)
				if n == 0 {
					return 0, false
				}
				if n < bestLen {
					bestLen = n
				}
			}
		}
		if boundCols == int(atom.Arity) && atom.Arity > 0 {
			return 5, true
		}
		if boundCols > 0 {
			return 20 + bestLen, true
		}
		return 200000 + len(byRel), true
	case AtomTerm:
		allOp := e.activeTermByOp[atom.Op]
		if len(allOp) == 0 {
			return 0, false
		}
		if (ms.bound & (1 << atom.Vars[0])) != 0 {
			cid := e.forest.find(ms.vars[atom.Vars[0]])
			if cid == InvalidClass {
				return 0, false
			}
			n := int(e.termsByOpClass[packOpClassKey(atom.Op, cid)].count)
			if n == 0 {
				return 0, false
			}
			return 20 + n, true
		}
		if atom.Arity > 0 {
			allChBound := true
			sk := makeSigKey(atom.Op, atom.Arity)
			minChildLen := 1 << 30
			hasChildBound := false
			for i := uint8(0); i < atom.Arity; i++ {
				vIdx := atom.Vars[i+1]
				if (ms.bound & (1 << vIdx)) == 0 {
					allChBound = false
					continue
				}
				c := e.forest.find(ms.vars[vIdx])
				if c == InvalidClass {
					return 0, false
				}
				sk.Args[i] = c
				hasChildBound = true
			}
			if allChBound {
				idx := e.buckets.buckets[sk]
				if idx == 0 {
					return 0, false
				}
				return 15 + int(e.buckets.bucketArena[idx].count), true
			}
			if hasChildBound {
				for i := uint8(0); i < atom.Arity; i++ {
					vIdx := atom.Vars[i+1]
					if (ms.bound & (1 << vIdx)) != 0 {
						_, _, cnt := e.wcojOpArgHeadCount(atom.Op, i, sk.Args[i])
						if cnt == 0 {
							return 0, false
						}
						if int(cnt) < minChildLen {
							minChildLen = int(cnt)
						}
					}
				}
				return 20 + minChildLen, true
			}
		}
		return 250000 + len(allOp), true
	}
	return 1000000, true
}
