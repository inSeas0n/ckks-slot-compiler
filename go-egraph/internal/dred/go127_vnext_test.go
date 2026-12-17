// Adapted cleanly from DRed-CC v2 (MIT License, Jordan D. Endres, Zenodo DOI 10.5281/zenodo.25168015).
package dred

import (
	"encoding/binary"
	"math/bits"
	"math/rand/v2"
	"reflect"
	"testing"
)

func assertTypeNoscan(t *testing.T, typ reflect.Type, path string) {
	t.Helper()
	switch typ.Kind() {
	case reflect.Pointer, reflect.UnsafePointer, reflect.Slice, reflect.Map,
		reflect.Chan, reflect.Func, reflect.Interface, reflect.String:
		t.Fatalf("noscan violation: %s has GC-scannable kind %s (%s)", path, typ.Kind(), typ)
	case reflect.Array:
		assertTypeNoscan(t, typ.Elem(), path+"[]")
	case reflect.Struct:
		for i := range typ.NumField() {
			f := typ.Field(i)
			assertTypeNoscan(t, f.Type, path+"."+f.Name)
		}
	}
}

func TestGo127VNextNoscanStructs(t *testing.T) {
	types := []reflect.Type{
		reflect.TypeFor[lctNode](),
		reflect.TypeFor[ettNode](),
		reflect.TypeFor[ComponentHeader](),
		reflect.TypeFor[edgeRec](),
		reflect.TypeFor[sigBucket](),
		reflect.TypeFor[dllNode](),
		reflect.TypeFor[parentNode](),
		reflect.TypeFor[opArgNode](),
		reflect.TypeFor[derivRec](),
		reflect.TypeFor[termUseNode](),
		reflect.TypeFor[factUseNode](),
		reflect.TypeFor[vFactNode](),
		reflect.TypeFor[factMeta](),
		reflect.TypeFor[quotFactNode](),
		reflect.TypeFor[quotColNode](),
		reflect.TypeFor[quotBucket](),
		reflect.TypeFor[colListHead](),
		reflect.TypeFor[relTagKey](),
		reflect.TypeFor[relTagEntry](),
		reflect.TypeFor[attrValSet](),
		reflect.TypeFor[baseLatSet](),
		reflect.TypeFor[ruleCompileInfo](),
		reflect.TypeFor[opClassBucket](),
		reflect.TypeFor[appTermKey](),
		reflect.TypeFor[packedFactKey](),
		reflect.TypeFor[sigKey](),
		reflect.TypeFor[canonFactKey](),
		reflect.TypeFor[relSliceKey](),
		reflect.TypeFor[bitSpan](),
	}
	for _, typ := range types {
		assertTypeNoscan(t, typ, typ.Name())
	}
}

func scalarBitsetAndToRef(dst, a, b []uint64) bool {
	var any uint64
	for i := range dst {
		v := a[i] & b[i]
		dst[i] = v
		any |= v
	}
	return any != 0
}

func scalarBitsetPopCountRef(a []uint64) int {
	total := 0
	for _, w := range a {
		total += bits.OnesCount64(w)
	}
	return total
}

func TestGo127VNextBitsetSIMDKernelsParity(t *testing.T) {
	rng := rand.New(rand.NewPCG(20261216, 4602))
	for _, n := range []int{0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64} {
		a := make([]uint64, n)
		b := make([]uint64, n)
		for trial := 0; trial < 20; trial++ {
			for i := range n {
				if trial == 0 {
					a[i] = 0
					b[i] = ^uint64(0)
				} else if trial == 1 {
					a[i] = ^uint64(0)
					b[i] = ^uint64(0)
				} else {
					a[i] = rng.Uint64()
					b[i] = rng.Uint64()
				}
			}
			gotDst := make([]uint64, n)
			wantDst := make([]uint64, n)
			gotAny := bitsetAndTo(gotDst, a, b)
			wantAny := scalarBitsetAndToRef(wantDst, a, b)
			if gotAny != wantAny {
				t.Fatalf("n=%d trial=%d bitsetAndTo any=%v want=%v", n, trial, gotAny, wantAny)
			}
			for i := range n {
				if gotDst[i] != wantDst[i] {
					t.Fatalf("n=%d trial=%d word %d got=%x want=%x", n, trial, i, gotDst[i], wantDst[i])
				}
			}

			gotInPlace := append([]uint64(nil), a...)
			gotAnyIP := bitsetAndInPlace(gotInPlace, b)
			if gotAnyIP != wantAny {
				t.Fatalf("n=%d trial=%d bitsetAndInPlace any=%v want=%v", n, trial, gotAnyIP, wantAny)
			}
			for i := range n {
				if gotInPlace[i] != wantDst[i] {
					t.Fatalf("n=%d trial=%d inPlace word %d got=%x want=%x", n, trial, i, gotInPlace[i], wantDst[i])
				}
			}

			gotPop := bitsetPopCount(a)
			wantPop := scalarBitsetPopCountRef(a)
			if gotPop != wantPop {
				t.Fatalf("n=%d trial=%d bitsetPopCount got=%d want=%d", n, trial, gotPop, wantPop)
			}
		}
	}
}

func FuzzWCOJBitsetSIMDKernels(f *testing.F) {
	f.Add(make([]byte, 16), make([]byte, 16))
	f.Add(make([]byte, 128), make([]byte, 128))
	f.Add(make([]byte, 136), make([]byte, 136))
	f.Fuzz(func(t *testing.T, rawA, rawB []byte) {
		nWords := min(len(rawA), len(rawB)) / 8
		if nWords > 128 {
			nWords = 128
		}
		a := make([]uint64, nWords)
		b := make([]uint64, nWords)
		for i := range nWords {
			a[i] = binary.LittleEndian.Uint64(rawA[i*8:])
			b[i] = binary.LittleEndian.Uint64(rawB[i*8:])
		}
		got := make([]uint64, nWords)
		want := make([]uint64, nWords)
		if bitsetAndTo(got, a, b) != scalarBitsetAndToRef(want, a, b) {
			t.Fatalf("bitsetAndTo any mismatch (nWords=%d)", nWords)
		}
		for i := range nWords {
			if got[i] != want[i] {
				t.Fatalf("bitsetAndTo word %d mismatch", i)
			}
		}
		ip := append([]uint64(nil), a...)
		if bitsetAndInPlace(ip, b) != scalarBitsetAndToRef(want, a, b) {
			t.Fatalf("bitsetAndInPlace any mismatch (nWords=%d)", nWords)
		}
		for i := range nWords {
			if ip[i] != want[i] {
				t.Fatalf("bitsetAndInPlace word %d mismatch", i)
			}
		}
		if bitsetPopCount(a) != scalarBitsetPopCountRef(a) {
			t.Fatalf("bitsetPopCount mismatch (nWords=%d)", nWords)
		}
	})
}

func BenchmarkGo127VNext_BitsetAndInPlace1024(b *testing.B) {
	const words = 16
	baseA := make([]uint64, words)
	src := make([]uint64, words)
	dst := make([]uint64, words)
	rng := rand.New(rand.NewPCG(77, 999))
	for i := range words {
		baseA[i] = rng.Uint64()
		src[i] = rng.Uint64()
	}
	hits := 0
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		copy(dst, baseA)
		if bitsetAndInPlace(dst, src) {
			hits++
		}
	}
	if hits == 0 {
		b.Fatal("impossible")
	}
}
