//go:build amd64 && goexperiment.simd

// Adapted cleanly from DRed-CC v2 (MIT License, Jordan D. Endres, Zenodo DOI 10.5281/zenodo.25168015).
package dred

import (
	"math/bits"
	"simd/archsimd"
)

var (
	hasAVX512       = archsimd.X86.AVX512()
	hasAVX512Popcnt = archsimd.X86.AVX512() && archsimd.X86.AVX512VPOPCNTDQ()
)

// BitsetSIMDActive reports whether AVX-512 simd/archsimd 512-bit WCOJ bitset kernels are active.
func BitsetSIMDActive() bool {
	return hasAVX512
}

// bitsetAndTo computes dst[i] = a[i] & b[i] for i in [0, len(dst)) and reports whether any bit is set.
func bitsetAndTo(dst, a, b []uint64) bool {
	n := len(dst)
	if n == 1 {
		w := a[0] & b[0]
		dst[0] = w
		return w != 0
	}
	return bitsetAndToMulti(dst, a, b)
}

func bitsetAndToMulti(dst, a, b []uint64) bool {
	n := len(dst)
	var acc uint64
	i := 0
	if hasAVX512 && n >= 8 {
		vAny := archsimd.BroadcastUint64x8(0)
		for ; i+8 <= n; i += 8 {
			va := archsimd.LoadUint64x8(a[i : i+8])
			vb := archsimd.LoadUint64x8(b[i : i+8])
			vr := va.And(vb)
			vr.Store(dst[i : i+8])
			vAny = vAny.Or(vr)
		}
		if vAny.NotEqual(archsimd.BroadcastUint64x8(0)).ToBits() != 0 {
			acc = 1
		}
	}
	for ; i < n; i++ {
		w := a[i] & b[i]
		dst[i] = w
		acc |= w
	}
	return acc != 0
}

// bitsetAndInPlace computes dst[i] &= src[i] for i in [0, len(dst)) and reports whether any bit remains set.
func bitsetAndInPlace(dst, src []uint64) bool {
	n := len(dst)
	if n == 1 {
		w := dst[0] & src[0]
		dst[0] = w
		return w != 0
	}
	return bitsetAndInPlaceMulti(dst, src)
}

func bitsetAndInPlaceMulti(dst, src []uint64) bool {
	n := len(dst)
	var acc uint64
	i := 0
	if hasAVX512 && n >= 8 {
		vAny := archsimd.BroadcastUint64x8(0)
		for ; i+8 <= n; i += 8 {
			vd := archsimd.LoadUint64x8(dst[i : i+8])
			vs := archsimd.LoadUint64x8(src[i : i+8])
			vr := vd.And(vs)
			vr.Store(dst[i : i+8])
			vAny = vAny.Or(vr)
		}
		if vAny.NotEqual(archsimd.BroadcastUint64x8(0)).ToBits() != 0 {
			acc = 1
		}
	}
	for ; i < n; i++ {
		w := dst[i] & src[i]
		dst[i] = w
		acc |= w
	}
	return acc != 0
}

// bitsetPopCount returns the total number of set bits in a using AVX-512 VPOPCNTQ when available.
func bitsetPopCount(a []uint64) int {
	n := len(a)
	total := 0
	i := 0
	if hasAVX512Popcnt && n >= 8 {
		vSum := archsimd.BroadcastUint64x8(0)
		for ; i+8 <= n; i += 8 {
			va := archsimd.LoadUint64x8(a[i : i+8])
			vSum = vSum.Add(va.OnesCount())
		}
		var acc [8]uint64
		vSum.StoreArray(&acc)
		total = int(acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7])
	}
	for ; i < n; i++ {
		total += bits.OnesCount64(a[i])
	}
	return total
}
