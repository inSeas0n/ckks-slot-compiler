//go:build !amd64 || !goexperiment.simd

// Adapted cleanly from DRed-CC v2 (MIT License, Jordan D. Endres, Zenodo DOI 10.5281/zenodo.25168015).
package dred

import "math/bits"

// BitsetSIMDActive reports whether AVX-512 simd/archsimd 512-bit WCOJ bitset kernels are active.
func BitsetSIMDActive() bool {
	return false
}

// bitsetAndTo computes dst[i] = a[i] & b[i] for i in [0, len(dst)) and reports whether any bit is set.
func bitsetAndTo(dst, a, b []uint64) bool {
	var acc uint64
	for i := 0; i < len(dst); i++ {
		w := a[i] & b[i]
		dst[i] = w
		acc |= w
	}
	return acc != 0
}

// bitsetAndInPlace computes dst[i] &= src[i] for i in [0, len(dst)) and reports whether any bit remains set.
func bitsetAndInPlace(dst, src []uint64) bool {
	var acc uint64
	for i := 0; i < len(dst); i++ {
		w := dst[i] & src[i]
		dst[i] = w
		acc |= w
	}
	return acc != 0
}

// bitsetPopCount returns the total number of set bits in a.
func bitsetPopCount(a []uint64) int {
	total := 0
	for i := 0; i < len(a); i++ {
		total += bits.OnesCount64(a[i])
	}
	return total
}
