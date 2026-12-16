#pragma once

// SlotGraph (E1) Phase 1 — Zero-Dependency C++20 Header-Only RNS & Harvey NTT Engine
// Target Silicon: AMD Ryzen 7 9800X3D (Zen 5 AVX-512IFMA vpmadd52luq/huq) + Scalar _umul128 fallback.
// Mechanical Wall H4: Exact 0 mod-q_j mismatches between SCALAR and AVX512_IFMA across all limbs.

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#include <immintrin.h>
#include <intrin.h>
#else
#pragma STDC FP_CONTRACT OFF
#if defined(__AVX512F__) && defined(__AVX512IFMA__)
#include <immintrin.h>
#endif
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace slotgraph_ckks {

inline constexpr uint64_t kIFMABits = 52ULL;
inline constexpr uint64_t kIFMAMask = (1ULL << kIFMABits) - 1ULL;
inline constexpr uint64_t kMaxPrime = (1ULL << 50ULL);  // Strict 4*q < 2^52 invariant for lazy Harvey IFMA

enum class IsaMode : int {
    AUTO = 0,
    SCALAR = 1,
    AVX512_IFMA = 2,
};

inline bool cpu_supports_avx512ifma() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, 7, 0);
    const bool has_f = (regs[1] & (1 << 16)) != 0;
    const bool has_ifma = (regs[1] & (1 << 21)) != 0;
    return has_f && has_ifma;
#elif (defined(__x86_64__) || defined(__amd64__)) && defined(__AVX512F__) && defined(__AVX512IFMA__)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512ifma");
#else
    return false;
#endif
}

inline IsaMode resolve_isa(IsaMode requested) noexcept {
    if (requested == IsaMode::SCALAR) {
        return IsaMode::SCALAR;
    }
#if defined(_MSC_VER) && defined(__AVX512F__)
    const bool compiled_avx512 = true;
#elif defined(__AVX512F__) && defined(__AVX512IFMA__)
    const bool compiled_avx512 = true;
#else
    const bool compiled_avx512 = false;
#endif
    if (compiled_avx512 && cpu_supports_avx512ifma()) {
        return IsaMode::AVX512_IFMA;
    }
    return IsaMode::SCALAR;
}

// ============================================================================
// Portable Exact 64x64 -> 128 Unsigned Arithmetic (MSVC _umul128 / GCC __uint128_t)
// ============================================================================

struct U128 {
    uint64_t lo;
    uint64_t hi;
};

inline U128 mul_u64_u64(uint64_t a, uint64_t b) noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
    uint64_t hi = 0;
    uint64_t lo = _umul128(a, b, &hi);
    return {lo, hi};
#else
    unsigned __int128 p = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    return {static_cast<uint64_t>(p), static_cast<uint64_t>(p >> 64)};
#endif
}

// Exact (a * b) % m for arbitrary 64-bit a, b < 2^63 and 1 <= m < 2^62.
inline uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t m) noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
    uint64_t hi = 0;
    uint64_t lo = _umul128(a, b, &hi);
    uint64_t rem = 0;
    (void)_udiv128(hi % m, lo, m, &rem);
    return rem;
#else
    return static_cast<uint64_t>(
        (static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b)) % m);
#endif
}

// Exact floor((a * 2^52) / m) for a < m < 2^50.
inline uint64_t compute_shoup_52(uint64_t w, uint64_t q) noexcept {
    // w * 2^52 fits cleanly in 102 bits: hi = w >> 12, lo = w << 52.
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
    uint64_t hi = w >> 12;
    uint64_t lo = w << 52;
    uint64_t rem = 0;
    return _udiv128(hi, lo, q, &rem);
#else
    unsigned __int128 num = static_cast<unsigned __int128>(w) << 52;
    return static_cast<uint64_t>(num / q);
#endif
}

inline uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
    uint64_t res = 1 % mod;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) {
            res = mul_mod_u64(res, base, mod);
        }
        base = mul_mod_u64(base, base, mod);
        exp >>= 1;
    }
    return res;
}

inline uint64_t inv_mod_prime(uint64_t a, uint64_t p) noexcept {
    return pow_mod_u64(a % p, p - 2, p);
}

// Compute (-q^{-1}) mod 2^52 via Hensel lifting (Newton iteration mod 2^64, masked to 52 bits).
inline uint64_t compute_neg_inv_mod_2_52(uint64_t q) noexcept {
    uint64_t inv = 1;
    for (int i = 0; i < 6; ++i) {
        inv = inv * (2ULL - q * inv);
    }
    // inv * q == 1 (mod 2^64) => (-inv) * q == -1 (mod 2^52)
    return (0ULL - inv) & kIFMAMask;
}

// ============================================================================
// Modulus Descriptor & Exact 52-bit Scalar/IFMA Modular Primitives
// ============================================================================

struct Modulus {
    uint64_t q = 0;
    uint64_t two_q = 0;
    uint64_t q_inv_neg = 0;  // (-q^{-1}) mod 2^52
    uint64_t r_mod_q = 0;    // 2^52 mod q
    uint64_t r2_mod_q = 0;   // 2^104 mod q

    Modulus() = default;
    explicit Modulus(uint64_t prime) {
        if (prime < 3 || (prime & 1ULL) == 0 || prime >= kMaxPrime) {
            throw std::invalid_argument("Modulus must be an odd prime < 2^50");
        }
        q = prime;
        two_q = 2ULL * prime;
        q_inv_neg = compute_neg_inv_mod_2_52(prime);
        r_mod_q = (1ULL << kIFMABits) % prime;
        r2_mod_q = mul_mod_u64(r_mod_q, r_mod_q, prime);
    }

    inline uint64_t to_mont(uint64_t x) const noexcept {
        return mul_mod_u64(x % q, r_mod_q, q);
    }

    // Exact 52-bit Shoup lazy multiply: for a in [0, 4q-1] (< 2^52), w in [0, q-1],
    // w_shoup = floor(w * 2^52 / q). Returns r in [0, 2q-1] with r == a*w (mod q).
    // Guaranteed BIT-EXACT with mul_shoup_lazy_avx512!
    inline uint64_t mul_shoup_lazy_scalar(uint64_t a, uint64_t w, uint64_t w_shoup) const noexcept {
        const U128 qprod = mul_u64_u64(a, w_shoup);
        const uint64_t qhat = (qprod.lo >> 52) | (qprod.hi << 12);
        const uint64_t p_lo = (a * w) & kIFMAMask;
        const uint64_t q_lo = (qhat * q) & kIFMAMask;
        return (p_lo - q_lo) & kIFMAMask;
    }

    // Exact 52-bit Montgomery multiply: for a, b in [0, 2q-1], returns (a*b*2^-52) mod q in [0, q-1].
    // Guaranteed BIT-EXACT with mul_mont_avx512!
    inline uint64_t mul_mont_scalar(uint64_t a, uint64_t b) const noexcept {
        const U128 t = mul_u64_u64(a, b);
        const uint64_t t_lo = t.lo & kIFMAMask;
        const uint64_t t_hi = (t.lo >> 52) | (t.hi << 12);
        const uint64_t m = (t_lo * q_inv_neg) & kIFMAMask;
        const U128 mq = mul_u64_u64(m, q);
        const uint64_t mq_lo = mq.lo & kIFMAMask;
        const uint64_t mq_hi = (mq.lo >> 52) | (mq.hi << 12);
        const uint64_t carry = (t_lo + mq_lo) >> 52;
        uint64_t u = t_hi + mq_hi + carry;
        if (u >= q) {
            u -= q;
        }
        return u;
    }

    // General exact (a * b) mod q using Montgomery domain conversion (a*R2)*b*R^-2.
    inline uint64_t mul_standard_scalar(uint64_t a, uint64_t b) const noexcept {
        return mul_mont_scalar(mul_mont_scalar(a, r2_mod_q), b);
    }
};

#if (defined(_MSC_VER) && defined(__AVX512F__)) || (defined(__AVX512F__) && defined(__AVX512IFMA__))
#define SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN 1

inline __m512i mul_shoup_lazy_avx512(
    __m512i va,
    __m512i vw,
    __m512i vw_shoup,
    __m512i vq,
    __m512i vmask52) noexcept {
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vqhat = _mm512_madd52hi_epu64(vzero, va, vw_shoup);
    const __m512i vp_lo = _mm512_madd52lo_epu64(vzero, va, vw);
    const __m512i vq_lo = _mm512_madd52lo_epu64(vzero, vqhat, vq);
    return _mm512_and_si512(_mm512_sub_epi64(vp_lo, vq_lo), vmask52);
}

inline __m512i mul_mont_avx512(
    __m512i va,
    __m512i vb,
    __m512i vq,
    __m512i vq_inv_neg) noexcept {
    const __m512i vzero = _mm512_setzero_si512();
    const __m512i vt_lo = _mm512_madd52lo_epu64(vzero, va, vb);
    const __m512i vt_hi = _mm512_madd52hi_epu64(vzero, va, vb);
    const __m512i vm = _mm512_madd52lo_epu64(vzero, vt_lo, vq_inv_neg);
    const __m512i vcheck = _mm512_madd52lo_epu64(vt_lo, vm, vq);
    const __m512i vcarry = _mm512_srli_epi64(vcheck, 52);
    __m512i vu = _mm512_add_epi64(_mm512_madd52hi_epu64(vt_hi, vm, vq), vcarry);
    const __mmask8 ge = _mm512_cmpge_epu64_mask(vu, vq);
    return _mm512_mask_sub_epi64(vu, ge, vu, vq);
}

inline __m512i add_mod_avx512(__m512i va, __m512i vb, __m512i vq) noexcept {
    const __m512i vs = _mm512_add_epi64(va, vb);
    const __mmask8 ge = _mm512_cmpge_epu64_mask(vs, vq);
    return _mm512_mask_sub_epi64(vs, ge, vs, vq);
}

inline __m512i sub_mod_avx512(__m512i va, __m512i vb, __m512i vq) noexcept {
    const __mmask8 lt = _mm512_cmplt_epu64_mask(va, vb);
    const __m512i vd = _mm512_sub_epi64(va, vb);
    return _mm512_mask_add_epi64(vd, lt, vd, vq);
}
#else
#define SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN 0
#endif

// ============================================================================
// Deterministic 64-Bit Miller-Rabin & NTT Prime / Primitive Root Generator
// ============================================================================

inline bool is_prime_u64(uint64_t n) noexcept {
    if (n < 2) return false;
    static constexpr uint64_t kSmallPrimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : kSmallPrimes) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1ULL) == 0) {
        d >>= 1;
        ++s;
    }
    for (uint64_t a : kSmallPrimes) {
        if (a >= n) break;
        uint64_t x = pow_mod_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = mul_mod_u64(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

inline std::vector<uint64_t> generate_ntt_primes(
    size_t n_degree,
    const std::vector<int>& bit_widths) {
    if (n_degree < 8 || (n_degree & (n_degree - 1)) != 0) {
        throw std::invalid_argument("n_degree must be a power of 2 >= 8");
    }
    const uint64_t step = 2ULL * static_cast<uint64_t>(n_degree);
    std::vector<uint64_t> primes;
    primes.reserve(bit_widths.size());

    for (int bits : bit_widths) {
        if (bits < 24 || bits > 50) {
            throw std::invalid_argument("NTT prime bit width must be in [24, 50] for AVX-512IFMA");
        }
        // Search downward from (2^bits - 1) aligned to 1 mod 2N for deterministic maximal primes.
        uint64_t upper = (1ULL << bits) - 1ULL;
        uint64_t cand = upper - ((upper - 1ULL) % step);
        const uint64_t lower = (1ULL << (bits - 1)) + 1ULL;
        bool found = false;
        while (cand >= lower) {
            bool dup = std::find(primes.begin(), primes.end(), cand) != primes.end();
            if (!dup && is_prime_u64(cand)) {
                primes.push_back(cand);
                found = true;
                break;
            }
            if (cand <= step) break;
            cand -= step;
        }
        if (!found) {
            throw std::runtime_error("Failed to find NTT-friendly prime for requested bit width");
        }
    }
    return primes;
}

inline uint64_t find_primitive_2n_root(uint64_t q, size_t n_degree) {
    const uint64_t two_n = 2ULL * static_cast<uint64_t>(n_degree);
    if ((q - 1ULL) % two_n != 0) {
        throw std::invalid_argument("q != 1 (mod 2N)");
    }
    // Factor (q - 1) to find a true primitive root g mod q, then psi = g^((q-1)/(2N)).
    uint64_t phi = q - 1ULL;
    std::vector<uint64_t> factors;
    uint64_t tmp = phi;
    for (uint64_t d = 2; d * d <= tmp; ++d) {
        if (tmp % d == 0) {
            factors.push_back(d);
            while (tmp % d == 0) tmp /= d;
        }
    }
    if (tmp > 1) factors.push_back(tmp);

    for (uint64_t g = 2; g < q; ++g) {
        bool ok = true;
        for (uint64_t f : factors) {
            if (pow_mod_u64(g, phi / f, q) == 1ULL) {
                ok = false;
                break;
            }
        }
        if (ok) {
            uint64_t psi = pow_mod_u64(g, phi / two_n, q);
            if (pow_mod_u64(psi, n_degree, q) == q - 1ULL) {
                return psi;
            }
        }
    }
    throw std::runtime_error("Failed to find primitive 2N-th root of unity");
}

inline size_t bit_reverse(size_t x, int log2_n) noexcept {
    size_t r = 0;
    for (int i = 0; i < log2_n; ++i) {
        r = (r << 1) | (x & 1ULL);
        x >>= 1;
    }
    return r;
}

// ============================================================================
// Negacyclic Harvey NTT Plan (Cooley-Tukey DIT Forward / Gentleman-Sande DIF Inverse)
// ============================================================================

struct NTTPlan {
    size_t n = 0;
    int log2_n = 0;
    Modulus mod;
    uint64_t psi = 0;
    uint64_t psi_inv = 0;
    uint64_t n_inv = 0;
    uint64_t n_inv_shoup = 0;

    std::vector<uint64_t> fwd_w;
    std::vector<uint64_t> fwd_w_shoup;
    std::vector<uint64_t> inv_w;
    std::vector<uint64_t> inv_w_shoup;

    // Precomputed NTT-domain monomials for exact 0-level phase shifts:
    // M = X^(N/4), M^2 = X^(N/2), M^3 = X^(3N/4).
    std::vector<uint64_t> ntt_m1;
    std::vector<uint64_t> ntt_m1_shoup;
    std::vector<uint64_t> ntt_m2;
    std::vector<uint64_t> ntt_m2_shoup;
    std::vector<uint64_t> ntt_m3;
    std::vector<uint64_t> ntt_m3_shoup;

    NTTPlan() = default;

    NTTPlan(size_t n_degree, uint64_t prime)
        : n(n_degree), mod(prime) {
        if (n < 8 || (n & (n - 1)) != 0) {
            throw std::invalid_argument("NTTPlan requires power-of-2 N >= 8");
        }
        log2_n = 0;
        while ((size_t{1} << log2_n) < n) ++log2_n;

        psi = find_primitive_2n_root(prime, n);
        psi_inv = inv_mod_prime(psi, prime);
        n_inv = inv_mod_prime(static_cast<uint64_t>(n), prime);
        n_inv_shoup = compute_shoup_52(n_inv, prime);

        fwd_w.resize(n);
        fwd_w_shoup.resize(n);
        inv_w.resize(n);
        inv_w_shoup.resize(n);

        // Precompute bit-reversed powers of psi and psi_inv for negacyclic Harvey NTT.
        std::vector<uint64_t> psi_pows(n);
        std::vector<uint64_t> psi_inv_pows(n);
        psi_pows[0] = 1;
        psi_inv_pows[0] = 1;
        for (size_t i = 1; i < n; ++i) {
            psi_pows[i] = mul_mod_u64(psi_pows[i - 1], psi, prime);
            psi_inv_pows[i] = mul_mod_u64(psi_inv_pows[i - 1], psi_inv, prime);
        }
        for (size_t i = 0; i < n; ++i) {
            size_t br = bit_reverse(i, log2_n);
            fwd_w[i] = psi_pows[br];
            fwd_w_shoup[i] = compute_shoup_52(fwd_w[i], prime);
            inv_w[i] = psi_inv_pows[br];
            inv_w_shoup[i] = compute_shoup_52(inv_w[i], prime);
        }

        // Precompute exact NTT(X^(N/4)), NTT(X^(N/2)), NTT(X^(3N/4)) for 0-level phase ops.
        auto make_monomial_ntt = [&](size_t deg, std::vector<uint64_t>& vals, std::vector<uint64_t>& shoup) {
            vals.assign(n, 0);
            vals[deg] = 1;
            forward_scalar(vals.data());
            shoup.resize(n);
            for (size_t i = 0; i < n; ++i) {
                shoup[i] = compute_shoup_52(vals[i], prime);
            }
        };
        make_monomial_ntt(n / 4, ntt_m1, ntt_m1_shoup);
        make_monomial_ntt(n / 2, ntt_m2, ntt_m2_shoup);
        make_monomial_ntt(3 * (n / 4), ntt_m3, ntt_m3_shoup);
    }

    void forward_scalar(uint64_t* a) const noexcept {
        const uint64_t q = mod.q;
        const uint64_t two_q = mod.two_q;
        size_t t = n;
        for (size_t m = 1; m < n; m <<= 1) {
            t >>= 1;
            for (size_t i = 0; i < m; ++i) {
                const size_t j1 = 2 * i * t;
                const size_t j2 = j1 + t;
                const uint64_t w = fwd_w[m + i];
                const uint64_t w_shoup = fwd_w_shoup[m + i];
                for (size_t j = j1; j < j2; ++j) {
                    uint64_t u = a[j];
                    if (u >= two_q) u -= two_q;
                    const uint64_t v = mod.mul_shoup_lazy_scalar(a[j + t], w, w_shoup);
                    a[j] = u + v;
                    a[j + t] = u + two_q - v;
                }
            }
        }
        for (size_t i = 0; i < n; ++i) {
            uint64_t x = a[i];
            if (x >= two_q) x -= two_q;
            if (x >= q) x -= q;
            a[i] = x;
        }
    }

    void inverse_scalar(uint64_t* a) const noexcept {
        const uint64_t q = mod.q;
        const uint64_t two_q = mod.two_q;
        size_t t = 1;
        for (size_t m = n; m > 1; m >>= 1) {
            const size_t h = m >> 1;
            size_t j1 = 0;
            for (size_t i = 0; i < h; ++i) {
                const size_t j2 = j1 + t;
                const uint64_t w = inv_w[h + i];
                const uint64_t w_shoup = inv_w_shoup[h + i];
                for (size_t j = j1; j < j2; ++j) {
                    const uint64_t u = a[j];
                    const uint64_t v = a[j + t];
                    uint64_t tx = u + v;
                    if (tx >= two_q) tx -= two_q;
                    a[j] = tx;
                    a[j + t] = mod.mul_shoup_lazy_scalar(u + two_q - v, w, w_shoup);
                }
                j1 += 2 * t;
            }
            t <<= 1;
        }
        for (size_t i = 0; i < n; ++i) {
            uint64_t x = mod.mul_shoup_lazy_scalar(a[i], n_inv, n_inv_shoup);
            if (x >= q) x -= q;
            a[i] = x;
        }
    }

    void forward_avx512(uint64_t* a) const noexcept {
#if SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN
        const uint64_t q = mod.q;
        const uint64_t two_q = mod.two_q;
        const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
        const __m512i v2q = _mm512_set1_epi64(static_cast<long long>(two_q));
        const __m512i vmask52 = _mm512_set1_epi64(static_cast<long long>(kIFMAMask));

        size_t t = n;
        for (size_t m = 1; m < n; m <<= 1) {
            t >>= 1;
            if (t >= 8) {
                for (size_t i = 0; i < m; ++i) {
                    const size_t j1 = 2 * i * t;
                    const size_t j2 = j1 + t;
                    const __m512i vw = _mm512_set1_epi64(static_cast<long long>(fwd_w[m + i]));
                    const __m512i vws = _mm512_set1_epi64(static_cast<long long>(fwd_w_shoup[m + i]));
                    for (size_t j = j1; j < j2; j += 8) {
                        __m512i vu = _mm512_loadu_si512(reinterpret_cast<const void*>(a + j));
                        const __mmask8 ge2q = _mm512_cmpge_epu64_mask(vu, v2q);
                        vu = _mm512_mask_sub_epi64(vu, ge2q, vu, v2q);
                        const __m512i vy = _mm512_loadu_si512(reinterpret_cast<const void*>(a + j + t));
                        const __m512i vv = mul_shoup_lazy_avx512(vy, vw, vws, vq, vmask52);
                        _mm512_storeu_si512(reinterpret_cast<void*>(a + j), _mm512_add_epi64(vu, vv));
                        _mm512_storeu_si512(
                            reinterpret_cast<void*>(a + j + t),
                            _mm512_sub_epi64(_mm512_add_epi64(vu, v2q), vv));
                    }
                }
            } else {
                // Final 3 stages (t = 4, 2, 1): bit-exact scalar butterfly (L1-resident, < 8% of work).
                for (size_t i = 0; i < m; ++i) {
                    const size_t j1 = 2 * i * t;
                    const size_t j2 = j1 + t;
                    const uint64_t w = fwd_w[m + i];
                    const uint64_t w_shoup = fwd_w_shoup[m + i];
                    for (size_t j = j1; j < j2; ++j) {
                        uint64_t u = a[j];
                        if (u >= two_q) u -= two_q;
                        const uint64_t v = mod.mul_shoup_lazy_scalar(a[j + t], w, w_shoup);
                        a[j] = u + v;
                        a[j + t] = u + two_q - v;
                    }
                }
            }
        }
        for (size_t i = 0; i < n; i += 8) {
            __m512i vx = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            const __mmask8 ge2q = _mm512_cmpge_epu64_mask(vx, v2q);
            vx = _mm512_mask_sub_epi64(vx, ge2q, vx, v2q);
            const __mmask8 geq = _mm512_cmpge_epu64_mask(vx, vq);
            vx = _mm512_mask_sub_epi64(vx, geq, vx, vq);
            _mm512_storeu_si512(reinterpret_cast<void*>(a + i), vx);
        }
#else
        forward_scalar(a);
#endif
    }

    void inverse_avx512(uint64_t* a) const noexcept {
#if SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN
        const uint64_t q = mod.q;
        const uint64_t two_q = mod.two_q;
        const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
        const __m512i v2q = _mm512_set1_epi64(static_cast<long long>(two_q));
        const __m512i vmask52 = _mm512_set1_epi64(static_cast<long long>(kIFMAMask));

        size_t t = 1;
        for (size_t m = n; m > 1; m >>= 1) {
            const size_t h = m >> 1;
            if (t >= 8) {
                size_t j1 = 0;
                for (size_t i = 0; i < h; ++i) {
                    const size_t j2 = j1 + t;
                    const __m512i vw = _mm512_set1_epi64(static_cast<long long>(inv_w[h + i]));
                    const __m512i vws = _mm512_set1_epi64(static_cast<long long>(inv_w_shoup[h + i]));
                    for (size_t j = j1; j < j2; j += 8) {
                        const __m512i vu = _mm512_loadu_si512(reinterpret_cast<const void*>(a + j));
                        const __m512i vv = _mm512_loadu_si512(reinterpret_cast<const void*>(a + j + t));
                        __m512i vtx = _mm512_add_epi64(vu, vv);
                        const __mmask8 ge2q = _mm512_cmpge_epu64_mask(vtx, v2q);
                        vtx = _mm512_mask_sub_epi64(vtx, ge2q, vtx, v2q);
                        _mm512_storeu_si512(reinterpret_cast<void*>(a + j), vtx);
                        const __m512i vdiff = _mm512_sub_epi64(_mm512_add_epi64(vu, v2q), vv);
                        _mm512_storeu_si512(
                            reinterpret_cast<void*>(a + j + t),
                            mul_shoup_lazy_avx512(vdiff, vw, vws, vq, vmask52));
                    }
                    j1 += 2 * t;
                }
            } else {
                size_t j1 = 0;
                for (size_t i = 0; i < h; ++i) {
                    const size_t j2 = j1 + t;
                    const uint64_t w = inv_w[h + i];
                    const uint64_t w_shoup = inv_w_shoup[h + i];
                    for (size_t j = j1; j < j2; ++j) {
                        const uint64_t u = a[j];
                        const uint64_t v = a[j + t];
                        uint64_t tx = u + v;
                        if (tx >= two_q) tx -= two_q;
                        a[j] = tx;
                        a[j + t] = mod.mul_shoup_lazy_scalar(u + two_q - v, w, w_shoup);
                    }
                    j1 += 2 * t;
                }
            }
            t <<= 1;
        }
        const __m512i vn_inv = _mm512_set1_epi64(static_cast<long long>(n_inv));
        const __m512i vn_inv_s = _mm512_set1_epi64(static_cast<long long>(n_inv_shoup));
        for (size_t i = 0; i < n; i += 8) {
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            __m512i vx = mul_shoup_lazy_avx512(va, vn_inv, vn_inv_s, vq, vmask52);
            const __mmask8 geq = _mm512_cmpge_epu64_mask(vx, vq);
            vx = _mm512_mask_sub_epi64(vx, geq, vx, vq);
            _mm512_storeu_si512(reinterpret_cast<void*>(a + i), vx);
        }
#else
        inverse_scalar(a);
#endif
    }

    void forward(uint64_t* a, IsaMode isa) const noexcept {
        if (isa == IsaMode::AVX512_IFMA) {
            forward_avx512(a);
        } else {
            forward_scalar(a);
        }
    }

    void inverse(uint64_t* a, IsaMode isa) const noexcept {
        if (isa == IsaMode::AVX512_IFMA) {
            inverse_avx512(a);
        } else {
            inverse_scalar(a);
        }
    }
};

// ============================================================================
// Bit-Exact Vectorized RNS Polynomial Kernels (Scalar + AVX-512IFMA)
// ============================================================================

inline void add_mod_vec(
    uint64_t* out,
    const uint64_t* a,
    const uint64_t* b,
    size_t n,
    const Modulus& mod,
    IsaMode isa) noexcept {
    const uint64_t q = mod.q;
    size_t i = 0;
#if SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN
    if (isa == IsaMode::AVX512_IFMA) {
        const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
        for (; i + 8 <= n; i += 8) {
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
            _mm512_storeu_si512(reinterpret_cast<void*>(out + i), add_mod_avx512(va, vb, vq));
        }
    }
#else
    (void)isa;
#endif
    for (; i < n; ++i) {
        uint64_t s = a[i] + b[i];
        if (s >= q) s -= q;
        out[i] = s;
    }
}

inline void sub_mod_vec(
    uint64_t* out,
    const uint64_t* a,
    const uint64_t* b,
    size_t n,
    const Modulus& mod,
    IsaMode isa) noexcept {
    const uint64_t q = mod.q;
    size_t i = 0;
#if SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN
    if (isa == IsaMode::AVX512_IFMA) {
        const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
        for (; i + 8 <= n; i += 8) {
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
            _mm512_storeu_si512(reinterpret_cast<void*>(out + i), sub_mod_avx512(va, vb, vq));
        }
    }
#else
    (void)isa;
#endif
    for (; i < n; ++i) {
        out[i] = (a[i] >= b[i]) ? (a[i] - b[i]) : (a[i] + q - b[i]);
    }
}

inline void neg_mod_vec(
    uint64_t* out,
    const uint64_t* a,
    size_t n,
    const Modulus& mod,
    IsaMode isa) noexcept {
    const uint64_t q = mod.q;
    size_t i = 0;
#if SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN
    if (isa == IsaMode::AVX512_IFMA) {
        const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
        const __m512i vz = _mm512_setzero_si512();
        for (; i + 8 <= n; i += 8) {
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            const __mmask8 nz = _mm512_cmpneq_epu64_mask(va, vz);
            const __m512i vr = _mm512_mask_sub_epi64(vz, nz, vq, va);
            _mm512_storeu_si512(reinterpret_cast<void*>(out + i), vr);
        }
    }
#else
    (void)isa;
#endif
    for (; i < n; ++i) {
        out[i] = (a[i] == 0) ? 0 : (q - a[i]);
    }
}

// out[i] = (a[i] * b_mont[i] * 2^-52) mod q. If b_mont[i] = (b[i] * 2^52) mod q,
// then out[i] = (a[i] * b[i]) mod q in ONE 6-instruction IFMA pass!
inline void mul_mont_vec(
    uint64_t* out,
    const uint64_t* a,
    const uint64_t* b_mont,
    size_t n,
    const Modulus& mod,
    IsaMode isa) noexcept {
    size_t i = 0;
#if SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN
    if (isa == IsaMode::AVX512_IFMA) {
        const __m512i vq = _mm512_set1_epi64(static_cast<long long>(mod.q));
        const __m512i vqi = _mm512_set1_epi64(static_cast<long long>(mod.q_inv_neg));
        for (; i + 8 <= n; i += 8) {
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b_mont + i));
            _mm512_storeu_si512(reinterpret_cast<void*>(out + i), mul_mont_avx512(va, vb, vq, vqi));
        }
    }
#else
    (void)isa;
#endif
    for (; i < n; ++i) {
        out[i] = mod.mul_mont_scalar(a[i], b_mont[i]);
    }
}

// acc[i] = (acc[i] + (a[i] * b_mont[i] * 2^-52)) mod q (hot key-switch inner product!).
inline void fma_mont_vec(
    uint64_t* acc,
    const uint64_t* a,
    const uint64_t* b_mont,
    size_t n,
    const Modulus& mod,
    IsaMode isa) noexcept {
    const uint64_t q = mod.q;
    size_t i = 0;
#if SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN
    if (isa == IsaMode::AVX512_IFMA) {
        const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
        const __m512i vqi = _mm512_set1_epi64(static_cast<long long>(mod.q_inv_neg));
        for (; i + 8 <= n; i += 8) {
            const __m512i vacc = _mm512_loadu_si512(reinterpret_cast<const void*>(acc + i));
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b_mont + i));
            const __m512i vp = mul_mont_avx512(va, vb, vq, vqi);
            _mm512_storeu_si512(reinterpret_cast<void*>(acc + i), add_mod_avx512(vacc, vp, vq));
        }
    }
#else
    (void)isa;
#endif
    for (; i < n; ++i) {
        uint64_t s = acc[i] + mod.mul_mont_scalar(a[i], b_mont[i]);
        if (s >= q) s -= q;
        acc[i] = s;
    }
}

// General exact standard-domain (a[i] * b[i]) mod q using dual Montgomery multiply.
inline void mul_mod_vec(
    uint64_t* out,
    const uint64_t* a,
    const uint64_t* b,
    size_t n,
    const Modulus& mod,
    IsaMode isa) noexcept {
    size_t i = 0;
#if SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN
    if (isa == IsaMode::AVX512_IFMA) {
        const __m512i vq = _mm512_set1_epi64(static_cast<long long>(mod.q));
        const __m512i vqi = _mm512_set1_epi64(static_cast<long long>(mod.q_inv_neg));
        const __m512i vr2 = _mm512_set1_epi64(static_cast<long long>(mod.r2_mod_q));
        for (; i + 8 <= n; i += 8) {
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
            const __m512i va_m = mul_mont_avx512(va, vr2, vq, vqi);
            _mm512_storeu_si512(reinterpret_cast<void*>(out + i), mul_mont_avx512(va_m, vb, vq, vqi));
        }
    }
#else
    (void)isa;
#endif
    for (; i < n; ++i) {
        out[i] = mod.mul_standard_scalar(a[i], b[i]);
    }
}

// out[i] = (a[i] * c) mod q using exact Shoup 52-bit lazy multiply + canonical reduction.
inline void mul_const_shoup_vec(
    uint64_t* out,
    const uint64_t* a,
    uint64_t c,
    uint64_t c_shoup,
    size_t n,
    const Modulus& mod,
    IsaMode isa) noexcept {
    const uint64_t q = mod.q;
    size_t i = 0;
#if SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN
    if (isa == IsaMode::AVX512_IFMA) {
        const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
        const __m512i vc = _mm512_set1_epi64(static_cast<long long>(c));
        const __m512i vcs = _mm512_set1_epi64(static_cast<long long>(c_shoup));
        const __m512i vmask52 = _mm512_set1_epi64(static_cast<long long>(kIFMAMask));
        for (; i + 8 <= n; i += 8) {
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            __m512i vr = mul_shoup_lazy_avx512(va, vc, vcs, vq, vmask52);
            const __mmask8 ge = _mm512_cmpge_epu64_mask(vr, vq);
            vr = _mm512_mask_sub_epi64(vr, ge, vr, vq);
            _mm512_storeu_si512(reinterpret_cast<void*>(out + i), vr);
        }
    }
#else
    (void)isa;
#endif
    for (; i < n; ++i) {
        uint64_t r = mod.mul_shoup_lazy_scalar(a[i], c, c_shoup);
        if (r >= q) r -= q;
        out[i] = r;
    }
}

// Elementwise precomputed Shoup vector multiply (for exact 0-level M=X^(N/4) NTT phase shift!).
inline void mul_vec_shoup(
    uint64_t* out,
    const uint64_t* a,
    const uint64_t* w,
    const uint64_t* w_shoup,
    size_t n,
    const Modulus& mod,
    IsaMode isa) noexcept {
    const uint64_t q = mod.q;
    size_t i = 0;
#if SLOTGRAPH_HAS_AVX512_IFMA_CODEGEN
    if (isa == IsaMode::AVX512_IFMA) {
        const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
        const __m512i vmask52 = _mm512_set1_epi64(static_cast<long long>(kIFMAMask));
        for (; i + 8 <= n; i += 8) {
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
            const __m512i vw = _mm512_loadu_si512(reinterpret_cast<const void*>(w + i));
            const __m512i vws = _mm512_loadu_si512(reinterpret_cast<const void*>(w_shoup + i));
            __m512i vr = mul_shoup_lazy_avx512(va, vw, vws, vq, vmask52);
            const __mmask8 ge = _mm512_cmpge_epu64_mask(vr, vq);
            vr = _mm512_mask_sub_epi64(vr, ge, vr, vq);
            _mm512_storeu_si512(reinterpret_cast<void*>(out + i), vr);
        }
    }
#else
    (void)isa;
#endif
    for (; i < n; ++i) {
        uint64_t r = mod.mul_shoup_lazy_scalar(a[i], w[i], w_shoup[i]);
        if (r >= q) r -= q;
        out[i] = r;
    }
}

// ============================================================================
// Lightweight Reusable Zero-Dep Thread Pool (1T Fast Path + 8T RNS-Limb Mode)
// ============================================================================

class LimbThreadPool {
public:
    explicit LimbThreadPool(size_t num_threads = 1) : num_threads_(std::max<size_t>(1, num_threads)) {
        if (num_threads_ > 1) {
            workers_.reserve(num_threads_ - 1);
            for (size_t w = 1; w < num_threads_; ++w) {
                workers_.emplace_back([this, w]() { worker_loop(w); });
            }
        }
    }

    ~LimbThreadPool() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++epoch_;
            }
            cv_start_.notify_all();
            for (auto& t : workers_) {
                if (t.joinable()) t.join();
            }
        }
    }

    LimbThreadPool(const LimbThreadPool&) = delete;
    LimbThreadPool& operator=(const LimbThreadPool&) = delete;

    size_t num_threads() const noexcept { return num_threads_; }

    template <typename Fn>
    void parallel_for(size_t count, Fn&& fn) {
        if (count == 0) return;
        if (num_threads_ <= 1 || count == 1) {
            for (size_t i = 0; i < count; ++i) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_count_ = count;
            next_idx_.store(0, std::memory_order_relaxed);
            current_fn_ = [&](size_t idx) { fn(idx); };
            remaining_workers_ = workers_.size();
            ++epoch_;
        }
        cv_start_.notify_all();
        // Main thread participates as worker 0.
        for (;;) {
            size_t i = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i);
        }
        // Strict single-mutex generation barrier: guarantees zero lost wakeups
        // and zero overlap between back-to-back parallel_for calls!
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return remaining_workers_ == 0; });
        current_fn_ = nullptr;
    }

private:
    void worker_loop(size_t /*worker_id*/) {
        uint64_t seen_epoch = 0;
        for (;;) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_start_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
            if (stop_) return;
            seen_epoch = epoch_;
            const size_t count = task_count_;
            auto fn = current_fn_;
            lk.unlock();

            for (;;) {
                size_t i = next_idx_.fetch_add(1, std::memory_order_relaxed);
                if (i >= count) break;
                fn(i);
            }

            lk.lock();
            if (--remaining_workers_ == 0) {
                cv_done_.notify_one();
            }
            lk.unlock();
        }
    }

    size_t num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t epoch_ = 0;
    size_t task_count_ = 0;
    size_t remaining_workers_ = 0;
    std::atomic<size_t> next_idx_{0};
    std::function<void(size_t)> current_fn_;
};

}  // namespace slotgraph_ckks

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
