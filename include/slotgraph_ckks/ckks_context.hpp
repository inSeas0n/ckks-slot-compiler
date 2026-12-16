#pragma once

// SlotGraph (E1) Phase 1 — Real RNS-CKKS Context, Canonical Embedding FFT,
// Ternary Secret Key + Discrete Gaussian RLWE Encryption/Decryption, and Exact HPS Rescaling.
// Mechanical Walls H1 (0 B GPU), H4 (zero-dep C++20), H5 (real RLWE noise & >=128-bit HE Std params).

#include "rns_ntt.hpp"

#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace slotgraph_ckks {

inline constexpr double kPi = 3.141592653589793238462643383279502884;

// ============================================================================
// Standard >=128-Bit HE Security RNS-CKKS Parameter Presets (All Primes < 2^50)
// ============================================================================

struct CKKSProfile {
    std::string name;
    size_t log2_n = 15;
    size_t dnum = 3;
    int scale_bits = 40;
    int security_bits = 128;
    double sigma = 3.2;  // Standard HE discrete Gaussian std-dev
    std::vector<int> q_bits;
    std::vector<int> p_bits;

    size_t ring_degree() const noexcept { return size_t{1} << log2_n; }
    size_t num_slots() const noexcept { return size_t{1} << (log2_n - 1); }
    size_t max_level() const noexcept { return q_bits.empty() ? 0 : (q_bits.size() - 1); }

    int total_log2_qp() const noexcept {
        int s = 0;
        for (int b : q_bits) s += b;
        for (int b : p_bits) s += b;
        return s;
    }

    // Fast unit-test profile (N=2^13, L=2, log2(QP)=211 <= 218 -> 128-bit HE Std).
    static CKKSProfile ckks_13_unit() {
        CKKSProfile p;
        p.name = "CKKS_13_d2_211_Unit";
        p.log2_n = 13;
        p.dnum = 2;
        p.scale_bits = 38;
        p.security_bits = 128;
        p.q_bits = {45, 38, 38};
        p.p_bits = {45, 45};
        return p;
    }

    // Compact multi-depth profile (N=2^14, L=6, log2(QP)=436 <= 438 -> 128-bit HE Std).
    static CKKSProfile ckks_14_compact() {
        CKKSProfile p;
        p.name = "CKKS_14_d3_436_Compact";
        p.log2_n = 14;
        p.dnum = 3;
        p.scale_bits = 40;
        p.security_bits = 128;
        p.q_bits = {49, 40, 40, 40, 40, 40, 40};
        p.p_bits = {49, 49, 49};
        return p;
    }

    // Primary Phase-1 End-to-End 3-Workload Profile:
    // N=2^15 (16,384 slots), L=12, dnum=3, scale=2^40, log2(QP)=755 <= 880 (strict 128-bit HE Std!).
    static CKKSProfile ckks_15_qwen_tile() {
        CKKSProfile p;
        p.name = "CKKS_15_d3_755_QwenTile";
        p.log2_n = 15;
        p.dnum = 3;
        p.scale_bits = 40;
        p.security_bits = 128;
        p.q_bits = {50, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40};  // 13 primes = 530 bits
        // dnum=3 -> digit sizes 5, 4, 4 -> max digit = 50 + 4*40 = 210 bits < 5*45 = 225 bits.
        p.p_bits = {45, 45, 45, 45, 45};  // 5 special primes = 225 bits (total 755 <= 880)
        return p;
    }

    // Full THOR/ResNet Calibration Profile:
    // N=2^16 (32,768 slots), L=24, dnum=3, scale=2^45, log2(QP)=1553 <= 1770 (strict 128-bit dense HE Std!).
    static CKKSProfile ckks_16_thor_resnet() {
        CKKSProfile p;
        p.name = "CKKS_16_d3_1553_THOR_ResNet";
        p.log2_n = 16;
        p.dnum = 3;
        p.scale_bits = 45;
        p.security_bits = 128;
        p.q_bits.reserve(25);
        p.q_bits.push_back(50);
        for (int i = 0; i < 24; ++i) p.q_bits.push_back(45);  // 50 + 24*45 = 1130 bits
        // dnum=3 -> digit sizes 9, 8, 8 -> max digit = 50 + 8*45 = 410 bits < 9*47 = 423 bits.
        p.p_bits.assign(9, 47);  // 423 bits (total 1553 <= 1770)
        return p;
    }
};

// ============================================================================
// Exact O(N log N) Radix-2 Canonical Embedding FFT (Encode / Decode)
// ============================================================================

struct CanonicalFFT {
    size_t n = 0;
    size_t slots = 0;
    int log2_s = 0;
    std::vector<size_t> rot_perm;      // rot_perm[j] = ((5^j mod 2N) - 1) / 4
    std::vector<size_t> bitrev_s;      // bit-reversal of length S = N/2
    std::vector<std::complex<double>> twist_fwd;  // exp(+i * pi * k / N)
    std::vector<std::complex<double>> twist_inv;  // exp(-i * pi * k / N)
    std::vector<std::complex<double>> fft_tw_fwd; // exp(+i * 2*pi * m / len)
    std::vector<std::complex<double>> fft_tw_inv; // exp(-i * 2*pi * m / len)

    CanonicalFFT() = default;

    explicit CanonicalFFT(size_t ring_degree)
        : n(ring_degree), slots(ring_degree / 2) {
        log2_s = 0;
        while ((size_t{1} << log2_s) < slots) ++log2_s;

        rot_perm.resize(slots);
        const uint64_t two_n = 2ULL * static_cast<uint64_t>(n);
        uint64_t cur = 1;
        for (size_t j = 0; j < slots; ++j) {
            rot_perm[j] = static_cast<size_t>((cur - 1ULL) / 4ULL);
            cur = (cur * 5ULL) % two_n;
        }

        bitrev_s.resize(slots);
        for (size_t i = 0; i < slots; ++i) {
            bitrev_s[i] = bit_reverse(i, log2_s);
        }

        twist_fwd.resize(slots);
        twist_inv.resize(slots);
        for (size_t k = 0; k < slots; ++k) {
            const double ang = kPi * static_cast<double>(k) / static_cast<double>(n);
            const double c = std::cos(ang);
            const double s = std::sin(ang);
            twist_fwd[k] = {c, s};
            twist_inv[k] = {c, -s};
        }

        // Precompute radix-2 twiddles for all stages len = 2, 4, ..., slots.
        fft_tw_fwd.resize(slots);
        fft_tw_inv.resize(slots);
        for (size_t half = 1; half < slots; half <<= 1) {
            const double step = kPi / static_cast<double>(half);
            for (size_t k = 0; k < half; ++k) {
                const double ang = step * static_cast<double>(k);
                const double c = std::cos(ang);
                const double s = std::sin(ang);
                fft_tw_fwd[half + k] = {c, s};
                fft_tw_inv[half + k] = {c, -s};
            }
        }
    }

    void radix2_fft(std::vector<std::complex<double>>& a, bool inverse) const noexcept {
        for (size_t i = 0; i < slots; ++i) {
            const size_t j = bitrev_s[i];
            if (i < j) std::swap(a[i], a[j]);
        }
        const auto& tw = inverse ? fft_tw_inv : fft_tw_fwd;
        for (size_t half = 1; half < slots; half <<= 1) {
            const size_t step = half << 1;
            for (size_t base = 0; base < slots; base += step) {
                for (size_t k = 0; k < half; ++k) {
                    const auto u = a[base + k];
                    const auto v = a[base + k + half] * tw[half + k];
                    a[base + k] = u + v;
                    a[base + k + half] = u - v;
                }
            }
        }
        if (inverse) {
            const double inv_s = 1.0 / static_cast<double>(slots);
            for (size_t i = 0; i < slots; ++i) {
                a[i] *= inv_s;
            }
        }
    }

    // Inverse canonical embedding: complex slot vector z (length <= S) -> real polynomial coeffs (length N).
    void encode_to_real(
        const std::complex<double>* z,
        size_t z_len,
        double scale,
        std::vector<double>& out_coeffs) const {
        if (z_len > slots) {
            throw std::invalid_argument("Slot vector length exceeds N/2");
        }
        std::vector<std::complex<double>> buf(slots, {0.0, 0.0});
        for (size_t j = 0; j < z_len; ++j) {
            buf[rot_perm[j]] = z[j];
        }
        radix2_fft(buf, true);
        out_coeffs.resize(n);
        for (size_t k = 0; k < slots; ++k) {
            const auto a = buf[k] * twist_inv[k];
            out_coeffs[k] = a.real() * scale;
            out_coeffs[k + slots] = a.imag() * scale;
        }
    }

    // Forward canonical embedding: real polynomial coeffs (length N) -> complex slot vector z (length S).
    void decode_from_real(
        const double* coeffs,
        double inv_scale,
        std::vector<std::complex<double>>& out_z) const {
        std::vector<std::complex<double>> buf(slots);
        for (size_t k = 0; k < slots; ++k) {
            const std::complex<double> a(coeffs[k] * inv_scale, coeffs[k + slots] * inv_scale);
            buf[k] = a * twist_fwd[k];
        }
        radix2_fft(buf, false);
        out_z.resize(slots);
        for (size_t j = 0; j < slots; ++j) {
            out_z[j] = buf[rot_perm[j]];
        }
    }
};

// ============================================================================
// Exact RNS Base Conversion Table (HPS Floating-Point Quotient Correction)
// ============================================================================

struct BaseConvPlan {
    std::vector<Modulus> src_mods;
    std::vector<Modulus> dst_mods;
    // src_inv_hat[i] = ((M / m_i)^{-1}) mod m_i
    std::vector<uint64_t> src_inv_hat;
    std::vector<uint64_t> src_inv_hat_shoup;
    // hat_mod_dst[i * dst_len + j] = (M / m_i) mod dst_j (pre-scaled by 2^52 mod dst_j for Mont!)
    std::vector<uint64_t> hat_mod_dst_mont;
    // M_mod_dst[j] = (prod m_i) mod dst_j
    std::vector<uint64_t> m_mod_dst;
    std::vector<double> inv_src_q;

    BaseConvPlan() = default;

    BaseConvPlan(const std::vector<Modulus>& src, const std::vector<Modulus>& dst)
        : src_mods(src), dst_mods(dst) {
        const size_t sr = src.size();
        const size_t dr = dst.size();
        src_inv_hat.resize(sr);
        src_inv_hat_shoup.resize(sr);
        hat_mod_dst_mont.resize(sr * dr);
        m_mod_dst.resize(dr);
        inv_src_q.resize(sr);

        for (size_t i = 0; i < sr; ++i) {
            uint64_t hat_i = 1;
            for (size_t k = 0; k < sr; ++k) {
                if (k != i) {
                    hat_i = mul_mod_u64(hat_i, src[k].q % src[i].q, src[i].q);
                }
            }
            src_inv_hat[i] = inv_mod_prime(hat_i, src[i].q);
            src_inv_hat_shoup[i] = compute_shoup_52(src_inv_hat[i], src[i].q);
            inv_src_q[i] = 1.0 / static_cast<double>(src[i].q);
        }

        for (size_t j = 0; j < dr; ++j) {
            const uint64_t qj = dst[j].q;
            uint64_t prod_all = 1;
            for (size_t i = 0; i < sr; ++i) {
                prod_all = mul_mod_u64(prod_all, src[i].q % qj, qj);
                uint64_t hat_ij = 1;
                for (size_t k = 0; k < sr; ++k) {
                    if (k != i) {
                        hat_ij = mul_mod_u64(hat_ij, src[k].q % qj, qj);
                    }
                }
                hat_mod_dst_mont[i * dr + j] = dst[j].to_mont(hat_ij);
            }
            m_mod_dst[j] = prod_all;
        }
    }

    // Exact signed-CRT basis conversion of N coefficients from src_mods to dst_mods.
    // src_limbs: flat [sr * n] in coefficient domain; dst_limbs: flat [dr * n] output in coeff domain.
    void convert_exact_signed(
        const uint64_t* src_limbs,
        uint64_t* dst_limbs,
        size_t n,
        IsaMode isa,
        LimbThreadPool* pool = nullptr) const {
        (void)isa;
        const size_t sr = src_mods.size();
        const size_t dr = dst_mods.size();
        if (sr == 0 || dr == 0) return;

        // Precompute centered xi[i][t] in (-m_i/2, m_i/2] and exact rounding quotient v[t].
        std::vector<int64_t> xi(sr * n);
        std::vector<int64_t> v_arr(n, 0);
        std::vector<double> frac_sum(n, 0.0);

        auto run_src = [&](size_t i) {
            const Modulus& mi = src_mods[i];
            const uint64_t q = mi.q;
            const uint64_t half_q = q >> 1;
            const uint64_t inv_h = src_inv_hat[i];
            const uint64_t inv_hs = src_inv_hat_shoup[i];
            const uint64_t* s_ptr = src_limbs + i * n;
            int64_t* xi_ptr = xi.data() + i * n;

            for (size_t t = 0; t < n; ++t) {
                uint64_t r = mi.mul_shoup_lazy_scalar(s_ptr[t], inv_h, inv_hs);
                if (r >= q) r -= q;
                xi_ptr[t] = (r > half_q) ? (static_cast<int64_t>(r) - static_cast<int64_t>(q))
                                         : static_cast<int64_t>(r);
            }
        };
        if (pool) {
            pool->parallel_for(sr, run_src);
        } else {
            for (size_t i = 0; i < sr; ++i) run_src(i);
        }

        for (size_t i = 0; i < sr; ++i) {
            const double inv_qf = inv_src_q[i];
            const int64_t* xi_ptr = xi.data() + i * n;
            for (size_t t = 0; t < n; ++t) {
                frac_sum[t] += static_cast<double>(xi_ptr[t]) * inv_qf;
            }
        }
        for (size_t t = 0; t < n; ++t) {
            v_arr[t] = static_cast<int64_t>(std::llround(frac_sum[t]));
        }

        // Reconstruct mod dst_j for each target limb j (parallelized across target limbs!).
        auto run_dst = [&](size_t j) {
            const Modulus& dj = dst_mods[j];
            const uint64_t qj = dj.q;
            const uint64_t m_qj = m_mod_dst[j];
            uint64_t* d_ptr = dst_limbs + j * n;
            std::fill(d_ptr, d_ptr + n, 0ULL);

            for (size_t i = 0; i < sr; ++i) {
                const uint64_t hat_m = hat_mod_dst_mont[i * dr + j];
                const int64_t* xi_ptr = xi.data() + i * n;
                for (size_t t = 0; t < n; ++t) {
                    const int64_t sv = xi_ptr[t];
                    uint64_t r_mod = 0;
                    if (sv >= 0) {
                        r_mod = static_cast<uint64_t>(sv) % qj;
                    } else {
                        const uint64_t mag = static_cast<uint64_t>(-sv) % qj;
                        r_mod = (mag == 0) ? 0 : (qj - mag);
                    }
                    const uint64_t term = dj.mul_mont_scalar(r_mod, hat_m);
                    uint64_t acc = d_ptr[t] + term;
                    if (acc >= qj) acc -= qj;
                    d_ptr[t] = acc;
                }
            }
            for (size_t t = 0; t < n; ++t) {
                const int64_t vv = v_arr[t];
                if (vv > 0) {
                    const uint64_t sub = mul_mod_u64(static_cast<uint64_t>(vv) % qj, m_qj, qj);
                    d_ptr[t] = (d_ptr[t] >= sub) ? (d_ptr[t] - sub) : (d_ptr[t] + qj - sub);
                } else if (vv < 0) {
                    const uint64_t add = mul_mod_u64(static_cast<uint64_t>(-vv) % qj, m_qj, qj);
                    uint64_t s = d_ptr[t] + add;
                    if (s >= qj) s -= qj;
                    d_ptr[t] = s;
                }
            }
        };
        if (pool) {
            pool->parallel_for(dr, run_dst);
        } else {
            for (size_t j = 0; j < dr; ++j) run_dst(j);
        }
    }
};

// ============================================================================
// Core RNS-CKKS Data Structures (PolyRNS, Plaintext, Ciphertext, SecretKey)
// ============================================================================

struct PolyRNS {
    size_t n = 0;
    size_t num_limbs = 0;
    bool is_ntt = true;
    std::vector<uint64_t> data;  // flat [num_limbs * n]

    PolyRNS() = default;
    PolyRNS(size_t ring_n, size_t limbs, bool ntt = true)
        : n(ring_n), num_limbs(limbs), is_ntt(ntt), data(limbs * ring_n, 0ULL) {}

    uint64_t* limb(size_t j) noexcept { return data.data() + j * n; }
    const uint64_t* limb(size_t j) const noexcept { return data.data() + j * n; }
};

struct Plaintext {
    PolyRNS poly_mont;  // Pre-scaled by 2^52 mod q_j in NTT domain for 1-IFMA PMult!
    size_t level = 0;
    double scale = 1.0;
};

struct Ciphertext {
    PolyRNS c0;  // NTT form, active limbs 0..level
    PolyRNS c1;  // NTT form, active limbs 0..level
    size_t level = 0;
    double scale = 1.0;
};

struct SecretKey {
    std::vector<int8_t> coeffs;  // Ternary s in {-1, 0, 1}^N
    PolyRNS s_ntt;               // s in NTT over all Q + P limbs
    PolyRNS s_ntt_mont;          // s * 2^52 in NTT over all Q + P limbs
};

// ============================================================================
// RNS-CKKS Context: Primes, NTTs, Galois Permutations, KeyGen, Encrypt/Decrypt
// ============================================================================

class CKKSContext {
public:
    CKKSProfile profile;
    size_t n = 0;
    size_t slots = 0;
    size_t num_q = 0;
    size_t num_p = 0;
    size_t total_limbs = 0;
    IsaMode isa = IsaMode::AVX512_IFMA;
    std::unique_ptr<LimbThreadPool> pool;

    std::vector<NTTPlan> q_ntts;
    std::vector<NTTPlan> p_ntts;
    std::vector<Modulus> q_mods;
    std::vector<Modulus> p_mods;
    std::vector<NTTPlan*> all_ntts;  // [0..num_q-1] = Q, [num_q..total_limbs-1] = P

    CanonicalFFT fft;

    // Digit partitioning for hybrid key-switching (dnum digits).
    size_t digit_size = 0;
    size_t num_digits = 0;
    std::vector<std::vector<size_t>> digit_limbs;  // digit_limbs[d] = Q limb indices in digit d

    // Precomputed constants for exact rescaling: q_ell^{-1} mod q_j (with Shoup)
    // and (floor(q_ell / 2) mod q_j).
    std::vector<std::vector<uint64_t>> q_inv_table;
    std::vector<std::vector<uint64_t>> q_inv_shoup_table;
    std::vector<std::vector<uint64_t>> q_half_mod_j;

    // Precomputed constants for ModDown: P^{-1} mod q_j (with Shoup) and P mod q_j.
    std::vector<uint64_t> p_inv_mod_q;
    std::vector<uint64_t> p_inv_mod_q_shoup;
    BaseConvPlan moddown_bconv;

    // Exact NTT-domain Galois permutation tables cached by odd automorphism g in Z_{2N}^*.
    // Key: (limb_index_independent? NO! psi differs per prime, BUT the exponent e_i of psi^(e_i)
    // at NTT slot i depends ONLY on N (bit-reversal of i!), independent of prime q!).
    std::vector<size_t> ntt_slot_exp;  // odd exponent e_i in [1, 2N-1] evaluated at NTT index i
    std::vector<size_t> exp_to_ntt_slot;  // inverse map: (e - 1)/2 -> NTT index i
    mutable std::mutex galois_perm_mu_;
    mutable std::map<uint64_t, std::vector<size_t>> galois_perm_cache;

    explicit CKKSContext(
        const CKKSProfile& prof,
        IsaMode requested_isa = IsaMode::AUTO,
        size_t num_threads = 1)
        : profile(prof),
          n(prof.ring_degree()),
          slots(prof.num_slots()),
          num_q(prof.q_bits.size()),
          num_p(prof.p_bits.size()),
          total_limbs(prof.q_bits.size() + prof.p_bits.size()),
          isa(resolve_isa(requested_isa)),
          pool(std::make_unique<LimbThreadPool>(num_threads)),
          fft(prof.ring_degree()) {
        std::vector<int> all_bits = prof.q_bits;
        all_bits.insert(all_bits.end(), prof.p_bits.begin(), prof.p_bits.end());
        auto all_primes = generate_ntt_primes(n, all_bits);

        q_ntts.reserve(num_q);
        q_mods.reserve(num_q);
        for (size_t j = 0; j < num_q; ++j) {
            q_ntts.emplace_back(n, all_primes[j]);
            q_mods.push_back(q_ntts.back().mod);
        }
        p_ntts.reserve(num_p);
        p_mods.reserve(num_p);
        for (size_t k = 0; k < num_p; ++k) {
            p_ntts.emplace_back(n, all_primes[num_q + k]);
            p_mods.push_back(p_ntts.back().mod);
        }
        all_ntts.reserve(total_limbs);
        for (size_t j = 0; j < num_q; ++j) all_ntts.push_back(&q_ntts[j]);
        for (size_t k = 0; k < num_p; ++k) all_ntts.push_back(&p_ntts[k]);

        // Partition Q limbs into dnum hybrid key-switching digits.
        num_digits = std::max<size_t>(1, std::min(prof.dnum, num_q));
        digit_size = (num_q + num_digits - 1) / num_digits;
        digit_limbs.resize(num_digits);
        for (size_t j = 0; j < num_q; ++j) {
            const size_t d = std::min(j / digit_size, num_digits - 1);
            digit_limbs[d].push_back(j);
        }

        // Precompute exact rescaling inverses q_ell^{-1} mod q_j.
        q_inv_table.assign(num_q, std::vector<uint64_t>(num_q, 0));
        q_inv_shoup_table.assign(num_q, std::vector<uint64_t>(num_q, 0));
        q_half_mod_j.assign(num_q, std::vector<uint64_t>(num_q, 0));
        for (size_t ell = 1; ell < num_q; ++ell) {
            const uint64_t q_top = q_mods[ell].q;
            const uint64_t half_top = q_top >> 1;
            for (size_t j = 0; j < ell; ++j) {
                const uint64_t qj = q_mods[j].q;
                const uint64_t inv = inv_mod_prime(q_top % qj, qj);
                q_inv_table[ell][j] = inv;
                q_inv_shoup_table[ell][j] = compute_shoup_52(inv, qj);
                q_half_mod_j[ell][j] = half_top % qj;
            }
        }

        // Precompute ModDown constants: P^{-1} mod q_j and P -> Q BaseConvPlan.
        p_inv_mod_q.resize(num_q);
        p_inv_mod_q_shoup.resize(num_q);
        for (size_t j = 0; j < num_q; ++j) {
            const uint64_t qj = q_mods[j].q;
            uint64_t p_mod_qj = 1;
            for (size_t k = 0; k < num_p; ++k) {
                p_mod_qj = mul_mod_u64(p_mod_qj, p_mods[k].q % qj, qj);
            }
            p_inv_mod_q[j] = inv_mod_prime(p_mod_qj, qj);
            p_inv_mod_q_shoup[j] = compute_shoup_52(p_inv_mod_q[j], qj);
        }
        moddown_bconv = BaseConvPlan(p_mods, q_mods);

        // Empirically extract exact NTT evaluation exponents e_i from NTT(X) on prime 0
        // (guaranteed 100% consistent with Harvey bit-reversal order across all primes!).
        init_ntt_galois_map();
    }

    const std::vector<size_t>& get_galois_perm(uint64_t g) const {
        const uint64_t two_n = 2ULL * static_cast<uint64_t>(n);
        g %= two_n;
        std::lock_guard<std::mutex> lk(galois_perm_mu_);
        auto it = galois_perm_cache.find(g);
        if (it != galois_perm_cache.end()) {
            return it->second;
        }
        std::vector<size_t> perm(n);
        for (size_t i = 0; i < n; ++i) {
            // sigma_g(a)(psi^e_i) = a(psi^(e_i * g mod 2N))
            const uint64_t target_exp = (static_cast<uint64_t>(ntt_slot_exp[i]) * g) % two_n;
            perm[i] = exp_to_ntt_slot[static_cast<size_t>((target_exp - 1ULL) >> 1)];
        }
        auto [ins_it, _] = galois_perm_cache.emplace(g, std::move(perm));
        return ins_it->second;
    }

    uint64_t rotation_galois_elt(int step) const noexcept {
        const uint64_t two_n = 2ULL * static_cast<uint64_t>(n);
        const int s_mod = ((step % static_cast<int>(slots)) + static_cast<int>(slots)) % static_cast<int>(slots);
        return pow_mod_u64(5ULL, static_cast<uint64_t>(s_mod), two_n);
    }

    uint64_t conj_galois_elt() const noexcept {
        return 2ULL * static_cast<uint64_t>(n) - 1ULL;
    }

    // Apply NTT-domain Galois automorphism sigma_g to a single limb.
    void apply_galois_limb(uint64_t* out, const uint64_t* in, uint64_t g) const {
        const auto& perm = get_galois_perm(g);
        for (size_t i = 0; i < n; ++i) {
            out[i] = in[perm[i]];
        }
    }

    // Exact coefficient-domain Galois automorphism (used as ground-truth parity reference in tests!).
    void apply_galois_coeff_ref(uint64_t* out, const uint64_t* in, uint64_t g, uint64_t q) const {
        const uint64_t two_n = 2ULL * static_cast<uint64_t>(n);
        std::fill(out, out + n, 0ULL);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t pos = (static_cast<uint64_t>(i) * g) % two_n;
            if (pos < n) {
                out[pos] = in[i];
            } else {
                const uint64_t v = in[i];
                out[pos - n] = (v == 0) ? 0 : (q - v);
            }
        }
    }

    // Generate deterministic ternary secret key s in {-1, 0, 1}^N (Hamming density 1/2).
    SecretKey keygen(uint64_t seed = 20261215ULL) const {
        std::mt19937_64 rng(seed);
        SecretKey sk;
        sk.coeffs.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t r = rng() & 3ULL;
            sk.coeffs[i] = (r == 0) ? int8_t{-1} : ((r == 1) ? int8_t{1} : int8_t{0});
        }
        sk.s_ntt = PolyRNS(n, total_limbs, true);
        sk.s_ntt_mont = PolyRNS(n, total_limbs, true);
        pool->parallel_for(total_limbs, [&](size_t j) {
            const NTTPlan& plan = *all_ntts[j];
            const uint64_t q = plan.mod.q;
            uint64_t* dst = sk.s_ntt.limb(j);
            for (size_t i = 0; i < n; ++i) {
                dst[i] = (sk.coeffs[i] < 0) ? (q - 1ULL) : static_cast<uint64_t>(sk.coeffs[i]);
            }
            plan.forward(dst, isa);
            uint64_t* dst_m = sk.s_ntt_mont.limb(j);
            for (size_t i = 0; i < n; ++i) {
                dst_m[i] = plan.mod.to_mont(dst[i]);
            }
        });
        return sk;
    }

    // Encode complex slots into a level-matched Montgomery-prescaled Plaintext.
    Plaintext encode(
        const std::vector<std::complex<double>>& z,
        size_t level,
        double scale = 0.0) const {
        if (level >= num_q) {
            throw std::invalid_argument("Plaintext level out of range");
        }
        if (scale <= 0.0) {
            scale = std::ldexp(1.0, profile.scale_bits);
        }
        std::vector<double> real_coeffs;
        fft.encode_to_real(z.data(), z.size(), scale, real_coeffs);

        std::vector<int64_t> rounded(n);
        for (size_t i = 0; i < n; ++i) {
            rounded[i] = static_cast<int64_t>(std::llround(real_coeffs[i]));
        }

        Plaintext pt;
        pt.level = level;
        pt.scale = scale;
        pt.poly_mont = PolyRNS(n, level + 1, true);
        pool->parallel_for(level + 1, [&](size_t j) {
            const NTTPlan& plan = q_ntts[j];
            const uint64_t q = plan.mod.q;
            uint64_t* limb = pt.poly_mont.limb(j);
            for (size_t i = 0; i < n; ++i) {
                const int64_t v = rounded[i];
                if (v >= 0) {
                    limb[i] = static_cast<uint64_t>(v) % q;
                } else {
                    const uint64_t mag = static_cast<uint64_t>(-v) % q;
                    limb[i] = (mag == 0) ? 0 : (q - mag);
                }
            }
            plan.forward(limb, isa);
            for (size_t i = 0; i < n; ++i) {
                limb[i] = plan.mod.to_mont(limb[i]);
            }
        });
        return pt;
    }

    // Encode a uniform complex constant c across all slots (0-FFT fast path).
    Plaintext encode_constant(std::complex<double> c, size_t level, double scale = 0.0) const {
        std::vector<std::complex<double>> z(slots, c);
        return encode(z, level, scale);
    }

    // Real secret-key RLWE encryption: ct = (-a*s + m + e, a) mod Q_level with discrete Gaussian e (sigma=3.2).
    Ciphertext encrypt(
        const std::vector<std::complex<double>>& z,
        const SecretKey& sk,
        uint64_t rng_seed,
        size_t level = SIZE_MAX,
        double scale = 0.0) const {
        if (level == SIZE_MAX) level = profile.max_level();
        if (level >= num_q) throw std::invalid_argument("Encrypt level out of range");
        if (scale <= 0.0) scale = std::ldexp(1.0, profile.scale_bits);

        std::vector<double> real_coeffs;
        fft.encode_to_real(z.data(), z.size(), scale, real_coeffs);

        std::mt19937_64 rng(rng_seed);
        std::normal_distribution<double> gauss(0.0, profile.sigma);
        std::vector<int64_t> m_plus_e(n);
        for (size_t i = 0; i < n; ++i) {
            const int64_t m_i = static_cast<int64_t>(std::llround(real_coeffs[i]));
            const int64_t e_i = static_cast<int64_t>(std::llround(gauss(rng)));
            m_plus_e[i] = m_i + e_i;
        }

        // Pre-draw per-limb deterministic seeds for thread-safe uniform a_j sampling.
        std::vector<uint64_t> limb_seeds(level + 1);
        for (size_t j = 0; j <= level; ++j) limb_seeds[j] = rng();

        Ciphertext ct;
        ct.level = level;
        ct.scale = scale;
        ct.c0 = PolyRNS(n, level + 1, true);
        ct.c1 = PolyRNS(n, level + 1, true);

        pool->parallel_for(level + 1, [&](size_t j) {
            const NTTPlan& plan = q_ntts[j];
            const uint64_t q = plan.mod.q;
            std::mt19937_64 lrng(limb_seeds[j]);
            std::uniform_int_distribution<uint64_t> udist(0, q - 1);

            uint64_t* c1j = ct.c1.limb(j);
            for (size_t i = 0; i < n; ++i) {
                c1j[i] = udist(lrng);
            }
            // c1j is already uniform in NTT domain.
            // Compute m_plus_e mod q in NTT domain.
            uint64_t* c0j = ct.c0.limb(j);
            for (size_t i = 0; i < n; ++i) {
                const int64_t v = m_plus_e[i];
                if (v >= 0) {
                    c0j[i] = static_cast<uint64_t>(v) % q;
                } else {
                    const uint64_t mag = static_cast<uint64_t>(-v) % q;
                    c0j[i] = (mag == 0) ? 0 : (q - mag);
                }
            }
            plan.forward(c0j, isa);

            // c0 = m_plus_e - c1 * s (mod q)
            std::vector<uint64_t> a_s(n);
            mul_mont_vec(a_s.data(), c1j, sk.s_ntt_mont.limb(j), n, plan.mod, isa);
            sub_mod_vec(c0j, c0j, a_s.data(), n, plan.mod, isa);
        });
        return ct;
    }

    // Real secret-key RLWE decryption: m + e = c0 + c1*s (mod q_0), centered lift -> Canonical FFT decode.
    std::vector<std::complex<double>> decrypt(const Ciphertext& ct, const SecretKey& sk) const {
        // Limb 0 (q_0 ~ 2^50) holds the full message + integer headroom whenever |m| < q_0 / (2 * scale).
        const NTTPlan& plan0 = q_ntts[0];
        const uint64_t q0 = plan0.mod.q;
        const uint64_t half_q0 = q0 >> 1;

        std::vector<uint64_t> dec(n);
        mul_mont_vec(dec.data(), ct.c1.limb(0), sk.s_ntt_mont.limb(0), n, plan0.mod, isa);
        add_mod_vec(dec.data(), dec.data(), ct.c0.limb(0), n, plan0.mod, isa);
        plan0.inverse(dec.data(), isa);

        std::vector<double> real_coeffs(n);
        for (size_t i = 0; i < n; ++i) {
            const uint64_t v = dec[i];
            real_coeffs[i] = (v > half_q0)
                                 ? static_cast<double>(static_cast<int64_t>(v) - static_cast<int64_t>(q0))
                                 : static_cast<double>(v);
        }
        std::vector<std::complex<double>> out;
        fft.decode_from_real(real_coeffs.data(), 1.0 / ct.scale, out);
        return out;
    }

    // ========================================================================
    // Basic Ciphertext Arithmetic & Exact 0-Level Monomial Phase Ops
    // ========================================================================

    Ciphertext add(const Ciphertext& a, const Ciphertext& b) const {
        const size_t lv = std::min(a.level, b.level);
        Ciphertext out;
        out.level = lv;
        out.scale = a.scale;
        out.c0 = PolyRNS(n, lv + 1, true);
        out.c1 = PolyRNS(n, lv + 1, true);
        pool->parallel_for(lv + 1, [&](size_t j) {
            add_mod_vec(out.c0.limb(j), a.c0.limb(j), b.c0.limb(j), n, q_mods[j], isa);
            add_mod_vec(out.c1.limb(j), a.c1.limb(j), b.c1.limb(j), n, q_mods[j], isa);
        });
        return out;
    }

    void add_inplace(Ciphertext& a, const Ciphertext& b) const {
        const size_t lv = std::min(a.level, b.level);
        a.level = lv;
        a.c0.num_limbs = lv + 1;
        a.c1.num_limbs = lv + 1;
        pool->parallel_for(lv + 1, [&](size_t j) {
            add_mod_vec(a.c0.limb(j), a.c0.limb(j), b.c0.limb(j), n, q_mods[j], isa);
            add_mod_vec(a.c1.limb(j), a.c1.limb(j), b.c1.limb(j), n, q_mods[j], isa);
        });
    }

    Ciphertext sub(const Ciphertext& a, const Ciphertext& b) const {
        const size_t lv = std::min(a.level, b.level);
        Ciphertext out;
        out.level = lv;
        out.scale = a.scale;
        out.c0 = PolyRNS(n, lv + 1, true);
        out.c1 = PolyRNS(n, lv + 1, true);
        pool->parallel_for(lv + 1, [&](size_t j) {
            sub_mod_vec(out.c0.limb(j), a.c0.limb(j), b.c0.limb(j), n, q_mods[j], isa);
            sub_mod_vec(out.c1.limb(j), a.c1.limb(j), b.c1.limb(j), n, q_mods[j], isa);
        });
        return out;
    }

    Ciphertext negate(const Ciphertext& a) const {
        Ciphertext out;
        out.level = a.level;
        out.scale = a.scale;
        out.c0 = PolyRNS(n, a.level + 1, true);
        out.c1 = PolyRNS(n, a.level + 1, true);
        pool->parallel_for(a.level + 1, [&](size_t j) {
            neg_mod_vec(out.c0.limb(j), a.c0.limb(j), n, q_mods[j], isa);
            neg_mod_vec(out.c1.limb(j), a.c1.limb(j), n, q_mods[j], isa);
        });
        return out;
    }

    Ciphertext add_plain(const Ciphertext& a, const Plaintext& pt) const {
        const size_t lv = std::min(a.level, pt.level);
        Ciphertext out = a;
        out.level = lv;
        out.c0.num_limbs = lv + 1;
        out.c1.num_limbs = lv + 1;
        // Convert Montgomery-prescaled pt back to standard domain (mul_mont by 1) and add to c0.
        pool->parallel_for(lv + 1, [&](size_t j) {
            const Modulus& m = q_mods[j];
            uint64_t* c0j = out.c0.limb(j);
            const uint64_t* ptj = pt.poly_mont.limb(j);
            for (size_t i = 0; i < n; ++i) {
                const uint64_t p_std = m.mul_mont_scalar(ptj[i], 1ULL);
                uint64_t s = c0j[i] + p_std;
                if (s >= m.q) s -= m.q;
                c0j[i] = s;
            }
        });
        return out;
    }

    // Plaintext-Ciphertext Multiply (unrescaled): 1 IFMA Montgomery pass per limb!
    Ciphertext mult_plain(const Ciphertext& a, const Plaintext& pt) const {
        const size_t lv = std::min(a.level, pt.level);
        Ciphertext out;
        out.level = lv;
        out.scale = a.scale * pt.scale;
        out.c0 = PolyRNS(n, lv + 1, true);
        out.c1 = PolyRNS(n, lv + 1, true);
        pool->parallel_for(lv + 1, [&](size_t j) {
            mul_mont_vec(out.c0.limb(j), a.c0.limb(j), pt.poly_mont.limb(j), n, q_mods[j], isa);
            mul_mont_vec(out.c1.limb(j), a.c1.limb(j), pt.poly_mont.limb(j), n, q_mods[j], isa);
        });
        return out;
    }

    // Exact 0-level, 0-noise, 0-keyswitch multiplication by M^pow = X^(pow * N/4) (pow in {1, 2, 3}).
    Ciphertext mul_phase_m(const Ciphertext& a, int pow_m = 1) const {
        const int p = ((pow_m % 4) + 4) % 4;
        if (p == 0) return a;
        Ciphertext out;
        out.level = a.level;
        out.scale = a.scale;
        out.c0 = PolyRNS(n, a.level + 1, true);
        out.c1 = PolyRNS(n, a.level + 1, true);
        pool->parallel_for(a.level + 1, [&](size_t j) {
            const NTTPlan& plan = q_ntts[j];
            const auto& w = (p == 1) ? plan.ntt_m1 : ((p == 2) ? plan.ntt_m2 : plan.ntt_m3);
            const auto& ws = (p == 1) ? plan.ntt_m1_shoup : ((p == 2) ? plan.ntt_m2_shoup : plan.ntt_m3_shoup);
            mul_vec_shoup(out.c0.limb(j), a.c0.limb(j), w.data(), ws.data(), n, plan.mod, isa);
            mul_vec_shoup(out.c1.limb(j), a.c1.limb(j), w.data(), ws.data(), n, plan.mod, isa);
        });
        return out;
    }

    // Drop level by 1 without rescaling (for scale-matched level alignment).
    void drop_level_inplace(Ciphertext& ct, size_t target_level) const {
        if (target_level >= ct.level) return;
        ct.level = target_level;
        ct.c0.num_limbs = target_level + 1;
        ct.c1.num_limbs = target_level + 1;
        ct.c0.data.resize((target_level + 1) * n);
        ct.c1.data.resize((target_level + 1) * n);
    }

    // Exact nearest-integer RNS Rescaling: divides (c0, c1) by q_level and drops top limb.
    void rescale_inplace(Ciphertext& ct) const {
        if (ct.level == 0) {
            throw std::runtime_error("CKKS level underflow on rescale (level == 0)");
        }
        const size_t ell = ct.level;
        const uint64_t q_top = q_mods[ell].q;
        const uint64_t half_top = q_top >> 1;

        auto rescale_poly = [&](PolyRNS& poly) {
            std::vector<uint64_t> top_coeff(n);
            std::memcpy(top_coeff.data(), poly.limb(ell), n * sizeof(uint64_t));
            q_ntts[ell].inverse(top_coeff.data(), isa);

            // Shift by +floor(q_top / 2) mod q_top for exact nearest-integer rounding!
            for (size_t i = 0; i < n; ++i) {
                uint64_t v = top_coeff[i] + half_top;
                if (v >= q_top) v -= q_top;
                top_coeff[i] = v;
            }

            pool->parallel_for(ell, [&](size_t j) {
                const NTTPlan& plan_j = q_ntts[j];
                const uint64_t qj = plan_j.mod.q;
                const uint64_t half_mod_j = q_half_mod_j[ell][j];
                std::vector<uint64_t> r_j(n);
                for (size_t i = 0; i < n; ++i) {
                    const uint64_t v_mod = top_coeff[i] % qj;
                    r_j[i] = (v_mod >= half_mod_j) ? (v_mod - half_mod_j) : (v_mod + qj - half_mod_j);
                }
                plan_j.forward(r_j.data(), isa);
                uint64_t* pj = poly.limb(j);
                sub_mod_vec(pj, pj, r_j.data(), n, plan_j.mod, isa);
                mul_const_shoup_vec(
                    pj, pj, q_inv_table[ell][j], q_inv_shoup_table[ell][j], n, plan_j.mod, isa);
            });
            poly.num_limbs = ell;
            poly.data.resize(ell * n);
        };

        rescale_poly(ct.c0);
        rescale_poly(ct.c1);
        ct.level = ell - 1;
        ct.scale /= static_cast<double>(q_top);
    }

private:
    void init_ntt_galois_map() {
        const NTTPlan& plan0 = q_ntts[0];
        const uint64_t q0 = plan0.mod.q;
        std::vector<uint64_t> x_poly(n, 0);
        x_poly[1] = 1;
        plan0.forward_scalar(x_poly.data());

        // Map odd powers psi^(2k+1) mod q0 -> (2k+1).
        std::map<uint64_t, size_t> val_to_exp;
        const uint64_t psi = plan0.psi;
        const uint64_t psi2 = mul_mod_u64(psi, psi, q0);
        uint64_t cur = psi;
        for (size_t k = 0; k < n; ++k) {
            val_to_exp[cur] = 2 * k + 1;
            cur = mul_mod_u64(cur, psi2, q0);
        }

        ntt_slot_exp.resize(n);
        exp_to_ntt_slot.resize(n);
        for (size_t i = 0; i < n; ++i) {
            auto it = val_to_exp.find(x_poly[i]);
            if (it == val_to_exp.end()) {
                throw std::runtime_error("Internal NTT Galois exponent map mismatch");
            }
            const size_t e = it->second;
            ntt_slot_exp[i] = e;
            exp_to_ntt_slot[(e - 1) >> 1] = i;
        }
    }
};

}  // namespace slotgraph_ckks
