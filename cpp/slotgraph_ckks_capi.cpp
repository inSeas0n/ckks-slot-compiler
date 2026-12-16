// SlotGraph (E1) Phase 1 — Zero-Dependency extern "C" DLL ABI (slotgraph_ckks.dll)
// Exposes bit-exact AVX-512IFMA/Scalar parity checks, primitive microbenches,
// real RLWE encrypted 3-workload runners, and the compiler-driven PlanExecutor.

#include "../include/slotgraph_ckks/dual_lane_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#if defined(_WIN32)
#define SG_API extern "C" __declspec(dllexport)
#else
#define SG_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

using namespace slotgraph_ckks;

struct SGHandle {
    std::unique_ptr<CKKSContext> ctx;
    SecretKey sk;
    std::unique_ptr<KeySwitchEngine> ks;
    std::unique_ptr<DualLaneEngine> eng;
};

double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t mid = v.size() / 2;
    return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

CKKSProfile profile_from_id(int profile_id) {
    switch (profile_id) {
        case 0: return CKKSProfile::ckks_13_unit();
        case 1: return CKKSProfile::ckks_14_compact();
        case 2: return CKKSProfile::ckks_15_qwen_tile();
        case 3: return CKKSProfile::ckks_16_thor_resnet();
        default: return CKKSProfile::ckks_15_qwen_tile();
    }
}

std::vector<std::complex<double>> make_complex_mat(
    const double* re,
    const double* im,
    size_t dim) {
    std::vector<std::complex<double>> m(dim * dim);
    for (size_t i = 0; i < dim * dim; ++i) {
        m[i] = {re[i], im ? im[i] : 0.0};
    }
    return m;
}

}  // namespace

struct SGContextInfo {
    uint64_t ring_degree;
    uint64_t num_slots;
    uint64_t max_level;
    uint64_t num_q;
    uint64_t num_p;
    uint64_t dnum;
    int32_t log2_qp;
    int32_t scale_bits;
    int32_t security_bits;
    int32_t isa_used;       // 1 = SCALAR, 2 = AVX512_IFMA
    int32_t num_threads;
    uint64_t galois_key_bytes;
};

struct SGPrimitiveTimings {
    double rot_us;
    double hoisted_baby_rot_us;
    double decompose_us;
    double moddown_us;
    double conj_us;
    double hmult_us;
    double pmult_us;
    double add_us;
    double phase_m_us;
    double rescale_us;
    double dsq_us;
    double crossprod_b_us;
    double ntt_fwd_limb_us;
    double ntt_inv_limb_us;
};

struct SGOpCountersC {
    uint64_t rotations;
    uint64_t hoisted_rots;
    uint64_t decomposes;
    uint64_t conjugations;
    uint64_t hmults;
    uint64_t pmults;
    uint64_t phase_ms;
    uint64_t rescales;
    uint64_t adds;
};

struct SGPlanInstrC {
    int32_t opcode;
    int32_t arg0;
    int32_t arg1;
    int32_t param_i;
    double param_f;
};

SG_API int32_t sg_cpu_has_avx512ifma() {
    return cpu_supports_avx512ifma() ? 1 : 0;
}

// Exhaustive cross-ISA parity check across `num_limbs` randomized limbs (H4 gate: 10,000 limbs -> 0 mismatches!).
// Returns total mismatch count (0 == PASS, < 0 == exception).
SG_API int64_t sg_verify_isa_parity(int32_t log2_n, int32_t num_limbs, uint64_t seed) {
    try {
        if (log2_n < 3 || log2_n > 16 || num_limbs <= 0) return -1;
        const size_t n = size_t{1} << log2_n;
        // Generate 8 distinct NTT primes (40..50 bits) and cycle across all `num_limbs` stress tests.
        std::vector<int> widths = {50, 49, 48, 46, 45, 44, 42, 40};
        auto primes = generate_ntt_primes(n, widths);
        std::vector<NTTPlan> plans;
        plans.reserve(primes.size());
        for (uint64_t q : primes) plans.emplace_back(n, q);

        std::mt19937_64 rng(seed);
        int64_t mismatches = 0;

        std::vector<uint64_t> a(n), b(n), b_mont(n);
        std::vector<uint64_t> out_s(n), out_v(n), acc_s(n), acc_v(n);

        for (int32_t l = 0; l < num_limbs; ++l) {
            const NTTPlan& plan = plans[static_cast<size_t>(l) % plans.size()];
            const Modulus& mod = plan.mod;
            const uint64_t q = mod.q;

            for (size_t i = 0; i < n; ++i) {
                a[i] = rng() % q;
                b[i] = rng() % q;
                b_mont[i] = mod.to_mont(b[i]);
            }

            // 1. Forward + Inverse NTT parity (bit-exact!).
            out_s = a;
            out_v = a;
            plan.forward(out_s.data(), IsaMode::SCALAR);
            plan.forward(out_v.data(), IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) {
                if (out_s[i] != out_v[i]) ++mismatches;
            }
            plan.inverse(out_s.data(), IsaMode::SCALAR);
            plan.inverse(out_v.data(), IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) {
                if (out_s[i] != out_v[i] || out_s[i] != a[i]) ++mismatches;
            }

            // 2. Modular add, sub, neg, mul_mont, fma_mont, mul_mod, shoup-phase parity!
            add_mod_vec(out_s.data(), a.data(), b.data(), n, mod, IsaMode::SCALAR);
            add_mod_vec(out_v.data(), a.data(), b.data(), n, mod, IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (out_s[i] != out_v[i]) ++mismatches;

            sub_mod_vec(out_s.data(), a.data(), b.data(), n, mod, IsaMode::SCALAR);
            sub_mod_vec(out_v.data(), a.data(), b.data(), n, mod, IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (out_s[i] != out_v[i]) ++mismatches;

            neg_mod_vec(out_s.data(), a.data(), n, mod, IsaMode::SCALAR);
            neg_mod_vec(out_v.data(), a.data(), n, mod, IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (out_s[i] != out_v[i]) ++mismatches;

            mul_mont_vec(out_s.data(), a.data(), b_mont.data(), n, mod, IsaMode::SCALAR);
            mul_mont_vec(out_v.data(), a.data(), b_mont.data(), n, mod, IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (out_s[i] != out_v[i]) ++mismatches;

            acc_s = a;
            acc_v = a;
            fma_mont_vec(acc_s.data(), a.data(), b_mont.data(), n, mod, IsaMode::SCALAR);
            fma_mont_vec(acc_v.data(), a.data(), b_mont.data(), n, mod, IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (acc_s[i] != acc_v[i]) ++mismatches;

            mul_mod_vec(out_s.data(), a.data(), b.data(), n, mod, IsaMode::SCALAR);
            mul_mod_vec(out_v.data(), a.data(), b.data(), n, mod, IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (out_s[i] != out_v[i]) ++mismatches;

            mul_vec_shoup(out_s.data(), a.data(), plan.ntt_m1.data(), plan.ntt_m1_shoup.data(), n, mod, IsaMode::SCALAR);
            mul_vec_shoup(out_v.data(), a.data(), plan.ntt_m1.data(), plan.ntt_m1_shoup.data(), n, mod, IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (out_s[i] != out_v[i]) ++mismatches;
        }
        return mismatches;
    } catch (...) {
        return -2;
    }
}

SG_API void* sg_ctx_create(int32_t profile_id, int32_t isa_mode, int32_t num_threads, uint64_t seed) {
    try {
        auto h = std::make_unique<SGHandle>();
        const CKKSProfile prof = profile_from_id(profile_id);
        const IsaMode req = (isa_mode == 1) ? IsaMode::SCALAR
                                            : ((isa_mode == 2) ? IsaMode::AVX512_IFMA : IsaMode::AUTO);
        h->ctx = std::make_unique<CKKSContext>(prof, req, static_cast<size_t>(std::max(1, num_threads)));
        h->sk = h->ctx->keygen(seed);
        h->ks = std::make_unique<KeySwitchEngine>(*h->ctx);
        h->ks->gen_relin_key(h->sk, seed + 101ULL);
        h->ks->gen_conj_key(h->sk, seed + 202ULL);
        h->eng = std::make_unique<DualLaneEngine>(*h->ctx, *h->ks);
        return h.release();
    } catch (...) {
        return nullptr;
    }
}

SG_API void sg_ctx_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<SGHandle*>(handle);
}

SG_API int32_t sg_ctx_ensure_rot_keys(void* handle, const int32_t* steps, int32_t count) {
    if (!handle || (!steps && count > 0)) return -1;
    try {
        auto* h = static_cast<SGHandle*>(handle);
        for (int32_t i = 0; i < count; ++i) {
            h->ks->ensure_rot_key(steps[i], h->sk);
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

SG_API int32_t sg_ctx_get_info(void* handle, SGContextInfo* out) {
    if (!handle || !out) return -1;
    auto* h = static_cast<SGHandle*>(handle);
    out->ring_degree = h->ctx->n;
    out->num_slots = h->ctx->slots;
    out->max_level = h->ctx->profile.max_level();
    out->num_q = h->ctx->num_q;
    out->num_p = h->ctx->num_p;
    out->dnum = h->ctx->num_digits;
    out->log2_qp = h->ctx->profile.total_log2_qp();
    out->scale_bits = h->ctx->profile.scale_bits;
    out->security_bits = h->ctx->profile.security_bits;
    out->isa_used = static_cast<int32_t>(h->ctx->isa);
    out->num_threads = static_cast<int32_t>(h->ctx->pool->num_threads());
    out->galois_key_bytes = h->ks->total_galois_key_bytes();
    return 0;
}

// Microbenchmark all CKKS hardware primitives at current context (N, L, ISA, threads).
SG_API int32_t sg_bench_primitives(void* handle, int32_t repeats, SGPrimitiveTimings* out) {
    if (!handle || !out || repeats <= 0) return -1;
    try {
        auto* h = static_cast<SGHandle*>(handle);
        h->ks->ensure_rot_key(1, h->sk);

        std::vector<std::complex<double>> z(h->ctx->slots);
        for (size_t i = 0; i < h->ctx->slots; ++i) {
            z[i] = {0.25 * std::cos(0.01 * static_cast<double>(i)),
                    0.25 * std::sin(0.01 * static_cast<double>(i))};
        }
        const Ciphertext ct = h->ctx->encrypt(z, h->sk, 7777ULL);
        const Ciphertext ct_conj = h->ks->conjugate(ct);
        const Plaintext pt = h->ctx->encode(z, ct.level);
        const HoistedDigits hd = h->ks->decompose_and_modup(ct.c1, ct.level);
        PolyRNS k0_ext, k1_ext;
        h->ks->keyswitch_ext_from_digits(hd, h->ks->rot_keys.at(1), h->ctx->rotation_galois_elt(1), k0_ext, k1_ext);

        auto measure = [&](auto&& fn) {
            fn();  // warmup
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(repeats));
            for (int32_t r = 0; r < repeats; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                const auto t1 = std::chrono::steady_clock::now();
                samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            return median_vec(samples);
        };

        out->rot_us = measure([&]() { volatile auto x = h->ks->rotate(ct, 1).level; (void)x; });
        out->hoisted_baby_rot_us = measure([&]() { volatile auto x = h->ks->rotate_hoisted(ct, hd, 1).level; (void)x; });
        out->decompose_us = measure([&]() { volatile auto x = h->ks->decompose_and_modup(ct.c1, ct.level).active_digits; (void)x; });
        out->moddown_us = measure([&]() { volatile auto x = h->ks->moddown(k0_ext, ct.level).num_limbs; (void)x; });
        out->conj_us = measure([&]() { volatile auto x = h->ks->conjugate(ct).level; (void)x; });
        out->hmult_us = measure([&]() { volatile auto x = h->ks->hmult_and_rescale(ct, ct).level; (void)x; });
        out->pmult_us = measure([&]() { volatile auto x = h->ctx->mult_plain(ct, pt).level; (void)x; });
        out->add_us = measure([&]() { volatile auto x = h->ctx->add(ct, ct).level; (void)x; });
        out->phase_m_us = measure([&]() { volatile auto x = h->ctx->mul_phase_m(ct, 1).level; (void)x; });
        out->rescale_us = measure([&]() {
            Ciphertext tmp = ct;
            h->ctx->rescale_inplace(tmp);
            volatile auto x = tmp.level;
            (void)x;
        });
        out->dsq_us = measure([&]() { volatile auto x = h->eng->dsq(ct, ct_conj).level; (void)x; });
        out->crossprod_b_us = measure([&]() { volatile auto x = h->eng->cross_prod_b(ct, ct_conj).level; (void)x; });

        // Single-limb NTT / INTT timing.
        std::vector<uint64_t> limb(h->ctx->n);
        std::memcpy(limb.data(), ct.c0.limb(0), h->ctx->n * sizeof(uint64_t));
        out->ntt_fwd_limb_us = measure([&]() { h->ctx->q_ntts[0].forward(limb.data(), h->ctx->isa); });
        out->ntt_inv_limb_us = measure([&]() { h->ctx->q_ntts[0].inverse(limb.data(), h->ctx->isa); });
        return 0;
    } catch (...) {
        return -2;
    }
}

// Run one real RLWE SwiGLU variant (`mode`: 0=unhoisted_real, 1=shared_baby_real,
// 2=slotgraph_single_2d, 3=slotgraph_single_th3d, 4=slotgraph_dual_stream_b2) for `repeats`
// runs; returns per-repeat elapsed microseconds and decrypted real/imag output slots (length `dim`).
SG_API int32_t sg_run_swiglu_mode(
    void* handle,
    int32_t mode,
    int32_t dim,
    const double* x1_real,
    const double* x2_real,  // used only for mode == 4 (dual-stream B=2)
    const double* w_gate,
    const double* w_up,
    int32_t repeats,
    uint64_t enc_seed,
    double* out_times_us,
    double* out_dec_re,
    double* out_dec_im,
    SGOpCountersC* out_cnt) {
    if (!handle || dim <= 0 || !x1_real || !w_gate || !w_up || repeats <= 0) return -1;
    try {
        auto* h = static_cast<SGHandle*>(handle);
        const size_t d = static_cast<size_t>(dim);
        const size_t top_lv = h->ctx->profile.max_level();

        if (mode == 3) {
            auto [m1, m2, m3] = factor_3d_balanced(d);
            h->ks->ensure_rot_keys(thbsgs3d_rot_steps(m1, m2, m3), h->sk);
        } else {
            auto [n1, n2] = factor_2d_balanced(d);
            h->ks->ensure_rot_keys(bsgs2d_rot_steps(n1, n2), h->sk);
        }

        std::vector<std::complex<double>> x_vec(d);
        for (size_t i = 0; i < d; ++i) {
            x_vec[i] = {x1_real[i], (mode == 4 && x2_real) ? x2_real[i] : 0.0};
        }
        const auto x_tiled = tile_slots(x_vec, h->ctx->slots);
        const Ciphertext ct_x = h->ctx->encrypt(x_tiled, h->sk, enc_seed, top_lv);

        PreparedBSGS2D p_gate, p_up, p_fused2d;
        PreparedTHBSGS3D p_fused3d;
        if (mode == 2) {
            p_fused2d = PreparedBSGS2D::prepare(*h->ctx, make_complex_mat(w_gate, w_up, d), d, top_lv);
        } else if (mode == 3) {
            p_fused3d = PreparedTHBSGS3D::prepare(*h->ctx, make_complex_mat(w_gate, w_up, d), d, top_lv);
        } else {
            p_gate = PreparedBSGS2D::prepare(*h->ctx, make_complex_mat(w_gate, nullptr, d), d, top_lv);
            p_up = PreparedBSGS2D::prepare(*h->ctx, make_complex_mat(w_up, nullptr, d), d, top_lv);
        }

        Ciphertext last_out;
        OpCounters last_cnt;
        for (int32_t r = 0; r < repeats; ++r) {
            OpCounters cnt;
            const auto t0 = std::chrono::steady_clock::now();
            if (mode == 0) {
                last_out = h->eng->run_swiglu_real_unhoisted(ct_x, p_gate, p_up, &cnt);
            } else if (mode == 1) {
                last_out = h->eng->run_swiglu_real_shared_baby(ct_x, p_gate, p_up, &cnt);
            } else if (mode == 2) {
                last_out = h->eng->run_swiglu_slotgraph_single(ct_x, p_fused2d, &cnt);
            } else if (mode == 3) {
                last_out = h->eng->run_swiglu_slotgraph_single_th3d(ct_x, p_fused3d, &cnt);
            } else if (mode == 4) {
                last_out = h->eng->run_swiglu_slotgraph_dual_stream(ct_x, p_gate, p_up, &cnt);
            } else {
                return -3;
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (out_times_us) {
                out_times_us[r] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            }
            last_cnt = cnt;
        }

        const auto dec = h->ctx->decrypt(last_out, h->sk);
        for (size_t i = 0; i < d; ++i) {
            if (out_dec_re) out_dec_re[i] = dec[i].real();
            if (out_dec_im) out_dec_im[i] = dec[i].imag();
        }
        if (out_cnt) {
            out_cnt->rotations = last_cnt.rotations;
            out_cnt->hoisted_rots = last_cnt.hoisted_rots;
            out_cnt->decomposes = last_cnt.decomposes;
            out_cnt->conjugations = last_cnt.conjugations;
            out_cnt->hmults = last_cnt.hmults;
            out_cnt->pmults = last_cnt.pmults;
            out_cnt->phase_ms = last_cnt.phase_ms;
            out_cnt->rescales = last_cnt.rescales;
            out_cnt->adds = last_cnt.adds;
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

// Real RLWE 4-Stage Double-Angle EvalMod (`dual_mode`: 0=real_pair, 1=slotgraph_dual_dsq).
SG_API int32_t sg_run_evalmod(
    void* handle,
    int32_t dual_mode,
    int32_t stages,
    int32_t dim,
    const double* x1,
    const double* x2,
    int32_t repeats,
    uint64_t enc_seed,
    double* out_times_us,
    double* out_y1,
    double* out_y2,
    SGOpCountersC* out_cnt) {
    if (!handle || dim <= 0 || !x1 || !x2 || repeats <= 0) return -1;
    try {
        auto* h = static_cast<SGHandle*>(handle);
        const size_t d = static_cast<size_t>(dim);
        std::vector<std::complex<double>> v1(d), v2(d), vz(d);
        for (size_t i = 0; i < d; ++i) {
            v1[i] = {x1[i], 0.0};
            v2[i] = {x2[i], 0.0};
            vz[i] = {x1[i], x2[i]};
        }
        const size_t top_lv = h->ctx->profile.max_level();
        // Fixed-point scale S = q_top / 2 keeps 2 * S^2 / q_ell == S invariant across all 4 DSq stages!
        const double evalmod_dual_scale = 0.5 * static_cast<double>(h->ctx->q_mods[top_lv].q);
        const Ciphertext ct1 = h->ctx->encrypt(tile_slots(v1, h->ctx->slots), h->sk, enc_seed);
        const Ciphertext ct2 = h->ctx->encrypt(tile_slots(v2, h->ctx->slots), h->sk, enc_seed + 13ULL);
        const Ciphertext ctz = h->ctx->encrypt(
            tile_slots(vz, h->ctx->slots), h->sk, enc_seed + 29ULL, top_lv, evalmod_dual_scale);

        Ciphertext res_z, res_1, res_2;
        OpCounters last_cnt;
        for (int32_t r = 0; r < repeats; ++r) {
            OpCounters cnt;
            const auto t0 = std::chrono::steady_clock::now();
            if (dual_mode) {
                res_z = h->eng->run_evalmod_dual_4stage(ctz, stages, &cnt);
            } else {
                auto pair_out = h->eng->run_evalmod_real_4stage(ct1, ct2, stages, &cnt);
                res_1 = std::move(pair_out.first);
                res_2 = std::move(pair_out.second);
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (out_times_us) out_times_us[r] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            last_cnt = cnt;
        }
        if (dual_mode) {
            const auto dec = h->ctx->decrypt(res_z, h->sk);
            for (size_t i = 0; i < d; ++i) {
                if (out_y1) out_y1[i] = dec[i].real();
                if (out_y2) out_y2[i] = dec[i].imag();
            }
        } else {
            const auto d1 = h->ctx->decrypt(res_1, h->sk);
            const auto d2 = h->ctx->decrypt(res_2, h->sk);
            for (size_t i = 0; i < d; ++i) {
                if (out_y1) out_y1[i] = d1[i].real();
                if (out_y2) out_y2[i] = d2[i].real();
            }
        }
        if (out_cnt) {
            out_cnt->rotations = last_cnt.rotations;
            out_cnt->hoisted_rots = last_cnt.hoisted_rots;
            out_cnt->decomposes = last_cnt.decomposes;
            out_cnt->conjugations = last_cnt.conjugations;
            out_cnt->hmults = last_cnt.hmults;
            out_cnt->pmults = last_cnt.pmults;
            out_cnt->phase_ms = last_cnt.phase_ms;
            out_cnt->rescales = last_cnt.rescales;
            out_cnt->adds = last_cnt.adds;
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

// Real RLWE Two-Image AESPA ResNet-20 Quadratic Activation Block (`dual_mode`: 0=real_pair, 1=dual_dsq).
SG_API int32_t sg_run_aespa_block(
    void* handle,
    int32_t dual_mode,
    int32_t dim,
    const double* img1,
    const double* img2,
    const double* conv_mat,
    double a2,
    double a1,
    double a0,
    int32_t repeats,
    uint64_t enc_seed,
    double* out_times_us,
    double* out_y1,
    double* out_y2,
    SGOpCountersC* out_cnt) {
    if (!handle || dim <= 0 || !img1 || !img2 || !conv_mat || repeats <= 0) return -1;
    try {
        auto* h = static_cast<SGHandle*>(handle);
        const size_t d = static_cast<size_t>(dim);
        auto [n1, n2] = factor_2d_balanced(d);
        h->ks->ensure_rot_keys(bsgs2d_rot_steps(n1, n2), h->sk);

        const size_t top_lv = h->ctx->profile.max_level();
        const auto p_conv = PreparedBSGS2D::prepare(*h->ctx, make_complex_mat(conv_mat, nullptr, d), d, top_lv);

        std::vector<std::complex<double>> v1(d), v2(d), vz(d);
        for (size_t i = 0; i < d; ++i) {
            v1[i] = {img1[i], 0.0};
            v2[i] = {img2[i], 0.0};
            vz[i] = {img1[i], img2[i]};
        }
        const Ciphertext ct1 = h->ctx->encrypt(tile_slots(v1, h->ctx->slots), h->sk, enc_seed, top_lv);
        const Ciphertext ct2 = h->ctx->encrypt(tile_slots(v2, h->ctx->slots), h->sk, enc_seed + 17ULL, top_lv);
        const Ciphertext ctz = h->ctx->encrypt(tile_slots(vz, h->ctx->slots), h->sk, enc_seed + 31ULL, top_lv);

        Ciphertext res_z, res_1, res_2;
        OpCounters last_cnt;
        for (int32_t r = 0; r < repeats; ++r) {
            OpCounters cnt;
            const auto t0 = std::chrono::steady_clock::now();
            if (dual_mode) {
                res_z = h->eng->run_aespa_block_dual(ctz, p_conv, a2, a1, a0, &cnt);
            } else {
                auto pair_out = h->eng->run_aespa_block_real_pair(ct1, ct2, p_conv, a2, a1, a0, &cnt);
                res_1 = std::move(pair_out.first);
                res_2 = std::move(pair_out.second);
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (out_times_us) out_times_us[r] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            last_cnt = cnt;
        }
        if (dual_mode) {
            const auto dec = h->ctx->decrypt(res_z, h->sk);
            for (size_t i = 0; i < d; ++i) {
                if (out_y1) out_y1[i] = dec[i].real();
                if (out_y2) out_y2[i] = dec[i].imag();
            }
        } else {
            const auto d1 = h->ctx->decrypt(res_1, h->sk);
            const auto d2 = h->ctx->decrypt(res_2, h->sk);
            for (size_t i = 0; i < d; ++i) {
                if (out_y1) out_y1[i] = d1[i].real();
                if (out_y2) out_y2[i] = d2[i].real();
            }
        }
        if (out_cnt) {
            out_cnt->rotations = last_cnt.rotations;
            out_cnt->hoisted_rots = last_cnt.hoisted_rots;
            out_cnt->decomposes = last_cnt.decomposes;
            out_cnt->conjugations = last_cnt.conjugations;
            out_cnt->hmults = last_cnt.hmults;
            out_cnt->pmults = last_cnt.pmults;
            out_cnt->phase_ms = last_cnt.phase_ms;
            out_cnt->rescales = last_cnt.rescales;
            out_cnt->adds = last_cnt.adds;
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

// Execute a compiler-emitted opcode PlanInstr[] DAG directly on real RLWE ciphertexts (Branch 6!).
SG_API int32_t sg_execute_plan(
    void* handle,
    int32_t dim,
    int32_t num_inputs,
    const double* inputs_re,  // [num_inputs * dim]
    const double* inputs_im,  // [num_inputs * dim] (nullable -> 0)
    int32_t num_mats_2d,
    const double* mats_2d_re, // [num_mats_2d * dim * dim]
    const double* mats_2d_im, // [num_mats_2d * dim * dim] (nullable)
    int32_t num_mats_3d,
    const double* mats_3d_re, // [num_mats_3d * dim * dim]
    const double* mats_3d_im, // [num_mats_3d * dim * dim] (nullable)
    int32_t num_instrs,
    const SGPlanInstrC* instrs,
    uint64_t enc_seed,
    double* out_dec_re,
    double* out_dec_im,
    double* out_elapsed_us,
    SGOpCountersC* out_cnt) {
    if (!handle || dim <= 0 || num_inputs <= 0 || num_instrs <= 0 || !instrs) return -1;
    try {
        auto* h = static_cast<SGHandle*>(handle);
        const size_t d = static_cast<size_t>(dim);
        const size_t top_lv = h->ctx->profile.max_level();

        if (num_mats_2d > 0) {
            auto [n1, n2] = factor_2d_balanced(d);
            h->ks->ensure_rot_keys(bsgs2d_rot_steps(n1, n2), h->sk);
        }
        if (num_mats_3d > 0) {
            auto [m1, m2, m3] = factor_3d_balanced(d);
            h->ks->ensure_rot_keys(thbsgs3d_rot_steps(m1, m2, m3), h->sk);
        }
        for (int32_t i = 0; i < num_instrs; ++i) {
            if (static_cast<PlanOpcode>(instrs[i].opcode) == PlanOpcode::ROT) {
                h->ks->ensure_rot_key(instrs[i].param_i, h->sk);
            }
        }

        std::vector<Ciphertext> enc_inputs;
        enc_inputs.reserve(static_cast<size_t>(num_inputs));
        for (int32_t k = 0; k < num_inputs; ++k) {
            std::vector<std::complex<double>> v(d);
            for (size_t i = 0; i < d; ++i) {
                const size_t off = static_cast<size_t>(k) * d + i;
                v[i] = {inputs_re[off], inputs_im ? inputs_im[off] : 0.0};
            }
            enc_inputs.push_back(h->ctx->encrypt(tile_slots(v, h->ctx->slots), h->sk, enc_seed + static_cast<uint64_t>(k) * 97ULL, top_lv));
        }

        std::vector<PreparedBSGS2D> p2d;
        p2d.reserve(static_cast<size_t>(std::max(0, num_mats_2d)));
        for (int32_t m = 0; m < num_mats_2d; ++m) {
            const size_t off = static_cast<size_t>(m) * d * d;
            p2d.push_back(PreparedBSGS2D::prepare(
                *h->ctx,
                make_complex_mat(mats_2d_re + off, mats_2d_im ? (mats_2d_im + off) : nullptr, d),
                d,
                top_lv));
        }

        std::vector<PreparedTHBSGS3D> p3d;
        p3d.reserve(static_cast<size_t>(std::max(0, num_mats_3d)));
        for (int32_t m = 0; m < num_mats_3d; ++m) {
            const size_t off = static_cast<size_t>(m) * d * d;
            p3d.push_back(PreparedTHBSGS3D::prepare(
                *h->ctx,
                make_complex_mat(mats_3d_re + off, mats_3d_im ? (mats_3d_im + off) : nullptr, d),
                d,
                top_lv));
        }

        std::vector<PlanInstr> prog(static_cast<size_t>(num_instrs));
        for (int32_t i = 0; i < num_instrs; ++i) {
            prog[static_cast<size_t>(i)] = {
                instrs[i].opcode, instrs[i].arg0, instrs[i].arg1, instrs[i].param_i, instrs[i].param_f};
        }

        const PlanExecReport rep = execute_compiled_plan(*h->eng, prog, enc_inputs, p2d, p3d);
        const auto dec = h->ctx->decrypt(rep.output, h->sk);
        for (size_t i = 0; i < d; ++i) {
            if (out_dec_re) out_dec_re[i] = dec[i].real();
            if (out_dec_im) out_dec_im[i] = dec[i].imag();
        }
        if (out_elapsed_us) *out_elapsed_us = rep.elapsed_us;
        if (out_cnt) {
            out_cnt->rotations = rep.counters.rotations;
            out_cnt->hoisted_rots = rep.counters.hoisted_rots;
            out_cnt->decomposes = rep.counters.decomposes;
            out_cnt->conjugations = rep.counters.conjugations;
            out_cnt->hmults = rep.counters.hmults;
            out_cnt->pmults = rep.counters.pmults;
            out_cnt->phase_ms = rep.counters.phase_ms;
            out_cnt->rescales = rep.counters.rescales;
            out_cnt->adds = rep.counters.adds;
        }
        return 0;
    } catch (...) {
        return -2;
    }
}
