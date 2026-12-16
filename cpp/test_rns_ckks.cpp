// SlotGraph (E1) Phase 1 — Native C++20 Standalone Verification Suite (test_rns_ckks.exe)
// Verifies H4 (0 mod-q_j mismatches scalar vs AVX-512IFMA across 10,000 limbs),
// exact Galois NTT permutation parity, Lean T1 cyclotomic phase identities on real RLWE ciphertexts,
// BSGS2D / THBSGS3D / DSq / CrossProd A == B / Dual-Const Conj + negative controls,
// PlanExecutor, 1T vs 8T parity, and N=2^15 + N=2^16 real secret-key decryption (< 1e-5 error!).

#include "../include/slotgraph_ckks/dual_lane_ops.hpp"

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace slotgraph_ckks;

static int g_failures = 0;

#define SG_CHECK(cond, msg)                                                           \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__);           \
            ++g_failures;                                                             \
        } else {                                                                      \
            std::printf("[PASS] %s\n", (msg));                                        \
        }                                                                             \
    } while (0)

static double max_complex_err(
    const std::vector<std::complex<double>>& a,
    const std::vector<std::complex<double>>& b,
    size_t len) {
    double mx = 0.0;
    for (size_t i = 0; i < len; ++i) {
        mx = std::max(mx, std::abs(a[i] - b[i]));
    }
    return mx;
}

int main() {
    std::printf("=== SlotGraph (E1) Phase 1 Native C++20 AVX-512IFMA Verification ===\n");
    const bool has_ifma = cpu_supports_avx512ifma();
    std::printf("CPU AVX-512IFMA supported: %s\n", has_ifma ? "YES" : "NO (scalar fallback active)");
#if defined(_WIN32)
    SG_CHECK(has_ifma, "Ryzen 7 9800X3D AVX-512IFMA detected");
#else
    if (std::getenv("SLOTGRAPH_REQUIRE_IFMA") != nullptr) {
        SG_CHECK(has_ifma, "AVX-512IFMA required via SLOTGRAPH_REQUIRE_IFMA");
    } else {
        SG_CHECK(resolve_isa(IsaMode::AUTO) == (has_ifma ? IsaMode::AVX512_IFMA : IsaMode::SCALAR),
                 "Runtime ISA dispatch matches CPU capability");
    }
#endif

    // ------------------------------------------------------------------------
    // 1. 10,000-Limb Bit-Exact Cross-ISA Parity (SCALAR vs AVX512_IFMA, H4!)
    // ------------------------------------------------------------------------
    {
        const size_t n = 1024;
        auto primes = generate_ntt_primes(n, {50, 49, 48, 46, 45, 44, 42, 40});
        std::vector<NTTPlan> plans;
        for (uint64_t q : primes) plans.emplace_back(n, q);
        std::mt19937_64 rng(20261215ULL);
        uint64_t mismatches = 0;
        std::vector<uint64_t> a(n), b(n), bm(n), os(n), ov(n), accs(n), accv(n);
        for (int limb = 0; limb < 10000; ++limb) {
            const NTTPlan& p = plans[static_cast<size_t>(limb) % plans.size()];
            const Modulus& m = p.mod;
            for (size_t i = 0; i < n; ++i) {
                a[i] = rng() % m.q;
                b[i] = rng() % m.q;
                bm[i] = m.to_mont(b[i]);
            }
            os = a;
            ov = a;
            p.forward(os.data(), IsaMode::SCALAR);
            p.forward(ov.data(), IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (os[i] != ov[i]) ++mismatches;
            p.inverse(os.data(), IsaMode::SCALAR);
            p.inverse(ov.data(), IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (os[i] != ov[i] || os[i] != a[i]) ++mismatches;

            mul_mont_vec(os.data(), a.data(), bm.data(), n, m, IsaMode::SCALAR);
            mul_mont_vec(ov.data(), a.data(), bm.data(), n, m, IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (os[i] != ov[i]) ++mismatches;

            accs = a;
            accv = a;
            fma_mont_vec(accs.data(), a.data(), bm.data(), n, m, IsaMode::SCALAR);
            fma_mont_vec(accv.data(), a.data(), bm.data(), n, m, IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (accs[i] != accv[i]) ++mismatches;

            mul_mod_vec(os.data(), a.data(), b.data(), n, m, IsaMode::SCALAR);
            mul_mod_vec(ov.data(), a.data(), b.data(), n, m, IsaMode::AVX512_IFMA);
            for (size_t i = 0; i < n; ++i) if (os[i] != ov[i]) ++mismatches;
        }
        std::printf("  10,000-limb cross-ISA mismatches: %llu\n", static_cast<unsigned long long>(mismatches));
        SG_CHECK(mismatches == 0, "10,000-limb SCALAR vs AVX512_IFMA exact 0 mod-q_j mismatches");
    }

    // ------------------------------------------------------------------------
    // 2. Galois NTT Permutation vs Coefficient-Domain Galois Exact Parity
    // ------------------------------------------------------------------------
    {
        CKKSContext ctx(CKKSProfile::ckks_13_unit(), IsaMode::AVX512_IFMA, 1);
        const NTTPlan& p0 = ctx.q_ntts[0];
        std::mt19937_64 rng(99ULL);
        std::vector<uint64_t> poly(ctx.n);
        for (size_t i = 0; i < ctx.n; ++i) poly[i] = rng() % p0.mod.q;
        std::vector<uint64_t> poly_ntt = poly;
        p0.forward(poly_ntt.data(), ctx.isa);

        uint64_t gal_mismatches = 0;
        std::vector<uint64_t> gs = {
            ctx.rotation_galois_elt(1),
            ctx.rotation_galois_elt(3),
            ctx.rotation_galois_elt(8),
            ctx.rotation_galois_elt(17),
            ctx.conj_galois_elt()};
        for (uint64_t g : gs) {
            std::vector<uint64_t> ref_c(ctx.n);
            ctx.apply_galois_coeff_ref(ref_c.data(), poly.data(), g, p0.mod.q);
            p0.forward(ref_c.data(), ctx.isa);
            std::vector<uint64_t> ntt_p(ctx.n);
            ctx.apply_galois_limb(ntt_p.data(), poly_ntt.data(), g);
            for (size_t i = 0; i < ctx.n; ++i) {
                if (ref_c[i] != ntt_p[i]) ++gal_mismatches;
            }
        }
        SG_CHECK(gal_mismatches == 0, "NTT-domain Galois permutation matches coeff-domain Galois (0 mismatches)");
    }

    // ------------------------------------------------------------------------
    // 3. Real RLWE N=2^15 (L=12, 128-bit): T1 Cyclotomic Laws, DSq, CrossProd,
    //    BSGS2D, THBSGS3D, Dual-Const Conj + Negative Controls, PlanExecutor, 1T==8T
    // ------------------------------------------------------------------------
    {
        CKKSContext ctx1(CKKSProfile::ckks_15_qwen_tile(), IsaMode::AVX512_IFMA, 1);
        CKKSContext ctx8(CKKSProfile::ckks_15_qwen_tile(), IsaMode::AVX512_IFMA, 8);
        const SecretKey sk1 = ctx1.keygen(20261215ULL);
        const SecretKey sk8 = ctx8.keygen(20261215ULL);
        KeySwitchEngine ks1(ctx1);
        ks1.gen_relin_key(sk1, 1001ULL);
        ks1.gen_conj_key(sk1, 2002ULL);
        ks1.ensure_rot_keys({1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 40, 48, 56}, sk1);
        DualLaneEngine eng1(ctx1, ks1);

        const size_t d = 64;
        std::mt19937_64 rng(42ULL);
        std::uniform_real_distribution<double> udist(-0.6, 0.6);
        std::vector<std::complex<double>> z(d);
        for (size_t i = 0; i < d; ++i) z[i] = {udist(rng), udist(rng)};

        const Ciphertext ct_z = ctx1.encrypt(tile_slots(z, ctx1.slots), sk1, 12345ULL);
        const Ciphertext ct_z_8t = ctx8.encrypt(tile_slots(z, ctx8.slots), sk8, 12345ULL);

        // 1T vs 8T bit-exact ciphertext encryption parity!
        uint64_t t_diff = 0;
        for (size_t i = 0; i < ct_z.c0.data.size(); ++i) {
            if (ct_z.c0.data[i] != ct_z_8t.c0.data[i] || ct_z.c1.data[i] != ct_z_8t.c1.data[i]) ++t_diff;
        }
        SG_CHECK(t_diff == 0, "N=2^15 1T vs 8T bit-exact RLWE encryption parity");

        // 3a. Exact Decrypt Error
        const auto dec_z = ctx1.decrypt(ct_z, sk1);
        const double enc_err = max_complex_err(dec_z, z, d);
        std::printf("  N=2^15 RLWE encrypt/decrypt L_inf err = %.3e (%.1f bits)\n", enc_err, -std::log2(std::max(enc_err, 1e-16)));
        SG_CHECK(enc_err < 1e-7, "N=2^15 RLWE encrypt/decrypt precision < 1e-7");

        // 3b. Phase-Shift Rotation Law: Rot_1(M * P) == -M * Rot_1(P) (and +M fails!)
        const Ciphertext mp = ctx1.mul_phase_m(ct_z, 1);
        const Ciphertext lhs_rot1 = ks1.rotate(mp, 1);
        const Ciphertext rhs_rot1_good = ctx1.negate(ctx1.mul_phase_m(ks1.rotate(ct_z, 1), 1));
        const Ciphertext rhs_rot1_bad = ctx1.mul_phase_m(ks1.rotate(ct_z, 1), 1);
        const double err_rot_good = max_complex_err(ctx1.decrypt(lhs_rot1, sk1), ctx1.decrypt(rhs_rot1_good, sk1), d);
        const double err_rot_bad = max_complex_err(ctx1.decrypt(lhs_rot1, sk1), ctx1.decrypt(rhs_rot1_bad, sk1), d);
        std::printf("  Rot_1(M*P) vs -M*Rot_1(P) err=%.3e | neg-control (+M) err=%.3e\n", err_rot_good, err_rot_bad);
        SG_CHECK(err_rot_good < 1e-7 && err_rot_bad > 0.5, "Phase-shift odd rotation law & negative control verified on real RLWE");

        // 3c. Phase-Shift Conj Law: Conj(M * P) == -M^3 * Conj(P)
        const Ciphertext lhs_conj = ks1.conjugate(mp);
        const Ciphertext rhs_conj = ctx1.negate(ctx1.mul_phase_m(ks1.conjugate(ct_z), 3));
        const double err_conj_m = max_complex_err(ctx1.decrypt(lhs_conj, sk1), ctx1.decrypt(rhs_conj, sk1), d);
        std::printf("  Conj(M*P) vs -M^3*Conj(P) err=%.3e\n", err_conj_m);
        SG_CHECK(err_conj_m < 1e-7, "Phase-shift conjugate law verified on real RLWE");

        // 3d. DSq (1 HMult): (x^2 + i*y^2)
        const Ciphertext ct_zc = ks1.conjugate(ct_z);
        const Ciphertext ct_dsq = eng1.dsq(ct_z, ct_zc);
        std::vector<std::complex<double>> ref_dsq(d);
        for (size_t i = 0; i < d; ++i) ref_dsq[i] = {z[i].real() * z[i].real(), z[i].imag() * z[i].imag()};
        const double err_dsq = max_complex_err(ctx1.decrypt(ct_dsq, sk1), ref_dsq, d);
        std::printf("  DSq(z, conj(z)) real RLWE L_inf err = %.3e (%.1f bits)\n", err_dsq, -std::log2(std::max(err_dsq, 1e-16)));
        SG_CHECK(err_dsq < 1e-6, "Real RLWE 1-HMult DSq error < 1e-6");

        // 3e. CrossProd Form A == Form B == x*y
        const Ciphertext ct_xpa = eng1.cross_prod_a(ct_z);
        const Ciphertext ct_xpb = eng1.cross_prod_b(ct_z, ct_zc);
        std::vector<std::complex<double>> ref_xp(d);
        for (size_t i = 0; i < d; ++i) ref_xp[i] = {z[i].real() * z[i].imag(), 0.0};
        const double err_xpa = max_complex_err(ctx1.decrypt(ct_xpa, sk1), ref_xp, d);
        const double err_xpb = max_complex_err(ctx1.decrypt(ct_xpb, sk1), ref_xp, d);
        std::printf("  CrossProdA err=%.3e | CrossProdB err=%.3e\n", err_xpa, err_xpb);
        SG_CHECK(err_xpa < 1e-6 && err_xpb < 1e-6, "Real RLWE CrossProd Form A == Form B == x*y (< 1e-6)");

        // 3f. Dual-Const Conjugate Rule: conj(z + c*(1+i)) == conj(z) + c*(1-i) (and naive c*(1+i) fails!)
        const double c_val = 0.375;
        const Ciphertext ct_shifted_conj_ref = ks1.conjugate(eng1.add_dual_const(ct_z, c_val));
        const Ciphertext ct_shifted_conj_good = eng1.add_dual_const_conj(ct_zc, c_val);
        const Ciphertext ct_shifted_conj_bad = eng1.add_dual_const(ct_zc, c_val);
        const double err_dc_good = max_complex_err(ctx1.decrypt(ct_shifted_conj_ref, sk1), ctx1.decrypt(ct_shifted_conj_good, sk1), d);
        const double err_dc_bad = max_complex_err(ctx1.decrypt(ct_shifted_conj_ref, sk1), ctx1.decrypt(ct_shifted_conj_bad, sk1), d);
        std::printf("  DualConst Conj good err=%.3e | naive bug err=%.3e\n", err_dc_good, err_dc_bad);
        SG_CHECK(err_dc_good < 1e-7 && err_dc_bad > 0.7, "Dual-const conjugate propagation & negative control verified");

        // 3g. Non-Symmetric Complex-Fused BSGS2D & THBSGS3D + PlanExecutor!
        std::vector<std::complex<double>> w1(d * d), w2(d * d), wc(d * d);
        std::vector<std::complex<double>> x_real(d);
        for (size_t i = 0; i < d; ++i) x_real[i] = {udist(rng), 0.0};
        for (size_t i = 0; i < d * d; ++i) {
            const double a1 = 0.08 * udist(rng);
            const double a2 = 0.08 * udist(rng);
            w1[i] = {a1, 0.0};
            w2[i] = {a2, 0.0};
            wc[i] = {a1, a2};
        }
        std::vector<std::complex<double>> ref_mat(d, {0.0, 0.0});
        for (size_t r = 0; r < d; ++r) {
            for (size_t c = 0; c < d; ++c) {
                ref_mat[r] += wc[r * d + c] * x_real[c];
            }
        }
        const Ciphertext ct_xr = ctx1.encrypt(tile_slots(x_real, ctx1.slots), sk1, 55555ULL);
        const auto p2d = PreparedBSGS2D::prepare(ctx1, wc, d, ct_xr.level);
        const auto p3d = PreparedTHBSGS3D::prepare(ctx1, wc, d, ct_xr.level);
        const double err_2d = max_complex_err(ctx1.decrypt(eng1.matvec_bsgs2d_hoisted(ct_xr, p2d), sk1), ref_mat, d);
        const double err_3d = max_complex_err(ctx1.decrypt(eng1.matvec_thbsgs3d(ct_xr, p3d), sk1), ref_mat, d);
        std::printf("  Non-sym 64x64 BSGS2D err=%.3e | TH-BSGS3D err=%.3e\n", err_2d, err_3d);
        SG_CHECK(err_2d < 1e-6 && err_3d < 1e-6, "Real RLWE non-symmetric 64x64 BSGS2D & 3D TH-BSGS (< 1e-6)");

        // PlanExecutor test: INPUT -> THBSGS3D -> CONJ -> DSQ!
        std::vector<PlanInstr> prog = {
            {static_cast<int32_t>(PlanOpcode::INPUT), 0, -1, 0, 0.0},
            {static_cast<int32_t>(PlanOpcode::THBSGS3D), 0, -1, 0, 0.0},
            {static_cast<int32_t>(PlanOpcode::CONJ), 1, -1, 0, 0.0},
            {static_cast<int32_t>(PlanOpcode::DSQ), 1, 2, 0, 0.0},
        };
        const auto rep = execute_compiled_plan(eng1, prog, {ct_xr}, {}, {p3d});
        std::vector<std::complex<double>> ref_plan(d);
        for (size_t i = 0; i < d; ++i) {
            ref_plan[i] = {ref_mat[i].real() * ref_mat[i].real(), ref_mat[i].imag() * ref_mat[i].imag()};
        }
        const double err_plan = max_complex_err(ctx1.decrypt(rep.output, sk1), ref_plan, d);
        std::printf("  PlanExecutor (THBSGS3D -> CONJ -> DSQ) err=%.3e (%.1f ms)\n", err_plan, rep.elapsed_us / 1000.0);
        SG_CHECK(err_plan < 1e-6 && rep.counters.conjugations == 1 && rep.counters.hmults == 1,
                 "PlanExecutor end-to-end RLWE execution & op counting (< 1e-6)");
    }

    // ------------------------------------------------------------------------
    // 4. Full N=2^16 (L=24, dnum=3, 128-bit Dense HE Std) Real RLWE Decryption Gate!
    // ------------------------------------------------------------------------
    {
        CKKSContext ctx16(CKKSProfile::ckks_16_thor_resnet(), IsaMode::AVX512_IFMA, 8);
        const SecretKey sk16 = ctx16.keygen(20261216ULL);
        KeySwitchEngine ks16(ctx16);
        ks16.gen_relin_key(sk16, 4001ULL);
        ks16.gen_conj_key(sk16, 4002ULL);
        ks16.ensure_rot_key(1, sk16);
        DualLaneEngine eng16(ctx16, ks16);

        std::vector<std::complex<double>> z16(64);
        for (size_t i = 0; i < 64; ++i) {
            z16[i] = {0.3 * std::cos(0.1 * static_cast<double>(i)),
                      0.3 * std::sin(0.1 * static_cast<double>(i))};
        }
        const Ciphertext ct = ctx16.encrypt(tile_slots(z16, ctx16.slots), sk16, 88888ULL);
        const Ciphertext ct_rot = ks16.rotate(ct, 1);
        const Ciphertext ct_conj = ks16.conjugate(ct_rot);
        const Ciphertext ct_dsq = eng16.dsq(ct_rot, ct_conj);
        std::vector<std::complex<double>> ref(64);
        for (size_t i = 0; i < 64; ++i) {
            const auto v = z16[(i + 1) % 64];
            ref[i] = {v.real() * v.real(), v.imag() * v.imag()};
        }
        const double err16 = max_complex_err(ctx16.decrypt(ct_dsq, sk16), ref, 64);
        std::printf("  N=2^16 (L=24, log2QP=%d) Rot->Conj->DSq real RLWE err = %.3e (%.1f bits)\n",
                    ctx16.profile.total_log2_qp(), err16, -std::log2(std::max(err16, 1e-16)));
        SG_CHECK(err16 < 1e-7, "N=2^16 (L=24, 128-bit) real RLWE Rot+Conj+DSq precision < 1e-7");
    }

    std::printf("=== Summary: %d failure(s) ===\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
