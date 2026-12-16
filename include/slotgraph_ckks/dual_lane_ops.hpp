#pragma once

// SlotGraph (E1) Phase 1 — Dual-Lane Algebraic Ops (DSq, CrossProd A/B, Dual-Const Conj),
// 2D Hoisted BSGS, Shared-Baby Real-Slot BSGS, 3D Triple-Hoisted BSGS (arXiv:2605.17222),
// Real Encrypted Workload Kernels (SwiGLU, BERT Tile, AESPA ResNet-20, 4-Stage EvalMod),
// and Opcode-Driven Compiler PlanExecutor.

#include "keyswitch.hpp"

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace slotgraph_ckks {

// ============================================================================
// Exact Scale-Matching & Diagonal Packing Helpers
// ============================================================================

inline std::pair<size_t, size_t> factor_2d_balanced(size_t n) noexcept {
    if (n <= 1) return {1, 1};
    size_t root = static_cast<size_t>(std::sqrt(static_cast<double>(n)));
    for (size_t n1 = root; n1 >= 1; --n1) {
        if (n % n1 == 0) return {n1, n / n1};
    }
    return {1, n};
}

inline std::tuple<size_t, size_t, size_t> factor_3d_balanced(size_t n) noexcept {
    if (n <= 1) return {1, 1, 1};
    size_t best1 = 1, best2 = 1, best3 = n;
    size_t best_score = n - 1;
    size_t cbrt = static_cast<size_t>(std::round(std::cbrt(static_cast<double>(n))));
    for (size_t m1 = 1; m1 <= std::max<size_t>(2, cbrt + 4); ++m1) {
        if (n % m1 != 0) continue;
        auto [m2, m3] = factor_2d_balanced(n / m1);
        size_t score = (m1 - 1) + (m2 - 1) + (m3 - 1);
        if (score < best_score) {
            best_score = score;
            best1 = m1;
            best2 = m2;
            best3 = m3;
        }
    }
    return {best1, best2, best3};
}

inline std::vector<int> bsgs2d_rot_steps(size_t n1, size_t n2) {
    std::vector<int> steps;
    for (size_t i = 1; i < n1; ++i) steps.push_back(static_cast<int>(i));
    for (size_t j = 1; j < n2; ++j) steps.push_back(static_cast<int>(n1 * j));
    return steps;
}

inline std::vector<int> thbsgs3d_rot_steps(size_t m1, size_t m2, size_t m3) {
    std::vector<int> steps;
    for (size_t i = 1; i < m1; ++i) steps.push_back(static_cast<int>(i));
    for (size_t j = 1; j < m2; ++j) steps.push_back(static_cast<int>(m1 * j));
    for (size_t k = 1; k < m3; ++k) steps.push_back(static_cast<int>(m1 * m2 * k));
    return steps;
}

// Repeat a length-dim vector cyclically across all S = N/2 CKKS slots so native
// slot rotation Rot_k acts as exact cyclic left-shift mod dim with zero masking rotations!
inline std::vector<std::complex<double>> tile_slots(
    const std::vector<std::complex<double>>& v,
    size_t num_slots) {
    if (v.empty() || (num_slots % v.size()) != 0) {
        throw std::invalid_argument("tile_slots requires dim dividing N/2");
    }
    std::vector<std::complex<double>> out(num_slots);
    const size_t d = v.size();
    for (size_t i = 0; i < num_slots; ++i) {
        out[i] = v[i % d];
    }
    return out;
}

// Extract d-th Halevi-Shoup diagonal of row-major (dim x dim) complex matrix W,
// pre-rotated RIGHT by `pre_rot_right` positions (matching rot_l(diag, -giant_step)).
inline std::vector<std::complex<double>> extract_prerot_diag(
    const std::vector<std::complex<double>>& mat,
    size_t dim,
    size_t diag_idx,
    size_t pre_rot_right,
    size_t num_slots) {
    std::vector<std::complex<double>> diag(dim);
    for (size_t r = 0; r < dim; ++r) {
        const size_t c = (r + diag_idx) % dim;
        diag[r] = mat[r * dim + c];
    }
    std::vector<std::complex<double>> shifted(dim);
    const size_t shift = pre_rot_right % dim;
    for (size_t r = 0; r < dim; ++r) {
        shifted[(r + shift) % dim] = diag[r];
    }
    return tile_slots(shifted, num_slots);
}

// Pre-encoded 2D BSGS diagonal matrix (offline plaintext weight encoding).
struct PreparedBSGS2D {
    size_t dim = 0;
    size_t n1 = 0;
    size_t n2 = 0;
    size_t level = 0;
    std::vector<Plaintext> pre_diags;  // [n2 * n1], indexed j * n1 + i

    static PreparedBSGS2D prepare(
        const CKKSContext& ctx,
        const std::vector<std::complex<double>>& mat,
        size_t dim,
        size_t level,
        double scale = 0.0) {
        auto [f1, f2] = factor_2d_balanced(dim);
        PreparedBSGS2D p;
        p.dim = dim;
        p.n1 = f1;
        p.n2 = f2;
        p.level = level;
        p.pre_diags.resize(f1 * f2);
        for (size_t j = 0; j < f2; ++j) {
            for (size_t i = 0; i < f1; ++i) {
                auto diag = extract_prerot_diag(mat, dim, f1 * j + i, f1 * j, ctx.slots);
                p.pre_diags[j * f1 + i] = ctx.encode(diag, level, scale);
            }
        }
        return p;
    }
};

// Pre-encoded 3D Triple-Hoisted BSGS diagonal matrix (arXiv:2605.17222 Alg. 2).
struct PreparedTHBSGS3D {
    size_t dim = 0;
    size_t m1 = 0;
    size_t m2 = 0;
    size_t m3 = 0;
    size_t level = 0;
    std::vector<Plaintext> pre_diags;  // [(k * m2 + j) * m1 + i]

    static PreparedTHBSGS3D prepare(
        const CKKSContext& ctx,
        const std::vector<std::complex<double>>& mat,
        size_t dim,
        size_t level,
        double scale = 0.0) {
        auto [f1, f2, f3] = factor_3d_balanced(dim);
        PreparedTHBSGS3D p;
        p.dim = dim;
        p.m1 = f1;
        p.m2 = f2;
        p.m3 = f3;
        p.level = level;
        p.pre_diags.resize(f1 * f2 * f3);
        for (size_t k = 0; k < f3; ++k) {
            const size_t giant = f1 * f2 * k;
            for (size_t j = 0; j < f2; ++j) {
                for (size_t i = 0; i < f1; ++i) {
                    const size_t d_idx = giant + f1 * j + i;
                    auto diag = extract_prerot_diag(mat, dim, d_idx, giant, ctx.slots);
                    p.pre_diags[(k * f2 + j) * f1 + i] = ctx.encode(diag, level, scale);
                }
            }
        }
        return p;
    }
};

// Runtime Op Counter for exact hardware-grounded operation accounting.
struct OpCounters {
    uint64_t rotations = 0;
    uint64_t hoisted_rots = 0;
    uint64_t decomposes = 0;
    uint64_t conjugations = 0;
    uint64_t hmults = 0;
    uint64_t pmults = 0;
    uint64_t phase_ms = 0;
    uint64_t rescales = 0;
    uint64_t adds = 0;
};

// ============================================================================
// Dual-Lane Algebraic & Hoisted Linear Engine
// ============================================================================

class DualLaneEngine {
public:
    const CKKSContext& ctx;
    const KeySwitchEngine& ks;

    DualLaneEngine(const CKKSContext& context, const KeySwitchEngine& keyswitch)
        : ctx(context), ks(keyswitch) {}

    // Exact 1-HMult Dual-Lane Squaring DSq(z, Conj(z)) = x^2 + i*y^2 (absorbs 4x into scale: 0 extra levels!).
    // Algebra (Lean T1): ((z + zb) + M*(z - zb)) * ((z + zb) - M*(z - zb)) = 4*(x^2 + M^2*y^2) = 4*(x^2 + i*y^2).
    Ciphertext dsq(
        const Ciphertext& z,
        const Ciphertext& conj_z,
        OpCounters* cnt = nullptr,
        bool absorb_4x_in_scale = true) const {
        const Ciphertext a = ctx.add(z, conj_z);          // 2x
        const Ciphertext b = ctx.sub(z, conj_z);          // 2iy
        const Ciphertext mb = ctx.mul_phase_m(b, 1);      // M * 2iy (0 levels, 0 KS!)
        const Ciphertext u = ctx.add(a, mb);
        const Ciphertext v = ctx.sub(a, mb);
        Ciphertext out = ks.hmult_and_rescale(u, v);      // 4*(x^2 + i*y^2)
        if (absorb_4x_in_scale) {
            out.scale *= 4.0;
        }
        if (cnt) {
            cnt->adds += 4;
            cnt->phase_ms += 1;
            cnt->hmults += 1;
            cnt->rescales += 1;
        }
        return out;
    }

    // Exact 1-HMult CrossProd Form A: -M^2 * (z^2 - Conj(z^2)) = 4*x*y (1 HMult + 1 dedicated Conj).
    Ciphertext cross_prod_a(
        const Ciphertext& z,
        OpCounters* cnt = nullptr,
        bool absorb_4x_in_scale = true) const {
        const Ciphertext z2 = ks.hmult_and_rescale(z, z);
        const Ciphertext z2c = ks.conjugate(z2);
        const Ciphertext diff = ctx.sub(z2, z2c);
        Ciphertext out = ctx.negate(ctx.mul_phase_m(diff, 2));
        if (absorb_4x_in_scale) {
            out.scale *= 4.0;
        }
        if (cnt) {
            cnt->hmults += 1;
            cnt->rescales += 1;
            cnt->conjugations += 1;
            cnt->adds += 1;
            cnt->phase_ms += 1;
        }
        return out;
    }

    // Exact 1-HMult CrossProd Form B: -M^2 * (z + Conj(z)) * (z - Conj(z)) = 4*x*y (0 NEW Conj!).
    Ciphertext cross_prod_b(
        const Ciphertext& z,
        const Ciphertext& conj_z,
        OpCounters* cnt = nullptr,
        bool absorb_4x_in_scale = true) const {
        const Ciphertext a = ctx.add(z, conj_z);          // 2x
        const Ciphertext b = ctx.sub(z, conj_z);          // 2iy
        const Ciphertext prod = ks.hmult_and_rescale(a, b);  // 4ixy
        Ciphertext out = ctx.negate(ctx.mul_phase_m(prod, 2));  // +4xy
        if (absorb_4x_in_scale) {
            out.scale *= 4.0;
        }
        if (cnt) {
            cnt->adds += 2;
            cnt->hmults += 1;
            cnt->rescales += 1;
            cnt->phase_ms += 1;
        }
        return out;
    }

    // Extract real lane x and imag lane y from z = x + i*y given conj(z) at 0 levels, 0 HMults!
    std::pair<Ciphertext, Ciphertext> split_lanes(
        const Ciphertext& z,
        const Ciphertext& conj_z,
        OpCounters* cnt = nullptr) const {
        Ciphertext xr = ctx.add(z, conj_z);  // 2x
        xr.scale *= 2.0;
        Ciphertext yi = ctx.negate(ctx.mul_phase_m(ctx.sub(z, conj_z), 2));  // -i*(2iy) = 2y
        yi.scale *= 2.0;
        if (cnt) {
            cnt->adds += 2;
            cnt->phase_ms += 1;
        }
        return {std::move(xr), std::move(yi)};
    }

    // Dual-lane componentwise product (a_r*b_r) + i*(a_i*b_i) using 2 HMults (1 per token).
    Ciphertext dual_lane_mul(
        const Ciphertext& a,
        const Ciphertext& conj_a,
        const Ciphertext& b,
        const Ciphertext& conj_b,
        OpCounters* cnt = nullptr) const {
        auto [ar, ai] = split_lanes(a, conj_a, cnt);
        auto [br, bi] = split_lanes(b, conj_b, cnt);
        const Ciphertext pr = ks.hmult_and_rescale(ar, br);
        const Ciphertext pi = ks.hmult_and_rescale(ai, bi);
        Ciphertext out = ctx.add(pr, ctx.mul_phase_m(pi, 2));
        if (cnt) {
            cnt->hmults += 2;
            cnt->rescales += 2;
            cnt->phase_ms += 1;
            cnt->adds += 1;
        }
        return out;
    }

    // Exact Dual-Lane Constant Addition + Conjugate Rule: conj(z + c*(1+i)) = conj(z) + c*(1-i).
    Ciphertext add_dual_const(const Ciphertext& z, double c, OpCounters* cnt = nullptr) const {
        const Plaintext pt = ctx.encode_constant({c, c}, z.level, z.scale);
        if (cnt) cnt->adds += 1;
        return ctx.add_plain(z, pt);
    }

    Ciphertext add_dual_const_conj(const Ciphertext& conj_z, double c, OpCounters* cnt = nullptr) const {
        const Plaintext pt = ctx.encode_constant({c, -c}, conj_z.level, conj_z.scale);
        if (cnt) cnt->adds += 1;
        return ctx.add_plain(conj_z, pt);
    }

    // Scale-matched real/complex scalar multiply + rescale (consumes 1 level).
    Ciphertext mult_scalar_rescale(
        const Ciphertext& ct,
        std::complex<double> alpha,
        double mult_scale = 0.0,
        OpCounters* cnt = nullptr) const {
        if (mult_scale <= 0.0) {
            mult_scale = static_cast<double>(ctx.q_mods[ct.level].q);
        }
        const Plaintext pt = ctx.encode_constant(alpha, ct.level, mult_scale);
        Ciphertext out = ctx.mult_plain(ct, pt);
        ctx.rescale_inplace(out);
        if (cnt) {
            cnt->pmults += 1;
            cnt->rescales += 1;
        }
        return out;
    }

    // Align two ciphertexts to the same level and exact scale before addition.
    // Note: if scales differ slightly (e.g. from different q_ell divisors or 4x absorption),
    // caller should match plaintext encoding scale to avoid extra levels.
    Ciphertext align_scale_and_add(
        const Ciphertext& a,
        const Ciphertext& b,
        OpCounters* cnt = nullptr) const {
        Ciphertext aa = a;
        Ciphertext bb = b;
        const size_t lv = std::min(aa.level, bb.level);
        ctx.drop_level_inplace(aa, lv);
        ctx.drop_level_inplace(bb, lv);
        if (cnt) cnt->adds += 1;
        return ctx.add(aa, bb);
    }

    // ========================================================================
    // Hoisted 2D BSGS, Shared-Baby 2D BSGS & 3D Triple-Hoisted BSGS
    // ========================================================================

    // Unhoisted 2D BSGS (Baseline 1: each baby step does its own Decompose+ModUp).
    Ciphertext matvec_bsgs2d_unhoisted(
        const Ciphertext& x,
        const PreparedBSGS2D& mat,
        OpCounters* cnt = nullptr) const {
        std::vector<Ciphertext> babies(mat.n1);
        babies[0] = x;
        for (size_t i = 1; i < mat.n1; ++i) {
            babies[i] = ks.rotate(x, static_cast<int>(i));
            if (cnt) {
                cnt->rotations += 1;
                cnt->decomposes += 1;
            }
        }
        return finish_bsgs2d_giants(babies, mat, cnt);
    }

    // Hoisted 2D BSGS (1 single Decompose+ModUp across all n1-1 baby steps!).
    Ciphertext matvec_bsgs2d_hoisted(
        const Ciphertext& x,
        const PreparedBSGS2D& mat,
        OpCounters* cnt = nullptr) const {
        std::vector<Ciphertext> babies(mat.n1);
        babies[0] = x;
        if (mat.n1 > 1) {
            const HoistedDigits hd = ks.decompose_and_modup(x.c1, x.level);
            if (cnt) cnt->decomposes += 1;
            for (size_t i = 1; i < mat.n1; ++i) {
                babies[i] = ks.rotate_hoisted(x, hd, static_cast<int>(i));
                if (cnt) cnt->hoisted_rots += 1;
            }
        }
        return finish_bsgs2d_giants(babies, mat, cnt);
    }

    // Shared-Baby Real-Slot Pair (Baseline 2: compute W1*x and W2*x sharing the n1-1 baby steps!).
    std::pair<Ciphertext, Ciphertext> matvec_shared_baby_2d_pair(
        const Ciphertext& x,
        const PreparedBSGS2D& mat1,
        const PreparedBSGS2D& mat2,
        OpCounters* cnt = nullptr) const {
        std::vector<Ciphertext> babies(mat1.n1);
        babies[0] = x;
        if (mat1.n1 > 1) {
            const HoistedDigits hd = ks.decompose_and_modup(x.c1, x.level);
            if (cnt) cnt->decomposes += 1;
            for (size_t i = 1; i < mat1.n1; ++i) {
                babies[i] = ks.rotate_hoisted(x, hd, static_cast<int>(i));
                if (cnt) cnt->hoisted_rots += 1;
            }
        }
        Ciphertext y1 = finish_bsgs2d_giants(babies, mat1, cnt);
        Ciphertext y2 = finish_bsgs2d_giants(babies, mat2, cnt);
        return {std::move(y1), std::move(y2)};
    }

    // 3D Triple-Hoisted BSGS (arXiv:2605.17222 Alg. 2: O(n^(1/3)) Galois keys!).
    Ciphertext matvec_thbsgs3d(
        const Ciphertext& x,
        const PreparedTHBSGS3D& mat,
        OpCounters* cnt = nullptr) const {
        // Level 1: single hoisted decompose -> m1 baby steps
        std::vector<Ciphertext> b1(mat.m1);
        b1[0] = x;
        if (mat.m1 > 1) {
            const HoistedDigits hd1 = ks.decompose_and_modup(x.c1, x.level);
            if (cnt) cnt->decomposes += 1;
            for (size_t i = 1; i < mat.m1; ++i) {
                b1[i] = ks.rotate_hoisted(x, hd1, static_cast<int>(i));
                if (cnt) cnt->hoisted_rots += 1;
            }
        }
        // Level 2: hoist each b1[i] once -> m2 mid steps
        std::vector<std::vector<Ciphertext>> b2(mat.m2, std::vector<Ciphertext>(mat.m1));
        for (size_t i = 0; i < mat.m1; ++i) {
            b2[0][i] = b1[i];
            if (mat.m2 > 1) {
                const HoistedDigits hd2 = ks.decompose_and_modup(b1[i].c1, b1[i].level);
                if (cnt) cnt->decomposes += 1;
                for (size_t j = 1; j < mat.m2; ++j) {
                    b2[j][i] = ks.rotate_hoisted(b1[i], hd2, static_cast<int>(mat.m1 * j));
                    if (cnt) cnt->hoisted_rots += 1;
                }
            }
        }
        // Level 3: accumulate per outer giant step k and apply m3-1 giant rotations
        Ciphertext out;
        bool has_out = false;
        for (size_t k = 0; k < mat.m3; ++k) {
            Ciphertext acc;
            bool has_acc = false;
            for (size_t j = 0; j < mat.m2; ++j) {
                for (size_t i = 0; i < mat.m1; ++i) {
                    const size_t idx = (k * mat.m2 + j) * mat.m1 + i;
                    Ciphertext prod = ctx.mult_plain(b2[j][i], mat.pre_diags[idx]);
                    if (cnt) cnt->pmults += 1;
                    if (!has_acc) {
                        acc = std::move(prod);
                        has_acc = true;
                    } else {
                        ctx.add_inplace(acc, prod);
                        if (cnt) cnt->adds += 1;
                    }
                }
            }
            if (k > 0) {
                acc = ks.rotate(acc, static_cast<int>(mat.m1 * mat.m2 * k));
                if (cnt) {
                    cnt->rotations += 1;
                    cnt->decomposes += 1;
                }
            }
            if (!has_out) {
                out = std::move(acc);
                has_out = true;
            } else {
                ctx.add_inplace(out, acc);
                if (cnt) cnt->adds += 1;
            }
        }
        ctx.rescale_inplace(out);
        if (cnt) cnt->rescales += 1;
        return out;
    }

    // ========================================================================
    // Real Encrypted Degree-6/7 SiLU & Full SwiGLU Pipelines (Real-Slot vs SlotGraph)
    // SiLU(g) = c0 + 0.5*g + c2*g^2 + c4*g^4 + c6*g^6 (exact workloads.py coeffs!)
    // ========================================================================

    static constexpr double kSiluC0 = 0.0156;
    static constexpr double kSiluC1 = 0.5;
    static constexpr double kSiluC2 = 0.2385;
    static constexpr double kSiluC4 = -0.0148;
    static constexpr double kSiluC6 = 0.00045;

    // Evaluate degree-6 SiLU(g) on a single real-packed ciphertext g (consumes 4 levels).
    Ciphertext eval_silu_real(const Ciphertext& g, OpCounters* cnt = nullptr) const {
        // g2 = g^2 (level L-1), g4 = g2^2 (level L-2), g6 = g4 * g2 (level L-3).
        const Ciphertext g2 = ks.hmult_and_rescale(g, g);
        const Ciphertext g4 = ks.hmult_and_rescale(g2, g2);
        const Ciphertext g6 = ks.hmult_and_rescale(g4, g2);
        if (cnt) {
            cnt->hmults += 3;
            cnt->rescales += 3;
        }
        // Align all terms to level = g6.level, target final scale S_out = g6.scale * q[g6.level] / q[g6.level] = g6.scale!
        const size_t lv = g6.level;
        const double target_unrescaled = g6.scale * static_cast<double>(ctx.q_mods[lv].q);

        auto scale_term = [&](const Ciphertext& ct, double coeff) {
            Ciphertext t = ct;
            ctx.drop_level_inplace(t, lv);
            const double pt_scale = target_unrescaled / t.scale;
            const Plaintext pt = ctx.encode_constant({coeff, 0.0}, lv, pt_scale);
            if (cnt) cnt->pmults += 1;
            return ctx.mult_plain(t, pt);
        };

        Ciphertext acc = scale_term(g, kSiluC1);
        ctx.add_inplace(acc, scale_term(g2, kSiluC2));
        ctx.add_inplace(acc, scale_term(g4, kSiluC4));
        ctx.add_inplace(acc, scale_term(g6, kSiluC6));
        ctx.rescale_inplace(acc);
        // Add c0 AFTER rescale at ~2^40 scale (avoids 2^80 int64_t overflow!).
        const Plaintext pt_c0 = ctx.encode_constant({kSiluC0, 0.0}, acc.level, acc.scale);
        acc = ctx.add_plain(acc, pt_c0);
        if (cnt) {
            cnt->adds += 4;
            cnt->rescales += 1;
        }
        return acc;
    }

    // Evaluate degree-6 SiLU on TWO tokens packed in z = g_1 + i*g_2 using exact DSq!
    // Uses zero-overhead lane separation so downstream SwiGLU pays ZERO extra sg_conj!
    std::pair<Ciphertext, Ciphertext> eval_silu_dual_split(
        const Ciphertext& g_dual,
        OpCounters* cnt = nullptr) const {
        const Ciphertext g_conj = ks.conjugate(g_dual);
        if (cnt) cnt->conjugations += 1;
        auto [gr, gi] = split_lanes(g_dual, g_conj, cnt);
        const Ciphertext g2 = dsq(g_dual, g_conj, cnt, true);  // 1 HMult for 2 tokens!

        const Ciphertext g2_conj = ks.conjugate(g2);
        if (cnt) cnt->conjugations += 1;
        auto [g2r, g2i] = split_lanes(g2, g2_conj, cnt);
        const Ciphertext g4 = dsq(g2, g2_conj, cnt, true);     // 1 HMult for 2 tokens!

        const Ciphertext g4_conj = ks.conjugate(g4);
        if (cnt) cnt->conjugations += 1;
        auto [g4r, g4i] = split_lanes(g4, g4_conj, cnt);

        Ciphertext g2r_d = g2r;
        Ciphertext g2i_d = g2i;
        ctx.drop_level_inplace(g2r_d, g4r.level);
        ctx.drop_level_inplace(g2i_d, g4i.level);
        const Ciphertext g6r = ks.hmult_and_rescale(g4r, g2r_d);
        const Ciphertext g6i = ks.hmult_and_rescale(g4i, g2i_d);
        if (cnt) {
            cnt->hmults += 2;
            cnt->rescales += 2;
        }

        const size_t lv = g6r.level;
        // Choose clean target scale ~2^40 (base scale) so pt_scale stays safely inside [2^30, 2^46]!
        const double out_scale = std::ldexp(1.0, ctx.profile.scale_bits);
        const double target_unrescaled = out_scale * static_cast<double>(ctx.q_mods[lv].q);

        auto combine_lane = [&](const Ciphertext& t1, const Ciphertext& t2, const Ciphertext& t4, const Ciphertext& t6) {
            auto scale_term = [&](const Ciphertext& ct, double coeff) {
                Ciphertext t = ct;
                ctx.drop_level_inplace(t, lv);
                const double pt_scale = target_unrescaled / t.scale;
                const Plaintext pt = ctx.encode_constant({coeff, 0.0}, lv, pt_scale);
                if (cnt) cnt->pmults += 1;
                return ctx.mult_plain(t, pt);
            };
            Ciphertext acc = scale_term(t1, kSiluC1);
            ctx.add_inplace(acc, scale_term(t2, kSiluC2));
            ctx.add_inplace(acc, scale_term(t4, kSiluC4));
            ctx.add_inplace(acc, scale_term(t6, kSiluC6));
            ctx.rescale_inplace(acc);
            const Plaintext pt_c0 = ctx.encode_constant({kSiluC0, 0.0}, acc.level, acc.scale);
            acc = ctx.add_plain(acc, pt_c0);
            if (cnt) {
                cnt->adds += 4;
                cnt->rescales += 1;
            }
            return acc;
        };

        return {combine_lane(gr, g2r, g4r, g6r), combine_lane(gi, g2i, g4i, g6i)};
    }

    Ciphertext eval_silu_dual(const Ciphertext& g_dual, OpCounters* cnt = nullptr) const {
        auto [sr, si] = eval_silu_dual_split(g_dual, cnt);
        Ciphertext out = ctx.add(sr, ctx.mul_phase_m(si, 2));
        if (cnt) {
            cnt->phase_ms += 1;
            cnt->adds += 1;
        }
        return out;
    }

    // Complete Real-Slot Shared-Baby SwiGLU Baseline (1 token: 21 rots + 4 HMults).
    Ciphertext run_swiglu_real_shared_baby(
        const Ciphertext& x_real,
        const PreparedBSGS2D& w_gate,
        const PreparedBSGS2D& w_up,
        OpCounters* cnt = nullptr) const {
        auto [g, u] = matvec_shared_baby_2d_pair(x_real, w_gate, w_up, cnt);
        const Ciphertext sg = eval_silu_real(g, cnt);
        Ciphertext u_aligned = u;
        ctx.drop_level_inplace(u_aligned, sg.level);
        Ciphertext out = ks.hmult_and_rescale(sg, u_aligned);
        if (cnt) {
            cnt->hmults += 1;
            cnt->rescales += 1;
        }
        return out;
    }

    // Complete Real-Slot Unhoisted SwiGLU Baseline 1 (1 token: 28 rots + 4 HMults).
    Ciphertext run_swiglu_real_unhoisted(
        const Ciphertext& x_real,
        const PreparedBSGS2D& w_gate,
        const PreparedBSGS2D& w_up,
        OpCounters* cnt = nullptr) const {
        const Ciphertext g = matvec_bsgs2d_unhoisted(x_real, w_gate, cnt);
        const Ciphertext u = matvec_bsgs2d_unhoisted(x_real, w_up, cnt);
        const Ciphertext sg = eval_silu_real(g, cnt);
        Ciphertext u_aligned = u;
        ctx.drop_level_inplace(u_aligned, sg.level);
        Ciphertext out = ks.hmult_and_rescale(sg, u_aligned);
        if (cnt) {
            cnt->hmults += 1;
            cnt->rescales += 1;
        }
        return out;
    }

    // Complete SlotGraph Single-Token Complex-Fused SwiGLU (14 rots + 1 conj + 4 HMults, 1 live ct!).
    Ciphertext run_swiglu_slotgraph_single(
        const Ciphertext& x_real,
        const PreparedBSGS2D& w_fused,
        OpCounters* cnt = nullptr) const {
        const Ciphertext z = matvec_bsgs2d_hoisted(x_real, w_fused, cnt);
        const Ciphertext z_conj = ks.conjugate(z);
        if (cnt) cnt->conjugations += 1;
        auto [g, u] = split_lanes(z, z_conj, cnt);
        const Ciphertext sg = eval_silu_real(g, cnt);
        // Repack sg + i*u (0 levels) -> CrossProdB? Note sg and u have same level after drop,
        // or direct 1-HMult sg*u (exact same 1 HMult, zero extra conj!).
        Ciphertext u_aligned = u;
        ctx.drop_level_inplace(u_aligned, sg.level);
        Ciphertext out = ks.hmult_and_rescale(sg, u_aligned);
        if (cnt) {
            cnt->hmults += 1;
            cnt->rescales += 1;
        }
        return out;
    }

    // Complete SlotGraph Single-Token Complex-Fused 3D TH-BSGS SwiGLU (only 9 Galois keys at n=64!).
    Ciphertext run_swiglu_slotgraph_single_th3d(
        const Ciphertext& x_real,
        const PreparedTHBSGS3D& w_fused_3d,
        OpCounters* cnt = nullptr) const {
        const Ciphertext z = matvec_thbsgs3d(x_real, w_fused_3d, cnt);
        const Ciphertext z_conj = ks.conjugate(z);
        if (cnt) cnt->conjugations += 1;
        auto [g, u] = split_lanes(z, z_conj, cnt);
        const Ciphertext sg = eval_silu_real(g, cnt);
        Ciphertext u_aligned = u;
        ctx.drop_level_inplace(u_aligned, sg.level);
        Ciphertext out = ks.hmult_and_rescale(sg, u_aligned);
        if (cnt) {
            cnt->hmults += 1;
            cnt->rescales += 1;
        }
        return out;
    }

    // Complete SlotGraph Dual-Stream (B=2) SwiGLU: packs x1 + i*x2 (2 tokens simultaneously!).
    // Zero redundant sg_conj via split-lane conjugate reuse (4 conj total = 2.0 conj/tok, 3.0 HMults/tok!).
    Ciphertext run_swiglu_slotgraph_dual_stream(
        const Ciphertext& x_dual,
        const PreparedBSGS2D& w_gate,
        const PreparedBSGS2D& w_up,
        OpCounters* cnt = nullptr) const {
        auto [g_dual, u_dual] = matvec_shared_baby_2d_pair(x_dual, w_gate, w_up, cnt);
        auto [sg_r, sg_i] = eval_silu_dual_split(g_dual, cnt);
        Ciphertext u_aligned = u_dual;
        ctx.drop_level_inplace(u_aligned, sg_r.level);
        const Ciphertext u_conj = ks.conjugate(u_aligned);
        if (cnt) cnt->conjugations += 1;
        auto [u_r, u_i] = split_lanes(u_aligned, u_conj, cnt);
        const Ciphertext out_r = ks.hmult_and_rescale(sg_r, u_r);
        const Ciphertext out_i = ks.hmult_and_rescale(sg_i, u_i);
        Ciphertext out = ctx.add(out_r, ctx.mul_phase_m(out_i, 2));
        if (cnt) {
            cnt->hmults += 2;
            cnt->rescales += 2;
            cnt->phase_ms += 1;
            cnt->adds += 1;
        }
        return out;
    }

    // 4-Stage Double-Angle EvalMod Chain: T_{2k}(x) = 2*x^2 - 1 (4 stages = 4 levels).
    // Real-slot baseline runs 2 independent ciphertexts (8 HMults); Dual-lane DSq runs 1 ct (4 HMults)!
    Ciphertext run_evalmod_dual_4stage(const Ciphertext& z_in, int stages = 4, OpCounters* cnt = nullptr) const {
        Ciphertext cur = z_in;
        for (int s = 0; s < stages; ++s) {
            const Ciphertext cur_c = ks.conjugate(cur);
            if (cnt) cnt->conjugations += 1;
            // dsq returns 4*(x^2 + i*y^2); absorbing 2.0 instead of 4.0 gives exact 2*(x^2 + i*y^2)!
            Ciphertext sq = dsq(cur, cur_c, cnt, false);
            sq.scale *= 2.0;  // 4*(x^2+iy^2) / (2*S) = 2*(x^2+iy^2) / S!
            const Plaintext pt_neg1 = ctx.encode_constant({-1.0, -1.0}, sq.level, sq.scale);
            cur = ctx.add_plain(sq, pt_neg1);
            if (cnt) cnt->adds += 1;
        }
        return cur;
    }

    std::pair<Ciphertext, Ciphertext> run_evalmod_real_4stage(
        const Ciphertext& x1_in,
        const Ciphertext& x2_in,
        int stages = 4,
        OpCounters* cnt = nullptr) const {
        Ciphertext c1 = x1_in;
        Ciphertext c2 = x2_in;
        for (int s = 0; s < stages; ++s) {
            Ciphertext sq1 = ks.hmult_and_rescale(c1, c1);
            Ciphertext sq2 = ks.hmult_and_rescale(c2, c2);
            if (cnt) {
                cnt->hmults += 2;
                cnt->rescales += 2;
            }
            sq1 = ctx.add(sq1, sq1);
            sq2 = ctx.add(sq2, sq2);
            const Plaintext pt1 = ctx.encode_constant({-1.0, 0.0}, sq1.level, sq1.scale);
            const Plaintext pt2 = ctx.encode_constant({-1.0, 0.0}, sq2.level, sq2.scale);
            c1 = ctx.add_plain(sq1, pt1);
            c2 = ctx.add_plain(sq2, pt2);
            if (cnt) cnt->adds += 4;
        }
        return {std::move(c1), std::move(c2)};
    }

    // Two-Image AESPA ResNet-20 Quadratic Activation Block:
    // Applies linear mix + exact quad activation (a2*x^2 + a1*x + a0) over 2 images.
    // Dual-lane packs Img1 + i*Img2 -> 1 BSGS2D + 1 DSq (1 HMult) vs 2 BSGS2D + 2 HMults!
    Ciphertext run_aespa_block_dual(
        const Ciphertext& img_dual,
        const PreparedBSGS2D& conv_mat,
        double a2,
        double a1,
        double a0,
        OpCounters* cnt = nullptr) const {
        const Ciphertext lin = matvec_bsgs2d_hoisted(img_dual, conv_mat, cnt);
        const Ciphertext lin_c = ks.conjugate(lin);
        if (cnt) cnt->conjugations += 1;
        const Ciphertext sq = dsq(lin, lin_c, cnt, true);  // 1 HMult for 2 images!

        const size_t lv = sq.level;
        const double target_unrescaled = sq.scale * static_cast<double>(ctx.q_mods[lv].q);
        Ciphertext t2 = ctx.mult_plain(sq, ctx.encode_constant({a2, 0.0}, lv, target_unrescaled / sq.scale));
        Ciphertext lin_drop = lin;
        ctx.drop_level_inplace(lin_drop, lv);
        Ciphertext t1 = ctx.mult_plain(
            lin_drop, ctx.encode_constant({a1, 0.0}, lv, target_unrescaled / lin_drop.scale));
        ctx.add_inplace(t2, t1);
        ctx.rescale_inplace(t2);
        // Add a0*(1 + i) AFTER rescale at ~2^40 scale (zero int64_t overflow!).
        t2 = ctx.add_plain(t2, ctx.encode_constant({a0, a0}, t2.level, t2.scale));
        if (cnt) {
            cnt->pmults += 2;
            cnt->adds += 2;
            cnt->rescales += 1;
        }
        return t2;
    }

    std::pair<Ciphertext, Ciphertext> run_aespa_block_real_pair(
        const Ciphertext& img1,
        const Ciphertext& img2,
        const PreparedBSGS2D& conv_mat,
        double a2,
        double a1,
        double a0,
        OpCounters* cnt = nullptr) const {
        auto run_one = [&](const Ciphertext& img) {
            const Ciphertext lin = matvec_bsgs2d_hoisted(img, conv_mat, cnt);
            const Ciphertext sq = ks.hmult_and_rescale(lin, lin);
            if (cnt) {
                cnt->hmults += 1;
                cnt->rescales += 1;
            }
            const size_t lv = sq.level;
            const double target_unrescaled = sq.scale * static_cast<double>(ctx.q_mods[lv].q);
            Ciphertext t2 = ctx.mult_plain(sq, ctx.encode_constant({a2, 0.0}, lv, target_unrescaled / sq.scale));
            Ciphertext lin_drop = lin;
            ctx.drop_level_inplace(lin_drop, lv);
            Ciphertext t1 = ctx.mult_plain(
                lin_drop, ctx.encode_constant({a1, 0.0}, lv, target_unrescaled / lin_drop.scale));
            ctx.add_inplace(t2, t1);
            ctx.rescale_inplace(t2);
            // Add a0 AFTER rescale at ~2^40 scale!
            t2 = ctx.add_plain(t2, ctx.encode_constant({a0, 0.0}, t2.level, t2.scale));
            if (cnt) {
                cnt->pmults += 2;
                cnt->adds += 2;
                cnt->rescales += 1;
            }
            return t2;
        };
        return {run_one(img1), run_one(img2)};
    }

private:
    Ciphertext finish_bsgs2d_giants(
        const std::vector<Ciphertext>& babies,
        const PreparedBSGS2D& mat,
        OpCounters* cnt) const {
        Ciphertext out;
        bool has_out = false;
        for (size_t j = 0; j < mat.n2; ++j) {
            Ciphertext acc;
            bool has_acc = false;
            for (size_t i = 0; i < mat.n1; ++i) {
                Ciphertext prod = ctx.mult_plain(babies[i], mat.pre_diags[j * mat.n1 + i]);
                if (cnt) cnt->pmults += 1;
                if (!has_acc) {
                    acc = std::move(prod);
                    has_acc = true;
                } else {
                    ctx.add_inplace(acc, prod);
                    if (cnt) cnt->adds += 1;
                }
            }
            if (j > 0) {
                acc = ks.rotate(acc, static_cast<int>(mat.n1 * j));
                if (cnt) {
                    cnt->rotations += 1;
                    cnt->decomposes += 1;
                }
            }
            if (!has_out) {
                out = std::move(acc);
                has_out = true;
            } else {
                ctx.add_inplace(out, acc);
                if (cnt) cnt->adds += 1;
            }
        }
        ctx.rescale_inplace(out);
        if (cnt) cnt->rescales += 1;
        return out;
    }
};

// ============================================================================
// Compiler-Driven Opcode PlanExecutor (Branch 6: ILP Schedule -> Real RLWE!)
// ============================================================================

enum class PlanOpcode : int32_t {
    INPUT = 0,               // arg0 = input_idx
    ADD = 1,                 // arg0, arg1
    SUB = 2,                 // arg0, arg1
    NEG = 3,                 // arg0
    CONJ = 4,                // arg0
    ROT = 5,                 // arg0, param_i = step
    PHASE_M = 6,             // arg0, param_i = pow_m in {1,2,3}
    ADD_DUAL_CONST = 7,      // arg0, param_f = c (adds c*(1+i))
    ADD_DUAL_CONST_CONJ = 8, // arg0, param_f = c (adds c*(1-i))
    HMULT = 9,               // arg0, arg1
    DSQ = 10,                // arg0 = z, arg1 = conj(z)
    CROSSPROD_A = 11,        // arg0 = z
    CROSSPROD_B = 12,        // arg0 = z, arg1 = conj(z)
    BSGS2D = 13,             // arg0 = x, param_i = prepared_2d_idx
    THBSGS3D = 14,           // arg0 = x, param_i = prepared_3d_idx
    SILU_REAL = 15,          // arg0 = g
    SILU_DUAL = 16,          // arg0 = g_dual
    EVALMOD_DUAL_4 = 17,     // arg0 = z, param_i = stages
    SPLIT_REAL = 18,         // arg0 = z, arg1 = conj(z) -> x
    SPLIT_IMAG = 19,         // arg0 = z, arg1 = conj(z) -> y
    PMULT_SCALAR = 20,       // arg0 = x, param_f = alpha_real
    PAIR_REAL_IMAG = 21,     // arg0 = x, arg1 = y -> x + i*y (0 levels, 1 PhaseM2 + 1 Add!)
};

struct PlanInstr {
    int32_t opcode = 0;
    int32_t arg0 = -1;
    int32_t arg1 = -1;
    int32_t param_i = 0;
    double param_f = 0.0;
};

struct PlanExecReport {
    Ciphertext output;
    OpCounters counters;
    double elapsed_us = 0.0;
};

inline PlanExecReport execute_compiled_plan(
    const DualLaneEngine& eng,
    const std::vector<PlanInstr>& program,
    const std::vector<Ciphertext>& inputs,
    const std::vector<PreparedBSGS2D>& mats_2d,
    const std::vector<PreparedTHBSGS3D>& mats_3d) {
    if (program.empty()) {
        throw std::invalid_argument("Compiled plan is empty");
    }
    OpCounters cnt;
    std::vector<Ciphertext> regs(program.size());
    const auto t0 = std::chrono::steady_clock::now();

    for (size_t pc = 0; pc < program.size(); ++pc) {
        const PlanInstr& ins = program[pc];
        const auto op = static_cast<PlanOpcode>(ins.opcode);
        switch (op) {
            case PlanOpcode::INPUT:
                regs[pc] = inputs.at(static_cast<size_t>(ins.arg0));
                break;
            case PlanOpcode::ADD:
                regs[pc] = eng.align_scale_and_add(regs.at(ins.arg0), regs.at(ins.arg1), &cnt);
                break;
            case PlanOpcode::SUB: {
                Ciphertext a = regs.at(ins.arg0);
                Ciphertext b = regs.at(ins.arg1);
                const size_t lv = std::min(a.level, b.level);
                eng.ctx.drop_level_inplace(a, lv);
                eng.ctx.drop_level_inplace(b, lv);
                regs[pc] = eng.ctx.sub(a, b);
                cnt.adds += 1;
                break;
            }
            case PlanOpcode::NEG:
                regs[pc] = eng.ctx.negate(regs.at(ins.arg0));
                break;
            case PlanOpcode::CONJ:
                regs[pc] = eng.ks.conjugate(regs.at(ins.arg0));
                cnt.conjugations += 1;
                cnt.decomposes += 1;
                break;
            case PlanOpcode::ROT:
                regs[pc] = eng.ks.rotate(regs.at(ins.arg0), ins.param_i);
                cnt.rotations += 1;
                cnt.decomposes += 1;
                break;
            case PlanOpcode::PHASE_M:
                regs[pc] = eng.ctx.mul_phase_m(regs.at(ins.arg0), ins.param_i);
                cnt.phase_ms += 1;
                break;
            case PlanOpcode::ADD_DUAL_CONST:
                regs[pc] = eng.add_dual_const(regs.at(ins.arg0), ins.param_f, &cnt);
                break;
            case PlanOpcode::ADD_DUAL_CONST_CONJ:
                regs[pc] = eng.add_dual_const_conj(regs.at(ins.arg0), ins.param_f, &cnt);
                break;
            case PlanOpcode::HMULT: {
                Ciphertext a = regs.at(ins.arg0);
                Ciphertext b = regs.at(ins.arg1);
                const size_t lv = std::min(a.level, b.level);
                eng.ctx.drop_level_inplace(a, lv);
                eng.ctx.drop_level_inplace(b, lv);
                regs[pc] = eng.ks.hmult_and_rescale(a, b);
                cnt.hmults += 1;
                cnt.rescales += 1;
                break;
            }
            case PlanOpcode::DSQ:
                regs[pc] = eng.dsq(regs.at(ins.arg0), regs.at(ins.arg1), &cnt, true);
                break;
            case PlanOpcode::CROSSPROD_A:
                regs[pc] = eng.cross_prod_a(regs.at(ins.arg0), &cnt, true);
                break;
            case PlanOpcode::CROSSPROD_B:
                regs[pc] = eng.cross_prod_b(regs.at(ins.arg0), regs.at(ins.arg1), &cnt, true);
                break;
            case PlanOpcode::BSGS2D:
                regs[pc] = eng.matvec_bsgs2d_hoisted(
                    regs.at(ins.arg0), mats_2d.at(static_cast<size_t>(ins.param_i)), &cnt);
                break;
            case PlanOpcode::THBSGS3D:
                regs[pc] = eng.matvec_thbsgs3d(
                    regs.at(ins.arg0), mats_3d.at(static_cast<size_t>(ins.param_i)), &cnt);
                break;
            case PlanOpcode::SILU_REAL:
                regs[pc] = eng.eval_silu_real(regs.at(ins.arg0), &cnt);
                break;
            case PlanOpcode::SILU_DUAL:
                regs[pc] = eng.eval_silu_dual(regs.at(ins.arg0), &cnt);
                break;
            case PlanOpcode::EVALMOD_DUAL_4:
                regs[pc] = eng.run_evalmod_dual_4stage(regs.at(ins.arg0), ins.param_i, &cnt);
                break;
            case PlanOpcode::SPLIT_REAL:
                regs[pc] = eng.split_lanes(regs.at(ins.arg0), regs.at(ins.arg1), &cnt).first;
                break;
            case PlanOpcode::SPLIT_IMAG:
                regs[pc] = eng.split_lanes(regs.at(ins.arg0), regs.at(ins.arg1), &cnt).second;
                break;
            case PlanOpcode::PMULT_SCALAR:
                regs[pc] = eng.mult_scalar_rescale(regs.at(ins.arg0), {ins.param_f, 0.0}, 0.0, &cnt);
                break;
            case PlanOpcode::PAIR_REAL_IMAG: {
                Ciphertext x = regs.at(ins.arg0);
                Ciphertext y = regs.at(ins.arg1);
                const size_t lv = std::min(x.level, y.level);
                eng.ctx.drop_level_inplace(x, lv);
                eng.ctx.drop_level_inplace(y, lv);
                regs[pc] = eng.ctx.add(x, eng.ctx.mul_phase_m(y, 2));
                cnt.phase_ms += 1;
                cnt.adds += 1;
                break;
            }
            default:
                throw std::invalid_argument("Unknown PlanOpcode");
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    PlanExecReport rep;
    rep.output = std::move(regs.back());
    rep.counters = cnt;
    rep.elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return rep;
}

}  // namespace slotgraph_ckks
