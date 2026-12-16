#pragma once

// SlotGraph (E1) Phase 1 — Hybrid Key-Switching (Decompose / ModUp / InnerProd / ModDown),
// RelinKey, Galois Rotation & Conjugation Keys, Single/Double-Hoisted Baby Steps & Key-RAM Accounting.

#include "ckks_context.hpp"

#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <vector>

namespace slotgraph_ckks {

// One Hybrid Switching Key (dnum digits, each encrypting P * tilde{Q}_d * s_from under s_to mod Q*P).
// Stored pre-scaled in Montgomery domain (val * 2^52 mod q_j) for 1-IFMA key-switch inner products!
struct SwitchingKey {
    std::vector<PolyRNS> b_mont;  // [num_digits], each has total_limbs (Q + P) in NTT-Montgomery form
    std::vector<PolyRNS> a_mont;  // [num_digits], each has total_limbs (Q + P) in NTT-Montgomery form

    size_t memory_bytes() const noexcept {
        size_t total = 0;
        for (const auto& p : b_mont) total += p.data.size() * sizeof(uint64_t);
        for (const auto& p : a_mont) total += p.data.size() * sizeof(uint64_t);
        return total;
    }
};

// Hoisted Decomposition of a ciphertext polynomial c1 at level ell:
// digits_ntt[d] holds digit d lifted to all active Q limbs (0..ell) + all P limbs in NTT form!
struct HoistedDigits {
    size_t level = 0;
    size_t active_digits = 0;
    std::vector<PolyRNS> digits_ntt;  // [active_digits], each of (level + 1 + num_p) limbs
};

// Extended-basis ciphertext (Q_level U P) before ModDown (for Double-Hoisted BSGS!).
struct ExtendedCiphertext {
    size_t level = 0;
    double scale = 1.0;
    PolyRNS c0_ext;  // (level + 1 + num_p) limbs in NTT
    PolyRNS c1_ext;  // (level + 1 + num_p) limbs in NTT
};

class KeySwitchEngine {
public:
    const CKKSContext& ctx;
    SwitchingKey relin_key;
    SwitchingKey conj_key;
    std::map<int, SwitchingKey> rot_keys;

    // Cached exact BaseConvPlan per (digit_index, level) for ModUp from active digit limbs -> remaining Q_level U P.
    mutable std::mutex modup_cache_mu_;
    mutable std::map<std::pair<size_t, size_t>, BaseConvPlan> modup_plan_cache;

    explicit KeySwitchEngine(const CKKSContext& context) : ctx(context) {}

    // Generate switching key from s_from_ntt (total_limbs in NTT) to sk (s_to).
    SwitchingKey gen_switching_key(
        const PolyRNS& s_from_ntt,
        const SecretKey& sk,
        uint64_t rng_seed) const {
        SwitchingKey key;
        key.b_mont.resize(ctx.num_digits);
        key.a_mont.resize(ctx.num_digits);

        std::mt19937_64 master_rng(rng_seed);
        for (size_t d = 0; d < ctx.num_digits; ++d) {
            key.b_mont[d] = PolyRNS(ctx.n, ctx.total_limbs, true);
            key.a_mont[d] = PolyRNS(ctx.n, ctx.total_limbs, true);

            // Sample discrete Gaussian noise e_d (sigma = 3.2) once per digit.
            std::normal_distribution<double> gauss(0.0, ctx.profile.sigma);
            std::vector<int64_t> err(ctx.n);
            for (size_t i = 0; i < ctx.n; ++i) {
                err[i] = static_cast<int64_t>(std::llround(gauss(master_rng)));
            }
            std::vector<uint64_t> limb_seeds(ctx.total_limbs);
            for (size_t j = 0; j < ctx.total_limbs; ++j) limb_seeds[j] = master_rng();

            // Mark which Q limbs belong to digit d (tilde{Q}_d == 1 mod q_j iff j in digit d, else 0).
            std::vector<bool> in_digit(ctx.total_limbs, false);
            for (size_t lj : ctx.digit_limbs[d]) in_digit[lj] = true;

            ctx.pool->parallel_for(ctx.total_limbs, [&](size_t j) {
                const NTTPlan& plan = *ctx.all_ntts[j];
                const uint64_t q = plan.mod.q;

                std::mt19937_64 lrng(limb_seeds[j]);
                std::uniform_int_distribution<uint64_t> udist(0, q - 1);
                std::vector<uint64_t> a_std(ctx.n);
                for (size_t i = 0; i < ctx.n; ++i) a_std[i] = udist(lrng);

                // e_d mod q in NTT domain.
                std::vector<uint64_t> b_std(ctx.n);
                for (size_t i = 0; i < ctx.n; ++i) {
                    const int64_t ev = err[i];
                    if (ev >= 0) {
                        b_std[i] = static_cast<uint64_t>(ev) % q;
                    } else {
                        const uint64_t mag = static_cast<uint64_t>(-ev) % q;
                        b_std[i] = (mag == 0) ? 0 : (q - mag);
                    }
                }
                plan.forward(b_std.data(), ctx.isa);

                // b_std = e_d - a_std * s_to (mod q)
                std::vector<uint64_t> a_s(ctx.n);
                mul_mont_vec(a_s.data(), a_std.data(), sk.s_ntt_mont.limb(j), ctx.n, plan.mod, ctx.isa);
                sub_mod_vec(b_std.data(), b_std.data(), a_s.data(), ctx.n, plan.mod, ctx.isa);

                // For j in digit d: add P * s_from (mod q_j). (For j not in digit d or j in P: 0!)
                if (in_digit[j]) {
                    uint64_t p_mod_q = 1;
                    for (size_t k = 0; k < ctx.num_p; ++k) {
                        p_mod_q = mul_mod_u64(p_mod_q, ctx.p_mods[k].q % q, q);
                    }
                    const uint64_t p_shoup = compute_shoup_52(p_mod_q, q);
                    std::vector<uint64_t> p_sfrom(ctx.n);
                    mul_const_shoup_vec(
                        p_sfrom.data(), s_from_ntt.limb(j), p_mod_q, p_shoup, ctx.n, plan.mod, ctx.isa);
                    add_mod_vec(b_std.data(), b_std.data(), p_sfrom.data(), ctx.n, plan.mod, ctx.isa);
                }

                // Store both a and b pre-scaled by 2^52 mod q for 1-IFMA key-switch inner products!
                uint64_t* am = key.a_mont[d].limb(j);
                uint64_t* bm = key.b_mont[d].limb(j);
                for (size_t i = 0; i < ctx.n; ++i) {
                    am[i] = plan.mod.to_mont(a_std[i]);
                    bm[i] = plan.mod.to_mont(b_std[i]);
                }
            });
        }
        return key;
    }

    void gen_relin_key(const SecretKey& sk, uint64_t seed = 1001ULL) {
        PolyRNS s2(ctx.n, ctx.total_limbs, true);
        ctx.pool->parallel_for(ctx.total_limbs, [&](size_t j) {
            mul_mont_vec(
                s2.limb(j), sk.s_ntt.limb(j), sk.s_ntt_mont.limb(j), ctx.n, ctx.all_ntts[j]->mod, ctx.isa);
        });
        relin_key = gen_switching_key(s2, sk, seed);
    }

    void gen_conj_key(const SecretKey& sk, uint64_t seed = 2002ULL) {
        const uint64_t g = ctx.conj_galois_elt();
        (void)ctx.get_galois_perm(g);
        PolyRNS s_conj(ctx.n, ctx.total_limbs, true);
        ctx.pool->parallel_for(ctx.total_limbs, [&](size_t j) {
            ctx.apply_galois_limb(s_conj.limb(j), sk.s_ntt.limb(j), g);
        });
        conj_key = gen_switching_key(s_conj, sk, seed);
    }

    void ensure_rot_key(int step, const SecretKey& sk, uint64_t base_seed = 3003ULL) {
        const int norm = ((step % static_cast<int>(ctx.slots)) + static_cast<int>(ctx.slots)) %
                         static_cast<int>(ctx.slots);
        if (norm == 0 || rot_keys.count(norm) > 0) return;
        const uint64_t g = ctx.rotation_galois_elt(norm);
        (void)ctx.get_galois_perm(g);
        PolyRNS s_rot(ctx.n, ctx.total_limbs, true);
        ctx.pool->parallel_for(ctx.total_limbs, [&](size_t j) {
            ctx.apply_galois_limb(s_rot.limb(j), sk.s_ntt.limb(j), g);
        });
        rot_keys.emplace(norm, gen_switching_key(s_rot, sk, base_seed + static_cast<uint64_t>(norm) * 7919ULL));
    }

    void ensure_rot_keys(const std::vector<int>& steps, const SecretKey& sk) {
        for (int s : steps) ensure_rot_key(s, sk);
    }

    size_t total_galois_key_bytes() const noexcept {
        size_t bytes = conj_key.memory_bytes();
        for (const auto& [_, k] : rot_keys) bytes += k.memory_bytes();
        return bytes;
    }

    // ========================================================================
    // Stage 1: Decompose + ModUp (Shared ONCE Across All Hoisted Baby Steps!)
    // ========================================================================

    HoistedDigits decompose_and_modup(const PolyRNS& poly_ntt, size_t level) const {
        const size_t q_cnt = level + 1;
        const size_t ext_limbs = q_cnt + ctx.num_p;

        // Convert active Q limbs to coefficient domain once.
        std::vector<uint64_t> poly_coeff(q_cnt * ctx.n);
        ctx.pool->parallel_for(q_cnt, [&](size_t j) {
            uint64_t* dst = poly_coeff.data() + j * ctx.n;
            std::memcpy(dst, poly_ntt.limb(j), ctx.n * sizeof(uint64_t));
            ctx.q_ntts[j].inverse(dst, ctx.isa);
        });

        HoistedDigits hd;
        hd.level = level;
        hd.active_digits = 0;
        for (size_t d = 0; d < ctx.num_digits; ++d) {
            bool any = false;
            for (size_t lj : ctx.digit_limbs[d]) {
                if (lj <= level) {
                    any = true;
                    break;
                }
            }
            if (any) ++hd.active_digits;
        }
        hd.digits_ntt.resize(hd.active_digits);

        for (size_t d = 0; d < hd.active_digits; ++d) {
            std::vector<size_t> src_idx;
            std::vector<bool> is_src(q_cnt, false);
            for (size_t lj : ctx.digit_limbs[d]) {
                if (lj <= level) {
                    src_idx.push_back(lj);
                    is_src[lj] = true;
                }
            }
            const auto& plan = get_modup_plan(d, level, src_idx);

            std::vector<uint64_t> src_buf(src_idx.size() * ctx.n);
            for (size_t i = 0; i < src_idx.size(); ++i) {
                std::memcpy(
                    src_buf.data() + i * ctx.n,
                    poly_coeff.data() + src_idx[i] * ctx.n,
                    ctx.n * sizeof(uint64_t));
            }

            const size_t dr = plan.dst_mods.size();
            std::vector<uint64_t> dst_coeff(dr * ctx.n);
            plan.convert_exact_signed(src_buf.data(), dst_coeff.data(), ctx.n, ctx.isa, ctx.pool.get());

            // Assemble extended NTT polynomial [0..level] U [P_0..P_{K-1}].
            PolyRNS d_ntt(ctx.n, ext_limbs, true);
            // Source limbs already known in NTT domain directly from poly_ntt!
            for (size_t lj : src_idx) {
                std::memcpy(d_ntt.limb(lj), poly_ntt.limb(lj), ctx.n * sizeof(uint64_t));
            }
            // Non-source Q limbs + all P limbs: forward NTT from dst_coeff.
            std::vector<std::pair<size_t, size_t>> dst_map;  // (dst_coeff_idx, ext_limb_idx)
            dst_map.reserve(dr);
            size_t di = 0;
            for (size_t j = 0; j < q_cnt; ++j) {
                if (!is_src[j]) dst_map.emplace_back(di++, j);
            }
            for (size_t k = 0; k < ctx.num_p; ++k) {
                dst_map.emplace_back(di++, q_cnt + k);
            }

            ctx.pool->parallel_for(dst_map.size(), [&](size_t idx) {
                const auto [c_idx, ext_j] = dst_map[idx];
                uint64_t* target = d_ntt.limb(ext_j);
                std::memcpy(target, dst_coeff.data() + c_idx * ctx.n, ctx.n * sizeof(uint64_t));
                const NTTPlan& ntt = (ext_j < q_cnt) ? ctx.q_ntts[ext_j] : ctx.p_ntts[ext_j - q_cnt];
                ntt.forward(target, ctx.isa);
            });

            hd.digits_ntt[d] = std::move(d_ntt);
        }
        return hd;
    }

    // ========================================================================
    // Stage 2: KeySwitch Inner Product in Extended Basis (Optional Galois Perm!)
    // ========================================================================

    // Computes extended-basis (d0_ext, d1_ext) = sum_d perm_g(digits[d]) * key[d] (mod Q_level * P).
    // If g == 0, no permutation is applied (used for relinearization).
    void keyswitch_ext_from_digits(
        const HoistedDigits& hd,
        const SwitchingKey& key,
        uint64_t g,
        PolyRNS& out_c0_ext,
        PolyRNS& out_c1_ext) const {
        const size_t q_cnt = hd.level + 1;
        const size_t ext_limbs = q_cnt + ctx.num_p;
        out_c0_ext = PolyRNS(ctx.n, ext_limbs, true);
        out_c1_ext = PolyRNS(ctx.n, ext_limbs, true);
        const std::vector<size_t>* perm = (g != 0) ? &ctx.get_galois_perm(g) : nullptr;

        ctx.pool->parallel_for(ext_limbs, [&](size_t ext_j) {
            const size_t key_j = (ext_j < q_cnt) ? ext_j : (ctx.num_q + (ext_j - q_cnt));
            const Modulus& mod = ctx.all_ntts[key_j]->mod;
            uint64_t* acc0 = out_c0_ext.limb(ext_j);
            uint64_t* acc1 = out_c1_ext.limb(ext_j);
            std::vector<uint64_t> perm_buf;
            if (perm != nullptr) perm_buf.resize(ctx.n);

            for (size_t d = 0; d < hd.active_digits; ++d) {
                const uint64_t* dig = hd.digits_ntt[d].limb(ext_j);
                const uint64_t* src_ptr = dig;
                if (perm != nullptr) {
                    const auto& p = *perm;
                    for (size_t i = 0; i < ctx.n; ++i) perm_buf[i] = dig[p[i]];
                    src_ptr = perm_buf.data();
                }
                fma_mont_vec(acc0, src_ptr, key.b_mont[d].limb(key_j), ctx.n, mod, ctx.isa);
                fma_mont_vec(acc1, src_ptr, key.a_mont[d].limb(key_j), ctx.n, mod, ctx.isa);
            }
        });
    }

    // ========================================================================
    // Stage 3: Exact ModDown (Divide Extended-Basis Poly by P with Nearest Rounding)
    // ========================================================================

    PolyRNS moddown(const PolyRNS& poly_ext, size_t level) const {
        const size_t q_cnt = level + 1;

        // 1. Convert the P limbs to coefficient domain.
        std::vector<uint64_t> p_coeff(ctx.num_p * ctx.n);
        ctx.pool->parallel_for(ctx.num_p, [&](size_t k) {
            uint64_t* dst = p_coeff.data() + k * ctx.n;
            std::memcpy(dst, poly_ext.limb(q_cnt + k), ctx.n * sizeof(uint64_t));
            ctx.p_ntts[k].inverse(dst, ctx.isa);
        });

        // 2. Exact signed CRT conversion P -> Q_full (use first q_cnt limbs).
        std::vector<uint64_t> r_q_coeff(ctx.num_q * ctx.n);
        ctx.moddown_bconv.convert_exact_signed(p_coeff.data(), r_q_coeff.data(), ctx.n, ctx.isa, ctx.pool.get());

        // 3. out[j] = (poly_ext[j] - NTT(r_q[j])) * (P^{-1} mod q_j) mod q_j.
        PolyRNS out(ctx.n, q_cnt, true);
        ctx.pool->parallel_for(q_cnt, [&](size_t j) {
            const NTTPlan& plan_j = ctx.q_ntts[j];
            uint64_t* rj = r_q_coeff.data() + j * ctx.n;
            plan_j.forward(rj, ctx.isa);
            uint64_t* dst = out.limb(j);
            sub_mod_vec(dst, poly_ext.limb(j), rj, ctx.n, plan_j.mod, ctx.isa);
            mul_const_shoup_vec(
                dst, dst, ctx.p_inv_mod_q[j], ctx.p_inv_mod_q_shoup[j], ctx.n, plan_j.mod, ctx.isa);
        });
        return out;
    }

    // ========================================================================
    // High-Level Real RNS-CKKS Operations: HMult, Rotate, HoistedRotate, Conj
    // ========================================================================

    // Homomorphic Ciphertext-Ciphertext Multiply + Relinearize + Rescale!
    Ciphertext hmult_and_rescale(const Ciphertext& a, const Ciphertext& b) const {
        const size_t lv = std::min(a.level, b.level);
        const size_t q_cnt = lv + 1;

        PolyRNS d0(ctx.n, q_cnt, true);
        PolyRNS d1(ctx.n, q_cnt, true);
        PolyRNS d2(ctx.n, q_cnt, true);

        ctx.pool->parallel_for(q_cnt, [&](size_t j) {
            const Modulus& mod = ctx.q_mods[j];
            std::vector<uint64_t> t1(ctx.n);
            std::vector<uint64_t> t2(ctx.n);
            mul_mod_vec(d0.limb(j), a.c0.limb(j), b.c0.limb(j), ctx.n, mod, ctx.isa);
            mul_mod_vec(t1.data(), a.c0.limb(j), b.c1.limb(j), ctx.n, mod, ctx.isa);
            mul_mod_vec(t2.data(), a.c1.limb(j), b.c0.limb(j), ctx.n, mod, ctx.isa);
            add_mod_vec(d1.limb(j), t1.data(), t2.data(), ctx.n, mod, ctx.isa);
            mul_mod_vec(d2.limb(j), a.c1.limb(j), b.c1.limb(j), ctx.n, mod, ctx.isa);
        });

        // Relinearize d2 -> (k0, k1).
        const HoistedDigits hd = decompose_and_modup(d2, lv);
        PolyRNS k0_ext, k1_ext;
        keyswitch_ext_from_digits(hd, relin_key, 0, k0_ext, k1_ext);
        PolyRNS k0 = moddown(k0_ext, lv);
        PolyRNS k1 = moddown(k1_ext, lv);

        Ciphertext out;
        out.level = lv;
        out.scale = a.scale * b.scale;
        out.c0 = PolyRNS(ctx.n, q_cnt, true);
        out.c1 = PolyRNS(ctx.n, q_cnt, true);
        ctx.pool->parallel_for(q_cnt, [&](size_t j) {
            add_mod_vec(out.c0.limb(j), d0.limb(j), k0.limb(j), ctx.n, ctx.q_mods[j], ctx.isa);
            add_mod_vec(out.c1.limb(j), d1.limb(j), k1.limb(j), ctx.n, ctx.q_mods[j], ctx.isa);
        });
        ctx.rescale_inplace(out);
        return out;
    }

    // Hoisted Rotation using precomputed HoistedDigits of ct.c1 (skips Decompose+ModUp!).
    Ciphertext rotate_hoisted(const Ciphertext& ct, const HoistedDigits& hd, int step) const {
        const int norm = ((step % static_cast<int>(ctx.slots)) + static_cast<int>(ctx.slots)) %
                         static_cast<int>(ctx.slots);
        if (norm == 0) return ct;
        auto it = rot_keys.find(norm);
        if (it == rot_keys.end()) {
            throw std::runtime_error("Missing Galois rotation key for step " + std::to_string(norm));
        }
        const uint64_t g = ctx.rotation_galois_elt(norm);
        PolyRNS k0_ext, k1_ext;
        keyswitch_ext_from_digits(hd, it->second, g, k0_ext, k1_ext);
        PolyRNS k0 = moddown(k0_ext, hd.level);
        PolyRNS k1 = moddown(k1_ext, hd.level);

        const size_t q_cnt = hd.level + 1;
        Ciphertext out;
        out.level = hd.level;
        out.scale = ct.scale;
        out.c0 = PolyRNS(ctx.n, q_cnt, true);
        out.c1 = std::move(k1);
        ctx.pool->parallel_for(q_cnt, [&](size_t j) {
            std::vector<uint64_t> c0_rot(ctx.n);
            ctx.apply_galois_limb(c0_rot.data(), ct.c0.limb(j), g);
            add_mod_vec(out.c0.limb(j), c0_rot.data(), k0.limb(j), ctx.n, ctx.q_mods[j], ctx.isa);
        });
        return out;
    }

    // Unhoisted Rotation by cyclic left shift `step`.
    Ciphertext rotate(const Ciphertext& ct, int step) const {
        const int norm = ((step % static_cast<int>(ctx.slots)) + static_cast<int>(ctx.slots)) %
                         static_cast<int>(ctx.slots);
        if (norm == 0) return ct;
        const HoistedDigits hd = decompose_and_modup(ct.c1, ct.level);
        return rotate_hoisted(ct, hd, norm);
    }

    // Complex Conjugation Conj(ct) = sigma_{2N-1}(ct).
    Ciphertext conjugate(const Ciphertext& ct) const {
        const HoistedDigits hd = decompose_and_modup(ct.c1, ct.level);
        return conjugate_hoisted(ct, hd);
    }

    Ciphertext conjugate_hoisted(const Ciphertext& ct, const HoistedDigits& hd) const {
        const uint64_t g = ctx.conj_galois_elt();
        PolyRNS k0_ext, k1_ext;
        keyswitch_ext_from_digits(hd, conj_key, g, k0_ext, k1_ext);
        PolyRNS k0 = moddown(k0_ext, hd.level);
        PolyRNS k1 = moddown(k1_ext, hd.level);

        const size_t q_cnt = hd.level + 1;
        Ciphertext out;
        out.level = hd.level;
        out.scale = ct.scale;
        out.c0 = PolyRNS(ctx.n, q_cnt, true);
        out.c1 = std::move(k1);
        ctx.pool->parallel_for(q_cnt, [&](size_t j) {
            std::vector<uint64_t> c0_conj(ctx.n);
            ctx.apply_galois_limb(c0_conj.data(), ct.c0.limb(j), g);
            add_mod_vec(out.c0.limb(j), c0_conj.data(), k0.limb(j), ctx.n, ctx.q_mods[j], ctx.isa);
        });
        return out;
    }

private:
    const BaseConvPlan& get_modup_plan(
        size_t digit_idx,
        size_t level,
        const std::vector<size_t>& src_idx) const {
        const auto key = std::make_pair(digit_idx, level);
        std::lock_guard<std::mutex> lk(modup_cache_mu_);
        auto it = modup_plan_cache.find(key);
        if (it != modup_plan_cache.end()) {
            return it->second;
        }
        const size_t q_cnt = level + 1;
        std::vector<bool> is_src(q_cnt, false);
        std::vector<Modulus> src_mods;
        src_mods.reserve(src_idx.size());
        for (size_t lj : src_idx) {
            is_src[lj] = true;
            src_mods.push_back(ctx.q_mods[lj]);
        }
        std::vector<Modulus> dst_mods;
        dst_mods.reserve((q_cnt - src_idx.size()) + ctx.num_p);
        for (size_t j = 0; j < q_cnt; ++j) {
            if (!is_src[j]) dst_mods.push_back(ctx.q_mods[j]);
        }
        for (size_t k = 0; k < ctx.num_p; ++k) {
            dst_mods.push_back(ctx.p_mods[k]);
        }
        auto [ins_it, _] = modup_plan_cache.emplace(key, BaseConvPlan(src_mods, dst_mods));
        return ins_it->second;
    }
};

}  // namespace slotgraph_ckks
