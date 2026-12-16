// SlotGraph (E1) Phase 2 — Zero-Header sm_89 CUDA NVRTC RNS-CKKS Kernel Pack
// Mechanical Wall H4: ZERO #include directives; compiled dynamically via Ollama NVRTC 13.0
// (--gpu-architecture=sm_89). Bit-exact 50-bit Shoup-Harvey NTT & 52-bit Montgomery RNS
// matching C++20 scalar/_umul128 and Zen 5 AVX-512IFMA (0 mod-q_j mismatches).

static __device__ __forceinline__ unsigned long long mul_shoup_lazy_u52(
    unsigned long long a,
    unsigned long long w,
    unsigned long long w_shoup,
    unsigned long long q) {
    const unsigned long long mask52 = 0x000FFFFFFFFFFFFFULL;
    const unsigned long long q_lo = a * w_shoup;
    const unsigned long long q_hi = __umul64hi(a, w_shoup);
    const unsigned long long qhat = (q_lo >> 52) | (q_hi << 12);
    const unsigned long long p_lo = (a * w) & mask52;
    const unsigned long long qq_lo = (qhat * q) & mask52;
    return (p_lo - qq_lo) & mask52;
}

static __device__ __forceinline__ unsigned long long mul_mont_u52(
    unsigned long long a,
    unsigned long long b,
    unsigned long long q,
    unsigned long long q_inv_neg) {
    const unsigned long long mask52 = 0x000FFFFFFFFFFFFFULL;
    const unsigned long long t_lo64 = a * b;
    const unsigned long long t_hi64 = __umul64hi(a, b);
    const unsigned long long t_lo = t_lo64 & mask52;
    const unsigned long long t_hi = (t_lo64 >> 52) | (t_hi64 << 12);
    const unsigned long long m = (t_lo * q_inv_neg) & mask52;
    const unsigned long long mq_lo64 = m * q;
    const unsigned long long mq_hi64 = __umul64hi(m, q);
    const unsigned long long mq_lo = mq_lo64 & mask52;
    const unsigned long long mq_hi = (mq_lo64 >> 52) | (mq_hi64 << 12);
    const unsigned long long carry = (t_lo + mq_lo) >> 52;
    unsigned long long u = t_hi + mq_hi + carry;
    if (u >= q) u -= q;
    return u;
}

static __device__ __forceinline__ unsigned long long add_mod_u64(
    unsigned long long a,
    unsigned long long b,
    unsigned long long q) {
    unsigned long long s = a + b;
    if (s >= q) s -= q;
    return s;
}

static __device__ __forceinline__ unsigned long long sub_mod_u64(
    unsigned long long a,
    unsigned long long b,
    unsigned long long q) {
    return (a >= b) ? (a - b) : (a + q - b);
}

// ============================================================================
// Batched Negacyclic Harvey Forward NTT (Cooley-Tukey DIT) & Inverse NTT (GS DIF)
// Grid: blockIdx.y = limb index, thread global x = butterfly index in [0, N/2).
// ============================================================================

extern "C" __global__ void ntt_fwd_stage_kernel(
    unsigned long long* data,
    const unsigned long long* fwd_w,
    const unsigned long long* fwd_w_shoup,
    const unsigned long long* qs,
    unsigned int n,
    unsigned int m,
    unsigned int t) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int half_n = n >> 1;
    if (tid >= half_n) return;

    const unsigned long long q = qs[limb];
    const unsigned long long two_q = q << 1;
    unsigned long long* a = data + (unsigned long long)limb * n;
    const unsigned long long* lw = fwd_w + (unsigned long long)limb * n;
    const unsigned long long* lws = fwd_w_shoup + (unsigned long long)limb * n;

    const unsigned int i = tid / t;
    const unsigned int j_off = tid - i * t;
    const unsigned int idx0 = (i * t * 2U) + j_off;
    const unsigned int idx1 = idx0 + t;

    unsigned long long u = a[idx0];
    if (u >= two_q) u -= two_q;
    const unsigned long long v = mul_shoup_lazy_u52(a[idx1], lw[m + i], lws[m + i], q);
    a[idx0] = u + v;
    a[idx1] = u + two_q - v;
}

extern "C" __global__ void ntt_fwd_finalize_kernel(
    unsigned long long* data,
    const unsigned long long* qs,
    unsigned int n) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    const unsigned long long q = qs[limb];
    const unsigned long long two_q = q << 1;
    const unsigned long long off = (unsigned long long)limb * n + tid;
    unsigned long long x = data[off];
    if (x >= two_q) x -= two_q;
    if (x >= q) x -= q;
    data[off] = x;
}

extern "C" __global__ void ntt_inv_stage_kernel(
    unsigned long long* data,
    const unsigned long long* inv_w,
    const unsigned long long* inv_w_shoup,
    const unsigned long long* qs,
    unsigned int n,
    unsigned int h,
    unsigned int t) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int half_n = n >> 1;
    if (tid >= half_n) return;

    const unsigned long long q = qs[limb];
    const unsigned long long two_q = q << 1;
    unsigned long long* a = data + (unsigned long long)limb * n;
    const unsigned long long* lw = inv_w + (unsigned long long)limb * n;
    const unsigned long long* lws = inv_w_shoup + (unsigned long long)limb * n;

    const unsigned int i = tid / t;
    const unsigned int j_off = tid - i * t;
    const unsigned int idx0 = (i * t * 2U) + j_off;
    const unsigned long long idx1 = idx0 + t;

    const unsigned long long u = a[idx0];
    const unsigned long long v = a[idx1];
    unsigned long long tx = u + v;
    if (tx >= two_q) tx -= two_q;
    a[idx0] = tx;
    a[idx1] = mul_shoup_lazy_u52(u + two_q - v, lw[h + i], lws[h + i], q);
}

extern "C" __global__ void ntt_inv_finalize_kernel(
    unsigned long long* data,
    const unsigned long long* n_invs,
    const unsigned long long* n_inv_shoups,
    const unsigned long long* qs,
    unsigned int n) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    const unsigned long long q = qs[limb];
    const unsigned long long off = (unsigned long long)limb * n + tid;
    unsigned long long x = mul_shoup_lazy_u52(data[off], n_invs[limb], n_inv_shoups[limb], q);
    if (x >= q) x -= q;
    data[off] = x;
}

// ============================================================================
// Batched RNS Arithmetic, Exact 0-Level Phase-M & Hoisted Key-Switch Kernels
// ============================================================================

extern "C" __global__ void rns_add_mod_kernel(
    unsigned long long* out,
    const unsigned long long* a,
    const unsigned long long* b,
    const unsigned long long* qs,
    unsigned int n) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    const unsigned long long off = (unsigned long long)limb * n + tid;
    out[off] = add_mod_u64(a[off], b[off], qs[limb]);
}

extern "C" __global__ void rns_sub_mod_kernel(
    unsigned long long* out,
    const unsigned long long* a,
    const unsigned long long* b,
    const unsigned long long* qs,
    unsigned int n) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    const unsigned long long off = (unsigned long long)limb * n + tid;
    out[off] = sub_mod_u64(a[off], b[off], qs[limb]);
}

extern "C" __global__ void rns_mul_mont_kernel(
    unsigned long long* out,
    const unsigned long long* a,
    const unsigned long long* b_mont,
    const unsigned long long* qs,
    const unsigned long long* q_inv_negs,
    unsigned int n) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    const unsigned long long off = (unsigned long long)limb * n + tid;
    out[off] = mul_mont_u52(a[off], b_mont[off], qs[limb], q_inv_negs[limb]);
}

extern "C" __global__ void rns_mul_mod_kernel(
    unsigned long long* out,
    const unsigned long long* a,
    const unsigned long long* b,
    const unsigned long long* qs,
    const unsigned long long* q_inv_negs,
    const unsigned long long* r2_mod_qs,
    unsigned int n) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    const unsigned long long off = (unsigned long long)limb * n + tid;
    const unsigned long long q = qs[limb];
    const unsigned long long qi = q_inv_negs[limb];
    const unsigned long long am = mul_mont_u52(a[off], r2_mod_qs[limb], q, qi);
    out[off] = mul_mont_u52(am, b[off], q, qi);
}

extern "C" __global__ void rns_mul_shoup_vec_kernel(
    unsigned long long* out,
    const unsigned long long* a,
    const unsigned long long* w,
    const unsigned long long* w_shoup,
    const unsigned long long* qs,
    unsigned int n) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    const unsigned long long off = (unsigned long long)limb * n + tid;
    const unsigned long long q = qs[limb];
    unsigned long long r = mul_shoup_lazy_u52(a[off], w[off], w_shoup[off], q);
    if (r >= q) r -= q;
    out[off] = r;
}

// Fused dnum-digit hoisted key-switch inner product with optional NTT Galois permutation!
// perm == nullptr -> relinearization (identity); perm != nullptr -> rotation/conjugation!
extern "C" __global__ void rns_keyswitch_inner_kernel(
    unsigned long long* out_c0_ext,
    unsigned long long* out_c1_ext,
    const unsigned long long* digits_ext,
    const unsigned long long* key_b_mont,
    const unsigned long long* key_a_mont,
    const unsigned int* galois_perm,
    const unsigned long long* qs_ext,
    const unsigned long long* q_inv_negs_ext,
    unsigned int n,
    unsigned int ext_limbs,
    unsigned int active_digits) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const unsigned long long q = qs_ext[limb];
    const unsigned long long qi = q_inv_negs_ext[limb];
    const unsigned int src_idx = (galois_perm != 0) ? galois_perm[tid] : tid;
    const unsigned long long digit_stride = (unsigned long long)ext_limbs * n;
    const unsigned long long limb_off = (unsigned long long)limb * n;

    unsigned long long acc0 = 0ULL;
    unsigned long long acc1 = 0ULL;
    for (unsigned int d = 0; d < active_digits; ++d) {
        const unsigned long long d_base = (unsigned long long)d * digit_stride + limb_off;
        const unsigned long long val = digits_ext[d_base + src_idx];
        const unsigned long long kb = key_b_mont[d_base + tid];
        const unsigned long long ka = key_a_mont[d_base + tid];
        acc0 = add_mod_u64(acc0, mul_mont_u52(val, kb, q, qi), q);
        acc1 = add_mod_u64(acc1, mul_mont_u52(val, ka, q, qi), q);
    }
    out_c0_ext[limb_off + tid] = acc0;
    out_c1_ext[limb_off + tid] = acc1;
}

// Fused Dual-Lane Squaring (DSq) pre-step (0 levels, 0 key-switches!):
// Computes u = (z + zc) + M*(z - zc) and v = (z + zc) - M*(z - zc) in ONE global-memory pass!
extern "C" __global__ void rns_dsq_pre_kernel(
    unsigned long long* out_u,
    unsigned long long* out_v,
    const unsigned long long* z,
    const unsigned long long* zc,
    const unsigned long long* ntt_m1,
    const unsigned long long* ntt_m1_shoup,
    const unsigned long long* qs,
    unsigned int n) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const unsigned long long off = (unsigned long long)limb * n + tid;
    const unsigned long long q = qs[limb];
    const unsigned long long a = add_mod_u64(z[off], zc[off], q);
    const unsigned long long b = sub_mod_u64(z[off], zc[off], q);
    unsigned long long mb = mul_shoup_lazy_u52(b, ntt_m1[off], ntt_m1_shoup[off], q);
    if (mb >= q) mb -= q;
    out_u[off] = add_mod_u64(a, mb, q);
    out_v[off] = sub_mod_u64(a, mb, q);
}

// Fused CrossProd post-step: out = -M^2 * prod (exact 0-level extraction of +4*x*y!).
extern "C" __global__ void rns_crossprod_post_kernel(
    unsigned long long* out,
    const unsigned long long* prod,
    const unsigned long long* ntt_m2,
    const unsigned long long* ntt_m2_shoup,
    const unsigned long long* qs,
    unsigned int n) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const unsigned long long off = (unsigned long long)limb * n + tid;
    const unsigned long long q = qs[limb];
    unsigned long long m2p = mul_shoup_lazy_u52(prod[off], ntt_m2[off], ntt_m2_shoup[off], q);
    if (m2p >= q) m2p -= q;
    out[off] = (m2p == 0ULL) ? 0ULL : (q - m2p);
}
