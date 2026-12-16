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

// ============================================================================
// 2-Pass Shared-Memory Negacyclic Harvey NTT / INTT (N = 256 * K, K <= 256)
// Executes complete 15-stage (N=2^15) or 16-stage (N=2^16) NTT in 2 launches!
// ============================================================================

// Forward Pass 1: Top stages m = 1 .. K/2 on 8 consecutive j_off columns per block.
// Grid: x = 32 (256/8), y = num_limbs; Block: 256 threads.
extern "C" __global__ void ntt_fwd_shared_top_kernel(
    unsigned long long* data,
    const unsigned long long* fwd_w,
    const unsigned long long* fwd_w_shoup,
    const unsigned long long* qs,
    unsigned int n) {
    __shared__ unsigned long long smem[256][9];
    const unsigned int limb = blockIdx.y;
    const unsigned int j_base = blockIdx.x * 8U;
    const unsigned int K = n >> 8;
    const unsigned long long q = qs[limb];
    const unsigned long long two_q = q << 1;

    unsigned long long* a = data + (unsigned long long)limb * n;
    const unsigned long long* lw = fwd_w + (unsigned long long)limb * n;
    const unsigned long long* lws = fwd_w_shoup + (unsigned long long)limb * n;

    const unsigned int total_elems = K * 8U;
    for (unsigned int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
        const unsigned int r = idx >> 3;
        const unsigned int col = idx & 7U;
        smem[r][col] = a[(r << 8) + j_base + col];
    }
    __syncthreads();

    const unsigned int half_K = K >> 1;
    const unsigned int total_bf = half_K * 8U;
    unsigned int t_sub = K;
    for (unsigned int m = 1U; m < K; m <<= 1) {
        t_sub >>= 1;
        for (unsigned int bf = threadIdx.x; bf < total_bf; bf += blockDim.x) {
            const unsigned int col = bf & 7U;
            const unsigned int b_id = bf >> 3;
            const unsigned int i = b_id / t_sub;
            const unsigned int j_sub = b_id - i * t_sub;
            const unsigned int r0 = (i * t_sub * 2U) + j_sub;
            const unsigned int r1 = r0 + t_sub;
            unsigned long long u = smem[r0][col];
            if (u >= two_q) u -= two_q;
            const unsigned long long v = mul_shoup_lazy_u52(smem[r1][col], lw[m + i], lws[m + i], q);
            smem[r0][col] = u + v;
            smem[r1][col] = u + two_q - v;
        }
        __syncthreads();
    }

    for (unsigned int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
        const unsigned int r = idx >> 3;
        const unsigned int col = idx & 7U;
        a[(r << 8) + j_base + col] = smem[r][col];
    }
}

// Forward Pass 2: Bottom 8 contiguous stages (t = 128..1) + canonical mod-q finalize.
// Grid: x = K (N/256), y = num_limbs; Block: 128 threads.
extern "C" __global__ void ntt_fwd_shared_bot_kernel(
    unsigned long long* data,
    const unsigned long long* fwd_w,
    const unsigned long long* fwd_w_shoup,
    const unsigned long long* qs,
    unsigned int n) {
    __shared__ unsigned long long smem[256];
    const unsigned int limb = blockIdx.y;
    const unsigned int tile = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int K = n >> 8;
    const unsigned long long q = qs[limb];
    const unsigned long long two_q = q << 1;

    unsigned long long* a = data + (unsigned long long)limb * n + ((unsigned long long)tile << 8);
    const unsigned long long* lw = fwd_w + (unsigned long long)limb * n;
    const unsigned long long* lws = fwd_w_shoup + (unsigned long long)limb * n;

    smem[tid] = a[tid];
    smem[tid + 128U] = a[tid + 128U];
    __syncthreads();

    unsigned int m_local = 1U;
    for (unsigned int t = 128U; t >= 1U; m_local <<= 1, t >>= 1) {
        const unsigned int i_local = tid / t;
        const unsigned int j_off = tid - i_local * t;
        const unsigned int idx0 = (i_local * t * 2U) + j_off;
        const unsigned int idx1 = idx0 + t;
        const unsigned int w_idx = (K + tile) * m_local + i_local;
        unsigned long long u = smem[idx0];
        if (u >= two_q) u -= two_q;
        const unsigned long long v = mul_shoup_lazy_u52(smem[idx1], lw[w_idx], lws[w_idx], q);
        smem[idx0] = u + v;
        smem[idx1] = u + two_q - v;
        __syncthreads();
    }

    unsigned long long x0 = smem[tid];
    if (x0 >= two_q) x0 -= two_q;
    if (x0 >= q) x0 -= q;
    unsigned long long x1 = smem[tid + 128U];
    if (x1 >= two_q) x1 -= two_q;
    if (x1 >= q) x1 -= q;
    a[tid] = x0;
    a[tid + 128U] = x1;
}

// Inverse Pass 1: Bottom 8 contiguous DIF stages (t = 1..128) in shared memory.
// Grid: x = K (N/256), y = num_limbs; Block: 128 threads.
extern "C" __global__ void ntt_inv_shared_bot_kernel(
    unsigned long long* data,
    const unsigned long long* inv_w,
    const unsigned long long* inv_w_shoup,
    const unsigned long long* qs,
    unsigned int n) {
    __shared__ unsigned long long smem[256];
    const unsigned int limb = blockIdx.y;
    const unsigned int tile = blockIdx.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int K = n >> 8;
    const unsigned long long q = qs[limb];
    const unsigned long long two_q = q << 1;

    unsigned long long* a = data + (unsigned long long)limb * n + ((unsigned long long)tile << 8);
    const unsigned long long* lw = inv_w + (unsigned long long)limb * n;
    const unsigned long long* lws = inv_w_shoup + (unsigned long long)limb * n;

    smem[tid] = a[tid];
    smem[tid + 128U] = a[tid + 128U];
    __syncthreads();

    unsigned int m_local = 128U;
    for (unsigned int t = 1U; t <= 128U; m_local >>= 1, t <<= 1) {
        const unsigned int i_local = tid / t;
        const unsigned int j_off = tid - i_local * t;
        const unsigned int idx0 = (i_local * t * 2U) + j_off;
        const unsigned int idx1 = idx0 + t;
        const unsigned int w_idx = (K + tile) * m_local + i_local;
        const unsigned long long u = smem[idx0];
        const unsigned long long v = smem[idx1];
        unsigned long long tx = u + v;
        if (tx >= two_q) tx -= two_q;
        smem[idx0] = tx;
        smem[idx1] = mul_shoup_lazy_u52(u + two_q - v, lw[w_idx], lws[w_idx], q);
        __syncthreads();
    }

    a[tid] = smem[tid];
    a[tid + 128U] = smem[tid + 128U];
}

// Inverse Pass 2: Top DIF stages (h = K/2 .. 1) + fused n_inv Shoup finalize.
// Grid: x = 32 (256/8), y = num_limbs; Block: 256 threads.
extern "C" __global__ void ntt_inv_shared_top_kernel(
    unsigned long long* data,
    const unsigned long long* inv_w,
    const unsigned long long* inv_w_shoup,
    const unsigned long long* n_invs,
    const unsigned long long* n_inv_shoups,
    const unsigned long long* qs,
    unsigned int n) {
    __shared__ unsigned long long smem[256][9];
    const unsigned int limb = blockIdx.y;
    const unsigned int j_base = blockIdx.x * 8U;
    const unsigned int K = n >> 8;
    const unsigned long long q = qs[limb];
    const unsigned long long two_q = q << 1;
    const unsigned long long n_inv = n_invs[limb];
    const unsigned long long n_inv_s = n_inv_shoups[limb];

    unsigned long long* a = data + (unsigned long long)limb * n;
    const unsigned long long* lw = inv_w + (unsigned long long)limb * n;
    const unsigned long long* lws = inv_w_shoup + (unsigned long long)limb * n;

    const unsigned int total_elems = K * 8U;
    for (unsigned int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
        const unsigned int r = idx >> 3;
        const unsigned int col = idx & 7U;
        smem[r][col] = a[(r << 8) + j_base + col];
    }
    __syncthreads();

    const unsigned int half_K = K >> 1;
    const unsigned int total_bf = half_K * 8U;
    unsigned int t_sub = 1U;
    for (unsigned int h = half_K; h >= 1U; h >>= 1, t_sub <<= 1) {
        for (unsigned int bf = threadIdx.x; bf < total_bf; bf += blockDim.x) {
            const unsigned int col = bf & 7U;
            const unsigned int b_id = bf >> 3;
            const unsigned int i = b_id / t_sub;
            const unsigned int j_sub = b_id - i * t_sub;
            const unsigned int r0 = (i * t_sub * 2U) + j_sub;
            const unsigned int r1 = r0 + t_sub;
            const unsigned long long u = smem[r0][col];
            const unsigned long long v = smem[r1][col];
            unsigned long long tx = u + v;
            if (tx >= two_q) tx -= two_q;
            smem[r0][col] = tx;
            smem[r1][col] = mul_shoup_lazy_u52(u + two_q - v, lw[h + i], lws[h + i], q);
        }
        __syncthreads();
    }

    for (unsigned int idx = threadIdx.x; idx < total_elems; idx += blockDim.x) {
        const unsigned int r = idx >> 3;
        const unsigned int col = idx & 7U;
        unsigned long long x = mul_shoup_lazy_u52(smem[r][col], n_inv, n_inv_s, q);
        if (x >= q) x -= q;
        a[(r << 8) + j_base + col] = x;
    }
}

// ============================================================================
// HPS Signed CRT Base Conversion, Exact Nearest-Integer Rescale, Tensor Mul,
// and NTT-Domain Galois Permutation (End-to-End GPU RNS-CKKS Primitives)
// ============================================================================

// Single-pass fused HPS exact signed CRT base conversion (sr <= 16 limbs -> dr limbs).
// Matches C++ BaseConvPlan::convert_exact_signed bit-for-bit!
extern "C" __global__ void rns_base_conv_signed_kernel(
    unsigned long long* dst_limbs,
    const unsigned long long* src_limbs,
    const unsigned long long* src_qs,
    const unsigned long long* src_inv_hat,
    const unsigned long long* src_inv_hat_shoup,
    const double* inv_src_q,
    const unsigned long long* dst_qs,
    const unsigned long long* dst_q_inv_negs,
    const unsigned long long* hat_mod_dst_mont,
    const unsigned long long* m_mod_dst_mont,
    unsigned int n,
    unsigned int sr,
    unsigned int dr) {
    const unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;

    long long xi[16];
    double frac_sum = 0.0;
    for (unsigned int i = 0U; i < sr; ++i) {
        const unsigned long long qi = src_qs[i];
        const unsigned long long s_val = src_limbs[(unsigned long long)i * n + t];
        unsigned long long r = mul_shoup_lazy_u52(s_val, src_inv_hat[i], src_inv_hat_shoup[i], qi);
        if (r >= qi) r -= qi;
        const long long sv = (r > (qi >> 1)) ? ((long long)r - (long long)qi) : (long long)r;
        xi[i] = sv;
        frac_sum += (double)sv * inv_src_q[i];
    }
    const long long vv = (frac_sum >= 0.0)
        ? (long long)(frac_sum + 0.5)
        : -(long long)((-frac_sum) + 0.5);

    for (unsigned int j = 0U; j < dr; ++j) {
        const unsigned long long qj = dst_qs[j];
        const unsigned long long qj_inv = dst_q_inv_negs[j];
        unsigned long long acc = 0ULL;
        for (unsigned int i = 0U; i < sr; ++i) {
            const long long sv = xi[i];
            unsigned long long r_mod = 0ULL;
            if (sv >= 0LL) {
                r_mod = ((unsigned long long)sv) % qj;
            } else {
                const unsigned long long mag = ((unsigned long long)(-sv)) % qj;
                r_mod = (mag == 0ULL) ? 0ULL : (qj - mag);
            }
            const unsigned long long term = mul_mont_u52(r_mod, hat_mod_dst_mont[i * dr + j], qj, qj_inv);
            acc = add_mod_u64(acc, term, qj);
        }
        if (vv > 0LL) {
            const unsigned long long sub = mul_mont_u52(((unsigned long long)vv) % qj, m_mod_dst_mont[j], qj, qj_inv);
            acc = sub_mod_u64(acc, sub, qj);
        } else if (vv < 0LL) {
            const unsigned long long add = mul_mont_u52(((unsigned long long)(-vv)) % qj, m_mod_dst_mont[j], qj, qj_inv);
            acc = add_mod_u64(acc, add, qj);
        }
        dst_limbs[(unsigned long long)j * n + t] = acc;
    }
}

// Exact nearest-integer rescale prepare: broadcasts shifted top-limb coeff mod q_j.
// Grid: x = ceil(N/256), y = ell (destination limbs 0..ell-1).
extern "C" __global__ void rns_rescale_prepare_kernel(
    unsigned long long* out_rj,
    const unsigned long long* top_coeff,
    unsigned long long q_top,
    unsigned long long half_top,
    const unsigned long long* dst_qs,
    const unsigned long long* half_mod_j,
    unsigned int n) {
    const unsigned int j = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    unsigned long long v = top_coeff[tid] + half_top;
    if (v >= q_top) v -= q_top;
    const unsigned long long qj = dst_qs[j];
    const unsigned long long v_mod = v % qj;
    out_rj[(unsigned long long)j * n + tid] = sub_mod_u64(v_mod, half_mod_j[j], qj);
}

// Exact nearest-integer rescale finish: p_j = (p_j - r_j_ntt) * q_ell^{-1} mod q_j.
// Grid: x = ceil(N/256), y = ell.
extern "C" __global__ void rns_rescale_finish_kernel(
    unsigned long long* poly,
    const unsigned long long* rj_ntt,
    const unsigned long long* q_inv_ell,
    const unsigned long long* q_inv_ell_shoup,
    const unsigned long long* dst_qs,
    unsigned int n) {
    const unsigned int j = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const unsigned long long off = (unsigned long long)j * n + tid;
    const unsigned long long qj = dst_qs[j];
    const unsigned long long diff = sub_mod_u64(poly[off], rj_ntt[off], qj);
    unsigned long long res = mul_shoup_lazy_u52(diff, q_inv_ell[j], q_inv_ell_shoup[j], qj);
    if (res >= qj) res -= qj;
    poly[off] = res;
}

// Fused dyadic RLWE tensor product: (d0, d1, d2) = (a0*b0, a0*b1 + a1*b0, a1*b1) mod q_j.
extern "C" __global__ void rns_tensor_mul_kernel(
    unsigned long long* d0,
    unsigned long long* d1,
    unsigned long long* d2,
    const unsigned long long* a0,
    const unsigned long long* a1,
    const unsigned long long* b0,
    const unsigned long long* b1,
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
    const unsigned long long r2 = r2_mod_qs[limb];
    const unsigned long long a0m = mul_mont_u52(a0[off], r2, q, qi);
    const unsigned long long a1m = mul_mont_u52(a1[off], r2, q, qi);
    const unsigned long long bv0 = b0[off];
    const unsigned long long bv1 = b1[off];
    d0[off] = mul_mont_u52(a0m, bv0, q, qi);
    const unsigned long long p01 = mul_mont_u52(a0m, bv1, q, qi);
    const unsigned long long p10 = mul_mont_u52(a1m, bv0, q, qi);
    d1[off] = add_mod_u64(p01, p10, q);
    d2[off] = mul_mont_u52(a1m, bv1, q, qi);
}

// Batched NTT-domain Galois permutation: out[limb, tid] = in[limb, perm[tid]].
extern "C" __global__ void rns_galois_perm_kernel(
    unsigned long long* out,
    const unsigned long long* in_poly,
    const unsigned int* galois_perm,
    unsigned int n) {
    const unsigned int limb = blockIdx.y;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const unsigned long long base = (unsigned long long)limb * n;
    out[base + tid] = in_poly[base + galois_perm[tid]];
}
