# SlotGraph v1.0.0 — Full Verification & Benchmark Tables (`0 B` GPU)

All tables below are pinned directly to [`phase0_report.json`](../benchmarks/out/phase0_report.json), [`phase1_report.json`](../benchmarks/out/phase1_report.json), and [`phase2_nvrtc_prep.json`](../benchmarks/out/phase2_nvrtc_prep.json) on AMD Ryzen 7 9800X3D (`8T AVX-512IFMA`, strictly `0 B` GPU, `CUDA_VISIBLE_DEVICES="-1"`).

---

## 1. Pillar I: Lean 4.37.0 Proof Tower & Decremental `DRed-CC v2` Ablations

- **Lean 4.37.0 Positive Tower (`4` pure-`Init` modules):** `51` public theorems (`67` total; `35` `#print axioms` checks strictly $`\subseteq \{\text{propext}, \text{Quot.sound}\}`$, `0` Mathlib, `0` Std, `0 sorryAx`, `0 native_decide`, `0 grind`, `0 Classical.choice`).
  - [`CyclotomicPhase.lean`](../lean/CyclotomicPhase.lean): `19` public / `33` total (`Rot_k(M*P) = (-1)^k M*Rot_k(P)`, `Conj(M*P) = -M^3*Conj(P)`, `DSq`, `CrossProd` Form A/B, `c*(1-i)` dual-constant conjugate propagation).
  - [`BSGSFusion.lean`](../lean/BSGSFusion.lean): `19` public / `20` total (type-safe `REAL_ONLY` complex-plaintext fusion, non-symmetric 2D BSGS & 3D Triple-Hoisted BSGS).
  - [`ExtractorSoundness.lean`](../lean/ExtractorSoundness.lean): `9` public / `10` total (rewrite preservation, level monotonicity, scale alignment, DAG acyclicity).
  - [`CertVerify.lean`](../lean/CertVerify.lean): `4` public / `4` total (emitted per-circuit `go-egraph` Lean proof certificates).
- **Adversarial Negative Controls (`lean/neg/*.lean`):** `7/7` failing elaboration proofs verified at `rc = 1`: dropped odd-rotation phase flip, wrong conjugate phase sign, naive `c*(1+i)` conjugate bug, naive complex-square lane coupling, illegal complex fusion on `COMPLEX_DUAL` inputs, non-symmetric BSGS transpose wrap bug, and level-underflow schedule.

### Exact `DRed-CC v2` Decremental Ablations (`SwiGLU n=64`, `HiGHS == CP-SAT` `0.0` Gap)

| Retracted Rule Group | `Retract` (us) | Rebuild (us) | Full Obj. | Ablated Obj. | Delta Cost | Galois Keys (Full -> Abl.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `-ComplexFusion` | `98.9` | `125.1` | `21.45` | `28.50` | **`+7.05`** | `9 -> 14` |
| `-THBSGS3D` (key-aware) | `31.0` | `171.1` | `25.46` | `31.56` | **`+6.10`** | `9 -> 14` |
| `-CrossProd` (Form B) | `30.9` | `165.2` | `21.45` | `22.45` | **`+1.00`** | `9 -> 9` |
| `-ConjHoist` | `25.9` | `175.6` | `21.45` | `22.45` | **`+1.00`** | `9 -> 9` |
| `-ILP(greedy)` | — | — | `21.45` | `22.45` | **`+1.00`** | — |

---

## 2. Pillar II: Measured 9800X3D Real RNS-CKKS Primitive Latencies (`0 B` GPU)

Bit-exact `SCALAR` vs `AVX-512IFMA` parity: **`0` mismatches across `10,000` randomized 40–50-bit limbs** (`0.69 s`). Median primitive latencies across `7` repeats under shared workstation CPU load:

| Primitive Operation | `N=2^15` Scalar 1T | `N=2^15` AVX-512 1T | `N=2^15` AVX-512 8T | `N=2^16` AVX-512 8T |
| :--- | :---: | :---: | :---: | :---: |
| Single-Limb Fwd / Inv NTT (us) | `382.9 / 392.8` | `302.2 / 224.1` (`1.75x`) | `287.6 / 222.7` | `559.4 / 463.0` |
| Unhoisted `Rot` (ms) | `248.70` | `206.42` | **`77.56`** (`1.00x`) | **`287.82`** (`1.00x`) |
| Hoisted Baby `Rot` (ms) | `113.84` | `80.69` | **`29.29`** (`0.38x`) | **`127.22`** (`0.44x`) |
| `Decompose + ModUp` (ms) | `115.44` | `101.69` | **`23.42`** (`0.30x`) | **`154.51`** (`0.54x`) |
| `ModDown` (ms) | `46.21` | `33.83` | **`8.10`** (`0.10x`) | **`59.83`** (`0.21x`) |
| Complex `Conj` (ms) | `291.51` | `186.96` | **`65.53`** (`0.85x`) | **`319.80`** (`1.11x`) |
| `HMult + Relin + Rescale` (ms) | `253.54` | `195.28` | **`74.28`** (`0.96x`) | **`344.39`** (`1.20x`) |
| `PMult` / `PhaseM` (ms) | `4.68 / 4.52` | `2.02 / 1.43` | **`2.52 / 1.15`** | **`4.63 / 7.58`** |

---

## 3. Pillar III: Real Secret-Key RLWE Interleaved `A/B/B/A` Benchmarks (`N=2^15, L=12, 8T`)

Parameters: `log2(QP) = 755` (`128`-bit HE Standard), ternary secret key, discrete Gaussian noise ($`\sigma = 3.2`$), `n_boot = 5,000` paired cluster bootstrap 95% CIs, real `Qwen2.5-0.5B` layer-0 safetensors weights (`gate_asymmetry = 0.1376`):

| Workload (`n=64` unless noted) | Candidate vs. Baseline | Median Speedup | 95% CI | `p`-val | Real RLWE `L_inf` vs `f64` | Precision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`BERT-base` Q/K Tile** | Complex-Fused vs Separate Real | **`1.902x`** | `[1.873, 2.020]` | `0.0002` | `1.35e-08` | `26.1 bits` |
| **`AESPA ResNet-20` (`B=2`)** | Dual-Lane `DSq` vs `2x` Real | **`1.844x`** | `[1.853, 1.933]` | `0.0002` | `6.44e-09` / `8.24e-09` | `26.9–27.2 bits` |
| **`Qwen2.5-0.5B` SwiGLU (`1` tok)** | Fused 2D vs Shared-Baby (`B2`) | **`1.356x`** | `[1.338, 1.576]` | `0.0002` | `8.36e-10` | `30.2 bits` |
| **`Qwen2.5-0.5B` SwiGLU (`1` tok)** | Fused 2D vs Unhoisted (`B1`) | **`1.990x`** | (`1,158.6 vs 2,305.3 ms`) | — | `8.36e-10` | `30.2 bits` |
| **`Qwen2.5-0.5B` SwiGLU (`1` tok, `3D`)** | Fused `TH-BSGS3D` (`9` vs `14` keys) | `1.791x` vs `B1` | `-35.7%` key RAM | — | `7.29e-10` | `30.4 bits` |
| **`Qwen2.5-0.5B` SwiGLU (`B=2`)** | Dual-Stream / tok vs Shared-Baby (`B2`) | **`1.533x`** | `[1.539, 1.848]` | `0.0002` | `7.59e-09` / `8.27e-09` | `26.9–27.0 bits` |
| **`Qwen2.5-0.5B` SwiGLU (`B=2`)** | Dual-Stream / tok vs Unhoisted (`B1`) | **`2.044x`** | (`1,128.1 vs 2,305.3 ms/tok`) | — | `7.59e-09` / `8.27e-09` | `26.9–27.0 bits` |
| **`4-Stage EvalMod` (`B=2`)** | Dual-Lane `DSq` vs `2x` Real | **`1.010x`** | `[0.990, 1.049]` | `0.177` | `1.01e-06` / `1.35e-06` | `19.5–19.9 bits` |
| **Narrow `n=4` Neg-Control** | Forced Complex vs Shared-Baby (`B2`) | `0.987x` | `[0.978, 1.042]` | `0.295` | `1.77e-10` | **Neutral (`32.4 bits`)** |

---

## 4. Closed-Loop Silicon Calibration, Honest Regime Boundaries (`H5`) & Phase-2 `sm_89` Scope

- **Full-Layer `BERT-base` (`d=768`, calibrated at `N=2^16, L=24, log2(QP)=1553`):** All `7` ILP-selected ops remain identical between analytic and silicon-calibrated weights (`HiGHS == CP-SAT`, `0.0` gap): **`1.668x`** vs `Rotom`, **`1.447x`** vs `THOR` (`512.7 s` vs `742.0 s`), **`1.385x`** vs `DuetFHE`, and **`1.110x`** over `MOAI` in the same column-packed regime.
- **Compiler-Driven `PlanExecutor` Silicon Discovery:** Under measured `N=2^15 8T` weights (`hoisted_baby_rot / rot = 0.378`, `decompose / rot = 0.302`), both `HiGHS` and `CP-SAT` switch from `BSGS2DComplex` (`14` keys) to `THBSGS3DComplex` (`9` keys, `-35.7%` key RAM) without a key-RAM cap, decrypting `CrossProd` on real `Qwen2.5-0.5B` weights to **`8.22e-09` (`26.86` bits)**.
- **Honest Regime Boundaries (`H5`):**
  1. **Unshared-`Conj` `4-Stage EvalMod`:** Halves `HMult`s (`8 -> 4`) and live ciphertexts (`2 -> 1`) while trading `4` `HMult`s for `4` `Conj`s, giving neutral wall-clock **`1.010x`** (`p = 0.177`) when `Conj ≈ 0.85–1.11x Rot` and `HMult ≈ 0.96–1.20x Rot`.
  2. **Dual-Stream `SwiGLU` (`B=2`):** Real `Conj/Rot` silicon overhead yields **`1.533x`** per token vs `Shared-Baby B2` (`p = 0.0002`; **`2.044x`** vs `Unhoisted B1`) without degrading SiLU degree.
  3. **Narrow `n=4` Fallback:** Forced complex fusion yields **`0.987x`** (`p = 0.295`), and unloaded 9800X3D `Conj/Rot` ratios automatically trigger ILP fallback to `RealSwiGLUNonlinear`.
  4. **Phase-2 `sm_89` CUDA (`v1.0.0` vs `v1.1.0`):** `cuda/rns_ckks_sm89.cu` has `0` `#include`s, compiles all `21` `sm_89` kernels cleanly on CPU via Ollama `NVRTC 13.0` (`119,136 B` CUBIN, `115,098 B` PTX, `0 B` VRAM), and passes `0`-mismatch RLWE parity against C++20 `AVX-512IFMA` via `CPUSimulatedCUDADriver`. Live RTX 4070 Ti SUPER `run_phase2_cuda.py` timing (`phase2_gpu_report.json`) is reserved for **`v1.1.0`**.
