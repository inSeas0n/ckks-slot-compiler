<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg" />
    <img alt="SlotGraph Hero Banner" src="assets/hero-light.svg" width="100%" />
  </picture>
</p>

[![License: MIT](https://img.shields.io/badge/Code-MIT-1a73e8.svg)](LICENSE)
[![Data: CC0-1.0](https://img.shields.io/badge/Proofs%20%26%20Data-CC0--1.0-188038.svg)](LICENSE-DATA-CC0)
[![Monograph: CC-BY-4.0](https://img.shields.io/badge/Monograph-CC--BY--4.0-7c3aed.svg)](LICENSE-DOCS-CC-BY-4.0)

# SlotGraph: Proof-Carrying Cross-Layer CKKS Complex-Slot & Matrix Packing Compiler

- **Author:** Jordan D. Endres (Independent Researcher · ORCID [`0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X) · [`jordanendres.com`](https://jordanendres.com))
- **Affiliation Disclaimer:** Independent research by Jordan D. Endres; not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. References to Gemini or Google products denote third-party tools used or evaluated.

**SlotGraph** closes the structural divide between **real-slot linear CKKS layout compilers** (`Fhelipe`, `Rotom`, `Orion`, `HEIR`, `MOAI`, `THOR` — which leave the imaginary slot lane unused or freeze layouts before nonlinearities) and **fixed-layout dual-lane nonlinear compilers** (`DuetFHE`, [arXiv:2611.29350](https://arxiv.org/abs/2611.29350) — which fix linear layouts ahead of time and optimize nonlinearities greedily).

SlotGraph unifies **complex-plaintext linear fusion** ($`W_1 + i W_2`$ strictly guarded on `REAL_ONLY` inputs), **exact cyclotomic Galois / $`M = X^{N/4}`$ phase-monomial / `DSq` / 1-HMult `CrossProd` e-graph saturation** (`Go DRed-CC v2`), **2D & 3D Triple-Hoisted BSGS** ([arXiv:2605.17222](https://arxiv.org/abs/2605.17222)), **hardware-calibrated exact global ILP/CP-SAT extraction** (`SciPy HiGHS == OR-Tools CP-SAT`, `0.0` optimality gap), **pure `Init`-only Lean 4.37.0 certification** (including emitted per-circuit proofs), and a **zero-dependency C++20 `AVX-512IFMA` real RNS-CKKS engine** (`PlanExecutor`) + **zero-`#include` `sm_89` CUDA NVRTC kernel pack**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg" />
    <img alt="SlotGraph Measured Ryzen 7 9800X3D Real RLWE and Calibrated ILP Benchmarks" src="assets/benchmarks-light.svg" width="100%" />
  </picture>
</p>

---

## Three-Pillar Architecture

1. **Pillar I — Formal Verification & Proof-Carrying E-Graph Core (`lean/`, `go-egraph/`, `src/slotgraph/`):**
   - **51 audited public theorems** (`67` total) across 4 standalone pure `Init`-only Lean 4.37.0 modules (`CyclotomicPhase.lean`, `BSGSFusion.lean`, `ExtractorSoundness.lean`, `CertVerify.lean`) with **`0` Mathlib, `0` Std, `0 sorryAx`, `0 native_decide`, `0 grind`, `0 Classical.choice`** (`#print axioms` strictly $`\subseteq \{\text{propext}, \text{Quot.sound}\}`$).
   - **7/7 failing adversarial negative controls** (`lean/neg/*.lean`, each verified `rc = 1` elaboration failure): dropped odd-rotation $`(-1)^k`$ phase flip, wrong conjugate phase sign, naive dual-constant conjugate corruption, naive complex-square lane coupling, illegal complex fusion on complex inputs, non-symmetric BSGS transpose bug, and level-underflow schedule.
   - **Zero-dependency Go `DRed-CC v2` e-graph (`go-egraph/`):** Supports incremental rule-group retraction (`Retract`) for decremental ablations and emits standalone kernel-checked Lean 4.37.0 per-circuit proof certificates.
   - **Dual-solver exact global extraction (`ilp_extractor.py`):** Jointly solves e-node selection, CSE conjugate sharing, hoist-group amortization, level assignment, bootstrap placement, DAG acyclicity, and Galois key-RAM caps using both `SciPy HiGHS` and `OR-Tools CP-SAT` with **`0.0` optimality gap parity**, cross-checked in `Z3` (`QF_LIA`) and `SymPy`.
2. **Pillar II — Zero-Dep C++20 `AVX-512IFMA` Real RNS-CKKS Engine & Zero-Header `sm_89` CUDA (`include/slotgraph_ckks/`, `cuda/`):**
   - **50-bit NTT-friendly RNS primes ($`q_j < 2^{50}`$)** engineered for Zen 5 **`AVX-512IFMA`** (`vpmadd52luq` / `vpmadd52huq`) 8-wide Harvey-Shoup NTT (`1.75x` 1T inverse NTT speedup vs scalar) and 52-bit Montgomery arithmetic with bit-exact `_umul128` scalar fallback (**`0` mismatches across `10,000` randomized limbs**) and `8T` limb-parallelism (**`2.66x`** under shared CPU load; up to `4.54x` unloaded).
   - **Real cryptographic RLWE execution (never noise-free simulation):** Standard $`\ge 128`$-bit HE security (`N=2^15 L=12 log2(QP)=755` and `N=2^16 L=24 dnum=3 log2(QP)=1553`), ternary secret key, discrete Gaussian noise ($`\sigma = 3.2`$), exact HPS signed CRT base conversion, nearest-integer rescaling, exact 0-level NTT-domain $`M = X^{N/4}`$ phase shifts, hoisted 2D/3D BSGS, and an opcode-driven **`PlanExecutor`** executing compiled ILP DAG schedules directly on ciphertexts.
   - **Zero-header `cuda/rns_ckks_sm89.cu` & `nvcuda.dll` Host Engine:** `0` `#include` directives; **21 batched `sm_89` kernels** (including 2-pass shared-memory Harvey NTT/INTT, fused HPS signed CRT `BaseConv`, exact nearest-integer `Rescale`, dyadic tensor multiply, Galois-permuted hoisted key-switch, and fused `DSq`/`CrossProd`) compiled live on CPU via Ollama `NVRTC 13.0` (`119,136 B` CUBIN, `115,098 B` PTX, `0 B` VRAM), verified at **`0` mod-$`q_j`$ mismatches** across all 5 real secret-key RLWE ops via `CPUSimulatedCUDADriver`, and paired with a fail-closed two-sample GPU quiescence runner (`benchmarks/run_phase2_cuda.py`).
3. **Pillar III — Hardware-Calibrated Closed-Loop 3-Workload Evaluation (`benchmarks/`):**
   - Interleaved `A/B/B/A` sweeps (`n_boot = 5,000` paired cluster bootstrap 95% CIs) across real-weight `Qwen2.5-0.5B` SwiGLU (`n=64` + narrow `n=4` fallback) & GQA `K/V`, `BERT-base` attention/FFN (`n=64` real RLWE + `N=2^16`-calibrated full `d=768` layer), and two-image `AESPA ResNet-20` + 4-stage double-angle `EvalMod`.

---

## Key Verified Results (`Ryzen 7 9800X3D`, `0 B` GPU)

### 1. Real Secret-Key RLWE Interleaved `A/B/B/A` Benchmarks (`N=2^15, L=12, 8T`)

Measured directly from [benchmarks/out/phase1_report.json](benchmarks/out/phase1_report.json) (`log2(QP) = 755`, $`128`$-bit HE Standard, `n_boot = 5,000`, real `Qwen2.5-0.5B` safetensors weights; captured on a multi-tenant workstation at `0 B` GPU):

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

### 2. Closed-Loop Silicon Calibration (`N=2^16, L=24, log2(QP)=1553`) & Honest Regime Boundaries

- **Full-Layer `BERT-base` (`d=768`, calibrated with measured `N=2^16 8T` primitives):** All 7 ILP-selected ops remain identical between analytic and silicon-calibrated weights (`HiGHS == CP-SAT`, `0.0` gap): **`1.668x`** vs `Rotom`, **`1.447x`** vs `THOR` (`512.7 s` vs `742.0 s`), **`1.385x`** vs `DuetFHE`, and **`1.110x`** over `MOAI` in the same column-packed regime.
- **Compiler-Driven `PlanExecutor` Silicon Discovery:** Under measured `N=2^15 8T` weights (`hoisted_baby_rot / rot = 0.378`, `decompose / rot = 0.302`), both `HiGHS` and `CP-SAT` switched from `BSGS2DComplex` (`14` keys) to `THBSGS3DComplex` (`9` keys, `-35.7%` key RAM) even without a key-RAM cap, decrypting `CrossProd` on real `Qwen2.5-0.5B` weights to **`8.22e-09` (`26.86` bits)**.
- **Honest Regime Boundaries (`H5`):**
  1. On standalone **4-Stage `EvalMod`** where `Conj(z)` has no other consumers, `DSq` halves `HMults` (`8 -> 4`) and live ciphertext RAM (`2 -> 1`) but trades `4` `HMult`s for `4` `Conj`s, giving a wall-clock neutral **`1.010x`** (`p = 0.177`) when `Conj ≈ 0.85–1.11 × Rot` and `HMult ≈ 0.96–1.20 × Rot`.
  2. On **`Dual-Stream SwiGLU` (`B=2`)**, measured silicon `Conj/Rot` overhead yields **`1.533x`** per token vs `Shared-Baby B2` (`p = 0.0002`, and **`2.044x`** vs `Unhoisted B1`), honestly reflecting real `Conj` latency without lowering SiLU polynomial degree.
  3. On narrow **`n=4`** matrices, forced complex packing yields **`0.987x`** (`p = 0.295`) — zero empirical speedup — and on unloaded 9800X3D `Conj/Rot` ratios the hardware-calibrated ILP automatically falls back to `RealSwiGLUNonlinear` (verified in `tests/test_rns_ckks_phase1.py`).
  4. **Phase-2 GPU Status:** `cuda/rns_ckks_sm89.cu` compiles all `21` kernels cleanly via `NVRTC 13.0` (`0` `#include`s, `119,136 B` CUBIN, `115,098 B` PTX, `0 B` VRAM) and passes bit-exact `0`-mismatch RLWE parity against C++20 `AVX-512IFMA` via `CPUSimulatedCUDADriver`; live `nvcuda.dll` `sm_89` execution is gated behind `benchmarks/run_phase2_cuda.py`'s two-sample GPU quiescence check.

---

## Reproducing All Verification Gates (`0 B` GPU)

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:PYTHONUTF8 = "1"

# 1. Build zero-dep C++20 AVX-512IFMA DLL + run 12 native C++ tests (incl. 10,000-limb parity & N=2^16)
pwsh -NoLogo -NoProfile -NonInteractive -File scripts/build_cpp.ps1 -RunTests

# 2. Run unified verification gate (Lean 4.37.0 + 7/7 neg controls + Go DRed-CC v2 + NVRTC sm_89 + pytest + ruff + ty)
uv run --no-sync python scripts/verify_all.py

# 3. Re-run Phase-1 real RLWE A/B/B/A calibration suite (0 B GPU)
uv run --no-sync python benchmarks/run_phase1_suite.py --blocks 5 --prim-repeats 7
```

---

## Licensing & Attribution

- **Code (`src/`, `include/`, `cpp/`, `cuda/`, `go-egraph/`, `scripts/`, `benchmarks/`, `tests/`):** [`MIT`](LICENSE)
- **Formal Proofs, Certificates & Benchmark Data (`lean/`, `benchmarks/out/`):** [`CC0-1.0`](LICENSE-DATA-CC0)
- **Technical Monograph & Visuals (`paper/`, `assets/`):** [`CC-BY-4.0`](LICENSE-DOCS-CC-BY-4.0)

*Assisted by Gemini 4 Neon xHigh; all mathematical proofs, Lean 4.37.0 elaborations, cross-ISA parity checks, and hardware benchmarks were independently machine-verified locally.*
