<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="SlotGraph v1.0.0: Proof-Carrying Cross-Layer CKKS Complex-Slot Compiler" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/ckks-slot-compiler/releases/tag/v1.1.0"><img src="https://img.shields.io/github/v/release/inSeas0n/ckks-slot-compiler?style=flat-square&color=1a73e8&label=Release" alt="Release v1.1.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25316901"><img src="https://img.shields.io/badge/v1.1.0_DOI-10.5281%2Fzenodo.25316901-1a73e8?style=flat-square" alt="Zenodo v1.1.0 DOI"></a>
  <a href="https://github.com/inSeas0n/ckks-slot-compiler/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/ckks-slot-compiler/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0_%2F_CC--BY-188038?style=flat-square" alt="Licenses: MIT, CC0-1.0, CC-BY-4.0"></a>
  <a href="https://jordanendres.com/systems"><img src="https://img.shields.io/badge/Hub-jordanendres.com-7472fe?style=flat-square" alt="Systems Hub"></a>
  <a href="llms.txt"><img src="https://img.shields.io/badge/Agents-llms.txt-0f9d58?style=flat-square" alt="Agent Index"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar III · Formal Verification & Silicon](https://jordanendres.com/systems) · Related: [`dred-egglog`](https://github.com/inSeas0n/dred-egglog) · [`kernelguard-frontier`](https://github.com/inSeas0n/kernelguard-frontier) · [`bpfcert-frontier`](https://github.com/inSeas0n/bpfcert-frontier) · [`zklut-frontier`](https://github.com/inSeas0n/zklut-frontier) · [Agent Index](llms.txt) · [All Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# SlotGraph (`v1.1.0`): Proof-Carrying Cross-Layer CKKS Complex-Slot Compiler

**Pure-`Init` Lean 4.37.0 + Zero-Dep Go `DRed-CC v2` E-Graph + Exact `HiGHS == CP-SAT` ILP + Zero-Dep C++20 `AVX-512IFMA` Real RNS-CKKS & `21` Zero-Header `sm_89` CUDA Kernels (`0 B` GPU)**

Author: **Jordan D. Endres** (`Independent Researcher`, ORCID [0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com))

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

---

## Why SlotGraph?

Existing CKKS compilers split across real-slot linear planners (`Fhelipe`, `Rotom`, `Orion`, `HEIR`, `THOR`, `MOAI`, leaving the imaginary lane unused) and fixed-layout dual-lane engines (`DuetFHE`, [arXiv:2611.29350](https://arxiv.org/abs/2611.29350), planning conjugations greedily).

**SlotGraph** unifies both sides in one proof-carrying four-layer compiler:

1. **Formal Core (`lean/`, `go-egraph/`, `src/slotgraph/`):** `51` audited public Pure-`Init` Lean 4.37.0 theorems (`0` Mathlib/Std/`sorryAx`/`native_decide`/`grind`) + `7/7` failing negative controls (`rc = 1`), zero-dep Go `DRed-CC v2` e-graph with Lean cert emission, and paired `HiGHS == CP-SAT` (`0.0` gap) + `Z3` extraction.
2. **Real RNS-CKKS & `sm_89` CUDA (`include/slotgraph_ckks/`, `cuda/`):** 50-bit `AVX-512IFMA` Harvey-Shoup NTT & Montgomery engine (`0/10,000` scalar mismatches), $`\ge 128`$-bit HE Standard RLWE (`N=2^15, 2^16`), `PlanExecutor`, and `21` zero-`#include` `sm_89` NVRTC kernels (`0`-drift `CPUSimulatedCUDADriver` parity; live GPU timing reserved for a future GPU release).
3. **Drop-In Shim & `slotgraph` CLI (`src/slotgraph/shim.py`, `cli.py`):** 1-line extraction, `PlanExecutor` lowering, Lean verification, and fail-closed `REAL_ONLY` (`H3`) enforcement.

---

## Quickstart (`0 B` GPU)

```bash
export CUDA_VISIBLE_DEVICES=-1
uv sync
uv run --no-sync slotgraph extract --workload swiglu --max-galois-keys 10 --json
uv run --no-sync slotgraph compile --workload crossprod_tile --max-galois-keys 10 --json
uv run --no-sync slotgraph verify-lean --json
uv run --no-sync slotgraph audit-summary --json
```

```python
from slotgraph import assert_verified, compile_ckks_plan, extract_optimal_plan, verify_circuit_lean

ext = extract_optimal_plan("swiglu", dim=64, max_galois_keys=10)
assert ext.selected_ops[1] == "THBSGS3DComplex" and len(ext.used_galois_keys) == 9

plan = compile_ckks_plan("crossprod_tile", dim=64, max_galois_keys=10)
assert_verified(plan)
assert_verified(verify_circuit_lean(include_neg=True))
```

---

## Verified Results (`Ryzen 7 9800X3D`, `0 B` GPU)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="SlotGraph Real RLWE and Calibrated ILP Benchmarks" src="assets/benchmarks-light.svg" width="100%">
  </picture>
</p>

Pinned to [`phase1_report.json`](benchmarks/out/phase1_report.json) (`N=2^15 L=12`, `log2(QP)=755`, $`128`$-bit HE Std, `n_boot=5,000`, real `Qwen2.5-0.5B` weights); full primitive, ablation, and regime tables live in [`BENCHMARKS.md`](docs/BENCHMARKS.md):

| Real RLWE Benchmark (`n=64` unless noted) | Comparison | Speedup (`p`-val) | Real `L_inf` (Bits) |
| :--- | :--- | :---: | :---: |
| **`BERT-base` Q/K Tile** | Fused vs Separate Real | **`1.902x`** (`0.0002`) | `1.35e-08` (`26.1b`) |
| **`AESPA ResNet-20` (`B=2`)** | Dual `DSq` vs `2x` Real | **`1.844x`** (`0.0002`) | `8.24e-09` (`26.9b`) |
| **`Qwen2.5` SwiGLU (`1` tok)** | Fused 2D vs `B2` / `B1` | **`1.356x`** / **`1.990x`** | `8.36e-10` (`30.2b`) |
| **`Qwen2.5` SwiGLU (`B=2`/tok)** | Dual vs `B2` / `B1` | **`1.533x`** / **`2.044x`** | `8.27e-09` (`26.9b`) |
| **4-Stage `EvalMod` (`B=2`)** | Dual `DSq` vs `2x` Real (`H5`) | `1.010x` (`0.177`, neutral) | `1.35e-06` (`19.5b`) |
| **Narrow `n=4` Neg-Control** | Forced Complex vs `B2` (`H5`) | `0.987x` (`0.295`, neutral) | `1.77e-10` (`32.4b`) |

> **Honest Scope (`H5`):** Standalone `EvalMod` halves `HMult`s (`8 -> 4`) while trading `4` `HMult`s for `4` `Conj`s (`1.010x`, neutral). Narrow `n=4` falls back to real slots under unloaded 9800X3D ratios. Live RTX 4070 Ti SUPER `run_phase2_cuda.py` timing remains deferred to a future GPU release (`v1.1.0` stays strictly `0 B` GPU).

---

## v1.1.0 Go E-Graph Performance (Wave G5-FrontierVNext)

`v1.1.0` mirrors the `dred-egglog` `v1.1.0` `noscan` arena/WCOJ/tag-guard engine and opt-in `GOEXPERIMENT=simd` AVX-512 kernels into `go-egraph/` (10-round ABBA vs. `v1.0.0`, Ryzen 7 9800X3D, `0` external Go deps, 100% Lean/ILP parity):

| Benchmark | `v1.0.0` (`v1`) | `v1.1.0` (`v1`) | `v1.1.0` (`v4+simd`) | Allocs (`v1.0.0 -> v1.1.0`) |
| :--- | :---: | :---: | :---: | :---: |
| `ComplexFusionDiamondSaturateRetract` | `7.81 ms` | **`2.08 ms` (`3.76x`)** | **`2.23 ms` (`3.50x`, `p=1.83e-4`)** | `16,934 -> 387` (`728 KB -> 203 KB`) |
| `CyclicRotationRingSaturateRetract` | `1.059 ms` | **`287.1 us` (`3.69x`)** | **`286.2 us` (`3.70x`, `p=1.83e-4`)** | `1,310 -> 120` (`72.5 KB -> 30.8 KB`) |
| `FullLoadAndSaturateSwiGLU48` | `10.09 ms` | **`3.47 ms` (`2.90x`)** | **`3.33 ms` (`3.03x`, `p=1.83e-4`)** | **`40,672 -> 1,432`** (`9.82 MB -> 6.16 MB`) |

```bash
# Opt-in AVX-512 build (Go 1.27+, strictly CGO_ENABLED=0, kernel32.dll-only on Windows)
CGO_ENABLED=0 GOAMD64=v4 GOEXPERIMENT=simd go -C go-egraph build -trimpath -o bin/slotgraph-egraph ./cmd/slotgraph-egraph
```

---

## Reproduce (`0 B` GPU)

```bash
export CUDA_VISIBLE_DEVICES=-1
sha256sum -c SHA256SUMS.txt
lake -d lean build && (cd go-egraph && CGO_ENABLED=0 go test ./...)
# Windows: pwsh -NoLogo -NoProfile -NonInteractive -File scripts/build_cpp.ps1 -RunTests
# Linux:   g++ -O3 -std=c++20 -ffp-contract=off -fPIC -shared -Wl,-Bsymbolic -Iinclude cpp/slotgraph_ckks_capi.cpp -o build/libslotgraph_ckks.so -pthread
uv sync && uv run --no-sync python scripts/verify_all.py
```

## License, AI Disclosure & Citation

- **Licenses:** Code [`MIT`](LICENSE) · Lean proofs & data [`CC0-1.0`](LICENSE-DATA-CC0) · Monograph & figures [`CC-BY-4.0`](LICENSE-DOCS-CC-BY-4.0).
- **AI Disclosure:** Assisted by **Gemini 4 Neon xHigh**; all Lean 4.37.0 proofs, Go e-graph tests, cross-ISA parity checks, and hardware benchmarks were independently machine-verified locally.
- **Citation:** [`CITATION.cff`](CITATION.cff), [`codemeta.json`](codemeta.json), and Release `v1.0.0` monograph PDF.
