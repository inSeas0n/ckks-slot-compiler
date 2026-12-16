# SlotGraph Agent Invariants

- **Strict `0 B` GPU Wall (`H1`):** Run all Lean, Go, C++20, Z3/HiGHS/CP-SAT, `CPUSimulatedCUDADriver`, Python, and CLI checks strictly on CPU (`CUDA_VISIBLE_DEVICES="-1"`, `PYTHONUTF8="1"`). Never invoke live `nvcuda.dll` GPU runs (`run_phase2_cuda.py` live mode is reserved for `v1.1.0`).
- **Pure-`Init` Lean 4.37.0 (`H2`):** Every positive `.lean` module compiles standalone under `lean -D warningAsError=true -D warn.sorry=true` with `0` Mathlib, `0` Std, `0 sorryAx`, `0 native_decide`, `0 grind`, and `#print axioms` strictly within `{propext, Quot.sound}`; all `7/7` `lean/neg/*.lean` files must fail elaboration (`rc = 1`).
- **Fail-Closed `REAL_ONLY` Fusion (`H3`):** Never permit complex-plaintext linear fusion (`W_1 + i W_2`) on `COMPLEX_DUAL` or `UNKNOWN` ciphertexts; `assert_verified(...)` must raise `RuntimeError` on illegal complex fusion or invalid schedules.
- **Bit-Exact C++20 RNS-CKKS (`H4`):** Compile `cpp/slotgraph_ckks_capi.cpp` with `-ffp-contract=off` (GCC/Clang) or `/fp:precise` (MSVC), preserving `0/10,000` `SCALAR` vs `AVX512_IFMA` limb mismatches and `0` `#include` directives in `cuda/rns_ckks_sm89.cu`.
- **Honest Regimes & Zero-PDF Git (`H5`):** Keep `paper/*.pdf` gitignored (`git ls-files "*.pdf"` empty), keep all tracked text files LF-only, and never overclaim wall-clock speedups on neutral `EvalMod` (`1.010x`) or narrow `n=4` (`0.987x`) regimes.
- **Verify:** `uv run --no-sync python scripts/verify_all.py` and `uv run --no-sync slotgraph audit-summary --json`.
