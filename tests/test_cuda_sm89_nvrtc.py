"""Phase 2 Zero-VRAM Pure-CPU NVRTC 13.0 sm_89 Compilation, RLWE Mirror & Quiescence Gate Tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from slotgraph.ckks_bridge import IsaMode, ProfileId, SlotGraphCKKSLib
from slotgraph.cuda_sm89 import (
    CUDA_KERNEL_PATH,
    EXPECTED_KERNEL_NAMES,
    audit_zero_headers,
    compile_cuda_sm89_nvrtc,
)
from slotgraph.cuda_sm89_driver import (
    CPUSimulatedCUDADriver,
    WinNVCUDADriver,
    build_gpu_engine_from_runtime,
    verify_gpu_vs_cpu_rlwe_parity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cuda_kernel_zero_includes_and_expected_symbols() -> None:
    assert CUDA_KERNEL_PATH.is_file()
    assert audit_zero_headers(CUDA_KERNEL_PATH) == 0
    assert len(EXPECTED_KERNEL_NAMES) == 21
    src = CUDA_KERNEL_PATH.read_text(encoding="utf-8")
    for kname in EXPECTED_KERNEL_NAMES:
        assert f"void {kname}(" in src, f"Missing expected sm_89 kernel: {kname}"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Ollama NVRTC 13.0 pure-CPU check")
def test_nvrtc_13_compiles_all_21_sm89_kernels_strictly_on_cpu_zero_vram() -> None:
    res = compile_cuda_sm89_nvrtc(CUDA_KERNEL_PATH, arch="sm_89")
    assert res.ok, f"NVRTC sm_89 compile failed: {res.log}"
    assert res.include_count == 0
    assert res.cubin_bytes > 0 and len(res.cubin) == res.cubin_bytes
    assert res.ptx_bytes > 0
    assert len(res.kernels_present) == len(EXPECTED_KERNEL_NAMES)


def test_gpu_engine_bit_exact_rlwe_parity_vs_avx512_zero_vram() -> None:
    """Verify 0 mod-q_j limb mismatches across all 5 real secret-key RLWE ops via CPU GPU simulator."""
    ckks_lib = SlotGraphCKKSLib()
    sim = CPUSimulatedCUDADriver()
    with ckks_lib.create_context(
        profile=ProfileId.CKKS_14_COMPACT, isa=IsaMode.AVX512_IFMA, num_threads=4
    ) as rt:
        engine = build_gpu_engine_from_runtime(rt, sim)
        try:
            parity = verify_gpu_vs_cpu_rlwe_parity(rt, engine, dim=16, seed=20261215)
            assert parity["all_zero_mismatches"], f"Unexpected RLWE limb mismatches: {parity}"
            for op_name, rec in parity["ops"].items():
                assert rec["mismatches_c0"] == 0, f"{op_name} c0 mismatch"
                assert rec["mismatches_c1"] == 0, f"{op_name} c1 mismatch"
                assert rec["decrypt_l_inf_vs_f64"] < 1e-6, f"{op_name} decrypt precision: {rec}"

            # Also verify 2-pass shared-mem NTT round-trip on randomized coefficients!
            rng = np.random.default_rng(314)
            n = engine.n
            q0 = int(engine.tables.qs[0])
            poly_in = rng.integers(0, q0, size=(1, n), dtype=np.uint64)
            d_tmp = engine._upload(poly_in)
            engine.ntt_forward_2pass(
                d_tmp.ptr, engine.d_fw_all.ptr, engine.d_fws_all.ptr, engine.d_qs_all.ptr, 1
            )
            engine.ntt_inverse_2pass(
                d_tmp.ptr,
                engine.d_iw_all.ptr,
                engine.d_iws_all.ptr,
                engine.d_ni_all.ptr,
                engine.d_nis_all.ptr,
                engine.d_qs_all.ptr,
                1,
            )
            poly_rt = sim.dtoh(d_tmp, (1, n), np.uint64)
            assert np.array_equal(poly_rt, poly_in)
        finally:
            engine.close()

    launched = {k for k, _, _ in sim.launch_log}
    for required_kernel in (
        "ntt_fwd_shared_top_kernel",
        "ntt_fwd_shared_bot_kernel",
        "ntt_inv_shared_bot_kernel",
        "ntt_inv_shared_top_kernel",
        "rns_base_conv_signed_kernel",
        "rns_keyswitch_inner_kernel",
        "rns_rescale_prepare_kernel",
        "rns_rescale_finish_kernel",
        "rns_tensor_mul_kernel",
        "rns_galois_perm_kernel",
        "rns_dsq_pre_kernel",
        "rns_crossprod_post_kernel",
    ):
        assert required_kernel in launched, f"Expected kernel {required_kernel} to be exercised"


def test_win_nvcuda_driver_refuses_when_cuda_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES=-1"):
        WinNVCUDADriver(b"dummy")


def test_phase2_runner_fail_closed_rc3_when_cuda_disabled(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    out_file = tmp_path / "phase2_prep.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "run_phase2_cuda.py"),
            "--out",
            str(out_file),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 3
    assert "CUDA_VISIBLE_DEVICES=-1" in proc.stdout
    assert out_file.is_file()
