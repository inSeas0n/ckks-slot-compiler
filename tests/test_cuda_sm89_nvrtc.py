"""Phase 2 Zero-VRAM Pure-CPU NVRTC 13.0 sm_89 Compilation & Quiescence Gate Tests (Wall H1/H4)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from slotgraph.cuda_sm89 import (
    CUDA_KERNEL_PATH,
    EXPECTED_KERNEL_NAMES,
    audit_zero_headers,
    compile_cuda_sm89_nvrtc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cuda_kernel_zero_includes_and_expected_symbols() -> None:
    assert CUDA_KERNEL_PATH.is_file()
    assert audit_zero_headers(CUDA_KERNEL_PATH) == 0
    src = CUDA_KERNEL_PATH.read_text(encoding="utf-8")
    for kname in EXPECTED_KERNEL_NAMES:
        assert f"void {kname}(" in src, f"Missing expected sm_89 kernel: {kname}"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Ollama NVRTC 13.0 pure-CPU check")
def test_nvrtc_13_compiles_sm89_strictly_on_cpu_zero_vram() -> None:
    res = compile_cuda_sm89_nvrtc(CUDA_KERNEL_PATH, arch="sm_89")
    assert res.ok, f"NVRTC sm_89 compile failed: {res.log}"
    assert res.include_count == 0
    assert res.cubin_bytes > 0 or res.ptx_bytes > 0
    assert len(res.kernels_present) == len(EXPECTED_KERNEL_NAMES)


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
