"""Zero-toolkit Ollama NVRTC 13.0 compiler bridge and Two-Sample GPU Quiescence Gate (Wall H1/H4).

Important hardware boundary:
  - `compile_cuda_sm89_nvrtc()` invokes `nvrtc64_130_0.dll` strictly on CPU (0 B GPU VRAM,
    zero CUDA driver initialization) so Phase-2 kernel compilation is verified even when
    a sibling GPU workload is running.
  - Any live CUDA Driver (`nvcuda.dll`) execution is gated behind `check_two_sample_gpu_quiescence()`
    (two `nvidia-smi` samples >= 3 s apart, free >= 14,000 MiB, SM < 25%, power < 70 W,
    Ollama `size_vram == 0`, zero competing compute apps).
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CUDA_KERNEL_PATH = REPO_ROOT / "cuda" / "rns_ckks_sm89.cu"

OLLAMA_CUDA_DIR = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v13"

EXPECTED_KERNEL_NAMES: tuple[str, ...] = (
    "ntt_fwd_stage_kernel",
    "ntt_fwd_finalize_kernel",
    "ntt_inv_stage_kernel",
    "ntt_inv_finalize_kernel",
    "rns_add_mod_kernel",
    "rns_sub_mod_kernel",
    "rns_mul_mont_kernel",
    "rns_mul_mod_kernel",
    "rns_mul_shoup_vec_kernel",
    "rns_keyswitch_inner_kernel",
    "rns_dsq_pre_kernel",
    "rns_crossprod_post_kernel",
    "ntt_fwd_shared_top_kernel",
    "ntt_fwd_shared_bot_kernel",
    "ntt_inv_shared_bot_kernel",
    "ntt_inv_shared_top_kernel",
    "rns_base_conv_signed_kernel",
    "rns_rescale_prepare_kernel",
    "rns_rescale_finish_kernel",
    "rns_tensor_mul_kernel",
    "rns_galois_perm_kernel",
)


@dataclass(frozen=True)
class NVRTCCompileResult:
    ok: bool
    arch: str
    include_count: int
    ptx_bytes: int
    cubin_bytes: int
    compile_ms: float
    log: str
    kernels_present: tuple[str, ...]
    nvrtc_path: str
    cubin: bytes = b""


@dataclass(frozen=True)
class GPUQuiescenceSample:
    free_mib: float
    used_mib: float
    sm_util_pct: float
    power_w: float
    competing_apps: tuple[str, ...]


@dataclass(frozen=True)
class GPUQuiescenceVerdict:
    quiescent: bool
    reason: str
    ollama_vram_bytes: int
    sample_1: GPUQuiescenceSample | None
    sample_2: GPUQuiescenceSample | None


def audit_zero_headers(cu_path: Path = CUDA_KERNEL_PATH) -> int:
    """Count `#include` directives in CUDA kernel source (Wall H4 requires strictly 0)."""
    src = cu_path.read_text(encoding="utf-8")
    return len(re.findall(r"^\s*#\s*include\b", src, flags=re.MULTILINE))


def find_nvrtc_dll() -> Path:
    candidates = [
        OLLAMA_CUDA_DIR / "nvrtc64_130_0.dll",
    ]
    for env_key in ("NVRTC_DLL_PATH", "CUDA_PATH"):
        val = os.environ.get(env_key, "")
        if not val:
            continue
        p = Path(val)
        if p.is_file():
            candidates.append(p)
        elif (p / "bin" / "nvrtc64_130_0.dll").is_file():
            candidates.append(p / "bin" / "nvrtc64_130_0.dll")
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"nvrtc64_130_0.dll not found under {OLLAMA_CUDA_DIR}")


def compile_cuda_sm89_nvrtc(
    cu_path: Path = CUDA_KERNEL_PATH,
    *,
    arch: str = "sm_89",
) -> NVRTCCompileResult:
    """Compile `cuda/rns_ckks_sm89.cu` strictly on CPU via Ollama NVRTC 13.0 (0 B GPU VRAM!)."""
    if sys.platform != "win32":
        raise RuntimeError("Windows Ollama NVRTC 13.0 compile helper is Windows-only")

    src = cu_path.read_text(encoding="utf-8")
    inc_cnt = audit_zero_headers(cu_path)
    if inc_cnt != 0:
        raise ValueError(f"H4 violation: {cu_path} contains {inc_cnt} #include directives (must be 0)")

    nvrtc_path = find_nvrtc_dll()
    dll_dir = str(nvrtc_path.parent)
    # Per windows-native-simd-cuda.md: prepend DLL dir to PATH + SetDllDirectoryW + preload builtins!
    if dll_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
    ctypes.windll.kernel32.SetDllDirectoryW(dll_dir)
    builtins_dll = nvrtc_path.parent / "nvrtc-builtins64_130.dll"
    if builtins_dll.is_file():
        ctypes.CDLL(str(builtins_dll))
    nvrtc = ctypes.CDLL(str(nvrtc_path))

    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int

    nvrtc.nvrtcCompileProgram.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int

    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int

    nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetCUBINSize.restype = ctypes.c_int
    nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetCUBIN.restype = ctypes.c_int

    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTX.restype = ctypes.c_int

    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

    prog = ctypes.c_void_p()
    t0 = time.perf_counter()
    rc = int(
        nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), src.encode("utf-8"), cu_path.name.encode("utf-8"), 0, None, None
        )
    )
    if rc != 0:
        raise RuntimeError(f"nvrtcCreateProgram failed: rc={rc}")

    try:
        # Omit -O3 per windows-native-simd-cuda.md (NVRTC rejects -O3 with rc=5).
        opts = [f"--gpu-architecture={arch}".encode("ascii")]
        c_opts = (ctypes.c_char_p * len(opts))(*opts)
        comp_rc = int(nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts))
        compile_ms = (time.perf_counter() - t0) * 1000.0

        log_sz = ctypes.c_size_t(0)
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_buf = ctypes.create_string_buffer(max(1, int(log_sz.value)))
        if int(log_sz.value) > 1:
            nvrtc.nvrtcGetProgramLog(prog, log_buf)
        log_str = log_buf.value.decode("utf-8", errors="replace").strip()

        cubin_bytes = 0
        ptx_bytes = 0
        cubin_raw = b""
        if comp_rc == 0:
            cb_sz = ctypes.c_size_t(0)
            if int(nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cb_sz))) == 0:
                cubin_bytes = int(cb_sz.value)
                if cubin_bytes > 0:
                    cb_buf = ctypes.create_string_buffer(cubin_bytes)
                    if int(nvrtc.nvrtcGetCUBIN(prog, cb_buf)) == 0:
                        cubin_raw = cb_buf.raw
            px_sz = ctypes.c_size_t(0)
            if int(nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(px_sz))) == 0:
                ptx_bytes = int(px_sz.value)

        present = tuple(k for k in EXPECTED_KERNEL_NAMES if f"void {k}(" in src)
        return NVRTCCompileResult(
            ok=(comp_rc == 0 and (cubin_bytes > 0 or ptx_bytes > 0)),
            arch=arch,
            include_count=inc_cnt,
            ptx_bytes=ptx_bytes,
            cubin_bytes=cubin_bytes,
            compile_ms=round(compile_ms, 2),
            log=log_str,
            kernels_present=present,
            nvrtc_path=str(nvrtc_path),
            cubin=cubin_raw,
        )
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))


def _query_ollama_vram_bytes() -> int:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=2.0) as resp:
            data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        return sum(int(m.get("size_vram", 0)) for m in data.get("models", []))
    except Exception:
        return 0


def _sample_gpu_once() -> GPUQuiescenceSample:
    p1 = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,memory.used,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    parts = [x.strip() for x in p1.stdout.strip().splitlines()[0].split(",")]
    p2 = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    competing: list[str] = []
    for line in p2.stdout.splitlines():
        low = line.lower()
        if any(tok in low for tok in ("python", "llama", "spherelut", "bench_", "cuda")):
            competing.append(line.strip())
    return GPUQuiescenceSample(
        free_mib=float(parts[0]),
        used_mib=float(parts[1]),
        sm_util_pct=float(parts[2]),
        power_w=float(parts[3]),
        competing_apps=tuple(competing),
    )


def check_two_sample_gpu_quiescence(
    *,
    min_gap_sec: float = 3.0,
    min_free_mib: float = 14000.0,
    max_sm_util_pct: float = 25.0,
    max_power_w: float = 70.0,
) -> GPUQuiescenceVerdict:
    """Enforce Wall H1 & windows-native-simd-cuda.md two-sample GPU quiescence gate."""
    ollama_vram = _query_ollama_vram_bytes()
    if ollama_vram != 0:
        return GPUQuiescenceVerdict(
            quiescent=False,
            reason=f"Ollama holds {ollama_vram} B VRAM (must be 0 B)",
            ollama_vram_bytes=ollama_vram,
            sample_1=None,
            sample_2=None,
        )
    try:
        s1 = _sample_gpu_once()
        time.sleep(max(0.0, min_gap_sec))
        s2 = _sample_gpu_once()
    except Exception as exc:
        return GPUQuiescenceVerdict(
            quiescent=False,
            reason=f"nvidia-smi unavailable: {exc}",
            ollama_vram_bytes=ollama_vram,
            sample_1=None,
            sample_2=None,
        )

    for idx, s in ((1, s1), (2, s2)):
        if s.competing_apps:
            return GPUQuiescenceVerdict(
                quiescent=False,
                reason=f"Sample {idx}: competing GPU compute app active ({s.competing_apps[0]})",
                ollama_vram_bytes=ollama_vram,
                sample_1=s1,
                sample_2=s2,
            )
        if s.free_mib < min_free_mib:
            return GPUQuiescenceVerdict(
                quiescent=False,
                reason=f"Sample {idx}: free VRAM {s.free_mib:.0f} MiB < {min_free_mib:.0f} MiB",
                ollama_vram_bytes=ollama_vram,
                sample_1=s1,
                sample_2=s2,
            )
        if s.sm_util_pct >= max_sm_util_pct:
            return GPUQuiescenceVerdict(
                quiescent=False,
                reason=f"Sample {idx}: SM util {s.sm_util_pct:.0f}% >= {max_sm_util_pct:.0f}%",
                ollama_vram_bytes=ollama_vram,
                sample_1=s1,
                sample_2=s2,
            )
        if s.power_w >= max_power_w:
            return GPUQuiescenceVerdict(
                quiescent=False,
                reason=f"Sample {idx}: power {s.power_w:.1f} W >= {max_power_w:.1f} W",
                ollama_vram_bytes=ollama_vram,
                sample_1=s1,
                sample_2=s2,
            )
    return GPUQuiescenceVerdict(
        quiescent=True,
        reason="Two-sample quiescence PASS (0 competing apps, >=14 GiB free, <25% SM, <70 W, Ollama 0 B)",
        ollama_vram_bytes=0,
        sample_1=s1,
        sample_2=s2,
    )
