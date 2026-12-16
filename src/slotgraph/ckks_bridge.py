"""Zero-dependency Python ctypes bridge to `slotgraph_ckks.dll` (MSVC C++20 AVX-512IFMA)
and compiler-to-runtime PlanExecutor lowering (Branch 6).

Strictly 0 B GPU (Wall H1); enforces zero external Python build dependencies (Wall H4).
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np

from slotgraph.ilp_extractor import ExtractionResult

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DLL_PATH = (
    REPO_ROOT / "build" / ("slotgraph_ckks.dll" if sys.platform == "win32" else "libslotgraph_ckks.so")
)


class ProfileId(IntEnum):
    CKKS_13_UNIT = 0
    CKKS_14_COMPACT = 1
    CKKS_15_QWEN_TILE = 2
    CKKS_16_THOR_RESNET = 3


class IsaMode(IntEnum):
    AUTO = 0
    SCALAR = 1
    AVX512_IFMA = 2


class SwiGLUMode(IntEnum):
    UNHOISTED_REAL = 0
    SHARED_BABY_REAL = 1
    SLOTGRAPH_SINGLE_2D = 2
    SLOTGRAPH_SINGLE_TH3D = 3
    SLOTGRAPH_DUAL_STREAM_B2 = 4


class PlanOpcode(IntEnum):
    INPUT = 0
    ADD = 1
    SUB = 2
    NEG = 3
    CONJ = 4
    ROT = 5
    PHASE_M = 6
    ADD_DUAL_CONST = 7
    ADD_DUAL_CONST_CONJ = 8
    HMULT = 9
    DSQ = 10
    CROSSPROD_A = 11
    CROSSPROD_B = 12
    BSGS2D = 13
    THBSGS3D = 14
    SILU_REAL = 15
    SILU_DUAL = 16
    EVALMOD_DUAL_4 = 17
    SPLIT_REAL = 18
    SPLIT_IMAG = 19
    PMULT_SCALAR = 20
    PAIR_REAL_IMAG = 21


class _SGContextInfo(ctypes.Structure):
    _fields_ = [
        ("ring_degree", ctypes.c_uint64),
        ("num_slots", ctypes.c_uint64),
        ("max_level", ctypes.c_uint64),
        ("num_q", ctypes.c_uint64),
        ("num_p", ctypes.c_uint64),
        ("dnum", ctypes.c_uint64),
        ("log2_qp", ctypes.c_int32),
        ("scale_bits", ctypes.c_int32),
        ("security_bits", ctypes.c_int32),
        ("isa_used", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("galois_key_bytes", ctypes.c_uint64),
    ]


class _SGPrimitiveTimings(ctypes.Structure):
    _fields_ = [
        ("rot_us", ctypes.c_double),
        ("hoisted_baby_rot_us", ctypes.c_double),
        ("decompose_us", ctypes.c_double),
        ("moddown_us", ctypes.c_double),
        ("conj_us", ctypes.c_double),
        ("hmult_us", ctypes.c_double),
        ("pmult_us", ctypes.c_double),
        ("add_us", ctypes.c_double),
        ("phase_m_us", ctypes.c_double),
        ("rescale_us", ctypes.c_double),
        ("dsq_us", ctypes.c_double),
        ("crossprod_b_us", ctypes.c_double),
        ("ntt_fwd_limb_us", ctypes.c_double),
        ("ntt_inv_limb_us", ctypes.c_double),
    ]


class _SGOpCountersC(ctypes.Structure):
    _fields_ = [
        ("rotations", ctypes.c_uint64),
        ("hoisted_rots", ctypes.c_uint64),
        ("decomposes", ctypes.c_uint64),
        ("conjugations", ctypes.c_uint64),
        ("hmults", ctypes.c_uint64),
        ("pmults", ctypes.c_uint64),
        ("phase_ms", ctypes.c_uint64),
        ("rescales", ctypes.c_uint64),
        ("adds", ctypes.c_uint64),
    ]


class _SGPlanInstrC(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_int32),
        ("arg0", ctypes.c_int32),
        ("arg1", ctypes.c_int32),
        ("param_i", ctypes.c_int32),
        ("param_f", ctypes.c_double),
    ]


@dataclass(frozen=True)
class ContextInfo:
    ring_degree: int
    num_slots: int
    max_level: int
    num_q: int
    num_p: int
    dnum: int
    log2_qp: int
    scale_bits: int
    security_bits: int
    isa_used: str
    num_threads: int
    galois_key_mib: float


@dataclass(frozen=True)
class PrimitiveTimings:
    rot_us: float
    hoisted_baby_rot_us: float
    decompose_us: float
    moddown_us: float
    conj_us: float
    hmult_us: float
    pmult_us: float
    add_us: float
    phase_m_us: float
    rescale_us: float
    dsq_us: float
    crossprod_b_us: float
    ntt_fwd_limb_us: float
    ntt_inv_limb_us: float

    def to_dict(self) -> dict[str, float]:
        return {
            "rot_us": self.rot_us,
            "hoisted_baby_rot_us": self.hoisted_baby_rot_us,
            "decompose_us": self.decompose_us,
            "moddown_us": self.moddown_us,
            "conj_us": self.conj_us,
            "hmult_us": self.hmult_us,
            "pmult_us": self.pmult_us,
            "add_us": self.add_us,
            "phase_m_us": self.phase_m_us,
            "rescale_us": self.rescale_us,
            "dsq_us": self.dsq_us,
            "crossprod_b_us": self.crossprod_b_us,
            "ntt_fwd_limb_us": self.ntt_fwd_limb_us,
            "ntt_inv_limb_us": self.ntt_inv_limb_us,
        }


@dataclass(frozen=True)
class OpCounters:
    rotations: int
    hoisted_rots: int
    decomposes: int
    conjugations: int
    hmults: int
    pmults: int
    phase_ms: int
    rescales: int
    adds: int

    def to_dict(self) -> dict[str, int]:
        return {
            "rotations": self.rotations,
            "hoisted_rots": self.hoisted_rots,
            "decomposes": self.decomposes,
            "conjugations": self.conjugations,
            "hmults": self.hmults,
            "pmults": self.pmults,
            "phase_ms": self.phase_ms,
            "rescales": self.rescales,
            "adds": self.adds,
        }


@dataclass(frozen=True)
class PlanInstruction:
    opcode: PlanOpcode
    arg0: int = -1
    arg1: int = -1
    param_i: int = 0
    param_f: float = 0.0


@dataclass(frozen=True)
class DecryptedRunResult:
    times_us: np.ndarray
    dec_re: np.ndarray
    dec_im: np.ndarray
    counters: OpCounters


@dataclass(frozen=True)
class ExportedRNSTables:
    ring_degree: int
    num_q: int
    num_p: int
    dnum: int
    max_level: int
    qs: np.ndarray
    q_inv_negs: np.ndarray
    r2_mod_qs: np.ndarray
    n_invs: np.ndarray
    n_inv_shoups: np.ndarray
    fwd_w: np.ndarray
    fwd_w_shoup: np.ndarray
    inv_w: np.ndarray
    inv_w_shoup: np.ndarray
    ntt_m1: np.ndarray
    ntt_m1_shoup: np.ndarray
    ntt_m2: np.ndarray
    ntt_m2_shoup: np.ndarray
    p_inv_mod_q: np.ndarray
    p_inv_mod_q_shoup: np.ndarray
    q_half_mod_j_top: np.ndarray
    q_inv_top: np.ndarray
    q_inv_shoup_top: np.ndarray
    digit_limbs: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class ExportedBaseConv:
    sr: int
    dr: int
    src_indices: np.ndarray
    dst_ext_indices: np.ndarray
    src_qs: np.ndarray
    src_inv_hat: np.ndarray
    src_inv_hat_shoup: np.ndarray
    inv_src_q: np.ndarray
    dst_qs: np.ndarray
    dst_q_inv_negs: np.ndarray
    hat_mod_dst_mont: np.ndarray
    m_mod_dst_mont: np.ndarray


@dataclass(frozen=True)
class ExportedSwitchKey:
    key_kind: int
    rot_step: int
    level: int
    dnum: int
    ext_limbs: int
    b_mont: np.ndarray
    a_mont: np.ndarray
    galois_perm: np.ndarray


@dataclass(frozen=True)
class RawCiphertext:
    level: int
    scale: float
    c0: np.ndarray
    c1: np.ndarray


def _counters_from_c(c: _SGOpCountersC) -> OpCounters:
    return OpCounters(
        rotations=int(c.rotations),
        hoisted_rots=int(c.hoisted_rots),
        decomposes=int(c.decomposes),
        conjugations=int(c.conjugations),
        hmults=int(c.hmults),
        pmults=int(c.pmults),
        phase_ms=int(c.phase_ms),
        rescales=int(c.rescales),
        adds=int(c.adds),
    )


def _as_c_f64(arr: np.ndarray) -> tuple[np.ndarray, Any]:
    c_arr = np.ascontiguousarray(arr, dtype=np.float64)
    return c_arr, c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class SlotGraphCKKSLib:
    """Typed ctypes loader for `build/slotgraph_ckks.dll`."""

    def __init__(self, dll_path: Path = DEFAULT_DLL_PATH) -> None:
        if not dll_path.is_file():
            raise FileNotFoundError(
                f"Missing native RNS-CKKS DLL at {dll_path}. Run scripts/build_cpp.ps1 first."
            )
        self.dll_path = dll_path
        lib = ctypes.CDLL(str(dll_path))
        self._lib = lib

        p_dbl = ctypes.POINTER(ctypes.c_double)
        p_i32 = ctypes.POINTER(ctypes.c_int32)
        p_u32 = ctypes.POINTER(ctypes.c_uint32)
        p_u64 = ctypes.POINTER(ctypes.c_uint64)

        lib.sg_cpu_has_avx512ifma.argtypes = []
        lib.sg_cpu_has_avx512ifma.restype = ctypes.c_int32

        lib.sg_verify_isa_parity.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64]
        lib.sg_verify_isa_parity.restype = ctypes.c_int64

        lib.sg_ctx_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64]
        lib.sg_ctx_create.restype = ctypes.c_void_p

        lib.sg_ctx_destroy.argtypes = [ctypes.c_void_p]
        lib.sg_ctx_destroy.restype = None

        lib.sg_ctx_ensure_rot_keys.argtypes = [ctypes.c_void_p, p_i32, ctypes.c_int32]
        lib.sg_ctx_ensure_rot_keys.restype = ctypes.c_int32

        lib.sg_ctx_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SGContextInfo)]
        lib.sg_ctx_get_info.restype = ctypes.c_int32

        lib.sg_bench_primitives.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(_SGPrimitiveTimings),
        ]
        lib.sg_bench_primitives.restype = ctypes.c_int32

        lib.sg_run_swiglu_mode.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            p_dbl,
            p_dbl,
            p_dbl,
            p_dbl,
            ctypes.c_int32,
            ctypes.c_uint64,
            p_dbl,
            p_dbl,
            p_dbl,
            ctypes.POINTER(_SGOpCountersC),
        ]
        lib.sg_run_swiglu_mode.restype = ctypes.c_int32

        lib.sg_run_evalmod.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            p_dbl,
            p_dbl,
            ctypes.c_int32,
            ctypes.c_uint64,
            p_dbl,
            p_dbl,
            p_dbl,
            ctypes.POINTER(_SGOpCountersC),
        ]
        lib.sg_run_evalmod.restype = ctypes.c_int32

        lib.sg_run_aespa_block.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            p_dbl,
            p_dbl,
            p_dbl,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_uint64,
            p_dbl,
            p_dbl,
            p_dbl,
            ctypes.POINTER(_SGOpCountersC),
        ]
        lib.sg_run_aespa_block.restype = ctypes.c_int32

        lib.sg_execute_plan.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            p_dbl,
            p_dbl,
            ctypes.c_int32,
            p_dbl,
            p_dbl,
            ctypes.c_int32,
            p_dbl,
            p_dbl,
            ctypes.c_int32,
            ctypes.POINTER(_SGPlanInstrC),
            ctypes.c_uint64,
            p_dbl,
            p_dbl,
            p_dbl,
            ctypes.POINTER(_SGOpCountersC),
        ]
        lib.sg_execute_plan.restype = ctypes.c_int32

        lib.sg_export_rns_tables.argtypes = [
            ctypes.c_void_p,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
            p_u32,
            p_u32,
        ]
        lib.sg_export_rns_tables.restype = ctypes.c_int32

        lib.sg_export_baseconv.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            p_u32,
            p_u32,
            p_u32,
            p_u32,
            p_u64,
            p_u64,
            p_u64,
            p_dbl,
            p_u64,
            p_u64,
            p_u64,
            p_u64,
        ]
        lib.sg_export_baseconv.restype = ctypes.c_int32

        lib.sg_export_switch_key.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            p_u64,
            p_u64,
            p_u32,
        ]
        lib.sg_export_switch_key.restype = ctypes.c_int32

        lib.sg_encrypt_raw_ct.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            p_dbl,
            p_dbl,
            ctypes.c_int32,
            ctypes.c_uint64,
            p_u64,
            p_u64,
            p_dbl,
        ]
        lib.sg_encrypt_raw_ct.restype = ctypes.c_int32

        lib.sg_decrypt_raw_ct.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_double,
            p_u64,
            p_u64,
            ctypes.c_int32,
            p_dbl,
            p_dbl,
        ]
        lib.sg_decrypt_raw_ct.restype = ctypes.c_int32

        lib.sg_cpu_reference_op.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            p_u64,
            p_u64,
            ctypes.c_double,
            p_u64,
            p_u64,
            ctypes.c_int32,
            p_u64,
            p_u64,
            p_i32,
            p_dbl,
        ]
        lib.sg_cpu_reference_op.restype = ctypes.c_int32

    def cpu_has_avx512ifma(self) -> bool:
        return bool(self._lib.sg_cpu_has_avx512ifma())

    def verify_isa_parity(self, log2_n: int = 10, num_limbs: int = 10000, seed: int = 20261215) -> int:
        rc = int(self._lib.sg_verify_isa_parity(int(log2_n), int(num_limbs), int(seed)))
        if rc < 0:
            raise RuntimeError(f"sg_verify_isa_parity failed with code {rc}")
        return rc

    def create_context(
        self,
        profile: ProfileId = ProfileId.CKKS_15_QWEN_TILE,
        isa: IsaMode = IsaMode.AUTO,
        num_threads: int = 1,
        seed: int = 20261215,
    ) -> CKKSRuntime:
        return CKKSRuntime(self, profile=profile, isa=isa, num_threads=num_threads, seed=seed)


class CKKSRuntime:
    """RAII context manager owning a live C++20 RNS-CKKS context & key-switching engine."""

    def __init__(
        self,
        lib: SlotGraphCKKSLib,
        *,
        profile: ProfileId = ProfileId.CKKS_15_QWEN_TILE,
        isa: IsaMode = IsaMode.AUTO,
        num_threads: int = 1,
        seed: int = 20261215,
    ) -> None:
        self._lib = lib
        handle = lib._lib.sg_ctx_create(int(profile), int(isa), int(num_threads), int(seed))
        if not handle:
            raise RuntimeError(f"Failed to create RNS-CKKS context (profile={profile.name})")
        self._handle: Any = handle

    def close(self) -> None:
        if self._handle:
            self._lib._lib.sg_ctx_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> CKKSRuntime:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def info(self) -> ContextInfo:
        raw = _SGContextInfo()
        rc = int(self._lib._lib.sg_ctx_get_info(self._handle, ctypes.byref(raw)))
        if rc != 0:
            raise RuntimeError(f"sg_ctx_get_info failed: {rc}")
        isa_str = "AVX512_IFMA" if int(raw.isa_used) == 2 else "SCALAR"
        return ContextInfo(
            ring_degree=int(raw.ring_degree),
            num_slots=int(raw.num_slots),
            max_level=int(raw.max_level),
            num_q=int(raw.num_q),
            num_p=int(raw.num_p),
            dnum=int(raw.dnum),
            log2_qp=int(raw.log2_qp),
            scale_bits=int(raw.scale_bits),
            security_bits=int(raw.security_bits),
            isa_used=isa_str,
            num_threads=int(raw.num_threads),
            galois_key_mib=float(raw.galois_key_bytes) / (1024.0 * 1024.0),
        )

    def ensure_rot_keys(self, steps: list[int] | tuple[int, ...]) -> None:
        if not steps:
            return
        arr = (ctypes.c_int32 * len(steps))(*[int(s) for s in steps])
        rc = int(self._lib._lib.sg_ctx_ensure_rot_keys(self._handle, arr, len(steps)))
        if rc != 0:
            raise RuntimeError(f"sg_ctx_ensure_rot_keys failed: {rc}")

    def bench_primitives(self, repeats: int = 7) -> PrimitiveTimings:
        raw = _SGPrimitiveTimings()
        rc = int(self._lib._lib.sg_bench_primitives(self._handle, int(repeats), ctypes.byref(raw)))
        if rc != 0:
            raise RuntimeError(f"sg_bench_primitives failed: {rc}")
        return PrimitiveTimings(
            rot_us=float(raw.rot_us),
            hoisted_baby_rot_us=float(raw.hoisted_baby_rot_us),
            decompose_us=float(raw.decompose_us),
            moddown_us=float(raw.moddown_us),
            conj_us=float(raw.conj_us),
            hmult_us=float(raw.hmult_us),
            pmult_us=float(raw.pmult_us),
            add_us=float(raw.add_us),
            phase_m_us=float(raw.phase_m_us),
            rescale_us=float(raw.rescale_us),
            dsq_us=float(raw.dsq_us),
            crossprod_b_us=float(raw.crossprod_b_us),
            ntt_fwd_limb_us=float(raw.ntt_fwd_limb_us),
            ntt_inv_limb_us=float(raw.ntt_inv_limb_us),
        )

    def run_swiglu(
        self,
        *,
        mode: SwiGLUMode,
        x1: np.ndarray,
        w_gate: np.ndarray,
        w_up: np.ndarray,
        x2: np.ndarray | None = None,
        repeats: int = 1,
        enc_seed: int = 10001,
    ) -> DecryptedRunResult:
        dim = int(x1.shape[0])
        _x1, p_x1 = _as_c_f64(x1)
        if x2 is not None:
            _x2, p_x2 = _as_c_f64(x2)
        else:
            _x2, p_x2 = None, ctypes.POINTER(ctypes.c_double)()
        _wg, p_wg = _as_c_f64(w_gate.reshape(-1))
        _wu, p_wu = _as_c_f64(w_up.reshape(-1))
        times, p_t = _as_c_f64(np.zeros(repeats, dtype=np.float64))
        dec_re, p_re = _as_c_f64(np.zeros(dim, dtype=np.float64))
        dec_im, p_im = _as_c_f64(np.zeros(dim, dtype=np.float64))
        cnt = _SGOpCountersC()

        rc = int(
            self._lib._lib.sg_run_swiglu_mode(
                self._handle,
                int(mode),
                dim,
                p_x1,
                p_x2,
                p_wg,
                p_wu,
                int(repeats),
                int(enc_seed),
                p_t,
                p_re,
                p_im,
                ctypes.byref(cnt),
            )
        )
        if rc != 0:
            raise RuntimeError(f"sg_run_swiglu_mode(mode={mode.name}) failed: {rc}")
        return DecryptedRunResult(
            times_us=times, dec_re=dec_re, dec_im=dec_im, counters=_counters_from_c(cnt)
        )

    def run_evalmod(
        self,
        *,
        dual_mode: bool,
        x1: np.ndarray,
        x2: np.ndarray,
        stages: int = 4,
        repeats: int = 1,
        enc_seed: int = 20001,
    ) -> DecryptedRunResult:
        dim = int(x1.shape[0])
        _x1, p_x1 = _as_c_f64(x1)
        _x2, p_x2 = _as_c_f64(x2)
        times, p_t = _as_c_f64(np.zeros(repeats, dtype=np.float64))
        y1, p_y1 = _as_c_f64(np.zeros(dim, dtype=np.float64))
        y2, p_y2 = _as_c_f64(np.zeros(dim, dtype=np.float64))
        cnt = _SGOpCountersC()

        rc = int(
            self._lib._lib.sg_run_evalmod(
                self._handle,
                1 if dual_mode else 0,
                int(stages),
                dim,
                p_x1,
                p_x2,
                int(repeats),
                int(enc_seed),
                p_t,
                p_y1,
                p_y2,
                ctypes.byref(cnt),
            )
        )
        if rc != 0:
            raise RuntimeError(f"sg_run_evalmod(dual={dual_mode}) failed: {rc}")
        return DecryptedRunResult(times_us=times, dec_re=y1, dec_im=y2, counters=_counters_from_c(cnt))

    def run_aespa_block(
        self,
        *,
        dual_mode: bool,
        img1: np.ndarray,
        img2: np.ndarray,
        conv_mat: np.ndarray,
        a2: float = 0.25,
        a1: float = 0.5,
        a0: float = 0.125,
        repeats: int = 1,
        enc_seed: int = 30001,
    ) -> DecryptedRunResult:
        dim = int(img1.shape[0])
        _i1, p_i1 = _as_c_f64(img1)
        _i2, p_i2 = _as_c_f64(img2)
        _cm, p_cm = _as_c_f64(conv_mat.reshape(-1))
        times, p_t = _as_c_f64(np.zeros(repeats, dtype=np.float64))
        y1, p_y1 = _as_c_f64(np.zeros(dim, dtype=np.float64))
        y2, p_y2 = _as_c_f64(np.zeros(dim, dtype=np.float64))
        cnt = _SGOpCountersC()

        rc = int(
            self._lib._lib.sg_run_aespa_block(
                self._handle,
                1 if dual_mode else 0,
                dim,
                p_i1,
                p_i2,
                p_cm,
                float(a2),
                float(a1),
                float(a0),
                int(repeats),
                int(enc_seed),
                p_t,
                p_y1,
                p_y2,
                ctypes.byref(cnt),
            )
        )
        if rc != 0:
            raise RuntimeError(f"sg_run_aespa_block(dual={dual_mode}) failed: {rc}")
        return DecryptedRunResult(times_us=times, dec_re=y1, dec_im=y2, counters=_counters_from_c(cnt))

    def execute_plan(
        self,
        *,
        dim: int,
        inputs_re: np.ndarray,
        instrs: list[PlanInstruction],
        inputs_im: np.ndarray | None = None,
        mats_2d_re: np.ndarray | None = None,
        mats_2d_im: np.ndarray | None = None,
        mats_3d_re: np.ndarray | None = None,
        mats_3d_im: np.ndarray | None = None,
        enc_seed: int = 40001,
    ) -> DecryptedRunResult:
        null_p = ctypes.POINTER(ctypes.c_double)()
        in_re_2d = np.atleast_2d(np.asarray(inputs_re, dtype=np.float64))
        num_inputs = int(in_re_2d.shape[0])
        _ire, p_ire = _as_c_f64(in_re_2d.reshape(-1))
        if inputs_im is not None:
            _iim, p_iim = _as_c_f64(np.atleast_2d(np.asarray(inputs_im, dtype=np.float64)).reshape(-1))
        else:
            _iim, p_iim = None, null_p

        num_2d = 0 if mats_2d_re is None else int(mats_2d_re.shape[0])
        if mats_2d_re is not None and num_2d > 0:
            _m2r, p_m2r = _as_c_f64(mats_2d_re.reshape(-1))
        else:
            _m2r, p_m2r = None, null_p
        if mats_2d_im is not None and num_2d > 0:
            _m2i, p_m2i = _as_c_f64(mats_2d_im.reshape(-1))
        else:
            _m2i, p_m2i = None, null_p

        num_3d = 0 if mats_3d_re is None else int(mats_3d_re.shape[0])
        if mats_3d_re is not None and num_3d > 0:
            _m3r, p_m3r = _as_c_f64(mats_3d_re.reshape(-1))
        else:
            _m3r, p_m3r = None, null_p
        if mats_3d_im is not None and num_3d > 0:
            _m3i, p_m3i = _as_c_f64(mats_3d_im.reshape(-1))
        else:
            _m3i, p_m3i = None, null_p

        c_prog = (_SGPlanInstrC * len(instrs))()
        for idx, ins in enumerate(instrs):
            c_prog[idx] = _SGPlanInstrC(
                opcode=int(ins.opcode),
                arg0=int(ins.arg0),
                arg1=int(ins.arg1),
                param_i=int(ins.param_i),
                param_f=float(ins.param_f),
            )

        dec_re, p_re = _as_c_f64(np.zeros(dim, dtype=np.float64))
        dec_im, p_im = _as_c_f64(np.zeros(dim, dtype=np.float64))
        elapsed = ctypes.c_double(0.0)
        cnt = _SGOpCountersC()

        rc = int(
            self._lib._lib.sg_execute_plan(
                self._handle,
                int(dim),
                num_inputs,
                p_ire,
                p_iim,
                num_2d,
                p_m2r,
                p_m2i,
                num_3d,
                p_m3r,
                p_m3i,
                len(instrs),
                c_prog,
                int(enc_seed),
                p_re,
                p_im,
                ctypes.byref(elapsed),
                ctypes.byref(cnt),
            )
        )
        if rc != 0:
            raise RuntimeError(f"sg_execute_plan failed: {rc}")
        return DecryptedRunResult(
            times_us=np.array([float(elapsed.value)], dtype=np.float64),
            dec_re=dec_re,
            dec_im=dec_im,
            counters=_counters_from_c(cnt),
        )

    def export_rns_tables(self) -> ExportedRNSTables:
        """Export exact C++ primes, Harvey twiddles, Phase-M NTTs, and rescale tables for GPU."""
        inf = self.info()
        n = inf.ring_degree
        nq = inf.num_q
        np_ = inf.num_p
        tot = nq + np_
        max_lv = inf.max_level
        dnum = inf.dnum

        def _u64(shape: tuple[int, ...]) -> tuple[np.ndarray, Any]:
            arr = np.zeros(shape, dtype=np.uint64)
            return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))

        def _u32(shape: tuple[int, ...]) -> tuple[np.ndarray, Any]:
            arr = np.zeros(shape, dtype=np.uint32)
            return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))

        qs, p_qs = _u64((tot,))
        q_inv_negs, p_qi = _u64((tot,))
        r2_mod_qs, p_r2 = _u64((tot,))
        n_invs, p_ni = _u64((tot,))
        n_inv_shoups, p_nis = _u64((tot,))
        fwd_w, p_fw = _u64((tot, n))
        fwd_w_shoup, p_fws = _u64((tot, n))
        inv_w, p_iw = _u64((tot, n))
        inv_w_shoup, p_iws = _u64((tot, n))
        ntt_m1, p_m1 = _u64((nq, n))
        ntt_m1_shoup, p_m1s = _u64((nq, n))
        ntt_m2, p_m2 = _u64((nq, n))
        ntt_m2_shoup, p_m2s = _u64((nq, n))
        p_inv_mod_q, p_pinv = _u64((nq,))
        p_inv_mod_q_shoup, p_pinvs = _u64((nq,))
        q_half_mod_j_top, p_qhalf = _u64((max_lv,))
        q_inv_top, p_qinv = _u64((max_lv,))
        q_inv_shoup_top, p_qinvs = _u64((max_lv,))
        digit_counts, p_dc = _u32((dnum,))
        digit_flat, p_df = _u32((nq,))

        rc = int(
            self._lib._lib.sg_export_rns_tables(
                self._handle,
                p_qs,
                p_qi,
                p_r2,
                p_ni,
                p_nis,
                p_fw,
                p_fws,
                p_iw,
                p_iws,
                p_m1,
                p_m1s,
                p_m2,
                p_m2s,
                p_pinv,
                p_pinvs,
                p_qhalf,
                p_qinv,
                p_qinvs,
                p_dc,
                p_df,
            )
        )
        if rc != 0:
            raise RuntimeError(f"sg_export_rns_tables failed: {rc}")

        digits: list[tuple[int, ...]] = []
        pos = 0
        for c in digit_counts.tolist():
            digits.append(tuple(int(x) for x in digit_flat[pos : pos + int(c)].tolist()))
            pos += int(c)

        return ExportedRNSTables(
            ring_degree=n,
            num_q=nq,
            num_p=np_,
            dnum=dnum,
            max_level=max_lv,
            qs=qs,
            q_inv_negs=q_inv_negs,
            r2_mod_qs=r2_mod_qs,
            n_invs=n_invs,
            n_inv_shoups=n_inv_shoups,
            fwd_w=fwd_w,
            fwd_w_shoup=fwd_w_shoup,
            inv_w=inv_w,
            inv_w_shoup=inv_w_shoup,
            ntt_m1=ntt_m1,
            ntt_m1_shoup=ntt_m1_shoup,
            ntt_m2=ntt_m2,
            ntt_m2_shoup=ntt_m2_shoup,
            p_inv_mod_q=p_inv_mod_q,
            p_inv_mod_q_shoup=p_inv_mod_q_shoup,
            q_half_mod_j_top=q_half_mod_j_top,
            q_inv_top=q_inv_top,
            q_inv_shoup_top=q_inv_shoup_top,
            digit_limbs=tuple(digits),
        )

    def export_baseconv(self, *, kind: int, digit_idx: int = 0, level: int = -1) -> ExportedBaseConv:
        """Export HPS BaseConvPlan (`kind=0` ModUp for digit, `kind=1` ModDown P -> Q)."""
        sr_c = ctypes.c_uint32(0)
        dr_c = ctypes.c_uint32(0)
        null_u32 = ctypes.POINTER(ctypes.c_uint32)()
        null_u64 = ctypes.POINTER(ctypes.c_uint64)()
        null_dbl = ctypes.POINTER(ctypes.c_double)()
        rc = int(
            self._lib._lib.sg_export_baseconv(
                self._handle,
                int(kind),
                int(digit_idx),
                int(level),
                ctypes.byref(sr_c),
                ctypes.byref(dr_c),
                null_u32,
                null_u32,
                null_u64,
                null_u64,
                null_u64,
                null_dbl,
                null_u64,
                null_u64,
                null_u64,
                null_u64,
            )
        )
        if rc != 0:
            raise RuntimeError(f"sg_export_baseconv size query failed: {rc}")
        sr, dr = int(sr_c.value), int(dr_c.value)
        src_idx = np.zeros(sr, dtype=np.uint32)
        dst_idx = np.zeros(dr, dtype=np.uint32)
        src_qs = np.zeros(sr, dtype=np.uint64)
        src_ih = np.zeros(sr, dtype=np.uint64)
        src_ihs = np.zeros(sr, dtype=np.uint64)
        inv_sq = np.zeros(sr, dtype=np.float64)
        dst_qs = np.zeros(dr, dtype=np.uint64)
        dst_qin = np.zeros(dr, dtype=np.uint64)
        hat_m = np.zeros((sr, dr), dtype=np.uint64)
        m_m = np.zeros(dr, dtype=np.uint64)

        rc = int(
            self._lib._lib.sg_export_baseconv(
                self._handle,
                int(kind),
                int(digit_idx),
                int(level),
                ctypes.byref(sr_c),
                ctypes.byref(dr_c),
                src_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                dst_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                src_qs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                src_ih.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                src_ihs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                inv_sq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                dst_qs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                dst_qin.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                hat_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                m_m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"sg_export_baseconv failed: {rc}")
        return ExportedBaseConv(
            sr=sr,
            dr=dr,
            src_indices=src_idx,
            dst_ext_indices=dst_idx,
            src_qs=src_qs,
            src_inv_hat=src_ih,
            src_inv_hat_shoup=src_ihs,
            inv_src_q=inv_sq,
            dst_qs=dst_qs,
            dst_q_inv_negs=dst_qin,
            hat_mod_dst_mont=hat_m,
            m_mod_dst_mont=m_m,
        )

    def export_switch_key(self, *, key_kind: int, rot_step: int = 0, level: int = -1) -> ExportedSwitchKey:
        """Export switching key (`0=relin`, `1=conj`, `2=rot`) and NTT Galois permutation."""
        inf = self.info()
        lv = inf.max_level if level < 0 else level
        ext_limbs = (lv + 1) + inf.num_p
        n = inf.ring_degree
        b_mont = np.zeros((inf.dnum, ext_limbs, n), dtype=np.uint64)
        a_mont = np.zeros((inf.dnum, ext_limbs, n), dtype=np.uint64)
        perm = np.zeros(n, dtype=np.uint32)
        rc = int(
            self._lib._lib.sg_export_switch_key(
                self._handle,
                int(key_kind),
                int(rot_step),
                int(lv),
                b_mont.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                a_mont.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                perm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"sg_export_switch_key failed: {rc}")
        return ExportedSwitchKey(
            key_kind=key_kind,
            rot_step=rot_step,
            level=lv,
            dnum=inf.dnum,
            ext_limbs=ext_limbs,
            b_mont=b_mont,
            a_mont=a_mont,
            galois_perm=perm,
        )

    def encrypt_raw_ct(
        self,
        re_in: np.ndarray,
        im_in: np.ndarray | None = None,
        *,
        level: int = -1,
        seed: int = 4242,
    ) -> RawCiphertext:
        """Encrypt slots into raw NTT RNS limbs `(c0, c1)` using the real RLWE secret key."""
        inf = self.info()
        lv = inf.max_level if level < 0 else level
        re_arr, p_re = _as_c_f64(re_in)
        if im_in is not None:
            _im, p_im = _as_c_f64(im_in)
        else:
            _im, p_im = None, ctypes.POINTER(ctypes.c_double)()
        c0 = np.zeros((lv + 1, inf.ring_degree), dtype=np.uint64)
        c1 = np.zeros((lv + 1, inf.ring_degree), dtype=np.uint64)
        scale = ctypes.c_double(0.0)
        rc = int(
            self._lib._lib.sg_encrypt_raw_ct(
                self._handle,
                int(re_arr.shape[0]),
                p_re,
                p_im,
                int(lv),
                int(seed),
                c0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                c1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.byref(scale),
            )
        )
        if rc != 0:
            raise RuntimeError(f"sg_encrypt_raw_ct failed: {rc}")
        return RawCiphertext(level=lv, scale=float(scale.value), c0=c0, c1=c1)

    def decrypt_raw_ct(self, ct: RawCiphertext, dim: int) -> tuple[np.ndarray, np.ndarray]:
        """Decrypt raw NTT RNS limbs `(c0, c1)` with the live RLWE secret key."""
        c0 = np.ascontiguousarray(ct.c0, dtype=np.uint64)
        c1 = np.ascontiguousarray(ct.c1, dtype=np.uint64)
        out_re = np.zeros(dim, dtype=np.float64)
        out_im = np.zeros(dim, dtype=np.float64)
        rc = int(
            self._lib._lib.sg_decrypt_raw_ct(
                self._handle,
                int(ct.level),
                float(ct.scale),
                c0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                c1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                int(dim),
                out_re.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_im.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        if rc != 0:
            raise RuntimeError(f"sg_decrypt_raw_ct failed: {rc}")
        return out_re, out_im

    def cpu_reference_op(
        self,
        op_kind: int,
        ct_a: RawCiphertext,
        ct_b: RawCiphertext | None = None,
        *,
        rot_step: int = 1,
    ) -> RawCiphertext:
        """Run exact C++ AVX-512IFMA RLWE op (`0=ROT`, `1=CONJ`, `2=HMULT`, `3=DSQ`, `4=XPROD_B`)."""
        inf = self.info()
        a0 = np.ascontiguousarray(ct_a.c0, dtype=np.uint64)
        a1 = np.ascontiguousarray(ct_a.c1, dtype=np.uint64)
        if ct_b is not None:
            b0 = np.ascontiguousarray(ct_b.c0, dtype=np.uint64)
            b1 = np.ascontiguousarray(ct_b.c1, dtype=np.uint64)
            p_b0 = b0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
            p_b1 = b1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
            scale_b = float(ct_b.scale)
        else:
            b0 = b1 = None
            p_b0 = p_b1 = ctypes.POINTER(ctypes.c_uint64)()
            scale_b = 0.0
        out_c0 = np.zeros((ct_a.level + 1, inf.ring_degree), dtype=np.uint64)
        out_c1 = np.zeros((ct_a.level + 1, inf.ring_degree), dtype=np.uint64)
        out_lv = ctypes.c_int32(0)
        out_sc = ctypes.c_double(0.0)
        rc = int(
            self._lib._lib.sg_cpu_reference_op(
                self._handle,
                int(op_kind),
                int(ct_a.level),
                float(ct_a.scale),
                a0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                a1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                scale_b,
                p_b0,
                p_b1,
                int(rot_step),
                out_c0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                out_c1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.byref(out_lv),
                ctypes.byref(out_sc),
            )
        )
        if rc != 0:
            raise RuntimeError(f"sg_cpu_reference_op failed: {rc}")
        lv_final = int(out_lv.value)
        return RawCiphertext(
            level=lv_final,
            scale=float(out_sc.value),
            c0=out_c0[: lv_final + 1].copy(),
            c1=out_c1[: lv_final + 1].copy(),
        )


def compile_extraction_to_plan(
    extraction: ExtractionResult,
    *,
    matrix_2d_slots: dict[int, int] | None = None,
    matrix_3d_slots: dict[int, int] | None = None,
    const_values: dict[int, float] | None = None,
) -> list[PlanInstruction]:
    """Lower a verified ILP/CP-SAT `ExtractionResult` DAG directly into C++ `PlanExecutor` opcodes.

    Respects `extraction.topo_order` so every child e-class is materialized before its parent
    and shared e-classes (such as a single `Conj(z)` feeding both `DSq` and `CrossProdB`) are
    evaluated strictly ONCE on real RLWE ciphertexts (Branch 6).
    """
    m2d = matrix_2d_slots or {}
    m3d = matrix_3d_slots or {}
    cvals = const_values or {}

    ordered_cids = sorted(
        extraction.selected_nodes.keys(), key=lambda cid: extraction.topo_order.get(cid, cid)
    )
    cid_to_reg: dict[int, int] = {}
    instrs: list[PlanInstruction] = []
    next_input = 0

    def emit(ins: PlanInstruction) -> int:
        pc = len(instrs)
        instrs.append(ins)
        return pc

    for cid in ordered_cids:
        en = extraction.selected_nodes[cid]
        op = en.op
        ct_children = [ch for ch in en.children if ch in cid_to_reg]

        if op in {"InputReal", "InputComplex"}:
            cid_to_reg[cid] = emit(PlanInstruction(PlanOpcode.INPUT, arg0=next_input))
            next_input += 1
        elif op in {"Weight", "Const", "RotStep", "LayoutTag", "GroupTok", "PairWeights"}:
            continue
        elif op == "Add":
            cid_to_reg[cid] = emit(
                PlanInstruction(
                    PlanOpcode.ADD, arg0=cid_to_reg[ct_children[0]], arg1=cid_to_reg[ct_children[1]]
                )
            )
        elif op == "Sub":
            cid_to_reg[cid] = emit(
                PlanInstruction(
                    PlanOpcode.SUB, arg0=cid_to_reg[ct_children[0]], arg1=cid_to_reg[ct_children[1]]
                )
            )
        elif op == "Neg":
            cid_to_reg[cid] = emit(PlanInstruction(PlanOpcode.NEG, arg0=cid_to_reg[ct_children[0]]))
        elif op == "Conj":
            cid_to_reg[cid] = emit(PlanInstruction(PlanOpcode.CONJ, arg0=cid_to_reg[ct_children[0]]))
        elif op in {"RotEven", "RotOdd"}:
            step = en.rot_keys[0] if en.rot_keys else (1 if op == "RotOdd" else 2)
            cid_to_reg[cid] = emit(
                PlanInstruction(PlanOpcode.ROT, arg0=cid_to_reg[ct_children[0]], param_i=step)
            )
        elif op == "PhaseM":
            cid_to_reg[cid] = emit(
                PlanInstruction(PlanOpcode.PHASE_M, arg0=cid_to_reg[ct_children[0]], param_i=1)
            )
        elif op == "PhaseM3":
            cid_to_reg[cid] = emit(
                PlanInstruction(PlanOpcode.PHASE_M, arg0=cid_to_reg[ct_children[0]], param_i=3)
            )
        elif op == "AddDualConst":
            cid_to_reg[cid] = emit(
                PlanInstruction(
                    PlanOpcode.ADD_DUAL_CONST, arg0=cid_to_reg[ct_children[0]], param_f=cvals.get(cid, 0.5)
                )
            )
        elif op == "AddDualConstConj":
            cid_to_reg[cid] = emit(
                PlanInstruction(
                    PlanOpcode.ADD_DUAL_CONST_CONJ,
                    arg0=cid_to_reg[ct_children[0]],
                    param_f=cvals.get(cid, 0.5),
                )
            )
        elif op == "DSq":
            cid_to_reg[cid] = emit(
                PlanInstruction(
                    PlanOpcode.DSQ, arg0=cid_to_reg[ct_children[0]], arg1=cid_to_reg[ct_children[1]]
                )
            )
        elif op == "CrossProdA":
            cid_to_reg[cid] = emit(PlanInstruction(PlanOpcode.CROSSPROD_A, arg0=cid_to_reg[ct_children[0]]))
        elif op == "CrossProdB":
            cid_to_reg[cid] = emit(
                PlanInstruction(
                    PlanOpcode.CROSSPROD_B, arg0=cid_to_reg[ct_children[0]], arg1=cid_to_reg[ct_children[1]]
                )
            )
        elif op in {"BSGS2D", "BSGS2DComplex", "MatVec", "MatVecComplex"}:
            cid_to_reg[cid] = emit(
                PlanInstruction(PlanOpcode.BSGS2D, arg0=cid_to_reg[ct_children[0]], param_i=m2d.get(cid, 0))
            )
        elif op in {"THBSGS3D", "THBSGS3DComplex"}:
            cid_to_reg[cid] = emit(
                PlanInstruction(PlanOpcode.THBSGS3D, arg0=cid_to_reg[ct_children[0]], param_i=m3d.get(cid, 0))
            )
        elif op == "Pair":
            cid_to_reg[cid] = emit(
                PlanInstruction(
                    PlanOpcode.PAIR_REAL_IMAG,
                    arg0=cid_to_reg[ct_children[0]],
                    arg1=cid_to_reg[ct_children[1]],
                )
            )
        elif op == "EvalModDualStep":
            cid_to_reg[cid] = emit(
                PlanInstruction(PlanOpcode.EVALMOD_DUAL_4, arg0=cid_to_reg[ct_children[0]], param_i=1)
            )
        else:
            # Pass-through / composite macro nodes fall back to first ciphertext child.
            if ct_children:
                cid_to_reg[cid] = cid_to_reg[ct_children[0]]

    return instrs
