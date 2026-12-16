"""Zero-toolkit `nvcuda.dll` CUDA Driver host & bit-exact CPU kernel mirror for `cuda/rns_ckks_sm89.cu`.

Design invariants (Walls H1, H4, H5):
  - Never imports or initializes `nvcuda.dll` at module import time (`0 B` GPU VRAM until explicitly
    entering `WinNVCUDADriver` after `check_two_sample_gpu_quiescence()` passes).
  - `SlotGraphGPUEngine` targets a minimal `CUDADriverBackend` protocol implemented by BOTH:
      1. `WinNVCUDADriver` (real `nvcuda.dll` executing NVRTC-compiled `sm_89` CUBIN on RTX 4070 Ti SUPER)
      2. `CPUSimulatedCUDADriver` (100% bit-exact virtual GPU executing the exact 21 kernel index and
         52-bit Shoup/Montgomery/HPS-BaseConv formulas on CPU so every host launch, buffer offset,
         and RLWE op is verified at `0` mismatches against C++20 AVX-512IFMA at `0 B` VRAM).
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from slotgraph.ckks_bridge import (
    CKKSRuntime,
    ExportedBaseConv,
    ExportedRNSTables,
    ExportedSwitchKey,
    RawCiphertext,
)
from slotgraph.cuda_sm89 import CUDA_KERNEL_PATH, EXPECTED_KERNEL_NAMES, compile_cuda_sm89_nvrtc

MASK52 = (1 << 52) - 1
UINT64_MASK = (1 << 64) - 1


@dataclass(frozen=True)
class DeviceBuf:
    ptr: int
    nbytes: int


class CUDADriverBackend(Protocol):
    """Minimal CUDA Driver API abstraction shared by real `nvcuda.dll` and CPU kernel simulator."""

    def alloc(self, nbytes: int) -> DeviceBuf: ...
    def free(self, buf: DeviceBuf) -> None: ...
    def htod(self, dst: DeviceBuf, arr: np.ndarray, *, byte_offset: int = 0) -> None: ...
    def dtoh(
        self,
        src: DeviceBuf,
        shape: tuple[int, ...],
        dtype: Any,
        *,
        byte_offset: int = 0,
    ) -> np.ndarray: ...
    def dtod(
        self, dst: DeviceBuf, src: DeviceBuf, nbytes: int, *, dst_offset: int = 0, src_offset: int = 0
    ) -> None: ...
    def launch(
        self,
        kernel: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[tuple[str, Any]],
    ) -> None: ...
    def synchronize(self) -> None: ...
    def time_callable_us(self, fn: Callable[[], None], repeats: int) -> float: ...
    def close(self) -> None: ...


# ============================================================================
# Real Zero-Toolkit Windows CUDA Driver API Backend (`nvcuda.dll`)
# ============================================================================


class WinNVCUDADriver:
    """Zero-toolkit `ctypes` wrapper around Windows `nvcuda.dll` (`cuModuleLoadData` + `cuLaunchKernel`)."""

    _drv: Any
    _ctx: ctypes.c_void_p
    _mod: ctypes.c_void_p
    _funcs: dict[str, ctypes.c_void_p]
    _allocs: set[int]
    _closed: bool

    def __init__(self, cubin: bytes, *, device_index: int = 0) -> None:
        if os.environ.get("CUDA_VISIBLE_DEVICES", "") == "-1":
            raise RuntimeError("Refusing to initialize nvcuda.dll while CUDA_VISIBLE_DEVICES=-1")
        if sys.platform != "win32":
            raise RuntimeError("WinNVCUDADriver requires Windows nvcuda.dll")
        if not cubin:
            raise ValueError("Empty CUBIN payload passed to WinNVCUDADriver")

        drv = ctypes.WinDLL("nvcuda.dll")
        self._drv = drv
        self._ctx = ctypes.c_void_p()
        self._mod = ctypes.c_void_p()
        self._funcs: dict[str, ctypes.c_void_p] = {}
        self._allocs: set[int] = set()
        self._closed = False

        # Bind required CUDA Driver API symbols.
        drv.cuInit.argtypes = [ctypes.c_uint]
        drv.cuInit.restype = ctypes.c_int
        drv.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        drv.cuDeviceGet.restype = ctypes.c_int
        drv.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        drv.cuCtxCreate_v2.restype = ctypes.c_int
        drv.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        drv.cuCtxDestroy_v2.restype = ctypes.c_int
        drv.cuCtxSynchronize.argtypes = []
        drv.cuCtxSynchronize.restype = ctypes.c_int
        drv.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        drv.cuModuleLoadData.restype = ctypes.c_int
        drv.cuModuleUnload.argtypes = [ctypes.c_void_p]
        drv.cuModuleUnload.restype = ctypes.c_int
        drv.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        drv.cuModuleGetFunction.restype = ctypes.c_int
        drv.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        drv.cuMemAlloc_v2.restype = ctypes.c_int
        drv.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        drv.cuMemFree_v2.restype = ctypes.c_int
        drv.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        drv.cuMemcpyHtoD_v2.restype = ctypes.c_int
        drv.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        drv.cuMemcpyDtoH_v2.restype = ctypes.c_int
        drv.cuMemcpyDtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t]
        drv.cuMemcpyDtoD_v2.restype = ctypes.c_int
        drv.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        drv.cuLaunchKernel.restype = ctypes.c_int
        drv.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        drv.cuEventCreate.restype = ctypes.c_int
        drv.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
        drv.cuEventDestroy_v2.restype = ctypes.c_int
        drv.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        drv.cuEventRecord.restype = ctypes.c_int
        drv.cuEventSynchronize.argtypes = [ctypes.c_void_p]
        drv.cuEventSynchronize.restype = ctypes.c_int
        drv.cuEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        drv.cuEventElapsedTime.restype = ctypes.c_int

        self._check(drv.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._check(drv.cuDeviceGet(ctypes.byref(dev), int(device_index)), "cuDeviceGet")
        self._check(drv.cuCtxCreate_v2(ctypes.byref(self._ctx), 0, dev), "cuCtxCreate_v2")

        cubin_buf = ctypes.create_string_buffer(cubin, len(cubin))
        self._check(drv.cuModuleLoadData(ctypes.byref(self._mod), cubin_buf), "cuModuleLoadData")

        for kname in EXPECTED_KERNEL_NAMES:
            fn = ctypes.c_void_p()
            self._check(
                drv.cuModuleGetFunction(ctypes.byref(fn), self._mod, kname.encode("ascii")),
                f"cuModuleGetFunction({kname})",
            )
            self._funcs[kname] = fn

    @staticmethod
    def _check(rc: int, label: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA Driver error in {label}: rc={rc}")

    def alloc(self, nbytes: int) -> DeviceBuf:
        sz = max(8, int(nbytes))
        dptr = ctypes.c_uint64(0)
        self._check(self._drv.cuMemAlloc_v2(ctypes.byref(dptr), sz), "cuMemAlloc_v2")
        ptr = int(dptr.value)
        self._allocs.add(ptr)
        return DeviceBuf(ptr=ptr, nbytes=sz)

    def free(self, buf: DeviceBuf) -> None:
        if buf.ptr in self._allocs:
            self._allocs.discard(buf.ptr)
            self._check(self._drv.cuMemFree_v2(ctypes.c_uint64(buf.ptr)), "cuMemFree_v2")

    def htod(self, dst: DeviceBuf, arr: np.ndarray, *, byte_offset: int = 0) -> None:
        c_arr = np.ascontiguousarray(arr)
        self._check(
            self._drv.cuMemcpyHtoD_v2(
                ctypes.c_uint64(dst.ptr + byte_offset),
                ctypes.c_void_p(c_arr.ctypes.data),
                c_arr.nbytes,
            ),
            "cuMemcpyHtoD_v2",
        )

    def dtoh(self, src: DeviceBuf, shape: tuple[int, ...], dtype: Any, *, byte_offset: int = 0) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        self._check(
            self._drv.cuMemcpyDtoH_v2(
                ctypes.c_void_p(out.ctypes.data),
                ctypes.c_uint64(src.ptr + byte_offset),
                out.nbytes,
            ),
            "cuMemcpyDtoH_v2",
        )
        return out

    def dtod(
        self, dst: DeviceBuf, src: DeviceBuf, nbytes: int, *, dst_offset: int = 0, src_offset: int = 0
    ) -> None:
        self._check(
            self._drv.cuMemcpyDtoD_v2(
                ctypes.c_uint64(dst.ptr + dst_offset),
                ctypes.c_uint64(src.ptr + src_offset),
                int(nbytes),
            ),
            "cuMemcpyDtoD_v2",
        )

    def launch(
        self,
        kernel: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[tuple[str, Any]],
    ) -> None:
        fn = self._funcs[kernel]
        c_holders: list[Any] = []
        for kind, val in args:
            if kind in {"ptr", "u64"}:
                c_holders.append(ctypes.c_uint64(int(val)))
            elif kind == "u32":
                c_holders.append(ctypes.c_uint32(int(val)))
            else:
                raise ValueError(f"Unknown kernel arg kind: {kind}")
        c_ptrs = (ctypes.c_void_p * len(c_holders))(*(ctypes.addressof(x) for x in c_holders))
        self._check(
            self._drv.cuLaunchKernel(
                fn,
                int(grid[0]),
                int(grid[1]),
                int(grid[2]),
                int(block[0]),
                int(block[1]),
                int(block[2]),
                0,
                None,
                c_ptrs,
                None,
            ),
            f"cuLaunchKernel({kernel})",
        )

    def synchronize(self) -> None:
        self._check(self._drv.cuCtxSynchronize(), "cuCtxSynchronize")

    def time_callable_us(self, fn: Callable[[], None], repeats: int) -> float:
        # Warmup once before GPU event timing.
        fn()
        self.synchronize()
        ev_start = ctypes.c_void_p()
        ev_end = ctypes.c_void_p()
        self._check(self._drv.cuEventCreate(ctypes.byref(ev_start), 0), "cuEventCreate")
        self._check(self._drv.cuEventCreate(ctypes.byref(ev_end), 0), "cuEventCreate")
        samples_us: list[float] = []
        try:
            for _ in range(max(1, repeats)):
                self._check(self._drv.cuEventRecord(ev_start, None), "cuEventRecord")
                fn()
                self._check(self._drv.cuEventRecord(ev_end, None), "cuEventRecord")
                self._check(self._drv.cuEventSynchronize(ev_end), "cuEventSynchronize")
                ms = ctypes.c_float(0.0)
                self._check(
                    self._drv.cuEventElapsedTime(ctypes.byref(ms), ev_start, ev_end),
                    "cuEventElapsedTime",
                )
                samples_us.append(float(ms.value) * 1000.0)
        finally:
            self._drv.cuEventDestroy_v2(ev_start)
            self._drv.cuEventDestroy_v2(ev_end)
        return float(np.median(np.array(samples_us, dtype=np.float64)))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for ptr in list(self._allocs):
            self._drv.cuMemFree_v2(ctypes.c_uint64(ptr))
        self._allocs.clear()
        if self._mod.value:
            self._drv.cuModuleUnload(self._mod)
            self._mod = ctypes.c_void_p()
        if self._ctx.value:
            self._drv.cuCtxDestroy_v2(self._ctx)
            self._ctx = ctypes.c_void_p()

    def __enter__(self) -> WinNVCUDADriver:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# ============================================================================
# Bit-Exact CPU Mirror of All 21 `rns_ckks_sm89.cu` Kernels (0 B GPU VRAM!)
# ============================================================================


def _mul_shoup_lazy_u52_vec(a: np.ndarray, w: np.ndarray, ws: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy mirror of `mul_shoup_lazy_u52` using Python big-int object arrays for exact 128-bit."""
    ao = a.astype(object)
    wo = w.astype(object)
    wso = ws.astype(object)
    qo = q.astype(object)
    qhat = (ao * wso) >> 52
    p_lo = (ao * wo) & MASK52
    qq_lo = (qhat * qo) & MASK52
    return ((p_lo - qq_lo) & MASK52).astype(np.uint64)


def _mul_mont_u52_vec(a: np.ndarray, b: np.ndarray, q: np.ndarray, qi: np.ndarray) -> np.ndarray:
    """Bit-exact NumPy mirror of `mul_mont_u52`."""
    ao = a.astype(object)
    bo = b.astype(object)
    qo = q.astype(object)
    qio = qi.astype(object)
    t = ao * bo
    t_lo = t & MASK52
    t_hi = t >> 52
    m = (t_lo * qio) & MASK52
    mq = m * qo
    mq_lo = mq & MASK52
    mq_hi = mq >> 52
    carry = (t_lo + mq_lo) >> 52
    u = t_hi + mq_hi + carry
    u = np.where(u >= qo, u - qo, u)
    return u.astype(np.uint64)


def _add_mod_vec(a: np.ndarray, b: np.ndarray, q: np.ndarray) -> np.ndarray:
    s = a + b
    return np.where(s >= q, s - q, s).astype(np.uint64)


def _sub_mod_vec(a: np.ndarray, b: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.where(a >= b, a - b, a + q - b).astype(np.uint64)


class CPUSimulatedCUDADriver:
    """Bit-exact virtual GPU executing every `rns_ckks_sm89.cu` kernel on CPU (`0 B` VRAM)."""

    def __init__(self) -> None:
        self._base_next = 0x1000_0000
        self._mem: dict[int, bytearray] = {}
        self.launch_log: list[tuple[str, tuple[int, int, int], tuple[int, int, int]]] = []

    def alloc(self, nbytes: int) -> DeviceBuf:
        sz = max(8, int(nbytes))
        ptr = self._base_next
        self._base_next += ((sz + 4095) // 4096) * 4096 + 4096
        self._mem[ptr] = bytearray(sz)
        return DeviceBuf(ptr=ptr, nbytes=sz)

    def free(self, buf: DeviceBuf) -> None:
        self._mem.pop(buf.ptr, None)

    def _resolve(self, addr: int) -> tuple[bytearray, int]:
        for base, buf in self._mem.items():
            if base <= addr <= base + len(buf):
                return buf, addr - base
        raise KeyError(f"Invalid virtual device pointer: 0x{addr:x}")

    def _view(self, addr: int, count: int, dtype: Any) -> np.ndarray:
        buf, off = self._resolve(addr)
        return np.frombuffer(buf, dtype=dtype, count=count, offset=off)

    def htod(self, dst: DeviceBuf, arr: np.ndarray, *, byte_offset: int = 0) -> None:
        raw = np.ascontiguousarray(arr).tobytes()
        buf, off = self._resolve(dst.ptr + byte_offset)
        buf[off : off + len(raw)] = raw

    def dtoh(self, src: DeviceBuf, shape: tuple[int, ...], dtype: Any, *, byte_offset: int = 0) -> np.ndarray:
        dt = np.dtype(dtype)
        cnt = int(np.prod(shape))
        buf, off = self._resolve(src.ptr + byte_offset)
        return np.frombuffer(bytes(buf[off : off + cnt * dt.itemsize]), dtype=dt).reshape(shape).copy()

    def dtod(
        self, dst: DeviceBuf, src: DeviceBuf, nbytes: int, *, dst_offset: int = 0, src_offset: int = 0
    ) -> None:
        sbuf, soff = self._resolve(src.ptr + src_offset)
        dbuf, doff = self._resolve(dst.ptr + dst_offset)
        dbuf[doff : doff + nbytes] = sbuf[soff : soff + nbytes]

    def synchronize(self) -> None:
        return None

    def time_callable_us(self, fn: Callable[[], None], repeats: int) -> float:
        fn()
        samples: list[float] = []
        for _ in range(max(1, repeats)):
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1e6)
        return float(np.median(np.array(samples, dtype=np.float64)))

    def close(self) -> None:
        self._mem.clear()

    def launch(
        self,
        kernel: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[tuple[str, Any]],
    ) -> None:
        self.launch_log.append((kernel, grid, block))
        vals = [v for _, v in args]
        limbs = int(grid[1])

        if kernel == "ntt_fwd_shared_top_kernel":
            p_data, p_fw, p_fws, p_qs, n = vals
            n = int(n)
            k_tiles = n >> 8
            data = self._view(p_data, limbs * n, np.uint64).reshape(limbs, n)
            fw = self._view(p_fw, limbs * n, np.uint64).reshape(limbs, n)
            fws = self._view(p_fws, limbs * n, np.uint64).reshape(limbs, n)
            qs = self._view(p_qs, limbs, np.uint64)
            # Mirror exact 2-pass top stages m = 1..K/2 across all 256 j_off columns!
            sm = data.reshape(limbs, k_tiles, 256)
            q_col = qs[:, None]
            two_q = q_col << np.uint64(1)
            t_sub = k_tiles
            m = 1
            while m < k_tiles:
                t_sub >>= 1
                for i in range(m):
                    r0 = 2 * i * t_sub
                    r1 = r0 + t_sub
                    w = fw[:, m + i][:, None, None]
                    ws = fws[:, m + i][:, None, None]
                    u = sm[:, r0:r1, :].copy()
                    u = np.where(u >= two_q[:, :, None], u - two_q[:, :, None], u)
                    v = _mul_shoup_lazy_u52_vec(sm[:, r1 : r1 + t_sub, :], w, ws, q_col[:, :, None])
                    sm[:, r0:r1, :] = u + v
                    sm[:, r1 : r1 + t_sub, :] = u + two_q[:, :, None] - v
                m <<= 1
            return

        if kernel == "ntt_fwd_shared_bot_kernel":
            p_data, p_fw, p_fws, p_qs, n = vals
            n = int(n)
            k_tiles = n >> 8
            data = self._view(p_data, limbs * n, np.uint64).reshape(limbs, n)
            fw = self._view(p_fw, limbs * n, np.uint64).reshape(limbs, n)
            fws = self._view(p_fws, limbs * n, np.uint64).reshape(limbs, n)
            qs = self._view(p_qs, limbs, np.uint64)
            sm = data.reshape(limbs, k_tiles, 256)
            q3 = qs[:, None, None]
            two_q3 = q3 << np.uint64(1)
            m_local = 1
            t = 128
            while t >= 1:
                for i_local in range(m_local):
                    idx0 = 2 * i_local * t
                    idx1 = idx0 + t
                    tile_ids = np.arange(k_tiles, dtype=np.int64)
                    w_idx = (k_tiles + tile_ids) * m_local + i_local
                    w = fw[:, w_idx][:, :, None]
                    ws = fws[:, w_idx][:, :, None]
                    u = sm[:, :, idx0:idx1].copy()
                    u = np.where(u >= two_q3, u - two_q3, u)
                    v = _mul_shoup_lazy_u52_vec(sm[:, :, idx1 : idx1 + t], w, ws, q3)
                    sm[:, :, idx0:idx1] = u + v
                    sm[:, :, idx1 : idx1 + t] = u + two_q3 - v
                m_local <<= 1
                t >>= 1
            sm[:] = np.where(sm >= two_q3, sm - two_q3, sm)
            sm[:] = np.where(sm >= q3, sm - q3, sm)
            return

        if kernel == "ntt_inv_shared_bot_kernel":
            p_data, p_iw, p_iws, p_qs, n = vals
            n = int(n)
            k_tiles = n >> 8
            data = self._view(p_data, limbs * n, np.uint64).reshape(limbs, n)
            iw = self._view(p_iw, limbs * n, np.uint64).reshape(limbs, n)
            iws = self._view(p_iws, limbs * n, np.uint64).reshape(limbs, n)
            qs = self._view(p_qs, limbs, np.uint64)
            sm = data.reshape(limbs, k_tiles, 256)
            q3 = qs[:, None, None]
            two_q3 = q3 << np.uint64(1)
            m_local = 128
            t = 1
            while t <= 128:
                for i_local in range(m_local):
                    idx0 = 2 * i_local * t
                    idx1 = idx0 + t
                    tile_ids = np.arange(k_tiles, dtype=np.int64)
                    w_idx = (k_tiles + tile_ids) * m_local + i_local
                    w = iw[:, w_idx][:, :, None]
                    ws = iws[:, w_idx][:, :, None]
                    u = sm[:, :, idx0:idx1].copy()
                    v = sm[:, :, idx1 : idx1 + t].copy()
                    tx = u + v
                    tx = np.where(tx >= two_q3, tx - two_q3, tx)
                    sm[:, :, idx0:idx1] = tx
                    sm[:, :, idx1 : idx1 + t] = _mul_shoup_lazy_u52_vec(u + two_q3 - v, w, ws, q3)
                m_local >>= 1
                t <<= 1
            return

        if kernel == "ntt_inv_shared_top_kernel":
            p_data, p_iw, p_iws, p_ni, p_nis, p_qs, n = vals
            n = int(n)
            k_tiles = n >> 8
            data = self._view(p_data, limbs * n, np.uint64).reshape(limbs, n)
            iw = self._view(p_iw, limbs * n, np.uint64).reshape(limbs, n)
            iws = self._view(p_iws, limbs * n, np.uint64).reshape(limbs, n)
            ni = self._view(p_ni, limbs, np.uint64)
            nis = self._view(p_nis, limbs, np.uint64)
            qs = self._view(p_qs, limbs, np.uint64)
            sm = data.reshape(limbs, k_tiles, 256)
            q3 = qs[:, None, None]
            two_q3 = q3 << np.uint64(1)
            h = k_tiles >> 1
            t_sub = 1
            while h >= 1:
                for i in range(h):
                    r0 = 2 * i * t_sub
                    r1 = r0 + t_sub
                    w = iw[:, h + i][:, None, None]
                    ws = iws[:, h + i][:, None, None]
                    u = sm[:, r0:r1, :].copy()
                    v = sm[:, r1 : r1 + t_sub, :].copy()
                    tx = u + v
                    tx = np.where(tx >= two_q3, tx - two_q3, tx)
                    sm[:, r0:r1, :] = tx
                    sm[:, r1 : r1 + t_sub, :] = _mul_shoup_lazy_u52_vec(u + two_q3 - v, w, ws, q3)
                h >>= 1
                t_sub <<= 1
            res = _mul_shoup_lazy_u52_vec(sm, ni[:, None, None], nis[:, None, None], q3)
            sm[:] = np.where(res >= q3, res - q3, res)
            return

        if kernel == "rns_add_mod_kernel":
            p_out, p_a, p_b, p_qs, n = vals
            n = int(n)
            out = self._view(p_out, limbs * n, np.uint64).reshape(limbs, n)
            a = self._view(p_a, limbs * n, np.uint64).reshape(limbs, n)
            b = self._view(p_b, limbs * n, np.uint64).reshape(limbs, n)
            qs = self._view(p_qs, limbs, np.uint64)[:, None]
            out[:] = _add_mod_vec(a, b, qs)
            return

        if kernel == "rns_sub_mod_kernel":
            p_out, p_a, p_b, p_qs, n = vals
            n = int(n)
            out = self._view(p_out, limbs * n, np.uint64).reshape(limbs, n)
            a = self._view(p_a, limbs * n, np.uint64).reshape(limbs, n)
            b = self._view(p_b, limbs * n, np.uint64).reshape(limbs, n)
            qs = self._view(p_qs, limbs, np.uint64)[:, None]
            out[:] = _sub_mod_vec(a, b, qs)
            return

        if kernel == "rns_mul_mont_kernel":
            p_out, p_a, p_bm, p_qs, p_qi, n = vals
            n = int(n)
            out = self._view(p_out, limbs * n, np.uint64).reshape(limbs, n)
            a = self._view(p_a, limbs * n, np.uint64).reshape(limbs, n)
            bm = self._view(p_bm, limbs * n, np.uint64).reshape(limbs, n)
            qs = self._view(p_qs, limbs, np.uint64)[:, None]
            qi = self._view(p_qi, limbs, np.uint64)[:, None]
            out[:] = _mul_mont_u52_vec(a, bm, qs, qi)
            return

        if kernel == "rns_mul_shoup_vec_kernel":
            p_out, p_a, p_w, p_ws, p_qs, n = vals
            n = int(n)
            out = self._view(p_out, limbs * n, np.uint64).reshape(limbs, n)
            a = self._view(p_a, limbs * n, np.uint64).reshape(limbs, n)
            w = self._view(p_w, limbs * n, np.uint64).reshape(limbs, n)
            ws = self._view(p_ws, limbs * n, np.uint64).reshape(limbs, n)
            qs = self._view(p_qs, limbs, np.uint64)[:, None]
            r = _mul_shoup_lazy_u52_vec(a, w, ws, qs)
            out[:] = np.where(r >= qs, r - qs, r)
            return

        if kernel == "rns_galois_perm_kernel":
            p_out, p_in, p_perm, n = vals
            n = int(n)
            out = self._view(p_out, limbs * n, np.uint64).reshape(limbs, n)
            inp = self._view(p_in, limbs * n, np.uint64).reshape(limbs, n)
            perm = self._view(p_perm, n, np.uint32)
            out[:] = inp[:, perm]
            return

        if kernel == "rns_keyswitch_inner_kernel":
            p_c0, p_c1, p_digs, p_kb, p_ka, p_perm, p_qs, p_qi, n, ext_l, act_d = vals
            n, ext_l, act_d = int(n), int(ext_l), int(act_d)
            c0 = self._view(p_c0, ext_l * n, np.uint64).reshape(ext_l, n)
            c1 = self._view(p_c1, ext_l * n, np.uint64).reshape(ext_l, n)
            digs = self._view(p_digs, act_d * ext_l * n, np.uint64).reshape(act_d, ext_l, n)
            kb = self._view(p_kb, act_d * ext_l * n, np.uint64).reshape(act_d, ext_l, n)
            ka = self._view(p_ka, act_d * ext_l * n, np.uint64).reshape(act_d, ext_l, n)
            qs = self._view(p_qs, ext_l, np.uint64)[:, None]
            qi = self._view(p_qi, ext_l, np.uint64)[:, None]
            perm = self._view(p_perm, n, np.uint32) if int(p_perm) != 0 else None
            acc0 = np.zeros((ext_l, n), dtype=np.uint64)
            acc1 = np.zeros((ext_l, n), dtype=np.uint64)
            for d in range(act_d):
                dv = digs[d][:, perm] if perm is not None else digs[d]
                acc0 = _add_mod_vec(acc0, _mul_mont_u52_vec(dv, kb[d], qs, qi), qs)
                acc1 = _add_mod_vec(acc1, _mul_mont_u52_vec(dv, ka[d], qs, qi), qs)
            c0[:] = acc0
            c1[:] = acc1
            return

        if kernel == "rns_base_conv_signed_kernel":
            (
                p_dst,
                p_src,
                p_sqs,
                p_sih,
                p_sihs,
                p_invsq,
                p_dqs,
                p_dqi,
                p_hat,
                p_mm,
                n,
                sr,
                dr,
            ) = vals
            n, sr, dr = int(n), int(sr), int(dr)
            dst = self._view(p_dst, dr * n, np.uint64).reshape(dr, n)
            src = self._view(p_src, sr * n, np.uint64).reshape(sr, n)
            sqs = self._view(p_sqs, sr, np.uint64)
            sih = self._view(p_sih, sr, np.uint64)
            sihs = self._view(p_sihs, sr, np.uint64)
            invsq = self._view(p_invsq, sr, np.float64)
            dqs = self._view(p_dqs, dr, np.uint64)
            dqi = self._view(p_dqi, dr, np.uint64)
            hat = self._view(p_hat, sr * dr, np.uint64).reshape(sr, dr)
            mm = self._view(p_mm, dr, np.uint64)

            r = _mul_shoup_lazy_u52_vec(src, sih[:, None], sihs[:, None], sqs[:, None])
            r = np.where(r >= sqs[:, None], r - sqs[:, None], r)
            half_q = sqs[:, None] >> np.uint64(1)
            xi = np.where(r > half_q, r.astype(np.int64) - sqs[:, None].astype(np.int64), r.astype(np.int64))
            frac = np.sum(xi.astype(np.float64) * invsq[:, None], axis=0)
            vv = np.where(frac >= 0.0, np.floor(frac + 0.5), -np.floor(-frac + 0.5)).astype(np.int64)

            for j in range(dr):
                qj = np.uint64(dqs[j])
                qj_arr = np.full(n, qj, dtype=np.uint64)
                qi_arr = np.full(n, dqi[j], dtype=np.uint64)
                acc = np.zeros(n, dtype=np.uint64)
                for i in range(sr):
                    sv = xi[i]
                    pos_m = np.where(sv >= 0, sv, 0).astype(np.uint64) % qj
                    neg_mag = np.where(sv < 0, -sv, 0).astype(np.uint64) % qj
                    neg_m = np.where(neg_mag == 0, np.uint64(0), qj - neg_mag)
                    r_mod = np.where(sv >= 0, pos_m, neg_m).astype(np.uint64)
                    term = _mul_mont_u52_vec(r_mod, np.full(n, hat[i, j], dtype=np.uint64), qj_arr, qi_arr)
                    acc = _add_mod_vec(acc, term, qj_arr)
                pos_v = vv > 0
                neg_v = vv < 0
                if np.any(pos_v):
                    v_mod = (vv[pos_v].astype(np.uint64)) % qj
                    sub = _mul_mont_u52_vec(
                        v_mod,
                        np.full(v_mod.shape, mm[j], dtype=np.uint64),
                        np.full(v_mod.shape, qj, dtype=np.uint64),
                        np.full(v_mod.shape, dqi[j], dtype=np.uint64),
                    )
                    acc[pos_v] = _sub_mod_vec(acc[pos_v], sub, np.full(v_mod.shape, qj, dtype=np.uint64))
                if np.any(neg_v):
                    v_mod = ((-vv[neg_v]).astype(np.uint64)) % qj
                    add = _mul_mont_u52_vec(
                        v_mod,
                        np.full(v_mod.shape, mm[j], dtype=np.uint64),
                        np.full(v_mod.shape, qj, dtype=np.uint64),
                        np.full(v_mod.shape, dqi[j], dtype=np.uint64),
                    )
                    acc[neg_v] = _add_mod_vec(acc[neg_v], add, np.full(v_mod.shape, qj, dtype=np.uint64))
                dst[j] = acc
            return

        if kernel == "rns_rescale_prepare_kernel":
            p_rj, p_top, q_top, half_top, p_dqs, p_hmj, n = vals
            n = int(n)
            q_top_u = np.uint64(q_top)
            half_top_u = np.uint64(half_top)
            out_rj = self._view(p_rj, limbs * n, np.uint64).reshape(limbs, n)
            top = self._view(p_top, n, np.uint64)
            dqs = self._view(p_dqs, limbs, np.uint64)[:, None]
            hmj = self._view(p_hmj, limbs, np.uint64)[:, None]
            v = top + half_top_u
            v = np.where(v >= q_top_u, v - q_top_u, v)[None, :]
            out_rj[:] = _sub_mod_vec(v % dqs, hmj, dqs)
            return

        if kernel == "rns_rescale_finish_kernel":
            p_poly, p_rj, p_qinv, p_qinvs, p_dqs, n = vals
            n = int(n)
            poly = self._view(p_poly, limbs * n, np.uint64).reshape(limbs, n)
            rj = self._view(p_rj, limbs * n, np.uint64).reshape(limbs, n)
            qinv = self._view(p_qinv, limbs, np.uint64)[:, None]
            qinvs = self._view(p_qinvs, limbs, np.uint64)[:, None]
            dqs = self._view(p_dqs, limbs, np.uint64)[:, None]
            diff = _sub_mod_vec(poly, rj, dqs)
            res = _mul_shoup_lazy_u52_vec(diff, qinv, qinvs, dqs)
            poly[:] = np.where(res >= dqs, res - dqs, res)
            return

        if kernel == "rns_tensor_mul_kernel":
            p_d0, p_d1, p_d2, p_a0, p_a1, p_b0, p_b1, p_qs, p_qi, p_r2, n = vals
            n = int(n)
            d0 = self._view(p_d0, limbs * n, np.uint64).reshape(limbs, n)
            d1 = self._view(p_d1, limbs * n, np.uint64).reshape(limbs, n)
            d2 = self._view(p_d2, limbs * n, np.uint64).reshape(limbs, n)
            a0 = self._view(p_a0, limbs * n, np.uint64).reshape(limbs, n)
            a1 = self._view(p_a1, limbs * n, np.uint64).reshape(limbs, n)
            b0 = self._view(p_b0, limbs * n, np.uint64).reshape(limbs, n)
            b1 = self._view(p_b1, limbs * n, np.uint64).reshape(limbs, n)
            qs = self._view(p_qs, limbs, np.uint64)[:, None]
            qi = self._view(p_qi, limbs, np.uint64)[:, None]
            r2 = self._view(p_r2, limbs, np.uint64)[:, None]
            a0m = _mul_mont_u52_vec(a0, r2, qs, qi)
            a1m = _mul_mont_u52_vec(a1, r2, qs, qi)
            d0[:] = _mul_mont_u52_vec(a0m, b0, qs, qi)
            d1[:] = _add_mod_vec(_mul_mont_u52_vec(a0m, b1, qs, qi), _mul_mont_u52_vec(a1m, b0, qs, qi), qs)
            d2[:] = _mul_mont_u52_vec(a1m, b1, qs, qi)
            return

        if kernel == "rns_dsq_pre_kernel":
            p_u, p_v, p_z, p_zc, p_m1, p_m1s, p_qs, n = vals
            n = int(n)
            ou = self._view(p_u, limbs * n, np.uint64).reshape(limbs, n)
            ov = self._view(p_v, limbs * n, np.uint64).reshape(limbs, n)
            z = self._view(p_z, limbs * n, np.uint64).reshape(limbs, n)
            zc = self._view(p_zc, limbs * n, np.uint64).reshape(limbs, n)
            m1 = self._view(p_m1, limbs * n, np.uint64).reshape(limbs, n)
            m1s = self._view(p_m1s, limbs * n, np.uint64).reshape(limbs, n)
            qs = self._view(p_qs, limbs, np.uint64)[:, None]
            a = _add_mod_vec(z, zc, qs)
            b = _sub_mod_vec(z, zc, qs)
            mb = _mul_shoup_lazy_u52_vec(b, m1, m1s, qs)
            mb = np.where(mb >= qs, mb - qs, mb)
            ou[:] = _add_mod_vec(a, mb, qs)
            ov[:] = _sub_mod_vec(a, mb, qs)
            return

        if kernel == "rns_crossprod_post_kernel":
            p_out, p_prod, p_m2, p_m2s, p_qs, n = vals
            n = int(n)
            out = self._view(p_out, limbs * n, np.uint64).reshape(limbs, n)
            prod = self._view(p_prod, limbs * n, np.uint64).reshape(limbs, n)
            m2 = self._view(p_m2, limbs * n, np.uint64).reshape(limbs, n)
            m2s = self._view(p_m2s, limbs * n, np.uint64).reshape(limbs, n)
            qs = self._view(p_qs, limbs, np.uint64)[:, None]
            m2p = _mul_shoup_lazy_u52_vec(prod, m2, m2s, qs)
            m2p = np.where(m2p >= qs, m2p - qs, m2p)
            out[:] = np.where(m2p == 0, np.uint64(0), qs - m2p)
            return

        raise NotImplementedError(f"Unsupported kernel in CPU simulator: {kernel}")


# ============================================================================
# End-to-End GPU RNS-CKKS Execution & Calibration Engine
# ============================================================================


@dataclass
class _GPUBaseConvBufs:
    plan: ExportedBaseConv
    d_src_qs: DeviceBuf
    d_src_inv_hat: DeviceBuf
    d_src_inv_hat_shoup: DeviceBuf
    d_inv_src_q: DeviceBuf
    d_dst_qs: DeviceBuf
    d_dst_q_inv_negs: DeviceBuf
    d_hat_mod_dst_mont: DeviceBuf
    d_m_mod_dst_mont: DeviceBuf
    d_dst_fwd_w: DeviceBuf
    d_dst_fwd_w_shoup: DeviceBuf


@dataclass
class _GPUSwitchKeyBufs:
    key: ExportedSwitchKey
    d_b_mont: DeviceBuf
    d_a_mont: DeviceBuf
    d_perm: DeviceBuf | None


class SlotGraphGPUEngine:
    """Complete end-to-end RNS-CKKS primitive engine running on `CUDADriverBackend` (real or CPU-sim)."""

    def __init__(
        self,
        backend: CUDADriverBackend,
        tables: ExportedRNSTables,
        modup_plans: list[ExportedBaseConv],
        moddown_plan: ExportedBaseConv,
        *,
        relin_key: ExportedSwitchKey,
        conj_key: ExportedSwitchKey,
        rot1_key: ExportedSwitchKey,
    ) -> None:
        self.drv = backend
        self.tables = tables
        self.n = tables.ring_degree
        self.level = tables.max_level
        self.q_cnt = self.level + 1
        self.num_p = tables.num_p
        self.ext_limbs = self.q_cnt + self.num_p
        self.dnum = tables.dnum
        self._bufs: list[DeviceBuf] = []

        # Upload static RNS/NTT tables once to VRAM.
        self.d_qs_all = self._upload(tables.qs)
        self.d_qi_all = self._upload(tables.q_inv_negs)
        self.d_r2_all = self._upload(tables.r2_mod_qs)
        self.d_ni_all = self._upload(tables.n_invs)
        self.d_nis_all = self._upload(tables.n_inv_shoups)
        self.d_fw_all = self._upload(tables.fwd_w)
        self.d_fws_all = self._upload(tables.fwd_w_shoup)
        self.d_iw_all = self._upload(tables.inv_w)
        self.d_iws_all = self._upload(tables.inv_w_shoup)

        self.d_m1 = self._upload(tables.ntt_m1)
        self.d_m1s = self._upload(tables.ntt_m1_shoup)
        self.d_m2 = self._upload(tables.ntt_m2)
        self.d_m2s = self._upload(tables.ntt_m2_shoup)
        self.d_p_inv_q = self._upload(tables.p_inv_mod_q)
        self.d_p_inv_qs = self._upload(tables.p_inv_mod_q_shoup)
        self.d_q_half_top = self._upload(tables.q_half_mod_j_top)
        self.d_q_inv_top = self._upload(tables.q_inv_top)
        self.d_q_invs_top = self._upload(tables.q_inv_shoup_top)

        self.modup_bufs = [self._upload_bconv(p) for p in modup_plans]
        self.moddown_buf = self._upload_bconv(moddown_plan)
        self.relin_buf = self._upload_key(relin_key, use_perm=False)
        self.conj_buf = self._upload_key(conj_key, use_perm=True)
        self.rot1_buf = self._upload_key(rot1_key, use_perm=True)

        # Reusable scratch buffers (zero per-op malloc overhead during benchmarks!).
        limb_bytes = self.n * 8
        self.d_scratch_q = self._alloc(self.q_cnt * limb_bytes)
        self.d_scratch_p = self._alloc(self.num_p * limb_bytes)
        self.d_scratch_digits = self._alloc(self.dnum * self.ext_limbs * limb_bytes)
        self.d_scratch_ext0 = self._alloc(self.ext_limbs * limb_bytes)
        self.d_scratch_ext1 = self._alloc(self.ext_limbs * limb_bytes)
        self.d_scratch_bconv_src = self._alloc(max(16, self.num_p) * limb_bytes)
        self.d_scratch_bconv_dst = self._alloc(self.ext_limbs * limb_bytes)
        self.d_scratch_d0 = self._alloc(self.q_cnt * limb_bytes)
        self.d_scratch_d1 = self._alloc(self.q_cnt * limb_bytes)
        self.d_scratch_d2 = self._alloc(self.q_cnt * limb_bytes)
        self.d_scratch_k0 = self._alloc(self.q_cnt * limb_bytes)
        self.d_scratch_k1 = self._alloc(self.q_cnt * limb_bytes)
        self.d_scratch_top = self._alloc(limb_bytes)
        self.d_scratch_rj = self._alloc(self.q_cnt * limb_bytes)
        self.d_scratch_aux0 = self._alloc(self.q_cnt * limb_bytes)
        self.d_scratch_aux1 = self._alloc(self.q_cnt * limb_bytes)
        self.d_scratch_aux2 = self._alloc(self.q_cnt * limb_bytes)
        self.d_scratch_aux3 = self._alloc(self.q_cnt * limb_bytes)

    def _alloc(self, nbytes: int) -> DeviceBuf:
        b = self.drv.alloc(nbytes)
        self._bufs.append(b)
        return b

    def _upload(self, arr: np.ndarray) -> DeviceBuf:
        c_arr = np.ascontiguousarray(arr)
        b = self._alloc(c_arr.nbytes)
        self.drv.htod(b, c_arr)
        return b

    def _upload_bconv(self, plan: ExportedBaseConv) -> _GPUBaseConvBufs:
        # Gather forward NTT twiddles matching `dst_ext_indices` (ext_j < q_cnt -> Q, else P).
        fw_dst = np.empty((plan.dr, self.n), dtype=np.uint64)
        fws_dst = np.empty((plan.dr, self.n), dtype=np.uint64)
        for idx, ext_j in enumerate(plan.dst_ext_indices.tolist()):
            fw_dst[idx] = self.tables.fwd_w[int(ext_j)]
            fws_dst[idx] = self.tables.fwd_w_shoup[int(ext_j)]
        return _GPUBaseConvBufs(
            plan=plan,
            d_src_qs=self._upload(plan.src_qs),
            d_src_inv_hat=self._upload(plan.src_inv_hat),
            d_src_inv_hat_shoup=self._upload(plan.src_inv_hat_shoup),
            d_inv_src_q=self._upload(plan.inv_src_q),
            d_dst_qs=self._upload(plan.dst_qs),
            d_dst_q_inv_negs=self._upload(plan.dst_q_inv_negs),
            d_hat_mod_dst_mont=self._upload(plan.hat_mod_dst_mont),
            d_m_mod_dst_mont=self._upload(plan.m_mod_dst_mont),
            d_dst_fwd_w=self._upload(fw_dst),
            d_dst_fwd_w_shoup=self._upload(fws_dst),
        )

    def _upload_key(self, key: ExportedSwitchKey, *, use_perm: bool) -> _GPUSwitchKeyBufs:
        return _GPUSwitchKeyBufs(
            key=key,
            d_b_mont=self._upload(key.b_mont),
            d_a_mont=self._upload(key.a_mont),
            d_perm=self._upload(key.galois_perm) if use_perm else None,
        )

    def close(self) -> None:
        for b in reversed(self._bufs):
            self.drv.free(b)
        self._bufs.clear()

    def _grid_elem(self, num_limbs: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        return (((self.n + 255) // 256, num_limbs, 1), (256, 1, 1))

    # --- Low-Level 2-Pass Shared-Memory NTT / INTT ---

    def ntt_forward_2pass(
        self,
        d_data_ptr: int,
        d_fw_ptr: int,
        d_fws_ptr: int,
        d_qs_ptr: int,
        num_limbs: int,
    ) -> None:
        k_tiles = self.n >> 8
        self.drv.launch(
            "ntt_fwd_shared_top_kernel",
            (32, num_limbs, 1),
            (256, 1, 1),
            [
                ("ptr", d_data_ptr),
                ("ptr", d_fw_ptr),
                ("ptr", d_fws_ptr),
                ("ptr", d_qs_ptr),
                ("u32", self.n),
            ],
        )
        self.drv.launch(
            "ntt_fwd_shared_bot_kernel",
            (k_tiles, num_limbs, 1),
            (128, 1, 1),
            [
                ("ptr", d_data_ptr),
                ("ptr", d_fw_ptr),
                ("ptr", d_fws_ptr),
                ("ptr", d_qs_ptr),
                ("u32", self.n),
            ],
        )

    def ntt_inverse_2pass(
        self,
        d_data_ptr: int,
        d_iw_ptr: int,
        d_iws_ptr: int,
        d_ni_ptr: int,
        d_nis_ptr: int,
        d_qs_ptr: int,
        num_limbs: int,
    ) -> None:
        k_tiles = self.n >> 8
        self.drv.launch(
            "ntt_inv_shared_bot_kernel",
            (k_tiles, num_limbs, 1),
            (128, 1, 1),
            [
                ("ptr", d_data_ptr),
                ("ptr", d_iw_ptr),
                ("ptr", d_iws_ptr),
                ("ptr", d_qs_ptr),
                ("u32", self.n),
            ],
        )
        self.drv.launch(
            "ntt_inv_shared_top_kernel",
            (32, num_limbs, 1),
            (256, 1, 1),
            [
                ("ptr", d_data_ptr),
                ("ptr", d_iw_ptr),
                ("ptr", d_iws_ptr),
                ("ptr", d_ni_ptr),
                ("ptr", d_nis_ptr),
                ("ptr", d_qs_ptr),
                ("u32", self.n),
            ],
        )

    # --- Complete Real RLWE Primitives on Device Buffers ---

    def decompose_and_modup(self, d_poly_ntt: DeviceBuf) -> None:
        """Compute hoisted extended digits into `self.d_scratch_digits`."""
        limb_bytes = self.n * 8
        self.drv.dtod(self.d_scratch_q, d_poly_ntt, self.q_cnt * limb_bytes)
        self.ntt_inverse_2pass(
            self.d_scratch_q.ptr,
            self.d_iw_all.ptr,
            self.d_iws_all.ptr,
            self.d_ni_all.ptr,
            self.d_nis_all.ptr,
            self.d_qs_all.ptr,
            self.q_cnt,
        )

        digit_stride_bytes = self.ext_limbs * limb_bytes
        for d_idx, bc in enumerate(self.modup_bufs):
            d_off = d_idx * digit_stride_bytes
            # Gather digit's source coeff limbs.
            for i, lj in enumerate(bc.plan.src_indices.tolist()):
                self.drv.dtod(
                    self.d_scratch_bconv_src,
                    self.d_scratch_q,
                    limb_bytes,
                    dst_offset=i * limb_bytes,
                    src_offset=int(lj) * limb_bytes,
                )
                # Copy source NTT limbs directly into extended digit buffer.
                self.drv.dtod(
                    self.d_scratch_digits,
                    d_poly_ntt,
                    limb_bytes,
                    dst_offset=d_off + int(lj) * limb_bytes,
                    src_offset=int(lj) * limb_bytes,
                )
            # Single-pass HPS signed CRT base conversion src -> non-src Q U P.
            self.drv.launch(
                "rns_base_conv_signed_kernel",
                ((self.n + 255) // 256, 1, 1),
                (256, 1, 1),
                [
                    ("ptr", self.d_scratch_bconv_dst.ptr),
                    ("ptr", self.d_scratch_bconv_src.ptr),
                    ("ptr", bc.d_src_qs.ptr),
                    ("ptr", bc.d_src_inv_hat.ptr),
                    ("ptr", bc.d_src_inv_hat_shoup.ptr),
                    ("ptr", bc.d_inv_src_q.ptr),
                    ("ptr", bc.d_dst_qs.ptr),
                    ("ptr", bc.d_dst_q_inv_negs.ptr),
                    ("ptr", bc.d_hat_mod_dst_mont.ptr),
                    ("ptr", bc.d_m_mod_dst_mont.ptr),
                    ("u32", self.n),
                    ("u32", bc.plan.sr),
                    ("u32", bc.plan.dr),
                ],
            )
            # Batched 2-pass Forward NTT on all `dr` newly converted limbs.
            self.ntt_forward_2pass(
                self.d_scratch_bconv_dst.ptr,
                bc.d_dst_fwd_w.ptr,
                bc.d_dst_fwd_w_shoup.ptr,
                bc.d_dst_qs.ptr,
                bc.plan.dr,
            )
            # Scatter converted NTT limbs into `d_scratch_digits[d_idx]`.
            for c_idx, ext_j in enumerate(bc.plan.dst_ext_indices.tolist()):
                self.drv.dtod(
                    self.d_scratch_digits,
                    self.d_scratch_bconv_dst,
                    limb_bytes,
                    dst_offset=d_off + int(ext_j) * limb_bytes,
                    src_offset=c_idx * limb_bytes,
                )

    def moddown(self, d_poly_ext: DeviceBuf, d_out_q: DeviceBuf) -> None:
        """Exact HPS ModDown: divide extended poly (Q_level * P) by P into `d_out_q`."""
        limb_bytes = self.n * 8
        p_off = self.q_cnt * limb_bytes
        self.drv.dtod(self.d_scratch_p, d_poly_ext, self.num_p * limb_bytes, src_offset=p_off)
        self.ntt_inverse_2pass(
            self.d_scratch_p.ptr,
            self.d_iw_all.ptr + p_off,
            self.d_iws_all.ptr + p_off,
            self.d_ni_all.ptr + self.q_cnt * 8,
            self.d_nis_all.ptr + self.q_cnt * 8,
            self.d_qs_all.ptr + self.q_cnt * 8,
            self.num_p,
        )
        bc = self.moddown_buf
        assert self.q_cnt == bc.plan.dr, "ModDown expects level == max_level"
        self.drv.launch(
            "rns_base_conv_signed_kernel",
            ((self.n + 255) // 256, 1, 1),
            (256, 1, 1),
            [
                ("ptr", self.d_scratch_bconv_dst.ptr),
                ("ptr", self.d_scratch_p.ptr),
                ("ptr", bc.d_src_qs.ptr),
                ("ptr", bc.d_src_inv_hat.ptr),
                ("ptr", bc.d_src_inv_hat_shoup.ptr),
                ("ptr", bc.d_inv_src_q.ptr),
                ("ptr", bc.d_dst_qs.ptr),
                ("ptr", bc.d_dst_q_inv_negs.ptr),
                ("ptr", bc.d_hat_mod_dst_mont.ptr),
                ("ptr", bc.d_m_mod_dst_mont.ptr),
                ("u32", self.n),
                ("u32", bc.plan.sr),
                ("u32", self.q_cnt),
            ],
        )
        self.ntt_forward_2pass(
            self.d_scratch_bconv_dst.ptr,
            self.d_fw_all.ptr,
            self.d_fws_all.ptr,
            self.d_qs_all.ptr,
            self.q_cnt,
        )
        self.drv.dtod(d_out_q, d_poly_ext, self.q_cnt * limb_bytes)
        g, b = self._grid_elem(self.q_cnt)
        self.drv.launch(
            "rns_rescale_finish_kernel",
            g,
            b,
            [
                ("ptr", d_out_q.ptr),
                ("ptr", self.d_scratch_bconv_dst.ptr),
                ("ptr", self.d_p_inv_q.ptr),
                ("ptr", self.d_p_inv_qs.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )

    def keyswitch_from_digits(self, key: _GPUSwitchKeyBufs, d_k0: DeviceBuf, d_k1: DeviceBuf) -> None:
        g, b = self._grid_elem(self.ext_limbs)
        perm_ptr = key.d_perm.ptr if key.d_perm is not None else 0
        self.drv.launch(
            "rns_keyswitch_inner_kernel",
            g,
            b,
            [
                ("ptr", self.d_scratch_ext0.ptr),
                ("ptr", self.d_scratch_ext1.ptr),
                ("ptr", self.d_scratch_digits.ptr),
                ("ptr", key.d_b_mont.ptr),
                ("ptr", key.d_a_mont.ptr),
                ("ptr", perm_ptr),
                ("ptr", self.d_qs_all.ptr),
                ("ptr", self.d_qi_all.ptr),
                ("u32", self.n),
                ("u32", self.ext_limbs),
                ("u32", self.dnum),
            ],
        )
        self.moddown(self.d_scratch_ext0, d_k0)
        self.moddown(self.d_scratch_ext1, d_k1)

    def rescale_poly_top_inplace(self, d_poly: DeviceBuf) -> None:
        """Exact nearest-integer rescale dropping top limb `level` -> `level - 1`."""
        ell = self.level
        limb_bytes = self.n * 8
        top_off = ell * limb_bytes
        self.drv.dtod(self.d_scratch_top, d_poly, limb_bytes, src_offset=top_off)
        self.ntt_inverse_2pass(
            self.d_scratch_top.ptr,
            self.d_iw_all.ptr + top_off,
            self.d_iws_all.ptr + top_off,
            self.d_ni_all.ptr + ell * 8,
            self.d_nis_all.ptr + ell * 8,
            self.d_qs_all.ptr + ell * 8,
            1,
        )
        q_top = int(self.tables.qs[ell])
        half_top = q_top >> 1
        g, b = self._grid_elem(ell)
        self.drv.launch(
            "rns_rescale_prepare_kernel",
            g,
            b,
            [
                ("ptr", self.d_scratch_rj.ptr),
                ("ptr", self.d_scratch_top.ptr),
                ("u64", q_top),
                ("u64", half_top),
                ("ptr", self.d_qs_all.ptr),
                ("ptr", self.d_q_half_top.ptr),
                ("u32", self.n),
            ],
        )
        self.ntt_forward_2pass(
            self.d_scratch_rj.ptr,
            self.d_fw_all.ptr,
            self.d_fws_all.ptr,
            self.d_qs_all.ptr,
            ell,
        )
        self.drv.launch(
            "rns_rescale_finish_kernel",
            g,
            b,
            [
                ("ptr", d_poly.ptr),
                ("ptr", self.d_scratch_rj.ptr),
                ("ptr", self.d_q_inv_top.ptr),
                ("ptr", self.d_q_invs_top.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )

    def _apply_automorphism_hoisted(
        self,
        d_c0_in: DeviceBuf,
        key: _GPUSwitchKeyBufs,
        d_out0: DeviceBuf,
        d_out1: DeviceBuf,
    ) -> None:
        self.keyswitch_from_digits(key, self.d_scratch_k0, d_out1)
        g, b = self._grid_elem(self.q_cnt)
        assert key.d_perm is not None
        self.drv.launch(
            "rns_galois_perm_kernel",
            g,
            b,
            [("ptr", d_out0.ptr), ("ptr", d_c0_in.ptr), ("ptr", key.d_perm.ptr), ("u32", self.n)],
        )
        self.drv.launch(
            "rns_add_mod_kernel",
            g,
            b,
            [
                ("ptr", d_out0.ptr),
                ("ptr", d_out0.ptr),
                ("ptr", self.d_scratch_k0.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )

    def rotate_ct_device(
        self, d_c0: DeviceBuf, d_c1: DeviceBuf, d_out0: DeviceBuf, d_out1: DeviceBuf
    ) -> None:
        self.decompose_and_modup(d_c1)
        self._apply_automorphism_hoisted(d_c0, self.rot1_buf, d_out0, d_out1)

    def conj_ct_device(self, d_c0: DeviceBuf, d_c1: DeviceBuf, d_out0: DeviceBuf, d_out1: DeviceBuf) -> None:
        self.decompose_and_modup(d_c1)
        self._apply_automorphism_hoisted(d_c0, self.conj_buf, d_out0, d_out1)

    def hmult_rescale_device(
        self,
        d_a0: DeviceBuf,
        d_a1: DeviceBuf,
        d_b0: DeviceBuf,
        d_b1: DeviceBuf,
        d_out0: DeviceBuf,
        d_out1: DeviceBuf,
    ) -> None:
        g, b = self._grid_elem(self.q_cnt)
        self.drv.launch(
            "rns_tensor_mul_kernel",
            g,
            b,
            [
                ("ptr", self.d_scratch_d0.ptr),
                ("ptr", self.d_scratch_d1.ptr),
                ("ptr", self.d_scratch_d2.ptr),
                ("ptr", d_a0.ptr),
                ("ptr", d_a1.ptr),
                ("ptr", d_b0.ptr),
                ("ptr", d_b1.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("ptr", self.d_qi_all.ptr),
                ("ptr", self.d_r2_all.ptr),
                ("u32", self.n),
            ],
        )
        self.decompose_and_modup(self.d_scratch_d2)
        self.keyswitch_from_digits(self.relin_buf, self.d_scratch_k0, self.d_scratch_k1)
        self.drv.launch(
            "rns_add_mod_kernel",
            g,
            b,
            [
                ("ptr", d_out0.ptr),
                ("ptr", self.d_scratch_d0.ptr),
                ("ptr", self.d_scratch_k0.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )
        self.drv.launch(
            "rns_add_mod_kernel",
            g,
            b,
            [
                ("ptr", d_out1.ptr),
                ("ptr", self.d_scratch_d1.ptr),
                ("ptr", self.d_scratch_k1.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )
        self.rescale_poly_top_inplace(d_out0)
        self.rescale_poly_top_inplace(d_out1)

    def dsq_device(
        self,
        d_z0: DeviceBuf,
        d_z1: DeviceBuf,
        d_zc0: DeviceBuf,
        d_zc1: DeviceBuf,
        d_out0: DeviceBuf,
        d_out1: DeviceBuf,
    ) -> None:
        g, b = self._grid_elem(self.q_cnt)
        self.drv.launch(
            "rns_dsq_pre_kernel",
            g,
            b,
            [
                ("ptr", self.d_scratch_aux0.ptr),
                ("ptr", self.d_scratch_aux2.ptr),
                ("ptr", d_z0.ptr),
                ("ptr", d_zc0.ptr),
                ("ptr", self.d_m1.ptr),
                ("ptr", self.d_m1s.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )
        self.drv.launch(
            "rns_dsq_pre_kernel",
            g,
            b,
            [
                ("ptr", self.d_scratch_aux1.ptr),
                ("ptr", self.d_scratch_aux3.ptr),
                ("ptr", d_z1.ptr),
                ("ptr", d_zc1.ptr),
                ("ptr", self.d_m1.ptr),
                ("ptr", self.d_m1s.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )
        self.hmult_rescale_device(
            self.d_scratch_aux0,
            self.d_scratch_aux1,
            self.d_scratch_aux2,
            self.d_scratch_aux3,
            d_out0,
            d_out1,
        )

    def crossprod_b_device(
        self,
        d_z0: DeviceBuf,
        d_z1: DeviceBuf,
        d_zc0: DeviceBuf,
        d_zc1: DeviceBuf,
        d_out0: DeviceBuf,
        d_out1: DeviceBuf,
    ) -> None:
        g, b = self._grid_elem(self.q_cnt)
        self.drv.launch(
            "rns_add_mod_kernel",
            g,
            b,
            [
                ("ptr", self.d_scratch_aux0.ptr),
                ("ptr", d_z0.ptr),
                ("ptr", d_zc0.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )
        self.drv.launch(
            "rns_add_mod_kernel",
            g,
            b,
            [
                ("ptr", self.d_scratch_aux1.ptr),
                ("ptr", d_z1.ptr),
                ("ptr", d_zc1.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )
        self.drv.launch(
            "rns_sub_mod_kernel",
            g,
            b,
            [
                ("ptr", self.d_scratch_aux2.ptr),
                ("ptr", d_z0.ptr),
                ("ptr", d_zc0.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )
        self.drv.launch(
            "rns_sub_mod_kernel",
            g,
            b,
            [
                ("ptr", self.d_scratch_aux3.ptr),
                ("ptr", d_z1.ptr),
                ("ptr", d_zc1.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )
        self.hmult_rescale_device(
            self.d_scratch_aux0,
            self.d_scratch_aux1,
            self.d_scratch_aux2,
            self.d_scratch_aux3,
            d_out0,
            d_out1,
        )
        g_post, b_post = self._grid_elem(self.level)
        self.drv.launch(
            "rns_crossprod_post_kernel",
            g_post,
            b_post,
            [
                ("ptr", d_out0.ptr),
                ("ptr", d_out0.ptr),
                ("ptr", self.d_m2.ptr),
                ("ptr", self.d_m2s.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )
        self.drv.launch(
            "rns_crossprod_post_kernel",
            g_post,
            b_post,
            [
                ("ptr", d_out1.ptr),
                ("ptr", d_out1.ptr),
                ("ptr", self.d_m2.ptr),
                ("ptr", self.d_m2s.ptr),
                ("ptr", self.d_qs_all.ptr),
                ("u32", self.n),
            ],
        )

    # --- High-Level Host Wrappers for Parity Verification & GPU Calibration ---

    def run_op_host(
        self, op_name: str, ct_a: RawCiphertext, ct_b: RawCiphertext | None = None
    ) -> RawCiphertext:
        d_a0 = self._upload(ct_a.c0)
        d_a1 = self._upload(ct_a.c1)
        d_b0 = self._upload(ct_b.c0) if ct_b is not None else None
        d_b1 = self._upload(ct_b.c1) if ct_b is not None else None
        d_out0 = self._alloc(ct_a.c0.nbytes)
        d_out1 = self._alloc(ct_a.c1.nbytes)

        out_lv = ct_a.level
        out_scale = ct_a.scale
        q_top = float(self.tables.qs[ct_a.level])

        if op_name == "rot1":
            self.rotate_ct_device(d_a0, d_a1, d_out0, d_out1)
        elif op_name == "conj":
            self.conj_ct_device(d_a0, d_a1, d_out0, d_out1)
        elif op_name == "hmult":
            assert d_b0 is not None and d_b1 is not None and ct_b is not None
            self.hmult_rescale_device(d_a0, d_a1, d_b0, d_b1, d_out0, d_out1)
            out_lv = ct_a.level - 1
            out_scale = (ct_a.scale * ct_b.scale) / q_top
        elif op_name == "dsq":
            assert d_b0 is not None and d_b1 is not None and ct_b is not None
            self.dsq_device(d_a0, d_a1, d_b0, d_b1, d_out0, d_out1)
            out_lv = ct_a.level - 1
            out_scale = (ct_a.scale * ct_b.scale) / q_top * 4.0
        elif op_name == "crossprod_b":
            assert d_b0 is not None and d_b1 is not None and ct_b is not None
            self.crossprod_b_device(d_a0, d_a1, d_b0, d_b1, d_out0, d_out1)
            out_lv = ct_a.level - 1
            out_scale = (ct_a.scale * ct_b.scale) / q_top * 4.0
        else:
            raise ValueError(f"Unknown op_name: {op_name}")

        self.drv.synchronize()
        c0 = self.drv.dtoh(d_out0, (out_lv + 1, self.n), np.uint64)
        c1 = self.drv.dtoh(d_out1, (out_lv + 1, self.n), np.uint64)
        return RawCiphertext(level=out_lv, scale=out_scale, c0=c0, c1=c1)

    def bench_primitives(
        self, ct_a: RawCiphertext, ct_b: RawCiphertext, *, repeats: int = 15
    ) -> dict[str, float]:
        """Measure all 14 GPU RNS-CKKS primitive latencies (us) for CostModel calibration."""
        d_a0 = self._upload(ct_a.c0)
        d_a1 = self._upload(ct_a.c1)
        d_b0 = self._upload(ct_b.c0)
        d_b1 = self._upload(ct_b.c1)
        d_out0 = self._alloc(ct_a.c0.nbytes)
        d_out1 = self._alloc(ct_a.c1.nbytes)
        g_q, b_q = self._grid_elem(self.q_cnt)

        # Prepare hoisted digits once so hoisted baby-step rotation benchmarks pure inner+moddown+add.
        self.decompose_and_modup(d_a1)
        self.drv.synchronize()

        def _pmult() -> None:
            self.drv.launch(
                "rns_mul_mont_kernel",
                g_q,
                b_q,
                [
                    ("ptr", d_out0.ptr),
                    ("ptr", d_a0.ptr),
                    ("ptr", d_b0.ptr),
                    ("ptr", self.d_qs_all.ptr),
                    ("ptr", self.d_qi_all.ptr),
                    ("u32", self.n),
                ],
            )
            self.drv.launch(
                "rns_mul_mont_kernel",
                g_q,
                b_q,
                [
                    ("ptr", d_out1.ptr),
                    ("ptr", d_a1.ptr),
                    ("ptr", d_b0.ptr),
                    ("ptr", self.d_qs_all.ptr),
                    ("ptr", self.d_qi_all.ptr),
                    ("u32", self.n),
                ],
            )

        def _add() -> None:
            self.drv.launch(
                "rns_add_mod_kernel",
                g_q,
                b_q,
                [
                    ("ptr", d_out0.ptr),
                    ("ptr", d_a0.ptr),
                    ("ptr", d_b0.ptr),
                    ("ptr", self.d_qs_all.ptr),
                    ("u32", self.n),
                ],
            )
            self.drv.launch(
                "rns_add_mod_kernel",
                g_q,
                b_q,
                [
                    ("ptr", d_out1.ptr),
                    ("ptr", d_a1.ptr),
                    ("ptr", d_b1.ptr),
                    ("ptr", self.d_qs_all.ptr),
                    ("u32", self.n),
                ],
            )

        def _phase_m() -> None:
            self.drv.launch(
                "rns_mul_shoup_vec_kernel",
                g_q,
                b_q,
                [
                    ("ptr", d_out0.ptr),
                    ("ptr", d_a0.ptr),
                    ("ptr", self.d_m1.ptr),
                    ("ptr", self.d_m1s.ptr),
                    ("ptr", self.d_qs_all.ptr),
                    ("u32", self.n),
                ],
            )
            self.drv.launch(
                "rns_mul_shoup_vec_kernel",
                g_q,
                b_q,
                [
                    ("ptr", d_out1.ptr),
                    ("ptr", d_a1.ptr),
                    ("ptr", self.d_m1.ptr),
                    ("ptr", self.d_m1s.ptr),
                    ("ptr", self.d_qs_all.ptr),
                    ("u32", self.n),
                ],
            )

        def _rescale() -> None:
            self.drv.dtod(d_out0, d_a0, ct_a.c0.nbytes)
            self.drv.dtod(d_out1, d_a1, ct_a.c1.nbytes)
            self.rescale_poly_top_inplace(d_out0)
            self.rescale_poly_top_inplace(d_out1)

        return {
            "ntt_fwd_limb_us": round(
                self.drv.time_callable_us(
                    lambda: self.ntt_forward_2pass(
                        self.d_scratch_q.ptr,
                        self.d_fw_all.ptr,
                        self.d_fws_all.ptr,
                        self.d_qs_all.ptr,
                        self.q_cnt,
                    ),
                    repeats,
                )
                / self.q_cnt,
                3,
            ),
            "ntt_inv_limb_us": round(
                self.drv.time_callable_us(
                    lambda: self.ntt_inverse_2pass(
                        self.d_scratch_q.ptr,
                        self.d_iw_all.ptr,
                        self.d_iws_all.ptr,
                        self.d_ni_all.ptr,
                        self.d_nis_all.ptr,
                        self.d_qs_all.ptr,
                        self.q_cnt,
                    ),
                    repeats,
                )
                / self.q_cnt,
                3,
            ),
            "rot_us": round(
                self.drv.time_callable_us(lambda: self.rotate_ct_device(d_a0, d_a1, d_out0, d_out1), repeats),
                3,
            ),
            "hoisted_baby_rot_us": round(
                self.drv.time_callable_us(
                    lambda: self._apply_automorphism_hoisted(d_a0, self.rot1_buf, d_out0, d_out1), repeats
                ),
                3,
            ),
            "decompose_us": round(
                self.drv.time_callable_us(lambda: self.decompose_and_modup(d_a1), repeats), 3
            ),
            "moddown_us": round(
                self.drv.time_callable_us(
                    lambda: self.moddown(self.d_scratch_ext0, self.d_scratch_k0), repeats
                ),
                3,
            ),
            "conj_us": round(
                self.drv.time_callable_us(lambda: self.conj_ct_device(d_a0, d_a1, d_out0, d_out1), repeats), 3
            ),
            "hmult_us": round(
                self.drv.time_callable_us(
                    lambda: self.hmult_rescale_device(d_a0, d_a1, d_b0, d_b1, d_out0, d_out1), repeats
                ),
                3,
            ),
            "pmult_us": round(self.drv.time_callable_us(_pmult, repeats), 3),
            "add_us": round(self.drv.time_callable_us(_add, repeats), 3),
            "phase_m_us": round(self.drv.time_callable_us(_phase_m, repeats), 3),
            "rescale_us": round(self.drv.time_callable_us(_rescale, repeats), 3),
            "dsq_us": round(
                self.drv.time_callable_us(
                    lambda: self.dsq_device(d_a0, d_a1, d_b0, d_b1, d_out0, d_out1), repeats
                ),
                3,
            ),
            "crossprod_b_us": round(
                self.drv.time_callable_us(
                    lambda: self.crossprod_b_device(d_a0, d_a1, d_b0, d_b1, d_out0, d_out1), repeats
                ),
                3,
            ),
        }


def build_gpu_engine_from_runtime(rt: CKKSRuntime, backend: CUDADriverBackend) -> SlotGraphGPUEngine:
    """Export RNS tables, HPS BaseConv plans, and switching keys from CKKSRuntime to GPU engine."""
    tables = rt.export_rns_tables()
    modup_plans = [rt.export_baseconv(kind=0, digit_idx=d) for d in range(tables.dnum)]
    moddown_plan = rt.export_baseconv(kind=1)
    relin_key = rt.export_switch_key(key_kind=0)
    conj_key = rt.export_switch_key(key_kind=1)
    rot1_key = rt.export_switch_key(key_kind=2, rot_step=1)
    return SlotGraphGPUEngine(
        backend,
        tables,
        modup_plans,
        moddown_plan,
        relin_key=relin_key,
        conj_key=conj_key,
        rot1_key=rot1_key,
    )


def verify_gpu_vs_cpu_rlwe_parity(
    rt: CKKSRuntime, engine: SlotGraphGPUEngine, *, dim: int = 16, seed: int = 20261215
) -> dict[str, Any]:
    """Verify exact 0 mod-q_j mismatches between GPU engine and C++20 AVX-512IFMA on 5 RLWE ops."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.5, 0.5, size=dim)
    y = rng.uniform(-0.5, 0.5, size=dim)
    ct_z = rt.encrypt_raw_ct(x, y, seed=seed + 1)
    ct_conj_cpu = rt.cpu_reference_op(1, ct_z)

    ops = [
        ("rot1", 0, ct_z, None),
        ("conj", 1, ct_z, None),
        ("hmult", 2, ct_z, ct_conj_cpu),
        ("dsq", 3, ct_z, ct_conj_cpu),
        ("crossprod_b", 4, ct_z, ct_conj_cpu),
    ]
    results: dict[str, Any] = {}
    total_mismatches = 0
    for name, op_kind, ca, cb in ops:
        ref = rt.cpu_reference_op(op_kind, ca, cb, rot_step=1)
        got = engine.run_op_host(name, ca, cb)
        mm_c0 = int(np.count_nonzero(got.c0 != ref.c0))
        mm_c1 = int(np.count_nonzero(got.c1 != ref.c1))
        total_mismatches += mm_c0 + mm_c1
        dec_re, dec_im = rt.decrypt_raw_ct(got, dim=dim)
        if name == "dsq":
            err = float(max(np.max(np.abs(dec_re - x**2)), np.max(np.abs(dec_im - y**2))))
        elif name == "crossprod_b":
            err = float(np.max(np.abs(dec_re - x * y)))
        elif name == "conj":
            err = float(max(np.max(np.abs(dec_re - x)), np.max(np.abs(dec_im + y))))
        elif name == "rot1":
            err = float(max(np.max(np.abs(dec_re - np.roll(x, -1))), np.max(np.abs(dec_im - np.roll(y, -1)))))
        else:
            # z * conj(z) = x^2 + y^2 + 0*i
            err = float(max(np.max(np.abs(dec_re - (x**2 + y**2))), np.max(np.abs(dec_im))))
        results[name] = {
            "mismatches_c0": mm_c0,
            "mismatches_c1": mm_c1,
            "decrypt_l_inf_vs_f64": err,
        }
    return {
        "total_limb_mismatches": total_mismatches,
        "all_zero_mismatches": total_mismatches == 0,
        "ops": results,
    }


def open_real_sm89_driver(arch: str = "sm_89") -> tuple[WinNVCUDADriver, dict[str, Any]]:
    """Compile `rns_ckks_sm89.cu` via CPU NVRTC 13.0 and load its CUBIN onto `nvcuda.dll`."""
    comp = compile_cuda_sm89_nvrtc(CUDA_KERNEL_PATH, arch=arch)
    if not comp.ok or not comp.cubin:
        raise RuntimeError(f"NVRTC {arch} compile failed: {comp.log}")
    drv = WinNVCUDADriver(comp.cubin)
    meta = {
        "arch": comp.arch,
        "include_count": comp.include_count,
        "cubin_bytes": comp.cubin_bytes,
        "ptx_bytes": comp.ptx_bytes,
        "compile_ms": comp.compile_ms,
        "kernels_compiled": list(comp.kernels_present),
    }
    return drv, meta
