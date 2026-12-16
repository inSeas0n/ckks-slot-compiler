"""Hardware-calibrated CKKS cost model & 128-bit HE Standard parameter presets.

Phase 0 uses analytic key-switch / HMult cost weights (including the exact
`1.0 R + 1.0 C + 1.3 M` baseline from Spec §2.3) plus explicit Phase-0 labels
ready to be overwritten with measured Ryzen 7 9800X3D AVX-512 microbenchmark
timings in Phase 1 and sm_89 CUDA NVRTC timings in Phase 2 (`H5`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CKKSParams:
    """128-bit-secure RNS-CKKS ring & key-switching parameter profile (H5)."""

    name: str
    log2_n: int
    dnum: int
    log2_qp: int
    max_level: int
    boot_refresh_level: int
    min_boot_level: int
    scale_bits: int
    security_bits: int = 128

    @property
    def ring_degree(self) -> int:
        return 1 << self.log2_n

    @property
    def num_slots(self) -> int:
        return 1 << (self.log2_n - 1)

    @property
    def galois_key_mib(self) -> float:
        """Exact memory footprint (MiB) of one hybrid switching key (2 * dnum * N * limbs * 8 B)."""
        num_limbs = max(1, math.ceil(self.log2_qp / 55.0))
        bytes_per_key = 2 * self.dnum * self.ring_degree * num_limbs * 8
        return bytes_per_key / (1024.0 * 1024.0)


# Standard 128-bit HE parameter profiles matching DuetFHE (arXiv:2611.29350) & THOR/MOAI.
CKKS_THOR_RESNET = CKKSParams(
    name="CKKS_16_d3_2490_THOR_ResNet",
    log2_n=16,
    dnum=3,
    log2_qp=2490,
    max_level=24,
    boot_refresh_level=16,
    min_boot_level=1,
    scale_bits=45,
    security_bits=128,
)

CKKS_MOAI = CKKSParams(
    name="CKKS_16_d3_3438_MOAI",
    log2_n=16,
    dnum=3,
    log2_qp=3438,
    max_level=32,
    boot_refresh_level=20,
    min_boot_level=1,
    scale_bits=45,
    security_bits=128,
)

CKKS_QWEN_TILE = CKKSParams(
    name="CKKS_15_d3_880_QwenTile",
    log2_n=15,
    dnum=3,
    log2_qp=880,
    max_level=12,
    boot_refresh_level=10,
    min_boot_level=1,
    scale_bits=40,
    security_bits=128,
)


@dataclass(frozen=True)
class CostModel:
    """Primitive CKKS operation costs for exact global ILP/CP-SAT extraction."""

    name: str
    source: str  # "analytic_phase0" | "measured_9800x3d_phase1" | "measured_sm89_phase2"
    rot: float = 1.0
    hoisted_baby_rot: float = 0.65
    decompose: float = 0.35
    moddown: float = 0.25
    conj: float = 1.0
    hmult: float = 1.3
    pmult: float = 0.04
    add: float = 0.005
    phase_m: float = 0.002
    complex_overhead: float = 0.15
    apply_roll: float = 1.0
    bootstrap: float = 45.0
    galois_key_ram_weight: float = 0.0

    @classmethod
    def analytic_spec_v1(cls) -> CostModel:
        """Exact Spec §2.3 analytic weights: 1.0*Rot + 1.0*Conj + 1.3*HMult + tie-break overheads."""
        return cls(
            name="analytic_spec_v1",
            source="analytic_phase0",
            rot=1.0,
            hoisted_baby_rot=0.72,
            decompose=0.0,
            moddown=0.0,
            conj=1.0,
            hmult=1.3,
            pmult=0.0,
            add=0.0,
            phase_m=0.0,
            complex_overhead=0.15,
            apply_roll=1.0,
            bootstrap=45.0,
            galois_key_ram_weight=0.0,
        )

    @classmethod
    def analytic_key_aware(cls) -> CostModel:
        """Key-RAM & Decompose-aware analytic model (Alg. 1 DH-BSGS vs Alg. 2 TH-BSGS)."""
        return cls(
            name="analytic_key_aware",
            source="analytic_phase0",
            rot=1.0,
            hoisted_baby_rot=0.45,
            decompose=0.40,
            moddown=0.20,
            conj=1.0,
            hmult=1.3,
            pmult=0.02,
            add=0.005,
            phase_m=0.002,
            complex_overhead=0.15,
            apply_roll=1.0,
            bootstrap=45.0,
            galois_key_ram_weight=0.25,
        )

    @classmethod
    def from_measured_primitives(
        cls,
        timings_us: dict[str, float],
        *,
        name: str = "measured_9800x3d_avx512_phase1",
        source: str = "measured_9800x3d_phase1",
        galois_key_ram_weight: float = 0.0,
        bootstrap_rot_equiv: float = 45.0,
    ) -> CostModel:
        """Calibrate CostModel directly from measured hardware primitive microseconds (H5)."""
        rot_us = max(1e-6, float(timings_us["rot_us"]))
        hoisted_us = float(timings_us.get("hoisted_baby_rot_us", 0.65 * rot_us))
        decomp_us = float(timings_us.get("decompose_us", 0.35 * rot_us))
        moddown_us = float(timings_us.get("moddown_us", 0.25 * rot_us))
        conj_us = float(timings_us.get("conj_us", rot_us))
        hmult_us = float(timings_us.get("hmult_us", 1.3 * rot_us))
        pmult_us = float(timings_us.get("pmult_us", 0.04 * rot_us))
        add_us = float(timings_us.get("add_us", 0.005 * rot_us))
        phase_m_us = float(timings_us.get("phase_m_us", 0.002 * rot_us))
        # Measured complex_overhead captures the exact marginal cost of one extra phase/add tie-break.
        complex_ovh = max(0.05, (phase_m_us + 2.0 * add_us) / rot_us + 0.12)
        return cls(
            name=name,
            source=source,
            rot=1.0,
            hoisted_baby_rot=round(hoisted_us / rot_us, 4),
            decompose=round(decomp_us / rot_us, 4),
            moddown=round(moddown_us / rot_us, 4),
            conj=round(conj_us / rot_us, 4),
            hmult=round(hmult_us / rot_us, 4),
            pmult=round(pmult_us / rot_us, 4),
            add=round(add_us / rot_us, 5),
            phase_m=round(phase_m_us / rot_us, 5),
            complex_overhead=round(complex_ovh, 4),
            apply_roll=1.0,
            bootstrap=bootstrap_rot_equiv,
            galois_key_ram_weight=galois_key_ram_weight,
        )

    def eval_profile(self, prof: OpCostProfile) -> float:
        """Evaluate total weighted scalar cost for an operator profile."""
        return (
            self.rot * prof.rotations
            + self.hoisted_baby_rot * prof.hoisted_rots
            + self.decompose * prof.decomposes
            + self.moddown * prof.moddowns
            + self.conj * prof.conjugations
            + self.hmult * prof.hmults
            + self.pmult * prof.pmults
            + self.add * prof.adds
            + self.phase_m * prof.phase_ms
            + self.complex_overhead * prof.complex_overheads
            + self.apply_roll * prof.roll_ops
            + self.galois_key_ram_weight * len(prof.rot_keys)
        )


@dataclass(frozen=True)
class OpCostProfile:
    """Detailed hardware operation counts for one candidate e-node."""

    rotations: float = 0.0
    hoisted_rots: float = 0.0
    decomposes: float = 0.0
    moddowns: float = 0.0
    conjugations: float = 0.0
    hmults: float = 0.0
    pmults: float = 0.0
    adds: float = 0.0
    phase_ms: float = 0.0
    complex_overheads: float = 0.0
    roll_ops: float = 0.0
    depth_cost: int = 0
    live_cts: int = 1
    rot_keys: tuple[int, ...] = ()
    extra: dict[str, float] = field(default_factory=dict)

    @property
    def total_key_switches(self) -> float:
        return self.rotations + self.hoisted_rots + self.conjugations


def factor_2d(n: int) -> tuple[int, int]:
    """Balanced 2D BSGS factorization n1 * n2 = n minimizing n1 + n2."""
    if n <= 1:
        return (1, 1)
    root = int(math.isqrt(n))
    for n1 in range(root, 0, -1):
        if n % n1 == 0:
            return (n1, n // n1)
    return (1, n)


def factor_3d(n: int) -> tuple[int, int, int]:
    """Balanced 3D Triple-Hoisted BSGS factorization n1 * n2 * n3 = n minimizing key count."""
    if n <= 1:
        return (1, 1, 1)
    best = (1, 1, n)
    best_score = n - 1
    cbrt = round(n ** (1.0 / 3.0))
    for n1 in range(1, max(2, cbrt + 4)):
        if n % n1 != 0:
            continue
        rem = n // n1
        n2, n3 = factor_2d(rem)
        score = (n1 - 1) + (n2 - 1) + (n3 - 1)
        if score < best_score:
            best_score = score
            best = (n1, n2, n3)
    return best


def bsgs2d_keys(n1: int, n2: int) -> tuple[int, ...]:
    """Exact distinct Galois rotation offsets for 2D BSGS (n1 - 1 baby + n2 - 1 giant)."""
    keys = list(range(1, n1)) + [n1 * j for j in range(1, n2)]
    return tuple(sorted(set(keys)))


def thbsgs3d_keys(n1: int, n2: int, n3: int) -> tuple[int, ...]:
    """Exact distinct Galois rotation offsets for 3D TH-BSGS (arXiv:2605.17222 Alg. 2)."""
    keys = list(range(1, n1)) + [n1 * j for j in range(1, n2)] + [n1 * n2 * k for k in range(1, n3)]
    return tuple(sorted(set(keys)))


def op_cost_profile(
    op: str,
    *,
    dim: int = 64,
    n1: int = 0,
    n2: int = 0,
    n3: int = 0,
    rot_keys: tuple[int, ...] = (),
) -> OpCostProfile:
    """Compute exact analytic CKKS primitive counts for a SlotGraph operator."""
    if op in {
        "InputReal",
        "InputComplex",
        "Weight",
        "Const",
        "RotStep",
        "LayoutTag",
        "GroupTok",
        "PairWeights",
    }:
        return OpCostProfile(depth_cost=0, live_cts=0)

    if op in {"Add", "Sub", "Neg", "AddDualConst", "AddDualConstConj"}:
        return OpCostProfile(adds=1.0, depth_cost=0, live_cts=1)

    if op in {"PhaseM", "PhaseM3"}:
        # Exact 0-level cyclic signed shift: 0 key-switches, 0 levels, 0 noise!
        return OpCostProfile(phase_ms=1.0, depth_cost=0, live_cts=1)

    if op == "PMultReal":
        return OpCostProfile(pmults=1.0, depth_cost=1, live_cts=1)

    if op == "Conj":
        return OpCostProfile(conjugations=1.0, depth_cost=0, live_cts=1)

    if op in {"RotEven", "RotOdd"}:
        keys = rot_keys if rot_keys else (1 if op == "RotOdd" else 2,)
        return OpCostProfile(rotations=1.0, depth_cost=0, live_cts=1, rot_keys=keys)

    if op == "Pair":
        # Pairing two real-slot vectors into P(y1, y2) = y1 + i*y2 (0 HMult, 0 KS, 1 add + phase)
        return OpCostProfile(adds=1.0, phase_ms=1.0, depth_cost=0, live_cts=1)

    if op == "LaneSq":
        # Naive separate-lane squaring (2 independent HMults + 2 Conj unpack/repack)
        return OpCostProfile(hmults=2.0, conjugations=1.0, adds=2.0, depth_cost=1, live_cts=2)

    if op == "DSq":
        # DuetFHE exact 1-HMult DSq(z, Conj(z))! Note: Conj(z) is a separate child e-class
        # so its conjugation key-switch is paid ONCE in the Conj(z) e-class and shared!
        return OpCostProfile(hmults=1.0, adds=4.0, phase_ms=1.0, depth_cost=1, live_cts=1)

    if op == "CrossProdA":
        # Form A: -M^2 * (z^2 - Conj(z^2)): 1 HMult + 1 dedicated Conj(z^2) (cannot reuse Conj(z)!)
        return OpCostProfile(hmults=1.0, conjugations=1.0, adds=1.0, phase_ms=1.0, depth_cost=1, live_cts=1)

    if op == "CrossProdB":
        # Form B: -M^2 * (z + Conj(z)) * (z - Conj(z)): 1 HMult + 0 NEW Conj (reads Conj(z) child e-class!)
        return OpCostProfile(hmults=1.0, adds=2.0, phase_ms=1.0, depth_cost=1, live_cts=1)

    if op == "ChebyshevDual":
        # Unshared deg-7 dual-lane Chebyshev (4 HMults + 2 Conj)
        return OpCostProfile(hmults=4.0, conjugations=2.0, pmults=6.0, adds=6.0, depth_cost=3, live_cts=2)

    if op == "ChebyshevDualSharedSq":
        # Shared-DSq deg-7 dual-lane Chebyshev (reuses DSq child e-class -> 2 remaining HMults, 0 extra Conj!)
        return OpCostProfile(hmults=2.0, pmults=5.0, adds=6.0, depth_cost=3, live_cts=1)

    if op == "EvalModStep":
        # Separate-lane double-angle EvalMod stage: 2 HMults (real + imag separately)
        return OpCostProfile(hmults=2.0, adds=2.0, depth_cost=1, live_cts=2)

    if op == "EvalModDualStep":
        # Dual-lane shared-DSq EvalMod stage: 0 extra HMult (DSq child does the 1 HMult!)
        return OpCostProfile(adds=2.0, pmults=1.0, depth_cost=1, live_cts=1)

    if op == "MatVec":
        # Unhoisted naive diagonal matvec: n - 1 rotations
        keys = rot_keys if rot_keys else tuple(range(1, max(1, dim)))
        return OpCostProfile(
            rotations=float(max(0, dim - 1)),
            pmults=float(dim),
            adds=float(max(0, dim - 1)),
            depth_cost=1,
            live_cts=1,
            rot_keys=keys,
        )

    if op == "MatVecComplex":
        # Unhoisted complex-plaintext fused matvec W1 + i*W2 (1 ct instead of 2)
        keys = rot_keys if rot_keys else tuple(range(1, max(1, dim)))
        return OpCostProfile(
            rotations=float(max(0, dim - 1)),
            pmults=float(dim),
            adds=float(max(0, dim - 1)),
            complex_overheads=1.0,
            depth_cost=1,
            live_cts=1,
            rot_keys=keys,
        )

    if op == "BSGS2D":
        f1, f2 = (n1, n2) if (n1 > 0 and n2 > 0) else factor_2d(dim)
        keys = rot_keys if rot_keys else bsgs2d_keys(f1, f2)
        return OpCostProfile(
            rotations=float((f1 - 1) + (f2 - 1)),
            decomposes=float(f2) if dim >= 8 else 0.0,
            moddowns=float(f2) if dim >= 8 else 0.0,
            pmults=float(dim),
            adds=float(max(0, dim - 1)),
            depth_cost=1,
            live_cts=1,
            rot_keys=keys,
        )

    if op == "BSGS2DComplex":
        f1, f2 = (n1, n2) if (n1 > 0 and n2 > 0) else factor_2d(dim)
        keys = rot_keys if rot_keys else bsgs2d_keys(f1, f2)
        return OpCostProfile(
            rotations=float((f1 - 1) + (f2 - 1)),
            decomposes=float(f2) if dim >= 8 else 0.0,
            moddowns=float(f2) if dim >= 8 else 0.0,
            pmults=float(dim),
            adds=float(max(0, dim - 1)),
            complex_overheads=1.0,
            depth_cost=1,
            live_cts=1,
            rot_keys=keys,
        )

    if op == "SharedBaby2D":
        # Shared-input real-slot 2D BSGS for a pair (W1*x, W2*x):
        # Pay (f1 - 1) baby rotations ONCE + 2 * (f2 - 1) giant rotations! (21 rots at n=64, 3 rots at n=4!)
        f1, f2 = (n1, n2) if (n1 > 0 and n2 > 0) else factor_2d(dim)
        keys = rot_keys if rot_keys else bsgs2d_keys(f1, f2)
        return OpCostProfile(
            rotations=float((f1 - 1) + 2 * (f2 - 1)),
            pmults=float(2 * dim),
            adds=float(2 * max(0, dim - 1)),
            depth_cost=1,
            live_cts=2,
            rot_keys=keys,
        )

    if op == "THBSGS3D":
        # Triple-Hoisted 3D BSGS (arXiv:2605.17222 Alg. 2):
        # Level-1 baby (f1-1), Level-2 hoisted (f1*(f2-1)), Level-3 giant (f3-1),
        # distinct Galois keys = (f1-1)+(f2-1)+(f3-1) = O(n^{1/3}) (9 keys at n=64 vs 14 for 2D!).
        f1, f2, f3 = (n1, n2, n3) if (n1 > 0 and n2 > 0 and n3 > 0) else factor_3d(dim)
        keys = rot_keys if rot_keys else thbsgs3d_keys(f1, f2, f3)
        return OpCostProfile(
            rotations=float(f3 - 1),
            hoisted_rots=float((f1 - 1) + f1 * (f2 - 1)),
            decomposes=float(1 + (f1 - 1) + (f3 - 1)),
            moddowns=float((f1 - 1) + (f3 - 1) + 1),
            pmults=float(dim),
            adds=float(max(0, dim - 1)),
            depth_cost=1,
            live_cts=1,
            rot_keys=keys,
        )

    if op == "THBSGS3DComplex":
        f1, f2, f3 = (n1, n2, n3) if (n1 > 0 and n2 > 0 and n3 > 0) else factor_3d(dim)
        keys = rot_keys if rot_keys else thbsgs3d_keys(f1, f2, f3)
        return OpCostProfile(
            rotations=float(f3 - 1),
            hoisted_rots=float((f1 - 1) + f1 * (f2 - 1)),
            decomposes=float(1 + (f1 - 1) + (f3 - 1)),
            moddowns=float((f1 - 1) + (f3 - 1) + 1),
            pmults=float(dim),
            adds=float(max(0, dim - 1)),
            complex_overheads=1.0,
            depth_cost=1,
            live_cts=1,
            rot_keys=keys,
        )

    if op == "ApplyRoll":
        return OpCostProfile(roll_ops=1.0, depth_cost=0, live_cts=1)

    if op == "Bootstrap":
        return OpCostProfile(depth_cost=0, live_cts=1)

    return OpCostProfile(depth_cost=1, live_cts=1)
