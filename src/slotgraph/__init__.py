"""SlotGraph (E1): Proof-Carrying Cross-Layer CKKS Complex-Slot & Matrix Packing Compiler."""

from __future__ import annotations

__version__ = "1.0.0"

from slotgraph.shim import (  # noqa: E402
    CompiledCKKSPlan,
    ExtractedPlan,
    LeanVerificationReport,
    assert_verified,
    compile_ckks_plan,
    extract_optimal_plan,
    verify_circuit_lean,
)

__all__ = [
    "CompiledCKKSPlan",
    "ExtractedPlan",
    "LeanVerificationReport",
    "__version__",
    "assert_verified",
    "compile_ckks_plan",
    "extract_optimal_plan",
    "verify_circuit_lean",
]
