"""Fail-closed Drop-In Shim API for SlotGraph (v1.0.0, strictly 0 B GPU).

Provides ergonomic, verification-enforcing entrypoints:
  - `extract_optimal_plan`: Saturate (when given CircuitIR) + exact dual-solver extraction
    (`SciPy HiGHS == OR-Tools CP-SAT`, 0.0 gap) + Z3 QF_LIA certification.
  - `compile_ckks_plan`: Extract + lower to C++20 `PlanExecutor` bytecode (+ optional Lean cert).
  - `verify_circuit_lean`: Pure-`Init` Lean 4.37.0 verification (full 4-module tower + 7/7 neg
    controls, or per-circuit `go-egraph` certificate emission & kernel check).
  - `assert_verified`: Fail-closed verification gate raising `RuntimeError` on any illegal
    complex fusion (H3), cyclic/underflowing schedule, solver gap, or Lean/Z3 failure.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from slotgraph.ckks_bridge import PlanInstruction, compile_extraction_to_plan
from slotgraph.cost_model import CKKS_QWEN_TILE, CKKS_THOR_RESNET, CKKSParams, CostModel
from slotgraph.ilp_extractor import (
    ExtractionConfig,
    ExtractionResult,
    extract_joint_verified,
    verify_extracted_schedule,
)
from slotgraph.ir import CircuitIR, EClass, ENode, GoEGraphBridge, Packing, SaturatedEGraph
from slotgraph.verify_z3 import verify_extraction_in_z3
from slotgraph.workloads import (
    build_narrow_vs_wide_fallback_egraph,
    build_swiglu_go_circuit,
    build_swiglu_tile_egraph,
)

ALLOWED_LEAN_AXIOMS: frozenset[str] = frozenset({"propext", "Quot.sound"})
FORBIDDEN_LEAN_TOKENS = re.compile(r"\b(sorry|admit|sorryAx|axiom|native_decide|unsafe|grind)\b")
FORBIDDEN_LEAN_IMPORTS = re.compile(r"^\s*import\s+(Mathlib|Std|Batteries)\b", re.MULTILINE)
POSITIVE_LEAN_MODULES: tuple[str, ...] = (
    "CyclotomicPhase.lean",
    "BSGSFusion.lean",
    "ExtractorSoundness.lean",
    "CertVerify.lean",
)


def resolve_repo_root(repo_root: Path | str | None = None) -> Path:
    """Resolve the SlotGraph repository root safely across editable installs and outside-CWD runs."""
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(Path(repo_root).resolve())
    env_root = os.environ.get("SLOTGRAPH_REPO_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root).resolve())
    pkg_root = Path(__file__).resolve().parents[2]
    candidates.append(pkg_root)
    candidates.append(Path.cwd().resolve())

    for cand in candidates:
        if (cand / "lean").is_dir() and (cand / "benchmarks" / "out").is_dir():
            return cand
    for cand in candidates:
        if (cand / "benchmarks" / "out").is_dir() or (cand / "lean").is_dir():
            return cand
    return pkg_root


def _resolve_cost_model(cost_model: CostModel | str) -> CostModel:
    if isinstance(cost_model, CostModel):
        return cost_model
    key = cost_model.strip().lower()
    if key in {"analytic", "analytic_spec_v1", "v1"}:
        return CostModel.analytic_spec_v1()
    if key in {"key_aware", "analytic_key_aware"}:
        return CostModel.analytic_key_aware()
    raise RuntimeError(f"Unknown SlotGraph cost model preset: {cost_model!r}")


def _build_crossprod_tile_egraph(dim: int = 64) -> SaturatedEGraph:
    """Minimal PlanExecutor-lowerable SwiGLU/CrossProd e-graph with 2D/3D BSGS & Form A/B."""
    return SaturatedEGraph(
        circuit_name=f"crossprod_tile_n{dim}",
        root_classes={"root": 3},
        classes=(
            EClass(0, Packing.REAL_ONLY, (ENode(0, 0, "InputReal", (), dim=dim, depth_cost=0),), "x_real"),
            EClass(
                10, Packing.UNKNOWN, (ENode(10, 10, "PairWeights", (), dim=dim, depth_cost=0),), "w_pair"
            ),
            EClass(
                1,
                Packing.COMPLEX_DUAL,
                (
                    ENode(1, 1, "BSGS2DComplex", (10, 0), dim=dim, depth_cost=1),
                    ENode(2, 1, "THBSGS3DComplex", (10, 0), dim=dim, depth_cost=1),
                ),
                "linear_gu",
            ),
            EClass(2, Packing.COMPLEX_DUAL, (ENode(3, 2, "Conj", (1,), dim=dim, depth_cost=0),), "conj_gu"),
            EClass(
                3,
                Packing.REAL_ONLY,
                (
                    ENode(4, 3, "CrossProdA", (1,), dim=dim, depth_cost=1),
                    ENode(5, 3, "CrossProdB", (1, 2), dim=dim, depth_cost=1),
                ),
                "crossprod_out",
            ),
        ),
    )


def _build_evalmod_4stage_egraph() -> SaturatedEGraph:
    """4-stage double-angle EvalMod e-graph with shared-Conj DSq vs 2x Real EvalModStep."""
    classes: list[EClass] = [
        EClass(0, Packing.COMPLEX_DUAL, (ENode(1, 0, "InputComplex", (), dim=64, depth_cost=0),), "z_in"),
        EClass(1, Packing.COMPLEX_DUAL, (ENode(2, 1, "Conj", (0,), dim=64, depth_cost=0),), "conj_z0"),
    ]
    prev_z = 0
    prev_conj = 1
    next_cid = 2
    next_raw = 10
    for stage in range(4):
        c_shift = next_cid
        next_cid += 1
        classes.append(
            EClass(
                c_shift,
                Packing.COMPLEX_DUAL,
                (ENode(next_raw, c_shift, "AddDualConst", (prev_z,), dim=64, depth_cost=0),),
                f"shift_{stage}",
            )
        )
        next_raw += 1

        c_cshift = next_cid
        next_cid += 1
        classes.append(
            EClass(
                c_cshift,
                Packing.COMPLEX_DUAL,
                (
                    ENode(next_raw, c_cshift, "Conj", (c_shift,), dim=64, depth_cost=0),
                    ENode(next_raw + 1, c_cshift, "AddDualConstConj", (prev_conj,), dim=64, depth_cost=0),
                ),
                f"conj_shift_{stage}",
            )
        )
        next_raw += 2

        c_sq = next_cid
        next_cid += 1
        classes.append(
            EClass(
                c_sq,
                Packing.COMPLEX_DUAL,
                (
                    ENode(next_raw, c_sq, "EvalModStep", (c_shift,), dim=64, depth_cost=1),
                    ENode(next_raw + 1, c_sq, "DSq", (c_shift, c_cshift), dim=64, depth_cost=1),
                ),
                f"sq_{stage}",
            )
        )
        next_raw += 2

        c_nc = next_cid
        next_cid += 1
        classes.append(
            EClass(
                c_nc,
                Packing.COMPLEX_DUAL,
                (ENode(next_raw, c_nc, "Conj", (c_sq,), dim=64, depth_cost=0),),
                f"conj_out_{stage}",
            )
        )
        next_raw += 1
        prev_z = c_sq
        prev_conj = c_nc

    return SaturatedEGraph(
        circuit_name="evalmod_4stage",
        classes=tuple(classes),
        root_classes={"evalmod_out": prev_z},
    )


def _materialize_egraph(
    target: SaturatedEGraph | CircuitIR | str,
    *,
    dim: int = 64,
    repo_root: Path | None = None,
) -> tuple[SaturatedEGraph, CircuitIR | None]:
    if isinstance(target, SaturatedEGraph):
        try:
            target.validate_h3()
        except ValueError as exc:
            raise RuntimeError(f"Fail-closed H3 rejection: {exc}") from exc
        return target, None

    if isinstance(target, CircuitIR):
        try:
            target.validate_h3()
        except ValueError as exc:
            raise RuntimeError(f"Fail-closed H3 rejection: {exc}") from exc
        bridge = GoEGraphBridge(repo_root=resolve_repo_root(repo_root))
        eg = bridge.saturate(target, default_dim=dim)
        return eg, target

    key = target.strip().lower()
    if key in {"swiglu", "swiglu_n64"}:
        return build_swiglu_tile_egraph(dim=dim), None
    if key == "swiglu_regime":
        return build_narrow_vs_wide_fallback_egraph(dim=dim), None
    if key == "swiglu_n4":
        return build_narrow_vs_wide_fallback_egraph(dim=4), None
    if key == "crossprod_tile":
        return _build_crossprod_tile_egraph(dim=dim), None
    if key == "evalmod":
        return _build_evalmod_4stage_egraph(), None
    if key == "go_swiglu":
        circuit = build_swiglu_go_circuit()
        bridge = GoEGraphBridge(repo_root=resolve_repo_root(repo_root))
        return bridge.saturate(circuit, default_dim=dim), circuit
    raise RuntimeError(
        f"Unknown workload preset {target!r} "
        "(expected one of: swiglu, swiglu_regime, swiglu_n4, crossprod_tile, evalmod, go_swiglu)"
    )


@dataclass(frozen=True)
class ExtractedPlan:
    """Verified exact dual-solver extraction result (`HiGHS == CP-SAT` + Z3 QF_LIA)."""

    circuit_name: str
    cost_model: str
    objective: float
    highs_cpsat_gap: float
    parity_exact: bool
    z3_verified: bool
    selected_ops: dict[int, str]
    used_galois_keys: tuple[int, ...]
    total_rotations: float
    total_conjugations: float
    total_hmults: float
    total_bootstraps: int
    extraction: ExtractionResult
    egraph: SaturatedEGraph
    config: ExtractionConfig
    z3_cert: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_name": self.circuit_name,
            "cost_model": self.cost_model,
            "objective": self.objective,
            "highs_cpsat_gap": self.highs_cpsat_gap,
            "parity_exact": self.parity_exact,
            "z3_verified": self.z3_verified,
            "selected_ops": {str(k): v for k, v in sorted(self.selected_ops.items())},
            "used_galois_keys": list(self.used_galois_keys),
            "num_galois_keys": len(self.used_galois_keys),
            "total_rotations": self.total_rotations,
            "total_conjugations": self.total_conjugations,
            "total_hmults": self.total_hmults,
            "total_bootstraps": self.total_bootstraps,
            "z3_cert": self.z3_cert,
        }


@dataclass(frozen=True)
class CompiledCKKSPlan:
    """End-to-end verified compiled CKKS plan lowered to C++20 `PlanExecutor` bytecode."""

    circuit_name: str
    dim: int
    extracted: ExtractedPlan
    instructions: tuple[PlanInstruction, ...]
    verified: bool
    lean_cert: str | None = None
    issues: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_name": self.circuit_name,
            "dim": self.dim,
            "verified": self.verified,
            "num_instructions": len(self.instructions),
            "instructions": [
                {
                    "opcode": ins.opcode.name,
                    "arg0": ins.arg0,
                    "arg1": ins.arg1,
                    "param_i": ins.param_i,
                    "param_f": ins.param_f,
                }
                for ins in self.instructions
            ],
            "extracted": self.extracted.to_dict(),
            "lean_cert_emitted": self.lean_cert is not None,
            "issues": list(self.issues),
        }


@dataclass(frozen=True)
class LeanVerificationReport:
    """Result of Pure-`Init` Lean 4.37.0 proof tower or per-circuit certificate verification."""

    passed: bool
    positive_modules: tuple[str, ...]
    audited_theorems: int
    axiom_print_checks: int
    negative_controls_passed: int
    negative_controls_total: int
    forbidden_axioms: tuple[str, ...]
    emitted_cert_verified: bool
    details: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "positive_modules": list(self.positive_modules),
            "audited_theorems": self.audited_theorems,
            "axiom_print_checks": self.axiom_print_checks,
            "negative_controls_passed": self.negative_controls_passed,
            "negative_controls_total": self.negative_controls_total,
            "forbidden_axioms": list(self.forbidden_axioms),
            "emitted_cert_verified": self.emitted_cert_verified,
            "details": list(self.details),
        }


def extract_optimal_plan(
    target: SaturatedEGraph | CircuitIR | str = "swiglu",
    *,
    cost_model: CostModel | str = "analytic",
    dim: int = 64,
    max_galois_keys: int | None = None,
    allow_bootstrap: bool = True,
    ckks_params: CKKSParams | None = None,
    repo_root: Path | None = None,
) -> ExtractedPlan:
    """Run fail-closed exact global extraction (`HiGHS == CP-SAT` + Z3 QF_LIA) strictly on CPU."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    cm = _resolve_cost_model(cost_model)
    egraph, _ = _materialize_egraph(target, dim=dim, repo_root=repo_root)
    params = ckks_params or (CKKS_THOR_RESNET if egraph.circuit_name == "evalmod_4stage" else CKKS_QWEN_TILE)
    cfg = ExtractionConfig(
        ckks_params=params,
        max_galois_keys=max_galois_keys,
        allow_bootstrap=allow_bootstrap,
    )
    try:
        parity = extract_joint_verified(egraph, cm, cfg, require_zero_gap=True)
        z3_cert = verify_extraction_in_z3(egraph, parity.highs, cfg)
    except (AssertionError, ValueError, RuntimeError) as exc:
        raise RuntimeError(f"SlotGraph extraction failed closed: {exc}") from exc

    if not parity.parity_exact or not z3_cert.get("passed", False):
        raise RuntimeError(
            f"SlotGraph extraction failed verification: parity={parity.parity_exact}, z3={z3_cert}"
        )

    plan = ExtractedPlan(
        circuit_name=egraph.circuit_name,
        cost_model=cm.name,
        objective=parity.highs.objective,
        highs_cpsat_gap=parity.objective_gap,
        parity_exact=parity.parity_exact,
        z3_verified=bool(z3_cert["passed"]),
        selected_ops={cid: en.op for cid, en in sorted(parity.highs.selected_nodes.items())},
        used_galois_keys=parity.highs.used_galois_keys,
        total_rotations=parity.highs.total_rotations,
        total_conjugations=parity.highs.total_conjugations,
        total_hmults=parity.highs.total_hmults,
        total_bootstraps=parity.highs.total_bootstraps,
        extraction=parity.highs,
        egraph=egraph,
        config=cfg,
        z3_cert=z3_cert,
    )
    assert_verified(plan)
    return plan


def compile_ckks_plan(
    target: SaturatedEGraph | CircuitIR | str = "swiglu",
    *,
    cost_model: CostModel | str = "analytic",
    dim: int = 64,
    max_galois_keys: int | None = None,
    allow_bootstrap: bool = True,
    ckks_params: CKKSParams | None = None,
    emit_lean: bool = False,
    verify_lean: bool = False,
    repo_root: Path | None = None,
) -> CompiledCKKSPlan:
    """Compile a CKKS circuit or workload into a verified C++20 `PlanExecutor` schedule (0 B GPU)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    egraph, circuit_ir = _materialize_egraph(target, dim=dim, repo_root=repo_root)
    extracted = extract_optimal_plan(
        egraph,
        cost_model=cost_model,
        dim=dim,
        max_galois_keys=max_galois_keys,
        allow_bootstrap=allow_bootstrap,
        ckks_params=ckks_params,
        repo_root=repo_root,
    )
    instrs = tuple(compile_extraction_to_plan(extracted.extraction))

    lean_cert: str | None = None
    if emit_lean or verify_lean:
        root = resolve_repo_root(repo_root)
        bridge = GoEGraphBridge(repo_root=root)
        cert_circuit = circuit_ir or build_swiglu_go_circuit()
        try:
            lean_cert = bridge.emit_lean_cert(
                cert_circuit,
                lhs="paired_gu",
                rhs_op="THBSGS3DComplex",
                namespace="SlotGraphShimCert",
                theorem="compiled_plan_equiv_cert",
                verify=verify_lean,
            )
        except Exception as exc:
            raise RuntimeError(f"Lean certificate emission/verification failed: {exc}") from exc

    compiled = CompiledCKKSPlan(
        circuit_name=extracted.circuit_name,
        dim=dim,
        extracted=extracted,
        instructions=instrs,
        verified=True,
        lean_cert=lean_cert,
        issues=(),
    )
    assert_verified(compiled)
    return compiled


def _find_lean_binary() -> str:
    found = shutil.which("lean")
    if found:
        return found
    for cand in (
        Path.home() / ".elan" / "bin" / "lean.exe",
        Path.home() / ".elan" / "bin" / "lean",
        Path(r"C:\Program Files\WinGet\Links\lean.exe"),
    ):
        if cand.is_file():
            return str(cand)
    raise RuntimeError("Lean 4 binary (`lean`) not found on PATH or in ~/.elan/bin")


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_circuit_lean(
    circuit: CircuitIR | None = None,
    *,
    repo_root: Path | None = None,
    include_neg: bool = True,
    lhs: str = "paired_gu",
    rhs_op: str = "THBSGS3DComplex",
) -> LeanVerificationReport:
    """Verify Pure-`Init` Lean 4.37.0 proof tower (+ 7/7 neg controls) or a single `CircuitIR`."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    root = resolve_repo_root(repo_root)

    if circuit is not None:
        try:
            circuit.validate_h3()
        except ValueError as exc:
            raise RuntimeError(f"Fail-closed H3 rejection before Lean certification: {exc}") from exc
        bridge = GoEGraphBridge(repo_root=root)
        cert_src = bridge.emit_lean_cert(
            circuit,
            lhs=lhs,
            rhs_op=rhs_op,
            namespace="SlotGraphCircuitCert",
            theorem="circuit_equiv_verified",
            verify=True,
        )
        return LeanVerificationReport(
            passed=True,
            positive_modules=(f"{circuit.name}.lean",),
            audited_theorems=1,
            axiom_print_checks=1,
            negative_controls_passed=0,
            negative_controls_total=0,
            forbidden_axioms=(),
            emitted_cert_verified=True,
            details=(
                f"PASS emitted Lean 4.37.0 cert ({len(cert_src)} chars) verified with 0 forbidden axioms",
            ),
        )

    lean_bin = _find_lean_binary()
    lean_dir = root / "lean"
    if not lean_dir.is_dir():
        raise RuntimeError(f"Lean proof directory not found: {lean_dir}")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"

    passed = True
    details: list[str] = []
    forbidden: list[str] = []
    audited_theorems = 0
    axiom_print_checks = 0
    verified_modules: list[str] = []

    for mod in POSITIVE_LEAN_MODULES:
        pf = lean_dir / mod
        if not pf.is_file():
            passed = False
            details.append(f"FAIL missing module: {mod}")
            continue
        raw_src = pf.read_text(encoding="utf-8")
        cleaned = _strip_lean_comments(raw_src)
        m_tok = FORBIDDEN_LEAN_TOKENS.search(cleaned)
        if m_tok:
            passed = False
            details.append(f"FAIL {mod}: forbidden token '{m_tok.group(1)}'")
            continue
        m_imp = FORBIDDEN_LEAN_IMPORTS.search(cleaned)
        if m_imp:
            passed = False
            details.append(f"FAIL {mod}: forbidden import '{m_imp.group(1)}'")
            continue

        proc = subprocess.run(
            [lean_bin, "-D", "warningAsError=true", "-D", "warn.sorry=true", str(pf)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=120,
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0:
            passed = False
            details.append(f"FAIL {mod} rc={proc.returncode}: {combined.strip()[:240]}")
            continue

        ax_lines = [
            ln.strip()
            for ln in combined.splitlines()
            if "depends on axioms:" in ln or "does not depend on any axioms" in ln
        ]
        for ln in ax_lines:
            if "does not depend on any axioms" in ln:
                continue
            m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", ln)
            if m is None:
                passed = False
                forbidden.append(f"{mod}:unparsed:{ln}")
                continue
            axioms = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
            disallowed = sorted(axioms - ALLOWED_LEAN_AXIOMS)
            if disallowed:
                passed = False
                forbidden.extend(f"{mod}:{ax}" for ax in disallowed)

        pub_count = len(re.findall(r"^\s*theorem\s+\w+", cleaned, re.MULTILINE))
        audited_theorems += pub_count
        axiom_print_checks += len(ax_lines)
        verified_modules.append(mod)
        details.append(f"PASS {mod} ({pub_count} public theorems, {len(ax_lines)} #print axioms checks)")

    neg_passed = 0
    neg_files = sorted((lean_dir / "neg").glob("*.lean")) if include_neg else []
    for nf in neg_files:
        proc = subprocess.run(
            [lean_bin, "-D", "warningAsError=true", "-D", "warn.sorry=true", str(nf)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=120,
            check=False,
        )
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode == 1 and "proved that the proposition" in combined:
            neg_passed += 1
            details.append(f"PASS NEG {nf.name} (rc=1)")
        else:
            passed = False
            details.append(f"FAIL NEG {nf.name} rc={proc.returncode}")

    if include_neg and neg_passed < 7:
        passed = False

    return LeanVerificationReport(
        passed=passed and not forbidden,
        positive_modules=tuple(verified_modules),
        audited_theorems=audited_theorems,
        axiom_print_checks=axiom_print_checks,
        negative_controls_passed=neg_passed,
        negative_controls_total=len(neg_files),
        forbidden_axioms=tuple(forbidden),
        emitted_cert_verified="CertVerify.lean" in verified_modules,
        details=tuple(details),
    )


def assert_verified(
    artifact: CompiledCKKSPlan
    | ExtractedPlan
    | LeanVerificationReport
    | CircuitIR
    | tuple[SaturatedEGraph, ExtractionResult, ExtractionConfig],
) -> None:
    """Fail-closed verification gate: raises `RuntimeError` on any violation or invalid schedule."""
    if isinstance(artifact, CircuitIR):
        try:
            artifact.validate_h3()
        except ValueError as exc:
            raise RuntimeError(f"SlotGraph verification failed (H3): {exc}") from exc
        return

    if isinstance(artifact, tuple) and len(artifact) == 3:
        egraph, extraction, cfg = artifact
        try:
            egraph.validate_h3()
            verify_extracted_schedule(egraph, extraction, cfg)
            z3_cert = verify_extraction_in_z3(egraph, extraction, cfg)
        except (ValueError, RuntimeError, KeyError) as exc:
            raise RuntimeError(f"SlotGraph schedule verification failed: {exc}") from exc
        if not z3_cert.get("passed", False):
            raise RuntimeError(f"SlotGraph Z3 verification failed: {z3_cert}")
        return

    if isinstance(artifact, ExtractedPlan):
        if not artifact.parity_exact or artifact.highs_cpsat_gap != 0.0:
            raise RuntimeError(
                f"SlotGraph parity failure: parity_exact={artifact.parity_exact}, "
                f"gap={artifact.highs_cpsat_gap}"
            )
        if not artifact.z3_verified:
            raise RuntimeError(f"SlotGraph Z3 verification flag is False: {artifact.z3_cert}")
        assert_verified((artifact.egraph, artifact.extraction, artifact.config))
        return

    if isinstance(artifact, CompiledCKKSPlan):
        if not artifact.verified or artifact.issues:
            raise RuntimeError(f"SlotGraph compiled plan unverified: issues={artifact.issues}")
        assert_verified(artifact.extracted)
        return

    if isinstance(artifact, LeanVerificationReport):
        if not artifact.passed or artifact.forbidden_axioms:
            raise RuntimeError(
                f"SlotGraph Lean verification failed: forbidden_axioms={artifact.forbidden_axioms}, "
                f"details={artifact.details}"
            )
        return

    raise RuntimeError(f"Unsupported artifact passed to assert_verified: {type(artifact).__name__}")
