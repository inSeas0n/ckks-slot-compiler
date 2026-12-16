"""Typed SlotGraph IR and Go DRed-CC v2 e-graph bridge.

Enforces fail-closed mechanical wall H3 (`packing == REAL_ONLY` for complex-plaintext
linear fusion W1 + i*W2) and provides typed JSON serialization to/from `slotgraph-egraph`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class Packing(StrEnum):
    """Static ciphertext packing state lattice."""

    REAL_ONLY = "REAL_ONLY"
    COMPLEX_DUAL = "COMPLEX_DUAL"
    UNKNOWN = "UNKNOWN"


class Layout(StrEnum):
    """Slot tensor packing layout."""

    ROW = "ROW"
    COL = "COL"
    DIAG = "DIAG"
    BICYCLIC = "BICYCLIC"
    DUP = "DUP"


# Operators that never consume ciphertext multiplicative level (plain leaves or 0-level ops).
NON_CIPHERTEXT_OPS: frozenset[str] = frozenset(
    {"GroupTok", "Weight", "Const", "RotStep", "LayoutTag", "PairWeights"}
)

COMPLEX_FUSION_OPS: frozenset[str] = frozenset({"MatVecComplex", "BSGS2DComplex", "THBSGS3DComplex"})


@dataclass(frozen=True)
class CircuitNode:
    """Single typed node in a SlotGraph input circuit."""

    name: str
    op: str
    args: tuple[str, ...] = ()
    const: str = ""
    packing: Packing | None = None
    layout: Layout = Layout.ROW
    dim: int = 64
    scale_bits: int = 40
    hoist_group: str = ""
    rot_offsets: tuple[int, ...] = ()

    def to_go_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"name": self.name, "op": self.op}
        if self.args:
            payload["args"] = list(self.args)
        if self.const:
            payload["const"] = self.const
        if self.packing is not None and self.packing != Packing.UNKNOWN:
            payload["packing"] = str(self.packing)
        return payload


@dataclass(frozen=True)
class RotCompose:
    """Modular rotation offset composition fact (step_a + step_b) mod S = step_sum."""

    step_a: str
    step_b: str
    step_sum: str

    def to_go_dict(self) -> dict[str, str]:
        return {"step_a": self.step_a, "step_b": self.step_b, "step_sum": self.step_sum}


@dataclass(frozen=True)
class CircuitIR:
    """Complete typed SlotGraph input circuit."""

    name: str
    nodes: tuple[CircuitNode, ...]
    roots: tuple[str, ...]
    max_term_depth: int = 8
    disabled_groups: tuple[str, ...] = ()
    rot_composes: tuple[RotCompose, ...] = ()

    def node_map(self) -> dict[str, CircuitNode]:
        return {n.name: n for n in self.nodes}

    def validate_h3(self) -> None:
        """Fail-closed H3 check: reject complex-plaintext fusion on non-REAL_ONLY inputs."""
        inferred: dict[str, Packing] = {}
        for nd in self.nodes:
            if nd.packing is not None and nd.packing != Packing.UNKNOWN:
                p = nd.packing
            elif nd.op == "InputReal" or nd.op in {"CrossProdA", "CrossProdB"}:
                p = Packing.REAL_ONLY
            elif nd.op == "InputComplex" or nd.op in (
                {"Pair", "DSq", "LaneSq", "PhaseM", "PhaseM3"} | COMPLEX_FUSION_OPS
            ):
                p = Packing.COMPLEX_DUAL
            elif nd.op in NON_CIPHERTEXT_OPS or not nd.args:
                p = Packing.UNKNOWN
            else:
                arg_packs = [inferred.get(a, Packing.UNKNOWN) for a in nd.args]
                ct_packs = [ap for ap in arg_packs if ap != Packing.UNKNOWN]
                p = ct_packs[0] if ct_packs else Packing.UNKNOWN

            if nd.op in COMPLEX_FUSION_OPS:
                if len(nd.args) != 2:
                    raise ValueError(f"H3 error: {nd.name} ({nd.op}) must have 2 args")
                x_pack = inferred.get(nd.args[1], Packing.UNKNOWN)
                if x_pack != Packing.REAL_ONLY:
                    raise ValueError(
                        f"H3 violation: {nd.op} node '{nd.name}' applied to '{nd.args[1]}' "
                        f"with packing={x_pack!r} (must be REAL_ONLY)"
                    )
            inferred[nd.name] = p

    def to_go_json(self) -> dict[str, Any]:
        self.validate_h3()
        payload: dict[str, Any] = {
            "name": self.name,
            "max_term_depth": self.max_term_depth,
            "nodes": [n.to_go_dict() for n in self.nodes],
            "roots": list(self.roots),
        }
        if self.disabled_groups:
            payload["disabled_groups"] = list(self.disabled_groups)
        if self.rot_composes:
            payload["rot_composes"] = [rc.to_go_dict() for rc in self.rot_composes]
        return payload


@dataclass(frozen=True)
class ENode:
    """One concrete candidate e-node inside an e-class."""

    raw_id: int
    class_id: int
    op: str
    children: tuple[int, ...]
    const_key: str = ""
    dim: int = 64
    n1: int = 0
    n2: int = 0
    n3: int = 0
    depth_cost: int = 0
    scale_bits: int = 40
    hoist_group: str = ""
    hoist_cost_override: float | None = None
    rot_keys: tuple[int, ...] = ()
    live_cts: int = 1
    custom_cost: float | None = None
    op_counts: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class EClass:
    """Equivalence class in a saturated SlotGraph e-graph."""

    class_id: int
    packing: Packing
    nodes: tuple[ENode, ...]
    label: str = ""


@dataclass(frozen=True)
class SaturatedEGraph:
    """Saturated e-graph ready for exact joint ILP/CP-SAT extraction."""

    circuit_name: str
    classes: tuple[EClass, ...]
    root_classes: dict[str, int]
    active_groups: tuple[str, ...] = ()
    named_terms: dict[str, int] = field(default_factory=dict)
    epoch: int = 0
    stats: dict[str, Any] = field(default_factory=dict)

    def class_map(self) -> dict[int, EClass]:
        return {c.class_id: c for c in self.classes}

    def validate_h3(self) -> None:
        """Verify H3 invariant on the saturated e-graph before extraction."""
        cmap = self.class_map()
        for ec in self.classes:
            for en in ec.nodes:
                if en.op in COMPLEX_FUSION_OPS:
                    if len(en.children) < 2:
                        raise ValueError(f"H3 error: {en.op} missing ciphertext child")
                    x_cls = cmap[en.children[1]]
                    if x_cls.packing != Packing.REAL_ONLY:
                        raise ValueError(
                            f"H3 violation in e-graph: {en.op} (raw={en.raw_id}) reads "
                            f"class {x_cls.class_id} with packing={x_cls.packing}"
                        )

    @classmethod
    def from_go_json(
        cls,
        data: dict[str, Any],
        *,
        default_dim: int = 64,
        dim_by_class: dict[int, int] | None = None,
    ) -> SaturatedEGraph:
        """Parse exported JSON from `slotgraph-egraph` into a typed `SaturatedEGraph`."""
        named_terms = {str(k): int(v) for k, v in data.get("named_terms", {}).items()}
        root_classes = {str(k): int(v) for k, v in data.get("root_classes", {}).items()}
        raw_to_name = {v: k for k, v in named_terms.items()}

        classes: list[EClass] = []
        for raw_cls in data.get("classes", []):
            cid = int(raw_cls["class_id"])
            packing = Packing(str(raw_cls.get("packing", "UNKNOWN")))
            dim = (dim_by_class or {}).get(cid, default_dim)
            nodes: list[ENode] = []
            label = ""
            for rn in raw_cls.get("nodes", []):
                rid = int(rn["raw_id"])
                if not label and rid in raw_to_name:
                    label = raw_to_name[rid]
                op = str(rn["op"])
                children = tuple(int(c) for c in rn.get("children", []))
                depth = _default_depth_cost(op)
                nodes.append(
                    ENode(
                        raw_id=rid,
                        class_id=cid,
                        op=op,
                        children=children,
                        const_key=str(rn.get("const_key", "")),
                        dim=dim,
                        depth_cost=depth,
                    )
                )
            classes.append(EClass(class_id=cid, packing=packing, nodes=tuple(nodes), label=label))

        eg = cls(
            circuit_name=str(data.get("circuit_name", "")),
            classes=tuple(classes),
            root_classes=root_classes,
            active_groups=tuple(str(g) for g in data.get("active_groups", [])),
            named_terms=named_terms,
            epoch=int(data.get("epoch", 0)),
            stats=dict(data.get("stats", {})),
        )
        eg.validate_h3()
        return eg


def _default_depth_cost(op: str) -> int:
    """Multiplicative level consumption of each SlotGraph operator."""
    if op in {
        "InputReal",
        "InputComplex",
        "Weight",
        "Const",
        "RotStep",
        "LayoutTag",
        "GroupTok",
        "PairWeights",
        "Add",
        "Sub",
        "Neg",
        "AddDualConst",
        "AddDualConstConj",
        "Conj",
        "RotEven",
        "RotOdd",
        "PhaseM",
        "PhaseM3",
        "Pair",
        "ApplyRoll",
        "Bootstrap",
    }:
        return 0
    if op in {
        "PMultReal",
        "LaneSq",
        "DSq",
        "CrossProdA",
        "CrossProdB",
        "MatVec",
        "MatVecComplex",
        "BSGS2D",
        "BSGS2DComplex",
        "SharedBaby2D",
        "THBSGS3D",
        "THBSGS3DComplex",
        "EvalModStep",
        "EvalModDualStep",
    }:
        return 1
    if op in {"ChebyshevDual", "ChebyshevDualSharedSq"}:
        return 3
    return 1


class GoEGraphBridge:
    """Zero-GPU bridge to the pure-Go (`CGO_ENABLED=0`) `slotgraph-egraph` CLI."""

    def __init__(self, repo_root: Path | None = None) -> None:
        if repo_root is None:
            repo_root = Path(__file__).resolve().parents[2]
        self.repo_root = repo_root
        self.go_dir = repo_root / "go-egraph"
        exe_name = "slotgraph-egraph.exe" if sys.platform == "win32" else "slotgraph-egraph"
        self.exe_path = self.go_dir / "bin" / exe_name

    def ensure_binary(self) -> Path:
        if self.exe_path.is_file():
            return self.exe_path
        self.exe_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["CGO_ENABLED"] = "0"
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        subprocess.run(
            ["go", "build", "-trimpath", "-o", str(self.exe_path), "./cmd/slotgraph-egraph"],
            cwd=str(self.go_dir),
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return self.exe_path

    def _run_cli(self, args: list[str], stdin_data: str | None = None) -> str:
        exe = self.ensure_binary()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        proc = subprocess.run(
            [str(exe), *args],
            input=stdin_data,
            cwd=str(self.go_dir),
            env=env,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"slotgraph-egraph {' '.join(args)} failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        return proc.stdout

    def saturate(
        self,
        circuit: CircuitIR,
        *,
        disable_groups: tuple[str, ...] = (),
        default_dim: int = 64,
    ) -> SaturatedEGraph:
        cmd = ["saturate", "--in", "-", "--out", "-"]
        if disable_groups:
            cmd.extend(["--disable", ",".join(disable_groups)])
        stdout = self._run_cli(cmd, stdin_data=json.dumps(circuit.to_go_json()))
        return SaturatedEGraph.from_go_json(json.loads(stdout), default_dim=default_dim)

    def retract_ablation(self, circuit: CircuitIR, group_name: str) -> dict[str, Any]:
        cmd = ["retract-rule", "--in", "-", "--group", group_name, "--out", "-"]
        stdout = self._run_cli(cmd, stdin_data=json.dumps(circuit.to_go_json()))
        result: dict[str, Any] = json.loads(stdout)
        return result

    def emit_lean_cert(
        self,
        circuit: CircuitIR,
        *,
        lhs: str,
        rhs: str = "",
        rhs_op: str = "",
        retract_groups: tuple[str, ...] = (),
        namespace: str = "SlotGraphCert",
        theorem: str = "circuit_equiv_cert",
        verify: bool = True,
    ) -> str:
        cmd = [
            "emit-lean",
            "--in",
            "-",
            "--lhs",
            lhs,
            "--namespace",
            namespace,
            "--theorem",
            theorem,
            "--out",
            "-",
        ]
        if rhs:
            cmd.extend(["--rhs", rhs])
        if rhs_op:
            cmd.extend(["--rhs-op", rhs_op])
        if retract_groups:
            cmd.extend(["--retract", ",".join(retract_groups)])
        if verify:
            cmd.append("--verify")
        return self._run_cli(cmd, stdin_data=json.dumps(circuit.to_go_json()))
