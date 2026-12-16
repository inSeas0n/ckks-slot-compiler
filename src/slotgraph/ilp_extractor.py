"""Exact Global Joint ILP (SciPy HiGHS) & CP-SAT (OR-Tools) E-Graph Extractor.

Jointly optimizes:
  1. E-node selection across equivalent complex-packed vs real-slot & BSGS/TH-BSGS forms,
  2. Common-subexpression sharing (conjugates and shared intermediates paid ONCE per e-class),
  3. Shared hoist-group amortization (shared baby-step Decompose paid ONCE per hoist group),
  4. Exact multiplicative-level assignment l_c in [0, L_max] + bootstrap insertion b_c in {0, 1},
  5. Strict DAG acyclicity via topological order variables t_c (Lean T3.3b),
  6. Galois rotation-key RAM budget (distinct rotation offsets <= K_max).

Solves with BOTH SciPy HiGHS MILP and OR-Tools CP-SAT using identically quantized integer
objective scaling, asserting exact 0.0 optimality gap parity on core circuits.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from slotgraph.cost_model import CKKS_QWEN_TILE, CKKSParams, CostModel, OpCostProfile, op_cost_profile
from slotgraph.ir import NON_CIPHERTEXT_OPS, EClass, ENode, SaturatedEGraph

COST_SCALE = 1000  # Exact integer milli-unit quantization for 0.0 HiGHS == CP-SAT parity


@dataclass(frozen=True)
class ExtractionConfig:
    """Constraints and solver settings for exact joint extraction."""

    ckks_params: CKKSParams = field(default_factory=lambda: CKKS_QWEN_TILE)
    max_galois_keys: int | None = None  # None = unlimited; int = strict RAM key-count cap
    allow_bootstrap: bool = True
    time_limit_sec: float = 15.0
    enforce_scale_alignment: bool = True


@dataclass(frozen=True)
class ExtractionResult:
    """Verified extraction schedule returned by either HiGHS or CP-SAT."""

    solver: str
    status: str
    objective: float
    objective_int: int
    selected_nodes: dict[int, ENode]  # class_id -> selected ENode
    levels: dict[int, int]  # class_id -> assigned remaining level l_c
    bootstraps: tuple[int, ...]  # class_ids with bootstrap inserted before execution
    topo_order: dict[int, int]  # class_id -> topological rank t_c
    used_galois_keys: tuple[int, ...]
    used_hoist_groups: tuple[str, ...]
    solve_ms: float
    total_rotations: float
    total_conjugations: float
    total_hmults: float
    total_bootstraps: int


@dataclass(frozen=True)
class DualSolverParityResult:
    """Paired SciPy HiGHS + OR-Tools CP-SAT solution with exact optimality gap audit."""

    highs: ExtractionResult
    cpsat: ExtractionResult
    objective_gap: float
    objective_int_gap: int
    parity_exact: bool


@dataclass(frozen=True)
class _PreparedProblem:
    egraph: SaturatedEGraph
    cost_model: CostModel
    config: ExtractionConfig
    classes: tuple[EClass, ...]
    class_idx: dict[int, int]
    enodes: tuple[ENode, ...]
    enode_profiles: tuple[OpCostProfile, ...]
    enode_cost_int: tuple[int, ...]
    boot_cost_int: int
    hoist_groups: tuple[str, ...]
    hoist_cost_int: tuple[int, ...]
    all_rot_keys: tuple[int, ...]
    is_ct_class: tuple[bool, ...]


def _prepare_problem(
    egraph: SaturatedEGraph,
    cost_model: CostModel,
    config: ExtractionConfig,
) -> _PreparedProblem:
    egraph.validate_h3()
    classes = tuple(sorted(egraph.classes, key=lambda c: c.class_id))
    class_idx = {c.class_id: i for i, c in enumerate(classes)}

    enodes: list[ENode] = []
    profiles: list[OpCostProfile] = []
    costs_int: list[int] = []
    hoist_map: dict[str, float] = {}
    rot_key_set: set[int] = set()
    is_ct_class: list[bool] = []

    for ec in classes:
        has_ct = any(n.op not in NON_CIPHERTEXT_OPS for n in ec.nodes)
        is_ct_class.append(has_ct)
        for en in ec.nodes:
            prof = op_cost_profile(
                en.op,
                dim=en.dim,
                n1=en.n1,
                n2=en.n2,
                n3=en.n3,
                rot_keys=en.rot_keys,
            )
            c_val = en.custom_cost if en.custom_cost is not None else cost_model.eval_profile(prof)
            enodes.append(en)
            profiles.append(prof)
            costs_int.append(int(round(c_val * COST_SCALE)))
            for k in prof.rot_keys:
                rot_key_set.add(k)
            if en.hoist_group:
                hc = en.hoist_cost_override if en.hoist_cost_override is not None else cost_model.decompose
                hoist_map[en.hoist_group] = max(hoist_map.get(en.hoist_group, 0.0), hc)

    hoist_groups = tuple(sorted(hoist_map.keys()))
    hoist_cost_int = tuple(int(round(hoist_map[g] * COST_SCALE)) for g in hoist_groups)
    all_rot_keys = tuple(sorted(rot_key_set))
    boot_cost_int = int(round(cost_model.bootstrap * COST_SCALE))

    return _PreparedProblem(
        egraph=egraph,
        cost_model=cost_model,
        config=config,
        classes=classes,
        class_idx=class_idx,
        enodes=tuple(enodes),
        enode_profiles=tuple(profiles),
        enode_cost_int=tuple(costs_int),
        boot_cost_int=boot_cost_int,
        hoist_groups=hoist_groups,
        hoist_cost_int=hoist_cost_int,
        all_rot_keys=all_rot_keys,
        is_ct_class=tuple(is_ct_class),
    )


def _summarize_solution(
    prob: _PreparedProblem,
    solver_name: str,
    status: str,
    selected_enode_indices: list[int],
    levels_by_cidx: dict[int, int],
    boot_cidxs: list[int],
    topo_by_cidx: dict[int, int],
    used_hoist_indices: list[int],
    used_key_indices: list[int],
    solve_ms: float,
) -> ExtractionResult:
    selected_nodes: dict[int, ENode] = {}
    total_rot = 0.0
    total_conj = 0.0
    total_hmult = 0.0
    obj_int = 0

    for ei in selected_enode_indices:
        en = prob.enodes[ei]
        prof = prob.enode_profiles[ei]
        selected_nodes[en.class_id] = en
        obj_int += prob.enode_cost_int[ei]
        total_rot += prof.rotations + prof.hoisted_rots
        total_conj += prof.conjugations
        total_hmult += prof.hmults

    boot_class_ids = tuple(sorted(prob.classes[ci].class_id for ci in boot_cidxs))
    obj_int += len(boot_class_ids) * prob.boot_cost_int

    used_hoists = tuple(prob.hoist_groups[hi] for hi in sorted(used_hoist_indices))
    for hi in used_hoist_indices:
        obj_int += prob.hoist_cost_int[hi]

    # Exact minimal required set of distinct Galois rotation keys across selected e-nodes
    req_key_set: set[int] = set()
    for ei in selected_enode_indices:
        req_key_set.update(prob.enode_profiles[ei].rot_keys)
    _ = used_key_indices  # constrained by sum(g_k) <= max_galois_keys in MILP/CP-SAT
    used_keys = tuple(sorted(req_key_set))
    levels = {prob.classes[ci].class_id: int(lv) for ci, lv in levels_by_cidx.items()}
    topo = {prob.classes[ci].class_id: int(tv) for ci, tv in topo_by_cidx.items()}

    res = ExtractionResult(
        solver=solver_name,
        status=status,
        objective=obj_int / COST_SCALE,
        objective_int=obj_int,
        selected_nodes=selected_nodes,
        levels=levels,
        bootstraps=boot_class_ids,
        topo_order=topo,
        used_galois_keys=used_keys,
        used_hoist_groups=used_hoists,
        solve_ms=solve_ms,
        total_rotations=total_rot,
        total_conjugations=total_conj,
        total_hmults=total_hmult,
        total_bootstraps=len(boot_class_ids),
    )
    verify_extracted_schedule(prob.egraph, res, prob.config)
    return res


def verify_extracted_schedule(
    egraph: SaturatedEGraph,
    res: ExtractionResult,
    config: ExtractionConfig,
) -> None:
    """Independent post-solve verifier enforcing DAG acyclicity, level safety, key budget & H3."""
    if res.status != "OPTIMAL":
        raise ValueError(f"Extraction status is not OPTIMAL: {res.status}")

    cmap = egraph.class_map()
    sel = res.selected_nodes
    boot_set = set(res.bootstraps)
    p = config.ckks_params

    # 1. Root coverage
    for rname, rcid in egraph.root_classes.items():
        if rcid not in sel:
            raise ValueError(f"Root '{rname}' (class {rcid}) not covered by extraction")

    # 2. Child closure, topological order, level monotonicity, and H3 safety
    in_deg: dict[int, int] = {cid: 0 for cid in sel}
    adj: dict[int, list[int]] = {cid: [] for cid in sel}
    req_keys: set[int] = set()

    for cid, en in sel.items():
        if en.class_id != cid:
            raise ValueError(f"Selected e-node class mismatch: {en.class_id} != {cid}")
        if cid in res.levels and not (0 <= res.levels[cid] <= p.max_level):
            raise ValueError(f"Level out of range on class {cid}: {res.levels[cid]}")

        prof = op_cost_profile(en.op, dim=en.dim, n1=en.n1, n2=en.n2, n3=en.n3, rot_keys=en.rot_keys)
        req_keys.update(prof.rot_keys)

        # H3 guard
        if en.op in {"MatVecComplex", "BSGS2DComplex", "THBSGS3DComplex"}:
            x_cls = cmap[en.children[1]]
            if x_cls.packing.value != "REAL_ONLY":
                raise ValueError(f"H3 violation in extracted schedule on {en.op} class {cid}")

        ct_children: list[int] = []
        for ch_cid in en.children:
            if ch_cid not in sel:
                raise ValueError(f"Selected class {cid} references unselected child class {ch_cid}")
            if ch_cid == cid:
                raise ValueError(f"Self-loop cycle on class {cid}")
            if res.topo_order[ch_cid] >= res.topo_order[cid]:
                raise ValueError(
                    f"Topological order violation: child {ch_cid} (t={res.topo_order[ch_cid]}) "
                    f">= parent {cid} (t={res.topo_order[cid]})"
                )
            adj[ch_cid].append(cid)
            in_deg[cid] += 1

            ch_node = sel[ch_cid]
            if ch_node.op not in NON_CIPHERTEXT_OPS:
                ct_children.append(ch_cid)
                if cid in boot_set:
                    if not config.allow_bootstrap:
                        raise ValueError(f"Bootstrap forbidden by config but inserted at class {cid}")
                    if res.levels[ch_cid] < p.min_boot_level:
                        raise ValueError(
                            f"Pre-bootstrap level underflow: class {ch_cid} level {res.levels[ch_cid]}"
                        )
                    if res.levels[cid] + en.depth_cost > p.boot_refresh_level:
                        raise ValueError(
                            f"Post-bootstrap level bound violated at class {cid}: "
                            f"{res.levels[cid]} + {en.depth_cost} > {p.boot_refresh_level}"
                        )
                else:
                    if res.levels[cid] + en.depth_cost > res.levels[ch_cid]:
                        raise ValueError(
                            f"Level underflow at class {cid} (depth={en.depth_cost}): "
                            f"l[{cid}]={res.levels[cid]}+{en.depth_cost} > l[{ch_cid}]={res.levels[ch_cid]}"
                        )

        if config.enforce_scale_alignment and en.op in {"Add", "Sub"} and len(ct_children) == 2:
            s0 = sel[ct_children[0]].scale_bits
            s1 = sel[ct_children[1]].scale_bits
            if s0 != s1:
                raise ValueError(f"Scale mismatch at additive merge class {cid}: {s0} != {s1}")

    # 3. Independent Kahn's topological sort acyclicity verification
    q: deque[int] = deque([cid for cid, d in in_deg.items() if d == 0])
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                q.append(v)
    if visited != len(sel):
        raise ValueError(f"Extracted graph is cyclic: visited {visited}/{len(sel)} nodes")

    # 4. Galois key RAM budget
    if config.max_galois_keys is not None and len(req_keys) > config.max_galois_keys:
        raise ValueError(f"Galois rotation key budget exceeded: {len(req_keys)} > {config.max_galois_keys}")


def solve_highs(
    egraph: SaturatedEGraph,
    cost_model: CostModel,
    config: ExtractionConfig | None = None,
) -> ExtractionResult:
    """Solve exact global joint extraction using SciPy's HiGHS MILP solver."""
    cfg = config or ExtractionConfig()
    prob = _prepare_problem(egraph, cost_model, cfg)
    t0 = time.perf_counter()

    n_cls = len(prob.classes)
    n_en = len(prob.enodes)
    n_hoist = len(prob.hoist_groups)
    n_keys = len(prob.all_rot_keys)
    p = cfg.ckks_params
    max_depth = max((en.depth_cost for en in prob.enodes), default=1)
    big_m_level = float(p.max_level + max_depth + 2)
    big_m_topo = float(n_cls + 1)

    # Variable layout:
    #   [0 .. n_en-1]                  : x_e (binary)
    #   [off_y .. off_y+n_cls-1]       : y_c (binary)
    #   [off_b .. off_b+n_cls-1]       : b_c (binary)
    #   [off_h .. off_h+n_hoist-1]     : h_p (binary)
    #   [off_g .. off_g+n_keys-1]      : g_k (binary)
    #   [off_l .. off_l+n_cls-1]       : l_c (integer in [0, L_max])
    #   [off_t .. off_t+n_cls-1]       : t_c (integer in [0, n_cls-1])
    off_x = 0
    off_y = off_x + n_en
    off_b = off_y + n_cls
    off_h = off_b + n_cls
    off_g = off_h + n_hoist
    off_l = off_g + n_keys
    off_t = off_l + n_cls
    n_vars = off_t + n_cls

    c_obj = np.zeros(n_vars, dtype=np.float64)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    integrality = np.ones(n_vars, dtype=np.int8)

    for ei in range(n_en):
        c_obj[off_x + ei] = float(prob.enode_cost_int[ei])
    for ci in range(n_cls):
        c_obj[off_b + ci] = float(prob.boot_cost_int)
        if not cfg.allow_bootstrap or not prob.is_ct_class[ci]:
            ub[off_b + ci] = 0.0
        ub[off_l + ci] = float(p.max_level)
        ub[off_t + ci] = float(max(0, n_cls - 1))
    for hi in range(n_hoist):
        c_obj[off_h + hi] = float(prob.hoist_cost_int[hi])

    # Root coverage: y_r = 1
    for rcid in egraph.root_classes.values():
        rci = prob.class_idx[rcid]
        lb[off_y + rci] = 1.0

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    c_lb: list[float] = []
    c_ub: list[float] = []

    def add_row(terms: list[tuple[int, float]], lo: float, hi: float) -> None:
        r_idx = len(c_lb)
        for col, val in terms:
            rows.append(r_idx)
            cols.append(col)
            vals.append(val)
        c_lb.append(lo)
        c_ub.append(hi)

    # 1. Exact selection: sum_{e in cls(c)} x_e - y_c == 0; and b_c - y_c <= 0
    enodes_by_cidx: list[list[int]] = [[] for _ in range(n_cls)]
    for ei, en in enumerate(prob.enodes):
        enodes_by_cidx[prob.class_idx[en.class_id]].append(ei)

    for ci in range(n_cls):
        terms = [(off_x + ei, 1.0) for ei in enodes_by_cidx[ci]]
        terms.append((off_y + ci, -1.0))
        add_row(terms, 0.0, 0.0)
        add_row([(off_b + ci, 1.0), (off_y + ci, -1.0)], -np.inf, 0.0)

    hoist_idx = {h: i for i, h in enumerate(prob.hoist_groups)}
    key_idx = {k: i for i, k in enumerate(prob.all_rot_keys)}

    # 2. Child activation, acyclicity, level monotonicity, hoist groups, and Galois keys
    for ei, en in enumerate(prob.enodes):
        ci = prob.class_idx[en.class_id]
        prof = prob.enode_profiles[ei]

        # Self-loop forbidden
        if any(ch_cid == en.class_id for ch_cid in en.children):
            ub[off_x + ei] = 0.0
            continue

        # Hoist group linkage: x_e - h_p <= 0
        if en.hoist_group:
            hi = hoist_idx[en.hoist_group]
            add_row([(off_x + ei, 1.0), (off_h + hi, -1.0)], -np.inf, 0.0)

        # Galois rotation key linkage: x_e - g_k <= 0
        for k in prof.rot_keys:
            ki = key_idx[k]
            add_row([(off_x + ei, 1.0), (off_g + ki, -1.0)], -np.inf, 0.0)

        seen_ch: set[int] = set()
        for ch_cid in en.children:
            ui = prob.class_idx[ch_cid]
            if ui in seen_ch:
                continue
            seen_ch.add(ui)

            # Child activation: x_e - y_u <= 0
            add_row([(off_x + ei, 1.0), (off_y + ui, -1.0)], -np.inf, 0.0)

            # DAG Acyclicity: t_u - t_c + M_t * x_e <= M_t - 1
            add_row(
                [(off_t + ui, 1.0), (off_t + ci, -1.0), (off_x + ei, big_m_topo)],
                -np.inf,
                big_m_topo - 1.0,
            )

            # Level constraints on ciphertext dependencies
            if prob.is_ct_class[ui] and prob.is_ct_class[ci]:
                d = float(en.depth_cost)
                # Case b_c = 0: l_c - l_u + M_L * x_e - M_L * b_c <= M_L - d
                add_row(
                    [
                        (off_l + ci, 1.0),
                        (off_l + ui, -1.0),
                        (off_x + ei, big_m_level),
                        (off_b + ci, -big_m_level),
                    ],
                    -np.inf,
                    big_m_level - d,
                )
                if cfg.allow_bootstrap:
                    # Case b_c = 1: l_c + M_L * x_e + M_L * b_c <= L_boot - d + 2*M_L
                    add_row(
                        [
                            (off_l + ci, 1.0),
                            (off_x + ei, big_m_level),
                            (off_b + ci, big_m_level),
                        ],
                        -np.inf,
                        float(p.boot_refresh_level) - d + 2.0 * big_m_level,
                    )
                    # Case b_c = 1: -l_u + M_L * x_e + M_L * b_c <= 2*M_L - min_boot_level
                    add_row(
                        [
                            (off_l + ui, -1.0),
                            (off_x + ei, big_m_level),
                            (off_b + ci, big_m_level),
                        ],
                        -np.inf,
                        2.0 * big_m_level - float(p.min_boot_level),
                    )

    # 3. Galois rotation-key RAM budget
    if cfg.max_galois_keys is not None and n_keys > 0:
        add_row(
            [(off_g + ki, 1.0) for ki in range(n_keys)],
            -np.inf,
            float(cfg.max_galois_keys),
        )

    a_mat = csc_matrix((vals, (rows, cols)), shape=(len(c_lb), n_vars))
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(a_mat, c_lb, c_ub),
        options={"time_limit": cfg.time_limit_sec, "mip_rel_gap": 0.0},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if not res.success or res.x is None:
        return ExtractionResult(
            solver="highs",
            status=f"INFEASIBLE_OR_ERR:{res.status}:{res.message}",
            objective=float("inf"),
            objective_int=0,
            selected_nodes={},
            levels={},
            bootstraps=(),
            topo_order={},
            used_galois_keys=(),
            used_hoist_groups=(),
            solve_ms=elapsed_ms,
            total_rotations=0.0,
            total_conjugations=0.0,
            total_hmults=0.0,
            total_bootstraps=0,
        )

    x_sol = res.x
    sel_enodes = [ei for ei in range(n_en) if x_sol[off_x + ei] > 0.5]
    active_cidxs = [ci for ci in range(n_cls) if x_sol[off_y + ci] > 0.5]
    boot_cidxs = [ci for ci in active_cidxs if x_sol[off_b + ci] > 0.5]
    levels_map = {ci: int(round(x_sol[off_l + ci])) for ci in active_cidxs}
    topo_map = {ci: int(round(x_sol[off_t + ci])) for ci in active_cidxs}
    hoist_used = [hi for hi in range(n_hoist) if x_sol[off_h + hi] > 0.5]
    keys_used = [ki for ki in range(n_keys) if x_sol[off_g + ki] > 0.5]

    return _summarize_solution(
        prob,
        "highs",
        "OPTIMAL",
        sel_enodes,
        levels_map,
        boot_cidxs,
        topo_map,
        hoist_used,
        keys_used,
        elapsed_ms,
    )


def solve_cpsat(
    egraph: SaturatedEGraph,
    cost_model: CostModel,
    config: ExtractionConfig | None = None,
) -> ExtractionResult:
    """Solve the identical exact global joint extraction problem using OR-Tools CP-SAT."""
    cfg = config or ExtractionConfig()
    prob = _prepare_problem(egraph, cost_model, cfg)
    t0 = time.perf_counter()

    model = cp_model.CpModel()
    n_cls = len(prob.classes)
    n_en = len(prob.enodes)
    n_hoist = len(prob.hoist_groups)
    n_keys = len(prob.all_rot_keys)
    p = cfg.ckks_params

    x = [model.new_bool_var(f"x_{ei}") for ei in range(n_en)]
    y = [model.new_bool_var(f"y_{ci}") for ci in range(n_cls)]
    b = [model.new_bool_var(f"b_{ci}") for ci in range(n_cls)]
    h = [model.new_bool_var(f"h_{hi}") for hi in range(n_hoist)]
    g = [model.new_bool_var(f"g_{ki}") for ki in range(n_keys)]
    lv = [model.new_int_var(0, p.max_level, f"l_{ci}") for ci in range(n_cls)]
    tp = [model.new_int_var(0, max(0, n_cls - 1), f"t_{ci}") for ci in range(n_cls)]

    for rcid in egraph.root_classes.values():
        model.add(y[prob.class_idx[rcid]] == 1)

    enodes_by_cidx: list[list[int]] = [[] for _ in range(n_cls)]
    for ei, en in enumerate(prob.enodes):
        enodes_by_cidx[prob.class_idx[en.class_id]].append(ei)

    for ci in range(n_cls):
        model.add(sum(x[ei] for ei in enodes_by_cidx[ci]) == y[ci])
        model.add(b[ci] <= y[ci])
        if not cfg.allow_bootstrap or not prob.is_ct_class[ci]:
            model.add(b[ci] == 0)

    hoist_idx = {hg: i for i, hg in enumerate(prob.hoist_groups)}
    key_idx = {k: i for i, k in enumerate(prob.all_rot_keys)}

    for ei, en in enumerate(prob.enodes):
        ci = prob.class_idx[en.class_id]
        prof = prob.enode_profiles[ei]

        if any(ch_cid == en.class_id for ch_cid in en.children):
            model.add(x[ei] == 0)
            continue

        if en.hoist_group:
            model.add(x[ei] <= h[hoist_idx[en.hoist_group]])

        for k in prof.rot_keys:
            model.add(x[ei] <= g[key_idx[k]])

        seen_ch: set[int] = set()
        for ch_cid in en.children:
            ui = prob.class_idx[ch_cid]
            if ui in seen_ch:
                continue
            seen_ch.add(ui)

            model.add(x[ei] <= y[ui])
            model.add(tp[ui] + 1 <= tp[ci]).only_enforce_if(x[ei])

            if prob.is_ct_class[ui] and prob.is_ct_class[ci]:
                d = en.depth_cost
                model.add(lv[ci] + d <= lv[ui]).only_enforce_if([x[ei], b[ci].negated()])
                if cfg.allow_bootstrap:
                    model.add(lv[ci] + d <= p.boot_refresh_level).only_enforce_if([x[ei], b[ci]])
                    model.add(lv[ui] >= p.min_boot_level).only_enforce_if([x[ei], b[ci]])

    if cfg.max_galois_keys is not None and n_keys > 0:
        model.add(sum(g) <= cfg.max_galois_keys)

    obj_terms = (
        [prob.enode_cost_int[ei] * x[ei] for ei in range(n_en)]
        + [prob.boot_cost_int * b[ci] for ci in range(n_cls)]
        + [prob.hoist_cost_int[hi] * h[hi] for hi in range(n_hoist)]
    )
    model.minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = cfg.time_limit_sec
    solver.parameters.num_workers = 1  # Deterministic exact optimality
    status_code = solver.solve(model)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if status_code != cp_model.OPTIMAL:
        return ExtractionResult(
            solver="cpsat",
            status=f"NON_OPTIMAL:{solver.status_name(status_code)}",
            objective=float("inf"),
            objective_int=0,
            selected_nodes={},
            levels={},
            bootstraps=(),
            topo_order={},
            used_galois_keys=(),
            used_hoist_groups=(),
            solve_ms=elapsed_ms,
            total_rotations=0.0,
            total_conjugations=0.0,
            total_hmults=0.0,
            total_bootstraps=0,
        )

    sel_enodes = [ei for ei in range(n_en) if solver.value(x[ei]) == 1]
    active_cidxs = [ci for ci in range(n_cls) if solver.value(y[ci]) == 1]
    boot_cidxs = [ci for ci in active_cidxs if solver.value(b[ci]) == 1]
    levels_map = {ci: int(solver.value(lv[ci])) for ci in active_cidxs}
    topo_map = {ci: int(solver.value(tp[ci])) for ci in active_cidxs}
    hoist_used = [hi for hi in range(n_hoist) if solver.value(h[hi]) == 1]
    keys_used = [ki for ki in range(n_keys) if solver.value(g[ki]) == 1]

    return _summarize_solution(
        prob,
        "cpsat",
        "OPTIMAL",
        sel_enodes,
        levels_map,
        boot_cidxs,
        topo_map,
        hoist_used,
        keys_used,
        elapsed_ms,
    )


def extract_joint_verified(
    egraph: SaturatedEGraph,
    cost_model: CostModel,
    config: ExtractionConfig | None = None,
    *,
    require_zero_gap: bool = True,
) -> DualSolverParityResult:
    """Solve with BOTH SciPy HiGHS and OR-Tools CP-SAT and assert 0.0 optimality gap parity."""
    cfg = config or ExtractionConfig()
    res_h = solve_highs(egraph, cost_model, cfg)
    res_c = solve_cpsat(egraph, cost_model, cfg)

    if res_h.status != "OPTIMAL" or res_c.status != "OPTIMAL":
        raise RuntimeError(f"Dual solver failure: highs={res_h.status}, cpsat={res_c.status}")

    int_gap = abs(res_h.objective_int - res_c.objective_int)
    gap = abs(res_h.objective - res_c.objective)
    exact = int_gap == 0
    if require_zero_gap and not exact:
        raise AssertionError(
            f"HiGHS vs CP-SAT optimality gap mismatch: highs={res_h.objective} "
            f"({res_h.objective_int}) vs cpsat={res_c.objective} ({res_c.objective_int})"
        )

    return DualSolverParityResult(
        highs=res_h,
        cpsat=res_c,
        objective_gap=gap,
        objective_int_gap=int_gap,
        parity_exact=exact,
    )
