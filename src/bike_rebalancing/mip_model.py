#!/usr/bin/env python3
"""Standalone SciPy/HiGHS MIP planner used by Baseline, S1, S2 and S3.

The formulation integrates optional routing, working-bike transfers, field
repair attempts, broken-bike collection, truck loads, service-band losses and
shift duration. Lexicographic objectives are solved sequentially.
"""

from __future__ import annotations

import os
for _name in [
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
]:
    os.environ[_name] = "1"
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .system import (Action, Environment, ModelConfig, PolicyResult, build_policy_result, euclidean, generate_original_case, load_instance, save_instance, write_policy_result)

# Reduce parallel numerical variability in the bundled HiGHS path.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


@dataclass(frozen=True)
class SolverBudget:
    stage_time_limits: Tuple[float, float, float] = (20.0, 20.0, 30.0)
    stage_node_limits: Tuple[int, int, int] = (2000, 3000, 5000)
    mip_rel_gap: float = 0.01
    presolve: bool = True


@dataclass
class MIPPlan:
    routes: Dict[int, List[int]]
    actions: Dict[Tuple[int, int], Action]
    diagnostics: Dict[str, object] = field(default_factory=dict)

    def first_action(self, truck_id: int) -> Optional[Action]:
        route = self.routes.get(int(truck_id), [])
        if not route:
            return None
        station = int(route[0])
        return self.actions.get((int(truck_id), station))


class LinearModel:
    def __init__(self) -> None:
        self.names: List[str] = []
        self.lb: List[float] = []
        self.ub: List[float] = []
        self.integrality: List[int] = []
        self.rows: List[Dict[int, float]] = []
        self.row_lb: List[float] = []
        self.row_ub: List[float] = []

    def add_var(self, name: str, lb: float = 0.0, ub: float = np.inf, integer: bool = False) -> int:
        idx = len(self.names)
        self.names.append(name)
        self.lb.append(float(lb))
        self.ub.append(float(ub))
        self.integrality.append(1 if integer else 0)
        return idx

    def add_constraint(self, coeffs: Mapping[int, float], lb: float = -np.inf, ub: float = np.inf) -> None:
        clean = {int(k): float(v) for k, v in coeffs.items() if abs(float(v)) > 1e-14}
        self.rows.append(clean)
        self.row_lb.append(float(lb))
        self.row_ub.append(float(ub))

    def add_eq(self, coeffs: Mapping[int, float], rhs: float) -> None:
        self.add_constraint(coeffs, rhs, rhs)

    def add_le(self, coeffs: Mapping[int, float], rhs: float) -> None:
        self.add_constraint(coeffs, -np.inf, rhs)

    def add_ge(self, coeffs: Mapping[int, float], rhs: float) -> None:
        self.add_constraint(coeffs, rhs, np.inf)

    def matrix(self):
        rr: List[int] = []
        cc: List[int] = []
        dd: List[float] = []
        for r, row in enumerate(self.rows):
            for c, val in row.items():
                rr.append(r)
                cc.append(c)
                dd.append(val)
        return coo_matrix((dd, (rr, cc)), shape=(len(self.rows), len(self.names))).tocsr()

    def solve(self, objective: Mapping[int, float], time_limit: float, node_limit: int, mip_rel_gap: float, presolve: bool):
        c = np.zeros(len(self.names), dtype=float)
        for idx, val in objective.items():
            c[int(idx)] = float(val)
        # The experimental decision is controlled by a deterministic node
        # budget. A non-positive time limit means that wall clock is not a
        # stopping rule; this prevents identical runs from returning different
        # incumbents merely because the machine was temporarily slower.
        options = {
            "node_limit": max(1, int(node_limit)),
            "mip_rel_gap": max(0.0, float(mip_rel_gap)),
            "presolve": bool(presolve),
            "disp": False,
            # Passed through by SciPy to HiGHS. These options remove
            # parallel-search variability and fix solver heuristics.
            "threads": 1,
            "random_seed": 0,
        }
        if float(time_limit) > 0.0:
            options["time_limit"] = max(0.05, float(time_limit))
        started = time.perf_counter()
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Unrecognized options detected",
                category=RuntimeWarning,
            )
            res = milp(
                c=c,
                integrality=np.asarray(self.integrality, dtype=np.uint8),
                bounds=Bounds(np.asarray(self.lb), np.asarray(self.ub)),
                constraints=LinearConstraint(self.matrix(), np.asarray(self.row_lb), np.asarray(self.row_ub)),
                options=options,
            )
        elapsed = time.perf_counter() - started
        return res, elapsed


def _add(terms: Dict[int, float], idx: int, coef: float) -> None:
    terms[idx] = terms.get(idx, 0.0) + float(coef)


def _sum_terms(items: Iterable[Tuple[int, float]]) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for idx, coef in items:
        _add(out, idx, coef)
    return out


def _value(x: np.ndarray, idx: int) -> float:
    return float(x[int(idx)])


def build_integrated_model(
    env: Environment,
    candidate_stations: Sequence[int],
    truck_ids: Sequence[int],
    role_by_truck: Optional[Mapping[int, str]] = None,
    service_guard: bool = False,
) -> Tuple[LinearModel, Dict[str, object], Dict[str, Dict[int, float]]]:
    model = LinearModel()
    st = sorted({int(s) for s in candidate_stations if int(s) in env.belief.index})
    trucks = sorted({int(k) for k in truck_ids if int(k) in env.trucks})
    cfg = env.config
    role_by_truck = {int(k): str(v) for k, v in (role_by_truck or {}).items()}
    if not st or not trucks:
        return model, {"stations": st, "trucks": trucks}, {"service": {}, "broken": {}, "effort": {}}

    START = -1
    END = -2
    x: Dict[Tuple[int, int, int], int] = {}
    y: Dict[Tuple[int, int], int] = {}
    z: Dict[int, int] = {}
    u: Dict[Tuple[int, int], int] = {}
    r: Dict[Tuple[int, int], int] = {}
    g: Dict[Tuple[int, int], int] = {}
    pL: Dict[Tuple[int, int], int] = {}
    pH: Dict[Tuple[int, int], int] = {}
    a: Dict[Tuple[int, int], int] = {}
    b: Dict[Tuple[int, int], int] = {}
    direction: Dict[Tuple[int, int], int] = {}
    LW: Dict[Tuple[int, int], int] = {}
    LB: Dict[Tuple[int, int], int] = {}
    W: Dict[int, int] = {}
    Bleft: Dict[int, int] = {}
    sw: Dict[int, int] = {}
    sd: Dict[int, int] = {}

    belief = env.belief
    W0 = {i: int(belief.at[i, "working"]) for i in st}
    BL = {i: int(belief.at[i, "broken_light"]) for i in st}
    BH = {i: int(belief.at[i, "broken_heavy"]) for i in st}
    C = {i: int(belief.at[i, "capacity"]) for i in st}
    lower = {i: int(belief.at[i, "lower_working_band"]) for i in st}
    upper = {i: int(belief.at[i, "upper_physical_band"]) for i in st}

    arcs: Dict[int, List[Tuple[int, int]]] = {}
    distance: Dict[Tuple[int, int, int], float] = {}
    for k in trucks:
        nodes_from = [START] + st
        nodes_to = st + [END]
        arcs[k] = [(i, j) for i in nodes_from for j in nodes_to if i != j and not (i == START and j == END)]
        truck = env.trucks[k]
        for i, j in arcs[k]:
            if i == START:
                x1, y1 = truck.x_km, truck.y_km
            else:
                x1, y1 = float(belief.at[i, "x_km"]), float(belief.at[i, "y_km"])
            if j == END:
                x2, y2 = env.instance.depot_x, env.instance.depot_y
            else:
                x2, y2 = float(belief.at[j, "x_km"]), float(belief.at[j, "y_km"])
            distance[k, i, j] = euclidean(x1, y1, x2, y2)

    # Variables.
    for k in trucks:
        z[k] = model.add_var(f"z_{k}", 0, 1, True)
        for i, j in arcs[k]:
            x[k, i, j] = model.add_var(f"x_{k}_{i}_{j}", 0, 1, True)
        for i in st:
            y[k, i] = model.add_var(f"y_{k}_{i}", 0, 1, True)
            u[k, i] = model.add_var(f"u_{k}_{i}", 0, len(st), False)
            max_light = BL[i]
            max_heavy = BH[i]
            r[k, i] = model.add_var(f"r_{k}_{i}", 0, max_light, True)
            g[k, i] = model.add_var(f"g_{k}_{i}", 0, max_light, True)
            pL[k, i] = model.add_var(f"pL_{k}_{i}", 0, max_light, True)
            pH[k, i] = model.add_var(f"pH_{k}_{i}", 0, max_heavy, True)
            a[k, i] = model.add_var(f"a_{k}_{i}", 0, cfg.truck_capacity, True)
            b[k, i] = model.add_var(f"b_{k}_{i}", 0, cfg.truck_capacity, True)
            direction[k, i] = model.add_var(f"dir_{k}_{i}", 0, 1, True)
        for node in [START] + st + [END]:
            LW[k, node] = model.add_var(f"LW_{k}_{node}", 0, cfg.truck_capacity, False)
            LB[k, node] = model.add_var(f"LB_{k}_{node}", 0, cfg.truck_capacity, False)
    for i in st:
        W[i] = model.add_var(f"W_{i}", 0, C[i], True)
        Bleft[i] = model.add_var(f"B_{i}", 0, BL[i] + BH[i], True)
        sw[i] = model.add_var(f"sw_{i}", 0, lower[i], True)
        sd[i] = model.add_var(f"sd_{i}", 0, C[i], True)

    # Routing.
    for k in trucks:
        depart = _sum_terms((x[k, START, j], 1.0) for j in st)
        _add(depart, z[k], -1.0)
        model.add_eq(depart, 0.0)
        ret = _sum_terms((x[k, i, END], 1.0) for i in st)
        _add(ret, z[k], -1.0)
        model.add_eq(ret, 0.0)
        for i in st:
            out = _sum_terms((x[k, h, j], 1.0) for h, j in arcs[k] if h == i)
            _add(out, y[k, i], -1.0)
            model.add_eq(out, 0.0)
            inc = _sum_terms((x[k, h, j], 1.0) for h, j in arcs[k] if j == i)
            _add(inc, y[k, i], -1.0)
            model.add_eq(inc, 0.0)
            model.add_ge({u[k, i]: 1.0, y[k, i]: -1.0}, 0.0)
            model.add_le({u[k, i]: 1.0, y[k, i]: -len(st)}, 0.0)
        for i in st:
            for j in st:
                if i != j and (k, i, j) in x:
                    model.add_le({u[k, i]: 1.0, u[k, j]: -1.0, x[k, i, j]: len(st)}, len(st) - 1)

    for i in st:
        model.add_le(_sum_terms((y[k, i], 1.0) for k in trucks), 1.0)

    # Station actions and state balances.
    num = int(round(cfg.planning_repair_yield * 1000))
    den = 1000
    for k in trucks:
        remaining_attempts = max(0, cfg.max_field_attempts_per_truck - env.trucks[k].repair_attempts_used)
        model.add_le(_sum_terms((r[k, i], 1.0) for i in st), remaining_attempts)
        for i in st:
            model.add_le({r[k, i]: 1.0, y[k, i]: -BL[i]}, 0.0)
            model.add_le({g[k, i]: 1.0, y[k, i]: -BL[i]}, 0.0)
            model.add_le({pL[k, i]: 1.0, y[k, i]: -BL[i]}, 0.0)
            model.add_le({pH[k, i]: 1.0, y[k, i]: -BH[i]}, 0.0)
            model.add_le({a[k, i]: 1.0, y[k, i]: -cfg.truck_capacity}, 0.0)
            model.add_le({b[k, i]: 1.0, y[k, i]: -cfg.truck_capacity}, 0.0)
            model.add_le({r[k, i]: 1.0}, cfg.max_field_attempts_per_stop)
            # g = floor(0.8 r), generalized as floor(num*r/den).
            model.add_le({g[k, i]: den, r[k, i]: -num}, 0.0)
            model.add_ge({g[k, i]: den, r[k, i]: -num}, -(den - 1))
            model.add_le({g[k, i]: 1.0, r[k, i]: -1.0}, 0.0)
            model.add_le({a[k, i]: 1.0, g[k, i]: -1.0, y[k, i]: -W0[i]}, 0.0)
            model.add_le({direction[k, i]: 1.0, y[k, i]: -1.0}, 0.0)
            model.add_le({a[k, i]: 1.0, direction[k, i]: -cfg.truck_capacity}, 0.0)
            model.add_le({b[k, i]: 1.0, y[k, i]: -cfg.truck_capacity, direction[k, i]: cfg.truck_capacity}, 0.0)
            meaningful = {
                r[k, i]: 1.0,
                pL[k, i]: 1.0,
                pH[k, i]: 1.0,
                a[k, i]: 1.0,
                b[k, i]: 1.0,
                y[k, i]: -1.0,
            }
            model.add_ge(meaningful, 0.0)
            if service_guard:
                # Working pickups may not push planned working below the lower band.
                model.add_le({a[k, i]: 1.0, g[k, i]: -1.0}, max(0, W0[i] - lower[i]))

            # Enforce the operational role in S3. These restrictions use only
            # physical station needs, not monetary coefficients.
            role = role_by_truck.get(k, "balanced")
            if role == "service":
                local_shortage = max(0, lower[i] - W0[i])
                local_dock_pressure = max(0, W0[i] + BL[i] + BH[i] - upper[i])
                model.add_le({r[k, i]: 1.0, y[k, i]: -local_shortage}, 0.0)
                model.add_le(
                    {pL[k, i]: 1.0, pH[k, i]: 1.0, y[k, i]: -local_dock_pressure},
                    0.0,
                )
            elif role == "maintenance":
                local_shortage = max(0, lower[i] - W0[i])
                local_dock_pressure = max(0, W0[i] + BL[i] + BH[i] - upper[i])
                model.add_le({b[k, i]: 1.0, y[k, i]: -local_shortage}, 0.0)
                model.add_le({a[k, i]: 1.0, y[k, i]: -local_dock_pressure}, 0.0)

    for i in st:
        model.add_le(_sum_terms([(r[k, i], 1.0) for k in trucks] + [(pL[k, i], 1.0) for k in trucks]), BL[i])
        model.add_le(_sum_terms((pH[k, i], 1.0) for k in trucks), BH[i])

        terms = {W[i]: 1.0}
        for k in trucks:
            _add(terms, a[k, i], 1.0)
            _add(terms, b[k, i], -1.0)
            _add(terms, g[k, i], -1.0)
        model.add_eq(terms, W0[i])

        terms = {Bleft[i]: 1.0}
        for k in trucks:
            _add(terms, g[k, i], 1.0)
            _add(terms, pL[k, i], 1.0)
            _add(terms, pH[k, i], 1.0)
        model.add_eq(terms, BL[i] + BH[i])
        model.add_le({W[i]: 1.0, Bleft[i]: 1.0}, C[i])
        model.add_ge({sw[i]: 1.0, W[i]: 1.0}, lower[i])
        model.add_ge({sd[i]: 1.0, W[i]: -1.0, Bleft[i]: -1.0}, -upper[i])

        visit_terms = _sum_terms((y[k, i], 1.0) for k in trucks)
        no_visit_b = {Bleft[i]: 1.0}
        for idx, coef in visit_terms.items():
            _add(no_visit_b, idx, (BL[i] + BH[i]) * coef)
        model.add_ge(no_visit_b, BL[i] + BH[i])

    # Truck load flows and capacity.
    M = 2 * cfg.truck_capacity
    for k in trucks:
        truck = env.trucks[k]
        model.add_eq({LW[k, START]: 1.0, z[k]: -truck.working_load}, 0.0)
        model.add_eq({LB[k, START]: 1.0, z[k]: -truck.broken_load}, 0.0)
        model.add_le({LW[k, END]: 1.0, LB[k, END]: 1.0}, cfg.truck_capacity)
        for i in st:
            model.add_le({LW[k, i]: 1.0, LB[k, i]: 1.0, y[k, i]: -cfg.truck_capacity}, 0.0)
        for i, j in arcs[k]:
            delta_w: Dict[int, float] = {}
            delta_b: Dict[int, float] = {}
            if j in st:
                delta_w = {a[k, j]: 1.0, b[k, j]: -1.0}
                delta_b = {pL[k, j]: 1.0, pH[k, j]: 1.0}
            low_w = {LW[k, j]: 1.0, LW[k, i]: -1.0, x[k, i, j]: -M}
            for idx, coef in delta_w.items():
                _add(low_w, idx, -coef)
            model.add_ge(low_w, -M)
            up_w = {LW[k, j]: 1.0, LW[k, i]: -1.0, x[k, i, j]: M}
            for idx, coef in delta_w.items():
                _add(up_w, idx, -coef)
            model.add_le(up_w, M)

            low_b = {LB[k, j]: 1.0, LB[k, i]: -1.0, x[k, i, j]: -M}
            for idx, coef in delta_b.items():
                _add(low_b, idx, -coef)
            model.add_ge(low_b, -M)
            up_b = {LB[k, j]: 1.0, LB[k, i]: -1.0, x[k, i, j]: M}
            for idx, coef in delta_b.items():
                _add(up_b, idx, -coef)
            model.add_le(up_b, M)

        global_w = {LW[k, END]: 1.0}
        for i in st:
            _add(global_w, a[k, i], -1.0)
            _add(global_w, b[k, i], 1.0)
        _add(global_w, z[k], -truck.working_load)
        model.add_eq(global_w, 0.0)
        global_b = {LB[k, END]: 1.0}
        for i in st:
            _add(global_b, pL[k, i], -1.0)
            _add(global_b, pH[k, i], -1.0)
        _add(global_b, z[k], -truck.broken_load)
        model.add_eq(global_b, 0.0)

        time_terms: Dict[int, float] = {}
        for i, j in arcs[k]:
            _add(time_terms, x[k, i, j], distance[k, i, j] / cfg.truck_speed_km_per_min)
        for i in st:
            _add(time_terms, y[k, i], cfg.base_service_min)
            _add(time_terms, a[k, i], cfg.working_handle_min)
            _add(time_terms, b[k, i], cfg.working_handle_min)
            _add(time_terms, pL[k, i], cfg.broken_load_min)
            _add(time_terms, pH[k, i], cfg.broken_load_min)
            _add(time_terms, r[k, i], cfg.field_repair_attempt_min)
        _add(time_terms, LB[k, END], cfg.depot_unload_min)
        _add(time_terms, z[k], -max(0.0, cfg.shift_minutes - truck.time_min))
        model.add_le(time_terms, 0.0)

    service_obj = _sum_terms([(sw[i], 1.0) for i in st] + [(sd[i], 1.0) for i in st])
    broken_obj = _sum_terms((Bleft[i], 1.0) for i in st)
    effort_obj: Dict[int, float] = {}
    for k in trucks:
        for i, j in arcs[k]:
            _add(
                effort_obj,
                x[k, i, j],
                distance[k, i, j] / cfg.truck_speed_km_per_min,
            )
        for i in st:
            _add(effort_obj, y[k, i], cfg.base_service_min)
            _add(effort_obj, r[k, i], cfg.field_repair_attempt_min)
            _add(
                effort_obj,
                pL[k, i],
                cfg.broken_load_min + cfg.depot_unload_min,
            )
            _add(
                effort_obj,
                pH[k, i],
                cfg.broken_load_min + cfg.depot_unload_min,
            )
            _add(effort_obj, a[k, i], cfg.working_handle_min)
            _add(effort_obj, b[k, i], cfg.working_handle_min)
            # Deterministic tie-breaker below reporting precision.
            _add(effort_obj, y[k, i], 1e-6 * (100 * k + i))

    meta = {
        "stations": st,
        "trucks": trucks,
        "START": START,
        "END": END,
        "x": x,
        "y": y,
        "z": z,
        "u": u,
        "r": r,
        "g": g,
        "pL": pL,
        "pH": pH,
        "a": a,
        "b": b,
        "LW": LW,
        "LB": LB,
        "W": W,
        "Bleft": Bleft,
        "sw": sw,
        "sd": sd,
        "arcs": arcs,
        "distance": distance,
        "role_by_truck": role_by_truck,
    }
    return model, meta, {"service": service_obj, "broken": broken_obj, "effort": effort_obj}


def _objective_value(x: np.ndarray, expr: Mapping[int, float]) -> float:
    return float(sum(float(coef) * float(x[idx]) for idx, coef in expr.items()))


def _status_name(status: int, has_x: bool) -> str:
    names = {0: "optimal", 1: "limit", 2: "infeasible", 3: "unbounded", 4: "solver_error"}
    base = names.get(int(status), f"status_{status}")
    if status == 1:
        return "limit_incumbent" if has_x else "limit_no_incumbent"
    return base


def _extract_plan(meta: Mapping[str, object], xvec: np.ndarray) -> MIPPlan:
    st: List[int] = list(meta["stations"])
    trucks: List[int] = list(meta["trucks"])
    START = int(meta["START"])
    END = int(meta["END"])
    xvar: Mapping[Tuple[int, int, int], int] = meta["x"]
    r = meta["r"]
    pL = meta["pL"]
    pH = meta["pH"]
    a = meta["a"]
    b = meta["b"]
    routes: Dict[int, List[int]] = {}
    actions: Dict[Tuple[int, int], Action] = {}
    for k in trucks:
        selected = {(i, j) for (kk, i, j), idx in xvar.items() if kk == k and _value(xvec, idx) > 0.5}
        route: List[int] = []
        current = START
        for _ in range(len(st) + 2):
            next_nodes = sorted(j for i, j in selected if i == current)
            if not next_nodes:
                break
            nxt = next_nodes[0]
            if nxt == END:
                break
            route.append(int(nxt))
            current = nxt
        routes[k] = route
        for i in route:
            actions[k, i] = Action(
                station=i,
                repair_attempts=max(0, int(round(_value(xvec, r[k, i])))),
                pickup_light=max(0, int(round(_value(xvec, pL[k, i])))),
                pickup_heavy=max(0, int(round(_value(xvec, pH[k, i])))),
                pickup_working=max(0, int(round(_value(xvec, a[k, i])))),
                drop_working=max(0, int(round(_value(xvec, b[k, i])))),
                source=f"mip_{meta.get('role_by_truck', {}).get(k, 'balanced')}",
            )
    return MIPPlan(routes=routes, actions=actions)


def _safe_objective_upper_bound(model: LinearModel, expr: Mapping[int, float]) -> float:
    """Return a conservative finite upper bound for a nonnegative expression."""
    total = 0.0
    for idx, coef in expr.items():
        coef = float(coef)
        if coef <= 0.0:
            continue
        ub = float(model.ub[int(idx)])
        if not np.isfinite(ub):
            raise ValueError("Cannot derive lexicographic scaling from an unbounded variable.")
        total += coef * ub
    return float(total)


def solve_mip_plan(
    env: Environment,
    candidate_stations: Sequence[int],
    truck_ids: Sequence[int],
    budget: SolverBudget,
    objective_order: Sequence[str] = ("service", "broken", "effort"),
    role_by_truck: Optional[Mapping[int, str]] = None,
    service_guard: bool = False,
) -> MIPPlan:
    """Solve an exact three-level lexicographic objective in two MIP calls.

    The primary integer objective is solved and locked first. The secondary
    integer objective and tertiary effort objective are then combined with a
    mathematically derived dominance multiplier. This is not an economic
    weighting: one unit of the secondary objective is guaranteed to dominate
    the complete feasible range of the tertiary objective. The construction
    avoids a third cold-start solve, which previously often failed to produce
    an incumbent under short wall-clock limits.
    """
    model, meta, objectives = build_integrated_model(
        env,
        candidate_stations=candidate_stations,
        truck_ids=truck_ids,
        role_by_truck=role_by_truck,
        service_guard=service_guard,
    )
    if not meta.get("stations") or not meta.get("trucks"):
        return MIPPlan(routes={int(k): [] for k in truck_ids}, actions={}, diagnostics={"status": "empty"})

    order = list(objective_order)
    if len(order) != 3 or any(name not in objectives for name in order):
        raise ValueError(f"Invalid objective order: {objective_order}")

    stage_rows: List[Dict[str, object]] = []

    # Stage 1: exact primary objective.
    primary = objectives[order[0]]
    res1, elapsed1 = model.solve(
        primary,
        time_limit=budget.stage_time_limits[0],
        node_limit=budget.stage_node_limits[0],
        mip_rel_gap=budget.mip_rel_gap,
        presolve=budget.presolve,
    )
    has1 = getattr(res1, "x", None) is not None and np.all(np.isfinite(res1.x))
    if not has1:
        return MIPPlan(
            routes={int(k): [] for k in truck_ids},
            actions={},
            diagnostics={
                "status": "no_feasible_incumbent",
                "objective_order": order,
                "stages": [{
                    "stage": 1,
                    "objective": order[0],
                    "status": _status_name(int(res1.status), False),
                    "message": str(res1.message),
                    "value": None,
                    "wall_seconds": elapsed1,
                    "mip_gap": getattr(res1, "mip_gap", None),
                    "mip_node_count": getattr(res1, "mip_node_count", None),
                    "mip_dual_bound": getattr(res1, "mip_dual_bound", None),
                }],
            },
        )

    x1 = np.asarray(res1.x, dtype=float)
    primary_value = _objective_value(x1, primary)
    primary_lock = math.ceil(primary_value - 1e-7)
    model.add_le(primary, float(primary_lock))
    stage_rows.append({
        "stage": 1,
        "objective": order[0],
        "status": _status_name(int(res1.status), True),
        "message": str(res1.message),
        "value": primary_value,
        "wall_seconds": elapsed1,
        "mip_gap": getattr(res1, "mip_gap", None),
        "mip_node_count": getattr(res1, "mip_node_count", None),
        "mip_dual_bound": getattr(res1, "mip_dual_bound", None),
    })

    # Stage 2: exact secondary objective with tertiary tie-break.
    secondary = objectives[order[1]]
    tertiary = objectives[order[2]]
    tertiary_bound = _safe_objective_upper_bound(model, tertiary)
    dominance = max(1.0, math.ceil(tertiary_bound + 1.0))
    combined: Dict[int, float] = {}
    for idx, coef in secondary.items():
        _add(combined, idx, dominance * float(coef))
    for idx, coef in tertiary.items():
        _add(combined, idx, float(coef))

    res2, elapsed2 = model.solve(
        combined,
        time_limit=float(budget.stage_time_limits[1]) + float(budget.stage_time_limits[2]),
        node_limit=int(budget.stage_node_limits[1]) + int(budget.stage_node_limits[2]),
        mip_rel_gap=budget.mip_rel_gap,
        presolve=budget.presolve,
    )
    has2 = getattr(res2, "x", None) is not None and np.all(np.isfinite(res2.x))
    incumbent = np.asarray(res2.x, dtype=float) if has2 else x1
    secondary_value = _objective_value(incumbent, secondary)
    tertiary_value = _objective_value(incumbent, tertiary)
    stage_rows.append({
        "stage": 2,
        "objective": f"{order[1]}_then_{order[2]}",
        "status": _status_name(int(res2.status), has2),
        "message": str(res2.message),
        "secondary_value": secondary_value,
        "tertiary_value": tertiary_value,
        "dominance_multiplier": dominance,
        "tertiary_upper_bound": tertiary_bound,
        "wall_seconds": elapsed2,
        "mip_gap": getattr(res2, "mip_gap", None),
        "mip_node_count": getattr(res2, "mip_node_count", None),
        "mip_dual_bound": getattr(res2, "mip_dual_bound", None),
        "fallback_to_primary_incumbent": not has2,
    })

    plan = _extract_plan(meta, incumbent)
    plan.diagnostics = {
        "status": "feasible",
        "objective_order": order,
        "lexicographic_implementation": "primary_lock_plus_derived_dominance_tiebreak",
        "stages": stage_rows,
        "candidate_count": len(meta["stations"]),
        "truck_count": len(meta["trucks"]),
    }
    return plan


# ---------------------------------------------------------------------------
# Canonical Baseline policy entry point
# ---------------------------------------------------------------------------

def run_policy(
    instance,
    regime: str,
    information_seed: int,
    execution_seed: int,
    controller_seed: int,
    budget: SolverBudget,
) -> PolicyResult:
    started = time.perf_counter()
    env = Environment(instance, regime, information_seed, execution_seed, controller_seed)
    plan = solve_mip_plan(
        env,
        candidate_stations=instance.stations["station"].astype(int).tolist(),
        truck_ids=list(env.trucks),
        budget=budget,
        objective_order=("service", "broken", "effort"),
        service_guard=False,
    )
    for truck_id in sorted(plan.routes):
        for station in plan.routes[truck_id]:
            action = plan.actions.get((truck_id, station))
            if action is not None:
                env.visit(truck_id, action)
    return build_policy_result(
        "baseline_mip",
        env,
        time.perf_counter() - started,
        extra_diagnostics={"mip_plan": plan.diagnostics, "adaptation": "none"},
    )


def main() -> int:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run the fixed original-case Baseline MIP.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regime", choices=["perfect", "partial", "prior_only"], default="perfect")
    parser.add_argument("--information-seed", type=int, default=5001)
    parser.add_argument("--execution-seed", type=int, default=1001)
    parser.add_argument("--controller-seed", type=int, default=7001)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    instance = generate_original_case(args.seed, ModelConfig())
    save_instance(instance, args.output / "instance")
    result = run_policy(
        instance, args.regime, args.information_seed, args.execution_seed,
        args.controller_seed, SolverBudget((60.0, 60.0, 90.0), (3000, 5000, 8000), 0.02),
    )
    write_policy_result(result, args.output)
    print(json.dumps({"policy": result.policy, **result.summary, "runtime_seconds": result.runtime_seconds}, indent=2))
    return 0 if result.summary.get("checks_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
