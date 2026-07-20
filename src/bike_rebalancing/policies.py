#!/usr/bin/env python3
"""Operational policies evaluated in the bike-rebalancing study.

S1, S2, S3, and the Simheuristic are kept in one module so that their
shared feasibility and execution logic remains easy to inspect.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .system import (
    Action,
    Environment,
    PolicyResult,
    action_from_belief,
    build_policy_result,
    controller_rng,
    euclidean,
    service_components,
    station_service_loss,
    urgency_key,
)
from .mip_model import MIPPlan, SolverBudget, solve_mip_plan


@dataclass(frozen=True)
class S1Config:
    sweep_share: float = 0.25
    capacity_reserve: int = 3


@dataclass(frozen=True)
class RollingConfig:
    candidate_limit: int = 8
    max_epochs: int = 40
    revisit_cooldown_epochs: int = 2
    max_visits_per_station: int = 2
    role_specialisation_share: float = 0.25


@dataclass(frozen=True)
class SimheuristicConfig:
    horizon: int = 4
    rollouts: int = 6
    top_k: int = 5
    joint_candidate_limit: int = 12
    capacity_reserve: int = 5
    cvar_alpha: float = 0.90
    mean_service_safety_tolerance: float = 0.0
    minimum_cvar_improvement: float = 1.0
    minimum_service_improvement: float = 1.0
    minimum_broken_improvement: float = 1.0
    max_epochs: int = 40
    revisit_cooldown_epochs: int = 2
    max_visits_per_station: int = 2


@dataclass(frozen=True)
class RunBudget:
    """Cumulative MIP budget shared by all rolling solves in one policy run."""

    total_node_limit: int = 16000
    total_wall_seconds: float = 300.0


class BudgetTracker:
    def __init__(self, run_budget: RunBudget):
        self.run_budget = run_budget
        self.used_nodes = 0
        self.used_wall_seconds = 0.0
        self.calls = 0

    @property
    def exhausted(self) -> bool:
        # Node count, not machine-dependent wall clock, determines whether a
        # rolling policy may continue. Wall time is retained for reporting.
        return self.used_nodes >= self.run_budget.total_node_limit

    def allowance(self, base: SolverBudget) -> SolverBudget:
        remaining_nodes = max(3, self.run_budget.total_node_limit - self.used_nodes)
        base_nodes = list(base.stage_node_limits)
        node_scale = min(1.0, remaining_nodes / max(1, sum(base_nodes)))
        node_limits = tuple(max(1, int(math.floor(v * node_scale))) for v in base_nodes)
        # Preserve the caller's time-limit convention. In the study configuration the
        # values are zero, so only the deterministic node budget can stop a
        # solve.
        return SolverBudget(tuple(base.stage_time_limits), node_limits, base.mip_rel_gap, base.presolve)

    def consume(self, plan: MIPPlan) -> None:
        self.calls += 1
        stages = plan.diagnostics.get("stages", []) if isinstance(plan.diagnostics, dict) else []
        for row in stages:
            node_count = row.get("mip_node_count")
            if node_count is not None and np.isfinite(float(node_count)):
                self.used_nodes += max(0, int(node_count))
            wall = row.get("wall_seconds")
            if wall is not None and np.isfinite(float(wall)):
                self.used_wall_seconds += max(0.0, float(wall))

    def diagnostics(self) -> Dict[str, object]:
        return {
            "calls": self.calls,
            "used_nodes": self.used_nodes,
            "node_limit": self.run_budget.total_node_limit,
            "used_wall_seconds": self.used_wall_seconds,
            "wall_limit_seconds_reporting_only": self.run_budget.total_wall_seconds,
            "deterministic_node_budget": True,
            "exhausted": self.exhausted,
        }


def _attention_candidates(
    env: Environment,
    epoch: int,
    last_visit_epoch: Mapping[int, int],
    blocked: Iterable[int],
    cooldown: int,
    max_visits: int,
) -> List[int]:
    blocked_set = {int(x) for x in blocked}
    out: List[int] = []
    for station in env.belief.index:
        station = int(station)
        if station in blocked_set:
            continue
        if env.visit_count(station) >= max_visits:
            continue
        if env.visit_count(station) > 0 and epoch - int(last_visit_epoch.get(station, -10_000)) < cooldown:
            continue
        if env.station_needs_attention(station, include_broken=True):
            out.append(station)
    return out


def _ranked_union(
    env: Environment,
    trucks: Sequence[int],
    candidates: Sequence[int],
    candidate_limit: int,
    roles: Optional[Mapping[int, str]] = None,
) -> List[int]:
    """Create a compact but service-complete rolling candidate set.

    A short rolling model must contain both sides of a relocation: stations
    that need working bikes and stations from which working bikes can be
    collected. Ranking all stations by a single local loss measure can fill
    the candidate set with dock-pressure stations and omit recipients. The
    stratified construction therefore reserves places for recipients, donors,
    and broken-bike hotspots, then fills any remaining places by the best
    truck-specific urgency. The total MIP remains small enough for repeated
    replanning on the fixed 18-station case.
    """
    candidate_set = {int(s) for s in candidates}
    if not candidate_set:
        return []

    def parts(station: int) -> Tuple[int, int, int, int, float]:
        row = env.belief.loc[int(station)]
        working = int(row.working)
        broken = int(row.broken_total)
        lower = int(row.lower_working_band)
        upper = int(row.upper_physical_band)
        shortage = max(0, lower - working)
        donor = max(0, working - lower)
        dock = max(0, working + broken - upper)
        nearest = min(float(env.distance_to(k, station)) for k in trucks)
        return shortage, donor, dock, broken, nearest

    limit = min(len(candidate_set), max(4, int(candidate_limit)))
    selected: List[int] = []

    def add_ranked(rows: Sequence[int], quota: int) -> None:
        for station in rows:
            if station not in selected:
                selected.append(int(station))
            if len(selected) >= limit or quota <= 1:
                break
            quota -= 1

    # Roughly one third recipients, one third donors/dock relief, and the
    # remainder maintenance hotspots. Empty strata automatically release
    # their places to the final fill step.
    q_rec = max(2, int(math.ceil(limit / 3)))
    q_don = max(2, int(math.ceil(limit / 3)))
    q_brk = max(1, limit - q_rec - q_don)

    recipients = sorted(
        (s for s in candidate_set if parts(s)[0] > 0),
        key=lambda s: (-parts(s)[0], -parts(s)[3], parts(s)[4], s),
    )
    donors = sorted(
        (s for s in candidate_set if parts(s)[1] > 0 or parts(s)[2] > 0),
        key=lambda s: (-parts(s)[2], -parts(s)[1], -parts(s)[3], parts(s)[4], s),
    )
    broken_hotspots = sorted(
        (s for s in candidate_set if parts(s)[3] > 0),
        key=lambda s: (-parts(s)[3], -station_service_loss(env.belief.loc[s]), parts(s)[4], s),
    )

    add_ranked(recipients, q_rec)
    if len(selected) < limit:
        add_ranked(donors, q_don)
    if len(selected) < limit:
        add_ranked(broken_hotspots, q_brk)

    # Fill remaining places using the best urgency seen by any active truck.
    remaining = sorted(
        (s for s in candidate_set if s not in selected),
        key=lambda s: min(
            urgency_key(env, k, s, (roles or {}).get(int(k), "balanced"))
            for k in trucks
        ),
    )
    for station in remaining:
        if len(selected) >= limit:
            break
        selected.append(int(station))
    return sorted(selected)

def _synchronise_joint_epoch(env: Environment, active_trucks: Sequence[int]) -> float:
    """Advance shorter/idle truck clocks to the common replanning epoch.

    Joint actions are dispatched from one shared state and the next decision
    is taken only after the committed actions finish. Trucks that finish
    earlier wait without adding active operational effort. If waiting would
    make a safe depot return impossible, the truck returns immediately.
    """
    active = [int(k) for k in active_trucks if int(k) in env.trucks and not env.trucks[int(k)].returned_to_depot]
    if not active:
        return 0.0
    epoch_time = max(float(env.trucks[k].time_min) for k in active)
    for truck_id in active:
        truck = env.trucks[truck_id]
        if truck.time_min >= epoch_time - 1e-9:
            continue
        return_minutes = (
            euclidean(truck.x_km, truck.y_km, env.instance.depot_x, env.instance.depot_y)
            / env.config.truck_speed_km_per_min
            + env.config.depot_unload_min * truck.broken_load
        )
        if epoch_time + return_minutes <= env.config.shift_minutes + 1e-9:
            truck.time_min = epoch_time
        else:
            env.return_to_depot(truck_id)
    return epoch_time


def _execute_joint_first_actions(
    env: Environment,
    plan: MIPPlan,
    last_visit_epoch: Dict[int, int],
    epoch: int,
    blocked: set[int],
) -> int:
    active_trucks = [k for k, t in env.trucks.items() if not t.returned_to_depot]
    rows: List[Tuple[float, int, Action]] = []
    for truck_id in sorted(plan.routes):
        action = plan.first_action(truck_id)
        if action is None:
            continue
        projected = (
            env.trucks[truck_id].time_min
            + env.distance_to(truck_id, action.station) / env.config.truck_speed_km_per_min
            + env.estimated_action_service_minutes(action)
        )
        rows.append((projected, int(truck_id), action))
    committed = 0
    for _, truck_id, action in sorted(rows, key=lambda x: (x[0], x[1], x[2].station)):
        result = env.visit(truck_id, action)
        if result.feasible:
            committed += 1
            last_visit_epoch[int(action.station)] = int(epoch)
        else:
            blocked.add(int(action.station))
    _synchronise_joint_epoch(env, active_trucks)
    return committed


def _angular_sectors(env: Environment) -> Dict[int, List[int]]:
    depot_x, depot_y = env.instance.depot_x, env.instance.depot_y
    trucks = sorted(env.trucks)
    sectors: Dict[int, List[Tuple[int, float, float]]] = {k: [] for k in trucks}
    for station, row in env.belief.iterrows():
        angle = (math.atan2(float(row.y_km) - depot_y, float(row.x_km) - depot_x) + 2 * math.pi) % (2 * math.pi)
        radius = euclidean(depot_x, depot_y, float(row.x_km), float(row.y_km))
        sector_idx = min(len(trucks) - 1, int(angle / (2 * math.pi / len(trucks))))
        sectors[trucks[sector_idx]].append((int(station), angle, radius))
    return {
        k: [station for station, _, _ in sorted(values, key=lambda item: (item[1], item[2], item[0]))]
        for k, values in sectors.items()
    }


def run_s1(
    instance,
    regime: str,
    information_seed: int,
    execution_seed: int,
    controller_seed: int,
    budget: SolverBudget,
    config: S1Config = S1Config(),
) -> PolicyResult:
    """Exploration sweep followed by one integrated MIP.

    The sweep share is a maximum time budget, not a forced waiting period. A
    swept station may be revisited in Stage 2 if residual need remains.
    """
    started = time.perf_counter()
    env = Environment(instance, regime, information_seed, execution_seed, controller_seed)
    # Exploration has no value when the state is already observed exactly.
    # Under imperfect information, the original 25% share remains a maximum
    # budget rather than a compulsory phase length.
    sweep_horizon = (0.0 if regime == "perfect" else config.sweep_share * env.config.shift_minutes)
    sectors = _angular_sectors(env)
    stage1_visits = 0

    for truck_id in sorted(env.trucks):
        for station in sectors[truck_id]:
            local_role = "service" if station_service_loss(env.belief.loc[int(station)]) > 0 else "balanced"
            action = action_from_belief(
                env,
                truck_id,
                station,
                role=local_role,
                service_guard=True,
                capacity_reserve=0 if local_role == "service" else config.capacity_reserve,
            )
            travel = env.distance_to(truck_id, station) / env.config.truck_speed_km_per_min
            service = env.estimated_action_service_minutes(action)
            if env.trucks[truck_id].time_min + travel + service > sweep_horizon + 1e-9:
                break
            if not env.can_visit_and_return(truck_id, action):
                continue
            if env.visit(truck_id, action).feasible:
                stage1_visits += 1

    stage1_end_times = {k: float(env.trucks[k].time_min) for k in env.trucks}
    residual = [int(s) for s in env.belief.index if env.station_needs_attention(int(s), include_broken=True)]
    residual_revisit_candidates = [s for s in residual if env.visit_count(s) > 0]
    plan = solve_mip_plan(
        env,
        candidate_stations=residual,
        truck_ids=list(env.trucks),
        budget=budget,
        objective_order=("service", "broken", "effort"),
        service_guard=True,
    )
    for truck_id in sorted(plan.routes):
        for station in plan.routes[truck_id]:
            action = plan.actions.get((truck_id, station))
            if action is not None:
                env.visit(truck_id, action)

    return build_policy_result(
        "s1_exploration_two_stage",
        env,
        time.perf_counter() - started,
        extra_diagnostics={
            "sweep_share": config.sweep_share,
            "perfect_information_sweep_bypassed": regime == "perfect",
            "sweep_horizon_min": sweep_horizon,
            "stage1_visits": stage1_visits,
            "stage1_end_times": stage1_end_times,
            "artificial_waiting_removed": True,
            "residual_station_count": len(residual),
            "residual_revisit_candidate_count": len(residual_revisit_candidates),
            "stage2_mip": plan.diagnostics,
        },
    )


def run_s2(
    instance,
    regime: str,
    information_seed: int,
    execution_seed: int,
    controller_seed: int,
    base_budget: SolverBudget,
    run_budget: RunBudget,
    config: RollingConfig = RollingConfig(),
) -> PolicyResult:
    """Joint-fleet rolling MIP with controlled station revisits."""
    started = time.perf_counter()
    env = Environment(instance, regime, information_seed, execution_seed, controller_seed)
    tracker = BudgetTracker(run_budget)
    decisions: List[Dict[str, object]] = []
    last_visit_epoch: Dict[int, int] = {}
    blocked: set[int] = set()

    for epoch in range(1, config.max_epochs + 1):
        active = [k for k, t in env.trucks.items() if not t.returned_to_depot]
        candidates = _attention_candidates(
            env, epoch, last_visit_epoch, blocked,
            config.revisit_cooldown_epochs, config.max_visits_per_station,
        )
        if (
            not active or not candidates or tracker.exhausted
        ):
            break
        union = _ranked_union(env, active, candidates, config.candidate_limit)
        plan = solve_mip_plan(
            env,
            candidate_stations=union,
            truck_ids=active,
            budget=tracker.allowance(base_budget),
            objective_order=("service", "broken", "effort"),
            service_guard=True,
        )
        tracker.consume(plan)
        first_actions = {
            k: None if plan.first_action(k) is None else int(plan.first_action(k).station)
            for k in active
        }
        committed = _execute_joint_first_actions(env, plan, last_visit_epoch, epoch, blocked)
        decisions.append({
            "epoch": epoch,
            "active_trucks": active,
            "candidate_count": len(union),
            "first_actions": first_actions,
            "committed_actions": committed,
            "mip": plan.diagnostics,
        })
        if committed == 0:
            break

    return build_policy_result(
        "s2_rolling_mip",
        env,
        time.perf_counter() - started,
        extra_diagnostics={
            "joint_fleet_planning": True,
            "synchronised_joint_epochs": True,
            "controlled_revisit": True,
            "rolling_epochs": decisions,
            "solver_budget": tracker.diagnostics(),
        },
    )


def _base_roles(env: Environment) -> Dict[int, str]:
    trucks = sorted(env.trucks)
    split = (len(trucks) + 1) // 2
    return {k: ("service" if idx < split else "maintenance") for idx, k in enumerate(trucks)}


def _effective_roles(env: Environment, base_roles: Mapping[int, str]) -> Dict[int, str]:
    service_need = sum(station_service_loss(row) for _, row in env.belief.iterrows())
    broken_need = int(env.belief["broken_total"].sum())
    roles = dict(base_roles)
    if service_need > 2.5 * max(1, broken_need):
        roles = {k: ("service" if role == "service" else "balanced") for k, role in roles.items()}
    elif broken_need > 2.5 * max(1, service_need):
        roles = {k: ("maintenance" if role == "maintenance" else "balanced") for k, role in roles.items()}
    return roles


def run_s3(
    instance,
    regime: str,
    information_seed: int,
    execution_seed: int,
    controller_seed: int,
    base_budget: SolverBudget,
    run_budget: RunBudget,
    config: RollingConfig = RollingConfig(),
) -> PolicyResult:
    """Role-constrained, joint-fleet rolling MIP with adaptive role release."""
    started = time.perf_counter()
    env = Environment(instance, regime, information_seed, execution_seed, controller_seed)
    tracker = BudgetTracker(run_budget)
    base_roles = _base_roles(env)
    decisions: List[Dict[str, object]] = []
    last_visit_epoch: Dict[int, int] = {}
    blocked: set[int] = set()

    for epoch in range(1, config.max_epochs + 1):
        active = [k for k, t in env.trucks.items() if not t.returned_to_depot]
        candidates = _attention_candidates(
            env, epoch, last_visit_epoch, blocked,
            config.revisit_cooldown_epochs, config.max_visits_per_station,
        )
        if (
            not active or not candidates or tracker.exhausted
        ):
            break
        specialisation_epochs = max(1, int(math.ceil(config.role_specialisation_share * config.max_epochs)))
        if epoch <= specialisation_epochs:
            roles = _effective_roles(env, {k: base_roles[k] for k in active})
            phase = "specialised"
        else:
            # S3 preserves its early role-specialised phase but releases the
            # hard role restrictions afterwards. This prevents one truck from
            # remaining trapped in a maintenance-only or service-only role
            # when the realised state has changed.
            roles = {k: "balanced" for k in active}
            phase = "released"
        union = _ranked_union(env, active, candidates, config.candidate_limit, roles)
        # Every policy is assessed under the same physical priority order.
        # S3 differs through early role constraints, not by changing the
        # primary objective from service to broken stock.
        order = ("service", "broken", "effort")
        plan = solve_mip_plan(
            env,
            candidate_stations=union,
            truck_ids=active,
            budget=tracker.allowance(base_budget),
            objective_order=order,
            role_by_truck=roles,
            service_guard=True,
        )
        tracker.consume(plan)
        first_actions = {
            k: None if plan.first_action(k) is None else int(plan.first_action(k).station)
            for k in active
        }
        committed = _execute_joint_first_actions(env, plan, last_visit_epoch, epoch, blocked)
        decisions.append({
            "epoch": epoch,
            "roles": roles,
            "phase": phase,
            "objective_order": order,
            "candidate_count": len(union),
            "first_actions": first_actions,
            "committed_actions": committed,
            "mip": plan.diagnostics,
        })
        if committed == 0:
            break

    return build_policy_result(
        "s3_role_specialised",
        env,
        time.perf_counter() - started,
        extra_diagnostics={
            "base_roles": base_roles,
            "role_constraints_enforced": True,
            "adaptive_role_release": True,
            "role_specialisation_share": config.role_specialisation_share,
            "common_lexicographic_objective": True,
            "joint_fleet_planning": True,
            "synchronised_joint_epochs": True,
            "controlled_revisit": True,
            "rolling_epochs": decisions,
            "solver_budget": tracker.diagnostics(),
        },
    )


def _planning_clone(env: Environment, rollout_seed: int) -> Environment:
    """Create a rollout state without leaking the unobserved realised state.

    Exact observations are preserved. For unobserved stations, a physically
    feasible scenario is sampled around the policy belief using the existing
    observation-noise scale. Thus Monte Carlo rollouts represent both repair
    randomness and state uncertainty instead of treating the point belief as
    certain.
    """
    clone = env.clone()
    clone.execution_seed = int(rollout_seed)
    rng = np.random.default_rng(int(rollout_seed))
    noise_sd = float(clone.config.partial_noise_scale * clone.config.station_capacity)
    for station in clone.true.index:
        if bool(clone.belief.at[station, "observed_exact"]):
            continue
        capacity = int(clone.belief.at[station, "capacity"])
        believed_working = int(clone.belief.at[station, "working"])
        believed_broken = int(clone.belief.at[station, "broken_total"])
        believed_physical = min(capacity, believed_working + believed_broken)

        sampled_physical = int(np.clip(
            np.rint(believed_physical + rng.normal(0.0, noise_sd)),
            0,
            capacity,
        ))
        sampled_broken = int(np.clip(
            np.rint(believed_broken + rng.normal(0.0, 0.5 * noise_sd)),
            0,
            sampled_physical,
        ))
        believed_light = int(clone.belief.at[station, "broken_light"])
        light_share = believed_light / max(1, believed_broken)
        light_share = float(np.clip(light_share, 0.0, 1.0))
        sampled_light = int(rng.binomial(sampled_broken, light_share)) if sampled_broken > 0 else 0
        sampled_heavy = sampled_broken - sampled_light
        sampled_working = sampled_physical - sampled_broken

        clone.true.at[station, "working"] = sampled_working
        clone.true.at[station, "broken_light"] = sampled_light
        clone.true.at[station, "broken_heavy"] = sampled_heavy
        clone.true.at[station, "broken_total"] = sampled_broken
        clone.true.at[station, "physical_total"] = sampled_physical
    return clone


def _current_effort(env: Environment) -> float:
    cfg = env.config
    distance = sum(t.distance_km for t in env.trucks.values())
    return_distance = sum(
        euclidean(t.x_km, t.y_km, env.instance.depot_x, env.instance.depot_y)
        for t in env.trucks.values() if not t.returned_to_depot
    )
    attempts = sum(t.repair_attempts_used for t in env.trucks.values())
    broken = sum(t.broken_load for t in env.trucks.values())
    moved = sum(int(e["realized_pickup_working"]) + int(e["realized_drop_working"]) for e in env.events)
    return float(
        (distance + return_distance) / cfg.truck_speed_km_per_min
        + cfg.base_service_min * len(env.events)
        + cfg.field_repair_attempt_min * attempts
        + (cfg.broken_load_min + cfg.depot_unload_min) * broken
        + cfg.working_handle_min * moved
    )


def _state_tuple(env: Environment) -> Tuple[float, float, float]:
    comps = service_components(env.true.reset_index(drop=True))
    return (
        float(comps["total_service_loss"]),
        float(env.true["broken_total"].sum()),
        _current_effort(env),
    )


def _sim_action_mode(env: Environment, config: SimheuristicConfig) -> Tuple[str, int]:
    """Use service-first actions until the primary objective is cleared."""
    believed_service = sum(station_service_loss(row) for _, row in env.belief.iterrows())
    if believed_service > 0:
        return "service", 0
    return "balanced", int(config.capacity_reserve)


def _rollout_seed(env: Environment, epoch: int, rollout: int) -> int:
    """Common rollout scenario shared by every candidate in an epoch."""
    rng = controller_rng(
        env.controller_seed, env.instance.instance_id, env.regime,
        "common_rollout", int(epoch), int(rollout),
    )
    return int(rng.integers(1, 2**31 - 1))


def _joint_signature(joint: Mapping[int, Optional[Action]]) -> Tuple[Tuple[int, int, str], ...]:
    """Stable identity used for de-duplication and deterministic ties."""
    return tuple(
        (int(k), -1 if action is None else int(action.station), "" if action is None else str(action.source))
        for k, action in sorted(joint.items())
    )


def _greedy_joint(
    env: Environment,
    config: SimheuristicConfig,
    epoch: int = 0,
    last_visit_epoch: Optional[Mapping[int, int]] = None,
    blocked: Iterable[int] = (),
) -> Dict[int, Optional[Action]]:
    """Deterministic service-first base controller used by the ablation.

    The same base action is also the safety reference inside the risk-aware
    Simheuristic. It is coefficient-free and never calls a mathematical
    programming solver.
    """
    active = [k for k, t in env.trucks.items() if not t.returned_to_depot]
    available = _attention_candidates(
        env,
        int(epoch),
        last_visit_epoch or {},
        blocked,
        config.revisit_cooldown_epochs,
        config.max_visits_per_station,
    )
    action_role, adaptive_reserve = _sim_action_mode(env, config)
    used: set[int] = set()
    joint: Dict[int, Optional[Action]] = {}
    for truck_id in sorted(active, key=lambda k: (env.trucks[k].time_min, k)):
        feasible: List[Tuple[Tuple[float, float, float, int], int, Action]] = []
        for station in available:
            if station in used:
                continue
            action = action_from_belief(
                env,
                truck_id,
                station,
                role=action_role,
                service_guard=True,
                capacity_reserve=adaptive_reserve,
            )
            action.source = f"base_{action_role}"
            if env.can_visit_and_return(truck_id, action):
                feasible.append((urgency_key(env, truck_id, station, action_role), station, action))
        if feasible:
            _, station, action = min(feasible, key=lambda x: x[0])
            joint[truck_id] = action
            used.add(station)
        else:
            joint[truck_id] = None
    return joint


def _joint_candidates(
    env: Environment,
    epoch: int,
    config: SimheuristicConfig,
    last_visit_epoch: Mapping[int, int],
    blocked: Iterable[int],
    base_joint: Mapping[int, Optional[Action]],
) -> List[Dict[int, Optional[Action]]]:
    """Create theory-driven service, maintenance, capacity-release candidates.

    The deterministic base action and the explicit stop action are always
    retained. Additional actions differ by operational role, so simulation is
    used to choose among genuinely distinct responses rather than merely
    re-ranking the same local rule.
    """
    active = [k for k, t in env.trucks.items() if not t.returned_to_depot]
    candidates = _attention_candidates(
        env,
        epoch,
        last_visit_epoch,
        blocked,
        config.revisit_cooldown_epochs,
        config.max_visits_per_station,
    )
    options: Dict[int, List[Optional[Action]]] = {}
    role_order = ("service", "maintenance", "balanced")
    per_role = max(1, int(math.ceil(config.top_k / len(role_order))))

    for truck_id in active:
        actions: List[Optional[Action]] = [None]
        base_action = base_joint.get(truck_id)
        if base_action is not None and env.can_visit_and_return(truck_id, base_action):
            actions.append(base_action)

        for role in role_order:
            ranked = sorted(candidates, key=lambda s: urgency_key(env, truck_id, s, role))[:per_role]
            for station in ranked:
                reserve = 0 if role == "service" else int(config.capacity_reserve)
                action = action_from_belief(
                    env,
                    truck_id,
                    station,
                    role=role,
                    service_guard=True,
                    capacity_reserve=reserve,
                )
                action.source = f"risk_candidate_{role}"
                if env.can_visit_and_return(truck_id, action):
                    actions.append(action)

        # De-duplicate locally while preserving deterministic order.
        unique: List[Optional[Action]] = []
        seen: set[Tuple[int, int, int, int, int, int]] = set()
        for action in actions:
            key = (-1, 0, 0, 0, 0, 0) if action is None else (
                int(action.station), int(action.repair_attempts), int(action.pickup_light),
                int(action.pickup_heavy), int(action.pickup_working), int(action.drop_working),
            )
            if key not in seen:
                seen.add(key)
                unique.append(action)
        options[truck_id] = unique

    rows: List[Dict[int, Optional[Action]]] = []
    seen_joint: set[Tuple[Tuple[int, int, str], ...]] = set()
    for values in itertools.product(*(options[k] for k in active)):
        stations = [int(a.station) for a in values if a is not None]
        if len(stations) != len(set(stations)):
            continue
        row = {k: a for k, a in zip(active, values)}
        signature = _joint_signature(row)
        if signature not in seen_joint:
            seen_joint.add(signature)
            rows.append(row)

    def immediate_key(joint: Mapping[int, Optional[Action]]) -> Tuple[float, float, int, Tuple[int, ...]]:
        service = 0.0
        broken = 0.0
        station_ids: List[int] = []
        for action in joint.values():
            if action is None:
                continue
            row = env.belief.loc[int(action.station)]
            service += float(station_service_loss(row))
            broken += float(int(row.broken_total))
            station_ids.append(int(action.station))
        return (-service, -broken, -len(station_ids), tuple(sorted(station_ids)))

    base_row = {int(k): base_joint.get(int(k)) for k in active}
    stop_row = {int(k): None for k in active}
    protected = {_joint_signature(base_row), _joint_signature(stop_row)}
    ordered = sorted(rows, key=immediate_key)
    selected: List[Dict[int, Optional[Action]]] = []
    for row in [base_row, *ordered, stop_row]:
        sig = _joint_signature(row)
        if any(_joint_signature(existing) == sig for existing in selected):
            continue
        if len(selected) < config.joint_candidate_limit or sig in protected:
            selected.append(row)
    return selected


def _apply_joint(env: Environment, joint: Mapping[int, Optional[Action]]) -> int:
    """Apply a joint decision without retiring individually idle trucks."""
    active = [k for k, t in env.trucks.items() if not t.returned_to_depot]
    if active and all(joint.get(k) is None for k in active):
        for truck_id in active:
            env.return_to_depot(truck_id)
        return 0

    rows: List[Tuple[float, int, Action]] = []
    for truck_id, action in joint.items():
        if action is None:
            continue
        projected = (
            env.trucks[truck_id].time_min
            + env.distance_to(truck_id, action.station) / env.config.truck_speed_km_per_min
            + env.estimated_action_service_minutes(action)
        )
        rows.append((projected, int(truck_id), action))
    committed = 0
    for _, truck_id, action in sorted(rows, key=lambda x: (x[0], x[1], x[2].station)):
        if env.visit(truck_id, action).feasible:
            committed += 1
    _synchronise_joint_epoch(env, active)
    return committed


def _upper_cvar(values: Sequence[float], alpha: float) -> float:
    """Empirical upper-tail CVaR for a loss variable (larger is worse)."""
    arr = np.sort(np.asarray(values, dtype=float))
    if arr.size == 0:
        return float("inf")
    alpha = float(np.clip(alpha, 0.0, 0.999999))
    tail_count = max(1, int(math.ceil((1.0 - alpha) * arr.size)))
    return float(np.mean(arr[-tail_count:]))


def _evaluate_joint(
    env: Environment,
    joint: Mapping[int, Optional[Action]],
    epoch: int,
    config: SimheuristicConfig,
) -> Dict[str, object]:
    outcomes: List[Tuple[float, float, float]] = []
    for rollout in range(config.rollouts):
        # Every candidate faces the same state/repair scenario in an epoch.
        sim = _planning_clone(env, _rollout_seed(env, epoch, rollout))
        _apply_joint(sim, joint)
        for lookahead in range(max(0, config.horizon - 1)):
            if not any(not t.returned_to_depot for t in sim.trucks.values()):
                break
            base_joint = _greedy_joint(sim, config, epoch=lookahead + 1)
            _apply_joint(sim, base_joint)
            if all(action is None for action in base_joint.values()):
                break
        outcomes.append(_state_tuple(sim))
    arr = np.asarray(outcomes, dtype=float)
    services = arr[:, 0]
    return {
        "service_cvar": _upper_cvar(services, config.cvar_alpha),
        "service_mean": float(np.mean(services)),
        "broken_mean": float(np.mean(arr[:, 1])),
        "effort_mean": float(np.mean(arr[:, 2])),
        "service_outcomes": services.tolist(),
    }


def _risk_key(row: Tuple[Mapping[int, Optional[Action]], Dict[str, object]]) -> Tuple[object, ...]:
    joint, value = row
    return (
        float(value["service_cvar"]),
        float(value["service_mean"]),
        float(value["broken_mean"]),
        float(value["effort_mean"]),
        _joint_signature(joint),
    )


def run_simheuristic_base(
    instance,
    regime: str,
    information_seed: int,
    execution_seed: int,
    controller_seed: int,
    config: SimheuristicConfig = SimheuristicConfig(),
) -> PolicyResult:
    """Deterministic solver-free base heuristic for the ablation only."""
    started = time.perf_counter()
    env = Environment(instance, regime, information_seed, execution_seed, controller_seed)
    decisions: List[Dict[str, object]] = []
    last_visit_epoch: Dict[int, int] = {}
    blocked: set[int] = set()

    for epoch in range(1, config.max_epochs + 1):
        if not any(not t.returned_to_depot for t in env.trucks.values()):
            break
        joint = _greedy_joint(env, config, epoch, last_visit_epoch, blocked)
        selected = {k: None if a is None else int(a.station) for k, a in joint.items()}
        committed = _apply_joint(env, joint)
        for action in joint.values():
            if action is not None:
                last_visit_epoch[int(action.station)] = epoch
        decisions.append({
            "epoch": epoch,
            "selected_joint_action": selected,
            "committed_actions": committed,
        })
        if committed == 0:
            break

    return build_policy_result(
        "simheuristic_base_heuristic",
        env,
        time.perf_counter() - started,
        extra_diagnostics={
            "ablation_only": True,
            "deterministic_service_first_base": True,
            "uses_mip": False,
            "uses_rollouts": False,
            "controlled_revisit": True,
            "rolling_epochs": decisions,
        },
    )


def run_simheuristic(
    instance,
    regime: str,
    information_seed: int,
    execution_seed: int,
    controller_seed: int,
    config: SimheuristicConfig = SimheuristicConfig(),
) -> PolicyResult:
    """Risk-aware safe-rollout Simheuristic with a deterministic fallback."""
    started = time.perf_counter()
    env = Environment(instance, regime, information_seed, execution_seed, controller_seed)
    decisions: List[Dict[str, object]] = []
    last_visit_epoch: Dict[int, int] = {}
    blocked: set[int] = set()

    for epoch in range(1, config.max_epochs + 1):
        if not any(not t.returned_to_depot for t in env.trucks.values()):
            break
        base_joint = _greedy_joint(env, config, epoch, last_visit_epoch, blocked)
        candidates = _joint_candidates(env, epoch, config, last_visit_epoch, blocked, base_joint)
        if not candidates:
            break
        evaluated = [(joint, _evaluate_joint(env, joint, epoch, config)) for joint in candidates]
        base_sig = _joint_signature(base_joint)
        base_row = next(row for row in evaluated if _joint_signature(row[0]) == base_sig)
        base_value = base_row[1]

        # Safety gate: a simulation-selected action may not have worse mean
        # service loss than the deterministic base action under the common
        # rollout scenarios. The base action therefore always remains feasible.
        safe_rows = [
            row for row in evaluated
            if float(row[1]["service_mean"])
            <= float(base_value["service_mean"]) + config.mean_service_safety_tolerance + 1e-9
        ]
        candidate_joint, candidate_value = min(safe_rows, key=_risk_key)

        cvar_gain = float(base_value["service_cvar"]) - float(candidate_value["service_cvar"])
        service_gain = float(base_value["service_mean"]) - float(candidate_value["service_mean"])
        broken_gain = float(base_value["broken_mean"]) - float(candidate_value["broken_mean"])
        meaningful = (
            cvar_gain >= config.minimum_cvar_improvement - 1e-9
            or service_gain >= config.minimum_service_improvement - 1e-9
            or (
                abs(cvar_gain) <= 1e-9
                and abs(service_gain) <= config.mean_service_safety_tolerance + 1e-9
                and broken_gain >= config.minimum_broken_improvement - 1e-9
            )
        )
        if meaningful:
            joint, selected_value, used_base_fallback = candidate_joint, candidate_value, False
        else:
            joint, selected_value, used_base_fallback = base_joint, base_value, True

        selected = {k: None if a is None else int(a.station) for k, a in joint.items()}
        committed = _apply_joint(env, joint)
        for action in joint.values():
            if action is not None:
                last_visit_epoch[int(action.station)] = epoch
        decisions.append({
            "epoch": epoch,
            "selected_joint_action": selected,
            "base_joint_action": {k: None if a is None else int(a.station) for k, a in base_joint.items()},
            "selected_service_cvar": float(selected_value["service_cvar"]),
            "selected_service_mean": float(selected_value["service_mean"]),
            "selected_broken_mean": float(selected_value["broken_mean"]),
            "selected_effort_mean": float(selected_value["effort_mean"]),
            "base_service_cvar": float(base_value["service_cvar"]),
            "base_service_mean": float(base_value["service_mean"]),
            "base_broken_mean": float(base_value["broken_mean"]),
            "safety_gate_passed": float(selected_value["service_mean"]) <= float(base_value["service_mean"]) + config.mean_service_safety_tolerance + 1e-9,
            "used_base_fallback": used_base_fallback,
            "candidate_count": len(evaluated),
            "committed_actions": committed,
        })
        if committed == 0:
            break

    return build_policy_result(
        "simheuristic_service_guarded",
        env,
        time.perf_counter() - started,
        extra_diagnostics={
            "joint_fleet_rollout": True,
            "explicit_stop_action": True,
            "individual_idle_without_retirement": True,
            "synchronised_joint_epochs": True,
            "rollout_state_uncertainty": True,
            "candidate_common_random_numbers": True,
            "risk_aware_upper_tail_cvar": True,
            "cvar_alpha": config.cvar_alpha,
            "deterministic_base_safety_gate": True,
            "base_action_always_retained": True,
            "adaptive_service_first_actions": True,
            "minimum_improvement_fallback_rule": True,
            "minimum_improvement_stop_rule": True,
            "controlled_revisit": True,
            "horizon": config.horizon,
            "rollouts": config.rollouts,
            "top_k": config.top_k,
            "joint_candidate_limit": config.joint_candidate_limit,
            "capacity_reserve": config.capacity_reserve,
            "rolling_epochs": decisions,
            "uses_mip": False,
        },
    )
