#!/usr/bin/env python3
"""Structural and physical validation suite for the computational model."""

from __future__ import annotations

import os
for _name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_name] = "1"

import json
import math
from dataclasses import replace
from pathlib import Path

from .mip_model import SolverBudget, run_policy as run_baseline
from .system import Environment, event_uniform, generate_original_case, make_belief
from .experiment_config import PACKAGE_VERSION
from .policies import (
    RollingConfig,
    RunBudget,
    S1Config,
    SimheuristicConfig,
    run_s1,
    run_s2,
    run_s3,
    run_simheuristic,
    run_simheuristic_base,
    _apply_joint,
    _planning_clone,
    _ranked_union,
    _upper_cvar,
)


def _test_instance():
    instance = generate_original_case(42)
    instance = instance.copy()
    instance.instance_id = "verification_subset"
    instance.stations = instance.stations.iloc[:8].copy().reset_index(drop=True)
    instance.n_trucks = 2
    instance.config = replace(instance.config, shift_minutes=180.0)
    return instance


def _unique_joint_actions(result) -> bool:
    epochs = result.diagnostics.get("rolling_epochs", [])
    for row in epochs:
        values = [v for v in row.get("first_actions", {}).values() if v is not None]
        if len(values) != len(set(values)):
            return False
    return True


def _visit_cap(result, cap: int) -> bool:
    if result.event_log.empty:
        return True
    return bool((result.event_log.groupby("station").size() <= cap).all())


def main() -> int:
    print(f"PACKAGE_VERSION: {PACKAGE_VERSION}")
    print(f"EXECUTED_FROM: {Path(__file__).resolve()}")
    checks = {}
    instance = _test_instance()

    checks["event_keyed_crn"] = (
        event_uniform(1001, 4, 1) == event_uniform(1001, 4, 1)
        and event_uniform(1001, 4, 1) != event_uniform(1002, 4, 1)
    )

    prior1 = make_belief(instance, "prior_only", 5001)
    changed = instance.copy()
    changed.stations["initial_working"] = 0
    changed.stations["initial_broken_light"] = 0
    changed.stations["initial_broken_heavy"] = changed.stations["capacity"]
    prior2 = make_belief(changed, "prior_only", 5001)
    checks["prior_only_no_current_state_leakage"] = prior1[["working", "broken_light", "broken_heavy"]].equals(
        prior2[["working", "broken_light", "broken_heavy"]]
    )

    static_budget = SolverBudget((2.0, 4.0, 2.0), (250, 400, 600), 0.10)
    rolling_budget = SolverBudget((0.5, 1.0, 0.5), (35, 55, 80), 0.15)
    run_budget = RunBudget(total_node_limit=1200, total_wall_seconds=30.0)
    rolling_cfg = RollingConfig(candidate_limit=5, max_epochs=10, revisit_cooldown_epochs=1, max_visits_per_station=2)
    sim_cfg = SimheuristicConfig(
        horizon=2, rollouts=2, top_k=3, joint_candidate_limit=8,
        capacity_reserve=3, max_epochs=8, revisit_cooldown_epochs=1,
        max_visits_per_station=2,
    )

    results = {
        "baseline": run_baseline(instance, "partial", 5001, 1001, 7001, static_budget),
        "s1": run_s1(instance, "partial", 5001, 1001, 7001, static_budget, S1Config()),
        "s2": run_s2(instance, "partial", 5001, 1001, 7001, rolling_budget, run_budget, rolling_cfg),
        "s3": run_s3(instance, "partial", 5001, 1001, 7001, rolling_budget, run_budget, rolling_cfg),
        "simheuristic": run_simheuristic(instance, "partial", 5001, 1001, 7001, sim_cfg),
        "sim_base": run_simheuristic_base(instance, "partial", 5001, 1001, 7001, sim_cfg),
    }

    checks["all_policy_physical_checks"] = all(bool(r.summary["checks_passed"]) for r in results.values())
    checks["all_policy_finite_metrics"] = all(
        math.isfinite(float(r.summary[key]))
        for r in results.values()
        for key in [
            "total_service_loss", "final_broken_backlog",
            "active_operational_minutes", "reference_operational_cost", "distance_km",
        ]
    )

    baseline_repeat = run_baseline(instance, "partial", 5001, 1001, 7001, static_budget)
    checks["same_seed_baseline_reproducibility"] = all(
        results["baseline"].summary[key] == baseline_repeat.summary[key]
        for key in ["total_service_loss", "final_broken_backlog", "active_operational_minutes", "distance_km"]
    )
    checks["baseline_derived_lexicographic_tiebreak"] = (
        results["baseline"].diagnostics.get("mip_plan", {}).get("lexicographic_implementation")
        == "primary_lock_plus_derived_dominance_tiebreak"
    )

    s2_repeat = run_s2(instance, "partial", 5001, 1001, 7001, rolling_budget, run_budget, rolling_cfg)
    checks["same_seed_s2_reproducibility"] = all(
        results["s2"].summary[key] == s2_repeat.summary[key]
        for key in ["total_service_loss", "final_broken_backlog", "active_operational_minutes", "distance_km"]
    )
    sim_repeat = run_simheuristic(instance, "partial", 5001, 1001, 7001, sim_cfg)
    checks["same_seed_simheuristic_reproducibility"] = all(
        results["simheuristic"].summary[key] == sim_repeat.summary[key]
        for key in ["total_service_loss", "final_broken_backlog", "active_operational_minutes", "distance_km"]
    )
    base_repeat = run_simheuristic_base(instance, "partial", 5001, 1001, 7001, sim_cfg)
    checks["same_seed_base_heuristic_reproducibility"] = all(
        results["sim_base"].summary[key] == base_repeat.summary[key]
        for key in ["total_service_loss", "final_broken_backlog", "active_operational_minutes", "distance_km"]
    )

    expensive = instance.copy()
    expensive.config = replace(
        instance.config,
        travel_cost_per_km=1300.0,
        field_repair_attempt_cost=4000.0,
        broken_pickup_cost=1000.0,
        depot_processing_cost=7000.0,
        working_handling_cost=250.0,
    )
    base_ref = run_baseline(instance, "perfect", 5001, 1001, 7001, static_budget)
    base_exp = run_baseline(expensive, "perfect", 5001, 1001, 7001, static_budget)
    checks["policy_decisions_independent_of_monetary_coefficients"] = (
        base_ref.routes.equals(base_exp.routes)
        and all(
            base_ref.summary[key] == base_exp.summary[key]
            for key in [
                "total_service_loss", "final_broken_backlog", "active_operational_minutes",
                "distance_km", "repair_attempts", "broken_collected", "working_moved",
            ]
        )
        and base_ref.summary["reference_operational_cost"] != base_exp.summary["reference_operational_cost"]
    )

    checks["s1_artificial_waiting_removed"] = (
        bool(results["s1"].diagnostics.get("artificial_waiting_removed"))
        and all(
            float(t) <= float(results["s1"].diagnostics["sweep_horizon_min"]) + 1e-9
            for t in results["s1"].diagnostics.get("stage1_end_times", {}).values()
        )
    )
    checks["s1_residual_revisit_supported"] = "residual_revisit_candidate_count" in results["s1"].diagnostics
    candidate_env = Environment(instance, "perfect", 5001, 1001, 7001)
    all_candidates = [int(s) for s in candidate_env.belief.index if candidate_env.station_needs_attention(int(s), True)]
    compact_union = _ranked_union(candidate_env, list(candidate_env.trucks), all_candidates, 6)
    recipient_present = any(
        int(candidate_env.belief.loc[s, "working"]) < int(candidate_env.belief.loc[s, "lower_working_band"])
        for s in compact_union
    )
    donor_present = any(
        int(candidate_env.belief.loc[s, "working"]) > int(candidate_env.belief.loc[s, "lower_working_band"])
        for s in compact_union
    )
    checks["rolling_service_donor_receiver_strata"] = recipient_present and donor_present and len(compact_union) <= 6

    checks["s2_joint_station_exclusivity"] = _unique_joint_actions(results["s2"])
    checks["s3_joint_station_exclusivity"] = _unique_joint_actions(results["s3"])
    checks["s3_role_constraints_enforced"] = bool(results["s3"].diagnostics.get("role_constraints_enforced"))
    checks["s3_common_lexicographic_objective"] = (
        bool(results["s3"].diagnostics.get("common_lexicographic_objective"))
        and all(
            tuple(row.get("objective_order", ())) == ("service", "broken", "effort")
            for row in results["s3"].diagnostics.get("rolling_epochs", [])
        )
    )
    checks["simheuristic_joint_fleet_rollout"] = bool(results["simheuristic"].diagnostics.get("joint_fleet_rollout"))
    checks["simheuristic_candidate_common_random_numbers"] = bool(
        results["simheuristic"].diagnostics.get("candidate_common_random_numbers")
    )
    checks["simheuristic_minimum_improvement_fallback_rule"] = bool(
        results["simheuristic"].diagnostics.get("minimum_improvement_fallback_rule")
    )
    checks["simheuristic_risk_aware_cvar"] = (
        bool(results["simheuristic"].diagnostics.get("risk_aware_upper_tail_cvar"))
        and abs(float(results["simheuristic"].diagnostics.get("cvar_alpha")) - 0.90) <= 1e-12
        and abs(_upper_cvar([1.0, 2.0, 10.0, 11.0], 0.50) - 10.5) <= 1e-12
    )
    checks["simheuristic_base_safety_gate"] = (
        bool(results["simheuristic"].diagnostics.get("deterministic_base_safety_gate"))
        and bool(results["simheuristic"].diagnostics.get("base_action_always_retained"))
        and all(
            bool(row.get("safety_gate_passed"))
            and float(row.get("selected_service_mean", float("inf")))
                <= float(row.get("base_service_mean", float("-inf"))) + 1e-9
            for row in results["simheuristic"].diagnostics.get("rolling_epochs", [])
        )
    )
    checks["simheuristic_ablation_is_solver_free"] = (
        bool(results["sim_base"].diagnostics.get("ablation_only"))
        and not bool(results["sim_base"].diagnostics.get("uses_mip"))
        and not bool(results["sim_base"].diagnostics.get("uses_rollouts"))
    )
    checks["controlled_revisit_cap"] = all(_visit_cap(r, 2) for r in [results["s2"], results["s3"], results["simheuristic"], results["sim_base"]])
    checks["rolling_compute_budget_respected"] = all(
        int(results[name].diagnostics["solver_budget"]["used_nodes"])
        <= int(results[name].diagnostics["solver_budget"]["node_limit"])
        and bool(results[name].diagnostics["solver_budget"].get("deterministic_node_budget"))
        for name in ["s2", "s3"]
    )

    idle_env = Environment(instance, "partial", 5001, 1001, 7001)
    attention = [int(s) for s in idle_env.belief.index if idle_env.station_needs_attention(int(s), include_broken=True)]
    if attention:
        from .system import action_from_belief
        one_action = action_from_belief(
            idle_env, 1, attention[0], role="balanced", service_guard=True, capacity_reserve=3
        )
        before_returned = idle_env.trucks[2].returned_to_depot
        _apply_joint(idle_env, {1: one_action, 2: None})
        checks["simheuristic_individual_idle_without_retirement"] = (
            not before_returned and not idle_env.trucks[2].returned_to_depot
        )
        checks["joint_epoch_time_synchronised"] = (
            abs(idle_env.trucks[1].time_min - idle_env.trucks[2].time_min) <= 1e-9
        )
    else:
        checks["simheuristic_individual_idle_without_retirement"] = False
        checks["joint_epoch_time_synchronised"] = False

    uncertainty_env = Environment(instance, "prior_only", 5001, 1001, 7001)
    clone_a = _planning_clone(uncertainty_env, 11111)
    clone_b = _planning_clone(uncertainty_env, 22222)
    checks["simheuristic_rollout_state_uncertainty"] = (
        bool(results["simheuristic"].diagnostics.get("rollout_state_uncertainty"))
        and not clone_a.true[["working", "broken_light", "broken_heavy"]].equals(
            clone_b.true[["working", "broken_light", "broken_heavy"]]
        )
    )

    no_action_service = Environment(instance, "perfect", 5001, 1001, 7001).finalize()[0]["total_service_loss"]
    checks["baseline_not_worse_than_no_action_service"] = int(base_ref.summary["total_service_loss"]) <= int(no_action_service)

    report = {
        "all_passed": all(checks.values()),
        "checks": checks,
        "policy_summaries": {
            name: {
                "service": r.summary["total_service_loss"],
                "broken": r.summary["final_broken_backlog"],
                "effort_minutes": r.summary["active_operational_minutes"],
                "reference_cost": r.summary["reference_operational_cost"],
            }
            for name, r in results.items()
        },
    }
    (Path.cwd() / "VERIFICATION_REPORT.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
