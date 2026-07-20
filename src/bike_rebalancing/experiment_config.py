#!/usr/bin/env python3
"""Experiment presets, seeds, solver budgets, and policy controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


PACKAGE_VERSION = "1.0.0"
ORIGINAL_CASE_SEED = 42
POLICIES = (
    "baseline_mip",
    "s1_exploration_two_stage",
    "s2_rolling_mip",
    "s3_role_specialised",
    "simheuristic_service_guarded",
)
ABLATION_POLICIES = (
    "simheuristic_base_heuristic",
    "simheuristic_service_guarded",
)
ALL_POLICIES = POLICIES + ("simheuristic_base_heuristic",)
REGIMES = ("perfect", "partial", "prior_only")


@dataclass(frozen=True)
class ExperimentPreset:
    name: str
    replications: Tuple[int, ...]
    policies: Tuple[str, ...] = POLICIES
    regimes: Tuple[str, ...] = REGIMES
    controller_seed: int = 7001


PRESETS: Dict[str, ExperimentPreset] = {
    "quick": ExperimentPreset("quick", (1,)),
    # Two-replication diagnostic run using the same fixed study instance.
    "pilot": ExperimentPreset("pilot", (1, 2)),
    # Fast two-replication comparison of the deterministic base and safe rollout.
    "ablation": ExperimentPreset("ablation", (1, 2), policies=ABLATION_POLICIES),
    # Confirmatory comparison: two policies x three regimes x 20 replications.
    "ablation_confirmatory": ExperimentPreset(
        "ablation_confirmatory", tuple(range(1, 21)), policies=ABLATION_POLICIES
    ),
    # Five policies x three regimes x 20 paired replications = 300 runs.
    "paper": ExperimentPreset("paper", tuple(range(1, 21))),
}


def paired_seeds(replication: int) -> Tuple[int, int]:
    """Return information and execution seeds paired across all policies."""
    r = int(replication)
    return 5000 + r, 1000 + r


def baseline_budget(preset: str):
    from .mip_model import SolverBudget
    rows = {
        "quick": SolverBudget((3.0, 6.0, 3.0), (100, 200, 300), 0.10),
        "pilot": SolverBudget((5.0, 20.0, 10.0), (300, 500, 800), 0.07),
        "ablation": SolverBudget((5.0, 20.0, 10.0), (300, 500, 800), 0.07),
        "ablation_confirmatory": SolverBudget((10.0, 40.0, 20.0), (1000, 1800, 3200), 0.03),
        "paper": SolverBudget((10.0, 40.0, 20.0), (1000, 1800, 3200), 0.03),
    }
    return rows[preset]


def s1_budget(preset: str):
    from .mip_model import SolverBudget
    rows = {
        "quick": SolverBudget((3.0, 6.0, 3.0), (100, 200, 300), 0.10),
        "pilot": SolverBudget((5.0, 20.0, 10.0), (300, 500, 800), 0.07),
        "ablation": SolverBudget((5.0, 20.0, 10.0), (300, 500, 800), 0.07),
        "ablation_confirmatory": SolverBudget((10.0, 40.0, 20.0), (1000, 1800, 3200), 0.03),
        "paper": SolverBudget((10.0, 40.0, 20.0), (1000, 1800, 3200), 0.03),
    }
    return rows[preset]


def rolling_call_budget(preset: str):
    from .mip_model import SolverBudget
    rows = {
        "quick": SolverBudget((0.5, 1.0, 0.5), (40, 60, 90), 0.15),
        "pilot": SolverBudget((1.0, 2.0, 1.0), (70, 110, 170), 0.10),
        "ablation": SolverBudget((1.0, 2.0, 1.0), (70, 110, 170), 0.10),
        "ablation_confirmatory": SolverBudget((1.5, 3.0, 1.5), (100, 160, 240), 0.07),
        "paper": SolverBudget((1.5, 3.0, 1.5), (100, 160, 240), 0.07),
    }
    return rows[preset]


def common_run_budget(preset: str):
    from .policies import RunBudget
    rows = {
        "quick": RunBudget(total_node_limit=600, total_wall_seconds=15.0),
        "pilot": RunBudget(total_node_limit=1600, total_wall_seconds=35.0),
        "ablation": RunBudget(total_node_limit=1600, total_wall_seconds=35.0),
        "ablation_confirmatory": RunBudget(total_node_limit=6000, total_wall_seconds=75.0),
        "paper": RunBudget(total_node_limit=6000, total_wall_seconds=75.0),
    }
    return rows[preset]

def s1_config():
    from .policies import S1Config
    return S1Config(sweep_share=0.25, capacity_reserve=3)


def rolling_config(preset: str):
    from .policies import RollingConfig
    return RollingConfig(
        candidate_limit=8 if preset == "quick" else 10,
        # With two trucks, nine epochs are required even to give every one of
        # the 18 stations a first opportunity. Pilot and paper settings leave
        # additional epochs for controlled revisits.
        max_epochs=4 if preset == "quick" else 12 if preset in {"pilot", "ablation"} else 16,
        revisit_cooldown_epochs=2,
        max_visits_per_station=2,
        role_specialisation_share=0.25,
    )


def simheuristic_config(preset: str):
    from .policies import SimheuristicConfig
    rows = {
        "quick": dict(horizon=3, rollouts=2, top_k=3, joint_candidate_limit=6, max_epochs=8),
        "pilot": dict(horizon=4, rollouts=4, top_k=6, joint_candidate_limit=16, max_epochs=20),
        "ablation": dict(horizon=4, rollouts=6, top_k=6, joint_candidate_limit=16, max_epochs=20),
        "ablation_confirmatory": dict(horizon=4, rollouts=10, top_k=6, joint_candidate_limit=20, max_epochs=40),
        "paper": dict(horizon=4, rollouts=10, top_k=6, joint_candidate_limit=20, max_epochs=40),
    }
    row = rows[preset]
    return SimheuristicConfig(
        **row,
        capacity_reserve=5,
        cvar_alpha=0.90,
        mean_service_safety_tolerance=0.0,
        minimum_cvar_improvement=1.0,
        minimum_service_improvement=1.0,
        minimum_broken_improvement=1.0,
        revisit_cooldown_epochs=2,
        max_visits_per_station=2,
    )
