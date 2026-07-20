#!/usr/bin/env python3
"""Shared physical model for the bike-rebalancing experiments.

All policies use this module for:
- instance generation and loading,
- information regimes,
- event-keyed repair randomness,
- true physical execution,
- service-loss and cost accounting,
- conservation and capacity validation.

The module is self-contained and shared by every policy implementation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ModelConfig:
    station_capacity: int = 30
    target_working: int = 15
    service_band_tolerance: int = 3
    truck_capacity: int = 25
    initial_truck_working: int = 15
    shift_minutes: float = 240.0
    truck_speed_km_per_min: float = 0.8

    base_service_min: float = 1.0
    working_handle_min: float = 1.0
    broken_load_min: float = 1.0
    field_repair_attempt_min: float = 5.0
    depot_unload_min: float = 1.0
    max_field_attempts_per_truck: int = 10
    max_field_attempts_per_stop: int = 2
    repair_probability: float = 0.8
    planning_repair_yield: float = 0.8

    travel_cost_per_km: float = 1.3
    field_repair_attempt_cost: float = 4.0
    broken_pickup_cost: float = 1.0
    depot_processing_cost: float = 7.0
    working_handling_cost: float = 0.25

    partial_exact_observation_rate: float = 0.45
    partial_noise_scale: float = 0.15
    prior_noise_scale: float = 0.08


SCALE_CONFIG: Dict[str, Dict[str, float]] = {
    # The study uses one fixed computational case across all policies and regimes.
    "original": {
        "n_stations": 18,
        "n_trucks": 2,
        "service_area_km": 20.0,
        "shift_minutes": 240.0,
    },
}


@dataclass
class InstanceData:
    instance_id: str
    scale: str
    profile: str
    seed: int
    stations: pd.DataFrame
    depot_x: float
    depot_y: float
    n_trucks: int
    config: ModelConfig

    def copy(self) -> "InstanceData":
        return InstanceData(
            instance_id=self.instance_id,
            scale=self.scale,
            profile=self.profile,
            seed=self.seed,
            stations=self.stations.copy(deep=True),
            depot_x=self.depot_x,
            depot_y=self.depot_y,
            n_trucks=self.n_trucks,
            config=self.config,
        )


@dataclass
class Action:
    station: int
    repair_attempts: int = 0
    pickup_light: int = 0
    pickup_heavy: int = 0
    pickup_working: int = 0
    drop_working: int = 0
    planned_score: float = 0.0
    source: str = "policy"

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class TruckState:
    truck: int
    x_km: float
    y_km: float
    working_load: int
    broken_load: int = 0
    time_min: float = 0.0
    distance_km: float = 0.0
    repair_attempts_used: int = 0
    repair_successes: int = 0
    route: List[int] = field(default_factory=list)
    returned_to_depot: bool = False

    @property
    def total_load(self) -> int:
        return int(self.working_load + self.broken_load)

    @property
    def remaining_capacity(self) -> int:
        raise AttributeError("Use Environment.truck_remaining_capacity so config is explicit.")


@dataclass
class VisitResult:
    station: int
    planned: Action
    realized: Action
    repair_successes: int
    travel_km: float
    travel_min: float
    service_min: float
    feasible: bool
    reason: str = ""


@dataclass
class PolicyResult:
    policy: str
    information_regime: str
    instance_id: str
    information_seed: int
    execution_seed: int
    controller_seed: int
    runtime_seconds: float
    summary: Dict[str, object]
    station_final: pd.DataFrame
    truck_final: pd.DataFrame
    event_log: pd.DataFrame
    routes: pd.DataFrame
    diagnostics: Dict[str, object]


REQUIRED_STATION_COLUMNS = {
    "station",
    "x_km",
    "y_km",
    "capacity",
    "target_working",
    "lower_working_band",
    "upper_physical_band",
    "initial_working",
    "initial_broken_light",
    "initial_broken_heavy",
    "prior_working",
    "prior_broken_light",
    "prior_broken_heavy",
}


def _stable_u64(*parts: object) -> int:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def event_uniform(execution_seed: int, station: int, attempt_number: int) -> float:
    """Event-keyed CRN draw shared by all policies.

    The draw does not depend on policy, route position or truck label. Therefore
    the same potential repair attempt at a station receives the same exogenous
    random outcome across policies.
    """

    value = _stable_u64("repair", int(execution_seed), int(station), int(attempt_number))
    return (value + 0.5) / float(2**64)


def controller_rng(controller_seed: int, *keys: object) -> np.random.Generator:
    seed = _stable_u64("controller", int(controller_seed), *keys) % (2**63 - 1)
    return np.random.default_rng(seed)


def validate_instance(stations: pd.DataFrame) -> None:
    missing = REQUIRED_STATION_COLUMNS.difference(stations.columns)
    if missing:
        raise ValueError(f"Instance is missing columns: {sorted(missing)}")
    if stations["station"].duplicated().any():
        raise ValueError("Station IDs must be unique.")
    physical = (
        stations["initial_working"]
        + stations["initial_broken_light"]
        + stations["initial_broken_heavy"]
    )
    if (physical > stations["capacity"]).any():
        raise ValueError("Initial physical inventory exceeds station capacity.")
    inv_cols = [
        "initial_working",
        "initial_broken_light",
        "initial_broken_heavy",
        "prior_working",
        "prior_broken_light",
        "prior_broken_heavy",
    ]
    if (stations[inv_cols] < 0).any().any():
        raise ValueError("Inventory and prior values must be nonnegative.")


def _profile_parameters(profile: str) -> Dict[str, float]:
    profiles = {
        "balanced": {
            "physical_mean": 19.0,
            "physical_sd": 4.5,
            "broken_rate": 0.16,
            "broken_concentration": 18.0,
            "under_share": 0.33,
            "over_share": 0.33,
        },
        "service_stressed": {
            "physical_mean": 16.0,
            "physical_sd": 6.0,
            "broken_rate": 0.13,
            "broken_concentration": 15.0,
            "under_share": 0.55,
            "over_share": 0.20,
        },
        "maintenance_stressed": {
            "physical_mean": 21.0,
            "physical_sd": 4.5,
            "broken_rate": 0.30,
            "broken_concentration": 10.0,
            "under_share": 0.25,
            "over_share": 0.45,
        },
        "dock_stressed": {
            "physical_mean": 25.0,
            "physical_sd": 3.0,
            "broken_rate": 0.20,
            "broken_concentration": 14.0,
            "under_share": 0.15,
            "over_share": 0.65,
        },
    }
    if profile not in profiles:
        raise ValueError(f"Unknown profile: {profile}")
    return profiles[profile]


def generate_instance(
    scale: str = "original",
    profile: str = "fixed_case",
    seed: int = 42,
    config: Optional[ModelConfig] = None,
) -> InstanceData:
    """Generate the fixed 18-station, 2-truck study case.

    The geometry and current inventories follow the original case generator.
    Historical priors are generated from an independent random stream, so the
    prior-only regime does not inspect the realized current state.
    """
    if scale != "original" or profile != "fixed_case":
        raise ValueError(
            "This implementation supports only scale='original' and "
            "profile='fixed_case'."
        )
    base_cfg = config or ModelConfig()
    cfg = ModelConfig(**{**asdict(base_cfg), "shift_minutes": 240.0})
    n = 18
    area = 20.0
    rng = np.random.default_rng(int(seed))

    x = rng.uniform(0.0, area, size=n)
    y = rng.uniform(0.0, area, size=n)
    categories = np.resize(np.array(["under", "balanced", "over"]), n)
    rng.shuffle(categories)

    physical_total = np.zeros(n, dtype=int)
    for idx, cat in enumerate(categories):
        if cat == "under":
            physical_total[idx] = int(rng.integers(8, 16))
        elif cat == "balanced":
            physical_total[idx] = int(rng.integers(16, 23))
        else:
            physical_total[idx] = int(rng.integers(23, cfg.station_capacity + 1))

    broken_rate = np.clip(rng.beta(2.2, 8.8, size=n), 0.05, 0.45)
    broken_total = np.array(
        [min(int(t), int(rng.binomial(int(t), float(p)))) for t, p in zip(physical_total, broken_rate)],
        dtype=int,
    )
    if broken_total.sum() == 0:
        broken_total[int(rng.integers(0, n))] = 1
    initial_working = physical_total - broken_total
    light_share = np.clip(rng.beta(5.0, 3.0, size=n), 0.30, 0.90)
    broken_light = np.array(
        [int(rng.binomial(int(b), float(q))) for b, q in zip(broken_total, light_share)],
        dtype=int,
    )
    broken_heavy = broken_total - broken_light

    # Independent historical prior. It is linked to the persistent station
    # category but not to the current realized inventory draw.
    prior_rng = np.random.default_rng(_stable_u64("prior", int(seed)) % (2**63 - 1))
    prior_physical = np.zeros(n, dtype=int)
    for idx, cat in enumerate(categories):
        if cat == "under":
            prior_physical[idx] = int(prior_rng.integers(8, 16))
        elif cat == "balanced":
            prior_physical[idx] = int(prior_rng.integers(16, 23))
        else:
            prior_physical[idx] = int(prior_rng.integers(23, cfg.station_capacity + 1))
    prior_broken_rate = np.clip(prior_rng.beta(2.2, 8.8, size=n), 0.05, 0.45)
    prior_broken_total = np.array(
        [min(int(t), int(round(float(t) * float(p)))) for t, p in zip(prior_physical, prior_broken_rate)],
        dtype=int,
    )
    prior_light_share = np.clip(prior_rng.beta(5.0, 3.0, size=n), 0.30, 0.90)
    prior_light = np.array(
        [int(round(float(b) * float(q))) for b, q in zip(prior_broken_total, prior_light_share)],
        dtype=int,
    )
    prior_light = np.minimum(prior_light, prior_broken_total)
    prior_heavy = prior_broken_total - prior_light
    prior_working = prior_physical - prior_broken_total

    lower = max(0, cfg.target_working - cfg.service_band_tolerance)
    upper = min(cfg.station_capacity, cfg.target_working + cfg.service_band_tolerance)
    stations = pd.DataFrame({
        "station": np.arange(1, n + 1, dtype=int),
        "x_km": x,
        "y_km": y,
        "capacity": cfg.station_capacity,
        "target_working": cfg.target_working,
        "lower_working_band": lower,
        "upper_physical_band": upper,
        "minimum_free_docks": cfg.station_capacity - upper,
        "initial_working": initial_working,
        "initial_broken_light": broken_light,
        "initial_broken_heavy": broken_heavy,
        "prior_working": prior_working,
        "prior_broken_light": prior_light,
        "prior_broken_heavy": prior_heavy,
        "category": categories,
    })
    stations["initial_broken_total"] = stations["initial_broken_light"] + stations["initial_broken_heavy"]
    stations["initial_physical_total"] = stations["initial_working"] + stations["initial_broken_total"]
    stations["prior_broken_total"] = stations["prior_broken_light"] + stations["prior_broken_heavy"]
    stations["prior_physical_total"] = stations["prior_working"] + stations["prior_broken_total"]
    validate_instance(stations)
    return InstanceData(
        instance_id=f"original_case_{int(seed)}",
        scale="original",
        profile="fixed_case",
        seed=int(seed),
        stations=stations,
        depot_x=area / 2.0,
        depot_y=area / 2.0,
        n_trucks=2,
        config=cfg,
    )


def generate_original_case(seed: int = 42, config: Optional[ModelConfig] = None) -> InstanceData:
    return generate_instance("original", "fixed_case", seed, config)

def save_instance(instance: InstanceData, directory: Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    instance.stations.to_csv(directory / "stations.csv", index=False)
    metadata = {
        "instance_id": instance.instance_id,
        "scale": instance.scale,
        "profile": instance.profile,
        "seed": instance.seed,
        "depot_x": instance.depot_x,
        "depot_y": instance.depot_y,
        "n_trucks": instance.n_trucks,
        "config": asdict(instance.config),
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_instance(directory: Path) -> InstanceData:
    directory = Path(directory)
    stations = pd.read_csv(directory / "stations.csv")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    cfg = ModelConfig(**metadata["config"])
    validate_instance(stations)
    return InstanceData(
        instance_id=str(metadata["instance_id"]),
        scale=str(metadata["scale"]),
        profile=str(metadata["profile"]),
        seed=int(metadata["seed"]),
        stations=stations,
        depot_x=float(metadata["depot_x"]),
        depot_y=float(metadata["depot_y"]),
        n_trucks=int(metadata["n_trucks"]),
        config=cfg,
    )


def make_belief(
    instance: InstanceData,
    regime: str,
    information_seed: int,
) -> pd.DataFrame:
    if regime not in {"perfect", "partial", "prior_only"}:
        raise ValueError(f"Unknown information regime: {regime}")
    base = instance.stations.copy(deep=True)
    belief = base[[
        "station", "x_km", "y_km", "capacity", "target_working",
        "lower_working_band", "upper_physical_band", "minimum_free_docks",
    ]].copy()
    if regime == "perfect":
        belief["working"] = base["initial_working"].astype(int)
        belief["broken_light"] = base["initial_broken_light"].astype(int)
        belief["broken_heavy"] = base["initial_broken_heavy"].astype(int)
        belief["observed_exact"] = True
    elif regime == "prior_only":
        belief["working"] = base["prior_working"].astype(int)
        belief["broken_light"] = base["prior_broken_light"].astype(int)
        belief["broken_heavy"] = base["prior_broken_heavy"].astype(int)
        belief["observed_exact"] = False
    else:
        rng = np.random.default_rng(_stable_u64("information", information_seed, instance.instance_id) % (2**63 - 1))
        exact = rng.random(len(base)) < instance.config.partial_exact_observation_rate
        noise_sd = instance.config.partial_noise_scale * instance.config.station_capacity
        noisy_working = np.rint(base["prior_working"].to_numpy() + rng.normal(0.0, noise_sd, size=len(base))).astype(int)
        noisy_broken = np.rint(base["prior_broken_total"].to_numpy() + rng.normal(0.0, noise_sd * 0.5, size=len(base))).astype(int)
        noisy_working = np.clip(noisy_working, 0, base["capacity"].to_numpy())
        noisy_broken = np.clip(noisy_broken, 0, base["capacity"].to_numpy() - noisy_working)
        prior_light_share = np.divide(
            base["prior_broken_light"].to_numpy(),
            np.maximum(1, base["prior_broken_total"].to_numpy()),
        )
        noisy_light = np.clip(np.rint(noisy_broken * prior_light_share), 0, noisy_broken).astype(int)
        noisy_heavy = noisy_broken - noisy_light
        belief["working"] = np.where(exact, base["initial_working"], noisy_working).astype(int)
        belief["broken_light"] = np.where(exact, base["initial_broken_light"], noisy_light).astype(int)
        belief["broken_heavy"] = np.where(exact, base["initial_broken_heavy"], noisy_heavy).astype(int)
        belief["observed_exact"] = exact

    belief["broken_total"] = belief["broken_light"] + belief["broken_heavy"]
    belief["physical_total"] = belief["working"] + belief["broken_total"]
    # Project any noisy values back into physical capacity.
    overflow = np.maximum(0, belief["physical_total"] - belief["capacity"])
    belief["working"] = np.maximum(0, belief["working"] - overflow).astype(int)
    belief["physical_total"] = belief["working"] + belief["broken_total"]
    return belief


def service_components(stations: pd.DataFrame, working_col: str = "working", broken_col: str = "broken_total") -> Dict[str, int]:
    working_shortage = np.maximum(
        0,
        stations["lower_working_band"].to_numpy(dtype=int) - stations[working_col].to_numpy(dtype=int),
    )
    dock_shortage = np.maximum(
        0,
        stations[working_col].to_numpy(dtype=int)
        + stations[broken_col].to_numpy(dtype=int)
        - stations["upper_physical_band"].to_numpy(dtype=int),
    )
    return {
        "working_bike_shortage": int(working_shortage.sum()),
        "free_dock_shortage": int(dock_shortage.sum()),
        "total_service_loss": int(working_shortage.sum() + dock_shortage.sum()),
    }


def station_service_loss(row: Mapping[str, object]) -> int:
    working = int(row["working"])
    broken = int(row["broken_total"])
    lower = int(row["lower_working_band"])
    upper = int(row["upper_physical_band"])
    return max(0, lower - working) + max(0, working + broken - upper)


def euclidean(x1: float, y1: float, x2: float, y2: float) -> float:
    return float(math.hypot(x1 - x2, y1 - y2))


class Environment:
    """True physical simulator shared by every policy."""

    def __init__(
        self,
        instance: InstanceData,
        regime: str,
        information_seed: int,
        execution_seed: int,
        controller_seed: int,
    ):
        self.instance = instance.copy()
        self.config = instance.config
        self.regime = regime
        self.information_seed = int(information_seed)
        self.execution_seed = int(execution_seed)
        self.controller_seed = int(controller_seed)

        true = instance.stations[[
            "station", "x_km", "y_km", "capacity", "target_working",
            "lower_working_band", "upper_physical_band", "minimum_free_docks",
            "initial_working", "initial_broken_light", "initial_broken_heavy",
        ]].copy()
        true = true.rename(columns={
            "initial_working": "working",
            "initial_broken_light": "broken_light",
            "initial_broken_heavy": "broken_heavy",
        })
        true["broken_total"] = true["broken_light"] + true["broken_heavy"]
        true["physical_total"] = true["working"] + true["broken_total"]
        self.true = true.set_index("station", drop=False)
        self.belief = make_belief(instance, regime, information_seed).set_index("station", drop=False)
        self.initial_true = self.true.copy(deep=True)

        self.trucks: Dict[int, TruckState] = {
            k: TruckState(
                truck=k,
                x_km=instance.depot_x,
                y_km=instance.depot_y,
                working_load=self.config.initial_truck_working,
                route=[0],
            )
            for k in range(1, instance.n_trucks + 1)
        }
        self.station_attempt_count: Dict[int, int] = {int(i): 0 for i in self.true.index}
        self.visited: set[int] = set()
        self.events: List[Dict[str, object]] = []
        self.decision_counter = 0
        self.errors: List[str] = []
        self.diagnostics: Dict[str, object] = {
            "belief_mismatch_visits": 0,
            "revelation_broken_correction": 0,
            "physical_transfer_truncations": 0,
            "repair_attempt_truncations": 0,
            "repair_outcome_deviations": 0,
            "infeasible_visit_rejections": 0,
            "repeat_visits": 0,
        }

    def clone(self) -> "Environment":
        return copy.deepcopy(self)

    def truck_remaining_capacity(self, truck_id: int) -> int:
        truck = self.trucks[int(truck_id)]
        return max(0, self.config.truck_capacity - truck.total_load)

    def distance_to(self, truck_id: int, station: int) -> float:
        t = self.trucks[int(truck_id)]
        s = self.true.loc[int(station)]
        return euclidean(t.x_km, t.y_km, float(s.x_km), float(s.y_km))

    def distance_to_depot_from_station(self, station: int) -> float:
        s = self.true.loc[int(station)]
        return euclidean(float(s.x_km), float(s.y_km), self.instance.depot_x, self.instance.depot_y)

    def visit_count(self, station: int) -> int:
        station = int(station)
        return sum(1 for event in self.events if int(event["station"]) == station)

    def station_needs_attention(self, station: int, include_broken: bool = True) -> bool:
        row = self.belief.loc[int(station)]
        if station_service_loss(row) > 0:
            return True
        return include_broken and int(row.broken_total) > 0

    def reveal(self, station: int) -> None:
        station = int(station)
        b_before = self.belief.loc[station].copy()
        t = self.true.loc[station]
        mismatch = (
            int(b_before.working) != int(t.working)
            or int(b_before.broken_light) != int(t.broken_light)
            or int(b_before.broken_heavy) != int(t.broken_heavy)
        )
        if mismatch:
            self.diagnostics["belief_mismatch_visits"] = int(self.diagnostics["belief_mismatch_visits"]) + 1
            correction = int(t.broken_total) - int(b_before.broken_total)
            self.diagnostics["revelation_broken_correction"] = int(self.diagnostics["revelation_broken_correction"]) + correction
        for col in ["working", "broken_light", "broken_heavy", "broken_total", "physical_total"]:
            self.belief.at[station, col] = int(t[col])
        self.belief.at[station, "observed_exact"] = True

    def estimated_action_service_minutes(self, action: Action) -> float:
        return (
            self.config.base_service_min
            + self.config.field_repair_attempt_min * max(0, int(action.repair_attempts))
            + self.config.broken_load_min * max(0, int(action.pickup_light + action.pickup_heavy))
            + self.config.working_handle_min * max(0, int(action.pickup_working + action.drop_working))
        )

    def can_visit_and_return(self, truck_id: int, action: Action) -> bool:
        truck = self.trucks[int(truck_id)]
        if truck.returned_to_depot:
            return False
        travel = self.distance_to(truck_id, action.station) / self.config.truck_speed_km_per_min
        service = self.estimated_action_service_minutes(action)
        back = self.distance_to_depot_from_station(action.station) / self.config.truck_speed_km_per_min
        # Broken unloading at the depot is conservatively bounded by current plus planned pickups.
        unload = self.config.depot_unload_min * min(
            self.config.truck_capacity,
            truck.broken_load + action.pickup_light + action.pickup_heavy,
        )
        return truck.time_min + travel + service + back + unload <= self.config.shift_minutes + 1e-9

    def _repair_successes(self, station: int, attempts: int) -> int:
        successes = 0
        for _ in range(int(attempts)):
            self.station_attempt_count[int(station)] += 1
            attempt_no = self.station_attempt_count[int(station)]
            if event_uniform(self.execution_seed, int(station), attempt_no) < self.config.repair_probability:
                successes += 1
        return successes

    def visit(self, truck_id: int, planned: Action) -> VisitResult:
        truck_id = int(truck_id)
        station = int(planned.station)
        truck = self.trucks[truck_id]
        self.decision_counter += 1

        if station not in self.true.index:
            self.diagnostics["infeasible_visit_rejections"] = int(self.diagnostics["infeasible_visit_rejections"]) + 1
            return VisitResult(station, planned, Action(station), 0, 0.0, 0.0, 0.0, False, "unknown_station")
        if not self.can_visit_and_return(truck_id, planned):
            self.diagnostics["infeasible_visit_rejections"] = int(self.diagnostics["infeasible_visit_rejections"]) + 1
            return VisitResult(station, planned, Action(station), 0, 0.0, 0.0, 0.0, False, "shift_return_infeasible")

        if self.visit_count(station) > 0:
            self.diagnostics["repeat_visits"] = int(self.diagnostics["repeat_visits"]) + 1

        travel_km = self.distance_to(truck_id, station)
        travel_min = travel_km / self.config.truck_speed_km_per_min
        truck.time_min += travel_min
        truck.distance_km += travel_km
        station_row = self.true.loc[station]
        truck.x_km = float(station_row.x_km)
        truck.y_km = float(station_row.y_km)
        truck.route.append(station)
        self.visited.add(station)

        belief_before = self.belief.loc[station].copy()
        true_before = self.true.loc[station].copy()
        self.reveal(station)

        remaining_attempt_budget = max(0, self.config.max_field_attempts_per_truck - truck.repair_attempts_used)
        attempts = min(
            max(0, int(planned.repair_attempts)),
            int(self.true.at[station, "broken_light"]),
            remaining_attempt_budget,
            self.config.max_field_attempts_per_stop,
        )
        if attempts != int(planned.repair_attempts):
            self.diagnostics["repair_attempt_truncations"] = int(self.diagnostics["repair_attempt_truncations"]) + abs(int(planned.repair_attempts) - attempts)
        successes = self._repair_successes(station, attempts)
        planned_successes = int(math.floor(self.config.planning_repair_yield * attempts + 1e-12))
        if successes != planned_successes:
            self.diagnostics["repair_outcome_deviations"] = int(self.diagnostics["repair_outcome_deviations"]) + 1
        truck.repair_attempts_used += attempts
        truck.repair_successes += successes
        self.true.at[station, "broken_light"] = int(self.true.at[station, "broken_light"]) - successes
        self.true.at[station, "working"] = int(self.true.at[station, "working"]) + successes

        # A planned working-bike drop is performed before broken collection.
        # This allows a maintenance truck to release load capacity at a
        # shortage station and then collect broken bikes during the same stop.
        drop_working = 0
        if int(planned.drop_working) > 0:
            station_space = max(
                0,
                int(self.true.at[station, "capacity"])
                - int(self.true.at[station, "working"])
                - int(self.true.at[station, "broken_light"])
                - int(self.true.at[station, "broken_heavy"]),
            )
            drop_working = min(int(planned.drop_working), truck.working_load, station_space)
            self.true.at[station, "working"] = int(self.true.at[station, "working"]) + drop_working
            truck.working_load -= drop_working
            if drop_working != int(planned.drop_working):
                self.diagnostics["physical_transfer_truncations"] = int(self.diagnostics["physical_transfer_truncations"]) + abs(int(planned.drop_working) - drop_working)

        capacity_left = self.truck_remaining_capacity(truck_id)
        pickup_heavy = min(max(0, int(planned.pickup_heavy)), int(self.true.at[station, "broken_heavy"]), capacity_left)
        capacity_left -= pickup_heavy
        pickup_light = min(max(0, int(planned.pickup_light)), int(self.true.at[station, "broken_light"]), capacity_left)
        if pickup_heavy != int(planned.pickup_heavy) or pickup_light != int(planned.pickup_light):
            self.diagnostics["physical_transfer_truncations"] = int(self.diagnostics["physical_transfer_truncations"]) + (
                abs(int(planned.pickup_heavy) - pickup_heavy) + abs(int(planned.pickup_light) - pickup_light)
            )
        self.true.at[station, "broken_heavy"] = int(self.true.at[station, "broken_heavy"]) - pickup_heavy
        self.true.at[station, "broken_light"] = int(self.true.at[station, "broken_light"]) - pickup_light
        truck.broken_load += pickup_heavy + pickup_light

        pickup_working = 0
        if drop_working == 0 and int(planned.pickup_working) > 0:
            capacity_left = self.truck_remaining_capacity(truck_id)
            pickup_working = min(
                int(planned.pickup_working),
                int(self.true.at[station, "working"]),
                capacity_left,
            )
            self.true.at[station, "working"] = int(self.true.at[station, "working"]) - pickup_working
            truck.working_load += pickup_working
            if pickup_working != int(planned.pickup_working):
                self.diagnostics["physical_transfer_truncations"] = int(self.diagnostics["physical_transfer_truncations"]) + abs(int(planned.pickup_working) - pickup_working)

        self.true.at[station, "broken_total"] = int(self.true.at[station, "broken_light"]) + int(self.true.at[station, "broken_heavy"])
        self.true.at[station, "physical_total"] = int(self.true.at[station, "working"]) + int(self.true.at[station, "broken_total"])
        self.reveal(station)

        service_min = (
            self.config.base_service_min
            + self.config.field_repair_attempt_min * attempts
            + self.config.broken_load_min * (pickup_light + pickup_heavy)
            + self.config.working_handle_min * (pickup_working + drop_working)
        )
        truck.time_min += service_min
        realized = Action(
            station=station,
            repair_attempts=attempts,
            pickup_light=pickup_light,
            pickup_heavy=pickup_heavy,
            pickup_working=pickup_working,
            drop_working=drop_working,
            planned_score=planned.planned_score,
            source=planned.source,
        )
        event = {
            "decision": self.decision_counter,
            "truck": truck_id,
            "station": station,
            "travel_km": travel_km,
            "travel_min": travel_min,
            "service_min": service_min,
            "planned_repair_attempts": int(planned.repair_attempts),
            "realized_repair_attempts": attempts,
            "repair_successes": successes,
            "planned_pickup_light": int(planned.pickup_light),
            "realized_pickup_light": pickup_light,
            "planned_pickup_heavy": int(planned.pickup_heavy),
            "realized_pickup_heavy": pickup_heavy,
            "planned_pickup_working": int(planned.pickup_working),
            "realized_pickup_working": pickup_working,
            "planned_drop_working": int(planned.drop_working),
            "realized_drop_working": drop_working,
            "belief_before_working": int(belief_before.working),
            "belief_before_broken": int(belief_before.broken_total),
            "true_before_working": int(true_before.working),
            "true_before_broken": int(true_before.broken_total),
            "true_after_working": int(self.true.at[station, "working"]),
            "true_after_broken": int(self.true.at[station, "broken_total"]),
            "truck_working_after": truck.working_load,
            "truck_broken_after": truck.broken_load,
            "truck_time_after": truck.time_min,
            "source": planned.source,
        }
        self.events.append(event)
        return VisitResult(station, planned, realized, successes, travel_km, travel_min, service_min, True)

    def return_to_depot(self, truck_id: int) -> None:
        truck = self.trucks[int(truck_id)]
        if truck.returned_to_depot:
            return
        distance = euclidean(truck.x_km, truck.y_km, self.instance.depot_x, self.instance.depot_y)
        truck.distance_km += distance
        truck.time_min += distance / self.config.truck_speed_km_per_min
        truck.time_min += self.config.depot_unload_min * truck.broken_load
        truck.x_km = self.instance.depot_x
        truck.y_km = self.instance.depot_y
        truck.route.append(0)
        truck.returned_to_depot = True

    def finalize(self) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, object]]:
        for truck_id in sorted(self.trucks):
            self.return_to_depot(truck_id)

        true = self.true.copy(deep=True)
        components = service_components(true.reset_index(drop=True))
        initial_broken = int(self.initial_true["broken_total"].sum())
        final_broken = int(true["broken_total"].sum())
        repair_attempts = int(sum(t.repair_attempts_used for t in self.trucks.values()))
        repair_successes = int(sum(t.repair_successes for t in self.trucks.values()))
        broken_collected = int(sum(t.broken_load for t in self.trucks.values()))
        working_moved = int(sum(
            int(e["realized_pickup_working"]) + int(e["realized_drop_working"]) for e in self.events
        ))
        distance = float(sum(t.distance_km for t in self.trucks.values()))
        travel_minutes = distance / self.config.truck_speed_km_per_min
        station_service_minutes = self.config.base_service_min * len(self.events)
        repair_minutes = self.config.field_repair_attempt_min * repair_attempts
        broken_loading_minutes = self.config.broken_load_min * broken_collected
        depot_unloading_minutes = self.config.depot_unload_min * broken_collected
        working_handling_minutes = self.config.working_handle_min * working_moved
        active_operational_minutes = (
            travel_minutes
            + station_service_minutes
            + repair_minutes
            + broken_loading_minutes
            + depot_unloading_minutes
            + working_handling_minutes
        )
        # Descriptive reference valuation only. Policy decisions use physical
        # operational effort, not these monetary coefficients.
        reference_operational_cost = (
            self.config.travel_cost_per_km * distance
            + self.config.field_repair_attempt_cost * repair_attempts
            + (self.config.broken_pickup_cost + self.config.depot_processing_cost) * broken_collected
            + self.config.working_handling_cost * working_moved
        )

        station_final = true.reset_index(drop=True).copy()
        station_final["working_shortage"] = np.maximum(
            0, station_final["lower_working_band"] - station_final["working"]
        ).astype(int)
        station_final["free_dock_shortage"] = np.maximum(
            0,
            station_final["working"] + station_final["broken_total"] - station_final["upper_physical_band"],
        ).astype(int)
        station_final["visited"] = station_final["station"].isin(self.visited)

        truck_rows = []
        route_rows = []
        for truck_id, truck in sorted(self.trucks.items()):
            truck_rows.append({
                "truck": truck_id,
                "working_load_end": truck.working_load,
                "broken_load_end": truck.broken_load,
                "distance_km": truck.distance_km,
                "completion_min": truck.time_min,
                "repair_attempts": truck.repair_attempts_used,
                "repair_successes": truck.repair_successes,
                "visited_stations": sum(1 for x in truck.route if x != 0),
                "route": " -> ".join(map(str, truck.route)),
            })
            for sequence, node in enumerate(truck.route):
                route_rows.append({
                    "truck": truck_id,
                    "sequence": sequence,
                    "node": node,
                    "node_type": "depot" if node == 0 else "station",
                })

        checks = self.validate()
        summary: Dict[str, object] = {
            **components,
            "final_broken_backlog": final_broken,
            "initial_broken": initial_broken,
            "broken_collected": broken_collected,
            "repair_attempts": repair_attempts,
            "repair_successes": repair_successes,
            "working_moved": working_moved,
            "distance_km": distance,
            "travel_minutes": float(travel_minutes),
            "station_service_minutes": float(station_service_minutes),
            "repair_minutes": float(repair_minutes),
            "broken_loading_minutes": float(broken_loading_minutes),
            "depot_unloading_minutes": float(depot_unloading_minutes),
            "working_handling_minutes": float(working_handling_minutes),
            "active_operational_minutes": float(active_operational_minutes),
            "reference_operational_cost": float(reference_operational_cost),
            # Backward-compatible alias. It must not be used to select the
            # overall policy winner.
            "operational_cost": float(reference_operational_cost),
            "stations_visited": len(self.visited),
            "max_completion_min": float(max(t.time_min for t in self.trucks.values())),
            "checks_passed": bool(all(checks.values())),
            "checks": checks,
            "errors": list(self.errors),
        }
        return (
            summary,
            station_final,
            pd.DataFrame(truck_rows),
            pd.DataFrame(self.events),
            pd.DataFrame(route_rows),
            dict(self.diagnostics),
        )

    def validate(self) -> Dict[str, bool]:
        station_working = int(self.true["working"].sum())
        station_broken = int(self.true["broken_total"].sum())
        truck_working = int(sum(t.working_load for t in self.trucks.values()))
        truck_broken = int(sum(t.broken_load for t in self.trucks.values()))
        initial_station_working = int(self.initial_true["working"].sum())
        initial_station_broken = int(self.initial_true["broken_total"].sum())
        initial_truck_working = self.instance.n_trucks * self.config.initial_truck_working
        repair_successes = int(sum(t.repair_successes for t in self.trucks.values()))

        physical_capacity = bool((self.true["physical_total"] <= self.true["capacity"]).all())
        nonnegative = bool((self.true[["working", "broken_light", "broken_heavy"]] >= 0).all().all())
        truck_capacity = all(t.total_load <= self.config.truck_capacity for t in self.trucks.values())
        shift = all(t.time_min <= self.config.shift_minutes + 1e-7 for t in self.trucks.values())
        working_conservation = (
            station_working + truck_working
            == initial_station_working + initial_truck_working + repair_successes
        )
        broken_conservation = (
            station_broken + truck_broken + repair_successes == initial_station_broken
        )
        return {
            "station_capacity": physical_capacity,
            "nonnegative_inventory": nonnegative,
            "truck_capacity": bool(truck_capacity),
            "shift_limit": bool(shift),
            "working_conservation": bool(working_conservation),
            "broken_conservation": bool(broken_conservation),
        }


def action_from_belief(
    env: Environment,
    truck_id: int,
    station: int,
    role: str = "balanced",
    service_guard: bool = True,
    capacity_reserve: int = 0,
) -> Action:
    """Construct a coefficient-free, physically sequenced local action."""
    station = int(station)
    truck = env.trucks[int(truck_id)]
    row = env.belief.loc[station]
    working = int(row.working)
    light = int(row.broken_light)
    heavy = int(row.broken_heavy)
    broken = light + heavy
    lower = int(row.lower_working_band)
    upper = int(row.upper_physical_band)
    target = int(row.target_working)

    remaining_attempts = max(0, env.config.max_field_attempts_per_truck - truck.repair_attempts_used)
    attempts = min(light, env.config.max_field_attempts_per_stop, remaining_attempts)
    if role == "service":
        attempts = min(attempts, max(0, lower - working))
    planned_successes = int(math.floor(env.config.planning_repair_yield * attempts + 1e-12))
    expected_working = working + planned_successes
    expected_broken = broken - planned_successes

    working_shortage = max(0, lower - expected_working)
    drop_working = min(working_shortage, truck.working_load) if working_shortage > 0 else 0

    # A working-bike drop frees truck capacity before broken collection.
    effective_capacity = max(
        0,
        env.config.truck_capacity - truck.total_load + drop_working - max(0, capacity_reserve),
    )
    dock_pressure = max(0, expected_working + expected_broken + drop_working - upper)
    if role == "maintenance":
        desired_broken = expected_broken
    elif role == "service":
        desired_broken = dock_pressure
    else:
        desired_broken = max(dock_pressure, min(expected_broken, 2))

    pickup_heavy = min(heavy, desired_broken, effective_capacity)
    effective_capacity -= pickup_heavy
    light_after_repair = max(0, light - planned_successes)
    pickup_light = min(light_after_repair, max(0, desired_broken - pickup_heavy), effective_capacity)

    pickup_working = 0
    if drop_working == 0:
        surplus_floor = lower if service_guard else max(0, target - 2 * env.config.service_band_tolerance)
        surplus = max(0, expected_working - surplus_floor)
        remaining_capacity = max(
            0,
            env.config.truck_capacity
            - truck.total_load
            - pickup_heavy
            - pickup_light
            - max(0, capacity_reserve),
        )
        if role != "maintenance" or dock_pressure > 0:
            pickup_working = min(surplus, remaining_capacity)

    return Action(
        station=station,
        repair_attempts=attempts,
        pickup_light=pickup_light,
        pickup_heavy=pickup_heavy,
        pickup_working=pickup_working,
        drop_working=drop_working,
        source=f"belief_{role}",
    )

def urgency_key(
    env: Environment,
    truck_id: int,
    station: int,
    role: str = "balanced",
) -> Tuple[float, float, float, int]:
    """Coefficient-free candidate ordering.

    The tuple is sorted in ascending order. It uses observable physical
    quantities only: service need, broken-bike need, and travel distance.
    """
    row = env.belief.loc[int(station)]
    service = float(station_service_loss(row))
    broken = float(int(row.broken_total))
    distance = float(env.distance_to(truck_id, int(station)))
    if role == "maintenance":
        return (-broken, -service, distance, int(station))
    # Balanced and service roles preserve service as the first priority.
    return (-service, -broken, distance, int(station))


def urgency_score(
    env: Environment,
    truck_id: int,
    station: int,
    role: str = "balanced",
) -> float:
    """Deprecated scalar compatibility view; new policies use urgency_key."""
    key = urgency_key(env, truck_id, station, role)
    return float(-1_000_000.0 * key[0] - 1_000.0 * key[1] - key[2])


def write_policy_result(result: PolicyResult, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.station_final.to_csv(output_dir / "station_final.csv", index=False)
    result.truck_final.to_csv(output_dir / "truck_final.csv", index=False)
    result.event_log.to_csv(output_dir / "event_log.csv", index=False)
    result.routes.to_csv(output_dir / "routes.csv", index=False)
    payload = {
        "policy": result.policy,
        "information_regime": result.information_regime,
        "instance_id": result.instance_id,
        "information_seed": result.information_seed,
        "execution_seed": result.execution_seed,
        "controller_seed": result.controller_seed,
        "runtime_seconds": result.runtime_seconds,
        **result.summary,
        "diagnostics": result.diagnostics,
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def summary_row(result: PolicyResult) -> Dict[str, object]:
    return {
        "policy": result.policy,
        "information_regime": result.information_regime,
        "instance_id": result.instance_id,
        "information_seed": result.information_seed,
        "execution_seed": result.execution_seed,
        "controller_seed": result.controller_seed,
        "runtime_seconds": result.runtime_seconds,
        **result.summary,
        "scale": result.instance_id.split("_", 1)[0],
    }


def build_policy_result(
    policy: str,
    env: Environment,
    runtime_seconds: float,
    extra_diagnostics: Optional[Mapping[str, object]] = None,
) -> PolicyResult:
    summary, station_final, truck_final, event_log, routes, diagnostics = env.finalize()
    if extra_diagnostics:
        diagnostics.update(dict(extra_diagnostics))
    return PolicyResult(
        policy=str(policy),
        information_regime=env.regime,
        instance_id=env.instance.instance_id,
        information_seed=env.information_seed,
        execution_seed=env.execution_seed,
        controller_seed=env.controller_seed,
        runtime_seconds=float(runtime_seconds),
        summary=summary,
        station_final=station_final,
        truck_final=truck_final,
        event_log=event_log,
        routes=routes,
        diagnostics=diagnostics,
    )
