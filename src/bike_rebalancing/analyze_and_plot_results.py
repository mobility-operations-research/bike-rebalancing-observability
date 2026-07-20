#!/usr/bin/env python3
"""Statistical analysis and publication figure generation.

This script reads the archived main experiment (300 runs) and confirmatory
Simheuristic ablation (120 runs). It does NOT rerun the simulation or policies.

Outputs
-------
- Greenhouse--Geisser-corrected repeated-measures factorial tests
- Mauchly sphericity diagnostics
- paired sign-flip tests, bootstrap confidence intervals, FDR q-values,
  and rank-biserial effect sizes
- descriptive and publication-ready tables
- updated Figures 5--14 in SVG, PDF, and 600-dpi PNG
- a ZIP archive containing all outputs

Dependencies: numpy, pandas, scipy, matplotlib (no optional packages required).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import shutil
import sys
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
import scipy
from scipy import stats


# ---------------------------------------------------------------------------
# Constants and display labels
# ---------------------------------------------------------------------------
POLICIES = [
    "baseline_mip",
    "s1_exploration_two_stage",
    "s2_rolling_mip",
    "s3_role_specialised",
    "simheuristic_service_guarded",
]
POLICY_LABEL = {
    "baseline_mip": "Baseline MIP",
    "s1_exploration_two_stage": "S1",
    "s2_rolling_mip": "S2",
    "s3_role_specialised": "S3",
    "simheuristic_service_guarded": "Risk-aware\nSimheuristic",
    "simheuristic_base_heuristic": "Deterministic\nbase",
}
POLICY_SHORT = {
    "baseline_mip": "Baseline",
    "s1_exploration_two_stage": "S1",
    "s2_rolling_mip": "S2",
    "s3_role_specialised": "S3",
    "simheuristic_service_guarded": "Risk-aware",
    "simheuristic_base_heuristic": "Base",
}
REGIMES = ["perfect", "partial", "prior_only"]
REGIME_LABEL = {"perfect": "Perfect", "partial": "Partial", "prior_only": "Prior-only"}
ABLATION_POLICIES = ["simheuristic_base_heuristic", "simheuristic_service_guarded"]

OUTCOME_SPECS = {
    "total_service_loss": {
        "label": "Total service loss",
        "ylabel": "Mean total service loss",
        "transform": None,
    },
    "final_broken_backlog": {
        "label": "Terminal broken-bike backlog",
        "ylabel": "Mean terminal broken-bike backlog",
        "transform": None,
    },
    "active_operational_minutes": {
        "label": "Active operational effort",
        "ylabel": "Mean active operational effort (truck-min)",
        "transform": None,
    },
    "runtime_seconds": {
        "label": "Runtime",
        "ylabel": "Runtime (s)",
        "transform": np.log1p,
    },
}

REFERENCE_COEFFICIENTS = {
    "distance_km": 1.3,
    "repair_attempts": 4.0,
    "broken_collected": 8.0,
    "working_moved": 0.25,
}


# ---------------------------------------------------------------------------
# Command line and deterministic random-number helpers
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, required=True, help="Main 300-run all_results CSV")
    p.add_argument("--ablation", type=Path, required=True, help="Ablation 120-run all_results CSV")
    p.add_argument("--output", type=Path, required=True, help="Output directory")
    p.add_argument("--bootstrap", type=int, default=30000, help="Bootstrap repetitions")
    p.add_argument("--signflip", type=int, default=50000, help="Sign-flip repetitions")
    p.add_argument("--dpi", type=int, default=600, help="PNG resolution")
    return p.parse_args()


def stable_rng(*parts: object) -> np.random.Generator:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") % (2**32 - 1)
    return np.random.default_rng(seed)


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "<.001"
    return f"{p:.3f}".lstrip("0")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def require_columns(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def validate_data(main: pd.DataFrame, ablation: pd.DataFrame) -> dict:
    required = {
        "policy", "information_regime", "replication", "runtime_seconds",
        "total_service_loss", "final_broken_backlog", "active_operational_minutes",
        "distance_km", "repair_attempts", "broken_collected", "working_moved",
        "checks_passed", "information_seed", "execution_seed",
    }
    require_columns(main, required, "Main data")
    require_columns(ablation, required, "Ablation data")

    main = main.copy()
    ablation = ablation.copy()
    main["replication"] = main["replication"].astype(int)
    ablation["replication"] = ablation["replication"].astype(int)

    main_expected = {(r, g, p) for r in range(1, 21) for g in REGIMES for p in POLICIES}
    main_actual = set(map(tuple, main[["replication", "information_regime", "policy"]].itertuples(index=False, name=None)))
    abl_expected = {(r, g, p) for r in range(1, 21) for g in REGIMES for p in ABLATION_POLICIES}
    abl_actual = set(map(tuple, ablation[["replication", "information_regime", "policy"]].itertuples(index=False, name=None)))

    dup_main = int(main.duplicated(["replication", "information_regime", "policy"]).sum())
    dup_abl = int(ablation.duplicated(["replication", "information_regime", "policy"]).sum())

    seed_pair_main = bool(
        main.groupby("replication")[["information_seed", "execution_seed"]]
        .nunique().le(1).all().all()
    )
    seed_pair_abl = bool(
        ablation.groupby("replication")[["information_seed", "execution_seed"]]
        .nunique().le(1).all().all()
    )

    report = {
        "main_rows": int(len(main)),
        "ablation_rows": int(len(ablation)),
        "main_missing_cells": [list(x) for x in sorted(main_expected - main_actual)],
        "main_unexpected_cells": [list(x) for x in sorted(main_actual - main_expected)],
        "ablation_missing_cells": [list(x) for x in sorted(abl_expected - abl_actual)],
        "ablation_unexpected_cells": [list(x) for x in sorted(abl_actual - abl_expected)],
        "main_duplicate_cells": dup_main,
        "ablation_duplicate_cells": dup_abl,
        "main_all_checks_passed": bool(main["checks_passed"].astype(bool).all()),
        "ablation_all_checks_passed": bool(ablation["checks_passed"].astype(bool).all()),
        "main_seeds_paired_within_replication": seed_pair_main,
        "ablation_seeds_paired_within_replication": seed_pair_abl,
    }
    report["all_integrity_checks_passed"] = all([
        report["main_rows"] == 300,
        report["ablation_rows"] == 120,
        not report["main_missing_cells"],
        not report["main_unexpected_cells"],
        not report["ablation_missing_cells"],
        not report["ablation_unexpected_cells"],
        dup_main == 0,
        dup_abl == 0,
        report["main_all_checks_passed"],
        report["ablation_all_checks_passed"],
        seed_pair_main,
        seed_pair_abl,
    ])
    if not report["all_integrity_checks_passed"]:
        raise ValueError("Data integrity checks failed. See data_integrity_report.json after correction.")
    return report


# ---------------------------------------------------------------------------
# Resampling and effect sizes
# ---------------------------------------------------------------------------
def bootstrap_mean_ci(values: np.ndarray, reps: int, key: str) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (float("nan"), float("nan"))
    if x.size == 1 or np.allclose(x, x[0]):
        return (float(x.mean()), float(x.mean()))
    rng = stable_rng("bootstrap", key, reps)
    # Chunked bootstrap avoids excessive memory on lower-memory Windows systems.
    chunk = min(5000, reps)
    boot_means: list[np.ndarray] = []
    completed = 0
    while completed < reps:
        n = min(chunk, reps - completed)
        idx = rng.integers(0, x.size, size=(n, x.size))
        boot_means.append(x[idx].mean(axis=1))
        completed += n
    b = np.concatenate(boot_means)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return float(lo), float(hi)


def signflip_p(diff: np.ndarray, reps: int, key: str) -> float:
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    if np.allclose(d, 0):
        return 1.0
    observed = abs(float(d.mean()))
    rng = stable_rng("signflip", key, reps)
    exceed = 0
    completed = 0
    chunk = 5000
    while completed < reps:
        n = min(chunk, reps - completed)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n, d.size))
        sims = np.abs((signs * d).mean(axis=1))
        exceed += int(np.count_nonzero(sims >= observed - 1e-14))
        completed += n
    return (exceed + 1.0) / (reps + 1.0)


def rank_biserial_lower_is_better(diff_a_minus_b: np.ndarray) -> float:
    """Positive values indicate that policy A tends to have lower outcomes."""
    d = np.asarray(diff_a_minus_b, dtype=float)
    d = d[np.isfinite(d) & (~np.isclose(d, 0.0))]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d), method="average")
    rank_a_worse = float(ranks[d > 0].sum())
    rank_a_better = float(ranks[d < 0].sum())
    return (rank_a_better - rank_a_worse) / (rank_a_better + rank_a_worse)


def bh_adjust(values: pd.Series) -> np.ndarray:
    p = values.to_numpy(dtype=float)
    out = np.full(p.size, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    if valid.size == 0:
        return out
    order = valid[np.argsort(p[valid])]
    ranked = p[order] * valid.size / np.arange(1, valid.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[order] = np.minimum(ranked, 1.0)
    return out


# ---------------------------------------------------------------------------
# Repeated-measures ANOVA, sphericity, and GG correction
# ---------------------------------------------------------------------------
def orthonormal_helmert(levels: int) -> np.ndarray:
    """Rows form an orthonormal Helmert contrast basis."""
    if levels < 2:
        raise ValueError("At least two levels are required")
    h = np.zeros((levels - 1, levels), dtype=float)
    for j in range(1, levels):
        h[j - 1, :j] = 1.0 / math.sqrt(j * (j + 1.0))
        h[j - 1, j] = -j / math.sqrt(j * (j + 1.0))
    return h


def gg_and_mauchly(scores: np.ndarray) -> dict:
    """Calculate GG epsilon and an approximate Mauchly test in contrast space.

    `scores` has shape (subjects, contrast degrees of freedom). For a main
    effect, these are orthonormal within-factor contrast scores. For the
    interaction, they are Kronecker-product contrast scores.
    """
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores).all(axis=1)]
    n, q = scores.shape
    if q == 1:
        return {
            "n_subjects": n,
            "contrast_df": q,
            "gg_epsilon": 1.0,
            "lower_bound_epsilon": 1.0,
            "mauchly_W": 1.0,
            "mauchly_chi_square": 0.0,
            "mauchly_df": 1,
            "mauchly_p": 1.0,
            "sphericity_supported_at_0_05": True,
        }

    s = np.cov(scores, rowvar=False, ddof=1)
    s = np.atleast_2d(s)
    eig = np.linalg.eigvalsh((s + s.T) / 2.0)
    tol = np.finfo(float).eps * max(1.0, float(np.max(np.abs(eig)))) * q
    eig = np.clip(eig, tol, None)

    trace = float(eig.sum())
    epsilon = (trace * trace) / (q * float(np.square(eig).sum()))
    epsilon = float(np.clip(epsilon, 1.0 / q, 1.0))

    mean_eig = trace / q
    log_w = float(np.log(eig).sum() - q * np.log(mean_eig))
    w = float(np.clip(np.exp(log_w), 0.0, 1.0))

    # Standard small-sample correction used for Mauchly's test, written in
    # terms of the contrast-space dimension q (= number of conditions - 1).
    f = 1.0 - (2.0 * q * q + q + 2.0) / (6.0 * q * (n - 1.0))
    chi_square = float(-(n - 1.0) * f * log_w)
    k_conditions = q + 1
    mauchly_df = int(k_conditions * (k_conditions - 1) / 2 - 1)
    mauchly_df = max(1, mauchly_df)
    p1 = float(stats.chi2.sf(chi_square, mauchly_df))
    if q > 2:
        w2 = (
            (q + 2.0) * (q - 1.0) * (q - 2.0)
            * (2.0 * q**3 + 6.0 * q**2 + 3.0 * k_conditions + 2.0)
            / (288.0 * ((n - 1.0) * q * f) ** 2)
        )
        p2 = float(stats.chi2.sf(chi_square, mauchly_df + 4))
        p_value = float(p1 + w2 * (p2 - p1))
    else:
        p_value = p1

    return {
        "n_subjects": n,
        "contrast_df": q,
        "gg_epsilon": epsilon,
        "lower_bound_epsilon": 1.0 / q,
        "mauchly_W": w,
        "mauchly_chi_square": chi_square,
        "mauchly_df": mauchly_df,
        "mauchly_p": p_value,
        "sphericity_supported_at_0_05": bool(p_value >= 0.05),
    }


def balanced_array(df: pd.DataFrame, metric: str, transform: Callable | None) -> np.ndarray:
    reps = sorted(df["replication"].astype(int).unique())
    arr = np.empty((len(reps), len(POLICIES), len(REGIMES)), dtype=float)
    for i, rep in enumerate(reps):
        for j, policy in enumerate(POLICIES):
            for k, regime in enumerate(REGIMES):
                row = df[(df["replication"] == rep) & (df["policy"] == policy) & (df["information_regime"] == regime)]
                if len(row) != 1:
                    raise ValueError(f"Incomplete cell: rep={rep}, policy={policy}, regime={regime}")
                arr[i, j, k] = float(row.iloc[0][metric])
    return transform(arr) if transform is not None else arr


def rm_factorial_anova(df: pd.DataFrame, metric: str, transform: Callable | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    arr = balanced_array(df, metric, transform)
    n, a, b = arr.shape
    grand = arr.mean()
    subject_mean = arr.mean(axis=(1, 2))
    a_mean = arr.mean(axis=(0, 2))
    b_mean = arr.mean(axis=(0, 1))
    ab_mean = arr.mean(axis=0
    )
    subject_a = arr.mean(axis=2)
    subject_b = arr.mean(axis=1)

    ss_total = float(np.square(arr - grand).sum())
    ss_subject = float(a * b * np.square(subject_mean - grand).sum())
    ss_a = float(n * b * np.square(a_mean - grand).sum())
    ss_b = float(n * a * np.square(b_mean - grand).sum())
    ss_ab = float(n * np.square(ab_mean - a_mean[:, None] - b_mean[None, :] + grand).sum())
    ss_subject_a = float(b * np.square(subject_a - subject_mean[:, None] - a_mean[None, :] + grand).sum())
    ss_subject_b = float(a * np.square(subject_b - subject_mean[:, None] - b_mean[None, :] + grand).sum())
    ss_subject_ab = float(ss_total - ss_subject - ss_a - ss_b - ss_ab - ss_subject_a - ss_subject_b)
    if ss_subject_ab < 0 and abs(ss_subject_ab) < 1e-8:
        ss_subject_ab = 0.0

    ca = orthonormal_helmert(a)
    cb = orthonormal_helmert(b)
    policy_scores = arr.mean(axis=2) @ ca.T
    information_scores = arr.mean(axis=1) @ cb.T
    interaction_scores = np.vstack([(ca @ arr[s] @ cb.T).reshape(-1) for s in range(n)])

    sphericity = {
        "policy": gg_and_mauchly(policy_scores),
        "information": gg_and_mauchly(information_scores),
        "policy_x_information": gg_and_mauchly(interaction_scores),
    }

    effects = [
        ("policy", ss_a, a - 1, ss_subject_a, (n - 1) * (a - 1)),
        ("information", ss_b, b - 1, ss_subject_b, (n - 1) * (b - 1)),
        ("policy_x_information", ss_ab, (a - 1) * (b - 1), ss_subject_ab, (n - 1) * (a - 1) * (b - 1)),
    ]

    rows = []
    for effect, ss_effect, df_effect, ss_error, df_error in effects:
        ms_effect = ss_effect / df_effect
        ms_error = ss_error / df_error
        f_value = ms_effect / ms_error
        p_uncorrected = float(stats.f.sf(f_value, df_effect, df_error))
        eps = sphericity[effect]["gg_epsilon"]
        df_effect_gg = eps * df_effect
        df_error_gg = eps * df_error
        p_gg = float(stats.f.sf(f_value, df_effect_gg, df_error_gg))
        partial_eta = ss_effect / (ss_effect + ss_error)
        rows.append({
            "outcome": metric,
            "analysis_scale": "log1p" if transform is not None else "original",
            "effect": effect,
            "ss_effect": ss_effect,
            "ss_error": ss_error,
            "df_effect_uncorrected": df_effect,
            "df_error_uncorrected": df_error,
            "F": f_value,
            "p_uncorrected": p_uncorrected,
            "partial_eta_squared": partial_eta,
            "gg_epsilon": eps,
            "df_effect_GG": df_effect_gg,
            "df_error_GG": df_error_gg,
            "p_GG": p_gg,
            "GG_supported_at_0_05": bool(p_gg < 0.05),
        })

    sph_rows = []
    for effect, values in sphericity.items():
        sph_rows.append({"outcome": metric, "analysis_scale": "log1p" if transform is not None else "original", "effect": effect, **values})
    return pd.DataFrame(rows), pd.DataFrame(sph_rows)


# ---------------------------------------------------------------------------
# Descriptive, paired, and lexicographic analyses
# ---------------------------------------------------------------------------
def descriptive(df: pd.DataFrame, policies: list[str], metrics: list[str], bootstrap_reps: int) -> pd.DataFrame:
    rows = []
    for regime in REGIMES:
        for policy in policies:
            g = df[(df["information_regime"] == regime) & (df["policy"] == policy)].sort_values("replication")
            for metric in metrics:
                x = g[metric].to_numpy(dtype=float)
                lo, hi = bootstrap_mean_ci(x, bootstrap_reps, f"desc-{regime}-{policy}-{metric}")
                rows.append({
                    "information_regime": regime,
                    "policy": policy,
                    "metric": metric,
                    "n": int(x.size),
                    "mean": float(x.mean()),
                    "sd": float(x.std(ddof=1)),
                    "median": float(np.median(x)),
                    "q1": float(np.quantile(x, 0.25)),
                    "q3": float(np.quantile(x, 0.75)),
                    "iqr": float(np.quantile(x, 0.75) - np.quantile(x, 0.25)),
                    "minimum": float(x.min()),
                    "maximum": float(x.max()),
                    "mean_ci95_low": lo,
                    "mean_ci95_high": hi,
                })
    return pd.DataFrame(rows)


def paired_policy_tests(main: pd.DataFrame, bootstrap_reps: int, signflip_reps: int) -> pd.DataFrame:
    rows = []
    for metric, spec in OUTCOME_SPECS.items():
        transform = spec["transform"]
        for regime in REGIMES:
            d = main[main["information_regime"] == regime]
            for policy_a, policy_b in itertools.combinations(POLICIES, 2):
                a = d[d["policy"] == policy_a].sort_values("replication")
                b = d[d["policy"] == policy_b].sort_values("replication")
                if not np.array_equal(a["replication"].to_numpy(), b["replication"].to_numpy()):
                    raise ValueError("Paired replication mismatch")
                raw_a = a[metric].to_numpy(dtype=float)
                raw_b = b[metric].to_numpy(dtype=float)
                test_a = transform(raw_a) if transform is not None else raw_a
                test_b = transform(raw_b) if transform is not None else raw_b
                diff = test_a - test_b
                raw_diff = raw_a - raw_b
                ci_lo, ci_hi = bootstrap_mean_ci(diff, bootstrap_reps, f"pair-{metric}-{regime}-{policy_a}-{policy_b}")
                rows.append({
                    "outcome": metric,
                    "analysis_scale": "log1p" if transform is not None else "original",
                    "information_regime": regime,
                    "policy_a": policy_a,
                    "policy_b": policy_b,
                    "n_pairs": int(diff.size),
                    "raw_mean_a": float(raw_a.mean()),
                    "raw_mean_b": float(raw_b.mean()),
                    "raw_mean_difference_a_minus_b": float(raw_diff.mean()),
                    "analysis_mean_difference_a_minus_b": float(diff.mean()),
                    "analysis_ci95_low": ci_lo,
                    "analysis_ci95_high": ci_hi,
                    "signflip_p": signflip_p(diff, signflip_reps, f"pair-{metric}-{regime}-{policy_a}-{policy_b}"),
                    "rank_biserial_A_advantage": rank_biserial_lower_is_better(diff),
                    "A_better_count": int(np.sum(diff < 0)),
                    "ties": int(np.sum(np.isclose(diff, 0.0))),
                    "B_better_count": int(np.sum(diff > 0)),
                })
    out = pd.DataFrame(rows)
    out["fdr_q"] = np.nan
    for outcome, idx in out.groupby("outcome").groups.items():
        out.loc[idx, "fdr_q"] = bh_adjust(out.loc[idx, "signflip_p"])
    out["direction_supported"] = (
        (out["fdr_q"] < 0.05)
        & ((out["analysis_ci95_low"] > 0) | (out["analysis_ci95_high"] < 0))
    )
    return out


def within_policy_information_tests(main: pd.DataFrame, bootstrap_reps: int, signflip_reps: int) -> pd.DataFrame:
    rows = []
    for metric, spec in OUTCOME_SPECS.items():
        transform = spec["transform"]
        for policy in POLICIES:
            d = main[main["policy"] == policy]
            for regime_a, regime_b in itertools.combinations(REGIMES, 2):
                a = d[d["information_regime"] == regime_a].sort_values("replication")
                b = d[d["information_regime"] == regime_b].sort_values("replication")
                raw_a = a[metric].to_numpy(dtype=float)
                raw_b = b[metric].to_numpy(dtype=float)
                test_a = transform(raw_a) if transform is not None else raw_a
                test_b = transform(raw_b) if transform is not None else raw_b
                diff = test_a - test_b
                ci_lo, ci_hi = bootstrap_mean_ci(diff, bootstrap_reps, f"info-{metric}-{policy}-{regime_a}-{regime_b}")
                rows.append({
                    "outcome": metric,
                    "analysis_scale": "log1p" if transform is not None else "original",
                    "policy": policy,
                    "regime_a": regime_a,
                    "regime_b": regime_b,
                    "n_pairs": int(diff.size),
                    "raw_mean_a": float(raw_a.mean()),
                    "raw_mean_b": float(raw_b.mean()),
                    "analysis_mean_difference_a_minus_b": float(diff.mean()),
                    "analysis_ci95_low": ci_lo,
                    "analysis_ci95_high": ci_hi,
                    "signflip_p": signflip_p(diff, signflip_reps, f"info-{metric}-{policy}-{regime_a}-{regime_b}"),
                    "rank_biserial_A_advantage": rank_biserial_lower_is_better(diff),
                })
    out = pd.DataFrame(rows)
    out["fdr_q"] = np.nan
    for outcome, idx in out.groupby("outcome").groups.items():
        out.loc[idx, "fdr_q"] = bh_adjust(out.loc[idx, "signflip_p"])
    out["direction_supported"] = (
        (out["fdr_q"] < 0.05)
        & ((out["analysis_ci95_low"] > 0) | (out["analysis_ci95_high"] < 0))
    )
    return out


def lexicographic_results(main: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail = []
    for (replication, regime), g in main.groupby(["replication", "information_regime"]):
        ranked = g.sort_values(
            ["total_service_loss", "final_broken_backlog", "active_operational_minutes", "policy"],
            kind="mergesort",
        ).copy()
        ranked["lexicographic_rank"] = np.arange(1, len(ranked) + 1)
        detail.append(ranked[[
            "replication", "information_regime", "policy", "total_service_loss",
            "final_broken_backlog", "active_operational_minutes", "lexicographic_rank",
        ]])
    detail_df = pd.concat(detail, ignore_index=True)
    summary = detail_df.groupby(["information_regime", "policy"], as_index=False).agg(
        mean_rank=("lexicographic_rank", "mean"),
        median_rank=("lexicographic_rank", "median"),
        win_count=("lexicographic_rank", lambda s: int((s == 1).sum())),
        win_rate=("lexicographic_rank", lambda s: float((s == 1).mean())),
    )
    return detail_df, summary


def ablation_tests(ablation: pd.DataFrame, bootstrap_reps: int, signflip_reps: int) -> pd.DataFrame:
    rows = []
    for metric, spec in OUTCOME_SPECS.items():
        transform = spec["transform"]
        for regime in REGIMES + ["pooled"]:
            d = ablation if regime == "pooled" else ablation[ablation["information_regime"] == regime]
            base = d[d["policy"] == "simheuristic_base_heuristic"].sort_values(["information_regime", "replication"])
            risk = d[d["policy"] == "simheuristic_service_guarded"].sort_values(["information_regime", "replication"])
            raw_base = base[metric].to_numpy(dtype=float)
            raw_risk = risk[metric].to_numpy(dtype=float)
            test_base = transform(raw_base) if transform is not None else raw_base
            test_risk = transform(raw_risk) if transform is not None else raw_risk
            diff = test_risk - test_base
            ci_lo, ci_hi = bootstrap_mean_ci(diff, bootstrap_reps, f"ablation-{metric}-{regime}")
            rows.append({
                "outcome": metric,
                "analysis_scale": "log1p" if transform is not None else "original",
                "information_regime": regime,
                "n_pairs": int(diff.size),
                "base_raw_mean": float(raw_base.mean()),
                "risk_raw_mean": float(raw_risk.mean()),
                "raw_mean_difference_risk_minus_base": float((raw_risk - raw_base).mean()),
                "analysis_mean_difference_risk_minus_base": float(diff.mean()),
                "analysis_ci95_low": ci_lo,
                "analysis_ci95_high": ci_hi,
                "signflip_p": signflip_p(diff, signflip_reps, f"ablation-{metric}-{regime}"),
                "rank_biserial_risk_advantage": rank_biserial_lower_is_better(diff),
                "risk_better_count": int(np.sum(diff < 0)),
                "ties": int(np.sum(np.isclose(diff, 0.0))),
                "base_better_count": int(np.sum(diff > 0)),
            })
    out = pd.DataFrame(rows)
    out["fdr_q"] = np.nan
    for outcome, idx in out.groupby("outcome").groups.items():
        out.loc[idx, "fdr_q"] = bh_adjust(out.loc[idx, "signflip_p"])
    out["direction_supported"] = (
        (out["fdr_q"] < 0.05)
        & ((out["analysis_ci95_low"] > 0) | (out["analysis_ci95_high"] < 0))
    )
    return out


def cost_sensitivity(main: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scenario_rows = []
    result_rows = []
    for md, mr, mb, mw in itertools.product([0.5, 1.0, 2.0], repeat=4):
        scenario = f"d{md:g}_r{mr:g}_b{mb:g}_w{mw:g}"
        coefficients = {
            "distance_km": REFERENCE_COEFFICIENTS["distance_km"] * md,
            "repair_attempts": REFERENCE_COEFFICIENTS["repair_attempts"] * mr,
            "broken_collected": REFERENCE_COEFFICIENTS["broken_collected"] * mb,
            "working_moved": REFERENCE_COEFFICIENTS["working_moved"] * mw,
        }
        scenario_rows.append({
            "scenario": scenario,
            "distance_multiplier": md,
            "repair_multiplier": mr,
            "broken_multiplier": mb,
            "working_multiplier": mw,
            "c_distance": coefficients["distance_km"],
            "c_repair": coefficients["repair_attempts"],
            "c_broken": coefficients["broken_collected"],
            "c_working": coefficients["working_moved"],
        })
        d = main[["replication", "information_regime", "policy"]].copy()
        d["scenario"] = scenario
        d["cost_index"] = sum(main[col] * value for col, value in coefficients.items())
        result_rows.append(d)
    scenarios = pd.DataFrame(scenario_rows)
    expanded = pd.concat(result_rows, ignore_index=True)
    scenario_means = expanded.groupby(["information_regime", "policy", "scenario"], as_index=False)["cost_index"].mean()
    ranges = scenario_means.groupby(["information_regime", "policy"], as_index=False).agg(
        minimum_scenario_mean=("cost_index", "min"),
        median_scenario_mean=("cost_index", "median"),
        mean_scenario_mean=("cost_index", "mean"),
        maximum_scenario_mean=("cost_index", "max"),
    )
    return scenarios, scenario_means, ranges


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.titlesize": 15,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_figure(fig: plt.Figure, figures_dir: Path, stem: str, dpi: int) -> None:
    for extension in ("svg", "pdf", "png"):
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
        if extension == "png":
            kwargs["dpi"] = dpi
        fig.savefig(figures_dir / f"{stem}.{extension}", **kwargs)
    plt.close(fig)


def mean_ci_figure(summary: pd.DataFrame, metric: str, figures_dir: Path, stem: str, dpi: int) -> None:
    d = summary[summary["metric"] == metric]
    fig, ax = plt.subplots(figsize=(10.6, 6.0))
    x = np.arange(len(POLICIES), dtype=float)
    offsets = np.array([-0.22, 0.0, 0.22])
    markers = ["o", "s", "^"]
    for offset, regime, marker in zip(offsets, REGIMES, markers):
        g = d[d["information_regime"] == regime].set_index("policy")
        mean = np.array([g.at[p, "mean"] for p in POLICIES])
        low = np.array([g.at[p, "mean_ci95_low"] for p in POLICIES])
        high = np.array([g.at[p, "mean_ci95_high"] for p in POLICIES])
        ax.errorbar(
            x + offset, mean, yerr=np.vstack([mean - low, high - mean]),
            marker=marker, markersize=7.5, linewidth=1.7, capsize=4.0, linestyle="none",
            label=REGIME_LABEL[regime],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([POLICY_LABEL[p] for p in POLICIES])
    ax.set_xlabel("Policy")
    ax.set_ylabel(OUTCOME_SPECS[metric]["ylabel"])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="best")
    fig.tight_layout()
    save_figure(fig, figures_dir, stem, dpi)


def information_change_figure(main: pd.DataFrame, bootstrap_reps: int, figures_dir: Path, dpi: int) -> None:
    rows = []
    for policy in POLICIES:
        p = main[main["policy"] == policy]
        perfect = p[p["information_regime"] == "perfect"].sort_values("replication")["total_service_loss"].to_numpy(float)
        for regime in ["partial", "prior_only"]:
            other = p[p["information_regime"] == regime].sort_values("replication")["total_service_loss"].to_numpy(float)
            diff = other - perfect
            lo, hi = bootstrap_mean_ci(diff, bootstrap_reps, f"information-change-{policy}-{regime}")
            rows.append({"policy": policy, "regime": regime, "mean": diff.mean(), "low": lo, "high": hi})
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10.6, 6.0))
    x = np.arange(len(POLICIES), dtype=float)
    for offset, regime, marker in [(-0.12, "partial", "s"), (0.12, "prior_only", "^")]:
        g = d[d["regime"] == regime].set_index("policy")
        mean = np.array([g.at[p, "mean"] for p in POLICIES])
        low = np.array([g.at[p, "low"] for p in POLICIES])
        high = np.array([g.at[p, "high"] for p in POLICIES])
        ax.errorbar(x + offset, mean, yerr=np.vstack([mean - low, high - mean]), marker=marker,
                    markersize=7.5, linewidth=1.7, capsize=4, linestyle="none", label=REGIME_LABEL[regime])
    ax.axhline(0.0, linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([POLICY_LABEL[p] for p in POLICIES])
    ax.set_xlabel("Policy")
    ax.set_ylabel("Paired change in service loss relative to Perfect")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    save_figure(fig, figures_dir, "figure_7_information_change", dpi)


def win_rate_figure(win_summary: pd.DataFrame, figures_dir: Path, dpi: int) -> None:
    matrix = np.zeros((len(POLICIES), len(REGIMES)), dtype=float)
    for i, policy in enumerate(POLICIES):
        for j, regime in enumerate(REGIMES):
            row = win_summary[(win_summary["policy"] == policy) & (win_summary["information_regime"] == regime)]
            matrix[i, j] = float(row.iloc[0]["win_rate"])
    fig, ax = plt.subplots(figsize=(8.7, 6.0))
    image = ax.imshow(matrix, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(REGIMES)))
    ax.set_xticklabels([REGIME_LABEL[r] for r in REGIMES])
    ax.set_yticks(np.arange(len(POLICIES)))
    ax.set_yticklabels([POLICY_LABEL[p].replace("\n", " ") for p in POLICIES])
    ax.set_xlabel("Information regime")
    ax.set_ylabel("Policy")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=12,
                    color="white" if matrix[i, j] > 0.55 else "black")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Lexicographic win rate")
    fig.tight_layout()
    save_figure(fig, figures_dir, "figure_8_lexicographic_win_rates", dpi)


def runtime_figure(summary: pd.DataFrame, figures_dir: Path, dpi: int) -> None:
    d = summary[summary["metric"] == "runtime_seconds"]
    fig, ax = plt.subplots(figsize=(10.6, 6.0))
    x = np.arange(len(POLICIES), dtype=float)
    offsets = np.array([-0.22, 0.0, 0.22])
    markers = ["o", "s", "^"]
    for offset, regime, marker in zip(offsets, REGIMES, markers):
        g = d[d["information_regime"] == regime].set_index("policy")
        median = np.array([g.at[p, "median"] for p in POLICIES])
        q1 = np.array([g.at[p, "q1"] for p in POLICIES])
        q3 = np.array([g.at[p, "q3"] for p in POLICIES])
        ax.errorbar(x + offset, median, yerr=np.vstack([median - q1, q3 - median]), marker=marker,
                    markersize=7.5, linewidth=1.7, capsize=4, linestyle="none", label=REGIME_LABEL[regime])
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.set_xticks(x)
    ax.set_xticklabels([POLICY_LABEL[p] for p in POLICIES])
    ax.set_xlabel("Policy")
    ax.set_ylabel("Runtime (s), median and IQR (log scale)")
    ax.grid(axis="y", alpha=0.25, which="both")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    save_figure(fig, figures_dir, "figure_10_runtime", dpi)


def tradeoff_figure(main: pd.DataFrame, figures_dir: Path, dpi: int) -> None:
    d = main.groupby(["information_regime", "policy"], as_index=False).agg(
        service=("total_service_loss", "mean"),
        broken=("final_broken_backlog", "mean"),
        effort=("active_operational_minutes", "mean"),
    )
    effort_min, effort_max = d["effort"].min(), d["effort"].max()
    d["marker_area"] = 140 + 520 * (d["effort"] - effort_min) / max(1e-12, effort_max - effort_min)
    markers = {p: marker for p, marker in zip(POLICIES, ["o", "s", "^", "D", "P"])}
    policy_colors = {p: plt.get_cmap("tab10")(i) for i, p in enumerate(POLICIES)}
    annotation_offsets = {
        ("partial", "s2_rolling_mip"): (-25, -17),
        ("partial", "s3_role_specialised"): (8, 10),
        ("prior_only", "s3_role_specialised"): (8, 8),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.3), sharex=False, sharey=True)
    for ax, regime in zip(axes, REGIMES):
        g = d[d["information_regime"] == regime]
        for _, row in g.iterrows():
            policy = row["policy"]
            ax.scatter(row["service"], row["broken"], s=row["marker_area"], marker=markers[policy],
                       color=policy_colors[policy], alpha=0.78)
            offset = annotation_offsets.get((regime, policy), (5, 5))
            ax.annotate(POLICY_SHORT[policy], (row["service"], row["broken"]), xytext=offset,
                        textcoords="offset points", fontsize=11)
        ax.set_title(REGIME_LABEL[regime])
        ax.set_xlabel("Mean total service loss")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean terminal broken-bike backlog")

    policy_handles = [Line2D([0], [0], marker=markers[p], linestyle="", markersize=8,
                             markerfacecolor=policy_colors[p], markeredgecolor=policy_colors[p],
                             label=POLICY_LABEL[p].replace("\n", " ")) for p in POLICIES]
    effort_examples = [380, 410, 440]
    effort_handles = []
    for value in effort_examples:
        area = 140 + 520 * (value - effort_min) / max(1e-12, effort_max - effort_min)
        area = float(np.clip(area, 90, 760))
        effort_handles.append(plt.scatter([], [], s=area, alpha=0.45, label=f"{value} truck-min"))
    fig.legend(handles=policy_handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.legend(handles=effort_handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.035),
               title="Marker area: mean active effort")
    fig.tight_layout(rect=[0, 0.08, 1, 0.91])
    save_figure(fig, figures_dir, "figure_11_service_backlog_effort_tradeoff", dpi)


def ablation_figure(summary: pd.DataFrame, metric: str, figures_dir: Path, stem: str, dpi: int) -> None:
    d = summary[summary["metric"] == metric]
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    x = np.arange(len(REGIMES), dtype=float)
    for offset, policy, marker in [(-0.10, ABLATION_POLICIES[0], "o"), (0.10, ABLATION_POLICIES[1], "s")]:
        g = d[d["policy"] == policy].set_index("information_regime")
        mean = np.array([g.at[r, "mean"] for r in REGIMES])
        low = np.array([g.at[r, "mean_ci95_low"] for r in REGIMES])
        high = np.array([g.at[r, "mean_ci95_high"] for r in REGIMES])
        ax.errorbar(x + offset, mean, yerr=np.vstack([mean - low, high - mean]), marker=marker,
                    markersize=8, linewidth=1.8, capsize=4,
                    label=POLICY_LABEL[policy].replace("\n", " "))
    ax.set_xticks(x)
    ax.set_xticklabels([REGIME_LABEL[r] for r in REGIMES])
    ax.set_xlabel("Information regime")
    ax.set_ylabel(OUTCOME_SPECS[metric]["ylabel"])
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    save_figure(fig, figures_dir, stem, dpi)


def cost_sensitivity_figure(ranges: pd.DataFrame, figures_dir: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 6.1))
    x = np.arange(len(POLICIES), dtype=float)
    offsets = np.array([-0.22, 0.0, 0.22])
    markers = ["o", "s", "^"]
    for offset, regime, marker in zip(offsets, REGIMES, markers):
        g = ranges[ranges["information_regime"] == regime].set_index("policy")
        center = np.array([g.at[p, "median_scenario_mean"] for p in POLICIES])
        low = np.array([g.at[p, "minimum_scenario_mean"] for p in POLICIES])
        high = np.array([g.at[p, "maximum_scenario_mean"] for p in POLICIES])
        ax.errorbar(x + offset, center, yerr=np.vstack([center - low, high - center]), marker=marker,
                    linestyle="none", markersize=7.5, linewidth=1.7, capsize=4,
                    label=REGIME_LABEL[regime])
    ax.set_xticks(x)
    ax.set_xticklabels([POLICY_LABEL[p] for p in POLICIES])
    ax.set_xlabel("Policy")
    ax.set_ylabel("Ex-post activity-based cost index")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    save_figure(fig, figures_dir, "figure_14_ex_post_cost_sensitivity", dpi)


# ---------------------------------------------------------------------------
# Manuscript-ready tables and report
# ---------------------------------------------------------------------------
def make_main_results_table(main: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for regime in REGIMES:
        for policy in POLICIES:
            g = main[(main["information_regime"] == regime) & (main["policy"] == policy)]
            rows.append({
                "information_regime": REGIME_LABEL[regime],
                "policy": POLICY_LABEL[policy].replace("\n", " "),
                "service_loss_mean": g["total_service_loss"].mean(),
                "service_loss_sd": g["total_service_loss"].std(ddof=1),
                "broken_backlog_mean": g["final_broken_backlog"].mean(),
                "broken_backlog_sd": g["final_broken_backlog"].std(ddof=1),
                "active_effort_mean_truck_min": g["active_operational_minutes"].mean(),
                "active_effort_sd": g["active_operational_minutes"].std(ddof=1),
                "runtime_median_s": g["runtime_seconds"].median(),
                "runtime_q1_s": g["runtime_seconds"].quantile(0.25),
                "runtime_q3_s": g["runtime_seconds"].quantile(0.75),
            })
    return pd.DataFrame(rows)


def make_ablation_table(ablation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for regime in REGIMES:
        for policy in ABLATION_POLICIES:
            g = ablation[(ablation["information_regime"] == regime) & (ablation["policy"] == policy)]
            rows.append({
                "information_regime": REGIME_LABEL[regime],
                "variant": POLICY_LABEL[policy].replace("\n", " "),
                "service_loss_mean": g["total_service_loss"].mean(),
                "service_loss_sd": g["total_service_loss"].std(ddof=1),
                "broken_backlog_mean": g["final_broken_backlog"].mean(),
                "broken_backlog_sd": g["final_broken_backlog"].std(ddof=1),
                "active_effort_mean_truck_min": g["active_operational_minutes"].mean(),
                "active_effort_sd": g["active_operational_minutes"].std(ddof=1),
                "runtime_median_s": g["runtime_seconds"].median(),
            })
    return pd.DataFrame(rows)


def write_latex_anova_table(anova: pd.DataFrame, path: Path) -> None:
    effect_labels = {
        "policy": "Policy",
        "information": "Information",
        "policy_x_information": r"Policy $\times$ Information",
    }
    outcome_labels = {
        "total_service_loss": "Service loss",
        "final_broken_backlog": "Broken backlog",
        "active_operational_minutes": "Active effort",
        "runtime_seconds": r"Runtime ($\log(1+x)$)",
    }
    row_end = r"\\"
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        "Outcome & Effect & $df_{GG}$ & $F$ & $p_{GG}$ & Partial $\\eta^2$ & $\\epsilon_{GG}$ " + row_end,
        r"\midrule",
    ]
    for outcome in OUTCOME_SPECS:
        subset = anova[anova["outcome"] == outcome]
        for _, row in subset.iterrows():
            dfs = f"{row['df_effect_GG']:.2f}, {row['df_error_GG']:.2f}"
            lines.append(
                f"{outcome_labels[outcome]} & {effect_labels[row['effect']]} & {dfs} & "
                f"{row['F']:.3f} & {fmt_p(row['p_GG'])} & {row['partial_eta_squared']:.3f} & {row['gg_epsilon']:.3f} " + row_end
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report(
    out: Path,
    integrity: dict,
    anova: pd.DataFrame,
    sphericity: pd.DataFrame,
    pairwise: pd.DataFrame,
    ablation: pd.DataFrame,
    main_table: pd.DataFrame,
) -> None:
    lines = [
        "# Statistical robustness report",
        "",
        "This analysis uses the completed 300-run main experiment and 120-run confirmatory ablation. No policy or simulation run was repeated.",
        "",
        "## Data integrity",
        "",
        f"- Main design complete: {integrity['main_rows']} rows, no missing or duplicate cells.",
        f"- Ablation design complete: {integrity['ablation_rows']} rows, no missing or duplicate cells.",
        "- All physical checks passed and information/execution seeds remain paired within replication.",
        "",
        "## Greenhouse--Geisser-corrected repeated-measures tests",
        "",
    ]
    for outcome, spec in OUTCOME_SPECS.items():
        lines.append(f"### {spec['label']}")
        for _, row in anova[anova["outcome"] == outcome].iterrows():
            effect = row["effect"].replace("_x_", " × ").replace("_", " ").title()
            lines.append(
                f"- {effect}: F({row['df_effect_GG']:.2f}, {row['df_error_GG']:.2f}) = {row['F']:.3f}, "
                f"p {fmt_p(row['p_GG'])}, partial eta-squared = {row['partial_eta_squared']:.3f}, "
                f"GG epsilon = {row['gg_epsilon']:.3f}."
            )
        lines.append("")

    lines.extend(["## Sphericity diagnostics", ""])
    for outcome in OUTCOME_SPECS:
        for _, row in sphericity[sphericity["outcome"] == outcome].iterrows():
            lines.append(
                f"- {OUTCOME_SPECS[outcome]['label']}, {row['effect']}: W = {row['mauchly_W']:.4f}, "
                f"chi-square({int(row['mauchly_df'])}) = {row['mauchly_chi_square']:.3f}, "
                f"p {fmt_p(row['mauchly_p'])}; GG correction is reported regardless of the test result."
            )
    lines.extend(["", "## Key paired conclusions", ""])

    selected = [
        ("total_service_loss", "perfect", "baseline_mip", "s1_exploration_two_stage"),
        ("total_service_loss", "perfect", "baseline_mip", "s2_rolling_mip"),
        ("total_service_loss", "perfect", "baseline_mip", "s3_role_specialised"),
        ("total_service_loss", "partial", "baseline_mip", "s2_rolling_mip"),
        ("total_service_loss", "partial", "baseline_mip", "s3_role_specialised"),
        ("total_service_loss", "partial", "s2_rolling_mip", "s3_role_specialised"),
        ("total_service_loss", "prior_only", "baseline_mip", "s3_role_specialised"),
        ("total_service_loss", "prior_only", "s2_rolling_mip", "s3_role_specialised"),
    ]
    for outcome, regime, a, b in selected:
        row = pairwise[
            (pairwise["outcome"] == outcome) & (pairwise["information_regime"] == regime)
            & (pairwise["policy_a"] == a) & (pairwise["policy_b"] == b)
        ]
        if row.empty:
            # Combinations may store reversed policy order.
            row = pairwise[
                (pairwise["outcome"] == outcome) & (pairwise["information_regime"] == regime)
                & (pairwise["policy_a"] == b) & (pairwise["policy_b"] == a)
            ]
            if row.empty:
                continue
            r = row.iloc[0]
            diff = -r["raw_mean_difference_a_minus_b"]
            ci_low, ci_high = -r["analysis_ci95_high"], -r["analysis_ci95_low"]
            effect = -r["rank_biserial_A_advantage"]
        else:
            r = row.iloc[0]
            diff = r["raw_mean_difference_a_minus_b"]
            ci_low, ci_high = r["analysis_ci95_low"], r["analysis_ci95_high"]
            effect = r["rank_biserial_A_advantage"]
        lines.append(
            f"- {REGIME_LABEL[regime]}, {POLICY_SHORT[a]} minus {POLICY_SHORT[b]}: raw mean difference = {diff:.2f}; "
            f"analysis-scale 95% CI [{ci_low:.2f}, {ci_high:.2f}], q {fmt_p(r['fdr_q'])}, rank-biserial = {effect:.3f}."
        )

    lines.extend(["", "## Simheuristic ablation", ""])
    for regime in REGIMES + ["pooled"]:
        for outcome in ["total_service_loss", "final_broken_backlog"]:
            row = ablation[(ablation["information_regime"] == regime) & (ablation["outcome"] == outcome)].iloc[0]
            lines.append(
                f"- {REGIME_LABEL.get(regime, 'Pooled')} {OUTCOME_SPECS[outcome]['label'].lower()}: "
                f"risk-aware minus base = {row['raw_mean_difference_risk_minus_base']:.2f}, "
                f"95% CI [{row['analysis_ci95_low']:.2f}, {row['analysis_ci95_high']:.2f}], "
                f"q {fmt_p(row['fdr_q'])}."
            )

    lines.extend([
        "",
        "## Figure conventions",
        "",
        "- Figures 5, 6, 7, 9, 12, and 13 display means with nonparametric bootstrap 95% confidence intervals.",
        "- Figure 10 displays medians with Q1--Q3 interquartile ranges on a logarithmic vertical scale.",
        "- Figure 11 uses separate information-regime panels; marker area represents mean active operational effort.",
        "- Figure 14 uses the median of the 81 scenario-level mean cost-index values as the marker and the minimum--maximum range as the vertical interval.",
        "",
        "## Manuscript note",
        "",
        "The common terminal service metric is a terminal service-readiness measure. It does not simulate within-shift customer arrivals or directly measure realized unmet trips.",
    ])
    (out / "statistical_robustness_report.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    args = parse_args()
    main_path = args.main.resolve()
    ablation_path = args.ablation.resolve()
    out = args.output.resolve()
    tables = out / "tables"
    figures = out / "figures"
    latex = out / "latex_fragments"
    for directory in [out, tables, figures, latex]:
        directory.mkdir(parents=True, exist_ok=True)

    main_df = pd.read_csv(main_path)
    ablation_df = pd.read_csv(ablation_path)
    main_df["replication"] = main_df["replication"].astype(int)
    ablation_df["replication"] = ablation_df["replication"].astype(int)

    integrity = validate_data(main_df, ablation_df)
    (out / "data_integrity_report.json").write_text(json.dumps(integrity, indent=2), encoding="utf-8")

    # Preserve exact input copies inside the output archive.
    shutil.copy2(main_path, out / "main_results_input.csv")
    shutil.copy2(ablation_path, out / "ablation_results_input.csv")

    metrics = list(OUTCOME_SPECS)
    main_desc = descriptive(main_df, POLICIES, metrics, args.bootstrap)
    ablation_desc = descriptive(ablation_df, ABLATION_POLICIES, metrics, args.bootstrap)
    main_desc.to_csv(tables / "descriptive_summary_main.csv", index=False)
    ablation_desc.to_csv(tables / "descriptive_summary_ablation.csv", index=False)

    anova_parts, sphericity_parts = [], []
    for metric, spec in OUTCOME_SPECS.items():
        a, s = rm_factorial_anova(main_df, metric, spec["transform"])
        anova_parts.append(a)
        sphericity_parts.append(s)
    anova = pd.concat(anova_parts, ignore_index=True)
    sphericity = pd.concat(sphericity_parts, ignore_index=True)
    anova.to_csv(tables / "rm_anova_GG_corrected.csv", index=False)
    sphericity.to_csv(tables / "sphericity_diagnostics.csv", index=False)

    pairwise = paired_policy_tests(main_df, args.bootstrap, args.signflip)
    info_tests = within_policy_information_tests(main_df, args.bootstrap, args.signflip)
    pairwise.to_csv(tables / "paired_policy_comparisons.csv", index=False)
    info_tests.to_csv(tables / "within_policy_information_comparisons.csv", index=False)

    rank_detail, rank_summary = lexicographic_results(main_df)
    rank_detail.to_csv(tables / "lexicographic_ranks.csv", index=False)
    rank_summary.to_csv(tables / "lexicographic_win_rates.csv", index=False)

    ablation_test_table = ablation_tests(ablation_df, args.bootstrap, args.signflip)
    ablation_test_table.to_csv(tables / "ablation_paired_tests.csv", index=False)

    scenarios, scenario_means, cost_ranges = cost_sensitivity(main_df)
    scenarios.to_csv(tables / "cost_scenarios_81.csv", index=False)
    scenario_means.to_csv(tables / "cost_scenario_means.csv", index=False)
    cost_ranges.to_csv(tables / "cost_sensitivity_ranges.csv", index=False)

    main_table = make_main_results_table(main_df)
    ablation_table = make_ablation_table(ablation_df)
    main_table.to_csv(tables / "publication_main_results_table.csv", index=False)
    ablation_table.to_csv(tables / "publication_ablation_table.csv", index=False)
    write_latex_anova_table(anova, latex / "table_GG_corrected_anova.tex")

    configure_matplotlib()
    mean_ci_figure(main_desc, "total_service_loss", figures, "figure_5_service_loss", args.dpi)
    mean_ci_figure(main_desc, "final_broken_backlog", figures, "figure_6_broken_backlog", args.dpi)
    information_change_figure(main_df, args.bootstrap, figures, args.dpi)
    win_rate_figure(rank_summary, figures, args.dpi)
    mean_ci_figure(main_desc, "active_operational_minutes", figures, "figure_9_active_effort", args.dpi)
    runtime_figure(main_desc, figures, args.dpi)
    tradeoff_figure(main_df, figures, args.dpi)
    ablation_figure(ablation_desc, "total_service_loss", figures, "figure_12_ablation_service_loss", args.dpi)
    ablation_figure(ablation_desc, "final_broken_backlog", figures, "figure_13_ablation_broken_backlog", args.dpi)
    cost_sensitivity_figure(cost_ranges, figures, args.dpi)

    captions = {
        "figure_5_service_loss": "Mean terminal service loss by policy and information regime. Vertical intervals are nonparametric bootstrap 95% confidence intervals across 20 paired replications; lower values indicate greater terminal service readiness.",
        "figure_6_broken_backlog": "Mean terminal broken-bike backlog by policy and information regime. Vertical intervals are nonparametric bootstrap 95% confidence intervals across 20 paired replications; lower values are better.",
        "figure_7_information_change": "Within-policy paired change in terminal service loss under Partial and Prior-only information relative to Perfect information. Vertical intervals are nonparametric bootstrap 95% confidence intervals; positive values indicate deterioration relative to Perfect information.",
        "figure_8_lexicographic_win_rates": "Lexicographic win rates over 20 paired replications. Policies are ranked by terminal service loss, terminal broken-bike backlog, and active operational effort, in that order.",
        "figure_9_active_effort": "Mean active operational effort by policy and information regime. Vertical intervals are nonparametric bootstrap 95% confidence intervals. Effort is summed across the two trucks and excludes idle waiting and computational runtime.",
        "figure_10_runtime": "Wall-clock decision runtime by policy and information regime. Markers are medians and vertical intervals span Q1--Q3; the vertical axis is logarithmic.",
        "figure_11_service_backlog_effort_tradeoff": "Joint terminal service-loss and broken-backlog performance. Separate panels show the three information regimes, and marker area represents mean active operational effort in truck-minutes.",
        "figure_12_ablation_service_loss": "Paired service-loss ablation of the Risk-aware Simheuristic against the same deterministic base heuristic. Vertical intervals are nonparametric bootstrap 95% confidence intervals across 20 paired replications.",
        "figure_13_ablation_broken_backlog": "Paired broken-backlog ablation of the Risk-aware Simheuristic against the same deterministic base heuristic. Vertical intervals are nonparametric bootstrap 95% confidence intervals across 20 paired replications.",
        "figure_14_ex_post_cost_sensitivity": "Ex-post activity-based cost-index sensitivity over 81 coefficient scenarios. Markers show the median scenario-level mean cost index, and vertical intervals show the minimum--maximum range. Routes and actions remain fixed before the coefficients are varied.",
    }
    (out / "figure_captions.json").write_text(json.dumps(captions, indent=2), encoding="utf-8")
    (out / "figure_captions.md").write_text("\n\n".join(f"**{k}.** {v}" for k, v in captions.items()), encoding="utf-8")

    write_report(out, integrity, anova, sphericity, pairwise, ablation_test_table, main_table)

    run_manifest = {
        "script": Path(__file__).name,
        "main_input": str(main_path),
        "ablation_input": str(ablation_path),
        "output": str(out),
        "bootstrap_repetitions": args.bootstrap,
        "requested_signflip_repetitions": args.signflip,
        "note_on_signflip": "Deterministic Monte Carlo sign-flip tests are used with the requested repetition count.",
        "png_dpi": args.dpi,
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }
    (out / "analysis_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")

    zip_path = out.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=str(Path(out.name) / path.relative_to(out)))

    print(json.dumps({
        "status": "completed",
        "output_directory": str(out),
        "zip_archive": str(zip_path),
        "main_rows": int(len(main_df)),
        "ablation_rows": int(len(ablation_df)),
        "figures": 10,
        "formats": ["SVG", "PDF", f"PNG {args.dpi} dpi"],
        "simulation_rerun": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
