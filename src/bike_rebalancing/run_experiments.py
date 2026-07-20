#!/usr/bin/env python3
"""Run numerical experiments only; analysis and figures are separate."""

from __future__ import annotations

import os
for _name in [
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
]:
    os.environ[_name] = "1"
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import argparse
import hashlib
import json
import importlib.metadata
import platform
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .system import generate_original_case, save_instance, summary_row, write_policy_result
from .experiment_config import (
    ORIGINAL_CASE_SEED,
    PACKAGE_VERSION,
    ALL_POLICIES,
    POLICIES,
    PRESETS,
    REGIMES,
    baseline_budget,
    common_run_budget,
    paired_seeds,
    rolling_call_budget,
    rolling_config,
    s1_budget,
    s1_config,
    simheuristic_config,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=sorted(PRESETS), default="quick")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--worker-json", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--policies", nargs="+", choices=ALL_POLICIES, default=None)
    p.add_argument("--regimes", nargs="+", choices=REGIMES, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--max-runs", type=int, default=None)
    return p.parse_args()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _code_manifest(root: Path) -> Dict[str, str]:
    return {
        p.name: _sha256(p)
        for p in sorted(root.glob("*.py"))
        if p.is_file()
    }


def _signature(manifest: Dict[str, object]) -> str:
    keys = [
        "package_version", "preset", "case_seed", "policies", "regimes",
        "replications", "controller_seed", "code_sha256",
    ]
    payload = {k: manifest[k] for k in keys}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _prepare_output(output: Path, manifest: Dict[str, object], resume: bool) -> str:
    manifest_path = output / "experiment_manifest.json"
    sig = _signature(manifest)
    if not resume:
        has_summaries = (output / "runs").exists() and any((output / "runs").rglob("summary.json"))
        if manifest_path.exists() or has_summaries:
            raise RuntimeError(
                f"Output already contains results: {output}. Use a new folder or --resume."
            )
        return sig
    if not manifest_path.exists():
        if (output / "runs").exists() and any((output / "runs").rglob("summary.json")):
            raise RuntimeError("STALE RESULTS: summaries exist without a manifest.")
        return sig
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    if stored.get("experiment_signature_sha256") != sig:
        raise RuntimeError(
            "STALE RESULTS: package/configuration differs from the stored run. "
            "Use a new output folder."
        )
    return sig


def _run_one(policy: str, instance, regime: str, info_seed: int, exec_seed: int, controller_seed: int, preset: str):
    from .mip_model import run_policy as run_baseline
    from .policies import run_s1, run_s2, run_s3, run_simheuristic, run_simheuristic_base
    if policy == "baseline_mip":
        return run_baseline(instance, regime, info_seed, exec_seed, controller_seed, baseline_budget(preset))
    if policy == "s1_exploration_two_stage":
        return run_s1(instance, regime, info_seed, exec_seed, controller_seed, s1_budget(preset), s1_config())
    if policy == "s2_rolling_mip":
        return run_s2(
            instance, regime, info_seed, exec_seed, controller_seed,
            rolling_call_budget(preset), common_run_budget(preset), rolling_config(preset),
        )
    if policy == "s3_role_specialised":
        return run_s3(
            instance, regime, info_seed, exec_seed, controller_seed,
            rolling_call_budget(preset), common_run_budget(preset), rolling_config(preset),
        )
    if policy == "simheuristic_service_guarded":
        return run_simheuristic(
            instance, regime, info_seed, exec_seed, controller_seed,
            simheuristic_config(preset),
        )
    if policy == "simheuristic_base_heuristic":
        return run_simheuristic_base(
            instance, regime, info_seed, exec_seed, controller_seed,
            simheuristic_config(preset),
        )
    raise ValueError(policy)


def _worker_main(config_path: Path) -> int:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    instance = generate_original_case(int(cfg["case_seed"]))
    result = _run_one(
        str(cfg["policy"]), instance, str(cfg["regime"]),
        int(cfg["information_seed"]), int(cfg["execution_seed"]),
        int(cfg["controller_seed"]), str(cfg["preset"]),
    )
    write_policy_result(result, Path(cfg["run_dir"]))
    print(json.dumps({
        "ok": bool(result.summary.get("checks_passed")),
        "policy": result.policy,
        "runtime_seconds": result.runtime_seconds,
    }))
    return 0 if result.summary.get("checks_passed") else 2


def _run_isolated(worker_config: Dict[str, object], timeout_seconds: float) -> subprocess.CompletedProcess:
    config_path = Path(str(worker_config["run_dir"])) / "worker_config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(worker_config, indent=2), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "bike_rebalancing.run_experiments", "--worker-json", str(config_path)],
        cwd=str(Path.cwd()),
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=timeout_seconds,
        check=False,
    )


def main() -> int:
    print(f"PACKAGE_VERSION: {PACKAGE_VERSION}")
    print(f"EXECUTED_FROM: {Path(__file__).resolve()}")
    args = _parse_args()
    if args.worker_json is not None:
        return _worker_main(args.worker_json)
    if args.output is None:
        raise ValueError("--output is required")
    preset = PRESETS[args.preset]
    policies = list(args.policies or preset.policies)
    regimes = list(args.regimes or preset.regimes)
    root = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "runs").mkdir(exist_ok=True)
    (output / "instances").mkdir(exist_ok=True)

    manifest: Dict[str, object] = {
        "package_version": PACKAGE_VERSION,
        "preset": args.preset,
        "case_seed": ORIGINAL_CASE_SEED,
        "case": "fixed 18-station, 2-truck study case",
        "policies": policies,
        "regimes": regimes,
        "replications": list(preset.replications),
        "controller_seed": preset.controller_seed,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": importlib.metadata.version("scipy"),
        "code_sha256": _code_manifest(root),
    }
    sig = _prepare_output(output, manifest, args.resume)
    manifest["experiment_signature_sha256"] = sig
    (output / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    instance = generate_original_case(ORIGINAL_CASE_SEED)
    instance_dir = output / "instances" / instance.instance_id
    if not (instance_dir / "metadata.json").exists():
        save_instance(instance, instance_dir)

    rows: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []
    attempted = 0
    stop = False

    for replication in preset.replications:
        if stop:
            break
        info_seed, exec_seed = paired_seeds(replication)
        for regime in regimes:
            if stop:
                break
            # Perfect information is deterministic in its state estimate, but
            # the paired information seed is retained in the schema.
            for policy in policies:
                attempted += 1
                if args.max_runs is not None and attempted > args.max_runs:
                    stop = True
                    break
                run_id = f"rep{replication:02d}__{regime}__{policy}"
                run_dir = output / "runs" / f"rep_{replication:02d}" / regime / policy
                summary_path = run_dir / "summary.json"
                run_config = {
                    "experiment_signature_sha256": sig,
                    "run_id": run_id,
                    "replication": replication,
                    "policy": policy,
                    "regime": regime,
                    "information_seed": info_seed,
                    "execution_seed": exec_seed,
                    "controller_seed": preset.controller_seed,
                }
                if args.resume and summary_path.exists():
                    cfg_path = run_dir / "run_config.json"
                    if not cfg_path.exists() or json.loads(cfg_path.read_text(encoding="utf-8")) != run_config:
                        raise RuntimeError(f"STALE RUN: {run_dir}")
                    payload = json.loads(summary_path.read_text(encoding="utf-8"))
                    row = {k: v for k, v in payload.items() if k != "diagnostics"}
                    row.update({
                        "replication": replication,
                        "instance_seed": ORIGINAL_CASE_SEED,
                        "scale": "original",
                        "profile": "fixed_case",
                    })
                    rows.append(row)
                    print(f"[RESUME VERIFIED] {run_id}")
                    continue

                try:
                    worker_cfg = {
                        "case_seed": ORIGINAL_CASE_SEED,
                        "preset": args.preset,
                        "policy": policy,
                        "regime": regime,
                        "information_seed": info_seed,
                        "execution_seed": exec_seed,
                        "controller_seed": preset.controller_seed,
                        "run_dir": str(run_dir),
                    }
                    timeout_seconds = 180.0 if args.preset == "quick" else 420.0 if args.preset == "pilot" else 900.0
                    completed = _run_isolated(worker_cfg, timeout_seconds)
                    if completed.returncode != 0:
                        raise RuntimeError(f"Worker failed with code {completed.returncode}")
                    if not summary_path.exists():
                        raise RuntimeError("Worker completed without summary.json")
                    payload = json.loads(summary_path.read_text(encoding="utf-8"))
                    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
                    row = {k: v for k, v in payload.items() if k != "diagnostics"}
                    row.update({
                        "replication": replication,
                        "instance_seed": ORIGINAL_CASE_SEED,
                        "scale": "original",
                        "profile": "fixed_case",
                    })
                    rows.append(row)
                    print(
                        f"[PASS] {run_id} | "
                        f"service={row['total_service_loss']} "
                        f"broken={row['final_broken_backlog']} "
                        f"effort={float(row['active_operational_minutes']):.2f}min "
                        f"ref_cost={float(row['reference_operational_cost']):.3f} "
                        f"runtime={float(row['runtime_seconds']):.2f}s"
                    )
                    if not bool(row.get("checks_passed")):
                        raise RuntimeError("Physical validation failed")
                except Exception as exc:
                    failures.append({
                        "run_id": run_id,
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    })
                    print(f"[FAIL] {run_id}: {exc}")
                    if not args.continue_on_error:
                        stop = True
                        break

    df = pd.DataFrame(rows)
    if not df.empty:
        df.sort_values(["replication", "information_regime", "policy"]).to_csv(output / "all_results.csv", index=False)
    pd.DataFrame(failures).to_csv(output / "failures.csv", index=False)
    report = {
        "preset": args.preset,
        "case": "original_case_42",
        "completed_or_resumed_runs": int(len(rows)),
        "failed_runs": int(len(failures)),
        "all_checks_passed": bool(not df.empty and df.get("checks_passed", pd.Series(dtype=bool)).astype(bool).all()),
        "output": str(output),
    }
    (output / "run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["failed_runs"] == 0 and report["all_checks_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
