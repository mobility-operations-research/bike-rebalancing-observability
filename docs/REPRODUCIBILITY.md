# Reproducibility workflow

## Level 1: inspect the archived results

The repository includes:

- `data/processed/main_results.csv`: 300 main Policy × Information runs;
- `data/processed/ablation_results.csv`: 120 deterministic-base and Risk-aware Simheuristic runs;
- statistical tables and publication figures under `outputs/`.

No optimization is required to inspect these files.

## Level 2: regenerate statistical outputs

Run:

```bash
bike-rebalancing-analyze   --main data/processed/main_results.csv   --ablation data/processed/ablation_results.csv   --output reproduced/statistical_analysis   --bootstrap 30000   --signflip 50000   --dpi 600
```

The command performs data-integrity checks, Mauchly diagnostics, Greenhouse--Geisser corrections, deterministic sign-flip tests, paired bootstrap confidence intervals, Benjamini--Hochberg false-discovery-rate adjustment, rank-biserial effect sizes, and the 81-scenario ex-post cost-index sensitivity analysis. Hash-derived random seeds make the resampling procedures reproducible for fixed inputs and repetition counts.

## Level 3: validate the implementation

Run `bike-rebalancing-validate`. This reduced-size validation case does not reproduce the paper experiment. It checks:

- event-keyed common random numbers;
- absence of current-state leakage under Prior-only information;
- integer conservation and physical feasibility;
- reproducibility under fixed seeds;
- independence from ex-post accounting coefficients;
- joint station exclusivity and controlled revisits;
- role constraints in S3;
- Risk-aware Simheuristic common-scenario evaluation and fallback rules.

## Level 4: regenerate all experiment results

The main preset produces 300 runs:

```bash
bike-rebalancing-run --preset paper --output reproduced/main_experiment --continue-on-error
```

The confirmatory ablation preset produces 120 runs:

```bash
bike-rebalancing-run --preset ablation_confirmatory --output reproduced/ablation_experiment --continue-on-error
```

The runner creates per-run summaries, routes, event logs, policy diagnostics, instance files, and an aggregated `all_results.csv`. Use `--resume` to verify and skip completed runs after interruption.

## Expected processed-data dimensions

| Dataset | Expected rows | Design |
|---|---:|---|
| Main experiment | 300 | 20 replications × 5 policies × 3 regimes |
| Confirmatory ablation | 120 | 20 replications × 2 variants × 3 regimes |

## Computational interpretation

The MIP calls are subject to explicit time, node, and relative-gap limits. Additional computational time may improve an incumbent or tighten a bound. Reproduction should preserve the documented budgets when comparing against the archived results.
