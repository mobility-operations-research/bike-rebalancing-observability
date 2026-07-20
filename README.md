# Bike rebalancing and maintenance under imperfect failure observability

This repository contains the computational implementation and archived outputs for a fixed-case study of integrated bike rebalancing, on-site repair, broken-bike collection, and truck routing under imperfect failure information.

The repository is prepared for anonymous peer review. Author and affiliation metadata are intentionally omitted and can be restored after review.

## Study design

- 18 docking stations and one central depot
- 2 homogeneous trucks
- 240-minute hard shift horizon
- 5 operational policies: Baseline MIP, S1, S2, S3, and Risk-aware Simheuristic
- 3 information regimes: Perfect, Partial, and Prior-only
- 20 paired replications per Policy × Information cell (300 main runs)
- 20 paired replications for the deterministic-base versus Risk-aware Simheuristic comparison (120 ablation runs)

All policies use the same integer physical execution model, event-keyed random numbers, service-first lexicographic evaluation, and hard return-to-depot feasibility.

## Repository structure

```text
src/bike_rebalancing/       Installable model, policy, experiment, analysis, and plotting package
data/processed/             Archived 300-run and 120-run result tables
outputs/figures/main/       Publication figures 5--14 in PDF, SVG, and PNG
outputs/figures/routes/     Representative route figures for replication 15
outputs/tables/             Statistical and descriptive result tables
outputs/reports/            Analysis reports, captions, integrity checks, and LaTeX output
docs/                       Reproducibility and repository guidance
```

### Main Python modules

| Module | Purpose |
|---|---|
| `system.py` | Physical system, instance generation, information regimes, event execution, and validation |
| `mip_model.py` | Broken-aware mixed-integer model and Baseline MIP policy |
| `policies.py` | S1, S2, S3, deterministic base heuristic, and Risk-aware Simheuristic |
| `experiment_config.py` | Reproducible experiment presets and computational budgets |
| `run_experiments.py` | Main and ablation experiment runner |
| `analyze_and_plot_results.py` | Statistical analysis, tables, and publication Figures 5--14 |
| `plot_route_figures.py` | Representative route Figures 2--4 |
| `validate_implementation.py` | Reduced-size structural and physical validation suite |

## Installation

Python 3.12 is recommended.

### Conda

```bash
conda env create -f environment.yml
conda activate bike-rebalancing-observability
pip install -e .
```

### Virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install -e .
```

The editable installation provides four commands:

```text
bike-rebalancing-run
bike-rebalancing-analyze
bike-rebalancing-routes
bike-rebalancing-validate
```

## Regenerate the statistical analysis without rerunning optimization

The archived main and ablation results are included. The following command regenerates the corrected repeated-measures tests, paired comparisons, result tables, and Figures 5--14:

```bash
bike-rebalancing-analyze   --main data/processed/main_results.csv   --ablation data/processed/ablation_results.csv   --output reproduced/statistical_analysis   --bootstrap 30000   --signflip 50000   --dpi 600
```

For a quick pipeline check, reduce `--bootstrap` and `--signflip` to 200.

## Validate the implementation

```bash
bike-rebalancing-validate
```

The validation suite checks physical conservation, capacity limits, hard shift feasibility, common-random-number behavior, fixed-seed reproducibility, rolling-policy coordination safeguards, and the Simheuristic safety gate.

## Run experiments

### One-replication smoke test

```bash
bike-rebalancing-run   --preset quick   --output reproduced/quick   --continue-on-error
```

### Full main experiment: 300 runs

```bash
bike-rebalancing-run   --preset paper   --output reproduced/main_experiment   --continue-on-error
```

Add `--resume` to continue an interrupted run after the stored experiment signature has been verified.

### Confirmatory Simheuristic ablation: 120 runs

```bash
bike-rebalancing-run   --preset ablation_confirmatory   --output reproduced/ablation_experiment   --continue-on-error
```

## Generate representative route figures

The archived route figures use replication 15. After generating the main experiment:

```bash
bike-rebalancing-routes   --results reproduced/main_experiment   --output reproduced/route_figures   --replication 15   --dpi 600
```

## Reproducibility notes

- Numerical libraries are restricted to one thread to reduce parallel variability.
- Information and repair draws are attached to physical events rather than to an algorithm's random-call count.
- The Prior-only belief is generated independently of the current hidden state.
- Activity-based accounting coefficients are applied only after execution and do not affect policy decisions.
- MIP policies use bounded time, node, and relative-gap settings; the outputs are bounded-time policy implementations rather than claims of proven global optimality.

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the complete workflow and expected run counts.

## License and citation

The code is released under the MIT License for anonymous review. Citation metadata currently identifies the authors as anonymous and should be updated after peer review.
