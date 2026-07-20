# Statistical robustness report

This analysis uses the completed 300-run main experiment and 120-run confirmatory ablation. No policy or simulation run was repeated.

## Data integrity

- Main design complete: 300 rows, no missing or duplicate cells.
- Ablation design complete: 120 rows, no missing or duplicate cells.
- All physical checks passed and information/execution seeds remain paired within replication.

## Greenhouse--Geisser-corrected repeated-measures tests

### Total service loss
- Policy: F(1.84, 34.91) = 79.445, p <.001, partial eta-squared = 0.807, GG epsilon = 0.459.
- Information: F(1.20, 22.78) = 96.378, p <.001, partial eta-squared = 0.835, GG epsilon = 0.599.
- Policy × Information: F(4.67, 88.68) = 42.645, p <.001, partial eta-squared = 0.692, GG epsilon = 0.583.

### Terminal broken-bike backlog
- Policy: F(2.50, 47.55) = 106.303, p <.001, partial eta-squared = 0.848, GG epsilon = 0.626.
- Information: F(1.82, 34.62) = 81.023, p <.001, partial eta-squared = 0.810, GG epsilon = 0.911.
- Policy × Information: F(3.08, 58.46) = 18.698, p <.001, partial eta-squared = 0.496, GG epsilon = 0.385.

### Active operational effort
- Policy: F(1.82, 34.66) = 24.830, p <.001, partial eta-squared = 0.567, GG epsilon = 0.456.
- Information: F(1.82, 34.54) = 1.661, p .206, partial eta-squared = 0.080, GG epsilon = 0.909.
- Policy × Information: F(4.42, 84.00) = 9.163, p <.001, partial eta-squared = 0.325, GG epsilon = 0.553.

### Runtime
- Policy: F(2.38, 45.19) = 35.978, p <.001, partial eta-squared = 0.654, GG epsilon = 0.595.
- Information: F(1.82, 34.61) = 9.253, p <.001, partial eta-squared = 0.327, GG epsilon = 0.911.
- Policy × Information: F(3.02, 57.30) = 4.219, p .009, partial eta-squared = 0.182, GG epsilon = 0.377.

## Sphericity diagnostics

- Total service loss, policy: W = 0.0528, chi-square(9) = 51.237, p <.001; GG correction is reported regardless of the test result.
- Total service loss, information: W = 0.3316, chi-square(2) = 19.870, p <.001; GG correction is reported regardless of the test result.
- Total service loss, policy_x_information: W = 0.0026, chi-square(35) = 95.998, p <.001; GG correction is reported regardless of the test result.
- Terminal broken-bike backlog, policy: W = 0.2725, chi-square(9) = 22.647, p .007; GG correction is reported regardless of the test result.
- Terminal broken-bike backlog, information: W = 0.9024, chi-square(2) = 1.849, p .397; GG correction is reported regardless of the test result.
- Terminal broken-bike backlog, policy_x_information: W = 0.0013, chi-square(35) = 107.709, p <.001; GG correction is reported regardless of the test result.
- Active operational effort, policy: W = 0.1108, chi-square(9) = 38.323, p <.001; GG correction is reported regardless of the test result.
- Active operational effort, information: W = 0.8998, chi-square(2) = 1.901, p .387; GG correction is reported regardless of the test result.
- Active operational effort, policy_x_information: W = 0.0202, chi-square(35) = 62.921, p .003; GG correction is reported regardless of the test result.
- Runtime, policy: W = 0.2208, chi-square(9) = 26.311, p .002; GG correction is reported regardless of the test result.
- Runtime, information: W = 0.9019, chi-square(2) = 1.858, p .395; GG correction is reported regardless of the test result.
- Runtime, policy_x_information: W = 0.0001, chi-square(35) = 144.451, p <.001; GG correction is reported regardless of the test result.

## Key paired conclusions

- Perfect, Baseline minus S1: raw mean difference = -0.10; analysis-scale 95% CI [-0.25, 0.00], q .553, rank-biserial = 1.000.
- Perfect, Baseline minus S2: raw mean difference = -4.80; analysis-scale 95% CI [-9.05, -1.55], q <.001, rank-biserial = 1.000.
- Perfect, Baseline minus S3: raw mean difference = -5.50; analysis-scale 95% CI [-7.40, -4.15], q <.001, rank-biserial = 1.000.
- Partial, Baseline minus S2: raw mean difference = 13.40; analysis-scale 95% CI [7.55, 19.30], q <.001, rank-biserial = -0.852.
- Partial, Baseline minus S3: raw mean difference = 13.50; analysis-scale 95% CI [8.95, 18.25], q <.001, rank-biserial = -0.919.
- Partial, S2 minus S3: raw mean difference = 0.10; analysis-scale 95% CI [-2.90, 3.50], q .978, rank-biserial = 0.078.
- Prior-only, Baseline minus S3: raw mean difference = 23.35; analysis-scale 95% CI [22.35, 24.30], q <.001, rank-biserial = -1.000.
- Prior-only, S2 minus S3: raw mean difference = 4.30; analysis-scale 95% CI [1.65, 7.50], q .004, rank-biserial = -0.810.

## Simheuristic ablation

- Perfect total service loss: risk-aware minus base = -0.85, 95% CI [-1.50, -0.25], q .041.
- Perfect terminal broken-bike backlog: risk-aware minus base = -9.05, 95% CI [-10.10, -8.00], q <.001.
- Partial total service loss: risk-aware minus base = -5.60, 95% CI [-7.85, -3.40], q <.001.
- Partial terminal broken-bike backlog: risk-aware minus base = -10.15, 95% CI [-11.95, -8.35], q <.001.
- Prior-only total service loss: risk-aware minus base = 0.25, 95% CI [-0.65, 1.05], q .666.
- Prior-only terminal broken-bike backlog: risk-aware minus base = -8.65, 95% CI [-9.45, -7.90], q <.001.
- Pooled total service loss: risk-aware minus base = -2.07, 95% CI [-3.17, -1.07], q <.001.
- Pooled terminal broken-bike backlog: risk-aware minus base = -9.28, 95% CI [-10.05, -8.55], q <.001.

## Figure conventions

- Figures 5, 6, 7, 9, 12, and 13 display means with nonparametric bootstrap 95% confidence intervals.
- Figure 10 displays medians with Q1--Q3 interquartile ranges on a logarithmic vertical scale.
- Figure 11 uses separate information-regime panels; marker area represents mean active operational effort.
- Figure 14 uses the median of the 81 scenario-level mean cost-index values as the marker and the minimum--maximum range as the vertical interval.

## Manuscript note

The common terminal service metric is a terminal service-readiness measure. It does not simulate within-shift customer arrivals or directly measure realized unmet trips.