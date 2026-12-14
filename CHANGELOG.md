# Changelog

## 2.4.0

- New public function `cluster_robust_loss_delta(loss_a, loss_b, clusters)`: CR1 and CR2 (Bell–McCaffrey)
  inference for the paired difference of seed-mean per-case losses, for any metric that is a mean of per-case
  losses (squared error, log-loss, absolute error).
- `cluster_robust_brier_delta` is now a wrapper of `cluster_robust_loss_delta` with the squared loss; its output is
  unchanged (checked to 1e-12).
- New `benchres.report.summary(result)`: readable lines per pair from `report()` (AUC difference with its CR2
  interval, the verdict before and, in a declared family, after Holm, the MDE and, when it can be estimated, the CR2
  interval with the seed variance added).
- New `coverage_table(rows, level=0.95, cluster="cluster", strata="strata")`: readable table of `calibrate_design()`,
  one row per scenario with the CR2 and DeLong coverage at each true difference.
- `docs/protocol.md`: items 3 and 4 follow Table 1 of the paper (coarser clusters when simulated coverage is low,
  with the multiplicity rule stated in advance; more seeds do not reduce the test-sampling error the two models share).
  Item 3 now describes the default scenarios of `calibrate_design` and how to choose others, and treats the verdicts
  as exploratory first, since coarser clusters are not a validated remedy; item 7 speaks
  of synthetic signals of known strength; a new section lists the checks that never resolve a difference (the DeLong
  floor among them) and item 9 asks for margins relative to the skill above chance or to the remaining error.

## 2.3.0

- First release as a standalone package (published on TestPyPI only).
