# Changelog

## 2.6.1

No number of 2.6.0 changes for complete data and models that differ.

- `Scenario` gains `tau_margin`, a cluster effect that widens the margin between the classes for one scorer and
  narrows it for the other, and `skew`, its skewness. `calibrate_design(..., skewed=True)` and
  `default_scenarios(skewed=True)` add a scenario with them. Until now every simulated effect was normal, so the check
  could not show the undercoverage of CR2 when a few clusters carry much of the difference. Off by default; choose
  the strength from a plausible cluster/iid ratio, because at the default one the loss of coverage is small.
- `docs/protocol.md`: item 3 says where the base rates and the dependence must come from, that 0.93 is a chosen
  tolerance, and what to do within two standard errors of it, as in the paper. The pre-analysis plan template it links
  to, `docs/pre_analysis_plan_template.md`, was missing.

Five defects fixed:

- Missing cluster or stratum labels (NaN, NaT, `None`, `pandas.NA`, empty cells of a table) are an error. Before, all
  of them formed one more cluster, without a warning, and the interval was wrong.
- `--fail-unless` never passes a verdict that `--calibrate` marks as exploratory. Before, the gate ignored the design
  check. The JSON output lists those pairs under `gate.exploratory`.
- A comparison outside the declared family is reported before Holm only: `decide(..., declared=False)` gives
  `after_holm="not applied"`, `p_holm=None` and the code `outside_family`, and the command line uses it for every pair
  not named with `--family` (a single pair alone is still a family of one). Before, such a pair was labelled "resolved
  after Holm".
- Two models that do not differ on any test case give a difference and an error of 0 and p = 1, also when their seeds
  come in another order. Before, `p_value` and `decide` raised `ZeroDivisionError` for the whole family, or tested a
  ratio of rounding errors. Without a standard error `mde` is `None`, and so are `mde_primary` and
  `ratio_cluster_iid` of `report`.
- The DeLong variance needs two cases of each class, and fewer is an error. Before, `se_iid` was NaN.

## 2.6.0

No number of 2.5.1 changes.

- New module `benchres.tables`: `read_long(path)` reads predictions in long format, one row per case, model and seed
  (`.csv` and `.tsv` with the standard library, `.parquet` with the extra `benchres[tables]`), and NetCDF (`.nc`) or
  Zarr (`.zarr`) datasets with scores over `(model, seed, case)` (extra `benchres[xarray]`). `from_long`,
  `from_xarray` and `to_long` work on columns and datasets in memory; `read_scores` reads any of these or a `.npz`.
  Each case must have one cluster and one label, and each model and seed must score each case exactly once.
- `python -m benchres.report` reads these formats too (`--column ROLE=NAME` renames a column) and gains `--metric
  within` (within-stratum AUC), `--decide` (the verdicts of `decide`, with the `--metric` list co-primary, the
  `--family` pairs as one Holm family, the seed variance when it is valid and the design coverage of `--calibrate`;
  `--margin`, `--plan-for` and `--non-inferiority` as in `decide`) and `--fail-unless better|relevant|not-worse`, a
  gate that exits with status 1 unless the first model of every pair passes; equivalence within the margin passes
  `not-worse`. The JSON output holds the verdicts, their codes and the gate.
- Python 3.13 and 3.14 in the classifiers and in CI.

## 2.5.1

Messages of `decide` only; no number, outcome or label changes.

- When the clusters at hand already give the planned power for the target difference (`plan_for`, or else the
  margin), `decide` no longer says "About 15 clusters instead of 19 would give 80% power". It says that the clusters
  already give that power, adds the code `already_powered`, and, when the comparison failed only because of Holm,
  that the correction for the comparisons in the family is what holds it back.
- The number of clusters needed is stated "on each metric separately, before Holm" (before: "on every metric"):
  `clusters_needed` plans each metric at `alpha`, not the joint rule after Holm, which needs more clusters.
- `holm_blocked` now requires a joint p-value strictly below its own Holm bar, as the decision does
  (`p_holm < alpha`); a p-value exactly at the bar is reported as `multiplicity`.
- Development dependencies capped at `ruff<0.18` and `mypy<3`.

## 2.5.0

Every 2.4.0 function returns the same numbers by default.

- New `python -m benchres.demo [--save scores.npz]`: a synthetic grouped benchmark analysed end to end, with base
  rates known before training, so that a first analysis needs no data.
- `python -m benchres.report`: `--strata KEY` (never read as a model, which fixes archives with strata);
  `--metric` (repeatable: `auc`, `squared`, `absolute`, `log`, `zero_one`) for CR2 intervals of per-case losses;
  `--calibrate` with `--base-rates`, `--reps` and `--ordered` for the coverage check of the design, which states
  whether the base rates came from the test labels (a diagnostic) or were supplied; `--clusters` is optional for
  archives written by `save_scores`. The JSON output records the benchres version and the archive metadata.
- `save_scores` stores metadata under `__benchres__` (schema 1, benchres version, keys, model names) and optional
  `base_rates`; `load_scores` reads keys from it, returns `base_rates` and `meta`, and refuses newer schemas. Without
  metadata it keeps the 2.4.0 defaults.
- `ClusterRobustResult.to_dict(level)` / `to_json(path)` (with the interval, p-value and verdict) and
  `CalibrationRow.to_dict()` / `to_json(path)`.
- New module `benchres.verdict`: `decide(family, margin=..., lower_is_better=..., n_clusters=..., with_seeds=...,
  design_coverage=..., variants=...)` gives one verdict per comparison of a declared family. The outcome is one of
  `better`, `equivalent`, `not worse` or `inconclusive`, with the reasons in plain words and machine-readable codes:
  which metric favours which model, whether the joint test passed Holm (and the bar it had to meet), whether a
  resolved gain exceeds the margin, whether it holds with the seed variance, whether the design check makes it
  exploratory, whether it survives sensitivity variants, and, for a target difference declared in advance
  (`plan_for`, or else the margin), how many clusters would be needed; without one it gives no number, since
  planning for the observed difference would be post hoc power. Each verdict also carries the protocol's labels,
  `before_holm` (`resolved`, `metric-dependent`, `not resolved`, as in `joint_holm`) and `after_holm`, so it reads
  against a paper's tables. `not worse` is tested only with `non_inferiority=True`: a margin alone gives
  equivalence and the relevance of a gain, never a claim the plan did not declare. `decide` adds no test; it
  states those of the package in words. `explain()` prints them. Metrics where lower is better (Brier score,
  log-loss) are oriented before the same-direction rule is applied, so AUC and a loss can be co-primary.
- `joint_holm(..., lower_is_better=[...])`: one flag per metric position. Before, an AUC and a loss on which one
  model is better on both showed opposite signs, so the comparison came out "metric-dependent" with a joint p-value
  of 1. The default (every metric higher-is-better) gives the 2.4.0 results, so two AUCs are unaffected.
- `decide(..., margin={"auc": 0.02, "brier": 0.01})`: one margin per metric when their scales differ; a single number
  still applies to every metric. The MDE is reported as what the test set "detects with 80% power", not as what it
  "resolves", because the verdict never comes from the MDE.
- New `joint_p_value(results, lower_is_better)`, the intersection-union p-value that `joint_holm` and `decide` share.
- New `clusters_needed(se, df, n_clusters, target)`: the number of clusters at which the MDE of a CR2 decision falls
  to a target difference (Table S10 of the paper).

## 2.4.0

- New `tests/unit/test_invariance.py`: AUC, within-stratum AUC, Brier and loss differences do not change with the
  order of rows or seeds or the names of clusters and strata, and swapping the models only flips the sign.
- New `CITATION.cff`, citing the software and listing the paper separately.
- README: the calibration example says that base rates taken from the test labels check the finished test set;
  before training they must come from training or historical data.
- New module `benchres.collect`, which imports no learning library:
  `seed_predictions(model, x_train, y_train, x_test, seeds)` fits one model per training seed and returns the
  `(S, n)` test predictions (an estimator instance is copied with `random_state` set to each seed; a callable or a
  class is used as a `seed -> estimator` factory; `predict_proba`, `decision_function` or `predict`);
  `case_losses(y, predictions, loss)` gives squared, absolute, log and 0-1 losses for `cluster_robust_loss_delta`;
  `save_scores` / `load_scores` write and read the `.npz` archive that `python -m benchres.report` reads, checking
  shapes.
- New `examples/sklearn_losses.py`: scikit-learn models on synthetic grouped data, compared on MSE, MAE, log-loss,
  Brier score, accuracy and AUC, with what intervals that treat cases as independent would conclude. A unit test runs
  it; the example is in the sdist.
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
