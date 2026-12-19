# benchres

[![CI](https://github.com/enriquerb32/benchres/actions/workflows/ci.yml/badge.svg)](https://github.com/enriquerb32/benchres/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24451522.svg)](https://doi.org/10.5281/zenodo.24451522)
[![Coverage: 100%](https://img.shields.io/badge/coverage-100%25-brightgreen.svg)](https://github.com/enriquerb32/benchres/blob/main/pyproject.toml)
[![Typed: mypy strict](https://img.shields.io/badge/types-mypy%20strict-blue.svg)](https://github.com/enriquerb32/benchres/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/enriquerb32/benchres/blob/main/LICENSE)

**benchres** (*benchmark resolution*) estimates which differences between two models a small test set can resolve when its cases come in groups, such as sites, years or patients. It works from stored predictions, so no model has to be retrained, and it depends only on NumPy and SciPy.

From the predicted probabilities of each model and training seed, the labels and the cluster of each test case, it gives:

- small-sample cluster-robust (CR2) intervals, with Bell–McCaffrey degrees of freedom, for paired differences in AUC, in the AUC within strata (for example within stations), in the Brier score and in any other mean of per-case losses, such as log-loss (`cluster_robust_loss_delta`);
- DeLong standard errors and $p$-values for reference (they treat cases as independent);
- intervals that add the variance across training seeds;
- the minimum detectable difference (MDE) of the test set, also before any model is trained;
- Holm correction on the joint $p$-value of two co-primary metrics (`joint_holm`);
- a simulated check of interval coverage on your own test design (`calibrate_design`);
- helpers that collect per-seed predictions from any scikit-learn-style estimator and per-case losses (`seed_predictions`, `case_losses`, `save_scores`).

## Installation

```bash
pip install benchres
```

## Try it without data

```bash
python -m benchres.demo --save scores.npz
python -m benchres.report scores.npz --pair A:B --metric auc --metric log --calibrate
```

The demo builds a synthetic benchmark (16 years, three stations, two models with five seeds each), prints the comparison and the coverage of the intervals on that design, and saves the archive. The second command runs the same analysis from the archive: `--metric` adds any mean of per-case losses (`squared`, `absolute`, `log`, `zero_one`), `--calibrate` the coverage check, and `--out report.json` writes everything as JSON. The archive names its own keys, so `--clusters` and `--strata` are needed only for archives written by hand.

## Example

For every test case, in the same row order: its label (0 or 1), its cluster (here the year), its stratum (here the station) and each model's predicted probability for every seed, saved to `scores.npz` with `np.savez`:

```python
import numpy as np
from benchres import calibrate_design, coverage_table, stratum_base_rates
from benchres.report import report, summary

z = np.load("scores.npz")  # y, years, stations: (n,); RF, LSTM: (seeds, n)

# 1. After evaluation: compare the saved predictions
models = {"RF": z["RF"], "LSTM": z["LSTM"]}
print(summary(report(z["y"], models, z["years"], pairs=[("RF", "LSTM")])))

# 2. Possible before training: two simulated scorers on test sets
#    with these years, stations and base rates; no model is needed.
#    Here the rates come from the test labels, so this checks the
#    finished test set. Before training, use rates from training or
#    historical data (one per test case), never the test labels.
rates = stratum_base_rates(z["y"], z["stations"])
cov = calibrate_design(z["years"], rates, z["stations"])
print("\n" + coverage_table(cov, cluster="year", strata="stations"))
```

Output with the Random Forest and standalone LSTM of the paper's precipitation benchmark (533 test cases, 19 years, four stations):

```text
RF-LSTM: AUC difference +0.018, CR2 95% interval [-0.001, +0.037]
  resolved: no; smallest detectable difference (MDE): 0.027
  with seed variance: [-0.002, +0.038]; resolved for training procedures: no

Two simulated scorers on test sets like this one: share of 95%
intervals that contain their true difference (target 0.95)
                              true diff 0  true diff 0.02
year effects                   CR2 DeLong      CR2 DeLong
none                         0.961  0.958    0.946  0.938
shift both scorers           0.954  0.940    0.953  0.956
also favor one scorer        0.955  0.942    0.944  0.930
differ between stations      0.959  0.936    0.950  0.929
```

The table comes from two simulated scorers, not from the two models: its rows are kinds of year effects and its columns two true differences. Well-calibrated intervals have coverage close to 0.95; at a true difference of 0, one minus the coverage is the false-positive rate.

The same report is available from the command line:

```bash
python -m benchres.report scores.npz --clusters years --strata stations --pair RF:LSTM --calibrate
```

With `--calibrate` the command says where the base rates came from. Without other information they come from the test labels, and it reports the check as a diagnostic. For a check before training, store rates from training or historical data with `save_scores(..., base_rates=...)` or pass `--base-rates`.

Results also come as data: `ClusterRobustResult` and `CalibrationRow` have `to_dict()` and `to_json(path)`.

## A verdict in plain words

`decide` states one outcome per comparison (`better`, `equivalent`, `not worse` or `inconclusive`) and why, from
the CR2 results of every co-primary metric:

```python
from benchres import cluster_robust_delta, cluster_robust_within_delta, decide, explain

y, years, stations = z["y"], z["years"], z["stations"]  # z = np.load("scores.npz"), as above
family = {
    (a, b): {"pooled": cluster_robust_delta(y, z[a], z[b], years),
             "within": cluster_robust_within_delta(y, z[a], z[b], stations, years)}
    for a, b in [("RF", "XGBoost"), ("RF", "LSTM"), ("XGBoost", "LSTM")]
}
print(explain(decide(family, margin=0.01, n_clusters=19)))
```

```text
RF vs XGBoost: RF is not worse than XGBoost by more than 0.01; RF leads, but not after correcting for 3 comparisons.
  - pooled: RF - XGBoost = +0.0162, 95% interval [+0.0092, +0.0232], p < 0.001 -> favors RF; resolves about 0.010 or more
  - within: RF - XGBoost = +0.0147, 95% interval [+0.0028, +0.0267], p = 0.019 -> favors RF; resolves about 0.017 or more
  - RF leads on every metric (joint p = 0.019), but with 3 comparisons in the family this one needs p < 0.0167 (Holm-adjusted p = 0.057).
  - The 90% intervals exclude a loss larger than 0.01 for RF on every metric (not adjusted for multiplicity).
  - About 50 clusters instead of 19 would give 80% power for a true difference of +/-0.01 on every metric (assumes added clusters independent and alike).
```

`with_seeds` limits a `better` verdict to the trained models when the interval with the seed variance includes
zero, `design_coverage` (from `calibrate_design`) marks it exploratory below 93 % coverage, and `variants` (for
example blocks of consecutive clusters) says whether it is robust. Declare losses in `lower_is_better`.

## From scikit-learn, and for any mean of per-case losses

`seed_predictions` fits one model per training seed and returns its test predictions in the layout above. It takes any estimator with the scikit-learn interface (scikit-learn, XGBoost, LightGBM, skorch for PyTorch), or a function `seed -> estimator`, and imports no learning library itself. `case_losses` turns predictions into per-case losses, so any metric that is a mean of them gets a CR2 interval: mean squared or absolute error, log-loss, the Brier score or the accuracy (through the 0-1 loss).

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from benchres import case_losses, cluster_robust_loss_delta, save_scores, seed_predictions

rf = seed_predictions(RandomForestRegressor(), x_train, y_train, x_test, seeds=range(5), method="predict")
ridge = seed_predictions(Ridge(), x_train, y_train, x_test, seeds=range(5), method="predict")
res = cluster_robust_loss_delta(case_losses(y_test, rf), case_losses(y_test, ridge), groups_test)  # MSE
print(res.delta, res.ci())  # negative: RF has the lower error
save_scores("scores.npz", y_test, groups_test, {"RF": rf, "Ridge": ridge}, clusters_key="groups")
```

[examples/sklearn_losses.py](https://github.com/enriquerb32/benchres/blob/main/examples/sklearn_losses.py) runs this on synthetic grouped data, for a regression and a classification, and prints next to each CR2 interval what an interval that treats the test cases as independent would conclude.

*Not resolved* means that a difference is not established, not that the models are equal. The MDE describes the sensitivity of the test set; it is not a threshold for an observed difference. The package assumes clusters that are independent of one another along a single grouping. The ten-item reporting protocol is in [docs/protocol.md](https://github.com/enriquerb32/benchres/blob/main/docs/protocol.md).

## Relation to the paper

benchres implements the inference of *When Can a Benchmark Tell Two Models Apart? A Protocol and Software for Clustered Test Sets* (Enrique Real). Version 2.4.0 is the same code as the package in the paper's repository; 2.5.0 adds the demo, the command-line options, archive metadata and JSON output, and gives the same numbers. The paper's repository is [limits-of-resolution-qml](https://github.com/enriquerb32/limits-of-resolution-qml), archived on Zenodo ([doi:10.5281/zenodo.24451522](https://doi.org/10.5281/zenodo.24451522)). That repository also holds the tests against the paper's archived results and the former package name, `qml_resolution`, kept as an alias for the deposited analysis plans.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check src tests && mypy
pytest tests src --doctest-modules --cov --cov-fail-under=100
```

## License

MIT. See [LICENSE](https://github.com/enriquerb32/benchres/blob/main/LICENSE).
