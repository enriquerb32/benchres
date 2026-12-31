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
- one verdict per comparison in plain words, `better`, `equivalent`, `not worse` or `inconclusive`, with its reasons and the clusters a test set would need (`decide`);
- a simulated check of interval coverage on your own test design (`calibrate_design`);
- helpers that collect per-seed predictions from any scikit-learn-style estimator and per-case losses (`seed_predictions`, `case_losses`, `save_scores`);
- readers for predictions in a long table (CSV, Parquet) or a NetCDF/Zarr dataset (`read_long`), and a command-line gate for continuous integration (`--fail-unless`).

## Installation

```bash
pip install benchres            # NumPy and SciPy only; reads .npz and CSV
pip install "benchres[tables]"  # also Parquet (pyarrow)
pip install "benchres[xarray]"  # also NetCDF and Zarr (xarray)
```

Python 3.11 to 3.14.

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

`decide` states one outcome per comparison of a declared family (`better`, `equivalent`, `not worse` or
`inconclusive`), the protocol's labels before and after Holm (`resolved`, `metric-dependent`, `not resolved`), the
reasons in plain words and machine-readable codes for CI checks or dashboards. It adds no test to those above; it
states their result. Superiority needs every co-primary metric to favour the same model and the joint test to pass
Holm. Equivalence uses margins that you fix before seeing the results, one per metric if their scales differ;
`not worse` is tested only if you also declare `non_inferiority=True`. With `n_clusters` and a target difference
fixed in advance (`plan_for`, or else the margin), it says how many clusters would be needed. Losses are declared in
`lower_is_better`.

```python
from benchres import cluster_robust_brier_delta, cluster_robust_delta, cluster_robust_within_delta, decide, explain
from benchres.demo import make_data

d = make_data(0)  # the synthetic benchmark of python -m benchres.demo
y, years, stations = d["y"], d["years"], d["stations"]
family = {("A", "B"): {
    "auc": cluster_robust_delta(y, d["A"], d["B"], years),
    "within": cluster_robust_within_delta(y, d["A"], d["B"], stations, years),
    "brier": cluster_robust_brier_delta(y, d["A"], d["B"], years),
}}
margins = {"auc": 0.02, "within": 0.02, "brier": 0.01}  # fixed before looking at the results
print(explain(decide(family, margin=margins, lower_is_better=["brier"], n_clusters=16)))
```

```text
A vs B: Inconclusive: this test set cannot tell A and B apart.
  protocol: not resolved before Holm, not resolved after Holm
  - auc: A - B = +0.0483, 95% interval [-0.0178, +0.1143], p = 0.140 -> includes zero; detects about 0.093 with 80% power
  - within: A - B = +0.0458, 95% interval [-0.0171, +0.1087], p = 0.142 -> includes zero; detects about 0.089 with 80% power
  - brier (lower is better): A - B = -0.0155, 95% interval [-0.0403, +0.0093], p = 0.204 -> includes zero; detects about 0.035 with 80% power
  - Every interval includes zero. This test set detects true differences of about 0.093 (auc), 0.089 (within) and 0.035 (brier) with 80% power; smaller ones would usually go undetected.
  - A difference larger than the margins (auc 0.02, within 0.02, brier 0.01) cannot be ruled out on auc, within and brier.
  - About 304 clusters instead of 16 would give 80% power for true differences of 0.02 (auc), 0.02 (within), 0.01 (brier) on each metric separately (assumes added clusters independent and alike).
```

`with_seeds` limits a `better` verdict to the trained models when the interval with the seed variance includes
zero, `design_coverage` (from `calibrate_design`) marks it exploratory below 93 % coverage, and `variants` (for
example blocks of consecutive clusters) says whether it is robust. Equivalence and non-inferiority are not adjusted
for multiplicity.

## From a table, and as a gate in continuous integration

Predictions kept in a table, one row per test case, model and seed, are read directly: `.csv` and `.tsv` with no extra
package, `.parquet` with `benchres[tables]`. Column names are arguments (`--column cluster=year` on the command line).

```text
case,cluster,label,model,seed,score
17,2004,1,NEW,0,0.81
17,2004,1,PROD,0,0.64
...
```

NetCDF (`.nc`) and Zarr (`.zarr`) datasets hold the labels and clusters along a `case` dimension and the scores as one
variable over `(model, seed, case)` (`benchres[xarray]`). In Python, `read_long(path)` returns the same archive as
`load_scores`. In every format, a missing cluster label is an error.

`--decide` prints the verdict of `decide` for every pair, with the `--metric` list as co-primary metrics, and writes it,
codes included, with `--out`. `--fail-unless better` (or `relevant`, better by more than the margin, or `not-worse`)
makes the command a gate: it exits with status 1 unless the first model of every pair passes, so a pipeline can
refuse to promote a model that the test set does not show to be better. With `--calibrate`, a verdict marked exploratory
never passes; raise `--reps` so that simulation error does not decide. Name the pairs of the declared family with
`--family`: with several pairs, those not named are reported before Holm only.

```bash
python -m benchres.report predictions.parquet --pair NEW:PROD --metric auc --metric log \
    --margin auc=0.01 --margin log=0.005 --fail-unless relevant --out verdict.json
```

A gate is a hypothesis test. Fix the pairs, metrics and margins before the evaluation, and remember that a test set
used to screen many candidates in turn will, sooner or later, let a lucky one through: count the candidates as a
family (`--family`) or refresh the test set.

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

benchres implements the inference of *When Can a Benchmark Tell Two Models Apart? A Protocol and Software for Clustered Test Sets* (Enrique Real). The paper cites version 2.5.1, the same code as the package in the paper's repository. 2.5.0 added the demo, the command-line options, archive metadata, JSON output and `decide`, plain-language verdicts with the protocol's labels before and after Holm, and lets `joint_holm` combine an AUC with a loss (`lower_is_better`); every number of 2.4.0 is unchanged. 2.5.1 corrects two messages of `decide` and changes no number. 2.6.0 adds the table and NetCDF/Zarr readers, `--decide` and the `--fail-unless` gate on the command line, and Python 3.13 and 3.14; it also changes no number. 2.6.1 stops on missing cluster or stratum labels, keeps pairs outside the declared family and exploratory verdicts from passing as confirmed, handles models that do not differ, and adds an optional scenario to the design check (`skewed=True`); for complete data and models that differ it changes no number. The paper's repository is [limits-of-resolution-qml](https://github.com/enriquerb32/limits-of-resolution-qml), archived on Zenodo ([doi:10.5281/zenodo.24451522](https://doi.org/10.5281/zenodo.24451522)). That repository also holds the tests against the paper's archived results and the former package name, `qml_resolution`, kept as an alias for the deposited analysis plans.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check src tests && mypy
pytest tests src --doctest-modules --cov --cov-fail-under=100
```

## License

MIT. See [LICENSE](https://github.com/enriquerb32/benchres/blob/main/LICENSE).
