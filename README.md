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
- a simulated check of interval coverage on your own test design (`calibrate_design`).

## Installation

```bash
pip install benchres
```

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
#    with these years, stations and base rates; no model is needed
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
python -m benchres.report scores.npz --clusters years --pair RF:LSTM
```

*Not resolved* means that a difference is not established, not that the models are equal. The MDE describes the sensitivity of the test set; it is not a threshold for an observed difference. The package assumes clusters that are independent of one another along a single grouping. The ten-item reporting protocol is in [docs/protocol.md](https://github.com/enriquerb32/benchres/blob/main/docs/protocol.md).

## Relation to the paper

benchres implements the inference of *When Can a Benchmark Tell Two Models Apart? A Protocol and Software for Clustered Test Sets* (Enrique Real). Version 2.4.0 on PyPI is the same code as the package in the paper's repository, [limits-of-resolution-qml](https://github.com/enriquerb32/limits-of-resolution-qml), archived on Zenodo ([doi:10.5281/zenodo.24451522](https://doi.org/10.5281/zenodo.24451522)). That repository also holds the tests against the paper's archived results and the former package name, `qml_resolution`, kept as an alias for the deposited analysis plans.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check src tests && mypy
pytest tests src --doctest-modules --cov --cov-fail-under=100
```

## License

MIT. See [LICENSE](https://github.com/enriquerb32/benchres/blob/main/LICENSE).
