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

The input arrays, all in the same row order, saved to `scores.npz` with `np.savez`:

```python
import numpy as np
from benchres.report import report

z = np.load("scores.npz")    # y, years: (n,); RF, LSTM: (seeds, n)
models = {"RF": z["RF"], "LSTM": z["LSTM"]}
out = report(z["y"], models, z["years"], pairs=[("RF", "LSTM")])
r = out["pairs"]["RF-LSTM"]
lo, hi = r["ci_primary"]
print(f"RF - LSTM {r['delta']:+.3f}  CR2 95% CI [{lo:+.3f}, {hi:+.3f}]  "
      f"MDE {r['mde_primary']:.3f}  resolved: {r['resolved']}")

# coverage on this test design under simulated dependence
from benchres import calibrate_design
print(f"{'dependence':24} {'true diff':>10} {'CR2 cov':>9} {'DeLong cov':>11}")
for c in calibrate_design(z["years"], z["y"].mean()):
    print(f"{c.scenario:24} {c.delta:10.2f} "
          f"{c.coverage_cr2:9.3f} {c.coverage_delong:11.3f}")
```

Output with the Random Forest and standalone LSTM of the paper's precipitation benchmark (533 test cases, 19 years):

```text
RF - LSTM +0.018  CR2 95% CI [-0.001, +0.037]  MDE 0.027  resolved: False
dependence                true diff   CR2 cov  DeLong cov
independent                    0.00     0.962       0.960
independent                    0.02     0.936       0.945
shared cluster effects         0.00     0.956       0.958
shared cluster effects         0.02     0.944       0.931
scorer-specific effects        0.00     0.947       0.937
scorer-specific effects        0.02     0.956       0.939
```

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
