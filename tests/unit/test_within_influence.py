"""Influence values of the within-stratum AUC: numerical derivative of the weighted statistic.

The within-stratum AUC is a ratio of pair sums, W(w) = sum_s sum_{i in P_s, j in N_s} w_i w_j K_ij / sum_s sum w_i w_j,
with case weights w (all 1 for the data) and K_ij = 1[s_i > s_j] + 0.5 * 1[s_i = s_j], averaged over seeds. Its
derivative with respect to w_i at w = 1 is the influence value used by CR2. The reference below computes W(w) by
brute force over pairs, shares no code with the package, and differentiates it by central differences. The comparison
with the delete-one-year jackknife on the paper's data is in the paper's repository.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchres.resampling import _within_components


def _weighted_within(y: np.ndarray, s: np.ndarray, strata: np.ndarray, w: np.ndarray) -> float:
    """Seed-mean within-stratum AUC with case weights, by brute force over pairs."""
    num, den = np.zeros(s.shape[0]), 0.0
    for g in np.unique(strata):
        pos = np.flatnonzero((strata == g) & (y == 1))
        neg = np.flatnonzero((strata == g) & (y == 0))
        ww = np.outer(w[pos], w[neg])
        k = (s[:, pos, None] > s[:, None, neg]) + 0.5 * (s[:, pos, None] == s[:, None, neg])
        num += (k * ww).sum(axis=(1, 2))
        den += ww.sum()
    return float((num / den).mean())


@pytest.mark.parametrize("seed", [0, 1])
def test_influence_values_are_the_derivative_of_the_weighted_statistic(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, seeds = 160, 3
    strata = rng.choice(np.array(["a", "b", "c"]), size=n, p=[0.6, 0.3, 0.1])
    base = {"a": 0.5, "b": 0.3, "c": 0.4}
    y = (rng.random(n) < np.vectorize(base.get)(strata)).astype(int)
    s = np.round(y + rng.normal(size=(seeds, n)), 1)  # rounding creates ties
    w_auc, psi, _ = _within_components(y.astype(bool), s, strata)
    assert w_auc == pytest.approx(_weighted_within(y, s, strata, np.ones(n)), abs=1e-12)
    h = 1e-6
    for i in range(n):
        e = np.zeros(n)
        e[i] = h
        num = (_weighted_within(y, s, strata, 1 + e) - _weighted_within(y, s, strata, 1 - e)) / (2 * h)
        assert psi[i] == pytest.approx(num, abs=1e-8), i
