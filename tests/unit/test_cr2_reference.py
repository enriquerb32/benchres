"""CR2 and Bell-McCaffrey degrees of freedom against a generic matrix implementation.

The package uses closed forms for an intercept-only design. The reference below follows the general
definitions instead (Bell & McCaffrey 2002; Pustejovsky & Tipton 2018, working model Phi = I):
adjustment matrices A_g = (I - H_gg)^(-1/2) by eigendecomposition, the sandwich
M X_g' A_g e_g e_g' A_g X_g M, and nu = (sum_g p_g'p_g)^2 / sum_{g,h} (p_g'p_h)^2 with
p_g = (I - H)_g' A_g X_g M c. It shares no code with the package.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchres.resampling import _cluster_robust, bell_mccaffrey_df


def _inv_sqrt_sym(m: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(m)
    return (v / np.sqrt(w)) @ v.T


def _cr2_reference(x: np.ndarray, e: np.ndarray, groups: np.ndarray, c: np.ndarray) -> tuple[float, float]:
    """CR2 variance of c'beta and its Bell-McCaffrey df for OLS with design x and residuals e."""
    n = x.shape[0]
    m = np.linalg.inv(x.T @ x)
    h = x @ m @ x.T
    i_h = np.eye(n) - h
    meat = np.zeros((x.shape[1], x.shape[1]))
    ps = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        a_g = _inv_sqrt_sym(np.eye(idx.size) - h[np.ix_(idx, idx)])
        u = x[idx].T @ a_g @ e[idx]
        meat += np.outer(u, u)
        ps.append(i_h[idx].T @ a_g @ x[idx] @ m @ c)
    var = float(c @ m @ meat @ m @ c)
    gram = np.array([[p @ q for q in ps] for p in ps])
    return var, float(np.trace(gram) ** 2 / (gram**2).sum())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cr2_and_df_match_matrix_reference_with_unequal_clusters(seed: int) -> None:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(2, 60, size=19)  # unequal, as the 19 calendar years of the case study
    groups = np.repeat(np.arange(sizes.size), sizes)
    n = groups.size
    psi = rng.normal(size=n) + 0.5 * rng.normal(size=sizes.size)[groups]
    psi -= psi.mean()  # influence values of a centred statistic sum to zero
    # intercept-only OLS on z = N psi: beta = mean(z) and the residuals are z; (X'X)^-1 = 1/N cancels the factor N
    x = np.ones((n, 1))
    var_ref, df_ref = _cr2_reference(x, n * psi, groups, np.array([1.0]))
    res = _cluster_robust(0.0, psi, groups, se_iid=1.0)
    assert res.se_cr2 == pytest.approx(np.sqrt(var_ref), rel=1e-10)
    assert res.df == pytest.approx(df_ref, rel=1e-10)
    assert bell_mccaffrey_df(sizes) == pytest.approx(df_ref, rel=1e-10)


def test_df_is_g_minus_one_with_equal_clusters() -> None:
    groups = np.repeat(np.arange(12), 7)
    _, df_ref = _cr2_reference(np.ones((groups.size, 1)), np.ones(groups.size), groups, np.array([1.0]))
    assert df_ref == pytest.approx(11.0, rel=1e-12)
    assert bell_mccaffrey_df(np.full(12, 7)) == pytest.approx(11.0, rel=1e-12)


def test_case_study_layout_df() -> None:
    """The 19-year layout of the paper's precipitation test set (533 rows, 2008-2026) gives the printed nu = 15.9."""
    sizes = np.array([48, 48, 48, 39, 29, *[24] * 13, 9])
    groups = np.repeat(np.arange(sizes.size), sizes)
    _, df_ref = _cr2_reference(np.ones((groups.size, 1)), np.ones(groups.size), groups, np.array([1.0]))
    assert sizes.sum() == 533 and sizes.size == 19
    assert round(df_ref, 1) == 15.9 and bell_mccaffrey_df(sizes) == pytest.approx(df_ref, rel=1e-10)
