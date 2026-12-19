"""Invariances every paired, clustered comparison must satisfy.

The order of the test rows, the names of the clusters and strata and the order of the seeds carry no
information, so none of them may change the result; swapping the two models must flip the sign of the
difference and leave its uncertainty unchanged.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from benchres import (
    ClusterRobustResult,
    cluster_robust_brier_delta,
    cluster_robust_delta,
    cluster_robust_loss_delta,
    cluster_robust_within_delta,
)

N, SEEDS = 150, 3


@pytest.fixture(scope="module")
def data() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    clusters = rng.choice(9, size=N, p=np.r_[0.2, np.full(8, 0.1)])  # unequal cluster sizes
    strata = rng.integers(0, 3, size=N)
    y = (rng.random(N) < 0.3 + 0.1 * strata).astype(int)
    signal = y + rng.normal(size=(1, N))
    a = 1 / (1 + np.exp(-(signal + rng.normal(scale=0.8, size=(SEEDS, N)))))
    b = 1 / (1 + np.exp(-(0.7 * signal + rng.normal(scale=0.8, size=(SEEDS, N)))))
    return {"y": y, "a": a, "b": b, "clusters": clusters, "strata": strata}


Method = Callable[[dict[str, np.ndarray], bool], ClusterRobustResult]


def _auc(d: dict[str, np.ndarray], swap: bool) -> ClusterRobustResult:
    a, b = (d["b"], d["a"]) if swap else (d["a"], d["b"])
    return cluster_robust_delta(d["y"], a, b, d["clusters"])


def _within(d: dict[str, np.ndarray], swap: bool) -> ClusterRobustResult:
    a, b = (d["b"], d["a"]) if swap else (d["a"], d["b"])
    return cluster_robust_within_delta(d["y"], a, b, d["strata"], d["clusters"])


def _brier(d: dict[str, np.ndarray], swap: bool) -> ClusterRobustResult:
    a, b = (d["b"], d["a"]) if swap else (d["a"], d["b"])
    return cluster_robust_brier_delta(d["y"], a, b, d["clusters"])


def _log_loss(d: dict[str, np.ndarray], swap: bool) -> ClusterRobustResult:
    y = d["y"]
    la, lb = (-(y * np.log(p) + (1 - y) * np.log1p(-p)) for p in (d["a"], d["b"]))
    if swap:
        la, lb = lb, la
    return cluster_robust_loss_delta(la, lb, d["clusters"])


METHODS = pytest.mark.parametrize("method", [_auc, _within, _brier, _log_loss], ids=["auc", "within", "brier", "loss"])


def _fields(r: ClusterRobustResult) -> np.ndarray:
    return np.array([r.delta, r.se_iid, r.se_cr1, r.se_cr2, r.df, *r.ci(), r.p_value])


@METHODS
def test_row_order_does_not_matter(method: Method, data: dict[str, np.ndarray]) -> None:
    perm = np.random.default_rng(1).permutation(N)
    shuffled = {k: (v[:, perm] if v.ndim == 2 else v[perm]) for k, v in data.items()}
    np.testing.assert_allclose(_fields(method(shuffled, False)), _fields(method(data, False)), rtol=1e-12, atol=1e-15)


@METHODS
def test_cluster_and_stratum_names_do_not_matter(method: Method, data: dict[str, np.ndarray]) -> None:
    renamed = dict(data)
    renamed["clusters"] = np.array([f"year-{9 - c}" for c in data["clusters"]])
    renamed["strata"] = np.array(["north", "coast", "inland"])[data["strata"]]
    np.testing.assert_allclose(_fields(method(renamed, False)), _fields(method(data, False)), rtol=1e-12, atol=1e-15)


@METHODS
def test_seed_order_does_not_matter(method: Method, data: dict[str, np.ndarray]) -> None:
    reordered = dict(data, a=data["a"][::-1], b=data["b"][[1, 2, 0]])
    np.testing.assert_allclose(_fields(method(reordered, False)), _fields(method(data, False)), rtol=1e-12, atol=1e-15)


@METHODS
def test_swapping_the_models_flips_the_sign_only(method: Method, data: dict[str, np.ndarray]) -> None:
    ab, ba = method(data, False), method(data, True)
    assert ab.delta != 0
    assert ba.delta == pytest.approx(-ab.delta, rel=1e-12)
    for se in ("se_iid", "se_cr1", "se_cr2", "df"):
        assert getattr(ba, se) == pytest.approx(getattr(ab, se), rel=1e-12)
    lo, hi = ab.ci()
    np.testing.assert_allclose(ba.ci(), (-hi, -lo), rtol=1e-12)
    assert ba.p_value == pytest.approx(ab.p_value, rel=1e-12)
