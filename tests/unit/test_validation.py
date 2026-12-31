"""Error paths of the public API: invalid inputs must fail loudly, not return wrong numbers."""

from __future__ import annotations

import numpy as np
import pytest

from benchres import (
    calibrate_design,
    cluster_bootstrap_delta,
    cluster_robust_delta,
    cluster_robust_loss_delta,
    cluster_robust_within_delta,
    delong_covariance,
    hanley_mcneil_se,
    jackknife_delta,
    mde,
    paired_delong,
    percentile_ci,
    rank_auc,
    stratum_base_rates,
    within_auc,
)

Y = np.array([0, 1, 0, 1, 0, 1])
S = np.arange(6.0)
G = np.array([0, 0, 1, 1, 2, 2])


def test_labels_must_be_1d() -> None:
    with pytest.raises(ValueError, match="1-D"):
        rank_auc(Y.reshape(2, 3), S)


def test_clusters_must_match_rows() -> None:
    with pytest.raises(ValueError, match="clusters must have shape"):
        jackknife_delta(Y, S, S, G[:-1])


@pytest.mark.parametrize("level", [0.0, 1.0, 1.5])
def test_invalid_confidence_levels(level: float) -> None:
    with pytest.raises(ValueError, match="level"):
        paired_delong(Y, S, S[::-1]).ci(level)
    with pytest.raises(ValueError, match="level"):
        percentile_ci([0.1, 0.2], level)
    with pytest.raises(ValueError, match="level"):
        jackknife_delta(Y, S, S[::-1], G).ci(level)


def test_negative_standard_error() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        mde(-0.01)


def test_hanley_mcneil_needs_both_classes() -> None:
    with pytest.raises(ValueError, match="positive"):
        hanley_mcneil_se(0.7, 0, 10)


def test_jackknife_rejects_cluster_holding_a_whole_class() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="single class"):
        jackknife_delta(y, S, S[::-1], G)


def test_bootstrap_discards_single_class_resamples() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    reps = cluster_bootstrap_delta(y, S, S[::-1], G, n_boot=200, random_state=0)
    assert 0 < reps.size < 200


class NAType:
    """Stand-in for ``pandas.NA``, recognized by its type name so that pandas is not a dependency."""


@pytest.mark.parametrize(
    "labels",
    [
        np.array([0, 0, np.nan, 1, 2, np.nan]),
        np.array([0, 0, None, 1, 2, float("nan")], dtype=object),
        np.array(["a", "a", "", "b", "c", "  "]),
        np.array(["a", "a", "nan", "b", "c", "NaN"]),  # how NumPy and CSV files write a missing value as text
        np.array(["a", "a", "", "b", "c", NAType()], dtype=object),
        np.array(["2001", "2001", "NaT", "2002", "2003", "NaT"], dtype="datetime64[Y]"),
    ],
)
def test_missing_group_labels_are_an_error(labels: np.ndarray) -> None:
    # before: np.unique put every missing label in one group, analysed as one more cluster without a warning
    with pytest.raises(ValueError, match="clusters: 2 of 6 labels are missing"):
        cluster_robust_delta(Y, S, S[::-1], labels)
    with pytest.raises(ValueError, match="clusters: 2 of 6"):
        cluster_robust_loss_delta(S, S[::-1], labels)
    with pytest.raises(ValueError, match="clusters: 2 of 6"):
        cluster_bootstrap_delta(Y, S, S[::-1], labels, n_boot=5)
    with pytest.raises(ValueError, match="clusters: 2 of 6"):
        calibrate_design(labels, 0.5, reps=2)
    for call in (
        lambda: within_auc(Y, S, labels),
        lambda: cluster_robust_within_delta(Y, S, S[::-1], labels, G),
        lambda: stratum_base_rates(Y, labels),
        lambda: calibrate_design(G, 0.5, labels, reps=2),
    ):
        with pytest.raises(ValueError, match="strata: 2 of 6 labels are missing"):
            call()


def test_group_labels_of_any_type_are_accepted() -> None:
    names = np.array(["Nan", "Nan", "b", "b", "c", "c"])  # "Nan" is a province of Thailand, not a missing value
    expected = cluster_robust_delta(Y, S, S[::-1], G)
    for labels in (names, names.astype(object), G.astype(float), G.astype(object), G > 0):
        assert cluster_robust_delta(Y, S, S[::-1], labels).delta == expected.delta


@pytest.mark.parametrize("y", [np.array([0, 1, 0, 0, 0, 0]), np.array([1, 0, 1, 1, 1, 1])])
def test_delong_variance_needs_two_cases_of_each_class(y: np.ndarray) -> None:
    # before: 0 / 0 gave se_iid = nan with only a NumPy warning
    for call in (
        lambda: delong_covariance(y, S),
        lambda: paired_delong(y, S, S[::-1]),
        lambda: cluster_robust_delta(y, S, S[::-1], G),
        lambda: cluster_robust_within_delta(y, S, S[::-1], np.zeros(6), G),
    ):
        with pytest.raises(ValueError, match="at least two positives and two negatives"):
            call()
