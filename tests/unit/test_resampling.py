"""Unit tests for cluster bootstrap and jackknife."""

from __future__ import annotations

import numpy as np
import pytest

from benchres import (
    bell_mccaffrey_df,
    cluster_bootstrap_aucs,
    cluster_bootstrap_delta,
    cluster_robust_brier_delta,
    cluster_robust_delta,
    cluster_robust_loss_delta,
    cluster_robust_within_delta,
    jackknife_delta,
    paired_delong,
    percentile_ci,
    rank_auc,
)


def test_bell_mccaffrey_df_equal_and_unequal_clusters() -> None:
    assert bell_mccaffrey_df(np.full(19, 28)) == pytest.approx(18.0)
    assert bell_mccaffrey_df([48] * 5 + [24] * 14) < 18.0
    with pytest.raises(ValueError):
        bell_mccaffrey_df([10])


def test_cluster_robust_delta_matches_delong_and_orders_cr1_cr2(clustered: tuple[np.ndarray, ...]) -> None:
    y, a, b, g = clustered
    cr = cluster_robust_delta(y, a, b, g)
    dl = paired_delong(y, a, b)
    assert cr.delta == pytest.approx(dl.delta)
    assert cr.se_iid == pytest.approx(dl.se, rel=1e-6)
    assert cr.se_cr2 > 0 and cr.se_cr1 > 0
    lo, hi = cr.ci()
    assert lo < cr.delta < hi
    assert 0.0 <= cr.p_value <= 1.0
    assert cr.df == pytest.approx(bell_mccaffrey_df(np.bincount(g)))


@pytest.fixture
def clustered() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    n, n_clusters = 400, 19
    clusters = np.repeat(np.arange(n_clusters), int(np.ceil(n / n_clusters)))[:n]
    y = rng.integers(0, 2, n)
    a = 0.9 * y + rng.normal(size=(15, n))
    b = 0.7 * y + rng.normal(size=(10, n))
    return y, a, b, clusters


def test_bootstrap_is_reproducible(clustered: tuple[np.ndarray, ...]) -> None:
    y, a, b, g = clustered
    r1 = cluster_bootstrap_delta(y, a, b, g, n_boot=50, random_state=3)
    r2 = cluster_bootstrap_delta(y, a, b, g, n_boot=50, random_state=np.random.default_rng(3))
    np.testing.assert_array_equal(r1, r2)


def test_bootstrap_of_identical_models_is_zero(clustered: tuple[np.ndarray, ...]) -> None:
    y, a, _, g = clustered
    np.testing.assert_array_equal(cluster_bootstrap_delta(y, a, a, g, n_boot=30), 0.0)


def test_bootstrap_centres_on_estimate(clustered: tuple[np.ndarray, ...]) -> None:
    y, a, b, g = clustered
    delta = rank_auc(y, a).mean() - rank_auc(y, b).mean()
    reps = cluster_bootstrap_delta(y, a, b, g, n_boot=400, random_state=1)
    assert abs(reps.mean() - delta) < 2 * reps.std() / np.sqrt(reps.size) + 0.005


def test_two_way_bootstrap_adds_seed_variance(clustered: tuple[np.ndarray, ...]) -> None:
    y, a, b, g = clustered
    one_way = cluster_bootstrap_delta(y, a, b, g, n_boot=400, random_state=1)
    two_way = cluster_bootstrap_delta(y, a, b, g, n_boot=400, random_state=1, resample_seeds=True)
    assert two_way.std() > one_way.std()


def test_shared_seeds_resamples_the_common_component_once() -> None:
    # B = A + a small seed-independent shift: the seed effect is shared, so drawing the same seeds for both
    # cancels it and the joint interval is narrower than the one with independent seed draws.
    rng = np.random.default_rng(3)
    n, s = 400, 10
    y = rng.integers(0, 2, n)
    g = np.repeat(np.arange(20), n // 20)
    seed_effect = rng.normal(scale=1.0, size=(s, n))
    a = y + seed_effect
    b = a + 0.05 * rng.normal(size=n)
    indep = cluster_bootstrap_delta(y, a, b, g, n_boot=300, random_state=0, resample_seeds=True)
    joint = cluster_bootstrap_delta(y, a, b, g, n_boot=300, random_state=0, resample_seeds=True, shared_seeds=True)
    assert joint.std() < 0.5 * indep.std()
    with pytest.raises(ValueError, match="same number of seeds"):
        cluster_bootstrap_delta(y, a, b[:5], g, resample_seeds=True, shared_seeds=True)


def test_bootstrap_aucs_shape_and_single_class_discard() -> None:
    y = np.array([0, 0, 0, 0, 1, 1])
    g = np.array([0, 0, 1, 1, 2, 2])  # resamples drawing only clusters 0-1 or only 2 are single-class
    s = np.arange(6.0)
    reps = cluster_bootstrap_aucs(y, s, g, n_boot=200, random_state=0)
    assert reps.shape[1] == 1
    assert 0 < reps.shape[0] < 200


def test_jackknife_matches_naive_loop(clustered: tuple[np.ndarray, ...]) -> None:
    y, a, b, g = clustered
    res = jackknife_delta(y, a, b, g)
    theta = []
    for c in np.unique(g):
        keep = g != c
        theta.append(rank_auc(y[keep], a[:, keep]).mean() - rank_auc(y[keep], b[:, keep]).mean())
    theta_arr = np.array(theta)
    k = theta_arr.size
    expected = np.sqrt((k - 1) / k * ((theta_arr - theta_arr.mean()) ** 2).sum())
    assert res.n_clusters == 19
    assert res.se == pytest.approx(expected, rel=1e-12)
    lo, hi = res.ci()
    assert lo < res.delta < hi


@pytest.mark.parametrize("ties", [False, True])
def test_pair_count_path_is_bit_identical_to_ranking(
    clustered: tuple[np.ndarray, ...], monkeypatch: pytest.MonkeyPatch, ties: bool
) -> None:
    """The O(G^2) Mann-Whitney path and the rank path give the same floats, ties included."""
    from benchres import resampling

    y, a, b, g = clustered
    if ties:
        a, b = np.round(a), np.round(2 * b)

    def run() -> list[np.ndarray]:
        return [
            cluster_bootstrap_aucs(y, a, g, n_boot=60, random_state=4),
            cluster_bootstrap_delta(y, a, b, g, n_boot=60, random_state=5, resample_seeds=True),
            jackknife_delta(y, a, b, g).replicates,
        ]

    fast = run()
    monkeypatch.setattr(resampling, "_MAX_G2_PER_ROW", 0)
    for f, r in zip(fast, run(), strict=True):
        np.testing.assert_array_equal(f, r)


def test_percentile_ci() -> None:
    lo, hi = percentile_ci(np.arange(1001.0), level=0.9)
    assert (lo, hi) == pytest.approx((50.0, 950.0))
    with pytest.raises(ValueError):
        percentile_ci([], 0.95)


def test_requires_two_clusters() -> None:
    with pytest.raises(ValueError, match="two clusters"):
        jackknife_delta([0, 1, 0, 1], np.arange(4.0), np.arange(4.0), [0, 0, 0, 0])


def test_within_auc_is_pair_weighted_mean_of_stratum_aucs(clustered: tuple[np.ndarray, ...]) -> None:
    from benchres import within_auc

    y, a, _, g = clustered
    strata = g % 4
    w = within_auc(y, a, strata)
    num = sum(
        rank_auc(y[strata == s], a[:, strata == s]) * (y[strata == s] == 1).sum() * (y[strata == s] == 0).sum()
        for s in range(4)
    )
    den = sum((y[strata == s] == 1).sum() * (y[strata == s] == 0).sum() for s in range(4))
    np.testing.assert_allclose(w, num / den, rtol=1e-12)
    with pytest.raises(ValueError, match="single class"):
        within_auc(y, a, np.where(y == 1, 9, strata))


def test_within_delta_with_one_stratum_equals_pooled(clustered: tuple[np.ndarray, ...]) -> None:
    from benchres import cluster_robust_within_delta

    y, a, b, g = clustered
    pooled = cluster_robust_delta(y, a, b, g)
    within = cluster_robust_within_delta(y, a, b, np.zeros_like(g), g)
    for f in ("delta", "se_iid", "se_cr1", "se_cr2", "df"):
        assert getattr(within, f) == pytest.approx(getattr(pooled, f), rel=1e-12)


def test_within_delta_se_agrees_with_cluster_bootstrap() -> None:
    from benchres import cluster_robust_within_delta, within_auc

    rng = np.random.default_rng(11)
    n_g, per = 30, 24
    g = np.repeat(np.arange(n_g), per)
    strata = np.tile(np.arange(4), n_g * per // 4)
    base = np.array([-0.8, -0.2, 0.3, 0.9])[strata]  # strata with different base rates
    y = (base + rng.normal(size=g.size) + 0.6 * rng.normal(size=n_g)[g] > 0).astype(int)
    a = y + base + rng.normal(size=(3, g.size))
    b = 0.7 * y + base + rng.normal(size=(3, g.size))
    r = cluster_robust_within_delta(y, a, b, strata, g)
    assert r.delta == pytest.approx(within_auc(y, a, strata).mean() - within_auc(y, b, strata).mean())
    reps = []
    for _ in range(400):
        pick = np.concatenate([np.flatnonzero(g == c) for c in rng.integers(0, n_g, n_g)])
        reps.append(
            within_auc(y[pick], a[:, pick], strata[pick]).mean() - within_auc(y[pick], b[:, pick], strata[pick]).mean()
        )
    assert r.se_cr1 == pytest.approx(np.std(reps, ddof=1), rel=0.2)
    with pytest.raises(ValueError, match="single class"):
        cluster_robust_within_delta(y, a, b, np.where(y == 1, 9, strata), g)
    with pytest.raises(ValueError, match="strata must have shape"):
        cluster_robust_within_delta(y, a, b, strata[:-1], g)


def test_cluster_robust_brier_delta() -> None:
    from benchres import cluster_robust_brier_delta

    rng = np.random.default_rng(3)
    n = 240
    y = rng.integers(0, 2, n)
    a = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.15, (5, n)), 0, 1)
    b = np.clip(0.4 + 0.2 * y + rng.normal(0, 0.15, (5, n)), 0, 1)
    groups = np.repeat(np.arange(12), n // 12)
    r = cluster_robust_brier_delta(y, a, b, groups)
    d = ((a - y) ** 2).mean(0) - ((b - y) ** 2).mean(0)
    assert r.delta == pytest.approx(((a - y) ** 2).mean() - ((b - y) ** 2).mean())
    assert r.se_iid == pytest.approx(d.std(ddof=1) / np.sqrt(n))
    # equal clusters: CR2 = sqrt(G/(G-1)) * uncorrected sum, i.e. CR1; df = G - 1
    assert r.se_cr2 == pytest.approx(r.se_cr1)
    assert r.df == pytest.approx(11.0)
    assert cluster_robust_brier_delta(y, b, a, groups).delta == pytest.approx(-r.delta)
    with pytest.raises(ValueError):
        cluster_robust_brier_delta(y, a + 1.0, b, groups)


def test_brier_is_the_squared_loss_case() -> None:
    """The Brier wrapper reproduces the computation it had before 2.4.0 (inline here) to 1e-12."""
    from benchres import cluster_robust_brier_delta
    from benchres.resampling import _cluster_robust

    rng = np.random.default_rng(4)
    n = 230
    y = rng.integers(0, 2, n)
    a = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.2, (3, n)), 0, 1)
    b = np.clip(0.4 + 0.2 * y + rng.normal(0, 0.2, (3, n)), 0, 1)
    groups = rng.integers(0, 15, n)  # unequal clusters
    d = ((a - y) ** 2).mean(axis=0) - ((b - y) ** 2).mean(axis=0)
    delta = float(d.mean())
    psi = (d - delta) / n
    old = _cluster_robust(delta, psi, groups, float(np.sqrt((psi**2).sum() * n / (n - 1))))
    new = cluster_robust_brier_delta(y, a, b, groups)
    for field in ("delta", "se_iid", "se_cr1", "se_cr2", "df", "p_value"):
        assert getattr(new, field) == pytest.approx(getattr(old, field), abs=1e-12), field


@pytest.mark.parametrize("loss", ["log", "absolute"])
def test_cluster_robust_loss_delta(loss: str) -> None:
    from benchres import cluster_robust_loss_delta

    rng = np.random.default_rng(5)
    n, g = 240, 12
    y = rng.integers(0, 2, n)
    pa = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.15, (4, n)), 0.01, 0.99)
    pb = np.clip(0.4 + 0.2 * y + rng.normal(0, 0.15, (4, n)), 0.01, 0.99)
    if loss == "log":
        la, lb = -(y * np.log(pa) + (1 - y) * np.log(1 - pa)), -(y * np.log(pb) + (1 - y) * np.log(1 - pb))
    else:
        la, lb = np.abs(pa - y), np.abs(pb - y)
    groups = np.repeat(np.arange(g), n // g)
    r = cluster_robust_loss_delta(la, lb, groups)
    d = la.mean(0) - lb.mean(0)
    assert r.delta == pytest.approx(la.mean() - lb.mean(), abs=1e-12)
    assert r.se_iid == pytest.approx(d.std(ddof=1) / np.sqrt(n), abs=1e-12)
    sums = np.array([((d[groups == k] - d.mean()) / n).sum() for k in range(g)])
    assert r.se_cr1 == pytest.approx(np.sqrt(g / (g - 1) * (sums**2).sum()), abs=1e-12)
    assert r.se_cr2 == pytest.approx(r.se_cr1) and r.df == pytest.approx(g - 1.0)  # equal clusters
    assert cluster_robust_loss_delta(la[0], lb[0], groups).delta == pytest.approx(la[0].mean() - lb[0].mean())


def test_cluster_robust_loss_delta_rejects_bad_input() -> None:
    from benchres import cluster_robust_loss_delta

    g = np.repeat(np.arange(4), 5)
    with pytest.raises(ValueError, match="same number of cases"):
        cluster_robust_loss_delta(np.ones(20), np.ones(19), g)
    with pytest.raises(ValueError, match="finite"):
        cluster_robust_loss_delta(np.r_[np.inf, np.ones(19)], np.ones(20), g)
    with pytest.raises(ValueError, match="same number of cases"):
        cluster_robust_loss_delta(np.ones((2, 2, 5)), np.ones((2, 2, 5)), g)


def test_identical_models_have_no_evidence_and_no_error(clustered: tuple[np.ndarray, ...]) -> None:
    # before: ZeroDivisionError, or, with the seeds in another order, the p-value of a ratio of rounding errors
    y, a, _, g = clustered
    p = 1 / (1 + np.exp(-a))
    strata = np.arange(y.size) % 2
    for other in (p, p[::-1]):
        for res in (
            cluster_robust_delta(y, p, other, g),
            cluster_robust_within_delta(y, p, other, strata, g),
            cluster_robust_brier_delta(y, p, other, g),
            cluster_robust_loss_delta(1e6 * p, 1e6 * other, g),
        ):
            assert (res.delta, res.se_iid, res.se_cr1, res.se_cr2) == (0.0, 0.0, 0.0, 0.0)
            assert res.ci() == (0.0, 0.0) and res.p_value == 1.0
            assert res.to_dict()["resolved"] is False


def test_small_differences_are_not_taken_for_rounding() -> None:
    rng = np.random.default_rng(0)
    loss, g = rng.random((2, 60)) * 1e-9, np.repeat(np.arange(6), 10)
    big, small = cluster_robust_loss_delta(1e9 * loss[0], 1e9 * loss[1], g), cluster_robust_loss_delta(*loss, g)
    assert small.se_cr2 == pytest.approx(1e-9 * big.se_cr2) and small.p_value == pytest.approx(big.p_value)


def test_the_same_difference_on_every_case_has_p_zero() -> None:
    # a perfect model against a constant one: the interval (0.5, 0.5) excludes zero, and so does the p-value
    y, g = np.tile([0, 1], 10), np.repeat(np.arange(5), 4)
    res = cluster_robust_delta(y, y.astype(float), np.full(20, 0.5), g)
    assert res.delta == 0.5 and res.se_cr2 == 0.0 and res.p_value == 0.0
