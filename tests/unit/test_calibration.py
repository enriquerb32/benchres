"""Unit tests for the simulated calibration of a test-set design (benchres.calibration)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

from benchres import (
    Scenario,
    calibrate_design,
    cluster_robust_delta,
    default_scenarios,
    rank_auc,
    stratum_base_rates,
)
from benchres import calibration as cal

YEARS = np.repeat(np.arange(19), 28)
STATIONS = np.tile(np.repeat(["a", "b"], 14), 19)


def test_default_scenarios() -> None:
    assert len(default_scenarios()) == 3
    assert len(default_scenarios(stratified=True)) == 4
    assert len(default_scenarios(ordered=True)) == 4
    full = default_scenarios(stratified=True, ordered=True, rho=0.99)
    assert len(full) == 6 and all(sc.rho == 0.99 for sc in full)
    skewed = default_scenarios(stratified=True, ordered=True, rho=0.99, skewed=True)
    assert skewed[:-1] == full and all(sc.tau_margin == sc.skew == 0.0 for sc in full)
    assert skewed[-1].skew == 2.0 and skewed[-1].tau_margin == full[2].tau_specific
    assert full[2].tau_specific == pytest.approx(0.15 * np.sqrt(0.01 / 0.15))
    assert Scenario("x", tau_shared=0.3, tau_specific=0.4).score_sd == pytest.approx(np.sqrt(1.25))
    assert Scenario("x", tau_margin=1.0).score_sd == pytest.approx(np.sqrt(1.25))


@pytest.mark.parametrize(
    "kw",
    [
        {"rho": 1.0},
        {"rho": -0.1},
        {"phi": 1.0},
        {"tau_shared": -0.1},
        {"tau_stratum": -1.0},
        {"tau_margin": -0.1},
        {"skew": 2.0},  # no margin effect to be skewed
        {"tau_margin": 0.1, "skew": 7.0},
        {"tau_margin": 0.1, "skew": float("nan")},
    ],
)
def test_scenario_rejects(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Scenario("bad", **kw)


def test_default_scenarios_rejects_rho() -> None:
    with pytest.raises(ValueError, match="rho"):
        default_scenarios(rho=1.0)


def test_population_auc_is_the_requested_one() -> None:
    # 4,000 independent clusters: the empirical AUCs are those of the population of new clusters
    clusters = np.repeat(np.arange(4000), 10)
    strata = np.tile(np.repeat(["a", "b"], 5), 4000)
    sc = Scenario("all effects", 0.85, 0.5, 0.4, 0.3, 0.5)
    scale = np.sqrt(2) * sc.score_sd
    mu = (scale * norm.ppf(0.75), scale * norm.ppf(0.70))
    for signs in (None, {"a": 1.0, "b": -1.0}):
        design = cal._Design(clusters, 0.4, strata, signs)
        y, (a, b) = design.draw(np.random.default_rng(1), sc, mu)
        assert rank_auc(y, np.vstack([a, b])) == pytest.approx([0.75, 0.70], abs=0.01)


@pytest.mark.parametrize("skew", [0.0, 2.0, -2.0])
def test_population_auc_with_margin_effects(skew: float) -> None:
    clusters = np.repeat(np.arange(20000), 4)
    sc = Scenario("margin", 0.85, 0.3, 0.3, 0.1, 0.0, tau_margin=1.5, skew=skew)
    design = cal._Design(clusters, 0.4, None, None)
    y, (a, b) = design.draw(np.random.default_rng(1), sc, cal._class_means(sc, 0.70, 0.05))
    assert rank_auc(y, np.vstack([a, b])) == pytest.approx([0.75, 0.70], abs=0.01)


def test_skewed_effects_are_standardized() -> None:
    z = np.random.default_rng(0).standard_normal(200_000)
    assert cal._skewed(z, 0.0) is z
    for skew in (0.5, 2.0, -2.0):
        g = cal._skewed(z, skew)
        assert g.mean() == pytest.approx(0.0, abs=0.01) and g.std() == pytest.approx(1.0, abs=0.02)
        assert np.mean(g**3) == pytest.approx(skew, rel=0.05)
        assert np.all(np.diff(g[np.argsort(z)]) >= 0)  # a monotone map keeps the AR(1) order of the clusters
    assert cal._skewed(z, 2.0).min() >= -1.0  # a shifted exponential
    assert cal._class_mean(Scenario("x", tau_margin=1.0, skew=0.01), 0.8, 1.0) == pytest.approx(
        cal._class_mean(Scenario("x", tau_margin=1.0), 0.8, 1.0), abs=1e-3
    )


def test_margin_effect_moves_the_scorers_in_opposite_directions() -> None:
    sc = Scenario("margin only", 0.0, tau_margin=50.0, skew=2.0)
    y, (a, b) = cal._Design(YEARS, 0.5, None, None).draw(np.random.default_rng(0), sc, (0.0, 0.0))
    gap = [[s[y & (u == YEARS)].mean() - s[~y & (u == YEARS)].mean() for u in range(19)] for s in (a, b)]
    assert np.corrcoef(gap)[0, 1] < -0.99


def test_skew_lowers_the_coverage_of_cr2() -> None:
    kw = {"tau_prevalence": 0.3, "tau_shared": 0.3, "tau_margin": 0.4}
    sc = [Scenario("normal", 0.85, **kw), Scenario("skewed", 0.85, **kw, skew=4.0)]
    normal, skewed = calibrate_design(YEARS, 0.4, scenarios=sc, deltas=[0.0], reps=600, random_state=1)
    assert abs(normal.coverage_cr2 - 0.95) < 4 * normal.mc_se
    assert skewed.coverage_cr2 < normal.coverage_cr2 - 0.03
    assert skewed.mean_se_cr2 > 2 * skewed.mean_se_delong


def test_skewed_is_opt_in() -> None:
    kw = {"deltas": [0.0], "reps": 20, "random_state": 2}
    plain, more = calibrate_design(YEARS, 0.4, **kw), calibrate_design(YEARS, 0.4, skewed=True, **kw)
    assert more[: len(plain)] == plain and [r.scenario for r in more[len(plain) :]] == ["skewed cluster effects"]
    assert "favor one scorer in few years" in cal.coverage_table(more, cluster="year")


def test_signs_give_opposite_stratum_effects() -> None:
    sc = Scenario("stratum only", 0.0, tau_stratum=50.0)
    rng = np.random.default_rng(0)
    design = cal._Design(YEARS, 0.5, STATIONS, {"a": 1.0, "b": -1.0})
    _, (a, b) = design.draw(rng, sc, (0.0, 0.0))

    def yearly(s: np.ndarray, station: str) -> np.ndarray:
        return np.array([s[(u == YEARS) & (station == STATIONS)].mean() for u in range(19)])

    assert np.corrcoef(yearly(a, "a"), yearly(a, "b"))[0, 1] < -0.99
    assert abs(np.corrcoef(yearly(a, "a"), yearly(b, "a"))[0, 1]) < 0.7
    free = cal._Design(YEARS, 0.5, STATIONS, None)
    _, (a, _b) = free.draw(rng, sc, (0.0, 0.0))
    assert np.corrcoef(yearly(a, "a"), yearly(a, "b"))[0, 1] > -0.9


def test_ar1_effects() -> None:
    design = cal._Design(np.arange(20000), 0.5, None, None)
    x = design._cluster_effects(np.random.default_rng(0), 0.5, 1)[0]
    assert x.std() == pytest.approx(1.0, abs=0.03)
    assert np.corrcoef(x[1:], x[:-1])[0, 1] == pytest.approx(0.5, abs=0.03)


def test_independent_cases_are_calibrated_and_reproducible() -> None:
    sc = [Scenario("independent")]
    rows = calibrate_design(YEARS, 0.4, scenarios=sc, reps=400, random_state=3)
    assert [r.delta for r in rows] == [0.0, 0.02]
    for r in rows:
        assert abs(r.coverage_cr2 - 0.95) < 4 * r.mc_se and abs(r.coverage_delong - 0.95) < 4 * r.mc_se
        assert r.mean_se_delong == pytest.approx(r.sd_delta, rel=0.15)
        assert 0.5 < r.ratio_q05 < 0.9
        assert r.coverage_cr2_within is None and r.resolved_both is None and r.ratio_q05_within is None
    assert rows[0].wrong_sign_cr2 == rows[0].wrong_sign_delong == 0.0
    # at a zero difference, resolving and not covering are the same event
    assert rows[0].resolved_cr2 == pytest.approx(1 - rows[0].coverage_cr2)
    assert rows[1].resolved_cr2 > rows[0].resolved_cr2
    assert rows == calibrate_design(YEARS, 0.4, scenarios=sc, reps=400, random_state=np.random.default_rng(3))


def test_strong_dependence_breaks_delong_not_cr2() -> None:
    sc = [Scenario("strong", 0.85, 0.3, 0.3, 1.0)]
    r = calibrate_design(YEARS, 0.4, scenarios=sc, deltas=[0.01], reps=300)[0]
    assert r.coverage_delong < r.coverage_cr2 - 0.1 and r.coverage_cr2 > 0.88
    assert r.wrong_sign_delong > r.wrong_sign_cr2
    assert r.mean_se_cr2 > 1.3 * r.mean_se_delong


def test_strata_add_the_within_metric_and_the_joint_rule() -> None:
    rows = calibrate_design(YEARS, 0.4, STATIONS, ordered=True, deltas=[0.0], reps=60)
    assert [r.scenario for r in rows] == [s.name for s in default_scenarios(True, True)]
    for r in rows:
        assert r.coverage_cr2_within is not None and r.coverage_delong_within is not None
        assert r.resolved_both is not None and r.resolved_cr2_within is not None
        assert r.ratio_q05_within is not None and 0.4 < r.ratio_q05_within < 1.2
        assert r.resolved_both <= min(r.resolved_cr2, r.resolved_cr2_within)


def test_coverage_table() -> None:
    rows = calibrate_design(YEARS, 0.4, STATIONS, ordered=True, deltas=[0.0, 0.02], reps=20)
    rows.append(replace(rows[0], scenario="custom", delta=0.0))
    text = cal.coverage_table(rows, cluster="year", strata="stations").splitlines()
    assert text[0].endswith("share of 95%") and text[1].endswith("(target 0.95)")
    assert text[2].split() == ["true", "diff", "0", "true", "diff", "0.02"]
    assert text[3].split() == ["year", "effects", "CR2", "DeLong", "CR2", "DeLong"]
    names = ["none", "shift both scorers", "also favor one scorer", "differ between stations"]
    names += ["AR(1), favor one scorer", "AR(1), differ between stations", "custom"]
    width = len("AR(1), differ between stations") + 2
    assert [line[:width].strip() for line in text[4:]] == names
    first = rows[0]
    assert text[4].split()[1:3] == [f"{first.coverage_cr2:.3f}", f"{first.coverage_delong:.3f}"]
    assert len(text[-1].split()) == 3  # the custom scenario has no cell at 0.02
    assert cal.coverage_table(rows[:2], level=0.9).splitlines()[3].startswith("cluster effects")


def test_draws_agree_with_the_library_interval() -> None:
    design = cal._Design(YEARS, 0.4, None, None)
    sc = Scenario("independent")
    r = calibrate_design(YEARS, 0.4, scenarios=[sc], deltas=[0.0], reps=2, random_state=5)[0]
    rng, est = np.random.default_rng(5), []
    for _ in range(2):
        mu = np.sqrt(2) * norm.ppf(0.70)
        y, (a, b) = design.draw(rng, sc, (mu, mu))
        est.append(cluster_robust_delta(y, a, b, YEARS))
    assert r.mean_se_cr2 == pytest.approx(np.mean([e.se_cr2 for e in est]))
    assert r.sd_delta == pytest.approx(np.std([e.delta for e in est], ddof=1))


def test_rare_classes_are_redrawn_or_refused() -> None:
    small = np.repeat(np.arange(4), 5)
    r = calibrate_design(small, 0.1, scenarios=[Scenario("independent")], deltas=[0.0], reps=20)[0]
    assert r.discarded > 0 and r.reps == 20
    with pytest.raises(ValueError, match="too few"):
        calibrate_design(small, 1e-4, scenarios=[Scenario("independent")], deltas=[0.0], reps=20)
    # one case per stratum can never hold both classes
    with pytest.raises(ValueError, match="too few"):
        calibrate_design(small, 0.5, np.arange(20), scenarios=[Scenario("independent")], deltas=[0.0], reps=2)


def test_stratum_base_rates() -> None:
    y = np.array([0, 1, 1, 0, 0, 1])
    st = np.array(["a", "a", "a", "b", "b", "b"])
    assert stratum_base_rates(y, st) == pytest.approx([2 / 3] * 3 + [1 / 3] * 3)
    with pytest.raises(ValueError, match="both classes"):
        stratum_base_rates([0, 1, 1, 1], ["a", "a", "b", "b"])
    with pytest.raises(ValueError, match="shape"):
        stratum_base_rates(y, st[:3])


def test_input_errors() -> None:
    with pytest.raises(ValueError, match="prevalence"):
        calibrate_design(YEARS, 1.2)
    with pytest.raises(ValueError, match="prevalence"):
        calibrate_design(YEARS, np.full(3, 0.4))
    with pytest.raises(ValueError, match="strata must have shape"):
        calibrate_design(YEARS, 0.4, STATIONS[:5])
    with pytest.raises(ValueError, match="needs strata"):
        calibrate_design(YEARS, 0.4, stratum_signs={"a": 1.0})
    with pytest.raises(ValueError, match="needs strata"):
        calibrate_design(YEARS, 0.4, scenarios=[Scenario("s", tau_stratum=0.2)])
    with pytest.raises(KeyError, match="lacks"):
        calibrate_design(YEARS, 0.4, STATIONS, stratum_signs={"a": 1.0})
    with pytest.raises(ValueError, match="must be"):
        calibrate_design(YEARS, 0.4, STATIONS, stratum_signs={"a": 1.0, "b": 0.5})
    with pytest.raises(ValueError, match="auc"):
        calibrate_design(YEARS, 0.4, auc=0.99, deltas=[0.02])
    with pytest.raises(ValueError, match="reps"):
        calibrate_design(YEARS, 0.4, reps=1)
