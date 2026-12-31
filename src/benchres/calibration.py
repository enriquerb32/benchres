"""Simulated calibration of the intervals on the design of a test set (item 3 of the protocol).

The coverage of an interval depends on the layout of the test set: how many clusters there are, how unequal they
are, how many cases are positive and how the cases of a cluster depend on one another. :func:`calibrate_design`
simulates test sets with the layout of the study and two synthetic scorers whose AUC difference is known, and returns
how often the CR2 and DeLong intervals contain it. No fitted model is used, so the check can be made before training.

Mechanism, per replication, for case ``i`` in cluster ``u`` and stratum ``s`` and scorer ``k``::

    y_i     ~ Bernoulli(logit^-1(logit(prevalence_i) + tau_prevalence a_u))
    S_{k,i} = mu_k y_i + e_{k,i} + tau_shared w_u + tau_specific v_{k,u} + tau_stratum h_{k,u,s}
              + sign_k tau_margin (y_i - 1/2) g_u,    sign_A = +1, sign_B = -1

All effects but ``g`` are standard normal; ``e_A`` and ``e_B`` have correlation ``rho``; cluster effects follow an AR(1)
process with coefficient ``phi`` over the sorted cluster labels. ``g`` widens the margin between the classes for one
scorer and narrows it for the other. It has mean 0, variance 1 and skewness ``skew``: a standardized gamma variable
(exponential at 2), normal at 0. With a positive skew, scorer ``A`` gains much in a few clusters and loses a little in
the others. The two scorers share one ``g`` because the skewness of two independent draws would cancel in their
difference.

A positive and a negative of a population of new, independent clusters come from different clusters, so without skew the
AUC of scorer ``k`` is ``Phi(mu_k / sqrt(2 (1 + tau_shared^2 + tau_specific^2 + tau_stratum^2 + tau_margin^2 / 4)))``,
pooled and within strata; with skew it is an integral over the sum of two independent ``g``. ``mu_k`` is set so that the
AUC equals the requested value.

The result says whether an interval is calibrated *under the simulated scenarios*. It does not show that the
dependence of real models has that form, and it is a check of designs with one grouping: cases in several crossed
groupings (e.g. patients by hospital and by device) need another estimator.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import expit, gammaincinv, logit, ndtr
from scipy.stats import norm

from benchres._io import dump_json
from benchres._validation import as_clusters, as_groups, as_labels, check_open_unit
from benchres.resampling import (
    ClusterRobustResult,
    RandomState,
    _rng,
    cluster_robust_delta,
    cluster_robust_within_delta,
)

_RHO_REF = 0.85
_MAX_DISCARDED = 10  # give up when fewer than one replication in this many is usable
_MAX_SKEW = 6.0  # beyond it a gamma effect is almost constant in nearly every cluster
_QUANTILES = (np.arange(20_000) + 0.5) / 20_000  # midpoint rule for the AUC under skewed effects


@dataclass(frozen=True)
class Scenario:
    """Dependence between the cases of a cluster (see the module docstring); all effects are zero by default.

    ``skew`` is the skewness of the margin effect, so it needs ``tau_margin > 0``.
    """

    name: str
    rho: float = _RHO_REF
    tau_prevalence: float = 0.0
    tau_shared: float = 0.0
    tau_specific: float = 0.0
    tau_stratum: float = 0.0
    phi: float = 0.0
    tau_margin: float = 0.0
    skew: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.rho < 1.0:
            raise ValueError(f"rho must be in [0, 1), got {self.rho}")
        if not -1.0 < self.phi < 1.0:
            raise ValueError(f"phi must be in (-1, 1), got {self.phi}")
        if min(self.tau_prevalence, self.tau_shared, self.tau_specific, self.tau_stratum, self.tau_margin) < 0:
            raise ValueError("standard deviations must not be negative")
        if not abs(self.skew) <= _MAX_SKEW:
            raise ValueError(f"skew must be in [-{_MAX_SKEW:g}, {_MAX_SKEW:g}], got {self.skew}")
        if self.skew != 0.0 and self.tau_margin == 0.0:
            raise ValueError("skew is the skewness of the margin effect: it needs tau_margin > 0")

    @property
    def score_sd(self) -> float:
        """Standard deviation of a score of one class over new clusters."""
        shifts = self.tau_shared**2 + self.tau_specific**2 + self.tau_stratum**2
        return float(np.sqrt(1.0 + shifts + self.tau_margin**2 / 4.0))


def _skewed(z: NDArray[np.float64], skew: float) -> NDArray[np.float64]:
    """Map standard normal values to a standardized gamma variable with this skewness (mirrored if negative)."""
    if skew == 0.0:
        return z
    side, shape = np.sign(skew), 4.0 / skew**2
    out: NDArray[np.float64] = side * (gammaincinv(shape, ndtr(side * z)) - shape) / np.sqrt(shape)
    return out


def _class_mean(sc: Scenario, auc: float, sign: float) -> float:
    """``mu_k`` that gives a scorer this AUC over new clusters; ``sign`` is that of its margin effect."""
    if sc.skew == 0.0:
        return float(np.sqrt(2.0)) * sc.score_sd * float(norm.ppf(auc))
    # the margins of the positive's and the negative's clusters add up: the sum of two gammas is a gamma
    side, shape = float(np.sign(sc.skew)), 4.0 / sc.skew**2
    total = side * (gammaincinv(2.0 * shape, _QUANTILES) - 2.0 * shape) / np.sqrt(shape)
    shift = sign * sc.tau_margin / 2.0 * total
    sd = float(np.sqrt(2.0 * (sc.score_sd**2 - sc.tau_margin**2 / 4.0)))
    bound = sd * (abs(float(norm.ppf(auc))) + 1.0) + float(np.abs(shift).max())
    return float(brentq(lambda mu: float(ndtr((mu + shift) / sd).mean()) - auc, -bound, bound, xtol=1e-12))


def _class_means(sc: Scenario, auc: float, delta: float) -> tuple[float, float]:
    """``(mu_A, mu_B)`` for AUCs of ``auc + delta`` and ``auc``."""
    return _class_mean(sc, auc + delta, 1.0), _class_mean(sc, auc, -1.0)


def default_scenarios(
    stratified: bool = False, ordered: bool = False, rho: float = _RHO_REF, skewed: bool = False
) -> list[Scenario]:
    """Scenarios of the paper's calibration: from independent cases to the one that defeats every interval.

    Parameters
    ----------
    stratified:
        Add cluster x stratum effects (clusters that are anomalous in some strata only).
    ordered:
        The sorted cluster labels are consecutive in time (or space): add AR(1) dependence between clusters.
    rho:
        Correlation between the two scorers. Scorer-specific effects are scaled by ``sqrt((1 - rho) / 0.15)``, which
        keeps the balance between dependent and independent noise in the difference.
    skewed:
        Add an effect that favors one scorer in a few clusters only (``tau_margin`` 0.15, scaled as above, with the
        skewness of an exponential variable). CR2 then misses mostly on one side; the loss of coverage is small at this
        strength and grows with ``tau_margin``, so pass a :class:`Scenario` whose cluster/iid ratio is plausible.
    """
    if not 0.0 <= rho < 1.0:
        raise ValueError(f"rho must be in [0, 1), got {rho}")
    f = float(np.sqrt((1.0 - rho) / (1.0 - _RHO_REF)))
    tm, tc = 0.15 * f, 0.25 * f
    out = [
        Scenario("independent", rho),
        Scenario("shared cluster effects", rho, 0.3, 0.3),
        Scenario("scorer-specific effects", rho, 0.3, 0.3, tm),
    ]
    if stratified:
        out.append(Scenario("cluster x stratum effects", rho, 0.3, 0.3, 0.0, tc))
    if ordered:
        out.append(Scenario("AR(1), scorer-specific", rho, 0.3, 0.3, tm, 0.0, 0.5))
    if stratified and ordered:
        out.append(Scenario("AR(1), cluster x stratum", rho, 0.3, 0.3, tm, tc, 0.5))
    if skewed:
        out.append(Scenario("skewed cluster effects", rho, 0.3, 0.3, tau_margin=tm, skew=2.0))
    return out


@dataclass(frozen=True)
class CalibrationRow:
    """Calibration of the intervals in one scenario at one true difference.

    ``coverage_*`` is the share of simulated test sets whose interval contains the true difference, with Monte Carlo
    standard error ``mc_se`` if the nominal level holds; ``resolved_*`` the share whose interval excludes zero (a
    false-positive rate at ``delta = 0``, the power otherwise); ``wrong_sign_*`` the share that excludes zero on the
    wrong side (zero at ``delta = 0``, where no side is right). ``ratio_q05`` is the 5th percentile of the cluster/iid
    ratio (CR1 over DeLong); with independent cases it is the trigger of the DeLong-floor check. The last five
    fields concern the within-stratum AUC and the rule that needs both metrics to exclude zero with the same sign;
    they are ``None`` without strata.
    """

    scenario: str
    delta: float
    reps: int
    discarded: int
    mc_se: float
    coverage_cr2: float
    coverage_delong: float
    resolved_cr2: float
    resolved_delong: float
    wrong_sign_cr2: float
    wrong_sign_delong: float
    sd_delta: float
    mean_se_cr2: float
    mean_se_delong: float
    ratio_q05: float
    coverage_cr2_within: float | None = None
    coverage_delong_within: float | None = None
    resolved_cr2_within: float | None = None
    resolved_both: float | None = None
    ratio_q05_within: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """All fields as a dictionary."""
        return asdict(self)

    def to_json(self, path: str | os.PathLike[str] | None = None) -> str:
        """:meth:`to_dict` as JSON; also written to ``path`` if given."""
        return dump_json(self.to_dict(), path)


def stratum_base_rates(y: ArrayLike, strata: ArrayLike) -> NDArray[np.float64]:
    """Return the base rate of each case's stratum, to pass as ``prevalence``; every stratum needs both classes."""
    labels = as_labels(y)
    st = as_groups(strata, labels.size, "strata")
    _, inv = np.unique(st, return_inverse=True)
    rates: NDArray[np.float64] = np.bincount(inv, weights=labels) / np.bincount(inv)
    if np.any((rates <= 0.0) | (rates >= 1.0)):
        raise ValueError("every stratum needs cases of both classes")
    return rates[inv]


class _Design:
    """Layout of the test set that every replication shares."""

    def __init__(
        self,
        clusters: ArrayLike,
        prevalence: ArrayLike,
        strata: ArrayLike | None,
        stratum_signs: Mapping[str, float] | None,
    ) -> None:
        self.clusters = as_clusters(clusters, np.asarray(clusters).size)
        self.n = int(self.clusters.size)
        names, self.u = np.unique(self.clusters, return_inverse=True)
        self.k = int(names.size)
        p = np.asarray(prevalence, dtype=np.float64)
        if p.ndim == 0:
            p = np.full(self.n, float(p))
        if p.shape != (self.n,) or not np.all((p > 0.0) & (p < 1.0)):
            raise ValueError(f"prevalence must be a number or an array of shape ({self.n},) with values in (0, 1)")
        self.base = logit(p)
        self.strata: NDArray[np.generic] | None = None
        self.s = np.zeros(self.n, dtype=np.intp)
        self.n_strata = 1
        self.sign: NDArray[np.float64] | None = None
        if strata is not None:
            self.strata = as_groups(strata, self.n, "strata")
            labels, self.s = np.unique(self.strata, return_inverse=True)
            self.n_strata = int(labels.size)
            if stratum_signs is not None:
                missing = sorted(str(x) for x in labels if str(x) not in stratum_signs)
                if missing:
                    raise KeyError(f"stratum_signs lacks {missing}")
                self.sign = np.array([float(stratum_signs[str(x)]) for x in labels])[self.s]
                if np.any(np.abs(self.sign) != 1.0):
                    raise ValueError("stratum_signs must be +1 or -1")
        elif stratum_signs is not None:
            raise ValueError("stratum_signs needs strata")

    def _cluster_effects(self, rng: np.random.Generator, phi: float, size: int) -> NDArray[np.float64]:
        x: NDArray[np.float64] = rng.standard_normal((size, self.k))
        for j in range(1, self.k):
            x[:, j] = phi * x[:, j - 1] + np.sqrt(1.0 - phi**2) * x[:, j]
        return x

    def draw(
        self, rng: np.random.Generator, sc: Scenario, mu: tuple[float, float]
    ) -> tuple[NDArray[np.bool_], list[NDArray[np.float64]]]:
        """Labels and the scores of the two scorers of one simulated test set."""
        # with signs, one draw per scorer and cluster enters the strata with opposite signs; else one per stratum
        per_scorer = 1 if self.sign is not None else self.n_strata
        # the margin effect takes a row of its own at the end, so scenarios without it draw the same numbers as before
        fx = self._cluster_effects(rng, sc.phi, 4 + 2 * per_scorer + int(sc.tau_margin > 0))
        y: NDArray[np.bool_] = rng.random(self.n) < expit(self.base + sc.tau_prevalence * fx[0, self.u])
        z = rng.standard_normal(self.n)
        margin = sc.tau_margin * (y - 0.5) * _skewed(fx[-1], sc.skew)[self.u] if sc.tau_margin > 0 else 0.0
        scores = []
        for k in range(2):
            e = np.sqrt(sc.rho) * z + np.sqrt(1.0 - sc.rho) * rng.standard_normal(self.n)
            h = fx[4 + k * per_scorer :]
            strat = self.sign * h[0, self.u] if self.sign is not None else h[self.s, self.u]
            scores.append(
                mu[k] * y
                + e
                + sc.tau_shared * fx[1, self.u]
                + sc.tau_specific * fx[2 + k, self.u]
                + sc.tau_stratum * strat
                + (margin if k == 0 else -margin)
            )
        return y, scores

    def usable(self, y: NDArray[np.bool_]) -> bool:
        """At least two cases of each class and, with strata, both classes in every stratum."""
        n_pos = int(y.sum())
        if min(n_pos, self.n - n_pos) < 2:
            return False
        pos = np.bincount(self.s, weights=y, minlength=self.n_strata)
        size = np.bincount(self.s, minlength=self.n_strata)
        return bool(np.all((pos > 0) & (pos < size)))


class _Tally:
    """Running counts of one interval against the true difference."""

    def __init__(self, delta: float) -> None:
        self.delta = delta
        self.cover: list[bool] = []
        self.side: list[int] = []

    def add(self, lo: float, hi: float) -> None:
        self.cover.append(lo <= self.delta <= hi)
        self.side.append(int(lo > 0) - int(hi < 0))

    @property
    def coverage(self) -> float:
        return float(np.mean(self.cover))

    @property
    def resolved(self) -> float:
        return float(np.mean(np.array(self.side) != 0))

    @property
    def wrong_sign(self) -> float:
        return float(np.mean(np.array(self.side) * np.sign(self.delta) < 0))


def _iid_interval(r: ClusterRobustResult, z: float) -> tuple[float, float]:
    return r.delta - z * r.se_iid, r.delta + z * r.se_iid


def _run_cell(
    design: _Design, sc: Scenario, auc: float, delta: float, reps: int, level: float, rng: np.random.Generator
) -> CalibrationRow:
    mu = _class_means(sc, auc, delta)
    z = float(norm.ppf(0.5 + level / 2.0))
    cr2, iid, cr2_w, iid_w = (_Tally(delta) for _ in range(4))
    pooled: list[ClusterRobustResult] = []
    within: list[ClusterRobustResult] = []
    discarded = 0
    while len(pooled) < reps:
        y, (a, b) = design.draw(rng, sc, mu)
        if not design.usable(y):
            discarded += 1
            if discarded > _MAX_DISCARDED * reps:
                raise ValueError("too few simulated test sets have both classes (in every stratum)")
            continue
        r = cluster_robust_delta(y, a, b, design.clusters)
        pooled.append(r)
        cr2.add(*r.ci(level))
        iid.add(*_iid_interval(r, z))
        if design.strata is not None:
            w = cluster_robust_within_delta(y, a, b, design.strata, design.clusters)
            within.append(w)
            cr2_w.add(*w.ci(level))
            iid_w.add(*_iid_interval(w, z))
    with_strata = design.strata is not None
    both = np.array(cr2.side) * np.array(cr2_w.side) > 0 if with_strata else None
    return CalibrationRow(
        scenario=sc.name,
        delta=delta,
        reps=reps,
        discarded=discarded,
        mc_se=float(np.sqrt(level * (1.0 - level) / reps)),
        coverage_cr2=cr2.coverage,
        coverage_delong=iid.coverage,
        resolved_cr2=cr2.resolved,
        resolved_delong=iid.resolved,
        wrong_sign_cr2=cr2.wrong_sign,
        wrong_sign_delong=iid.wrong_sign,
        sd_delta=float(np.std([r.delta for r in pooled], ddof=1)),
        mean_se_cr2=float(np.mean([r.se_cr2 for r in pooled])),
        mean_se_delong=float(np.mean([r.se_iid for r in pooled])),
        ratio_q05=float(np.quantile([r.se_cr1 / r.se_iid for r in pooled], 0.05)),
        coverage_cr2_within=cr2_w.coverage if with_strata else None,
        coverage_delong_within=iid_w.coverage if with_strata else None,
        resolved_cr2_within=cr2_w.resolved if with_strata else None,
        resolved_both=None if both is None else float(both.mean()),
        ratio_q05_within=float(np.quantile([r.se_cr1 / r.se_iid for r in within], 0.05)) if with_strata else None,
    )


def calibrate_design(
    clusters: ArrayLike,
    prevalence: ArrayLike,
    strata: ArrayLike | None = None,
    *,
    scenarios: Iterable[Scenario] | None = None,
    auc: float = 0.70,
    deltas: Iterable[float] = (0.0, 0.02),
    ordered: bool = False,
    skewed: bool = False,
    stratum_signs: Mapping[str, float] | None = None,
    reps: int = 1000,
    level: float = 0.95,
    random_state: RandomState = 0,
) -> list[CalibrationRow]:
    """Coverage of the CR2 and DeLong intervals on simulated test sets with the layout of the study.

    Parameters
    ----------
    clusters:
        Cluster label of every test case, e.g. its year. It fixes the number and the sizes of the clusters.
    prevalence:
        Expected share of positives: one number, or one per case (see :func:`stratum_base_rates`).
    strata:
        Optional stratum of every case, e.g. its station. Adds cluster x stratum effects to the default scenarios,
        and the within-stratum AUC and the two-metric rule to the results.
    scenarios:
        Dependence scenarios; by default :func:`default_scenarios`.
    auc, deltas:
        AUC of scorer ``B`` for new clusters and the true differences ``A - B`` to simulate.
    ordered:
        Whether the sorted cluster labels are consecutive (adds AR(1) scenarios to the default ones).
    skewed:
        Add to the default scenarios an effect that favors one scorer in a few clusters only.
    stratum_signs:
        Optional ``+1``/``-1`` per stratum (keyed by ``str(stratum)``): the stratum effect of a scorer is then one draw
        per cluster with these signs, so that strata move in opposite directions, instead of one draw per stratum.
    reps:
        Simulated test sets per scenario and difference. Those with a single class (in a stratum) are redrawn.
    level:
        Nominal level of the intervals.

    Returns
    -------
    list of CalibrationRow
        One row per scenario and difference. Compare ``coverage_cr2`` with ``level +/- 2 mc_se``.
    """
    check_open_unit(auc, "auc")
    check_open_unit(level, "level")
    if reps < 2:
        raise ValueError(f"reps must be at least 2, got {reps}")
    design = _Design(clusters, prevalence, strata, stratum_signs)
    todo = default_scenarios(strata is not None, ordered, skewed=skewed) if scenarios is None else list(scenarios)
    grid = list(deltas)
    for d in grid:
        check_open_unit(auc + d, "auc + delta")
    if strata is None and any(sc.tau_stratum > 0 for sc in todo):
        raise ValueError("a scenario with tau_stratum > 0 needs strata")
    rng = _rng(random_state)
    return [_run_cell(design, sc, auc, d, reps, level, rng) for sc in todo for d in grid]


def coverage_table(
    rows: Iterable[CalibrationRow], level: float = 0.95, cluster: str = "cluster", strata: str = "strata"
) -> str:
    """Readable table of :func:`calibrate_design`: one row per scenario, the CR2 and DeLong coverage per difference.

    ``cluster`` (singular) and ``strata`` (plural) name the grouping and the strata in the labels, e.g. ``"year"`` and
    ``"stations"``. The default scenarios are described by what their cluster effects do; others keep their names.
    """
    labels = {
        "independent": "none",
        "shared cluster effects": "shift both scorers",
        "scorer-specific effects": "also favor one scorer",
        "cluster x stratum effects": f"differ between {strata}",
        "AR(1), scorer-specific": "AR(1), favor one scorer",
        "AR(1), cluster x stratum": f"AR(1), differ between {strata}",
        "skewed cluster effects": f"favor one scorer in few {cluster}s",
    }
    cells: dict[str, dict[float, CalibrationRow]] = {}
    for r in rows:
        cells.setdefault(labels.get(r.scenario, r.scenario), {})[r.delta] = r
    deltas = sorted({d for by_delta in cells.values() for d in by_delta})
    width = max([len(f"{cluster} effects"), *map(len, cells)]) + 2
    out = [
        f"Two simulated scorers on test sets like this one: share of {level:.0%}",
        f"intervals that contain their true difference (target {level:.2f})",
        " " * width + "".join(f"{f'true diff {d:g}':>16}" for d in deltas),
        f"{cluster + ' effects':{width}}" + f"{'CR2':>9}{'DeLong':>7}" * len(deltas),
    ]
    for name, by_delta in cells.items():
        row = "".join(
            f"{by_delta[d].coverage_cr2:9.3f}{by_delta[d].coverage_delong:7.3f}" if d in by_delta else " " * 16
            for d in deltas
        )
        out.append(f"{name:{width}}{row}")
    return "\n".join(out)
