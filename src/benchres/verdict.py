"""Plain-language verdicts for paired model comparisons.

:func:`decide` turns the primary results of a declared family of comparisons into one verdict per comparison: a
single outcome, the reasons for it in plain words and, when it is inconclusive, how many clusters a test set would
need. The statistics are those of the paper and of :func:`benchres.decision.joint_holm`; what changes is how the
decision is stated.

Outcomes, checked in this order:

1. ``"better"``: on every co-primary metric the ``1 - alpha`` interval excludes zero in favour of the same model,
   and the joint p-value passes Holm within the family;
2. with a ``margin`` ``m``, ``"equivalent"``: every ``1 - 2 alpha`` interval lies within ``(-m, m)`` (two one-sided
   tests);
3. only when ``non_inferiority=True`` is declared as well, ``"not worse"``: for one of the two models, every
   ``1 - 2 alpha`` interval excludes a loss larger than ``m``;
4. otherwise ``"inconclusive"``, with its cause: the multiplicity correction, metrics that do not agree, or
   intervals that include zero (and the resolution of the test set).

Each verdict also carries the labels of the reporting protocol, so that it can be read against a paper's tables:
``before_holm`` is ``"resolved"`` (every interval excludes zero in favour of the same model), ``"metric-dependent"``
(some intervals exclude zero, but not all in favour of the same model) or ``"not resolved"``, as in
:func:`benchres.decision.joint_holm`; ``after_holm`` is ``"resolved"`` exactly when the outcome is ``"better"``.
A comparison outside the declared family (``declared=False``) is reported before Holm only: its ``after_holm`` is
``"not applied"`` and it has no Holm-adjusted p-value.
The outcome adds nothing to these tests; it states them, and the margin-based ones, in words.

Equivalence and non-inferiority are not adjusted for multiplicity. Qualifiers never change the outcome: an interval
with the seed variance that includes zero limits a ``"better"`` verdict to the trained models; a simulated coverage
below ``coverage_floor`` on the test design (see :func:`benchres.calibrate_design`) marks the verdict exploratory; and
sensitivity variants (for example blocks of consecutive clusters) say whether it is robust.

Metrics where a lower value is better (Brier score, log-loss, any mean loss) are declared in ``lower_is_better``, so
that "in favour of the same model" is judged after orienting every metric.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from benchres.decision import holm, joint_p_value
from benchres.power import mde_t
from benchres.resampling import ClusterRobustResult

__all__ = ["LABELS", "NOT_APPLIED", "OUTCOMES", "MetricEvidence", "Verdict", "clusters_needed", "decide", "explain"]

Pair = tuple[str, str]
Results = Mapping[str, ClusterRobustResult]

OUTCOMES = ("better", "equivalent", "not worse", "inconclusive")
LABELS = ("resolved", "metric-dependent", "not resolved")
"""Verdict labels of the reporting protocol."""
NOT_APPLIED = "not applied"
"""``after_holm`` of a comparison outside the declared family, which is reported before Holm only."""
MAX_CLUSTERS = 10_000
"""Largest number of clusters :func:`clusters_needed` searches."""


@dataclass(frozen=True)
class MetricEvidence:
    """One co-primary metric of a comparison ``A - B``, as estimated (not reoriented).

    ``favors`` names the model that the ``1 - alpha`` interval favours, or is ``None`` if the interval includes zero.
    ``mde`` is ``None`` when the standard error is zero, as for two models that do not differ on any test case.
    """

    metric: str
    delta: float
    ci: tuple[float, float]
    p_value: float
    mde: float | None
    lower_is_better: bool
    favors: str | None


@dataclass(frozen=True)
class Verdict:
    """Verdict on one comparison ``A - B``.

    ``outcome`` is one of :data:`OUTCOMES`. ``winner`` is the better model for ``"better"``, the model that is not
    worse for ``"not worse"`` and ``None`` otherwise. ``before_holm`` and ``after_holm`` are the protocol's labels
    (:data:`LABELS`; ``after_holm`` is never ``"metric-dependent"``). For a comparison outside the declared family
    ``after_holm`` is :data:`NOT_APPLIED` and ``p_holm`` is ``None``. ``codes`` are machine-readable tags of the
    reasons. ``trained_models_only`` is ``None`` unless the outcome is ``"better"`` and seed results were given.
    ``robust`` is ``(variants with the same verdict, variants)`` when sensitivity variants were given.
    """

    a: str
    b: str
    outcome: str
    winner: str | None
    headline: str
    reasons: tuple[str, ...]
    codes: tuple[str, ...]
    metrics: tuple[MetricEvidence, ...]
    p_joint: float
    p_holm: float | None
    family_size: int
    before_holm: str = "not resolved"
    after_holm: str = "not resolved"
    exploratory: bool = False
    trained_models_only: bool | None = None
    clusters_needed: int | None = None
    robust: tuple[int, int] | None = None

    @property
    def label(self) -> str:
        """The protocol's labels in one line, such as ``"metric-dependent before Holm, not resolved after Holm"``."""
        if self.after_holm == NOT_APPLIED:
            return f"{self.before_holm} before Holm; outside the declared family, so Holm is not applied"
        return f"{self.before_holm} before Holm, {self.after_holm} after Holm"

    def __str__(self) -> str:
        return "\n".join(
            [f"{self.a} vs {self.b}: {self.headline}", f"  protocol: {self.label}", *(f"  - {r}" for r in self.reasons)]
        )


def clusters_needed(
    se: float,
    df: float,
    n_clusters: int,
    target: float,
    alpha: float = 0.05,
    power: float = 0.80,
    max_clusters: int = MAX_CLUSTERS,
) -> int | None:
    """Smallest number of clusters at which the MDE of a CR2 decision falls to ``target``.

    Assumes added clusters that are independent and like the observed ones: the standard error scales as
    ``sqrt(n_clusters / k)`` and the degrees of freedom as ``df (k - 1) / (n_clusters - 1)``. This is planning
    arithmetic for one metric, not a simulation. Returns ``None`` if more than ``max_clusters`` would be needed.

    >>> clusters_needed(se=0.00917, df=15.9, n_clusters=19, target=0.02)
    34
    """
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2")
    if se <= 0 or target <= 0 or df <= 0:
        raise ValueError("se, df and target must be positive")
    if max_clusters < 2:
        raise ValueError("max_clusters must be at least 2")

    def mde_at(k: int) -> float:
        return mde_t(se * math.sqrt(n_clusters / k), df * (k - 1) / (n_clusters - 1), alpha, power)

    if mde_at(max_clusters) > target:
        return None
    lo, hi = 2, max_clusters
    while lo < hi:
        mid = (lo + hi) // 2
        if mde_at(mid) <= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


@dataclass(frozen=True)
class _Assessment:
    """A comparison with every metric oriented so that a positive value favours ``A``."""

    names: tuple[str, ...]
    gains: tuple[float, ...]
    ci: tuple[tuple[float, float], ...]
    ci_margin: tuple[tuple[float, float], ...]
    excludes: tuple[int, ...]
    p_joint: float

    @property
    def direction(self) -> int:
        """+1 or -1 if every interval excludes zero in favour of the same model, 0 otherwise."""
        signs = set(self.excludes)
        return self.excludes[0] if len(signs) == 1 and 0 not in signs else 0


def _oriented(lo: float, hi: float, o: float) -> tuple[float, float]:
    a, b = o * lo, o * hi
    return (a, b) if a <= b else (b, a)


def _assess(results: Results, lower: Collection[str], alpha: float) -> _Assessment:
    names, gains, ci, cim, exc = [], [], [], [], []
    for name, r in results.items():
        o = -1.0 if name in lower else 1.0
        lo, hi = _oriented(*r.ci(1 - alpha), o)
        names.append(name)
        gains.append(o * r.delta)
        ci.append((lo, hi))
        cim.append(_oriented(*r.ci(1 - 2 * alpha), o))
        exc.append(1 if lo > 0 else -1 if hi < 0 else 0)
    p_joint = joint_p_value(list(results.values()), [name in lower for name in results])
    return _Assessment(tuple(names), tuple(gains), tuple(ci), tuple(cim), tuple(exc), p_joint)


def _outcome(
    ass: _Assessment, p_holm: float, alpha: float, margins: Mapping[str, float] | None, non_inferiority: bool
) -> tuple[str, int]:
    """Outcome and side: +1 for ``A``, -1 for ``B``, 0 for neither."""
    if ass.direction and p_holm < alpha:
        return "better", ass.direction
    if margins is not None:
        ci_m = [(lo, hi, margins[n]) for n, (lo, hi) in zip(ass.names, ass.ci_margin, strict=True)]
        if all(-m < lo and hi < m for lo, hi, m in ci_m):
            return "equivalent", 0
        if non_inferiority and all(lo > -m for lo, _, m in ci_m):
            return "not worse", 1
        if non_inferiority and all(hi < m for _, hi, m in ci_m):
            return "not worse", -1
    return "inconclusive", 0


def _before_holm(ass: _Assessment) -> str:
    """Return the protocol's label before Holm, as in :func:`benchres.decision.joint_holm`."""
    if ass.direction:
        return "resolved"
    return "metric-dependent" if any(ass.excludes) else "not resolved"


@dataclass(frozen=True)
class _Evaluated:
    ass: _Assessment
    p_holm: float
    threshold: float
    outcome: str
    side: int


def _evaluate(
    family: Mapping[Pair, Results],
    lower: Collection[str],
    alpha: float,
    margins: Mapping[str, float] | None,
    non_inferiority: bool,
) -> dict[Pair, _Evaluated]:
    pairs = list(family)
    ass = [_assess(family[p], lower, alpha) for p in pairs]
    pj = [x.p_joint for x in ass]
    adj = holm(pj)
    order = sorted(range(len(pairs)), key=lambda i: pj[i])
    m = len(pairs)
    out: dict[Pair, _Evaluated] = {}
    for rank, i in enumerate(order):
        outcome, side = _outcome(ass[i], adj[i], alpha, margins, non_inferiority)
        out[pairs[i]] = _Evaluated(ass[i], adj[i], alpha / (m - rank), outcome, side)
    return out


def _fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _check_metrics(name: str, mapping: Mapping[Pair, Results], metrics: frozenset[str]) -> None:
    for pair, res in mapping.items():
        if frozenset(res) != metrics:
            raise ValueError(f"{name} {pair}: expected the metrics {sorted(metrics)}, got {sorted(res)}")


def _per_metric(
    name: str, value: float | Mapping[str, float] | None, metrics: frozenset[str]
) -> dict[str, float] | None:
    """One positive number per metric, from one number for all or a ``{metric: number}`` mapping."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        if set(value) != set(metrics):
            raise ValueError(f"{name} must name every metric: expected {sorted(metrics)}, got {sorted(value)}")
        out = {k: float(v) for k, v in value.items()}
    else:
        out = dict.fromkeys(metrics, float(value))
    if min(out.values()) <= 0:
        raise ValueError(f"{name} must be positive")
    return out


def _size_text(values: Mapping[str, float], order: list[str]) -> str:
    """Describe a planning target: ``"a true difference of 0.02"``, or one value per metric."""
    if len(set(values.values())) == 1:
        return f"a true difference of {next(iter(values.values())):g}"
    return "true differences of " + ", ".join(f"{values[k]:g} ({k})" for k in order)


def decide(
    family: Mapping[Pair, Results],
    *,
    margin: float | Mapping[str, float] | None = None,
    non_inferiority: bool = False,
    declared: bool = True,
    plan_for: float | Mapping[str, float] | None = None,
    lower_is_better: Collection[str] = (),
    alpha: float = 0.05,
    power: float = 0.80,
    n_clusters: int | None = None,
    with_seeds: Mapping[Pair, Results] | None = None,
    design_coverage: float | None = None,
    coverage_floor: float = 0.93,
    variants: Mapping[str, Mapping[Pair, Results]] | None = None,
) -> dict[Pair, Verdict]:
    """One verdict per comparison of a declared family, with its reasons.

    Parameters
    ----------
    family
        Maps each comparison ``(A, B)`` to its co-primary results, ``{metric name: result for A - B}``, with the
        same metrics for every comparison. Holm is applied within this family.
    margin
        Practically negligible difference, fixed before the results are seen (protocol item 9); a margin chosen
        afterwards makes ``"equivalent"`` post hoc. One number for every metric, or ``{metric: margin}`` when the
        metrics have different scales (an AUC and a Brier score). Enables ``"equivalent"`` and says whether a
        resolved gain is relevant.
    non_inferiority
        Also test whether one model is ``"not worse"`` than the other by more than the margin. A separate claim
        from equivalence, so it is made only when the plan declared it; needs ``margin``.
    declared
        ``False`` for a comparison outside the declared family. Pass it alone: it is reported before Holm only, with
        ``after_holm`` equal to ``"not applied"``.
    plan_for
        True difference to plan the test set for, one number or ``{metric: value}``, fixed in advance. With
        ``n_clusters``, an inconclusive or not-worse verdict says how many clusters would give ``power`` for it.
        Defaults to the margin; without either, no number of clusters is given: planning for the observed
        difference would be post hoc power.
    lower_is_better
        Names of the metrics where a lower value is better (losses).
    alpha, power
        Level of the decision and power used for the MDE and the clusters needed.
    n_clusters
        Clusters of the test set; with ``plan_for`` or ``margin``, enables the number of clusters needed.
    with_seeds
        Results with the seed variance added (:func:`benchres.with_seed_variance`), same keys and metrics.
    design_coverage
        Lowest simulated coverage of the ``1 - alpha`` interval on this test design under the dependence you
        consider plausible (:func:`benchres.calibrate_design`). Below ``coverage_floor`` the verdict is exploratory.
    variants
        Sensitivity analyses: ``{name: family}`` recomputed under another choice, such as blocks of consecutive
        clusters, with the same comparisons and metrics.

    >>> from benchres.resampling import ClusterRobustResult as R
    >>> fam = {("RF", "LSTM"): {"pooled": R(0.018, 1.0, 0.009, 0.0092, 15.9),
    ...                         "within": R(0.016, 1.0, 0.011, 0.0114, 15.9)}}
    >>> v = decide(fam, n_clusters=19, plan_for=0.02)[("RF", "LSTM")]
    >>> v.outcome, v.before_holm, v.clusters_needed
    ('inconclusive', 'not resolved', 51)
    """
    if not family:
        raise ValueError("family must hold at least one comparison")
    metric_sets = {frozenset(r) for r in family.values()}
    if len(metric_sets) != 1 or not next(iter(metric_sets)):
        raise ValueError("every comparison needs the same, non-empty set of metrics")
    metrics = next(iter(metric_sets))
    unknown = sorted(set(lower_is_better) - metrics)
    if unknown:
        raise ValueError(f"lower_is_better names unknown metrics: {unknown}")
    margins = _per_metric("margin", margin, metrics)
    targets = _per_metric("plan_for", plan_for, metrics) or margins
    if non_inferiority and margins is None:
        raise ValueError("non_inferiority needs a margin")
    if not declared and len(family) > 1:
        raise ValueError("a comparison outside the declared family is decided alone: pass one at a time")
    if not 0 < alpha < 0.5:
        raise ValueError("alpha must lie in (0, 0.5)")
    if with_seeds is not None:
        extra = [p for p in with_seeds if p not in family]
        if extra:
            raise ValueError(f"with_seeds holds comparisons not in the family: {extra}")
        _check_metrics("with_seeds", with_seeds, metrics)
    for vname, vfam in (variants or {}).items():
        if set(vfam) != set(family):
            raise ValueError(f"variant {vname!r} must hold the same comparisons as the family")
        _check_metrics(f"variant {vname!r}", vfam, metrics)

    lower = frozenset(lower_is_better)
    main = _evaluate(family, lower, alpha, margins, non_inferiority)
    alt = {vname: _evaluate(vfam, lower, alpha, margins, non_inferiority) for vname, vfam in (variants or {}).items()}
    # how the margin reads in the text: one number, or one per metric
    if margins is None:
        m_the = m_pm = m_by = ""
    elif len(set(margins.values())) == 1:
        m0 = next(iter(margins.values()))
        m_the, m_pm, m_by = f"the margin {m0:g}", f"+/-{m0:g}", f"{m0:g}"
    else:
        order = list(next(iter(family.values())))
        m_the = "the margins (" + ", ".join(f"{k} {margins[k]:g}" for k in order) + ")"
        m_pm = m_by = m_the
    m = len(family)
    pct, pct_m = f"{1 - alpha:.0%}", f"{1 - 2 * alpha:.0%}"
    out: dict[Pair, Verdict] = {}

    for pair, res in family.items():
        a, b = pair
        ev = main[pair]
        ass = ev.ass
        name_of = {1: a, -1: b}
        winner = name_of.get(ev.side)
        reasons: list[str] = []
        codes: list[str] = []

        # 1. The evidence, metric by metric
        evidence = []
        for k, metric in enumerate(ass.names):
            r = res[metric]
            lo, hi = r.ci(1 - alpha)
            mde = mde_t(r.se_cr2, r.df, alpha, power) if r.se_cr2 > 0 else None
            favors = name_of.get(ass.excludes[k])
            evidence.append(MetricEvidence(metric, r.delta, (lo, hi), r.p_value, mde, metric in lower, favors))
            tag = " (lower is better)" if metric in lower else ""
            if mde is None and r.delta == 0:
                reasons.append(f"{metric}{tag}: {a} and {b} do not differ on any test case.")
                continue
            verdict_txt = f"favors {favors}" if favors else "includes zero"
            sensitivity = "zero standard error" if mde is None else f"detects about {mde:.3f} with {power:.0%} power"
            reasons.append(
                f"{metric}{tag}: {a} - {b} = {r.delta:+.4f}, {pct} interval [{lo:+.4f}, {hi:+.4f}], "
                f"p {_fmt_p(r.p_value)} -> {verdict_txt}; {sensitivity}"
            )
        planned = [e.metric for e in evidence if e.mde is not None]  # metrics with a standard error

        # 2. Superiority: why it passed or failed
        every = "every metric" if len(ass.names) > 1 else ass.names[0]
        lead_side = ass.direction or next((e for e in ass.excludes if e), 0)
        lead = name_of.get(lead_side)
        if ev.outcome == "better":
            if not declared:
                reasons.append(
                    f"{winner} leads on {every} (joint p {_fmt_p(ass.p_joint)}), before Holm only: this comparison "
                    f"is outside the declared family."
                )
            elif m == 1:
                reasons.append(f"{winner} leads on {every} (joint p {_fmt_p(ass.p_joint)}); single comparison.")
            else:
                reasons.append(
                    f"{winner} leads on {every} and passes the correction for {m} comparisons: joint p "
                    f"{_fmt_p(ass.p_joint)}, Holm-adjusted p {_fmt_p(ev.p_holm)} < {alpha:g}."
                )
            codes.append("resolved")
            cause = "resolved"
        elif ass.direction:
            if ass.p_joint < ev.threshold:  # strict, as the decision itself (p_holm < alpha)
                cause = "holm_blocked"
                reasons.append(
                    f"{lead} leads on {every} and its joint p {_fmt_p(ass.p_joint)} meets its own bar "
                    f"({ev.threshold:.4f}), but Holm stops earlier, at a comparison with stronger evidence that "
                    f"did not pass (Holm-adjusted p {_fmt_p(ev.p_holm)})."
                )
            else:
                cause = "multiplicity"
                reasons.append(
                    f"{lead} leads on {every} (joint p {_fmt_p(ass.p_joint)}), but with {m} comparisons in the "
                    f"family this one needs p < {ev.threshold:.4f} (Holm-adjusted p {_fmt_p(ev.p_holm)})."
                )
            codes.append(cause)
        elif any(ass.excludes):
            if {1, -1} <= set(ass.excludes):
                cause = "metrics_disagree"
                reasons.append("The metrics favor different models.")
            else:
                cause = "metric_dependent"
                yes = [n for n, e in zip(ass.names, ass.excludes, strict=True) if e]
                no = [n for n, e in zip(ass.names, ass.excludes, strict=True) if not e]
                reasons.append(
                    f"Only {_join(yes)} {'favors' if len(yes) == 1 else 'favor'} {lead}; the interval of "
                    f"{_join(no)} includes zero, so the metrics do not agree on a winner."
                )
            codes.append(cause)
        else:
            cause = "includes_zero"
            mdes = [f"{e.mde:.3f} ({e.metric})" for e in evidence if e.mde is not None]
            if mdes:
                reasons.append(
                    f"{'Every interval includes' if len(evidence) > 1 else 'The interval includes'} zero. This test "
                    f"set detects true differences of about {_join(mdes)} with {power:.0%} power; smaller ones would "
                    f"usually go undetected."
                )
            else:
                reasons.append(
                    "This test set holds no evidence of a difference, and without a standard error it cannot say how "
                    "small a difference it would detect."
                )
                codes.append("identical")
            codes.append(cause)

        if not declared:
            codes.append("outside_family")

        # 3. Margin-based statements
        headline_extra = ""
        if margins is not None:
            if ev.outcome == "better":
                side_ci = [_oriented(lo, hi, ev.side) for lo, hi in ass.ci]
                side_cim = [_oriented(lo, hi, ev.side) for lo, hi in ass.ci_margin]
                mvals = [margins[n] for n in ass.names]
                if all(lo > m for (lo, _), m in zip(side_ci, mvals, strict=True)):
                    codes.append("relevant")
                    headline_extra = f" The gain exceeds {m_the}."
                    reasons.append(f"The gain exceeds {m_the} on {every}.")
                elif all(hi < m for (_, hi), m in zip(side_cim, mvals, strict=True)):
                    codes.append("negligible")
                    headline_extra = f" The gain is real but smaller than {m_the}."
                    reasons.append(f"The gain is smaller than {m_the} on {every} ({pct_m} intervals).")
                else:
                    codes.append("relevance_unclear")
                    headline_extra = f" The gain may be smaller than {m_the}."
                    reasons.append(f"The intervals do not show whether the gain exceeds {m_the}.")
            elif ev.outcome == "equivalent":
                codes.append("equivalent")
                reasons.append(
                    f"Every {pct_m} interval lies within {m_pm}: any difference is smaller than the margin "
                    f"(two one-sided tests, not adjusted for multiplicity)."
                )
            elif ev.outcome == "not worse":
                codes.append("not_worse")
                reasons.append(
                    f"The {pct_m} intervals exclude a loss larger than {m_by} for {winner} on {every} "
                    f"(not adjusted for multiplicity)."
                )
            else:
                wide = [
                    n
                    for n, (lo, hi) in zip(ass.names, ass.ci_margin, strict=True)
                    if lo <= -margins[n] or hi >= margins[n]
                ]
                codes.append("relevant_difference_not_excluded")
                reasons.append(f"A difference larger than {m_the} cannot be ruled out on {_join(wide)}.")

        # 4. Qualifiers
        trained_only: bool | None = None
        if with_seeds is not None and pair in with_seeds and ev.outcome == "better":
            sa = _assess(with_seeds[pair], lower, alpha)
            weak = [n for n, e in zip(sa.names, sa.excludes, strict=True) if e != ev.side]
            trained_only = bool(weak)
            if weak:
                codes.append("seed_variance")
                reasons.append(
                    f"Holds for these trained models only: with the variance across seeds added, the interval of "
                    f"{_join(weak)} includes zero, so new training runs may not reproduce it."
                )
            else:
                codes.append("procedure")
                reasons.append(
                    "Also holds for the training procedures: with the seed variance the intervals still exclude zero."
                )

        exploratory = design_coverage is not None and design_coverage < coverage_floor
        if exploratory:
            codes.append("exploratory")
            reasons.append(
                f"Exploratory: on this test design the {pct} intervals covered only {design_coverage:.1%} of true "
                f"differences (below {coverage_floor:.0%}), so no verdict here is confirmatory."
            )

        needed: int | None = None
        if ev.outcome in ("inconclusive", "not worse") and n_clusters is not None and targets is not None and planned:
            ks = [clusters_needed(res[k].se_cr2, res[k].df, n_clusters, targets[k], alpha, power) for k in planned]
            size = _size_text({k: targets[k] for k in planned}, planned)
            # clusters_needed plans one metric at a time, at alpha: neither the joint rule nor Holm
            scope = "on each metric separately" if len(planned) > 1 else f"on {planned[0]}"
            scope += ", before Holm" if m > 1 else ""
            if all(k is not None for k in ks):
                needed = max(k for k in ks if k is not None)
                if needed > n_clusters:
                    reasons.append(
                        f"About {needed} clusters instead of {n_clusters} would give {power:.0%} power for "
                        f"{size} {scope} (assumes added clusters independent and alike)."
                    )
                else:
                    held = (
                        f"; what holds this comparison back is the correction for {m} comparisons"
                        if cause in ("multiplicity", "holm_blocked")
                        else ""
                    )
                    reasons.append(
                        f"The {n_clusters} clusters already give {power:.0%} power for {size} {scope} "
                        f"(about {needed} would suffice){held}."
                    )
                    codes.append("already_powered")
            else:
                reasons.append(f"More than {MAX_CLUSTERS} clusters would be needed for {size} {scope}.")
            codes.append("clusters_needed")

        robust: tuple[int, int] | None = None
        headline_robust = ""
        if alt:
            same = [v for v, e in alt.items() if (e[pair].outcome, e[pair].side) == (ev.outcome, ev.side)]
            differ = [v for v in alt if v not in same]
            robust = (len(same), len(alt))
            if differ:
                codes.append("fragile")
                headline_robust = f" Not robust: changes under {_join(differ)}."
                reasons.append(
                    f"Same verdict in {len(same)} of {len(alt)} sensitivity variants; it changes under {_join(differ)}."
                )
            else:
                codes.append("robust")
                reasons.append(f"Same verdict in all {len(alt)} sensitivity variants.")

        # 5. Headline: the outcome, and why superiority was not resolved when it was not
        yes = [n for n, e in zip(ass.names, ass.excludes, strict=True) if e]
        why = {
            "multiplicity": f"{lead} leads, but not after correcting for {m} comparisons",
            "holm_blocked": f"{lead} leads, but not after correcting for {m} comparisons",
            "metric_dependent": f"{lead} leads on {_join(yes)} only",
            "metrics_disagree": "the metrics favor different models",
            "includes_zero": f"this test set cannot tell {a} and {b} apart",
        }.get(cause, "")
        if ev.outcome == "better":
            only = "" if declared else " before Holm only (outside the declared family)"
            headline = f"{winner} is better than {name_of[-ev.side]}{only}."
        elif ev.outcome == "equivalent":
            note = f" ({why})" if cause != "includes_zero" else ""
            headline = f"{a} and {b} are equivalent within {m_pm}{note}."
        elif ev.outcome == "not worse":
            better_txt = "whether it is better, this test set cannot tell" if cause == "includes_zero" else why
            headline = f"{winner} is not worse than {name_of[-ev.side]} by more than {m_by}; {better_txt}."
        else:
            headline = f"Inconclusive: {why}."
        headline = ("[exploratory] " if exploratory else "") + headline + headline_extra + headline_robust

        out[pair] = Verdict(
            a=a,
            b=b,
            outcome=ev.outcome,
            winner=winner,
            headline=headline,
            reasons=tuple(reasons),
            codes=tuple(codes),
            metrics=tuple(evidence),
            p_joint=ass.p_joint,
            p_holm=ev.p_holm if declared else None,
            family_size=m,
            before_holm=_before_holm(ass),
            after_holm=NOT_APPLIED if not declared else "resolved" if ev.outcome == "better" else "not resolved",
            exploratory=exploratory,
            trained_models_only=trained_only,
            clusters_needed=needed,
            robust=robust,
        )
    return out


def explain(verdicts: Mapping[Pair, Verdict]) -> str:
    """Readable text of :func:`decide`: the headline and the reasons of each comparison."""
    return "\n\n".join(str(v) for v in verdicts.values())
