"""Protocol report for paired model comparisons on a small, clustered test set.

Implements the inferential items of the reporting protocol of the paper: from archived test
predictions, labels, cluster labels and seeds it returns, for each declared pair, the paired difference of
seed-mean AUCs with

* the primary interval and p-value (CR2 with Bell-McCaffrey degrees of freedom over the clusters),
* DeLong as the reference under independence,
* a two-way (clusters x seeds) bootstrap interval, with seeds drawn jointly only for pairs declared as
  sharing a fitted component,
* the CR2 interval with the variance of the seed means added (CR2 + seeds), for statements about training
  procedures; not given for pairs that share a fitted component, whose seeds are not independent, nor for a model
  with a single run that is not declared deterministic,
* the cluster/iid ratio, the nominal DeLong MDE and the MDE of the primary procedure,
* Holm-adjusted primary p-values within a declared family (for several co-primary metrics,
  :func:`benchres.decision.joint_holm` applies Holm to the joint p-value of each comparison),
* a power curve under declared assumptions: the primary standard error, optionally rescaled to another test
  size by ``sqrt(n / n_target)`` (which assumes that added cases bring independent information and that the
  covariance between models is unchanged).

Labels, clusters and scores must be in the same row order. The report cannot detect a wrong order of the clusters,
which changes the intervals but not the differences.

Command line (scores in one ``.npz``: ``y``, a cluster array and one ``(S, n)`` array per model; an archive written
by :func:`benchres.save_scores` also names its keys, so ``--clusters`` and ``--strata`` can be left out)::

    python -m benchres.report scores.npz --clusters years --pair RF:LSTM --pair RF:QNN \
        --family RF:LSTM --family RF:QNN --shared QTL:LSTM --deltas 0.01 0.02 --n-target 2100 --out report.json
    python -m benchres.report scores.npz --pair RF:LSTM --metric auc --metric log --calibrate

``--metric`` adds the CR2 interval of any mean of per-case losses; ``--calibrate`` adds the simulated coverage of the
intervals on this test design (item 3), and says whether its base rates came from the test labels (a diagnostic) or
were supplied with ``--base-rates`` or ``save_scores(base_rates=...)``.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import nct
from scipy.stats import t as student_t

from benchres._io import dump_json
from benchres._version import __version__
from benchres.auc import paired_delong, rank_auc
from benchres.calibration import calibrate_design, coverage_table, stratum_base_rates
from benchres.collect import _LOSSES, ScoreArchive, case_losses, load_scores
from benchres.decision import holm as holm  # re-exported: report.holm predates benchres.decision
from benchres.power import mde
from benchres.resampling import (
    ClusterRobustResult,
    cluster_bootstrap_delta,
    cluster_robust_delta,
    cluster_robust_loss_delta,
    percentile_ci,
    with_seed_variance,
)

Pair = tuple[str, str]


@dataclass(frozen=True)
class Assumptions:
    """Declared settings of a report; stored with every report so that it can be reproduced."""

    alpha: float = 0.05
    power: float = 0.80
    n_boot: int = 2000
    random_state: int = 0
    power_deltas: tuple[float, ...] = (0.005, 0.01, 0.02, 0.03)
    n_target: int | None = None


@dataclass(frozen=True)
class PairReport:
    """Everything the protocol asks for one comparison ``A - B``.

    ``resolved`` is about the models as trained. ``se_cr2_seeds``, ``ci_cr2_seeds`` and ``resolved_procedure`` are
    about the training procedures on this metric; they are ``None`` when the seed variance cannot be estimated.
    """

    pair: str
    delta: float
    se_delong: float
    p_delong: float
    se_cr2: float
    df: float
    ci_primary: tuple[float, float]
    p_primary: float
    resolved: bool
    ci_two_way: tuple[float, float]
    seeds_resampled: str
    ratio_cluster_iid: float
    mde_delong: float
    mde_primary: float
    p_holm: float | None = None
    resolved_after_holm: bool | None = None
    se_cr2_seeds: float | None = None
    ci_cr2_seeds: tuple[float, float] | None = None
    resolved_procedure: bool | None = None
    power: dict[str, dict[str, float]] = field(default_factory=dict)


def power_t(delta: float, se: float, df: float, alpha: float = 0.05) -> float:
    """Power of a two-sided t test of zero when the true difference is ``delta`` (noncentral t)."""
    if se <= 0:
        raise ValueError("se must be positive")
    crit = float(student_t.ppf(1 - alpha / 2, df))
    nc = delta / se
    return float(nct.sf(crit, df, nc) + nct.cdf(-crit, df, nc))


def mde_t(se: float, df: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """``(t_{1-alpha/2} + t_{power}) * se`` with ``df`` degrees of freedom.

    This is the usual approximation of the noncentral t; :func:`power_t` gives the exact power.
    """
    return float((student_t.ppf(1 - alpha / 2, df) + student_t.ppf(power, df)) * se)


def _seed_result(
    cr: ClusterRobustResult,
    y: ArrayLike,
    scores: tuple[ArrayLike, ArrayLike],
    deterministic: tuple[bool, bool],
    shared_seeds: bool,
) -> ClusterRobustResult | None:
    """CR2 + seeds, or ``None`` if the seeds are shared or a model with training randomness has a single run."""
    if shared_seeds:
        return None
    per_seed = [None if det else rank_auc(y, s) for s, det in zip(scores, deterministic, strict=True)]
    if any(m is not None and m.size < 2 for m in per_seed):
        return None
    return with_seed_variance(cr, per_seed[0], per_seed[1])


def compare_pair(
    y: ArrayLike,
    scores_a: ArrayLike,
    scores_b: ArrayLike,
    clusters: ArrayLike,
    name: str = "A-B",
    shared_seeds: bool = False,
    assumptions: Assumptions = Assumptions(),
    deterministic: tuple[bool, bool] = (False, False),
) -> PairReport:
    """Protocol quantities for one paired comparison.

    ``deterministic`` says whether ``A`` and ``B`` have no training randomness (e.g. a climatology).
    """
    a = assumptions
    cr = cluster_robust_delta(y, scores_a, scores_b, clusters)
    dl = paired_delong(y, scores_a, scores_b)
    lo, hi = cr.ci(1 - a.alpha)
    reps = cluster_bootstrap_delta(
        y,
        scores_a,
        scores_b,
        clusters,
        n_boot=a.n_boot,
        random_state=a.random_state,
        resample_seeds=True,
        shared_seeds=shared_seeds,
    )
    two_way = percentile_ci(reps, 1 - a.alpha)
    sr = _seed_result(cr, y, (scores_a, scores_b), deterministic, shared_seeds)
    ci_seeds = None if sr is None else sr.ci(1 - a.alpha)
    n = int(np.asarray(y).size)
    power: dict[str, dict[str, float]] = {}
    for d in a.power_deltas:
        row = {"at_this_test_set": power_t(d, cr.se_cr2, cr.df, a.alpha)}
        if a.n_target:
            row[f"at_n_{a.n_target}"] = power_t(d, cr.se_cr2 * np.sqrt(n / a.n_target), cr.df, a.alpha)
        power[f"{d:g}"] = row
    return PairReport(
        pair=name,
        delta=cr.delta,
        se_delong=dl.se,
        p_delong=dl.p_value,
        se_cr2=cr.se_cr2,
        df=cr.df,
        ci_primary=(lo, hi),
        p_primary=cr.p_value,
        resolved=bool(lo > 0 or hi < 0),
        ci_two_way=two_way,
        seeds_resampled="joint" if shared_seeds else "independent",
        ratio_cluster_iid=cr.se_cr1 / cr.se_iid,
        mde_delong=float(mde(dl.se, a.alpha, a.power)),
        mde_primary=mde_t(cr.se_cr2, cr.df, a.alpha, a.power),
        se_cr2_seeds=None if sr is None else sr.se_cr2,
        ci_cr2_seeds=ci_seeds,
        resolved_procedure=None if ci_seeds is None else bool(ci_seeds[0] > 0 or ci_seeds[1] < 0),
        power=power,
    )


def report(
    y: ArrayLike,
    scores: Mapping[str, ArrayLike],
    clusters: ArrayLike,
    pairs: Iterable[Pair],
    shared: Iterable[Pair] = (),
    family: Iterable[Pair] = (),
    assumptions: Assumptions = Assumptions(),
    deterministic: Iterable[str] = (),
) -> dict[str, Any]:
    """Protocol report for several pairs: per-pair quantities and Holm adjustment within ``family``.

    ``deterministic`` names the models without training randomness; their seed variance is zero.
    """
    pairs = list(pairs)
    fixed = set(deterministic)
    unknown = sorted(fixed - set(scores))
    if unknown:
        raise KeyError(f"deterministic models not in scores: {unknown}")
    shared_set = {frozenset(p) for p in shared}
    fam = [f"{a}-{b}" for a, b in family]
    out: dict[str, PairReport] = {}
    for a_name, b_name in pairs:
        for m in (a_name, b_name):
            if m not in scores:
                raise KeyError(f"model {m!r} not in scores")
        key = f"{a_name}-{b_name}"
        out[key] = compare_pair(
            y,
            scores[a_name],
            scores[b_name],
            clusters,
            key,
            frozenset((a_name, b_name)) in shared_set,
            assumptions,
            (a_name in fixed, b_name in fixed),
        )
    missing = [k for k in fam if k not in out]
    if missing:
        raise KeyError(f"family pairs not among the pairs: {missing}")
    if fam:
        adj = holm([out[k].p_primary for k in fam])
        for k, p in zip(fam, adj, strict=True):
            out[k] = replace(out[k], p_holm=p, resolved_after_holm=bool(p < assumptions.alpha))
    labels = np.asarray(y)
    return {
        "assumptions": asdict(assumptions),
        "n_test": int(labels.size),
        "prevalence": float(labels.mean()),
        "n_clusters": int(np.unique(np.asarray(clusters)).size),
        "pairs": {k: asdict(v) for k, v in out.items()},
    }


def summary(result: Mapping[str, Any]) -> str:
    """Readable summary of :func:`report`, a few lines per pair.

    For each pair: the AUC difference with its primary (CR2) interval, the verdict before and, in a declared family,
    after Holm, the MDE, and, when it can be estimated, the CR2 interval with the seed variance added, which concerns
    the training procedures rather than the trained models.
    """
    pct = f"{1 - result['assumptions']['alpha']:.0%}"
    lines: list[str] = []
    for key, r in result["pairs"].items():
        lo, hi = r["ci_primary"]
        lines.append(f"{key}: AUC difference {r['delta']:+.3f}, CR2 {pct} interval [{lo:+.3f}, {hi:+.3f}]")
        verdict = f"  resolved: {'yes' if r['resolved'] else 'no'}"
        if r["p_holm"] is not None:
            verdict += f"; after Holm: {'yes' if r['resolved_after_holm'] else 'no'} (p = {r['p_holm']:.3f})"
        lines.append(f"{verdict}; smallest detectable difference (MDE): {r['mde_primary']:.3f}")
        if r["ci_cr2_seeds"] is not None:
            s_lo, s_hi = r["ci_cr2_seeds"]
            lines.append(
                f"  with seed variance: [{s_lo:+.3f}, {s_hi:+.3f}]; "
                f"resolved for training procedures: {'yes' if r['resolved_procedure'] else 'no'}"
            )
    return "\n".join(lines)


def _pair(text: str) -> Pair:
    a, sep, b = text.partition(":")
    if not sep or not a or not b:
        raise argparse.ArgumentTypeError(f"expected MODEL_A:MODEL_B, got {text!r}")
    return a, b


_DIAGNOSTIC = "test labels: a diagnostic of the finished test set, not a check before training"


def _base_rates(text: str | None, models: dict[str, Any], arc: ScoreArchive) -> tuple[NDArray[np.float64] | float, str]:
    """Return the base rates for ``--calibrate`` and their source; a key named in ``text`` leaves ``models``."""
    if text is not None:
        if text in models:
            return np.asarray(models.pop(text), dtype=np.float64).ravel(), f"archive key {text!r}"
        try:
            return float(text), "given on the command line"
        except ValueError:
            raise SystemExit(f"--base-rates: {text!r} is neither a number nor a key of the archive") from None
    if arc.base_rates is not None:
        return arc.base_rates, "stored in the archive"
    if arc.strata is not None:
        return stratum_base_rates(arc.y, arc.strata), _DIAGNOSTIC
    return float(np.mean(arc.y)), _DIAGNOSTIC


def _loss_comparisons(
    arc: ScoreArchive, models: Mapping[str, Any], pairs: Iterable[Pair], loss: str, level: float
) -> dict[str, Any]:
    """CR2 inference for the difference of seed-mean per-case losses, ``A - B``, for every pair."""
    out: dict[str, Any] = {}
    for a_name, b_name in pairs:
        for m in (a_name, b_name):
            if m not in models:
                raise KeyError(f"model {m!r} not in scores")
        res = cluster_robust_loss_delta(
            case_losses(arc.y, models[a_name], loss), case_losses(arc.y, models[b_name], loss), arc.clusters
        )
        out[f"{a_name}-{b_name}"] = res.to_dict(level)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: read an archive of scores, print the report and optionally write it as JSON."""
    ap = argparse.ArgumentParser(prog="python -m benchres.report", description=__doc__.split("\n\n")[0])
    ap.add_argument("npz", help="archive with labels, cluster labels and one (S, n) score array per model")
    ap.add_argument("--labels", default=None, help="key of the labels (default: from the archive, else y)")
    ap.add_argument(
        "--clusters", default=None, help="key of the cluster labels, e.g. test years (default: from the archive)"
    )
    ap.add_argument(
        "--strata",
        default=None,
        help="key of the strata, e.g. stations; never read as a model (default: from the archive)",
    )
    ap.add_argument("--pair", type=_pair, action="append", required=True, help="A:B, repeatable")
    ap.add_argument("--shared", type=_pair, action="append", default=[], help="pairs that share a fitted component")
    ap.add_argument("--family", type=_pair, action="append", default=[], help="pairs of the Holm family")
    ap.add_argument(
        "--deterministic", action="append", default=[], help="model without training randomness, repeatable"
    )
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.03])
    ap.add_argument("--n-target", type=int, default=None, help="test size for the rescaled power curve")
    ap.add_argument(
        "--metric",
        action="append",
        choices=("auc", *_LOSSES),
        default=None,
        help="auc (default) or a per-case loss (squared, absolute, log, zero_one), repeatable; Holm, seeds and MDE "
        "are given for the AUC",
    )
    ap.add_argument(
        "--calibrate", action="store_true", help="also simulate the coverage of the intervals on this design (item 3)"
    )
    ap.add_argument(
        "--base-rates",
        default=None,
        help="for --calibrate: a share of positives, or the key of one per case; default: the rates stored with "
        "save_scores(base_rates=...), else the test labels (then the check is only a diagnostic)",
    )
    ap.add_argument("--ordered", action="store_true", help="for --calibrate: consecutive cluster labels (adds AR(1))")
    ap.add_argument("--reps", type=int, default=1000, help="for --calibrate: simulated test sets per row")
    ap.add_argument("--out", default=None, help="write the report as JSON")
    a = ap.parse_args(argv)
    arc = load_scores(a.npz, labels_key=a.labels, clusters_key=a.clusters, strata_key=a.strata)
    models: dict[str, Any] = dict(arc.scores)
    rates = _base_rates(a.base_rates, models, arc) if a.calibrate else None
    metrics = a.metric or ["auc"]
    assumptions = Assumptions(a.alpha, a.power, a.n_boot, a.seed, tuple(a.deltas), a.n_target)
    if "auc" in metrics:
        res = report(arc.y, models, arc.clusters, a.pair, a.shared, a.family, assumptions, a.deterministic)
    else:
        res = {
            "assumptions": asdict(assumptions),
            "n_test": int(arc.y.size),
            "n_clusters": int(np.unique(arc.clusters).size),
            "pairs": {},
        }
    res["benchres_version"] = __version__
    res["archive"] = arc.meta
    head = f"n={res['n_test']} clusters={res['n_clusters']}"
    print(head if "prevalence" not in res else f"{head} prevalence={res['prevalence']:.3f}")
    for k, r in res["pairs"].items():
        holm_txt = "" if r["p_holm"] is None else f" Holm p={r['p_holm']:.3f}"
        lo, hi = r["ci_primary"]
        seeds = r["ci_cr2_seeds"]
        seeds_txt = "" if seeds is None else f" +seeds [{seeds[0]:+.3f},{seeds[1]:+.3f}]"
        print(
            f"{k:28s} d={r['delta']:+.4f}  CR2 [{lo:+.3f},{hi:+.3f}] p={r['p_primary']:.3f}"
            f"{holm_txt}{seeds_txt}  DeLong p={r['p_delong']:.3f}  ratio {r['ratio_cluster_iid']:.2f}"
            f"  MDE {r['mde_primary']:.3f} (DeLong {r['mde_delong']:.3f})"
        )
    for loss in (m for m in metrics if m != "auc"):
        block = _loss_comparisons(arc, models, a.pair, loss, 1 - a.alpha)
        res.setdefault("losses", {})[loss] = block
        for k, r in block.items():
            lo, hi = r["ci"]
            print(
                f"{k:28s} {loss} loss d={r['delta']:+.4f}  CR2 [{lo:+.4f},{hi:+.4f}] p={r['p_value']:.3f}"
                f"  resolved: {'yes' if r['resolved'] else 'no'}"
            )
    if rates is not None:
        cov = calibrate_design(
            arc.clusters, rates[0], arc.strata, ordered=a.ordered, reps=a.reps, level=1 - a.alpha, random_state=a.seed
        )
        res["calibration"] = {"base_rates": rates[1], "reps": a.reps, "rows": [r.to_dict() for r in cov]}
        print(f"\nBase rates: {rates[1]}")
        print(coverage_table(cov, level=1 - a.alpha))
    if a.out:
        dump_json(res, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
