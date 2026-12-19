"""Decision rules for declared families of comparisons: Holm adjustment and the joint multi-metric test."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from benchres.resampling import ClusterRobustResult

__all__ = ["JointVerdict", "holm", "joint_holm", "joint_p_value"]


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def joint_p_value(results: Sequence[ClusterRobustResult], lower_is_better: Sequence[bool] | None = None) -> float:
    """Joint p-value of one comparison on several co-primary metrics (intersection-union test).

    ``max(p_k)`` if every estimate favours the same model once losses (``lower_is_better``) are reoriented, else 1.
    """
    flags = list(lower_is_better) if lower_is_better is not None else [False] * len(results)
    if len(flags) != len(results):
        raise ValueError(f"lower_is_better needs one flag per metric ({len(results)}), got {len(flags)}")
    signs = {np.sign(-r.delta if low else r.delta) for r, low in zip(results, flags, strict=True)}
    return max(r.p_value for r in results) if len(signs) == 1 and 0.0 not in signs else 1.0


@dataclass(frozen=True)
class JointVerdict:
    """Decision for one comparison judged on several co-primary metrics.

    ``verdict`` is the individual (unadjusted) decision: ``"resolved"`` if every primary interval excludes zero with
    the same sign, ``"metric-dependent"`` if some but not all do, ``"not resolved"`` otherwise. ``p_joint`` is the
    largest per-metric p-value when all estimates share a sign and 1 otherwise; ``p_holm`` is its Holm adjustment
    within the family, and ``resolved_after_holm`` the corrected decision.
    """

    verdict: str
    p_joint: float
    p_holm: float
    resolved_after_holm: bool


def joint_holm(
    family: Mapping[str, Sequence[ClusterRobustResult]],
    alpha: float = 0.05,
    level: float = 0.95,
    lower_is_better: Sequence[bool] | None = None,
) -> dict[str, JointVerdict]:
    """Two-metric (or k-metric) decision rule with Holm on the joint p-value within a declared family.

    ``family`` maps each comparison to its primary results, one per co-primary metric and in the same order for every
    comparison (e.g. ``[cluster_robust_delta(...), cluster_robust_within_delta(...)]``). The joint p-value of a
    comparison is ``max(p_k)`` if all estimates favour the same model and 1 otherwise. If each one-sided p-value is
    valid, the joint test keeps the probability of a false rejection within the family at ``alpha``, whatever the
    dependence between the metrics; Holm on per-metric p-values would bound it only by ``k * alpha``.

    ``lower_is_better`` holds one flag per metric position, ``True`` for a loss (Brier score, log-loss, any mean
    loss), whose difference is negative when ``A`` is better. Without it every metric is read as higher-is-better, so
    an AUC and a loss on which ``A`` is better on both would show opposite signs and a joint p-value of 1.

    >>> from benchres.resampling import ClusterRobustResult as R
    >>> auc_and_brier = {"A-B": [R(0.02, 1.0, 0.005, 0.005, 15.9), R(-0.01, 1.0, 0.002, 0.002, 15.9)]}
    >>> joint_holm(auc_and_brier, lower_is_better=[False, True])["A-B"].verdict
    'resolved'

    >>> from benchres.resampling import ClusterRobustResult as R
    >>> fam = {"A-B": [R(0.02, 1.0, 0.005, 0.005, 15.9), R(0.02, 1.0, 0.006, 0.006, 15.9)],
    ...        "A-C": [R(0.01, 1.0, 0.008, 0.008, 15.9), R(-0.01, 1.0, 0.009, 0.009, 15.9)]}
    >>> out = joint_holm(fam)
    >>> out["A-B"].verdict, out["A-B"].resolved_after_holm, out["A-C"].p_joint
    ('resolved', True, 1.0)
    """
    if not family:
        raise ValueError("family must hold at least one comparison")
    sizes = {len(rs) for rs in family.values()}
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError("every comparison needs the same, positive number of metrics")
    p_joint, verdicts = {}, {}
    for name, rs in family.items():
        p_joint[name] = joint_p_value(rs, lower_is_better)
        excl = [(lo > 0 or hi < 0) for lo, hi in (r.ci(level) for r in rs)]
        if all(excl) and p_joint[name] < 1.0:
            verdicts[name] = "resolved"
        elif any(excl):
            verdicts[name] = "metric-dependent"
        else:
            verdicts[name] = "not resolved"
    adjusted = holm(list(p_joint.values()))
    return {
        name: JointVerdict(verdicts[name], p_joint[name], p, bool(p < alpha))
        for name, p in zip(family, adjusted, strict=True)
    }
