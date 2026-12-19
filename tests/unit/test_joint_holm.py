"""joint_holm: the two-metric decision rule with Holm on the joint p-value."""

from __future__ import annotations

import pytest

from benchres import ClusterRobustResult, joint_holm, joint_p_value


def _r(delta: float, se: float, df: float = 15.9) -> ClusterRobustResult:
    return ClusterRobustResult(delta=delta, se_iid=1.0, se_cr1=se, se_cr2=se, df=df)


def test_verdicts_and_joint_p() -> None:
    fam = {
        "both": [_r(0.03, 0.005), _r(0.03, 0.006)],
        "one": [_r(0.03, 0.005), _r(0.01, 0.02)],
        "none": [_r(0.001, 0.02), _r(0.002, 0.02)],
        "opposite": [_r(0.03, 0.005), _r(-0.03, 0.005)],
        "zero": [_r(0.0, 0.01), _r(0.01, 0.01)],
    }
    out = joint_holm(fam)
    assert [out[k].verdict for k in fam] == [
        "resolved",
        "metric-dependent",
        "not resolved",
        "metric-dependent",
        "not resolved",
    ]
    assert out["both"].p_joint == max(r.p_value for r in fam["both"])
    assert out["opposite"].p_joint == 1.0 and out["zero"].p_joint == 1.0
    # Holm over five joint p-values: the smallest is multiplied by 5
    assert out["both"].p_holm == pytest.approx(min(1.0, 5 * out["both"].p_joint))
    assert out["both"].resolved_after_holm and not out["one"].resolved_after_holm


def test_single_metric_reduces_to_holm() -> None:
    fam = {"a": [_r(0.03, 0.01)], "b": [_r(0.01, 0.01)]}
    out = joint_holm(fam, alpha=0.10)
    assert out["a"].p_joint == fam["a"][0].p_value and out["a"].verdict == "resolved"


def test_loss_metric_is_oriented() -> None:
    # A is better on both: higher AUC (positive difference) and lower Brier score (negative difference)
    fam = {"A-B": [_r(0.03, 0.005), _r(-0.01, 0.002)], "A-C": [_r(0.03, 0.005), _r(0.01, 0.002)]}
    unoriented = joint_holm(fam)
    assert unoriented["A-B"].p_joint == 1.0 and unoriented["A-B"].verdict == "metric-dependent"
    out = joint_holm(fam, lower_is_better=[False, True])
    assert out["A-B"].verdict == "resolved"
    assert out["A-B"].p_joint == max(r.p_value for r in fam["A-B"])
    assert out["A-B"].resolved_after_holm
    # A-C: higher AUC but higher Brier score, so the metrics now disagree
    assert out["A-C"].p_joint == 1.0 and out["A-C"].verdict == "metric-dependent"
    # all higher-is-better flags reproduce the default
    assert joint_holm(fam, lower_is_better=[False, False]) == unoriented
    with pytest.raises(ValueError, match="one flag per metric"):
        joint_holm(fam, lower_is_better=[True])


@pytest.mark.parametrize("fam", [{}, {"a": []}, {"a": [_r(0.01, 0.01)], "b": [_r(0.01, 0.01), _r(0.01, 0.01)]}])
def test_rejects_malformed_families(fam: dict[str, list[ClusterRobustResult]]) -> None:
    with pytest.raises(ValueError):
        joint_holm(fam)


def test_joint_p_value_alone() -> None:
    rs = [_r(0.03, 0.005), _r(-0.01, 0.002)]
    assert joint_p_value(rs) == 1.0
    assert joint_p_value(rs, [False, True]) == max(r.p_value for r in rs)
    with pytest.raises(ValueError, match="one flag per metric"):
        joint_p_value(rs, [True])
