import contextlib
import io
import re
from pathlib import Path

import pytest
from scipy.stats import t

from benchres import decide, explain
from benchres.resampling import ClusterRobustResult
from benchres.verdict import OUTCOMES, clusters_needed

DF = 30.0


def r_p(delta: float, p: float, df: float = DF) -> ClusterRobustResult:
    """A CR2 result with difference ``delta`` and two-sided p-value ``p``."""
    se = abs(delta) / t.ppf(1 - p / 2, df)
    return ClusterRobustResult(delta, se, se, se, df)


def r_se(delta: float, se: float, df: float = DF) -> ClusterRobustResult:
    return ClusterRobustResult(delta, se, se, se, df)


def one(family, **kw):
    (v,) = decide(family, **kw).values()
    return v


# ------------------------------------------------------------------ clusters_needed


def test_clusters_needed_matches_paper_table_s10():
    # RF - LSTM, pooled AUC: CR2 interval [-0.0014, +0.0375] with nu = 15.9; the paper reports 34 years for 0.02
    se = 0.0389 / (2 * t.ppf(0.975, 15.9))
    assert clusters_needed(se, 15.9, 19, 0.02) == 34
    assert clusters_needed(se, 15.9, 19, 1.0) == 2


def test_clusters_needed_cap_and_errors():
    assert clusters_needed(0.01, 15.9, 19, 0.001, max_clusters=50) is None
    with pytest.raises(ValueError, match="n_clusters"):
        clusters_needed(0.01, 15.9, 1, 0.02)
    with pytest.raises(ValueError, match="positive"):
        clusters_needed(0.0, 15.9, 19, 0.02)
    with pytest.raises(ValueError, match="max_clusters"):
        clusters_needed(0.01, 15.9, 19, 0.02, max_clusters=1)


# ------------------------------------------------------------------ validation


@pytest.mark.parametrize(
    ("family", "kw", "match"),
    [
        ({}, {}, "at least one"),
        ({("A", "B"): {}}, {}, "same, non-empty"),
        ({("A", "B"): {"m": r_p(0.1, 0.01)}, ("A", "C"): {"k": r_p(0.1, 0.01)}}, {}, "same, non-empty"),
        ({("A", "B"): {"m": r_p(0.1, 0.01)}}, {"lower_is_better": ["brier"]}, "unknown metrics"),
        ({("A", "B"): {"m": r_p(0.1, 0.01)}}, {"margin": 0.0}, "margin"),
        ({("A", "B"): {"m": r_p(0.1, 0.01)}}, {"non_inferiority": True}, "needs a margin"),
        ({("A", "B"): {"m": r_p(0.1, 0.01)}}, {"plan_for": -0.02}, "plan_for must be positive"),
        ({("A", "B"): {"m": r_p(0.1, 0.01)}}, {"plan_for": {"k": 0.02}}, "plan_for must name every metric"),
        ({("A", "B"): {"m": r_p(0.1, 0.01)}}, {"alpha": 0.5}, "alpha"),
        ({("A", "B"): {"m": r_p(0.1, 0.01)}}, {"with_seeds": {("A", "C"): {"m": r_p(0.1, 0.01)}}}, "not in the family"),
        ({("A", "B"): {"m": r_p(0.1, 0.01)}}, {"with_seeds": {("A", "B"): {"k": r_p(0.1, 0.01)}}}, "with_seeds"),
        ({("A", "B"): {"m": r_p(0.1, 0.01)}}, {"variants": {"v": {("A", "C"): {"m": r_p(0.1, 0.01)}}}}, "same comp"),
        ({("A", "B"): {"m": r_p(0.1, 0.01)}}, {"variants": {"v": {("A", "B"): {"k": r_p(0.1, 0.01)}}}}, "variant"),
    ],
)
def test_validation(family, kw, match):
    with pytest.raises(ValueError, match=match):
        decide(family, **kw)


# ------------------------------------------------------------------ outcomes


def test_better_single_comparison_single_metric():
    v = one({("A", "B"): {"auc": r_p(0.03, 0.001)}})
    assert (v.outcome, v.winner, v.family_size) == ("better", "A", 1)
    assert v.headline == "A is better than B."
    assert "single comparison" in v.reasons[1] and "leads on auc" in v.reasons[1]
    assert v.codes == ("resolved",)
    assert (v.before_holm, v.after_holm) == ("resolved", "resolved")
    assert v.label == "resolved before Holm, resolved after Holm"
    assert v.trained_models_only is None and v.clusters_needed is None and v.robust is None
    assert v.metrics[0].favors == "A" and v.metrics[0].lower_is_better is False
    assert v.outcome in OUTCOMES


def test_better_for_b_with_a_loss_metric():
    # A has the larger loss (positive difference of losses) and the lower AUC: B is better on both
    fam = {("A", "B"): {"auc": r_p(-0.02, 0.001), "logloss": r_p(0.05, 0.002)}}
    v = one(fam, lower_is_better=["logloss"])
    assert (v.outcome, v.winner) == ("better", "B")
    assert "logloss (lower is better)" in v.reasons[1]
    assert [m.favors for m in v.metrics] == ["B", "B"]
    # without declaring the orientation, the metrics would look discordant
    assert one(fam).outcome == "inconclusive"
    assert "metrics_disagree" in one(fam).codes
    assert one(fam).headline == "Inconclusive: the metrics favor different models."
    assert (one(fam).before_holm, one(fam).after_holm) == ("metric-dependent", "not resolved")


@pytest.mark.parametrize(
    ("delta", "se", "code", "text"),
    [
        (0.05, 0.005, "relevant", "exceeds the margin"),
        (0.004, 0.001, "negligible", "real but smaller than the margin"),
        (0.012, 0.002, "relevance_unclear", "may be smaller than the margin"),
    ],
)
def test_better_relevance_against_margin(delta, se, code, text):
    fam = {("A", "B"): {"auc": r_se(delta, se)}, ("A", "C"): {"auc": r_p(0.001, 0.9)}}
    v = decide(fam, margin=0.01)[("A", "B")]
    assert v.outcome == "better"
    assert code in v.codes and text in v.headline
    assert "passes the correction for 2 comparisons" in v.reasons[1]


def test_seed_variance_qualifier():
    fam = {("A", "B"): {"p": r_p(0.03, 0.001), "w": r_p(0.03, 0.001)}}
    wide = {("A", "B"): {"p": r_p(0.03, 0.001), "w": r_p(0.03, 0.2)}}
    narrow = {("A", "B"): {"p": r_p(0.03, 0.001), "w": r_p(0.03, 0.01)}}
    v = one(fam, with_seeds=wide)
    assert v.trained_models_only is True and "seed_variance" in v.codes
    assert "interval of w includes zero" in v.reasons[-1]
    v = one(fam, with_seeds=narrow)
    assert v.trained_models_only is False and "procedure" in v.codes
    # seeds only for another comparison: no qualifier
    fam2 = {**fam, ("A", "C"): {"p": r_p(0.03, 0.001), "w": r_p(0.03, 0.001)}}
    assert decide(fam2, with_seeds=narrow)[("A", "C")].trained_models_only is None


def test_multiplicity_and_holm_blocked():
    fam = {
        ("A", "B"): {"m": r_p(0.02, 0.019)},
        ("A", "C"): {"m": r_p(0.01, 0.5)},
        ("A", "D"): {"m": r_p(0.01, 0.6)},
    }
    v = decide(fam)[("A", "B")]
    assert (v.outcome, v.winner) == ("inconclusive", None)
    assert "multiplicity" in v.codes
    assert "needs p < 0.0167" in v.reasons[1]
    assert v.headline == "Inconclusive: A leads, but not after correcting for 3 comparisons."
    assert v.p_holm == pytest.approx(0.057)
    # resolved before Holm, not after: the two columns of a protocol table
    assert (v.before_holm, v.after_holm) == ("resolved", "not resolved")

    fam = {("A", "B"): {"m": r_p(0.02, 0.03)}, ("A", "C"): {"m": r_p(0.02, 0.04)}}
    out = decide(fam)
    assert "multiplicity" in out[("A", "B")].codes
    blocked = out[("A", "C")]
    assert "holm_blocked" in blocked.codes and "Holm stops earlier" in blocked.reasons[1]
    assert (blocked.before_holm, blocked.after_holm) == ("resolved", "not resolved")


def test_holm_blocked_is_strict_like_the_decision(monkeypatch):
    # a joint p exactly at its own Holm bar does not pass it (p_holm < alpha is strict), so it is not "blocked"
    import benchres.verdict as verdict

    monkeypatch.setattr(verdict, "joint_p_value", lambda res, lower: {0.02: 0.025, 0.01: 0.5}[res[0].delta])
    fam = {("A", "B"): {"m": r_p(0.02, 0.025)}, ("A", "C"): {"m": r_p(0.01, 0.5)}}
    v = decide(fam)[("A", "B")]
    assert v.p_holm == pytest.approx(0.05) and v.outcome == "inconclusive"
    assert "multiplicity" in v.codes and "holm_blocked" not in v.codes


def test_already_powered_says_holm_holds_it_back():
    # like RF - XGBoost in the paper: both metrics detect 0.02 already; only the correction for 3 comparisons fails
    fam = {
        ("A", "B"): {"pooled": r_p(0.016, 0.0005), "within": r_p(0.015, 0.02)},
        ("A", "C"): {"pooled": r_p(0.018, 0.07), "within": r_p(0.016, 0.18)},
        ("B", "C"): {"pooled": r_p(0.002, 0.84), "within": r_p(0.001, 0.9)},
    }
    v = decide(fam, n_clusters=19, plan_for=0.02)[("A", "B")]
    assert "multiplicity" in v.codes and "already_powered" in v.codes and "clusters_needed" in v.codes
    assert v.clusters_needed is not None and v.clusters_needed <= 19
    assert not any("instead of" in r for r in v.reasons)
    assert v.reasons[-1].startswith("The 19 clusters already give 80% power for a true difference of 0.02")
    assert "on each metric separately, before Holm" in v.reasons[-1]
    assert v.reasons[-1].endswith("what holds this comparison back is the correction for 3 comparisons.")
    # an interval that includes zero: powered, but no Holm clause
    w = one({("A", "B"): {"auc": r_se(0.001, 0.005)}}, n_clusters=19, plan_for=0.02)
    assert "already_powered" in w.codes and w.reasons[-1].endswith("would suffice).")
    assert "on auc (about" in w.reasons[-1]


def test_metric_dependent_and_includes_zero():
    fam = {("A", "B"): {"pooled": r_p(0.02, 0.01), "within": r_p(0.02, 0.2), "brier": r_p(0.01, 0.4)}}
    v = one(fam, n_clusters=19, plan_for=0.02)
    assert "metric_dependent" in v.codes
    assert (v.before_holm, v.after_holm) == ("metric-dependent", "not resolved")
    assert v.headline == "Inconclusive: A leads on pooled only."
    assert "interval of within and brier includes zero" in v.reasons[3]
    assert v.clusters_needed is not None
    assert "a true difference of 0.02 on each metric separately (assumes" in v.reasons[-1]

    v = one({("A", "B"): {"auc": r_p(0.02, 0.3)}})
    assert v.codes == ("includes_zero",) and v.reasons[1].startswith("The interval includes zero.")
    assert v.headline == "Inconclusive: this test set cannot tell A and B apart."
    assert (v.before_holm, v.after_holm) == ("not resolved", "not resolved")
    assert v.clusters_needed is None  # no n_clusters given


def test_clusters_needed_only_for_a_declared_target():
    # no plan_for and no margin: no number of clusters, never one planned on the observed difference
    v = one({("A", "B"): {"auc": r_p(0.02, 0.3)}}, n_clusters=19)
    assert v.clusters_needed is None and "clusters_needed" not in v.codes
    assert not any("clusters instead of" in r for r in v.reasons)
    # plan_for overrides the margin, one value per metric if they differ
    fam = {("A", "B"): {"auc": r_se(0.0, 0.01), "brier": r_se(0.0, 0.002)}}
    v = one(fam, n_clusters=19, margin=0.01, plan_for={"auc": 0.02, "brier": 0.004}, lower_is_better=["brier"])
    assert "true differences of 0.02 (auc), 0.004 (brier)" in v.reasons[-1]
    by_margin = one(fam, n_clusters=19, margin=0.01, lower_is_better=["brier"])
    assert "a true difference of 0.01" in by_margin.reasons[-1]
    assert by_margin.clusters_needed != v.clusters_needed
    # a target out of reach
    v = one({("A", "B"): {"auc": r_se(1e-6, 0.05)}}, n_clusters=19, plan_for=1e-4)
    assert v.clusters_needed is None and "More than 10000 clusters" in v.reasons[-1]


def test_equivalent():
    v = one({("A", "B"): {"p": r_se(0.001, 0.002), "w": r_se(-0.001, 0.002)}}, margin=0.01)
    assert (v.outcome, v.winner) == ("equivalent", None)
    assert v.headline == "A and B are equivalent within +/-0.01."
    assert "equivalent" in v.codes and "clusters_needed" not in v.codes
    v = one({("A", "B"): {"p": r_se(-0.0015, 0.0005), "w": r_se(-0.0007, 0.0005)}}, margin=0.01)
    assert v.headline == "A and B are equivalent within +/-0.01 (B leads on p only)."


def test_not_worse_both_sides():
    v = one({("A", "B"): {"auc": r_se(0.015, 0.008)}}, margin=0.01, non_inferiority=True, n_clusters=19)
    assert (v.outcome, v.winner) == ("not worse", "A")
    assert v.headline == "A is not worse than B by more than 0.01; whether it is better, this test set cannot tell."
    assert "not_worse" in v.codes and v.clusters_needed is not None
    assert "a true difference of 0.01" in v.reasons[-1]
    v = one({("A", "B"): {"auc": r_se(-0.015, 0.008)}}, margin=0.01, non_inferiority=True)
    assert (v.outcome, v.winner) == ("not worse", "B")
    fam = {("A", "B"): {"m": r_p(0.02, 0.03)}, ("A", "C"): {"m": r_p(0.01, 0.5)}}
    v = decide(fam, margin=0.01, non_inferiority=True)[("A", "B")]
    assert v.headline.endswith("; A leads, but not after correcting for 2 comparisons.")


def test_not_worse_only_when_declared():
    # the margin alone tests equivalence and relevance, never non-inferiority
    v = one({("A", "B"): {"auc": r_se(0.015, 0.008)}}, margin=0.01)
    assert (v.outcome, v.winner) == ("inconclusive", None)
    assert "not_worse" not in v.codes and "relevant_difference_not_excluded" in v.codes


def test_inconclusive_with_margin_and_exploratory():
    v = one({("A", "B"): {"p": r_se(0.0, 0.02), "w": r_se(0.0, 0.002)}}, margin=0.01, design_coverage=0.88)
    assert v.outcome == "inconclusive" and v.exploratory
    assert "cannot be ruled out on p." in v.reasons[3]
    assert v.headline.startswith("[exploratory] Inconclusive")
    assert "exploratory" in v.codes
    assert not one({("A", "B"): {"p": r_se(0.0, 0.02)}}, design_coverage=0.95).exploratory


def test_variants_robust_and_fragile():
    fam = {("A", "B"): {"m": r_p(0.02, 0.001)}}
    same = {("A", "B"): {"m": r_p(0.02, 0.004)}}
    weak = {("A", "B"): {"m": r_p(0.02, 0.2)}}
    v = one(fam, variants={"2-week": same, "4-week": same})
    assert v.robust == (2, 2) and "robust" in v.codes
    v = one(fam, variants={"2-week": same, "4-week": weak})
    assert v.robust == (1, 2) and "fragile" in v.codes
    assert v.headline == "A is better than B. Not robust: changes under 4-week."


def test_explain_and_str():
    fam = {("A", "B"): {"m": r_p(0.02, 0.0001)}, ("C", "D"): {"m": r_p(0.02, 0.5)}}
    text = explain(decide(fam))
    assert text.startswith(
        "A vs B: A is better than B.\n  protocol: resolved before Holm, resolved after Holm\n  - m: A - B = +0.0200"
    )
    assert "p < 0.001" in text and "p = 0.500" in text
    assert "\n\nC vs D: Inconclusive" in text


def test_margin_per_metric():
    # an AUC gain of 0.004 and a Brier gain of 0.004: negligible on the AUC scale, not on the Brier scale
    fam = {("A", "B"): {"auc": r_se(0.004, 0.001), "brier": r_se(-0.004, 0.001)}}
    v = one(fam, lower_is_better=["brier"], margin={"auc": 0.01, "brier": 0.002})
    assert v.outcome == "better" and "relevance_unclear" in v.codes
    assert "the margins (auc 0.01, brier 0.002)" in v.headline
    v = one(fam, lower_is_better=["brier"], margin={"auc": 0.01, "brier": 0.01})
    assert "negligible" in v.codes and "smaller than the margin 0.01" in v.headline
    # equivalence and not-worse use each metric's own margin
    eq = {("A", "B"): {"auc": r_se(0.001, 0.002), "brier": r_se(0.0002, 0.0002)}}
    v = one(eq, lower_is_better=["brier"], margin={"auc": 0.01, "brier": 0.001})
    assert v.outcome == "equivalent" and "within the margins (auc 0.01, brier 0.001)" in v.headline
    nw = {("A", "B"): {"auc": r_se(0.01, 0.008), "brier": r_se(-0.002, 0.0015)}}
    v = one(nw, lower_is_better=["brier"], margin={"auc": 0.01, "brier": 0.002}, non_inferiority=True, n_clusters=19)
    assert (v.outcome, v.winner) == ("not worse", "A")
    assert "by more than the margins (auc 0.01, brier 0.002)" in v.headline
    wide = {("A", "B"): {"auc": r_se(0.0, 0.02), "brier": r_se(0.0, 0.0001)}}
    v = one(wide, lower_is_better=["brier"], margin={"auc": 0.01, "brier": 0.002})
    assert "cannot be ruled out on auc." in v.reasons[-1]
    with pytest.raises(ValueError, match="name every metric"):
        decide(fam, margin={"auc": 0.01})
    with pytest.raises(ValueError, match="positive"):
        decide(fam, margin={"auc": 0.01, "brier": 0.0})


def test_labels_agree_with_joint_holm():
    # the protocol labels of decide are those of joint_holm, before and after Holm, on random families
    import numpy as np

    from benchres import joint_holm

    rng = np.random.default_rng(1)
    for _ in range(200):
        fam = {
            (f"A{i}", "B"): {"p": r_se(rng.normal(0, 0.02), 0.008), "w": r_se(rng.normal(0, 0.02), 0.01)}
            for i in range(3)
        }
        jh = joint_holm({k: [v["p"], v["w"]] for k, v in fam.items()})
        for pair, v in decide(fam).items():
            assert v.before_holm == jh[pair].verdict
            assert (v.after_holm == "resolved") == jh[pair].resolved_after_holm
            assert v.p_holm == pytest.approx(jh[pair].p_holm)


def test_package_import_leaves_the_report_cli_clean():
    # benchres must not import benchres.report, or python -m benchres.report warns (runpy RuntimeWarning)
    import os
    import subprocess
    import sys

    src = str(Path(__file__).resolve().parents[2] / "src")
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    code = "import sys, benchres; assert 'benchres.report' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
    cli = [sys.executable, "-W", "error::RuntimeWarning", "-m", "benchres.report", "--help"]
    subprocess.run(cli, check=True, env=env, capture_output=True)


def test_mde_wording_is_not_a_verdict():
    v = one({("A", "B"): {"auc": r_p(0.02, 0.3)}}, power=0.9)
    assert "detects about" in v.reasons[0] and "with 90% power" in v.reasons[0]
    assert "resolves" not in v.reasons[0]


def test_readme_example_output_is_current():
    readme = Path(__file__).resolve().parents[2] / "README.md"
    if not readme.exists():  # pragma: no cover - the sdist ships the README, a bare checkout of tests may not
        pytest.skip("README.md not found")
    section = readme.read_text(encoding="utf-8").split("## A verdict in plain words")[1]
    code = re.search(r"```python\n(.*?)```", section, re.S).group(1)
    shown = re.search(r"```text\n(.*?)```", section, re.S).group(1).rstrip("\n")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    assert buf.getvalue().rstrip("\n") == shown


# ------------------------------------------------------------------ outside the declared family; identical models


def test_outside_the_declared_family_is_before_holm_only():
    fam = {("A", "B"): {"m": r_p(0.05, 0.001)}}
    v = one(fam, declared=False)
    assert v.outcome == "better" and (v.before_holm, v.after_holm) == ("resolved", "not applied")
    assert v.p_holm is None and v.p_joint == pytest.approx(0.001) and "outside_family" in v.codes
    assert v.headline == "A is better than B before Holm only (outside the declared family)."
    assert v.label == "resolved before Holm; outside the declared family, so Holm is not applied"
    assert "after Holm" not in str(v)
    assert one(fam).after_holm == "resolved" and "outside_family" not in one(fam).codes

    w = one({("A", "B"): {"m": r_p(0.05, 0.5)}}, declared=False)
    assert (w.outcome, w.before_holm, w.after_holm) == ("inconclusive", "not resolved", "not applied")
    with pytest.raises(ValueError, match="decided alone"):
        decide({**fam, ("A", "C"): {"m": r_p(0.05, 0.001)}}, declared=False)


def test_identical_models_do_not_stop_the_family():
    same = r_se(0.0, 0.0)
    fam = {("A", "A2"): {"auc": same, "brier": same}, ("A", "B"): {"auc": r_p(0.05, 0.001), "brier": r_p(0.05, 0.002)}}
    out = decide(fam, margin=0.01, n_clusters=20)
    v, w = out["A", "A2"], out["A", "B"]
    assert w.outcome == "better" and w.p_holm == pytest.approx(0.004)
    assert v.outcome == "equivalent" and v.p_joint == 1.0 and "identical" in v.codes
    assert [e.mde for e in v.metrics] == [None, None] and v.clusters_needed is None
    assert "auc: A and A2 do not differ on any test case." in v.reasons

    alone = one({("A", "A2"): {"auc": same}}, n_clusters=20, plan_for=0.02)
    assert alone.outcome == "inconclusive" and alone.clusters_needed is None
    assert "clusters_needed" not in alone.codes and "holds no evidence" in str(alone)


def test_one_identical_metric_leaves_the_others_planned():
    # accuracy can agree on every case while the AUC differs
    fam = {("A", "B"): {"auc": r_se(0.01, 0.02), "zero_one": r_se(0.0, 0.0)}}
    v = one(fam, lower_is_better=["zero_one"], n_clusters=20, plan_for=0.02)
    assert v.outcome == "inconclusive" and "identical" not in v.codes
    assert v.clusters_needed == clusters_needed(0.02, DF, 20, 0.02)
    assert "on auc" in v.reasons[-1] and "detects true differences of about" in str(v)


def test_zero_standard_error_with_a_difference():
    v = one({("A", "B"): {"auc": r_se(0.5, 0.0)}})
    assert v.outcome == "better" and v.metrics[0].mde is None and "zero standard error" in v.reasons[0]
