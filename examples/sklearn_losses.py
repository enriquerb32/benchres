#!/usr/bin/env python3
"""Compare scikit-learn models on a grouped test set with benchres: losses and AUC, several seeds per model.

The data are synthetic and grouped, like patients within hospitals or months within years: every group shifts the
target and rewards a flexible model by a different amount, so the cases of one group are not independent evidence
about the difference between two models. The models are fitted on some groups and tested on others. For
each comparison the script prints the difference, the CR2 interval that treats the group as the unit of uncertainty,
and what an interval that treats the test cases as independent would conclude.

    pip install benchres scikit-learn
    python examples/sklearn_losses.py

Any metric that is a mean of per-case losses works the same way: case_losses gives squared error (MSE, or the Brier
score for probabilities), absolute error, log-loss and 0-1 loss (one minus the accuracy).
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from benchres import ClusterRobustResult, case_losses, cluster_robust_loss_delta, save_scores, seed_predictions
from benchres.report import report, summary

rng = np.random.default_rng(0)
n_groups, per_group = 40, 30
groups = np.repeat(np.arange(n_groups), per_group)
x = rng.normal(size=(groups.size, 4)) + 0.5 * rng.normal(size=(n_groups, 1))[groups]
group_effect = rng.normal(scale=0.8, size=n_groups)[groups]  # shifts the target of a whole group
nonlinear = rng.gamma(0.5, 2.0, size=n_groups)[groups]  # how much a group rewards a flexible model
signal = x[:, 0] + nonlinear * np.sin(2 * x[:, 1]) + group_effect
train, test = groups < 25, groups >= 25  # whole groups go to one side of the split
seeds = range(5)


def show(name: str, res: ClusterRobustResult) -> None:
    """One line: the difference, its CR2 interval and what treating cases as independent would conclude."""
    lo, hi = res.ci()
    iid = abs(res.delta) > 1.96 * res.se_iid
    print(
        f"{name:30s} {res.delta:+.4f}  CR2 95% [{lo:+.4f}, {hi:+.4f}] resolved: {'yes' if lo > 0 or hi < 0 else 'no '}"
        f"  | independent cases: SE {res.se_iid / res.se_cr2:.2f} x CR2's, resolved: {'yes' if iid else 'no'}"
    )


# 1. Regression: mean squared and absolute error (negative difference: the first model has the lower error)
y_reg = signal + rng.normal(scale=0.5, size=groups.size)
rf = seed_predictions(RandomForestRegressor(n_estimators=100), x[train], y_reg[train], x[test], seeds, method="predict")
ridge = seed_predictions(Ridge(), x[train], y_reg[train], x[test], seeds, method="predict")
print(f"Regression: {test.sum()} test cases in {np.unique(groups[test]).size} groups, {len(seeds)} seeds")
for loss in ("squared", "absolute"):
    res = cluster_robust_loss_delta(
        case_losses(y_reg[test], rf, loss), case_losses(y_reg[test], ridge, loss), groups[test]
    )
    show(f"RF - Ridge, {loss} error", res)

# 2. Classification: log-loss, Brier score and accuracy (through the 0-1 loss), then the protocol report on the AUC
y_cls = (signal + rng.logistic(scale=0.5, size=groups.size) > 0).astype(int)
rfc = seed_predictions(RandomForestClassifier(n_estimators=100), x[train], y_cls[train], x[test], seeds)
logit = seed_predictions(LogisticRegression(), x[train], y_cls[train], x[test], seeds)  # no randomness: equal rows
print("\nClassification")
for loss in ("log", "squared", "zero_one"):
    res = cluster_robust_loss_delta(
        case_losses(y_cls[test], rfc, loss), case_losses(y_cls[test], logit, loss), groups[test]
    )
    show(f"RF - logistic, {loss} loss", res)

result = report(
    y_cls[test], {"RF": rfc, "Logistic": logit}, groups[test], pairs=[("RF", "Logistic")], deterministic=["Logistic"]
)
print(summary(result))

# 3. Keep the predictions for later: python -m benchres.report scores.npz --clusters groups --pair RF:Logistic
save_scores("scores.npz", y_cls[test], groups[test], {"RF": rfc, "Logistic": logit}, clusters_key="groups")
