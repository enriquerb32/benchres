"""Statistical resolution tools for small machine-learning benchmarks.

This package holds the inference used in the paper *When Can a Benchmark Tell Two
Models Apart?*: rank AUC, (seed-averaged) paired DeLong tests,
cluster bootstrap and jackknife for clustered test sets, minimum detectable
differences, and the simulated calibration of the intervals on a test-set design. It depends only on
NumPy and SciPy, so it can be reused in any benchmark that stores test-set scores; Parquet, NetCDF and Zarr
inputs use optional extras.

Example
-------
>>> import numpy as np
>>> from benchres import paired_delong, mde
>>> rng = np.random.default_rng(0)
>>> y = rng.integers(0, 2, 500)
>>> a = y + rng.normal(size=(15, 500))   # 15 seeds of model A
>>> b = y + rng.normal(size=(15, 500))   # 15 seeds of model B
>>> test = paired_delong(y, a, b)
>>> round(mde(test.se) / test.se, 2)
2.8
"""

from benchres._version import __version__
from benchres.auc import (
    DeLongComponents,
    PairedTest,
    delong_components,
    delong_covariance,
    paired_delong,
    rank_auc,
)
from benchres.calibration import (
    CalibrationRow,
    Scenario,
    calibrate_design,
    coverage_table,
    default_scenarios,
    stratum_base_rates,
)
from benchres.collect import ScoreArchive, case_losses, load_scores, save_scores, seed_predictions
from benchres.decision import JointVerdict, joint_holm, joint_p_value
from benchres.power import (
    design_effect,
    hanley_mcneil_se,
    mde,
    mde_factor,
    paired_mde_hanley_mcneil,
    seed_share,
)
from benchres.resampling import (
    ClusterRobustResult,
    JackknifeResult,
    bell_mccaffrey_df,
    cluster_bootstrap_aucs,
    cluster_bootstrap_delta,
    cluster_robust_brier_delta,
    cluster_robust_delta,
    cluster_robust_loss_delta,
    cluster_robust_within_delta,
    jackknife_delta,
    percentile_ci,
    with_seed_variance,
    within_auc,
)
from benchres.tables import from_long, from_xarray, read_long, read_scores, to_long
from benchres.verdict import MetricEvidence, Verdict, clusters_needed, decide, explain

__all__ = [
    "CalibrationRow",
    "ClusterRobustResult",
    "DeLongComponents",
    "JackknifeResult",
    "JointVerdict",
    "MetricEvidence",
    "PairedTest",
    "Scenario",
    "ScoreArchive",
    "Verdict",
    "__version__",
    "bell_mccaffrey_df",
    "calibrate_design",
    "case_losses",
    "cluster_bootstrap_aucs",
    "cluster_bootstrap_delta",
    "cluster_robust_brier_delta",
    "cluster_robust_delta",
    "cluster_robust_loss_delta",
    "cluster_robust_within_delta",
    "clusters_needed",
    "coverage_table",
    "decide",
    "default_scenarios",
    "delong_components",
    "delong_covariance",
    "design_effect",
    "explain",
    "from_long",
    "from_xarray",
    "hanley_mcneil_se",
    "jackknife_delta",
    "joint_holm",
    "joint_p_value",
    "load_scores",
    "mde",
    "mde_factor",
    "paired_delong",
    "paired_mde_hanley_mcneil",
    "percentile_ci",
    "rank_auc",
    "read_long",
    "read_scores",
    "save_scores",
    "seed_predictions",
    "seed_share",
    "stratum_base_rates",
    "to_long",
    "with_seed_variance",
    "within_auc",
]
