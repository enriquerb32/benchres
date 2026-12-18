"""Run benchres on synthetic grouped data, without any file: ``python -m benchres.demo``.

The data imitate a small forecasting benchmark: 16 years of test cases at three stations, two models with five
training seeds each, and year effects that shift both models and favor one of them in some years. The demo prints the
comparison of the AUC and the Brier score, and the simulated coverage of the intervals on this design, with base
rates that would be known before training (the stations' long-run rates), not taken from the test labels.
``--save scores.npz`` also writes the archive, so that the same analysis runs from the command line::

    python -m benchres.demo --save scores.npz
    python -m benchres.report scores.npz --pair A:B --metric auc --metric squared --calibrate
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from benchres.calibration import calibrate_design, coverage_table
from benchres.collect import save_scores
from benchres.report import Assumptions, report, summary
from benchres.resampling import cluster_robust_brier_delta

STATION_RATES = {"north": 0.20, "coast": 0.30, "inland": 0.45}
"""Long-run share of positives per station: known before training, from historical data."""


def make_data(random_state: int = 0) -> dict[str, NDArray[np.generic]]:
    """Synthetic test set: labels, years, stations, base rates and ``(5, n)`` probabilities of models A and B."""
    rng = np.random.default_rng(random_state)
    years = np.repeat(np.arange(2005, 2021), 24)
    stations = np.tile(np.repeat(list(STATION_RATES), 8), 16)
    rates = np.array([STATION_RATES[s] for s in stations])
    n, n_years = years.size, 16
    yi = np.repeat(np.arange(n_years), 24)
    year_shift = rng.normal(scale=0.6, size=n_years)[yi]  # moves the labels and both models in a year
    favor_a = rng.normal(scale=0.4, size=n_years)[yi]  # some years suit model A better
    y = (rng.random(n) < 1 / (1 + np.exp(-(np.log(rates / (1 - rates)) + year_shift)))).astype(int)
    signal = 1.4 * y + 0.5 * year_shift

    def model(skill: float, extra: NDArray[np.float64]) -> NDArray[np.float64]:
        noise = rng.normal(size=(1, n)) + 0.3 * rng.normal(size=(5, n))  # case noise plus seed noise
        return np.asarray(1 / (1 + np.exp(-(skill * signal + extra + noise - 1.0))), dtype=np.float64)

    return {
        "y": y,
        "years": years,
        "stations": stations,
        "base_rates": rates,
        "A": model(1.10, favor_a * (2 * y - 1)),
        "B": model(1.0, np.zeros(n)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Print the demo analysis; optionally save the archive."""
    ap = argparse.ArgumentParser(prog="python -m benchres.demo", description=__doc__.split("\n\n")[0])
    ap.add_argument("--save", default=None, help="also write the synthetic archive to this .npz file")
    ap.add_argument("--reps", type=int, default=200, help="simulated test sets per row of the coverage table")
    ap.add_argument("--seed", type=int, default=0, help="seed of the synthetic data and of the simulation")
    a = ap.parse_args(argv)
    d = make_data(a.seed)
    models = {"A": d["A"], "B": d["B"]}
    n_years = np.unique(d["years"]).size
    print(f"Synthetic benchmark: {d['y'].size} test cases, {n_years} years, 3 stations, 5 seeds per model\n")
    print(summary(report(d["y"], models, d["years"], pairs=[("A", "B")], assumptions=Assumptions(n_boot=500))))
    brier = cluster_robust_brier_delta(d["y"], d["A"], d["B"], d["years"])
    lo, hi = brier.ci()
    print(f"A-B: Brier difference {brier.delta:+.4f}, CR2 95% interval [{lo:+.4f}, {hi:+.4f}] (negative: A better)")
    cov = calibrate_design(d["years"], d["base_rates"], d["stations"], reps=a.reps, random_state=a.seed)
    print("\nBase rates: each station's long-run rate, known before training (not the test labels)")
    print(coverage_table(cov, cluster="year", strata="stations"))
    print("\nNot resolved means that a difference is not established, not that the models are equal.")
    if a.save:
        save_scores(
            a.save,
            d["y"],
            d["years"],
            models,
            strata=d["stations"],
            base_rates=d["base_rates"],
            clusters_key="years",
            strata_key="stations",
        )
        print(f"\nSaved {a.save}; next: python -m benchres.report {a.save} --pair A:B --calibrate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
