"""Unit tests for benchres.collect: per-seed predictions, per-case losses and the scores archive."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchres import (
    ScoreArchive,
    case_losses,
    cluster_robust_brier_delta,
    cluster_robust_loss_delta,
    load_scores,
    save_scores,
    seed_predictions,
)


class Toy:
    """Minimal estimator: a logistic score whose slope depends on the seed; no learning library needed."""

    def __init__(self, random_state: int = 0) -> None:
        self.random_state = random_state

    def get_params(self) -> dict[str, int]:
        return {"random_state": self.random_state}

    def set_params(self, **params: int) -> Toy:
        self.random_state = params["random_state"]
        return self

    def fit(self, x: np.ndarray, y: np.ndarray, weight: float = 1.0) -> Toy:
        self.w = weight * (1.0 + 0.1 * self.random_state)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = 1 / (1 + np.exp(-self.w * x[:, 0]))
        return np.column_stack([1 - p, p])


class NoParams:
    """An estimator with a random_state attribute but no get_params, and only decision_function."""

    random_state = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> NoParams:
        self.s = 1.0 if self.random_state is None else float(self.random_state)
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return self.s * x[:, 0]


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 2))
    return X, (X[:, 0] > 0).astype(int)


def test_seed_predictions_from_estimator_copies_and_seeds(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    proto = Toy()
    out = seed_predictions(proto, X[:20], y[:20], X[20:], seeds=[0, 1, 2])
    assert out.shape == (3, 20)
    assert proto.random_state == 0 and not hasattr(proto, "w")  # the prototype itself is never fitted
    assert not np.allclose(out[0], out[2])  # the seed reached the copy
    assert np.all((out > 0) & (out < 1))  # probability of class 1


def test_seed_predictions_factory_fit_params_and_methods(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    a = seed_predictions(lambda s: Toy(s), X[:20], y[:20], X[20:], seeds=range(2), fit_params={"weight": 2.0})
    assert np.allclose(
        seed_predictions(Toy, X[:20], y[:20], X[20:], seeds=[1]),
        seed_predictions(Toy(1), X[:20], y[:20], X[20:], seeds=[1]),
    )  # a class is a factory
    b = seed_predictions(lambda s: Toy(s), X[:20], y[:20], X[20:], seeds=range(2))
    assert not np.allclose(a, b)
    d = seed_predictions(NoParams(), X[:20], y[:20], X[20:], seeds=[3])
    assert np.allclose(d[0], 3.0 * X[20:, 0])  # decision_function chosen by "auto", random_state set as attribute

    class Deterministic:
        """No random_state at all: every seed gives the same predictions (e.g. a logistic regression)."""

        def fit(self, x: np.ndarray, y: np.ndarray) -> Deterministic:
            return self

        def predict(self, x: np.ndarray) -> np.ndarray:
            return x[:, 1]

    e = seed_predictions(Deterministic(), X[:20], y[:20], X[20:], seeds=range(2))
    assert np.allclose(e[0], e[1]) and np.allclose(e[0], X[20:, 1])  # "auto" falls back to predict


def test_seed_predictions_errors(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data
    with pytest.raises(ValueError, match="method"):
        seed_predictions(Toy(), X, y, X, method="score")
    with pytest.raises(ValueError, match="seed"):
        seed_predictions(Toy(), X, y, X, seeds=[])
    with pytest.raises(TypeError):
        seed_predictions(42, X, y, X)

    class Multi(Toy):
        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            return np.full((len(x), 3), 1 / 3)

    with pytest.raises(ValueError, match="two columns"):
        seed_predictions(Multi(), X, y, X)

    class TwoD(NoParams):
        def predict(self, x: np.ndarray) -> np.ndarray:
            return np.zeros((len(x), 2))

    with pytest.raises(ValueError, match="one value per test case"):
        seed_predictions(TwoD(), X, y, X, method="predict")

    class Ragged(NoParams):
        def decision_function(self, x: np.ndarray) -> np.ndarray:
            return np.zeros(len(x) + int(self.s))

    with pytest.raises(ValueError, match="different numbers"):
        seed_predictions(Ragged(), X, y, X, seeds=[1, 2])

    class NaN(NoParams):
        def decision_function(self, x: np.ndarray) -> np.ndarray:
            return np.full(len(x), np.nan)

    with pytest.raises(ValueError, match="non-finite"):
        seed_predictions(NaN(), X, y, X, seeds=[1])


def test_predict_proba_uses_the_column_of_class_one(data: tuple[np.ndarray, np.ndarray]) -> None:
    X, y = data

    class Reversed(Toy):
        def fit(self, x: np.ndarray, y: np.ndarray, weight: float = 1.0) -> Reversed:
            super().fit(x, y, weight)
            self.classes_ = np.array([1, 0])
            return self

        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            return super().predict_proba(x)[:, ::-1]

    assert np.allclose(seed_predictions(Reversed(), X, y, X, seeds=[0]), seed_predictions(Toy(), X, y, X, seeds=[0]))


def test_case_losses_values_and_brier_identity() -> None:
    y = np.array([0, 1, 1, 0])
    p = np.array([[0.2, 0.7, 0.4, 0.6], [0.1, 0.9, 0.8, 0.3]])
    assert np.allclose(case_losses(y, p), (p - y) ** 2)
    assert np.allclose(case_losses(y, p, "absolute"), np.abs(p - y))
    assert np.allclose(case_losses(y, p[0], "log"), -np.log([0.8, 0.7, 0.4, 0.4]))
    assert np.allclose(case_losses(y, p, "zero_one"), [[0, 0, 1, 1], [0, 0, 0, 0]])
    assert np.allclose(case_losses(y, p, "zero_one", threshold=0.35), [[0, 0, 0, 1], [0, 0, 0, 0]])
    assert np.isfinite(case_losses(y, [0.0, 1.0, 0.0, 1.0], "log")).all()  # clipped
    groups = np.array([0, 0, 1, 1])
    brier = cluster_robust_brier_delta(y, p[0], p[1], groups)
    loss = cluster_robust_loss_delta(case_losses(y, p[0]), case_losses(y, p[1]), groups)
    assert brier.delta == pytest.approx(loss.delta) and brier.se_cr2 == pytest.approx(loss.se_cr2)


def test_case_losses_errors() -> None:
    with pytest.raises(ValueError, match="loss must be"):
        case_losses([0, 1], [0.5, 0.5], "hinge")
    with pytest.raises(ValueError, match="shape"):
        case_losses([0, 1], [0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="finite"):
        case_losses([0, 1], [0.5, np.inf])
    with pytest.raises(ValueError, match="binary"):
        case_losses([0, 2], [0.5, 0.5], "log")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        case_losses([0, 1], [0.5, 1.5], "log")


def test_save_and_load_scores_round_trip(tmp_path: Path) -> None:
    y = np.array([0, 1, 0, 1])
    years = np.array([2001, 2001, 2002, 2002])
    stations = np.array(["A", "B", "A", "B"])
    path = tmp_path / "scores.npz"
    save_scores(path, y, years, {"RF": np.ones((3, 4)), "LR": np.zeros(4)}, strata=stations)
    arc = load_scores(path)
    assert isinstance(arc, ScoreArchive)
    assert arc.scores["RF"].shape == (3, 4) and arc.scores["LR"].shape == (1, 4)
    assert list(arc.strata) == list(stations) and list(arc.clusters) == list(years)
    save_scores(tmp_path / "plain.npz", y, years, {"RF": np.ones(4)}, clusters_key="years")
    plain = load_scores(tmp_path / "plain.npz", clusters_key="years")
    assert plain.strata is None and set(plain.scores) == {"RF"}
    assert load_scores(tmp_path / "plain.npz").clusters.tolist() == years.tolist()  # keys from the metadata
    np.savez(tmp_path / "hand.npz", y=y, years=years, RF=np.ones(4))
    with pytest.raises(KeyError):
        load_scores(tmp_path / "hand.npz")  # no metadata: the clusters key must be given


def test_save_scores_errors(tmp_path: Path) -> None:
    p = tmp_path / "s.npz"
    y, c = np.array([0, 1]), np.array([1, 2])
    with pytest.raises(ValueError, match="1-D"):
        save_scores(p, [[0, 1]], c, {"A": [0.1, 0.2]})
    with pytest.raises(ValueError, match="clusters"):
        save_scores(p, y, [1, 2, 3], {"A": [0.1, 0.2]})
    with pytest.raises(ValueError, match="strata"):
        save_scores(p, y, c, {"A": [0.1, 0.2]}, strata=[1])
    with pytest.raises(ValueError, match="at least one model"):
        save_scores(p, y, c, {})
    with pytest.raises(ValueError, match="reserved"):
        save_scores(p, y, c, {"y": [0.1, 0.2]})
    with pytest.raises(ValueError, match="shape"):
        save_scores(p, y, c, {"A": [0.1, 0.2, 0.3]})


def test_with_scikit_learn_and_report(tmp_path: Path) -> None:
    """End to end with a real scikit-learn estimator: seeds -> archive -> protocol report."""
    sk = pytest.importorskip("sklearn.ensemble")
    from benchres.report import report

    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(12), 25)
    X = rng.normal(size=(groups.size, 3)) + rng.normal(size=(12, 1))[groups]
    y = (X[:, 0] + rng.normal(size=groups.size) > 0).astype(int)
    train, test = groups < 6, groups >= 6
    rf = seed_predictions(sk.RandomForestClassifier(n_estimators=20), X[train], y[train], X[test], seeds=range(3))
    et = seed_predictions(sk.ExtraTreesClassifier(n_estimators=20), X[train], y[train], X[test], seeds=range(3))
    save_scores(tmp_path / "s.npz", y[test], groups[test], {"RF": rf, "ET": et})
    arc = load_scores(tmp_path / "s.npz")
    res = report(arc.y, arc.scores, arc.clusters, pairs=[("RF", "ET")])
    assert res["n_clusters"] == 6 and np.isfinite(res["pairs"]["RF-ET"]["se_cr2"])
