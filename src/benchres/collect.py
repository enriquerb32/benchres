"""Collect test predictions and per-case losses in the layout that the rest of benchres expects.

Every comparison in benchres starts from the same three things, in the same row order: the test labels, one
cluster label per test case, and for each model one row of test predictions per training seed, an ``(S, n)`` array.
This module produces them from any estimator with the scikit-learn interface (``fit`` plus ``predict_proba``,
``decision_function`` or ``predict``), which also covers XGBoost, LightGBM and PyTorch wrappers such as skorch, and
stores them in the ``.npz`` archive that ``python -m benchres.report`` reads. It imports neither scikit-learn nor
any other learning library.

Example
-------
>>> import numpy as np
>>> from benchres import seed_predictions, case_losses, cluster_robust_loss_delta
>>> class Mean:                                       # any object with fit and predict
...     def __init__(self, seed): self.seed = seed
...     def fit(self, X, y): self.m = y.mean() + 0.01 * self.seed; return self
...     def predict(self, X): return np.full(len(X), self.m)
>>> rng = np.random.default_rng(0)
>>> X, y, groups = rng.normal(size=(60, 2)), rng.normal(size=60), np.repeat(np.arange(6), 10)
>>> pred = seed_predictions(Mean, X[:30], y[:30], X[30:], seeds=range(3), method="predict")
>>> pred.shape
(3, 30)
>>> res = cluster_robust_loss_delta(case_losses(y[30:], pred), case_losses(y[30:], pred + 0.1), groups[30:])
>>> bool(res.delta < 0)
True
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from benchres._version import __version__

_METHODS = ("auto", "predict_proba", "decision_function", "predict")
_LOSSES = ("squared", "absolute", "log", "zero_one")


def _model_for_seed(model: Any, seed: int) -> Any:
    """Return a fresh, unfitted model for one seed: ``model(seed)``, or a copy with ``random_state=seed``."""
    if hasattr(model, "fit") and not isinstance(model, type):  # an instance; a class is a factory
        est = copy.deepcopy(model)
        params = est.get_params() if hasattr(est, "get_params") else {}
        if "random_state" in params:
            est.set_params(random_state=seed)
        elif hasattr(est, "random_state"):
            est.random_state = seed
        return est
    if callable(model):
        return model(seed)
    raise TypeError("model must be an estimator with fit() or a callable seed -> estimator")


def _predict(est: Any, x: Any, method: str) -> NDArray[np.float64]:
    if method == "auto":
        method = next(
            (m for m in ("predict_proba", "decision_function", "predict") if hasattr(est, m)),
            "predict",
        )
    out = np.asarray(getattr(est, method)(x), dtype=np.float64)
    if method == "predict_proba":
        if out.ndim != 2 or out.shape[1] != 2:
            raise ValueError(f"predict_proba must return two columns (binary task), got shape {out.shape}")
        classes = list(getattr(est, "classes_", [0, 1]))
        out = out[:, classes.index(1) if 1 in classes else 1]
    if out.ndim != 1:
        raise ValueError(f"{method} must return one value per test case, got shape {out.shape}")
    return out


def seed_predictions(
    model: Any,
    x_train: Any,
    y_train: Any,
    x_test: Any,
    seeds: Iterable[int] = range(5),
    *,
    method: str = "auto",
    fit_params: Mapping[str, Any] | None = None,
) -> NDArray[np.float64]:
    """Fit one model per training seed and return its test predictions as an ``(S, n_test)`` array.

    ``model`` is either an unfitted estimator, copied for every seed with ``random_state`` set to the seed when it
    has that parameter, or a callable ``seed -> unfitted estimator``, such as a class whose constructor takes the
    seed (use a factory to seed anything else, e.g. ``torch.manual_seed`` inside it). ``method`` picks the
    prediction: ``"auto"`` uses ``predict_proba`` (probability of class 1), then ``decision_function``, then
    ``predict``. For a regression use ``"predict"``.

    The rows of the result follow ``seeds``; its columns follow ``x_test``, which must be in the same order as the
    test labels and cluster labels passed to the comparison functions.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError("at least one seed is required")
    rows = []
    for s in seeds:
        est = _model_for_seed(model, s)
        est.fit(x_train, y_train, **dict(fit_params or {}))
        rows.append(_predict(est, x_test, method))
    if len({r.size for r in rows}) != 1:
        raise ValueError("the seeds returned different numbers of test predictions")
    out = np.vstack(rows)
    if not np.all(np.isfinite(out)):
        raise ValueError("predictions contain non-finite values")
    return out


def case_losses(
    y: ArrayLike, predictions: ArrayLike, loss: str = "squared", *, threshold: float = 0.5, eps: float = 1e-15
) -> NDArray[np.float64]:
    """Per-case losses, one row per seed, for :func:`benchres.cluster_robust_loss_delta`.

    ``loss`` is ``"squared"`` (mean squared error; the Brier score for probabilities), ``"absolute"``,
    ``"log"`` (binary log-loss of probabilities, clipped to ``[eps, 1 - eps]``) or ``"zero_one"`` (one minus the
    accuracy at ``threshold``). Each of them is a mean of per-case losses, so its CR2 interval needs no linearization.
    """
    if loss not in _LOSSES:
        raise ValueError(f"loss must be one of {_LOSSES}, got {loss!r}")
    target = np.asarray(y, dtype=np.float64)
    pred = np.atleast_2d(np.asarray(predictions, dtype=np.float64))
    if target.ndim != 1 or pred.ndim != 2 or pred.shape[1] != target.size:
        raise ValueError(
            f"predictions must have shape (n,) or (S, n) with n={target.size}, got {np.shape(predictions)}"
        )
    if not (np.all(np.isfinite(target)) and np.all(np.isfinite(pred))):
        raise ValueError("labels and predictions must be finite")
    if loss in ("log", "zero_one") and not np.all(np.isin(target, (0.0, 1.0))):
        raise ValueError(f"{loss} loss needs binary 0/1 labels")
    if loss == "squared":
        out = (pred - target) ** 2
    elif loss == "absolute":
        out = np.abs(pred - target)
    elif loss == "log":
        if np.min(pred) < 0 or np.max(pred) > 1:
            raise ValueError("log loss needs probabilities in [0, 1]")
        p = np.clip(pred, eps, 1 - eps)
        out = -(target * np.log(p) + (1 - target) * np.log1p(-p))
    else:
        out = ((pred >= threshold).astype(np.float64) != target).astype(np.float64)
    return np.asarray(out, dtype=np.float64)


META_KEY = "__benchres__"
"""Key of the JSON metadata that :func:`save_scores` writes into every archive."""
SCHEMA = 1
_DEFAULT_KEYS = {"labels": "y", "clusters": "clusters", "strata": "strata", "base_rates": "base_rates"}


@dataclass(frozen=True)
class ScoreArchive:
    """Contents of a scores archive: labels, cluster labels, one ``(S, n)`` array per model and optional extras.

    ``base_rates`` are the expected shares of positives per case that the user stored for a design check made without
    the test labels; ``meta`` is the metadata written by :func:`save_scores` (``None`` for archives made by hand).
    """

    y: NDArray[Any]
    clusters: NDArray[Any]
    scores: dict[str, NDArray[np.float64]]
    strata: NDArray[Any] | None = None
    base_rates: NDArray[np.float64] | None = None
    meta: dict[str, Any] | None = None


def _per_case(values: ArrayLike, n: int, name: str) -> NDArray[Any]:
    arr = np.asarray(values)
    if arr.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
    return arr


def save_scores(
    path: str | os.PathLike[str],
    y: ArrayLike,
    clusters: ArrayLike,
    scores: Mapping[str, ArrayLike],
    *,
    strata: ArrayLike | None = None,
    base_rates: ArrayLike | float | None = None,
    labels_key: str = "y",
    clusters_key: str = "clusters",
    strata_key: str = "strata",
) -> None:
    """Write labels, clusters, per-seed scores and optional extras to one ``.npz`` file, checking their shapes.

    ``strata`` gives the stratum of every case (e.g. its station). ``base_rates`` is the expected share of positives,
    one number or one per case, taken from training, validation or historical data; ``python -m benchres.report
    --calibrate`` then uses it instead of the test labels. The archive also stores, under :data:`META_KEY`, the
    benchres version, a schema number, the keys and the model names, so that ``load_scores`` and the report command
    find everything without being told the keys.
    """
    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {labels.shape}")
    n = labels.size
    arrays: dict[str, NDArray[Any]] = {labels_key: labels, clusters_key: _per_case(clusters, n, "clusters")}
    keys: dict[str, str | None] = {"labels": labels_key, "clusters": clusters_key, "strata": None, "base_rates": None}
    if strata is not None:
        arrays[strata_key] = _per_case(strata, n, "strata")
        keys["strata"] = strata_key
    if base_rates is not None:
        rates = np.broadcast_to(np.asarray(base_rates, dtype=np.float64), (n,)).copy()
        if not np.all((rates > 0) & (rates < 1)):
            raise ValueError("base_rates must be in (0, 1)")
        arrays[_DEFAULT_KEYS["base_rates"]] = rates
        keys["base_rates"] = _DEFAULT_KEYS["base_rates"]
    if not scores:
        raise ValueError("at least one model is required")
    reserved = {labels_key, clusters_key, strata_key, _DEFAULT_KEYS["base_rates"], META_KEY}
    for name, s in scores.items():
        if name in reserved:
            raise ValueError(f"model name {name!r} clashes with a reserved key")
        mat = np.atleast_2d(np.asarray(s, dtype=np.float64))
        if mat.ndim != 2 or mat.shape[1] != n:
            raise ValueError(f"scores of {name!r} must have shape (n,) or (S, n) with n={n}, got {np.shape(s)}")
        arrays[name] = mat
    meta = {"schema": SCHEMA, "benchres_version": __version__, "keys": keys, "models": list(scores)}
    arrays[META_KEY] = np.array(json.dumps(meta))
    np.savez(path, **arrays)  # type: ignore[arg-type]


def load_scores(
    path: str | os.PathLike[str],
    *,
    labels_key: str | None = None,
    clusters_key: str | None = None,
    strata_key: str | None = None,
) -> ScoreArchive:
    """Read an archive written by :func:`save_scores`, or by hand with ``np.savez``.

    Keys that are not given come from the archive's metadata or, without metadata, default to ``y``, ``clusters`` and
    ``strata``. Every other array, except ``base_rates``, is a model.
    """
    with np.load(path) as z:
        files = set(z.files)
        meta: dict[str, Any] | None = json.loads(str(z[META_KEY])) if META_KEY in files else None
        if meta is not None and meta.get("schema", 0) > SCHEMA:
            raise ValueError(f"{path} uses archive schema {meta['schema']}; this benchres reads up to {SCHEMA}")
        stored: dict[str, str | None] = dict(_DEFAULT_KEYS) if meta is None else meta["keys"]
        given = {"labels": labels_key, "clusters": clusters_key, "strata": strata_key}
        keys = {k: given.get(k) or stored.get(k) for k in _DEFAULT_KEYS}
        for role in ("labels", "clusters"):
            if keys[role] not in files:
                raise KeyError(f"{keys[role]!r} ({role}) not in {path}")
        extras = {k: z[keys[k]] if keys[k] in files else None for k in ("strata", "base_rates")}
        skip = {*keys.values(), META_KEY}
        scores = {k: np.atleast_2d(z[k]) for k in z.files if k not in skip}
        rates = extras["base_rates"]
        return ScoreArchive(
            z[keys["labels"]],
            z[keys["clusters"]],
            scores,
            extras["strata"],
            None if rates is None else rates.astype(np.float64),
            meta,
        )


__all__: list[str] = [
    "META_KEY",
    "SCHEMA",
    "ScoreArchive",
    "case_losses",
    "load_scores",
    "save_scores",
    "seed_predictions",
]
