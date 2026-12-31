"""Input checks shared by the public functions."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def check_open_unit(value: float, name: str) -> None:
    """Raise unless ``0 < value < 1`` (confidence levels, test sizes, power, prevalences)."""
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be in (0, 1), got {value}")


def as_labels(y: ArrayLike) -> NDArray[np.bool_]:
    """Return binary labels as a boolean vector; raise if they are not 0/1 or one class is missing."""
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {arr.shape}")
    values = np.unique(arr)
    if not np.all(np.isin(values, (0, 1))):
        raise ValueError(f"labels must be binary 0/1, got values {values[:5]}")
    if values.size < 2:
        raise ValueError("labels must contain both classes")
    return arr.astype(bool)


def as_score_matrix(scores: ArrayLike, n: int, name: str = "scores") -> NDArray[np.float64]:
    """Return scores as a (k, n) float matrix; a 1-D vector becomes a single row."""
    arr = np.atleast_2d(np.asarray(scores, dtype=np.float64))
    if arr.ndim != 2 or arr.shape[1] != n:
        raise ValueError(f"{name} must have shape (n,) or (k, n) with n={n}, got {np.shape(scores)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def check_two_per_class(labels: NDArray[np.bool_]) -> None:
    """Raise unless both classes have two cases: the DeLong variance divides by ``n_pos - 1`` and ``n_neg - 1``."""
    n_pos = int(labels.sum())
    n_neg = labels.size - n_pos
    if min(n_pos, n_neg) < 2:
        raise ValueError(f"the DeLong variance needs at least two positives and two negatives, got {n_pos} and {n_neg}")


_MISSING_TEXT = ("", "nan", "NaN")  # an empty cell, and how NumPy and pandas write a missing value as text


def _missing(arr: NDArray[Any]) -> NDArray[np.bool_]:
    """Mark the missing labels: NaN, NaT, None, pandas.NA and empty text."""
    kind = arr.dtype.kind
    if kind in "fc":
        return np.asarray(np.isnan(arr))
    if kind in "mM":
        return np.asarray(np.isnat(arr))
    if kind == "U":
        return np.isin(np.char.strip(arr), _MISSING_TEXT)
    if kind == "O":
        return np.array([_is_missing(v) for v in arr], dtype=np.bool_)
    return np.zeros(arr.shape, dtype=np.bool_)


def _is_missing(value: Any) -> bool:
    if value is None or type(value).__name__ in ("NAType", "NaTType"):
        return True
    if isinstance(value, str):
        return value.strip() in _MISSING_TEXT
    return isinstance(value, float) and value != value


def as_groups(values: ArrayLike, n: int, name: str) -> NDArray[np.generic]:
    """Return group labels (clusters, strata) as a 1-D array of length n; raise if any label is missing.

    ``np.unique`` puts all missing labels in one group, so without this check cases of unknown clusters would be
    analysed as one more cluster.
    """
    arr = np.asarray(values)
    if arr.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
    # an object array may not sort (None against str), so it is checked case by case; otherwise its groups suffice
    if _missing(arr if arr.dtype.kind == "O" else np.unique(arr)).any():
        raise ValueError(
            f"{name}: {int(_missing(arr).sum())} of {n} labels are missing (NaN, None or empty); "
            "give them a label or drop those cases for every model"
        )
    return arr


def as_clusters(clusters: ArrayLike, n: int, name: str = "clusters") -> NDArray[np.generic]:
    """Return cluster labels as a 1-D array of length n with at least two clusters and no missing label."""
    arr = as_groups(clusters, n, name)
    if np.unique(arr).size < 2:
        raise ValueError("at least two clusters are required")
    return arr


def as_paired(
    y: ArrayLike,
    scores_a: ArrayLike,
    scores_b: ArrayLike,
    clusters: ArrayLike,
    names: tuple[str, str] = ("scores_a", "scores_b"),
) -> tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64], NDArray[np.generic]]:
    """Validate the inputs of a paired, clustered comparison: labels, two score matrices and clusters."""
    labels = as_labels(y)
    return (
        labels,
        as_score_matrix(scores_a, labels.size, names[0]),
        as_score_matrix(scores_b, labels.size, names[1]),
        as_clusters(clusters, labels.size),
    )
