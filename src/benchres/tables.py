"""Read test predictions from a table in long format (CSV, Parquet) or from a NetCDF or Zarr dataset.

Most teams keep predictions in a table with one row per test case, model and training seed. :func:`read_long` turns
such a table into the :class:`~benchres.collect.ScoreArchive` that the rest of benchres uses, checking that every case
has one cluster and one label and that every model and seed scores every case exactly once.

Long format, one row per (case, model, seed); column names are arguments::

    case,cluster,label,model,seed,score
    17,2004,1,RF,0,0.81
    17,2004,1,RF,1,0.77
    17,2004,1,LSTM,0,0.64
    ...

A model without training randomness (e.g. a climatology) can use one seed. Optional columns: ``strata`` (e.g. the
station of each case) and ``base_rate`` (the expected share of positives, taken from training data, for the design
check). CSV needs no extra package; Parquet needs ``pyarrow`` (``pip install benchres[tables]``).

NetCDF (``.nc``) and Zarr (``.zarr``) datasets are read with ``xarray`` (``pip install benchres[xarray]``) in the
layout that is natural there: per-case variables over a ``case`` dimension and the scores as one variable over
``(model, seed, case)``, with the model names as the ``model`` coordinate.

Example
-------
>>> from benchres.tables import from_long
>>> arc = from_long({
...     "case": [1, 2, 1, 2], "cluster": [2001, 2002, 2001, 2002], "label": [1, 0, 1, 0],
...     "model": ["A", "A", "B", "B"], "seed": [0, 0, 0, 0], "score": [0.9, 0.2, 0.6, 0.4]})
>>> arc.y.tolist(), arc.clusters.tolist(), arc.scores["B"].tolist()
([1, 0], [2001, 2002], [[0.6, 0.4]])
"""

from __future__ import annotations

import csv
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from benchres._validation import as_groups
from benchres._version import __version__
from benchres.collect import SCHEMA, ScoreArchive, load_scores

#: Default column names of the long format, by role.
COLUMNS: dict[str, str] = {
    "case": "case",
    "cluster": "cluster",
    "label": "label",
    "model": "model",
    "seed": "seed",
    "score": "score",
}

_TABLE_SUFFIXES = {".csv": "csv", ".tsv": "tsv", ".parquet": "parquet", ".pq": "parquet"}
_XARRAY_SUFFIXES = {".nc": "netcdf", ".nc4": "netcdf", ".zarr": "zarr"}


def _coerce(values: list[str]) -> NDArray[Any]:
    """Return text from a CSV as integers, else floats, else strings."""
    for kind in (int, float):
        try:
            return np.array([kind(v) for v in values])
        except ValueError:
            continue
    return np.array(values)


def _column(table: Any, name: str, role: str) -> NDArray[Any]:
    try:
        col = table[name]
    except (KeyError, IndexError):
        raise KeyError(f"column {name!r} ({role}) not in the table") from None
    return np.asarray(col)


def _groups(table: Any, name: str, role: str) -> NDArray[Any]:
    """Return a column of cluster or stratum labels; a missing label is an error."""
    values = _column(table, name, role)
    return as_groups(values, values.size, f"column {name!r} ({role})")


def _first_order(values: NDArray[Any]) -> tuple[NDArray[Any], NDArray[np.intp]]:
    """Return the unique values in order of first appearance and the position of every row among them."""
    uniq, first, inv = np.unique(values, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(order.size, dtype=np.intp)
    rank[order] = np.arange(order.size)
    return uniq[order], rank[inv.ravel()]


def _per_case(values: NDArray[Any], pos: NDArray[np.intp], n: int, role: str) -> NDArray[Any]:
    """One value per case; every row of a case must carry the same one."""
    out = np.empty(n, dtype=values.dtype)
    out[pos] = values
    if not np.array_equal(out[pos], values):
        raise ValueError(f"every case must have a single {role}; some cases have several")
    return out


def from_long(
    table: Any,
    *,
    case: str = COLUMNS["case"],
    cluster: str = COLUMNS["cluster"],
    label: str = COLUMNS["label"],
    model: str = COLUMNS["model"],
    seed: str = COLUMNS["seed"],
    score: str = COLUMNS["score"],
    strata: str | None = None,
    base_rate: str | None = None,
) -> ScoreArchive:
    """Build a :class:`~benchres.collect.ScoreArchive` from columns in long format.

    ``table`` is anything indexed by column name: a ``dict`` of sequences, a pandas or polars data frame, or a
    ``pyarrow`` table. Cases and models keep their order of first appearance; seeds are sorted. Labels must be 0 or 1.
    Every (model, seed) pair must score every case exactly once: benchres does not handle missing predictions. A
    missing cluster or stratum label (an empty cell or NaN) is an error.
    """
    case_ids, pos = _first_order(_column(table, case, "case"))
    n = case_ids.size
    y = _per_case(_column(table, label, "label"), pos, n, "label")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    y = y.astype(np.int64)
    clusters = _per_case(_groups(table, cluster, "cluster"), pos, n, "cluster")
    strata_arr = None if strata is None else _per_case(_groups(table, strata, "strata"), pos, n, "stratum")
    rates = None
    if base_rate is not None:
        rates = _per_case(_column(table, base_rate, "base_rate").astype(np.float64), pos, n, "base rate")
        if not np.all((rates > 0) & (rates < 1)):
            raise ValueError("base rates must be in (0, 1)")
    names, model_pos = _first_order(_column(table, model, "model").astype(str))
    seeds = _column(table, seed, "seed")
    values = _column(table, score, "score").astype(np.float64)
    scores: dict[str, NDArray[np.float64]] = {}
    for k, name in enumerate(names.tolist()):
        rows = model_pos == k
        seed_ids, seed_pos = np.unique(seeds[rows], return_inverse=True)
        mat = np.full((seed_ids.size, n), np.nan)
        mat[seed_pos.ravel(), pos[rows]] = values[rows]
        if int(rows.sum()) != mat.size or np.isnan(mat).any():
            raise ValueError(
                f"model {name!r}: every seed must score every case exactly once "
                f"({seed_ids.size} seeds x {n} cases, {int(rows.sum())} rows)"
            )
        scores[name] = mat
    keys = {"labels": label, "clusters": cluster, "strata": strata, "base_rates": base_rate}
    meta = {"schema": SCHEMA, "benchres_version": __version__, "keys": keys, "models": list(scores), "format": "long"}
    return ScoreArchive(y, clusters, scores, strata_arr, rates, meta)


def _read_csv(path: Path, delimiter: str) -> dict[str, NDArray[Any]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh, delimiter=delimiter)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{path} is empty")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} has no rows")
    if any(len(r) != len(header) for r in rows):
        raise ValueError(f"{path}: every row must have {len(header)} fields")
    return {h: _coerce(list(c)) for h, c in zip(header, zip(*rows, strict=True), strict=True)}


def _read_parquet(path: Path) -> Any:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found,import-untyped,unused-ignore]
    except ImportError:  # pragma: no cover - depends on the environment
        raise ImportError("reading Parquet needs pyarrow: pip install benchres[tables]") from None
    table = pq.read_table(path)
    return {name: table.column(name).to_numpy() for name in table.column_names}


def from_xarray(
    ds: Any,
    *,
    score: str = "score",
    label: str = "label",
    cluster: str = "cluster",
    strata: str | None = None,
    base_rate: str | None = None,
    case_dim: str = "case",
    model_dim: str = "model",
    seed_dim: str = "seed",
) -> ScoreArchive:
    """Build a :class:`~benchres.collect.ScoreArchive` from an ``xarray.Dataset``.

    The per-case variables (``label``, ``cluster`` and the optional ``strata`` and ``base_rate``) lie along
    ``case_dim``; ``score`` lies along ``(model_dim, seed_dim, case_dim)`` in any order, and the coordinate of
    ``model_dim`` names the models. Missing scores (NaN) are refused.
    """
    for var in (score, label, cluster, *(v for v in (strata, base_rate) if v is not None)):
        if var not in ds:
            raise KeyError(f"variable {var!r} not in the dataset")
    sc = ds[score].transpose(model_dim, seed_dim, case_dim)
    values = np.asarray(sc.values, dtype=np.float64)
    if np.isnan(values).any():
        raise ValueError("the scores contain missing values; benchres does not handle missing predictions")
    names = [str(m) for m in np.asarray(sc[model_dim].values).tolist()]
    y = np.asarray(ds[label].transpose(case_dim).values)
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")

    def along_case(var: str | None) -> NDArray[Any] | None:
        return None if var is None else np.asarray(ds[var].transpose(case_dim).values)

    clusters = as_groups(ds[cluster].transpose(case_dim).values, y.size, f"variable {cluster!r} (cluster)")
    strata_arr = along_case(strata)
    if strata_arr is not None:
        strata_arr = as_groups(strata_arr, y.size, f"variable {strata!r} (strata)")
    rates = along_case(base_rate)
    if rates is not None:
        rates = rates.astype(np.float64)
        if not np.all((rates > 0) & (rates < 1)):
            raise ValueError("base rates must be in (0, 1)")
    keys = {"labels": label, "clusters": cluster, "strata": strata, "base_rates": base_rate}
    meta = {"schema": SCHEMA, "benchres_version": __version__, "keys": keys, "models": names, "format": "xarray"}
    scores = {name: values[k] for k, name in enumerate(names)}
    return ScoreArchive(y.astype(np.int64), clusters, scores, strata_arr, rates, meta)


def _open_xarray(path: Path, kind: str) -> Any:
    try:
        import xarray as xr  # type: ignore[import-not-found,import-untyped,unused-ignore]
    except ImportError:  # pragma: no cover - depends on the environment
        raise ImportError("reading NetCDF or Zarr needs xarray: pip install benchres[xarray]") from None
    return xr.open_zarr(path) if kind == "zarr" else xr.open_dataset(path)


def read_long(
    path: str | os.PathLike[str],
    *,
    columns: Mapping[str, str] | None = None,
    strata: str | None = None,
    base_rate: str | None = None,
) -> ScoreArchive:
    """Read a long-format table (``.csv``, ``.tsv``, ``.parquet``) or a NetCDF/Zarr dataset (``.nc``, ``.zarr``).

    ``columns`` renames roles, e.g. ``{"case": "id", "cluster": "year"}``; the roles are those of :data:`COLUMNS`.
    For NetCDF and Zarr, ``columns`` names variables (``score``, ``label``, ``cluster``) or dimensions (``case``,
    ``model``, ``seed``).
    """
    p = Path(path)
    names = dict(COLUMNS)
    unknown = sorted(set(columns or {}) - set(names))
    if unknown:
        raise ValueError(f"unknown column roles {unknown}; expected some of {sorted(names)}")
    names.update(columns or {})
    suffix = p.suffix.lower()
    if suffix in _XARRAY_SUFFIXES:
        ds = _open_xarray(p, _XARRAY_SUFFIXES[suffix])
        return from_xarray(
            ds,
            score=names["score"],
            label=names["label"],
            cluster=names["cluster"],
            strata=strata,
            base_rate=base_rate,
            case_dim=names["case"],
            model_dim=names["model"],
            seed_dim=names["seed"],
        )
    kind = _TABLE_SUFFIXES.get(suffix)
    if kind is None:
        raise ValueError(f"cannot read {p.name}: expected .csv, .tsv, .parquet, .nc or .zarr")
    table = _read_parquet(p) if kind == "parquet" else _read_csv(p, "\t" if kind == "tsv" else ",")
    return from_long(table, **names, strata=strata, base_rate=base_rate)


def read_scores(
    path: str | os.PathLike[str],
    *,
    labels_key: str | None = None,
    clusters_key: str | None = None,
    strata_key: str | None = None,
    columns: Mapping[str, str] | None = None,
) -> ScoreArchive:
    """Read scores from a ``.npz`` archive (:func:`~benchres.collect.load_scores`) or any format of :func:`read_long`.

    For tables, ``labels_key``, ``clusters_key`` and ``strata_key`` name the columns of the labels, clusters and
    strata, as they name the keys of an archive.
    """
    if Path(path).suffix.lower() == ".npz":
        return load_scores(path, labels_key=labels_key, clusters_key=clusters_key, strata_key=strata_key)
    cols = dict(columns or {})
    if labels_key:
        cols["label"] = labels_key
    if clusters_key:
        cols["cluster"] = clusters_key
    return read_long(path, columns=cols, strata=strata_key)


def to_long(arc: ScoreArchive) -> dict[str, NDArray[Any]]:
    """Return an archive as columns in long format, the inverse of :func:`from_long` (one row per case, model, seed)."""
    n = arc.y.size
    parts: dict[str, list[NDArray[Any]]] = {k: [] for k in ("case", "cluster", "label", "model", "seed", "score")}
    if arc.strata is not None:
        parts["strata"] = []
    for name, mat in arc.scores.items():
        for s, row in enumerate(np.atleast_2d(mat)):
            parts["case"].append(np.arange(n))
            parts["cluster"].append(arc.clusters)
            parts["label"].append(arc.y)
            parts["model"].append(np.full(n, name))
            parts["seed"].append(np.full(n, s))
            parts["score"].append(np.asarray(row, dtype=np.float64))
            if arc.strata is not None:
                parts["strata"].append(arc.strata)
    return {k: np.concatenate(v) for k, v in parts.items()}


__all__ = ["COLUMNS", "from_long", "from_xarray", "read_long", "read_scores", "to_long"]
