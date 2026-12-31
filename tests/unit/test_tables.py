"""Long tables (CSV, TSV, Parquet) and NetCDF/Zarr datasets read into the same archive as a .npz file (2.6.0)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from benchres import from_long, load_scores, read_long, read_scores, save_scores, to_long
from benchres.demo import make_data
from benchres.tables import _coerce, from_xarray


@pytest.fixture(scope="module")
def demo() -> dict[str, np.ndarray]:
    return make_data()


@pytest.fixture
def npz(tmp_path: Path, demo: dict[str, np.ndarray]) -> Path:
    path = tmp_path / "s.npz"
    save_scores(path, demo["y"], demo["years"], {"A": demo["A"], "B": demo["B"]}, strata=demo["stations"])
    return path


def _write(path: Path, cols: dict[str, np.ndarray], delimiter: str = ",") -> Path:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=delimiter)
        w.writerow(list(cols))
        w.writerows(zip(*(c.tolist() for c in cols.values()), strict=True))
    return path


def _same(a, b) -> None:
    assert np.array_equal(a.y, b.y) and np.array_equal(a.clusters, b.clusters)
    assert list(a.scores) == list(b.scores)
    for k in a.scores:
        assert np.allclose(a.scores[k], b.scores[k], rtol=0, atol=1e-15)
    assert (a.strata is None) == (b.strata is None)
    if a.strata is not None:
        assert np.array_equal(a.strata, b.strata)


def test_long_round_trip(npz: Path) -> None:
    arc = load_scores(npz)
    back = from_long(to_long(arc), strata="strata")
    _same(arc, back)
    assert back.meta is not None and back.meta["format"] == "long" and back.meta["models"] == ["A", "B"]


def test_round_trip_without_strata(tmp_path: Path, demo: dict[str, np.ndarray]) -> None:
    path = tmp_path / "n.npz"
    save_scores(path, demo["y"], demo["years"], {"A": demo["A"]})
    arc = load_scores(path)
    cols = to_long(arc)
    assert "strata" not in cols and cols["case"].size == demo["A"].size
    _same(arc, from_long(cols))


def test_rows_in_any_order_and_first_appearance(npz: Path) -> None:
    cols = to_long(load_scores(npz))
    perm = np.random.default_rng(1).permutation(cols["case"].size)
    shuffled = {k: v[perm] for k, v in cols.items()}
    arc = from_long(shuffled, strata="strata")
    # cases follow their first appearance in the table, and every column follows them together
    order = np.asarray([int(c) for c in dict.fromkeys(shuffled["case"].tolist())])
    ref = load_scores(npz)
    assert np.array_equal(arc.y, ref.y[order]) and np.array_equal(arc.clusters, ref.clusters[order])
    assert np.allclose(arc.scores["A"], ref.scores["A"][:, order])


def test_csv_tsv_and_renamed_columns(tmp_path: Path, npz: Path) -> None:
    ref = load_scores(npz)
    cols = to_long(ref)
    _same(ref, read_long(_write(tmp_path / "s.csv", cols), strata="strata"))
    _same(ref, read_long(_write(tmp_path / "s.tsv", cols, "\t"), strata="strata"))
    renamed = {"id" if k == "case" else "year" if k == "cluster" else k: v for k, v in cols.items()}
    path = _write(tmp_path / "r.csv", renamed)
    _same(ref, read_long(path, columns={"case": "id", "cluster": "year"}, strata="strata"))
    # read_scores: the npz keys and the table columns are named the same way
    _same(ref, read_scores(npz))
    _same(ref, read_scores(path, clusters_key="year", strata_key="strata", columns={"case": "id"}))
    relabeled = _write(tmp_path / "l.csv", {"y" if k == "label" else k: v for k, v in cols.items()})
    assert np.array_equal(read_scores(relabeled, labels_key="y").y, ref.y)


def test_base_rates_and_single_seed(tmp_path: Path) -> None:
    cols = {
        "case": np.array(["a", "b", "a", "b"]),
        "cluster": np.array([1, 2, 1, 2]),
        "label": np.array([1, 0, 1, 0]),
        "model": np.array(["clim", "clim", "rf", "rf"]),
        "seed": np.array([0, 0, 7, 7]),
        "score": np.array([0.3, 0.3, 0.8, 0.1]),
        "rate": np.array([0.3, 0.2, 0.3, 0.2]),
    }
    arc = from_long(cols, base_rate="rate")
    assert arc.base_rates is not None and arc.base_rates.tolist() == [0.3, 0.2]
    assert arc.scores["clim"].shape == (1, 2) and arc.scores["rf"].tolist() == [[0.8, 0.1]]
    with pytest.raises(ValueError, match="base rates must be in"):
        from_long({**cols, "rate": np.array([0.3, 1.0, 0.3, 1.0])}, base_rate="rate")


def test_coerce_types() -> None:
    assert _coerce(["1", "2"]).dtype.kind == "i"
    assert _coerce(["1", "2.5"]).dtype.kind == "f"
    assert _coerce(["2004", "x"]).dtype.kind == "U"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"label": [1, 0, 0, 0]}, "single label"),
        ({"cluster": [1, 2, 3, 2]}, "single cluster"),
        ({"cluster": [1.0, np.nan, 1.0, np.nan]}, r"column 'cluster' \(cluster\): 2 of 4 labels are missing"),
        ({"cluster": ["1", "", "1", ""]}, r"column 'cluster' \(cluster\): 2 of 4 labels are missing"),
        ({"label": [2, 0, 2, 0]}, "labels must be 0 or 1"),
        ({"seed": [0, 0, 0, 1]}, "every seed must score every case exactly once"),
        ({"case": ["a", "a", "a", "b"]}, "single label"),
    ],
)
def test_long_errors(change: dict[str, list], message: str) -> None:
    cols = {
        "case": ["a", "b", "a", "b"],
        "cluster": [1, 2, 1, 2],
        "label": [1, 0, 1, 0],
        "model": ["A", "A", "B", "B"],
        "seed": [0, 0, 0, 0],
        "score": [0.9, 0.1, 0.6, 0.4],
    }
    with pytest.raises(ValueError, match=message):
        from_long({**cols, **change})


def test_duplicate_and_missing_rows() -> None:
    base = {"case": [1, 2, 1, 1], "cluster": [1, 2, 1, 1], "label": [1, 0, 1, 1], "model": ["A", "A", "B", "B"]}
    with pytest.raises(ValueError, match="exactly once"):  # B scores case 1 twice and case 2 never
        from_long({**base, "seed": [0, 0, 0, 0], "score": [0.9, 0.1, 0.6, 0.6]})
    with pytest.raises(KeyError, match="column 'score' \\(score\\)"):
        from_long(base | {"seed": [0, 0, 0, 0]})


def test_file_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"cannot read s\.xlsx"):
        read_long(tmp_path / "s.xlsx")
    with pytest.raises(ValueError, match="unknown column roles"):
        read_long(tmp_path / "s.csv", columns={"prob": "p"})
    (tmp_path / "e.csv").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="is empty"):
        read_long(tmp_path / "e.csv")
    (tmp_path / "h.csv").write_text("case,cluster\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has no rows"):
        read_long(tmp_path / "h.csv")
    (tmp_path / "r.csv").write_text("case,cluster\n1,2\n3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="every row must have 2 fields"):
        read_long(tmp_path / "r.csv")


def test_parquet(tmp_path: Path, npz: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    ref = load_scores(npz)
    path = tmp_path / "s.parquet"
    pq.write_table(pa.table(to_long(ref)), path)
    _same(ref, read_long(path, strata="strata"))


def _dataset(ref):
    xr = pytest.importorskip("xarray")
    names = list(ref.scores)
    return xr.Dataset(
        {
            "score": (("seed", "model", "case"), np.stack([ref.scores[m] for m in names], axis=1)),
            "label": ("case", ref.y),
            "cluster": ("case", ref.clusters),
            "station": ("case", ref.strata.astype(str)),
            "rate": ("case", np.full(ref.y.size, 0.3)),
        },
        coords={"model": names},
    )


@pytest.mark.filterwarnings("ignore:Failed to open Zarr store with consolidated metadata:RuntimeWarning")
def test_xarray_netcdf_and_zarr(tmp_path: Path, npz: Path) -> None:
    ref = load_scores(npz)
    ds = _dataset(ref)
    arc = from_xarray(ds, strata="station", base_rate="rate")
    _same(ref, arc)
    assert arc.base_rates is not None and np.allclose(arc.base_rates, 0.3)
    assert arc.meta is not None and arc.meta["format"] == "xarray"
    nc = tmp_path / "s.nc"
    ds.to_netcdf(nc, engine="scipy")
    _same(ref, read_long(nc, strata="station"))
    pytest.importorskip("zarr")
    zp = tmp_path / "s.zarr"
    ds.to_zarr(zp, consolidated=False)
    _same(ref, read_long(zp, strata="station"))


def test_xarray_errors(npz: Path) -> None:
    ref = load_scores(npz)
    ds = _dataset(ref)
    with pytest.raises(KeyError, match="'probs' not in the dataset"):
        from_xarray(ds, score="probs")
    bad = ds.copy()
    bad["score"] = bad["score"].where(bad["case"] != 0)
    with pytest.raises(ValueError, match="missing values"):
        from_xarray(bad)
    bad = ds.assign(label=("case", np.full(ref.y.size, 2)))
    with pytest.raises(ValueError, match="labels must be 0 or 1"):
        from_xarray(bad)
    bad = ds.assign(rate=("case", np.full(ref.y.size, 1.5)))
    with pytest.raises(ValueError, match="base rates must be in"):
        from_xarray(bad, base_rate="rate")
