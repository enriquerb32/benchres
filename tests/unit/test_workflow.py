"""Workflow of 2.5.0: archive metadata and base rates, JSON output, the report command's options and the demo."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchres import (
    __version__,
    calibrate_design,
    cluster_robust_loss_delta,
    load_scores,
    save_scores,
)
from benchres import report as rp
from benchres._io import dump_json
from benchres.collect import META_KEY, SCHEMA
from benchres.demo import STATION_RATES, make_data
from benchres.demo import main as demo_main


@pytest.fixture(scope="module")
def demo() -> dict[str, np.ndarray]:
    return make_data(0)


@pytest.fixture
def archive(tmp_path: Path, demo: dict[str, np.ndarray]) -> Path:
    path = tmp_path / "s.npz"
    save_scores(
        path,
        demo["y"],
        demo["years"],
        {"A": demo["A"], "B": demo["B"]},
        strata=demo["stations"],
        base_rates=demo["base_rates"],
        clusters_key="years",
        strata_key="stations",
    )
    return path


def test_archive_records_its_keys_version_and_base_rates(archive: Path, demo: dict[str, np.ndarray]) -> None:
    arc = load_scores(archive)
    assert arc.meta is not None and arc.meta["schema"] == SCHEMA and arc.meta["benchres_version"] == __version__
    assert arc.meta["keys"] == {"labels": "y", "clusters": "years", "strata": "stations", "base_rates": "base_rates"}
    assert arc.meta["models"] == ["A", "B"] and set(arc.scores) == {"A", "B"}
    assert arc.base_rates is not None and np.allclose(arc.base_rates, demo["base_rates"])
    assert arc.strata is not None and set(arc.strata) == set(STATION_RATES)


def test_scalar_base_rate_and_errors(tmp_path: Path) -> None:
    y, c = np.array([0, 1, 0, 1]), np.array([1, 1, 2, 2])
    save_scores(tmp_path / "s.npz", y, c, {"A": np.ones(4)}, base_rates=0.3)
    arc = load_scores(tmp_path / "s.npz")
    assert arc.base_rates is not None and arc.base_rates.tolist() == [0.3] * 4 and arc.strata is None
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        save_scores(tmp_path / "s.npz", y, c, {"A": np.ones(4)}, base_rates=1.0)
    for name in (META_KEY, "base_rates"):
        with pytest.raises(ValueError, match="reserved"):
            save_scores(tmp_path / "s.npz", y, c, {name: np.ones(4)})


def test_newer_schema_is_refused(tmp_path: Path) -> None:
    meta = {"schema": SCHEMA + 1, "keys": {"labels": "y", "clusters": "c"}}
    np.savez(tmp_path / "new.npz", y=[0, 1], c=[1, 2], A=[0.1, 0.2], **{META_KEY: np.array(json.dumps(meta))})
    with pytest.raises(ValueError, match="schema"):
        load_scores(tmp_path / "new.npz")


def test_results_to_dict_and_json(tmp_path: Path, demo: dict[str, np.ndarray]) -> None:
    res = cluster_robust_loss_delta((demo["A"] - demo["y"]) ** 2, (demo["B"] - demo["y"]) ** 2, demo["years"])
    d = res.to_dict(0.90)
    assert d["ci"] == list(res.ci(0.90)) and d["level"] == 0.90 and d["p_value"] == res.p_value
    assert d["resolved"] == (d["ci"][0] > 0 or d["ci"][1] < 0)
    assert json.loads(res.to_json(tmp_path / "r.json")) == json.loads((tmp_path / "r.json").read_text())
    rows = calibrate_design(demo["years"], demo["base_rates"], reps=3)
    assert json.loads(rows[0].to_json())["scenario"] == rows[0].scenario == rows[0].to_dict()["scenario"]
    assert json.loads(dump_json({"a": np.int64(5), "b": np.arange(2)})) == {"a": 5, "b": [0, 1]}
    with pytest.raises(TypeError):
        dump_json({"a": object()})


def _run(args: list[str], capsys: pytest.CaptureFixture[str]) -> str:
    assert rp.main(args) == 0
    return capsys.readouterr().out


def test_cli_reads_keys_from_archive_and_skips_strata(archive: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_json = archive.with_suffix(".json")
    out = _run([str(archive), "--pair", "A:B", "--n-boot", "20", "--out", str(out_json)], capsys)
    res = json.loads(out_json.read_text())
    assert set(res["pairs"]) == {"A-B"} and res["benchres_version"] == __version__
    assert res["archive"]["keys"]["strata"] == "stations" and "prevalence=" in out


def test_cli_loss_metrics(archive: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_json = archive.with_suffix(".json")
    out = _run(
        [str(archive), "--pair", "A:B", "--metric", "squared", "--metric", "log", "--out", str(out_json)], capsys
    )
    res = json.loads(out_json.read_text())
    assert res["pairs"] == {} and set(res["losses"]) == {"squared", "log"} and "prevalence" not in res
    assert "A-B" in res["losses"]["log"] and "log loss d=" in out
    with pytest.raises(KeyError):
        rp.main([str(archive), "--pair", "A:Z", "--metric", "squared"])


@pytest.mark.parametrize(
    ("extra", "source"),
    [
        ([], "stored in the archive"),
        (["--base-rates", "0.3"], "given on the command line"),
    ],
)
def test_cli_calibrate_sources(
    archive: Path, capsys: pytest.CaptureFixture[str], extra: list[str], source: str
) -> None:
    out_json = archive.with_suffix(".json")
    args = [str(archive), "--pair", "A:B", "--n-boot", "20", "--calibrate", "--reps", "3", "--out", str(out_json)]
    out = _run([*args, *extra], capsys)
    cal = json.loads(out_json.read_text())["calibration"]
    assert cal["base_rates"] == source and cal["reps"] == 3 and len(cal["rows"]) == 8 and "true diff 0" in out


def test_cli_calibrate_from_test_labels_is_a_diagnostic(
    tmp_path: Path, demo: dict[str, np.ndarray], capsys: pytest.CaptureFixture[str]
) -> None:
    by_hand = tmp_path / "hand.npz"
    np.savez(by_hand, y=demo["y"], years=demo["years"], A=demo["A"], B=demo["B"], rates=demo["base_rates"])
    base = [str(by_hand), "--clusters", "years", "--pair", "A:B", "--n-boot", "20", "--calibrate", "--reps", "3"]
    out = _run([*base, "--base-rates", "rates"], capsys)  # an archive key: used as rates, not as a model
    assert "archive key 'rates'" in out
    with_strata = tmp_path / "strata.npz"
    np.savez(with_strata, y=demo["y"], years=demo["years"], A=demo["A"], B=demo["B"], strata=demo["stations"])
    for path in (by_hand, with_strata):
        args = [str(path), "--clusters", "years", "--pair", "A:B", "--metric", "squared", "--calibrate", "--reps", "3"]
        assert "diagnostic" in _run(args, capsys)
    with pytest.raises(SystemExit, match="neither a number"):
        rp.main([*base, "--base-rates", "nope"])


def test_demo_runs_and_saves_an_archive_the_cli_reads(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "demo.npz"
    assert demo_main(["--reps", "3", "--save", str(path)]) == 0
    out = capsys.readouterr().out
    assert "A-B: AUC difference" in out and "Brier difference" in out and "known before training" in out
    assert "not that the models are equal" in out and f"python -m benchres.report {path}" in out
    assert set(load_scores(path).scores) == {"A", "B"}
    assert demo_main(["--reps", "3"]) == 0
    assert "Saved" not in capsys.readouterr().out
