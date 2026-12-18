"""The scikit-learn example runs end to end and writes an archive that the report command reads."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

from benchres import load_scores

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sklearn_losses.py"


def test_sklearn_example_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("sklearn")
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    out = capsys.readouterr().out
    # the teaching point: treating cases as independent resolves a difference that CR2 does not
    assert "RF - Ridge, squared error" in out and "resolved: no   | independent cases" in out and "resolved: yes" in out
    arc = load_scores(tmp_path / "scores.npz", clusters_key="groups")
    assert set(arc.scores) == {"RF", "Logistic"} and arc.scores["RF"].shape == (5, arc.y.size)
    assert np.allclose(arc.scores["Logistic"], arc.scores["Logistic"][0])  # a deterministic model: equal seed rows
