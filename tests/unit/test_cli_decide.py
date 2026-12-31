"""The report command with --decide and the --fail-unless gate (2.6.0)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from benchres import decide, load_scores, save_scores, to_long
from benchres import report as rp
from benchres.demo import make_data


def _clear(tmp_path: Path) -> Path:
    """NEW clearly better than OLD on 20 clusters; DET is deterministic (one run)."""
    rng = np.random.default_rng(3)
    years = np.repeat(np.arange(20), 30)
    y = (rng.random(years.size) < 0.4).astype(int)
    new = 1 / (1 + np.exp(-(2.5 * y - 1.2 + 0.6 * rng.normal(size=(4, y.size)))))
    old = 1 / (1 + np.exp(-(0.6 * y - 0.3 + 0.6 * rng.normal(size=(4, y.size)))))
    det = 1 / (1 + np.exp(-(0.5 * y + rng.normal(size=y.size))))
    stations = np.tile(np.repeat(["n", "s"], 15), 20)
    path = tmp_path / "clear.npz"
    save_scores(path, y, years, {"NEW": new, "OLD": old, "DET": det, "ONE": new[:1]}, strata=stations)
    return path


def _main(args: list[str]) -> int:
    return rp.main([*args, "--n-boot", "50"])


def test_decide_prints_verdicts_and_writes_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path, out = _clear(tmp_path), tmp_path / "v.json"
    args = [str(path), "--pair", "NEW:OLD", "--metric", "auc", "--metric", "within", "--metric", "log"]
    assert _main([*args, "--decide", "--margin", "0.01", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "NEW vs OLD: NEW is better than OLD." in text and "within AUC" in text
    res = json.loads(out.read_text(encoding="utf-8"))
    v = res["decide"]["NEW-OLD"]
    assert v["outcome"] == "better" and v["winner"] == "NEW" and v["label"].startswith("resolved before Holm")
    assert "relevant" in v["codes"] and "procedure" in v["codes"]  # seeds of both models are independent
    assert [m["metric"] for m in v["metrics"]] == ["auc", "within", "log"]
    assert [m["lower_is_better"] for m in v["metrics"]] == [False, False, True]
    assert "gate" not in res and "within" in res and "log" in res["losses"]


def test_decide_matches_the_library(tmp_path: Path) -> None:
    path, out = _clear(tmp_path), tmp_path / "v.json"
    _main([str(path), "--pair", "NEW:OLD", "--pair", "OLD:DET", "--family", "NEW:OLD", "--family", "OLD:DET",
           "--deterministic", "DET", "--decide", "--plan-for", "auc=0.02", "--out", str(out)])  # fmt: skip
    res = json.loads(out.read_text(encoding="utf-8"))
    arc = load_scores(path)
    from benchres import cluster_robust_delta

    fam = {
        p: {"auc": cluster_robust_delta(arc.y, arc.scores[p[0]], arc.scores[p[1]], arc.clusters)}
        for p in [("NEW", "OLD"), ("OLD", "DET")]
    }
    lib = decide(fam, n_clusters=20, plan_for=0.02)
    for (a, b), v in lib.items():
        got = res["decide"][f"{a}-{b}"]
        assert got["outcome"] == v.outcome and got["p_holm"] == pytest.approx(v.p_holm)
        assert got["family_size"] == 2


@pytest.mark.parametrize(
    ("pair", "rule", "extra", "status"),
    [
        ("NEW:OLD", "better", [], 0),
        ("OLD:NEW", "better", [], 1),  # OLD is the loser: the gate fails although the verdict is "better"
        ("NEW:OLD", "relevant", ["--margin", "0.01"], 0),
        ("NEW:OLD", "relevant", ["--margin", "0.5"], 1),  # better, but not by more than the margin
        ("NEW:OLD", "not-worse", ["--margin", "0.01"], 0),
        ("OLD:NEW", "not-worse", ["--margin", "0.01"], 1),
    ],
)
def test_gate(
    tmp_path: Path, pair: str, rule: str, extra: list[str], status: int, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "g.json"
    assert _main([str(_clear(tmp_path)), "--pair", pair, "--fail-unless", rule, *extra, "--out", str(out)]) == status
    gate = json.loads(out.read_text(encoding="utf-8"))["gate"]
    assert gate["rule"] == rule and gate["passed"] is (status == 0)
    assert ("gate --fail-unless " + rule + ": " + ("pass" if status == 0 else "FAIL")) in capsys.readouterr().out


def test_equivalent_passes_not_worse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # the same model with its seeds in another order: equivalent within the margin, so also not worse
    path = tmp_path / "same.npz"
    d = make_data()
    save_scores(path, d["y"], d["years"], {"A": d["A"], "A2": d["A"][::-1]})
    args = [str(path), "--pair", "A:A2", "--margin", "0.2", "--fail-unless", "not-worse"]
    assert _main(args) == 0
    assert "equivalent within +/-0.2" in capsys.readouterr().out


def test_seed_variance_only_when_valid(tmp_path: Path) -> None:
    path, out = _clear(tmp_path), tmp_path / "s.json"
    args = [str(path), "--pair", "NEW:OLD", "--pair", "NEW:ONE", "--pair", "NEW:DET", "--shared", "NEW:OLD"]
    _main([*args, "--deterministic", "DET", "--decide", "--out", str(out)])
    v = json.loads(out.read_text(encoding="utf-8"))["decide"]
    assert v["NEW-OLD"]["trained_models_only"] is None  # shared seeds: no seed variance
    assert v["NEW-ONE"]["trained_models_only"] is None  # one run, not declared deterministic
    assert v["NEW-DET"]["trained_models_only"] is not None


def test_calibrate_feeds_the_design_coverage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "c.json"
    assert _main([str(_clear(tmp_path)), "--pair", "NEW:OLD", "--decide", "--calibrate", "--reps", "20",
                  "--out", str(out)]) in (0, 1)  # fmt: skip
    res = json.loads(out.read_text(encoding="utf-8"))
    low = min(r["coverage_cr2"] for r in res["calibration"]["rows"])
    assert res["decide"]["NEW-OLD"]["exploratory"] is (low < 0.93)


def test_table_input_and_columns(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    arc = load_scores(_clear(tmp_path))
    cols = to_long(arc)
    cols["year"] = cols.pop("cluster")
    path = tmp_path / "p.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(list(cols))
        w.writerows(zip(*(c.tolist() for c in cols.values()), strict=True))
    assert _main([str(path), "--column", "cluster=year", "--strata", "strata", "--pair", "NEW:OLD", "--decide"]) == 0
    assert "NEW is better than OLD" in capsys.readouterr().out
    assert _main([str(path), "--clusters", "year", "--pair", "NEW:OLD"]) == 0


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--fail-unless", "relevant"], "needs --margin"),
        (["--decide", "--margin", "0.01", "--margin", "0.02"], "METRIC=VALUE"),
        (["--decide", "--margin", "big"], "is not a number"),
        (["--decide", "--plan-for", "auc=x"], "is not a number"),
        (["--column", "cluster"], "expected ROLE=NAME"),
    ],
)
def test_cli_errors(tmp_path: Path, extra: list[str], message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        _main([str(_clear(tmp_path)), "--pair", "NEW:OLD", *extra])


def test_within_needs_strata(tmp_path: Path) -> None:
    d = make_data()
    path = tmp_path / "n.npz"
    save_scores(path, d["y"], d["years"], {"A": d["A"], "B": d["B"]})
    with pytest.raises(SystemExit, match="needs strata"):
        _main([str(path), "--pair", "A:B", "--metric", "within"])


def test_exploratory_verdict_never_passes_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # before: the gate ignored the design check and let an exploratory verdict through
    import dataclasses

    real = rp.calibrate_design
    path, out = _clear(tmp_path), tmp_path / "g.json"
    for coverage, status in ((0.80, 1), (0.95, 0)):
        monkeypatch.setattr(
            rp,
            "calibrate_design",
            lambda *a, c=coverage, **k: [dataclasses.replace(r, coverage_cr2=c) for r in real(*a, **{**k, "reps": 5})],
        )
        for rule in (["better"], ["relevant", "--margin", "0.01"], ["not-worse", "--margin", "0.01"]):
            args = [str(path), "--pair", "NEW:OLD", "--calibrate", "--fail-unless", *rule, "--out", str(out)]
            assert _main(args) == status
            res = json.loads(out.read_text(encoding="utf-8"))
            assert res["decide"]["NEW-OLD"]["outcome"] == "better"
            assert res["gate"]["exploratory"] == (["NEW-OLD"] if status else [])
            text = capsys.readouterr().out
            assert ("FAIL (NEW-OLD [exploratory])" in text) is bool(status)


def test_pairs_outside_the_family_are_before_holm_only(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path, out = _clear(tmp_path), tmp_path / "v.json"
    two = ["--pair", "NEW:OLD", "--pair", "NEW:DET", "--deterministic", "DET", "--decide", "--out", str(out)]
    for family, after in (
        (["--family", "NEW:OLD"], ("resolved", "not applied")),
        ([], ("not applied", "not applied")),  # several pairs and no family declared
        (["--family", "NEW:OLD", "--family", "NEW:DET"], ("resolved", "resolved")),
    ):
        _main([str(path), *two, *family])
        v = json.loads(out.read_text(encoding="utf-8"))["decide"]
        assert (v["NEW-OLD"]["after_holm"], v["NEW-DET"]["after_holm"]) == after
        assert (v["NEW-DET"]["p_holm"] is None) is (after[1] == "not applied")
    assert "before Holm only (outside the declared family)" in capsys.readouterr().out
    _main([str(path), "--pair", "NEW:OLD", "--decide", "--out", str(out)])  # one pair alone is a family of one
    assert json.loads(out.read_text(encoding="utf-8"))["decide"]["NEW-OLD"]["after_holm"] == "resolved"


def test_identical_models_and_missing_clusters_on_the_command_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, d = tmp_path / "same.npz", make_data()
    save_scores(path, d["y"], d["years"], {"A": d["A"], "A2": d["A"], "B": d["B"]})
    args = ["--pair", "A:A2", "--pair", "A:B", "--metric", "auc", "--metric", "zero_one", "--decide"]
    assert _main([str(path), *args, "--out", str(tmp_path / "o.json")]) == 0
    text = capsys.readouterr().out
    assert "ratio n/a" in text and "MDE n/a" in text and "A and A2 do not differ on any test case." in text
    pair = json.loads((tmp_path / "o.json").read_text(encoding="utf-8"))["pairs"]["A-A2"]
    assert (pair["p_primary"], pair["mde_primary"], pair["ratio_cluster_iid"], pair["power"]) == (1.0, None, None, {})

    csv_path = tmp_path / "p.csv"
    rows = ["case,cluster,label,model,seed,score"]
    rows += [f"{i},{'' if i < 2 else i // 4},{i % 2},{m},0,{0.01 * i}" for m in "AB" for i in range(12)]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="4 of 24 labels are missing"):  # two cases, one row per model
        _main([str(csv_path), "--pair", "A:B"])
