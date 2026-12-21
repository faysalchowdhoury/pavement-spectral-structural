"""Model, evaluation, gate and style-rule checks. Fixtures are unit-test inputs only."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import evaluate
import generate_figures as gf
from models import ResidualDecomposition, grouped_folds, make_model

ROOT = Path(__file__).resolve().parents[1]
EM = chr(0x2014)


def test_grouped_folds_never_split_a_cell():
    g = np.repeat([f"C{i}" for i in range(10)], 4)
    for tr, te in grouped_folds(g, 5, seed=1):
        assert set(g[tr]).isdisjoint(set(g[te]))


def test_residual_decomposition_runs_and_needs_groups():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    Y = np.column_stack([X[:, 0] + 0.1 * rng.normal(size=60), X[:, 2] + 0.1 * rng.normal(size=60)])
    g = np.repeat([f"C{i}" for i in range(12)], 5)
    m = ResidualDecomposition(struct_idx=[0, 1], spec_idx=[2, 3]).fit(X, Y, groups=g)
    assert m.predict(X).shape == (60, 2)
    with pytest.raises(ValueError):
        ResidualDecomposition(struct_idx=[0, 1], spec_idx=[2, 3]).fit(X, Y)


def test_nested_cv_and_persistence_baseline():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 3))
    Y = np.column_stack([X[:, 0], X[:, 1]])
    g = np.repeat([f"C{i}" for i in range(16)], 5)
    p, chosen = evaluate.nested_grouped_cv(X, Y, g, "ridge", {"alpha": [0.1, 10.0]}, outer_splits=4, inner_splits=3)
    assert not np.isnan(p).any() and len(chosen) == 4
    pp, _ = evaluate.nested_grouped_cv(X, Y, g, "persistence", {}, context={"current_idx": [0, 1]},
                                       outer_splits=4, inner_splits=3)
    assert np.allclose(pp, X[:, :2])


def test_temporal_split_with_embargo():
    cells = ["A"] * 4
    t0 = ["2020-01-01", "2020-07-01", "2021-01-01", "2021-07-01"]
    t1 = ["2020-07-01", "2021-01-01", "2021-07-01", "2022-01-01"]
    tr, te = evaluate.temporal_split(cells, t0, t1, last_n=1, embargo=True)
    assert te.tolist() == [3]
    assert tr.tolist() == [0, 1, 2]       # t1 of pair 2 equals test t0, not after it


def test_evaluation_and_figures_are_gated(tmp_path):
    with pytest.raises(evaluate.StageGateError):
        evaluate.require_go(tmp_path)
    with pytest.raises(gf.StageGateError):
        gf.figure2_cohort_coverage(tmp_path)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "stage0b_status.json").write_text(json.dumps({"status": "NO_GO"}))
    with pytest.raises(evaluate.StageGateError):
        evaluate.require_go(tmp_path)


def test_figures_2_to_6_run_when_gate_open(tmp_path):
    """Plot code check on unit-test inputs written to a temporary directory only."""
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "stage0b_status.json").write_text(json.dumps({"status": "GO"}))
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "results").mkdir()
    pd.DataFrame({"cell": ["A", "A"], "loop": ["Mainline"] * 2, "family": ["Flexible"] * 2,
                  "date_obsi": ["2020-01-01", "2021-01-01"]}).to_csv(
        tmp_path / "data" / "processed" / "matched_triples.csv", index=False)
    fit = {"slope_temp": -0.1, "ci_temp": [-0.2, 0.0]}
    (tmp_path / "results" / "calibration_diagnostics.json").write_text(
        json.dumps({"fits": {"within_cell": fit, "pooled": fit}}))
    pd.DataFrame({"fold": [0, 1], "mode": ["pooled"] * 2, "slope_temp": [0.04, 0.05]}).to_csv(
        tmp_path / "results" / "calibration_by_fold.csv", index=False)
    pd.DataFrame({"model": ["a", "b"], "target": ["t", "t"], "rmse": [1.0, 2.0],
                  "rmse_lo": [0.5, 1.5], "rmse_hi": [1.5, 2.5]}).to_csv(tmp_path / "results" / "cv_metrics.csv", index=False)
    pd.DataFrame({"target": ["t"] * 3, "y_true": [1.0, 2.0, 3.0], "y_pred": [1.1, 1.9, 3.2]}).to_csv(
        tmp_path / "results" / "cv_predictions.csv", index=False)
    pd.DataFrame({"band_hz": [500, 1000], "mean_resid_db": [0.1, -0.1], "lo": [-0.2, -0.4], "hi": [0.3, 0.2], "rmse_db": [1.0, 0.8]}).to_csv(
        tmp_path / "results" / "band_residuals.csv", index=False)
    for fn in (gf.figure2_cohort_coverage, gf.figure3_calibration, gf.figure4_model_skill,
               gf.figure5_pred_vs_obs, gf.figure6_spectral_residuals):
        fn(tmp_path)
    assert len(list((tmp_path / "figures").glob("*.png"))) == 5


def test_no_em_dashes_anywhere_in_repository():
    bad = []
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".py", ".yaml", ".yml", ".md", ".tex", ".bib", ".txt", ".cff", ".gitignore", ""} \
                and ".pytest_cache" not in p.parts and "__pycache__" not in p.parts:
            try:
                if EM in p.read_text(encoding="utf-8-sig"):
                    bad.append(str(p.relative_to(ROOT)))
            except UnicodeDecodeError:
                pass
    assert not bad, bad


def test_latex_has_no_triple_hyphen_dash():
    tex = (ROOT / "manuscript" / "main.tex").read_text(encoding="utf-8")
    assert not re.search(r"(?<!-)---(?!-)", tex)
