"""Evaluation: nested cell-grouped CV, temporal holdout, acoustic-only external validation.

Everything here refuses to run unless Stage 0B reports GO.
"""
from __future__ import annotations

import inspect
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import grouped_folds, make_model  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


class StageGateError(RuntimeError):
    """Raised when Stage 0B has not produced a GO status."""


def require_go(root: Path = REPO) -> None:
    path = Path(root) / "reports" / "stage0b_status.json"
    status = json.loads(path.read_text(encoding="utf-8")).get("status") if path.exists() else "AWAITING_REAL_DATA"
    if status != "GO":
        raise StageGateError(f"Stage 0B status is {status}. Empirical evaluation is blocked.")


# ---------------------------------------------------------------------- metrics

def metrics(y_true, y_pred) -> dict:
    yt = np.asarray(y_true, dtype=float).reshape(len(y_true), -1)
    yp = np.asarray(y_pred, dtype=float).reshape(len(y_true), -1)
    err = yp - yt
    rmse = np.sqrt(np.mean(err ** 2, axis=0))
    mae = np.mean(np.abs(err), axis=0)
    ss_tot = np.sum((yt - yt.mean(axis=0)) ** 2, axis=0)
    r2 = 1.0 - np.sum(err ** 2, axis=0) / np.where(ss_tot > 0, ss_tot, np.nan)
    return {"rmse": rmse, "mae": mae, "r2": r2}


def skill_vs_persistence(rmse_model, rmse_persistence):
    return 1.0 - np.asarray(rmse_model) / np.asarray(rmse_persistence)


def cell_bootstrap_ci(pred: pd.DataFrame, n_boot: int = 2000, ci_level: float = 0.95, seed: int = 0):
    """Bootstrap RMSE per target resampling whole cells. pred has columns cell, y_true_*, y_pred_*."""
    rng = np.random.default_rng(seed)
    targets = sorted(c[len("y_true_"):] for c in pred.columns if c.startswith("y_true_"))
    groups = {c: g for c, g in pred.groupby("cell")}
    cells = np.array(list(groups))
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(cells, size=len(cells), replace=True)
        b = pd.concat([groups[c] for c in pick], ignore_index=True)
        draws.append([np.sqrt(np.mean((b[f"y_pred_{t}"] - b[f"y_true_{t}"]) ** 2)) for t in targets])
    draws = np.array(draws)
    a = (1 - ci_level) / 2
    return {t: (float(np.quantile(draws[:, i], a)), float(np.quantile(draws[:, i], 1 - a)))
            for i, t in enumerate(targets)}


# -------------------------------------------------------------------- nested CV

def _param_grid(grid: dict):
    if not grid:
        yield {}
        return
    keys = list(grid)
    for vals in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, vals))


def _score(y_true, y_pred, y_scale):
    return float(np.mean(np.sqrt(np.mean((y_pred - y_true) ** 2, axis=0)) / y_scale))


def _fit(model, X, y, groups):
    if "groups" in inspect.signature(model.fit).parameters:
        return model.fit(X, y, groups=groups)
    return model.fit(X, y)


def nested_grouped_cv(X, Y, groups, model_name, param_grid, context=None,
                      outer_splits=5, inner_splits=3, seed=0, prepare_fold=None):
    """Nested cell-grouped CV. Tuning happens only on outer-training cells.

    prepare_fold(train_idx, test_idx) -> (X_train, X_test) lets the caller refit
    train-only calibration and any scaler inside each fold. It is also used in
    the inner loop with inner-train and inner-validation indices, so calibration
    never sees held-out cells at any level.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float).reshape(len(X), -1)
    groups = np.asarray(groups).astype(str)
    context = context or {}
    prep = prepare_fold or (lambda tr, te: (X[tr], X[te]))
    preds = np.full_like(Y, np.nan)
    chosen = []
    for k, (tr, te) in enumerate(grouped_folds(groups, outer_splits, seed)):
        y_scale = Y[tr].std(axis=0)
        y_scale = np.where(y_scale > 0, y_scale, 1.0)
        best, best_score = {}, np.inf
        for params in _param_grid(param_grid):
            scores = []
            for itr, iva in grouped_folds(groups[tr], inner_splits, seed + 1 + k):
                a, b = tr[itr], tr[iva]
                Xa, Xb = prep(a, b)
                m = _fit(make_model(model_name, params, **context), Xa, Y[a], groups[a])
                scores.append(_score(Y[b], np.asarray(m.predict(Xb)).reshape(len(b), -1), y_scale))
            s = float(np.mean(scores))
            if s < best_score:
                best, best_score = params, s
        Xtr, Xte = prep(tr, te)
        m = _fit(make_model(model_name, best, **context), Xtr, Y[tr], groups[tr])
        preds[te] = np.asarray(m.predict(Xte)).reshape(len(te), -1)
        chosen.append({"fold": k, "params": best, "inner_score": best_score})
    return preds, chosen


# -------------------------------------------------------------- temporal holdout

def temporal_split(cells, t0, t1, last_n: int = 1, embargo: bool = True):
    """SUPERSEDED, kept only for the audit of the earlier design. It lets pairs of other sections that end on or after the
    test target date enter training. Use splits.exp2_protocol for Experiment 2. Last `last_n` pairs per cell form the test set. With embargo, training pairs of the same
    cell whose target date t1 falls after the earliest test t0 are dropped."""
    df = pd.DataFrame({"cell": np.asarray(cells).astype(str), "t0": pd.to_datetime(t0), "t1": pd.to_datetime(t1)})
    df["rank_from_end"] = df.groupby("cell")["t1"].rank(method="first", ascending=False)
    test = df["rank_from_end"] <= last_n
    train = ~test
    if embargo:
        first_test_t0 = df[test].groupby("cell")["t0"].min()
        limit = df["cell"].map(first_test_t0)
        train &= ~(limit.notna() & (df["t1"] > limit))
    return np.where(train)[0], np.where(test)[0]


# ---------------------------------------------------------------- external (CA)

def external_acoustic_validation(model, X_ext, y_ext, calibration, ext_cells):
    """Acoustic-only check on out-of-state sections with a frozen calibration and a frozen model."""
    from calibration_freeze import assert_cell_disjoint
    assert_cell_disjoint(calibration, ext_cells)
    pred = np.asarray(model.predict(X_ext)).reshape(len(X_ext), -1)
    return pred, metrics(y_ext, pred)


def main() -> int:
    require_go(REPO)
    print("Stage 0B is GO. Build data/processed/model_table.csv from verified columns, then call "
          "nested_grouped_cv with the settings in config/experiments.yaml.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except StageGateError as exc:
        print(f"STATUS: AWAITING_REAL_DATA\n{exc}")
        sys.exit(2)
