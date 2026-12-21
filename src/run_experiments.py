"""Training and evaluation. Refuses to run unless Stage 0B reports GO.

Every calibration slope, scaler and hyperparameter is estimated on training sections only and then
frozen. Evaluation sections never enter calibration, scaling or tuning:
  nested CV        5 outer section-grouped folds, 3 inner folds, calibration refit in every fold
  temporal         strict chronological holdout with a data-derived embargo. BLOCKED when the visit structure cannot
                   support chronological tuning and cross-fitting (see splits.py). No fit is made in that case
  generalization   Mainline to Low Volume Road, Flexible to Rigid, Rigid to Flexible
  external         US-169 sections, never used for training, tuning or calibration
Targets: [structural ln(D0_t1/D0_t0), acoustic OBSI level at t1 (temperature calibrated)].
"""
from __future__ import annotations

import hashlib
import inspect
import zlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibration_freeze import assert_cell_disjoint, freeze_calibration  # noqa: E402
from evaluate import _param_grid, cell_bootstrap_ci, metrics  # noqa: E402
from models import ResidualDecomposition, grouped_folds, make_model  # noqa: E402
from splits import attach_visit_dates, exp1_audit, exp2_protocol  # noqa: E402
from stage0b_global_matching import load_yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BANDS = [250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000]
SPEED_PROTOCOL = 60.0   # mph, AASHTO TP 76 / T 360 protocol value; not stored in the export (author statement)
TEMP_REF_C = 20.0
TARGETS = ["structural", "acoustic"]

STRUCT_COLS = ["D0_um_t0", "SCI_um_t0", "BDI_um_t0", "BCI_um_t0", "AREA_mm_t0", "fwd_air5d_c_t0", "d_fwd_air5d_c",
               "season_sin_t0", "season_cos_t0", "horizon_years", "age_yr_t0", "log_esal_t0", "dlog_esal"]
LEVEL_COLS = ["L_overall_t0", "L_low_t0", "L_mid_t0", "L_high_t0"]            # calibrated inside each fold
SPEC_EXTRA = ["macrotexture_mm_t0", "horizon_years", "age_yr_t0", "log_esal_t0", "dlog_esal"]
REQUIRED = ["D0_um_t0", "SCI_um_t0", "BDI_um_t0", "BCI_um_t0", "AREA_mm_t0", "fwd_air5d_c_t0", "d_fwd_air5d_c",
            "macrotexture_mm_t0", "age_yr_t0", "log_esal_t0", "dlog_esal", "obsi_air_c_t0", "obsi_air_c_t1",
            "L_overall_raw_t0", "L_overall_raw_t1", "y_struct"]


class StageGateError(RuntimeError):
    pass


def require_go(root: Path = REPO) -> None:
    p = Path(root) / "reports" / "stage0b_status.json"
    status = json.loads(p.read_text(encoding="utf-8")).get("status") if p.exists() else "AWAITING_REAL_DATA"
    if status != "GO":
        raise StageGateError(f"Stage 0B status is {status}. Training and evaluation are blocked.")


# ------------------------------------------------------------------ data helpers

def load_table(path: Path) -> tuple[pd.DataFrame, dict]:
    t = pd.read_csv(path, dtype={"cell": str}, parse_dates=["t0", "t1", "fwd_t0", "fwd_t1"])
    n0 = len(t)
    keep = t[REQUIRED].notna().all(axis=1) & np.isfinite(t["y_struct"])
    log = {"pairs_in": int(n0), "pairs_with_all_required_values": int(keep.sum())}
    return t[keep].reset_index(drop=True), log


def db_mean_columns(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """Ablation: arithmetic decibel means of the bands, the thing the energy integration avoids."""
    cols = {h: df[f"L_{h}Hz_raw_{suffix}"] for h in BANDS}
    low = [h for h in BANDS if h < 630]
    mid = [h for h in BANDS if 630 <= h < 2000]
    high = [h for h in BANDS if h >= 2000]
    out = pd.DataFrame({"overall": pd.concat(cols.values(), axis=1).mean(axis=1)})
    for name, hs in (("low", low), ("mid", mid), ("high", high)):
        out[name] = pd.concat([cols[h] for h in hs], axis=1).mean(axis=1)
    return out


def visits_for_calibration(df: pd.DataFrame) -> pd.DataFrame:
    a = pd.DataFrame({"cell": df["cell"], "date": df["t0"], "level_db": df["L_overall_raw_t0"], "temp": df["obsi_air_c_t0"]})
    b = pd.DataFrame({"cell": df["cell"], "date": df["t1"], "level_db": df["L_overall_raw_t1"], "temp": df["obsi_air_c_t1"]})
    v = pd.concat([a, b], ignore_index=True).drop_duplicates(["cell", "date"])
    v["speed"] = SPEED_PROTOCOL
    return v[["cell", "level_db", "speed", "temp"]]


class CalibrationCache:
    """Calibrations keyed by the exact set of training sections, so nothing is refit on other data."""

    def __init__(self, n_boot: int, ci_level: float, seed: int):
        self.n_boot, self.ci_level, self.seed = n_boot, ci_level, seed
        self.store: dict = {}

    def get(self, df: pd.DataFrame, n_boot: int | None = None):
        nb = self.n_boot if n_boot is None else n_boot
        key = (hashlib.md5("|".join(sorted(df["cell"].unique())).encode()).hexdigest(), tuple(sorted(df["t0"].astype(str))), nb)
        if key not in self.store:
            self.store[key] = freeze_calibration(visits_for_calibration(df), SPEED_PROTOCOL, TEMP_REF_C,
                                                 n_boot=nb, ci_level=self.ci_level, seed=self.seed)
        return self.store[key]


def build_xy(df: pd.DataFrame, cal, variant: str = "energy"):
    """Frozen calibration shifts every OBSI level to the reference temperature. Speed is protocol-fixed."""
    delta = variant.endswith("_delta")       # acoustic target = OBSI(t1) - OBSI(t0), both calibrated
    variant = variant.replace("_delta", "")
    s0 = cal.slope_temp * (df["obsi_air_c_t0"] - TEMP_REF_C)
    s1 = cal.slope_temp * (df["obsi_air_c_t1"] - TEMP_REF_C)
    X = df[STRUCT_COLS].copy()
    if variant == "energy":
        X["L_overall_t0"] = df["L_overall_raw_t0"] - s0
        X["L_low_t0"] = df["L_low_raw_t0"] - s0
        X["L_mid_t0"] = df["L_mid_raw_t0"] - s0
        X["L_high_t0"] = df["L_high_raw_t0"] - s0
    else:
        m = db_mean_columns(df, "t0")
        X["L_overall_t0"] = m["overall"] - s0
        X["L_low_t0"] = m["low"] - s0
        X["L_mid_t0"] = m["mid"] - s0
        X["L_high_t0"] = m["high"] - s0
    X["macrotexture_mm_t0"] = df["macrotexture_mm_t0"]
    X = X.loc[:, ~X.columns.duplicated()]
    level1 = (df["L_overall_raw_t1"] - s1).to_numpy(float)
    if delta:
        level1 = level1 - (df["L_overall_raw_t0"] - s0).to_numpy(float)
    Y = np.column_stack([df["y_struct"].to_numpy(float), level1])
    return X, Y


def index_sets(cols: list[str]) -> dict:
    spec = LEVEL_COLS + [c for c in SPEC_EXTRA]
    return {"struct_idx": [cols.index(c) for c in STRUCT_COLS],
            "spec_idx": [cols.index(c) for c in dict.fromkeys(spec)],
            "persist_level_idx": cols.index("L_overall_t0")}


# ------------------------------------------------------------------ model layer

class PersistenceBaseline:
    """Structural: no change in ln(D0). Acoustic: the current calibrated level."""

    def __init__(self, level_idx):
        self.level_idx = level_idx

    def fit(self, X, y, groups=None):
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        if self.level_idx is None:                      # delta target: no change in the level
            return np.zeros((len(X), 2))
        return np.column_stack([np.zeros(len(X)), X[:, self.level_idx]])


BASIN_COLS = ["D0_um_t0", "SCI_um_t0", "BDI_um_t0", "BCI_um_t0", "AREA_mm_t0", "horizon_years"]
DATE_PROXY_COLS = ["season_sin_t0", "season_cos_t0", "fwd_air5d_c_t0", "d_fwd_air5d_c", "horizon_years", "age_yr_t0"]


def fit_predict(model_name, params, Xtr, Ytr, gtr, Xev, ctx):
    if model_name == "persistence":
        return PersistenceBaseline(ctx["persist_level_idx"]).predict(Xev)   # idx None: zero change
    if model_name == "train_mean":
        return np.tile(np.asarray(Ytr, float).mean(axis=0), (len(Xev), 1))
    cols_sel = ctx.get("columns")
    if cols_sel is not None:
        Xtr, Xev = Xtr[:, cols_sel], Xev[:, cols_sel]
    m = make_model(model_name, params, **{k: v for k, v in ctx.items() if k in ("struct_idx", "spec_idx")})
    if "groups" in inspect.signature(m.fit).parameters:
        m.fit(Xtr, Ytr, groups=gtr)
    else:
        m.fit(Xtr, Ytr)
    return np.asarray(m.predict(Xev)).reshape(len(Xev), -1)


def capped_grid(model_name, grid, max_configs):
    """Full grid, or max_configs configurations drawn without replacement with a seed set by the model name."""
    full = list(_param_grid(grid))
    if max_configs is None or len(full) <= max_configs:
        return full
    rng = np.random.default_rng(zlib.crc32(model_name.encode()))
    return [full[i] for i in sorted(rng.choice(len(full), max_configs, replace=False))]


def tune(model_name, grid, train_df, cache, variant, ctx, y_scale, inner_splits, seed, fixed=None, max_configs=None):
    """Inner section-grouped CV on training sections. Calibration is refit on each inner-training set."""
    best, best_s = dict(fixed or {}), np.inf
    cells = train_df["cell"].to_numpy()
    for params in capped_grid(model_name, grid, max_configs):
        params = {**(fixed or {}), **params}
        scores = []
        for itr, iva in grouped_folds(cells, inner_splits, seed):
            a, b = train_df.iloc[itr], train_df.iloc[iva]
            cal, _ = cache.get(a, n_boot=cache.inner_boot)
            Xa, Ya = build_xy(a, cal, variant)
            Xb, Yb = build_xy(b, cal, variant)
            sub = dict(ctx)
            p = fit_predict(model_name, params, Xa.to_numpy(), Ya, a["cell"].to_numpy(), Xb.to_numpy(), sub)
            scores.append(float(np.mean(np.sqrt(np.mean((p - Yb) ** 2, axis=0)) / y_scale)))
        s = float(np.mean(scores))
        if s < best_s:
            best, best_s = params, s
    return best, best_s


def run_models(train_df, eval_df, model_specs, cache, cfg, variant="energy", seed=0, assert_disjoint=True):
    """Fit every model on train_df and predict eval_df. Returns predictions, chosen parameters, calibration."""
    cal, diag = cache.get(train_df)
    if assert_disjoint:
        assert_cell_disjoint(cal, eval_df["cell"].unique())
    Xtr_df, Ytr = build_xy(train_df, cal, variant)
    Xev_df, Yev = build_xy(eval_df, cal, variant)
    cols = list(Xtr_df.columns)
    ctx0 = index_sets(cols)
    if variant.endswith("_delta"):
        ctx0["persist_level_idx"] = None
    y_scale = np.where(Ytr.std(axis=0) > 0, Ytr.std(axis=0), 1.0)
    preds, chosen = {}, {}
    for name, spec in model_specs.items():
        mname = spec.get("model", name)
        ctx = dict(ctx0)
        if "struct_cols_override" in spec:
            ctx["struct_idx"] = [cols.index(c) for c in spec["struct_cols_override"]]
        if "columns_by_name" in spec:
            ctx["columns"] = [cols.index(c) for c in spec["columns_by_name"]]
            ctx.update(struct_idx=None, spec_idx=None)
        grid = spec.get("grid", {})
        if mname in ("persistence", "train_mean"):
            params, score = {}, np.nan
        else:
            params, score = tune(mname, grid, train_df, cache, variant, ctx, y_scale, cfg["cv"]["inner_splits"], seed + 11,
                                 fixed=spec.get("fixed"), max_configs=cfg.get("tuning", {}).get("max_configs"))
        preds[name] = fit_predict(mname, params, Xtr_df.to_numpy(), Ytr, train_df["cell"].to_numpy(), Xev_df.to_numpy(), ctx)
        chosen[name] = {"params": params, "inner_score": score}
    return preds, chosen, cal, diag, Yev


# ------------------------------------------------------------- model definitions

def main_models(cfg: dict) -> dict:
    m = cfg["models"]
    return {
        "persistence": {"model": "persistence"},
        "train_mean": {"model": "train_mean"},
        "ridge": {"grid": m["ridge"]},
        "elastic_net": {"grid": m["elastic_net"]},
        "random_forest": {"grid": m["random_forest"]},
        "lightgbm": {"grid": m["lightgbm"]},
        "residual_decomposition": {"grid": m["residual_decomposition"]},
    }


def ablation_models(cfg: dict) -> dict:
    m = cfg["models"]
    rd = m["residual_decomposition"]
    return {
        "residual_no_coupling": {"model": "residual_decomposition", "grid": {"base_alpha": rd["base_alpha"]},
                                 "fixed": {"use_coupling": False}},
        "residual_basin_coupling": {"model": "residual_decomposition", "grid": rd, "struct_cols_override": BASIN_COLS},
        "ridge_date_proxy_only": {"model": "ridge", "grid": m["ridge"], "columns_by_name": DATE_PROXY_COLS},
        "ridge_structural_only": {"model": "ridge", "grid": m["ridge"], "columns_by_name": STRUCT_COLS},
        "ridge_spectral_only": {"model": "ridge", "grid": m["ridge"],
                                "columns_by_name": list(dict.fromkeys(LEVEL_COLS + SPEC_EXTRA))},
    }


# ----------------------------------------------------------------------- metrics

def metric_rows(tag, preds, Y, cells, n_boot, seed):
    rows = []
    per = {m: metrics(Y, p) for m, p in preds.items()}
    base = per.get("persistence")
    for mname, p in preds.items():
        frame = pd.DataFrame({"cell": cells})
        for j, t in enumerate(TARGETS):
            frame[f"y_true_{t}"], frame[f"y_pred_{t}"] = Y[:, j], p[:, j]
        ci = cell_bootstrap_ci(frame, n_boot=n_boot, seed=seed) if len(set(cells)) > 1 else {t: (np.nan, np.nan) for t in TARGETS}
        for j, t in enumerate(TARGETS):
            r = per[mname]
            skill = float(1.0 - r["rmse"][j] / base["rmse"][j]) if base is not None and base["rmse"][j] > 0 else np.nan
            rows.append({"split": tag, "model": mname, "target": t, "n": len(Y), "sections": len(set(cells)),
                         "rmse": float(r["rmse"][j]), "rmse_lo": ci[t][0], "rmse_hi": ci[t][1],
                         "mae": float(r["mae"][j]), "r2": float(r["r2"][j]), "skill_vs_persistence": skill})
    return rows


# ------------------------------------------------------------------- experiments

def nested_cv(df, specs, cache, cfg, seed, variant="energy", collect_cal=None):
    cells = df["cell"].to_numpy()
    out = {m: np.full((len(df), 2), np.nan) for m in specs}
    ytrue = np.full((len(df), 2), np.nan)
    folds, chosen = np.full(len(df), -1), []
    for k, (tr, te) in enumerate(grouped_folds(cells, cfg["cv"]["outer_splits"], seed)):
        p, ch, cal, diag, yev = run_models(df.iloc[tr], df.iloc[te], specs, cache, cfg, variant, seed + 100 * k)
        for m in specs:
            out[m][te] = p[m]
        ytrue[te], folds[te] = yev, k
        chosen.append({"fold": k, "chosen": ch})
        if collect_cal is not None:
            collect_cal.append({"fold": k, "mode": cal.mode, "slope_temp": cal.slope_temp, "ci_temp": cal.ci_temp,
                                "n_train_sections": len(cal.train_cells)})
    return out, ytrue, folds, chosen


def generalization(df, specs, cache, cfg, mcfg, seed):
    res = {}
    for sp in mcfg["splits"]["generalization"]:
        (tk, tv), = sp["train"].items()
        (ek, ev), = sp["test"].items()
        tr, te = df[df[tk] == tv], df[df[ek] == ev]
        if len(te) == 0 or tr["cell"].nunique() < 6:
            res[sp["name"]] = None
            continue
        p, ch, cal, diag, yev = run_models(tr, te, specs, cache, cfg, "energy", seed)
        res[sp["name"]] = (p, yev, te["cell"].to_numpy(), ch, {"n_train": len(tr), "n_test": len(te),
                                                                "train_sections": tr["cell"].nunique(), "test_sections": te["cell"].nunique()})
    return res


def stage_and_oof_audit(df, chosen, cache, cfg, seed):
    """Experiment 1 only. Refit the decomposition on every outer-training partition with the hyperparameters chosen in the
    main run and export (a) observation-level provenance of every OOF and outer-test prediction and (b) the Stage 1 and
    Stage 2 predictions on the outer-test pairs. Outer-test base predictions always come from the base learners refitted
    on the whole outer-training partition, never from training OOF predictions."""
    cells = df["cell"].to_numpy()
    prov, stage = [], []
    for k, (tr, te) in enumerate(grouped_folds(cells, cfg["cv"]["outer_splits"], seed)):
        a, b = df.iloc[tr], df.iloc[te]
        cal, _ = cache.get(a)
        Xa, Ya = build_xy(a, cal)
        Xb, Yb = build_xy(b, cal)
        ctx = index_sets(list(Xa.columns))
        params = chosen[k]["chosen"]["residual_decomposition"]["params"]
        m = ResidualDecomposition(struct_idx=ctx["struct_idx"], spec_idx=ctx["spec_idx"], **params)
        m.fit(Xa.to_numpy(), Ya, groups=a["cell"].to_numpy())
        q = m.predict_parts(Xb.to_numpy())
        a_cells = a["cell"].to_numpy()
        assert not (set(a_cells) & set(b["cell"])), "outer train and test share a section"
        for i, pos in enumerate(tr):
            btr = m.oof_base_train_idx_[m.oof_fold_[i]]
            assert a_cells[i] not in set(a_cells[btr]), "an OOF prediction came from a model trained on its own section"
            prov.append({"outer_fold": k, "role": "train", "pair_row": int(pos), "section": a_cells[i], "t0": df["t0"].iloc[pos].date(),
                         "t1": df["t1"].iloc[pos].date(), "oof_fold": int(m.oof_fold_[i]),
                         "base_model_training_pairs": int(len(btr)), "base_model_training_sections": int(len(set(a_cells[btr]))),
                         "oof_prediction_from_model_trained_on_own_section": False,
                         "residual_model_training_pairs": int(len(tr)), "coupler_base_input": "cross-fitted OOF prediction",
                         "test_prediction_source": ""})
        for i, pos in enumerate(te):
            prov.append({"outer_fold": k, "role": "test", "pair_row": int(pos), "section": b["cell"].iloc[i], "t0": df["t0"].iloc[pos].date(),
                         "t1": df["t1"].iloc[pos].date(), "oof_fold": -1, "base_model_training_pairs": int(len(tr)),
                         "base_model_training_sections": int(a["cell"].nunique()),
                         "oof_prediction_from_model_trained_on_own_section": False, "residual_model_training_pairs": int(len(tr)),
                         "coupler_base_input": "base learner refitted on the whole outer-training partition",
                         "test_prediction_source": "f_train refit, not a training OOF prediction"})
            stage.append({"outer_fold": k, "pair_row": int(pos), "cell": b["cell"].iloc[i], "horizon_years": float(b["horizon_years"].iloc[i]),
                          "y_S": Yb[i, 0], "y_A": Yb[i, 1], "base_S": q["bs"][i], "base_A": q["ba"][i],
                          "corr_S": q["rs"][i], "corr_A": q["ra"][i]})
    return pd.DataFrame(prov), pd.DataFrame(stage)


def band_residuals(df, cache, cfg, params, seed, n_boot):
    """Per-band acoustic prediction residual (observed minus predicted, dBA) under the same section-grouped folds."""
    cells = df["cell"].to_numpy()
    rows = []
    folds = list(grouped_folds(cells, cfg["cv"]["outer_splits"], seed))
    for h in BANDS:
        res = np.full(len(df), np.nan)
        for k, (tr, te) in enumerate(folds):
            a, b = df.iloc[tr], df.iloc[te]
            cal, _ = cache.get(a)
            Xa, Ya = build_xy(a, cal)
            Xb, _ = build_xy(b, cal)
            cols = list(Xa.columns)
            ctx = index_sets(cols)
            s1a = cal.slope_temp * (a["obsi_air_c_t1"] - TEMP_REF_C)
            s1b = cal.slope_temp * (b["obsi_air_c_t1"] - TEMP_REF_C)
            Ya2 = np.column_stack([Ya[:, 0], (a[f"L_{h}Hz_raw_t1"] - s1a).to_numpy(float)])
            yb = (b[f"L_{h}Hz_raw_t1"] - s1b).to_numpy(float)
            p = fit_predict("residual_decomposition", params, Xa.to_numpy(), Ya2, a["cell"].to_numpy(), Xb.to_numpy(), ctx)
            res[te] = yb - p[:, 1]
        rng = np.random.default_rng(seed + h)
        uniq = np.unique(cells)
        grp = {c: res[cells == c] for c in uniq}
        draws = [np.mean(np.concatenate([grp[c] for c in rng.choice(uniq, len(uniq), replace=True)])) for _ in range(n_boot)]
        rows.append({"band_hz": h, "mean_resid_db": float(np.mean(res)), "lo": float(np.quantile(draws, 0.025)),
                     "hi": float(np.quantile(draws, 0.975)), "rmse_db": float(np.sqrt(np.mean(res ** 2)))})
    return pd.DataFrame(rows)


def texture_comparison(root: Path, df: pd.DataFrame, window_days: int = 30) -> dict:
    """Cross-instrument agreement between van macrotexture and circular-meter MPD on the same sections."""
    proc = Path(root) / "data" / "processed"
    van = pd.read_csv(proc / "texture_van_visits.csv", dtype={"cell": str}, parse_dates=["date"])
    cm = pd.read_csv(proc / "texture_cm_visits.csv", dtype={"cell": str}, parse_dates=["date"])
    m = van.merge(cm, on="cell", suffixes=("_van", "_cm"))
    m["gap"] = (m["date_van"] - m["date_cm"]).abs().dt.days
    m = m[m["gap"] <= window_days].sort_values("gap").drop_duplicates(["cell", "date_van"]).drop_duplicates(["cell", "date_cm"])
    out = {"window_days": window_days, "paired_visits": int(len(m)), "sections": int(m["cell"].nunique())}
    if len(m) >= 5:
        from scipy.stats import pearsonr, spearmanr
        out.update({"pearson_r": float(pearsonr(m["macrotexture_mm"], m["mpd_mm"])[0]),
                    "spearman_rho": float(spearmanr(m["macrotexture_mm"], m["mpd_mm"])[0]),
                    "mean_difference_van_minus_cm_mm": float((m["macrotexture_mm"] - m["mpd_mm"]).mean()),
                    "van_median_mm": float(m["macrotexture_mm"].median()), "cm_median_mm": float(m["mpd_mm"].median())})
    # sensitivity of the acoustic prediction to the texture instrument, on pairs that have both readings at t0
    has = df.merge(m[["cell", "date_van", "mpd_mm"]], left_on=["cell", "t0"], right_on=["cell", "date_van"], how="inner")
    out["pairs_with_both_textures_at_t0"] = int(len(has))
    out["sections_with_both_textures_at_t0"] = int(has["cell"].nunique()) if len(has) else 0
    out["pairs"] = has[["cell", "t0", "t1", "macrotexture_mm_t0", "mpd_mm"]] if len(has) else has
    return out


# -------------------------------------------------------------------------- main

def main(root: Path = REPO) -> int:
    root = Path(root)
    require_go(root)
    cfg = load_yaml(root / "config" / "experiments.yaml")
    mcfg = load_yaml(root / "config" / "multiloop.yaml")
    seed = int(cfg["seed"])
    proc, res = root / "data" / "processed", root / "results"
    res.mkdir(exist_ok=True)

    df, log_main = load_table(proc / "model_table.csv")
    ext, log_ext = load_table(proc / "model_table_external.csv")
    print(f"model table: {len(df)} pairs in {df['cell'].nunique()} sections; external {len(ext)} pairs in {ext['cell'].nunique()} sections")

    boot_outer, boot_inner = 500, 100
    cache = CalibrationCache(boot_outer, 0.95, seed)
    cache.inner_boot = boot_inner

    specs = main_models(cfg)
    all_rows, fold_cal = [], []
    # ---- nested section-grouped CV
    preds, ytrue, folds, chosen, = None, None, None, None
    preds, ytrue, folds, chosen = nested_cv(df, {**specs, **ablation_models(cfg)}, cache, cfg, seed, "energy", fold_cal)
    main_preds = {m: preds[m] for m in specs}
    cv_rows = metric_rows("nested_cv", main_preds, ytrue, df["cell"].to_numpy(), cfg["bootstrap"]["n_boot"], seed)
    abl_rows = metric_rows("ablation", {"persistence": preds["persistence"], "train_mean": preds["train_mean"],
                                         "residual_decomposition": preds["residual_decomposition"],
                                         **{m: preds[m] for m in ablation_models(cfg)}}, ytrue, df["cell"].to_numpy(),
                           cfg["bootstrap"]["n_boot"], seed)
    # decibel-averaging ablation: same coupled model, band group levels averaged in dB
    p_db, y_db, _, _ = nested_cv(df, {"residual_decomposition": specs["residual_decomposition"]}, cache, cfg, seed, "db_mean")
    abl_rows += [dict(r, model="residual_db_averaged_bands") for r in
                 metric_rows("ablation", {"persistence": preds["persistence"], "residual_decomposition": p_db["residual_decomposition"]},
                             y_db, df["cell"].to_numpy(), cfg["bootstrap"]["n_boot"], seed) if r["model"] == "residual_decomposition"]
    pd.DataFrame(cv_rows).to_csv(res / "cv_metrics.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(res / "ablation_metrics.csv", index=False)
    long = []
    for m, p in main_preds.items():
        for j, t in enumerate(TARGETS):
            long.append(pd.DataFrame({"model": m, "target": t, "cell": df["cell"], "fold": folds, "horizon_years": df["horizon_years"],
                                      "y_true": ytrue[:, j], "y_pred": p[:, j]}))
    pa = pd.concat(long, ignore_index=True)
    pa.to_csv(res / "cv_predictions_all.csv", index=False)
    pa[pa["model"] == "residual_decomposition"].to_csv(res / "cv_predictions.csv", index=False)
    pd.DataFrame(fold_cal).to_csv(res / "calibration_by_fold.csv", index=False)

    # ---- full-cohort calibration diagnostics (descriptive, not used for any held-out claim)
    full_cache = CalibrationCache(cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["ci_level"], seed)
    cal_all, diag_all = full_cache.get(df)
    diag_all["note"] = ("fit on all declared sections for description only; speed slope not estimable "
                        "because the protocol fixes the test speed")
    diag_all["selected_slope_temp_db_per_c"] = cal_all.slope_temp
    diag_all["train_sections"] = len(cal_all.train_cells)
    (res / "calibration_diagnostics.json").write_text(json.dumps(diag_all, indent=2, default=str), encoding="utf-8")

    # ---- split audits, Experiment 1 and Experiment 2
    rep = root / "reports"
    rep.mkdir(exist_ok=True)
    dfv = attach_visit_dates(df, root)
    audit = {"experiment_1": exp1_audit(df, cfg["cv"]["outer_splits"], cfg["cv"]["inner_splits"], seed),
             "experiment_2": exp2_protocol(dfv, cfg)}
    (rep / "split_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    t2 = audit["experiment_2"]
    (res / "temporal_status.json").write_text(json.dumps({"status": t2["status"], "feasible_test_pairs": t2["feasible_test_pairs"],
                                                          "blocked_test_pairs": t2["blocked_test_pairs"], "test_pairs": t2["test_pairs"],
                                                          "thresholds": t2["thresholds"]}, indent=2), encoding="utf-8")
    print("Experiment 2 status:", t2["status"], "| feasible test pairs:", t2["feasible_test_pairs"], "of", t2["test_pairs"])
    prov, stage = stage_and_oof_audit(df, chosen, cache, cfg, seed)
    prov.to_csv(rep / "oof_and_test_audit.csv", index=False)
    stage.to_csv(res / "cv_stage_predictions.csv", index=False)

    # ---- generalization splits
    gen_rows, gen_info = [], {}
    for name, val in generalization(df, specs, cache, cfg, mcfg, seed).items():
        if val is None:
            gen_info[name] = "not run: too few training sections"
            continue
        p, yev, cells, ch, info = val
        gen_info[name] = info
        gen_rows += [dict(r, split=name) for r in metric_rows(name, p, yev, cells, cfg["bootstrap"]["n_boot"], seed)]
    pd.DataFrame(gen_rows).to_csv(res / "generalization_metrics.csv", index=False)

    # ---- external US-169 holdout
    ext_info = {"pairs": int(len(ext)), "sections": int(ext["cell"].nunique()) if len(ext) else 0}
    if len(ext) >= 1:
        p, ch, cal_e, diag_e, yev = run_models(df, ext, specs, cache, cfg, "energy", seed)
        pd.DataFrame(metric_rows("external_us169", p, yev, ext["cell"].to_numpy(), cfg["bootstrap"]["n_boot"], seed)).to_csv(
            res / "external_metrics.csv", index=False)
    else:
        pd.DataFrame().to_csv(res / "external_metrics.csv", index=False)
        ext_info["note"] = "no external pairs"

    # ---- spectral residuals and texture comparison
    rd = pd.DataFrame(cv_rows)
    fold_choice = [c["chosen"]["residual_decomposition"]["params"] for c in chosen]
    pick = max(fold_choice, key=lambda d: sum(d == e for e in fold_choice))
    band_residuals(df, cache, cfg, pick, seed, 1000).to_csv(res / "band_residuals.csv", index=False)
    tc = texture_comparison(root, df)
    pairs_tc = tc.pop("pairs")
    (res / "texture_comparison.json").write_text(json.dumps(tc, indent=2), encoding="utf-8")

    manifest = {"seed": seed, "python": platform.python_version(), "sklearn": sklearn.__version__,
                "numpy": np.__version__, "pandas": pd.__version__, "model_table": log_main, "external_table": log_ext,
                "bootstrap_outer_calibration": boot_outer, "bootstrap_inner_calibration": boot_inner,
                "chosen_residual_params_per_fold": fold_choice, "generalization": gen_info, "external": ext_info,
                "speed_protocol_mph": SPEED_PROTOCOL, "temp_ref_c": TEMP_REF_C,
                "config_sha256": {f: hashlib.sha256((root / "config" / f).read_bytes()).hexdigest() for f in
                                  ("experiments.yaml", "multiloop.yaml", "features.yaml")},
                "temporal": {"status": t2["status"], "feasible_test_pairs": t2["feasible_test_pairs"]},
                "tuning_max_configs": cfg.get("tuning", {}).get("max_configs")}
    (res / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print("results written to", res)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except StageGateError as exc:
        print(f"STATUS: AWAITING_REAL_DATA\n{exc}")
        sys.exit(2)
