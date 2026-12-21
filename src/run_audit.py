"""Audits that sit on top of the main experiments. Refuses to run unless Stage 0B reports GO.

Inputs are the artifacts of src/run_experiments.py. Nothing here is typed in by hand and nothing is synthetic.

Outputs
  results/paired_tests.csv                 section-clustered paired tests for the main model comparisons (Experiment 1)
  results/stage_metrics.csv                Stage 1 and Stage 2 metrics of the decomposition (Experiment 1), 3A.7
  results/stage_paired_tests.csv           paired combined-versus-base comparisons
  results/temperature_sensitivity*.csv     (a) fixed slopes, (b) fold-local training-only re-estimation
  results/band_group_slopes.csv            descriptive temperature slopes by band group (all declared sections)
  results/information_set*.csv             ex-ante (t0 only) versus conditional retrospective covariates
  reports/feature_availability_register.json
Experiment 2 is BLOCKED (see reports/split_audit.json), so no audit here fits it.

Sign convention for every paired difference: delta = metric(model A) minus metric(model B). A negative value favors A.
The audit fits use point-estimate temperature slopes estimated on the training partition of each outer fold, without
the cluster bootstrap that the main run uses for its slope intervals, so a figure can differ from the main run slightly.
"""
from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as rx  # noqa: E402
from build_model_table import merra_series, prior_days_mean  # noqa: E402
from calibration_freeze import _slopes, cluster_bootstrap  # noqa: E402
from splits import attach_visit_dates, pair_dates  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TARGETS = rx.TARGETS
GROUPS = ("low", "mid", "high")
FIXED_SLOPES = {"fixed_zero": 0.0, "fixed_within_section_reported": -0.035, "fixed_pooled_reported": 0.047}


# ------------------------------------------------------------------ calibration regimes

class SlopeCache:
    """Training-only calibration with an explicit temperature-slope regime and no bootstrap.

    none, within, pooled, group are re-estimated on the training pairs of every fold. fixed uses a given constant.
    group estimates one pooled slope per band group, and keeps the overall pooled slope for the overall level and the target.
    """

    def __init__(self, regime: str = "pooled", fixed: float | None = None):
        self.regime, self.fixed, self.inner_boot, self.store = regime, fixed, 0, {}

    @staticmethod
    def _group_visits(df: pd.DataFrame, g: str) -> pd.DataFrame:
        a = pd.DataFrame({"cell": df["cell"], "date": df["t0"], "level_db": df[f"L_{g}_raw_t0"], "temp": df["obsi_air_c_t0"]})
        b = pd.DataFrame({"cell": df["cell"], "date": df["t1"], "level_db": df[f"L_{g}_raw_t1"], "temp": df["obsi_air_c_t1"]})
        v = pd.concat([a, b], ignore_index=True).drop_duplicates(["cell", "date"])
        v["speed"] = rx.SPEED_PROTOCOL
        return v

    def get(self, df: pd.DataFrame, n_boot=None):
        key = (tuple(sorted(df["cell"].unique())), tuple(sorted(df["t0"].astype(str))), tuple(sorted(df["t1"].astype(str))))
        if key in self.store:
            return self.store[key]
        v = rx.visits_for_calibration(df)
        fit = {m: float(_slopes(v, m, rx.SPEED_PROTOCOL, rx.TEMP_REF_C)[1]) for m in ("within_cell", "pooled")}
        if self.regime == "fixed":
            s = float(self.fixed)
        else:
            s = {"none": 0.0, "within": fit["within_cell"], "pooled": fit["pooled"], "group": fit["pooled"]}[self.regime]
        if not np.isfinite(s):
            s = 0.0
        cal = SimpleNamespace(mode=self.regime, slope_temp=float(s), slope_speed=0.0, train_cells=key[0], ci_temp=(np.nan, np.nan))
        if self.regime == "group":
            gs = {}
            for g in GROUPS:
                b = float(_slopes(self._group_visits(df, g), "pooled", rx.SPEED_PROTOCOL, rx.TEMP_REF_C)[1])
                gs[g] = b if np.isfinite(b) else 0.0
            cal.group_slopes = gs
        diag = {"fits": {"within_cell": {"slope_temp": fit["within_cell"]}, "pooled": {"slope_temp": fit["pooled"]}}, "selected": self.regime}
        self.store[key] = (cal, diag)
        return self.store[key]


_ORIG_BUILD_XY = rx.build_xy


def build_xy_group(df, cal, variant="energy"):
    """Energy features with band-group-specific temperature shifts. The overall level and the target keep the overall slope."""
    X, Y = _ORIG_BUILD_XY(df, cal, variant)
    gs = getattr(cal, "group_slopes", None)
    if gs is not None and variant == "energy":
        for g in GROUPS:
            X[f"L_{g}_t0"] = df[f"L_{g}_raw_t0"] - gs[g] * (df["obsi_air_c_t0"] - rx.TEMP_REF_C)
    return X, Y


@contextmanager
def patched_build_xy(fn):
    rx.build_xy = fn
    try:
        yield
    finally:
        rx.build_xy = _ORIG_BUILD_XY


# ------------------------------------------------------------------------ paired inference

def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def _wilcoxon_p(d):
    d = np.asarray(d, float)
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def paired_section_test(y, pa, pb, cells, n_boot=2000, seed=0):
    """Paired comparison of model A with model B on identical pairs, with section_id as the resampling unit.

    Two RMSE estimands are compared. Pair-weighted: sqrt(sum of squared errors / number of pairs). Section-balanced: sqrt of
    the mean over sections of the section MSE, so every section has equal weight. delta = RMSE_A - RMSE_B (negative favors A).
    Each bootstrap replicate resamples whole sections with replacement and recomputes both deltas. Wilcoxon signed-rank
    tests use the per-section MSE difference and the per-section MAE difference.
    """
    y, pa, pb = (np.asarray(v, float) for v in (y, pa, pb))
    cells = np.asarray(cells).astype(str)
    uniq, inv = np.unique(cells, return_inverse=True)
    n = np.bincount(inv).astype(float)
    ssa, ssb = np.bincount(inv, weights=(pa - y) ** 2), np.bincount(inv, weights=(pb - y) ** 2)
    sab, sbb = np.bincount(inv, weights=np.abs(pa - y)), np.bincount(inv, weights=np.abs(pb - y))
    mse_a, mse_b = ssa / n, ssb / n
    mae_a, mae_b = sab / n, sbb / n

    def deltas(k):
        pw = np.sqrt(ssa[k].sum() / n[k].sum()) - np.sqrt(ssb[k].sum() / n[k].sum())
        sb = np.sqrt(mse_a[k].mean()) - np.sqrt(mse_b[k].mean())
        return pw, sb

    allk = np.arange(len(uniq))
    pw0, sb0 = deltas(allk)
    rng = np.random.default_rng(seed)
    d = np.array([deltas(rng.integers(0, len(uniq), len(uniq))) for _ in range(n_boot)])
    q = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))
    return {"n_sections": int(len(uniq)), "n_pairs": int(len(y)),
            "delta_pair_weighted": float(pw0), "pw_ci_lo": q(d[:, 0])[0], "pw_ci_hi": q(d[:, 0])[1],
            "delta_section_balanced": float(sb0), "sb_ci_lo": q(d[:, 1])[0], "sb_ci_hi": q(d[:, 1])[1],
            "p_wilcoxon_section_mse": _wilcoxon_p(mse_a - mse_b), "p_wilcoxon_section_mae": _wilcoxon_p(mae_a - mae_b),
            "sections_a_lower_mse": int((mse_a < mse_b).sum()), "sections_b_lower_mse": int((mse_a > mse_b).sum())}


def add_holm(rows):
    """Holm adjustment within one family: all comparisons sharing split, target and the identifying keys."""
    if not rows:
        return rows
    for col in ("p_wilcoxon_section_mse", "p_wilcoxon_section_mae"):
        adj = holm([r[col] for r in rows])
        for r, a in zip(rows, adj):
            r[col.replace("p_wilcoxon", "p_holm")] = float(a)
    return rows


COMPARISONS = [("residual_decomposition", "ridge"), ("residual_decomposition", "persistence"), ("ridge", "persistence"),
               ("elastic_net", "persistence"), ("random_forest", "persistence"), ("lightgbm", "persistence"),
               ("train_mean", "persistence")]


def paired_rows_from_arrays(split, preds, Y, cells, comparisons, n_boot, seed, extra=None):
    rows = []
    for t, tn in enumerate(TARGETS):
        block = [{"split": split, "target": tn, "model_a": a, "model_b": b,
                  **paired_section_test(Y[:, t], preds[a][:, t], preds[b][:, t], cells, n_boot, seed), **(extra or {})}
                 for a, b in comparisons if a in preds and b in preds]
        rows += add_holm(block)
    return rows


def paired_tests_from_main(root: Path, n_boot: int, seed: int) -> pd.DataFrame:
    d = pd.read_csv(root / "results" / "cv_predictions_all.csv", dtype={"cell": str})
    rows = []
    for tn in TARGETS:
        sub = {m: g[g["target"] == tn].reset_index(drop=True) for m, g in d.groupby("model")}
        ref = sub["persistence"]
        block = [{"split": "nested_cv", "target": tn, "model_a": a, "model_b": b,
                  **paired_section_test(ref["y_true"], sub[a]["y_pred"], sub[b]["y_pred"], ref["cell"], n_boot, seed)}
                 for a, b in COMPARISONS if a in sub and b in sub]
        rows += add_holm(block)
    return pd.DataFrame(rows)


# --------------------------------------------------------------- stage-level metrics (3A.7)

def _rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def stage_metrics(root: Path, n_boot: int, seed: int):
    """Experiment 1 Stage 1 and Stage 2 metrics from the exported outer-test predictions of the refitted learners."""
    st = pd.read_csv(root / "results" / "cv_stage_predictions.csv", dtype={"cell": str})
    rows, pairs = [], []
    for k, tn in (("S", "structural"), ("A", "acoustic")):
        y, base, corr = st[f"y_{k}"].to_numpy(), st[f"base_{k}"].to_numpy(), st[f"corr_{k}"].to_numpy()
        comb = base + corr
        resid = y - base                           # actual base-model residual
        rows.append({
            "experiment": "experiment_1_nested_cv", "target": tn, "n_pairs": int(len(y)), "n_sections": int(st["cell"].nunique()),
            "base_rmse": _rmse(base - y), "base_mae": float(np.mean(np.abs(base - y))),
            "combined_rmse": _rmse(comb - y), "combined_mae": float(np.mean(np.abs(comb - y))),
            "correction_mean": float(corr.mean()), "correction_sd": float(corr.std()), "correction_variance": float(corr.var()),
            "correction_mean_abs": float(np.mean(np.abs(corr))), "correction_min": float(corr.min()), "correction_max": float(corr.max()),
            "correction_p05": float(np.quantile(corr, 0.05)), "correction_p25": float(np.quantile(corr, 0.25)),
            "correction_p50": float(np.quantile(corr, 0.5)), "correction_p75": float(np.quantile(corr, 0.75)),
            "correction_p95": float(np.quantile(corr, 0.95)),
            "base_residual_sd": float(resid.std()), "base_residual_mean": float(resid.mean()),
            "residual_prediction_rmse": _rmse(corr - resid), "residual_prediction_r2": float(1 - np.sum((corr - resid) ** 2) / np.sum((resid - resid.mean()) ** 2)),
            "corr_correction_vs_base_residual": float(np.corrcoef(corr, resid)[0, 1]) if corr.std() > 0 else float("nan"),
            "delta_rmse_combined_minus_base": _rmse(comb - y) - _rmse(base - y)})
        r = paired_section_test(y, comb, base, st["cell"], n_boot, seed)
        pairs.append({"experiment": "experiment_1_nested_cv", "target": tn, "model_a": "combined", "model_b": "base_f_train", **r})
    rows.append({"experiment": "experiment_2_chronological_holdout", "target": "both", "status": "BLOCKED"})
    return pd.DataFrame(rows), pd.DataFrame(add_holm([p for p in pairs if p["target"] == "structural"]) +
                                            add_holm([p for p in pairs if p["target"] == "acoustic"]))


# ---------------------------------------------------------- temperature sensitivity

def _models(cfg):
    m = cfg["models"]
    return {"persistence": {"model": "persistence"}, "ridge": {"grid": m["ridge"]}, "elastic_net": {"grid": m["elastic_net"]},
            "residual_decomposition": {"grid": m["residual_decomposition"]}}


def temperature_sensitivity(df, cfg, seed, n_boot):
    """Experiment 1 only. (a) fixed reported slopes and (b) fold-local training-only re-estimation, on identical folds."""
    specs = _models(cfg)
    rows, cmp_rows = [], []
    regimes = [("a_fixed", name, SlopeCache("fixed", v), _ORIG_BUILD_XY) for name, v in FIXED_SLOPES.items()]
    regimes += [("b_fold_local", "none", SlopeCache("none"), _ORIG_BUILD_XY), ("b_fold_local", "pooled", SlopeCache("pooled"), _ORIG_BUILD_XY),
                ("b_fold_local", "within", SlopeCache("within"), _ORIG_BUILD_XY), ("b_fold_local", "band_group", SlopeCache("group"), build_xy_group)]
    for analysis, name, cache, fn in regimes:
        with patched_build_xy(fn):
            p, Y, _, _ = rx.nested_cv(df, specs, cache, cfg, seed, "energy")
        tag = {"analysis": analysis, "regime": name}
        rows += [dict(r, **tag) for r in rx.metric_rows("nested_cv", p, Y, df["cell"].to_numpy(), n_boot, seed)]
        cmp_rows += [dict(r, **tag) for r in paired_rows_from_arrays(
            "nested_cv", p, Y, df["cell"].to_numpy(), [("residual_decomposition", "ridge"), ("residual_decomposition", "persistence")], n_boot, seed)]
        print("temperature regime done:", analysis, name, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(cmp_rows)


def band_group_slopes(df, n_boot, seed) -> pd.DataFrame:
    rows = []
    names = {"overall": "overall", "low": "below 630 Hz", "mid": "630 to 2000 Hz", "high": "2000 Hz and above"}
    for g in ("overall",) + GROUPS:
        key = "L_overall" if g == "overall" else f"L_{g}"
        a = pd.DataFrame({"cell": df["cell"], "date": df["t0"], "level_db": df[f"{key}_raw_t0"], "temp": df["obsi_air_c_t0"]})
        b = pd.DataFrame({"cell": df["cell"], "date": df["t1"], "level_db": df[f"{key}_raw_t1"], "temp": df["obsi_air_c_t1"]})
        v = pd.concat([a, b], ignore_index=True).drop_duplicates(["cell", "date"])
        v["speed"] = rx.SPEED_PROTOCOL
        for mode in ("within_cell", "pooled"):
            est = float(_slopes(v, mode, rx.SPEED_PROTOCOL, rx.TEMP_REF_C)[1])
            lo, hi = cluster_bootstrap(v, mode, rx.SPEED_PROTOCOL, rx.TEMP_REF_C, n_boot, 0.95, seed)
            rows.append({"band_group": names[g], "estimator": mode, "slope_db_per_c": est, "ci_lo": float(lo[1]), "ci_hi": float(hi[1]),
                         "visits": int(len(v)), "note": "all declared sections, descriptive only"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ information set

def exante_covariates(df: pd.DataFrame, air: pd.Series, origin: pd.Series) -> pd.DataFrame:
    """Replace the two realized-interval covariates by proxies built only from records dated on or before the origin.

    origin is the latest component visit date (OBSI, FWD, texture) of the t0 triple.
    dlog_esal: the section's mean ESAL accrual per year up to t0 (ESAL at t0 divided by age at t0) times the planned horizon.
    d_fwd_air5d_c: the climatological 5-day mean air temperature for the calendar day of the planned FWD revisit, from MERRA-2
    days dated on or before the origin, minus the 5-day mean at the t0 FWD visit.
    """
    out = df.copy()
    esal0 = np.maximum(10.0 ** df["log_esal_t0"].to_numpy(float) - 1.0, 0.0)
    age = df["age_yr_t0"].to_numpy(float)
    rate = np.where(age > 0, esal0 / np.where(age > 0, age, 1.0), 0.0)
    out["dlog_esal"] = np.log10(1.0 + rate * df["horizon_years"].to_numpy(float))
    first = air.index.min().year
    vals = []
    for fwd1, up in zip(df["fwd_t1"], origin):
        up = pd.Timestamp(up).normalize()
        cl = []
        for yr in range(first, up.year + 1):
            try:
                d = pd.Timestamp(year=yr, month=fwd1.month, day=fwd1.day)
            except ValueError:
                continue
            if d > up:
                continue
            v = prior_days_mean(air, d, 5)
            if np.isfinite(v):
                cl.append(v)
        vals.append(np.mean(cl) if cl else np.nan)
    out["d_fwd_air5d_c"] = np.asarray(vals) - df["fwd_air5d_c_t0"].to_numpy(float)
    return out


def information_set(df, cfg, seed, n_boot, root: Path):
    dv = attach_visit_dates(df, root)
    origin = pair_dates(dv)["start_max"]
    d_ex = exante_covariates(df, merra_series(root), origin)
    usable = (d_ex["dlog_esal"].notna() & d_ex["d_fwd_air5d_c"].notna()).to_numpy()
    d_ret, d_ex = df[usable].reset_index(drop=True), d_ex[usable].reset_index(drop=True)
    specs = _models(cfg)
    rows, cmp_rows = [], []
    for info, frame in (("conditional_retrospective", d_ret), ("ex_ante_t0_only", d_ex)):
        p, Y, _, _ = rx.nested_cv(frame, specs, SlopeCache("pooled"), cfg, seed, "energy")
        rows += [dict(r, information_set=info) for r in rx.metric_rows("nested_cv", p, Y, frame["cell"].to_numpy(), n_boot, seed)]
        cmp_rows += [dict(r, information_set=info) for r in paired_rows_from_arrays(
            "nested_cv", p, Y, frame["cell"].to_numpy(), [("residual_decomposition", "ridge"), ("residual_decomposition", "persistence")], n_boot, seed)]
        print("information set done:", info, flush=True)
    summary = {"pairs_in": int(len(df)), "pairs_used": int(usable.sum()), "pairs_dropped_for_missing_proxy": int((~usable).sum()),
               "corr_dlog_esal_realized_vs_proxy": float(np.corrcoef(d_ret["dlog_esal"], d_ex["dlog_esal"])[0, 1]),
               "corr_d_fwd_air_realized_vs_proxy": float(np.corrcoef(d_ret["d_fwd_air5d_c"], d_ex["d_fwd_air5d_c"])[0, 1])}
    return pd.DataFrame(rows), pd.DataFrame(cmp_rows), summary


def feature_availability_register(df: pd.DataFrame, root: Path) -> dict:
    dv = attach_visit_dates(df, root)
    lag = lambda col: {"min_days_after_obsi_t0": int((dv[col] - dv["t0"]).dt.days.min()), "max_days_after_obsi_t0": int((dv[col] - dv["t0"]).dt.days.max())}
    origin = pair_dates(dv)["start_max"]
    fwd = {"measured_at": "FWD visit date at t0 (fwd_t0)", **lag("fwd_t0")}
    tex = {"measured_at": "van texture visit date at t0 (mpd_t0)", **lag("mpd_t0")}
    obsi = {"measured_at": "OBSI test date at t0", "min_days_after_obsi_t0": 0, "max_days_after_obsi_t0": 0}
    known = "known at the forecast origin (latest component visit date of the t0 triple)"
    reg = []
    for c in ("D0_um_t0", "SCI_um_t0", "BDI_um_t0", "BCI_um_t0", "AREA_mm_t0", "fwd_air5d_c_t0", "season_sin_t0", "season_cos_t0"):
        reg.append({"feature": c, "class": "known_at_origin", "availability": known, "timestamp": fwd})
    reg.append({"feature": "macrotexture_mm_t0", "class": "known_at_origin", "availability": known, "timestamp": tex})
    for c in ("L_overall_t0", "L_low_t0", "L_mid_t0", "L_high_t0", "age_yr_t0", "log_esal_t0"):
        reg.append({"feature": c, "class": "known_at_origin", "availability": known, "timestamp": obsi})
    reg.append({"feature": "horizon_years", "class": "planned_design_variable",
                "availability": "known at the origin only if the revisit is scheduled; it is the planned interval", "timestamp": obsi})
    reg.append({"feature": "d_fwd_air5d_c", "class": "realized_over_interval",
                "availability": "uses the MERRA-2 5-day air temperature at the t1 FWD visit, not known at the origin",
                "timestamp": {"measured_at": "FWD visit date at t1 (fwd_t1)", "after_origin": True}})
    reg.append({"feature": "dlog_esal", "class": "realized_over_interval",
                "availability": "uses the ESAL accrued between the two OBSI tests, not known at the origin",
                "timestamp": {"measured_at": "OBSI test date at t1", "after_origin": True}})
    return {"origin_definition": "latest component visit date (OBSI, FWD, texture) of the t0 triple",
            "origin_minus_obsi_t0_days": {"min": int((origin - dv["t0"]).dt.days.min()), "max": int((origin - dv["t0"]).dt.days.max())},
            "predictors": reg,
            "targets": {"structural": {"definition": "ln(D0 at t1 / D0 at t0)", "after_origin": True},
                        "acoustic": {"definition": "OBSI level at t1 shifted to 20 C with the frozen slope and the air temperature at the t1 test",
                                     "after_origin": True,
                                     "note": "the shift uses the realized t1 air temperature, so the target is the level at the reference temperature"}},
            "ex_ante_replacements": {"dlog_esal": "ESAL accrual rate to t0 times the planned horizon",
                                     "d_fwd_air5d_c": "climatological 5-day mean at the planned FWD date from MERRA-2 dated no later than the origin, minus the t0 value"}}


# -------------------------------------------------------------------------------- main

def main(root: Path = REPO, only: set | None = None) -> int:
    root = Path(root)
    rx.require_go(root)
    cfg = rx.load_yaml(root / "config" / "experiments.yaml")
    seed = int(cfg["seed"])
    res, rep = root / "results", root / "reports"
    df, _ = rx.load_table(root / "data" / "processed" / "model_table.csv")
    want = lambda k: only is None or k in only
    if want("paired"):
        paired_tests_from_main(root, 2000, seed).to_csv(res / "paired_tests.csv", index=False)
        print("paired tests written", flush=True)
    if want("stage"):
        a, b = stage_metrics(root, 2000, seed)
        a.to_csv(res / "stage_metrics.csv", index=False)
        b.to_csv(res / "stage_paired_tests.csv", index=False)
        print("stage metrics written", flush=True)
    if want("temperature"):
        a, b = temperature_sensitivity(df, cfg, seed, 500)
        a.to_csv(res / "temperature_sensitivity.csv", index=False)
        b.to_csv(res / "temperature_sensitivity_paired.csv", index=False)
        band_group_slopes(df, 500, seed).to_csv(res / "band_group_slopes.csv", index=False)
        print("temperature sensitivity written", flush=True)
    if want("info"):
        a, b, s = information_set(df, cfg, seed, 500, root)
        a.to_csv(res / "information_set.csv", index=False)
        b.to_csv(res / "information_set_paired.csv", index=False)
        reg = feature_availability_register(df, root)
        reg["ex_ante_run"] = s
        (rep / "feature_availability_register.json").write_text(json.dumps(reg, indent=2), encoding="utf-8")
        print("information set written", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(only=set(sys.argv[1:]) or None))
    except rx.StageGateError as exc:
        print(f"STATUS: AWAITING_REAL_DATA\n{exc}")
        sys.exit(2)
