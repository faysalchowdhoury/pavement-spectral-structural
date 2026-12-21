"""Two additional audits requested after the pre-submission review. Refuses to run unless Stage 0B reports GO.

(1) Leave-one-campaign-out (LOCO). The 95 pairs touch nine OBSI dates. A held-out campaign is a group of test dates. Test pairs
    are the pairs whose t1 date falls in that group. Training pairs are the pairs touching none of the held-out dates, at t0 or
    t1, so no OBSI visit of the held-out campaign enters calibration, scaling, tuning or fitting. Sections are NOT held out here,
    so the same sections can appear in training at other dates. This isolates the campaign effect that section-grouped CV
    cannot, and it is not a chronological test: later campaigns can be in training.
    Models: persistence, train mean, ridge, elastic net and the residual decomposition. Random forest and LightGBM are not
    rerun. The calibration bootstrap uses the main run's 500 outer and 100 inner draws.
(2) Covariate-only coupling ablation. The residual decomposition is rerun with the structural side restricted to the
    non-basin covariates (FWD air temperature, season, horizon, age, traffic). Together with the existing no-coupling and
    basin-only rows, it tests directly whether coupling through the covariates alone reproduces the acoustic gain.

Outputs: results/campaign_loco_*.csv/json, results/covariate_coupling_*.csv. Sign convention: delta = RMSE(A) - RMSE(B).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as rx  # noqa: E402
from run_audit import add_holm, paired_section_test  # noqa: E402
from stage0b_global_matching import load_yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TARGETS = rx.TARGETS
COVARIATE_COLS = ["fwd_air5d_c_t0", "d_fwd_air5d_c", "season_sin_t0", "season_cos_t0", "horizon_years", "age_yr_t0",
                  "log_esal_t0", "dlog_esal"]
MIN_TEST, MIN_TRAIN = 9, 20
# dates less than ten days apart are one campaign (the two November 2017 dates)
MERGE_DAYS = 10


def campaigns(df: pd.DataFrame) -> list[list[pd.Timestamp]]:
    dates = sorted(set(df["t0"]) | set(df["t1"]))
    groups = [[dates[0]]]
    for d in dates[1:]:
        if (d - groups[-1][-1]).days < MERGE_DAYS:
            groups[-1].append(d)
        else:
            groups.append([d])
    return groups


def loco(df, cfg, seed):
    specs = {k: v for k, v in rx.main_models(cfg).items()
             if k in ("persistence", "train_mean", "ridge", "elastic_net", "residual_decomposition")}
    cache = rx.CalibrationCache(500, 0.95, seed)
    cache.inner_boot = 100
    rows, info, preds_all = [], [], []
    for g in campaigns(df):
        te = df[df["t1"].isin(g)]
        tr = df[~(df["t0"].isin(g) | df["t1"].isin(g))]
        rec = {"campaign_dates": [str(d.date()) for d in g], "n_test_pairs": int(len(te)),
               "test_sections": int(te["cell"].nunique()), "n_train_pairs": int(len(tr)),
               "train_sections": int(tr["cell"].nunique()),
               "sections_in_both": int(len(set(te["cell"]) & set(tr["cell"])))}
        if len(te) < MIN_TEST or len(tr) < MIN_TRAIN:
            rec["status"] = "SKIPPED"
            rec["reason"] = f"needs at least {MIN_TEST} test and {MIN_TRAIN} training pairs"
            info.append(rec)
            continue
        p, ch, cal, diag, yev = rx.run_models(tr, te, specs, cache, cfg, "energy", seed, assert_disjoint=False)
        rec["status"] = "RAN"
        rec["train_calibration_slope"] = float(cal.slope_temp)
        rec["chosen"] = {m: v["params"] for m, v in ch.items()}
        info.append(rec)
        for m, pm in p.items():
            for j, t in enumerate(TARGETS):
                preds_all.append(pd.DataFrame({"campaign": "+".join(rec["campaign_dates"]), "model": m, "target": t,
                                               "cell": te["cell"].to_numpy(), "t1": te["t1"].to_numpy(),
                                               "y_true": yev[:, j], "y_pred": pm[:, j]}))
    pa = pd.concat(preds_all, ignore_index=True)
    return pa, info


def metrics_and_paired(pa, n_boot, seed, comps):
    mrows, prows = [], []
    for t in TARGETS:
        sub = pa[pa["target"] == t]
        models = list(sub["model"].unique())
        base = sub[sub["model"] == "persistence"]
        for m in models:
            s = sub[sub["model"] == m]
            e = s["y_pred"].to_numpy() - s["y_true"].to_numpy()
            rm = float(np.sqrt(np.mean(e ** 2)))
            pr = base["y_pred"].to_numpy() - base["y_true"].to_numpy()
            mrows.append({"target": t, "model": m, "n": len(s), "sections": int(s["cell"].nunique()), "rmse": rm,
                          "mae": float(np.mean(np.abs(e))), "skill_vs_persistence": float(1 - rm / np.sqrt(np.mean(pr ** 2)))})
        piv = {m: sub[sub["model"] == m].reset_index(drop=True) for m in models}
        ref = piv[models[0]]
        block = []
        for a, b in comps:
            if a in piv and b in piv:
                block.append({"target": t, "model_a": a, "model_b": b,
                              **paired_section_test(ref["y_true"], piv[a]["y_pred"], piv[b]["y_pred"], ref["cell"], n_boot, seed)})
        prows += add_holm(block)
    return pd.DataFrame(mrows), pd.DataFrame(prows)


def covariate_coupling(df, cfg, seed):
    rd = cfg["models"]["residual_decomposition"]
    specs = {"persistence": {"model": "persistence"}, "train_mean": {"model": "train_mean"},
             "residual_decomposition": {"grid": rd},
             "residual_no_coupling": {"model": "residual_decomposition", "grid": {"base_alpha": rd["base_alpha"]},
                                      "fixed": {"use_coupling": False}},
             "residual_basin_coupling": {"model": "residual_decomposition", "grid": rd,
                                         "struct_cols_override": rx.BASIN_COLS},
             "residual_covariate_coupling": {"model": "residual_decomposition", "grid": rd,
                                             "struct_cols_override": COVARIATE_COLS},
             "ridge": {"grid": cfg["models"]["ridge"]}}
    cache = rx.CalibrationCache(500, 0.95, seed)
    cache.inner_boot = 100
    out, ytrue, folds, chosen = rx.nested_cv(df, specs, cache, cfg, seed, "energy")
    rows = []
    for m, p in out.items():
        for j, t in enumerate(TARGETS):
            rows.append(pd.DataFrame({"model": m, "target": t, "cell": df["cell"].to_numpy(), "y_true": ytrue[:, j],
                                      "y_pred": p[:, j]}))
    return pd.concat(rows, ignore_index=True), chosen


def main(root: Path = REPO) -> int:
    rx.require_go(root)
    cfg = load_yaml(root / "config" / "experiments.yaml")
    seed = int(cfg["seed"])
    res = root / "results"
    df, _ = rx.load_table(root / "data" / "processed" / "model_table.csv")
    print(f"{len(df)} pairs, {df['cell'].nunique()} sections", flush=True)

    pa, info = covariate_coupling(df, cfg, seed)
    comps = [("residual_covariate_coupling", "residual_no_coupling"), ("residual_basin_coupling", "residual_no_coupling"),
             ("residual_decomposition", "residual_no_coupling"), ("residual_covariate_coupling", "residual_decomposition"),
             ("residual_basin_coupling", "residual_covariate_coupling"), ("residual_covariate_coupling", "ridge"),
             ("residual_decomposition", "ridge")]
    m, p = metrics_and_paired(pa, 2000, seed, comps)
    m.to_csv(res / "covariate_coupling_metrics.csv", index=False)
    p.to_csv(res / "covariate_coupling_paired.csv", index=False)
    print(m.to_string(), flush=True)
    print(p[["target", "model_a", "model_b", "delta_pair_weighted", "pw_ci_lo", "pw_ci_hi"]].to_string(), flush=True)

    pl, info = loco(df, cfg, seed)
    lcomps = [("residual_decomposition", "ridge"), ("ridge", "persistence"), ("residual_decomposition", "persistence"),
              ("elastic_net", "persistence"), ("train_mean", "persistence")]
    m2, p2 = metrics_and_paired(pl, 2000, seed, lcomps)
    m2.to_csv(res / "campaign_loco_metrics.csv", index=False)
    p2.to_csv(res / "campaign_loco_paired.csv", index=False)
    pl.to_csv(res / "campaign_loco_predictions.csv", index=False)
    (res / "campaign_loco_audit.json").write_text(json.dumps(
        {"min_test_pairs": MIN_TEST, "min_train_pairs": MIN_TRAIN, "merge_days": MERGE_DAYS, "campaigns": info}, indent=2),
        encoding="utf-8")
    print(m2.to_string(), flush=True)
    print(p2[["target", "model_a", "model_b", "delta_pair_weighted", "pw_ci_lo", "pw_ci_hi"]].to_string(), flush=True)
    print(json.dumps(info, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
