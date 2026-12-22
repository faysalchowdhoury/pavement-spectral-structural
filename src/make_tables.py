"""Write manuscript tables 1 to 6 and a numbers file from the exported result files. Needs Stage 0B GO.

Nothing is typed by hand: every cell comes from reports/stage0b_status.json or results/*.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
NAMES = {"persistence": "Persistence", "train_mean": "Training mean",
         "residual_basin_coupling": "Residual, basin-only structural coupling", "ridge_date_proxy_only": "Ridge, season, temperature and age only", "ridge": "Ridge", "elastic_net": "Elastic net", "random_forest": "Random forest",
         "lightgbm": "LightGBM", "residual_decomposition": "Residual decomposition",
         "residual_no_coupling": "Residual, coupling removed", "residual_db_averaged_bands": "Residual, dB-averaged bands",
         "ridge_structural_only": "Ridge, structural features only", "ridge_spectral_only": "Ridge, spectral features only"}
TNAME = {"structural": r"$\ln(D_0^{t_1}/D_0^{t_0})$", "acoustic": "OBSI level (dBA)"}


class StageGateError(RuntimeError):
    pass


def require_go(root: Path) -> None:
    p = Path(root) / "reports" / "stage0b_status.json"
    status = json.loads(p.read_text(encoding="utf-8")).get("status") if p.exists() else "AWAITING_REAL_DATA"
    if status != "GO":
        raise StageGateError(f"Stage 0B status is {status}. Tables are blocked.")


def f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def interval(lo, hi, d=3):
    return f"[{f(lo, d)}, {f(hi, d)}]"


def tex_escape(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _C(w):
    return ">{\\centering\\arraybackslash}p{" + str(w) + "\\linewidth}"


def _L(w):
    return ">{\\raggedright\\arraybackslash}p{" + str(w) + "\\linewidth}"


def table(caption, label, header, rows, colfmt):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    pre, post = "", ""          # one font size for every table: no scaling
    return (f"\\begin{{table}}[H]\n\\centering\n\\footnotesize\n\\setlength{{\\tabcolsep}}{{3pt}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"{pre}\\begin{{tabular}}{{{colfmt}}}\n\\toprule\n{' & '.join(header)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}{post}\n\\end{{table}}\n")


def metric_table(m: pd.DataFrame, models: list, caption: str, label: str, with_ci=True, extra_col=None):
    rows = []
    for mod in models:
        row = [NAMES.get(mod, tex_escape(mod))]
        for t in ("structural", "acoustic"):
            r = m[(m["model"] == mod) & (m["target"] == t)]
            if r.empty:
                row += ["n/a"] * 4
                continue
            r = r.iloc[0]
            cell = f(r["rmse"]) + (" " + interval(r["rmse_lo"], r["rmse_hi"], 3) if with_ci else "")
            row += [cell, f(r["mae"]), f(r["r2"], 2), f(r["skill_vs_persistence"], 2) if mod != "persistence" else "0"]
        rows.append(row)
    hdr = ["Model"] + [f"{TNAME[t]} {k}" for t in ("structural", "acoustic") for k in ("RMSE", "MAE", r"$R^2$", "Skill")]
    # compress: group header carried in caption; keep short column names
    hdr = ["Model", "RMSE (S)", "MAE (S)", r"$R^2$ (S)", "Skill (S)", "RMSE (A)", "MAE (A)", r"$R^2$ (A)", "Skill (A)"]
    return table(caption, label, hdr, rows, _L(0.12) + _C(0.12) + "ccc" + _C(0.12) + "ccc")


def _p(x):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else ("<0.001" if x < 0.001 else f"{x:.3f}")


def _ci(lo, hi, d=3):
    return f"[{lo:.{d}f}, {hi:.{d}f}]"


def write_audit_tables(root: Path, out: Path) -> None:
    """Split, stage, paired, temperature and information-set tables. Every cell comes from reports/ and results/."""
    res, rep = root / "results", root / "reports"
    sa = json.loads((rep / "split_audit.json").read_text(encoding="utf-8"))
    e1, e2 = sa["experiment_1"], sa["experiment_2"]
    rows = []
    for fo in e1["outer_folds"]:
        rows.append([f"Exp. 1 outer fold {fo['outer_fold'] + 1}", str(fo["train_pairs"]), str(fo["train_sections"]), str(fo["test_pairs"]),
                     str(fo["test_sections"]), str(fo["section_overlap"]), "complete"])
    pp = pd.DataFrame(e2["per_test_pair"])
    for d, g in pp.groupby("test_t0"):
        rows.append([f"Exp. 2 origin {d}", f"{int(g['eligible_training_pairs'].min())}", f"{int(g['eligible_training_sections'].min())}",
                     str(len(g)), str(g["section"].nunique()), f"{int(g['same_section_eligible_pairs'].sum())} same-section pairs",
                     "BLOCKED" if (g["status"] == "BLOCKED").all() else "partly feasible"])
    (out / "table_split_audit.tex").write_text(table(
        "Train and test counts of Experiment 1 and of the embargoed Experiment 2.",
        "tab:splits", ["Split", "Train pairs", "Train sections", "Test pairs", "Test sections", "Sections shared", "Status"], rows, "lcccccc"), encoding="utf-8")

    sm = pd.read_csv(res / "stage_metrics.csv")
    sp_ = pd.read_csv(res / "stage_paired_tests.csv")
    rows = []
    for _, r in sm[sm["experiment"] == "experiment_1_nested_cv"].iterrows():
        pr = sp_[sp_["target"] == r["target"]].iloc[0]
        rows.append([TNAME[r["target"]], f(r["base_rmse"]), f(r["base_mae"]), f(r["combined_rmse"]), f(r["combined_mae"]),
                     f(r["delta_rmse_combined_minus_base"], 3) + " " + _ci(pr["pw_ci_lo"], pr["pw_ci_hi"]), _p(pr["p_holm_section_mse"])])
    (out / "table_stage_metrics.tex").write_text(table(
        "Stage 1 base learner and combined model in Experiment 1. Delta is combined minus base RMSE.",
        "tab:stage", ["Target", "Base RMSE", "Base MAE", "Combined RMSE", "Combined MAE", r"$\Delta$RMSE [95\% CI]", r"$p_{\mathrm{Holm}}$"], rows, "lcccccc"), encoding="utf-8")
    rows = []
    for _, r in sm[sm["experiment"] == "experiment_1_nested_cv"].iterrows():
        rows.append([TNAME[r["target"]], f(r["correction_mean"], 3), f(r["correction_sd"], 3), f(r["correction_p05"], 3) + " to " + f(r["correction_p95"], 3),
                     f(r["base_residual_sd"], 3), f(r["residual_prediction_rmse"], 3), f(r["residual_prediction_r2"], 2)])
    (out / "table_stage_corrections.tex").write_text(table(
        "Stage 2 residual corrections in Experiment 1.",
        "tab:corrections", ["Target", "Mean", "SD", "5th to 95th", "Base residual SD", "Prediction RMSE", "$R^2$"], rows, "lcccccc"), encoding="utf-8")

    pt = pd.read_csv(res / "paired_tests.csv")
    rows = []
    for _, r in pt.iterrows():
        rows.append([TNAME[r["target"]], f"{NAMES[r['model_a']]} vs {NAMES[r['model_b']]}", f(r["delta_pair_weighted"]) + " " + _ci(r["pw_ci_lo"], r["pw_ci_hi"], 3),
                     f(r["delta_section_balanced"]) + " " + _ci(r["sb_ci_lo"], r["sb_ci_hi"], 3), _p(r["p_holm_section_mse"]), _p(r["p_holm_section_mae"])])
    (out / "table_paired.tex").write_text(table(
        "Paired section-level comparisons in Experiment 1 across " + str(int(pt["n_sections"].iloc[0])) + " sections and " + str(int(pt["n_pairs"].iloc[0])) +
        " pairs. Delta is the RMSE of the first model minus that of the second, so negative favors the first.",
        "tab:paired", ["Target", "Comparison", r"$\Delta$ pair-weighted", r"$\Delta$ section-balanced", r"$p_{\mathrm{Holm}}$ MSE", r"$p_{\mathrm{Holm}}$ MAE"], rows, _C(0.15) + _L(0.2) + _C(0.16) + _C(0.16) + "cc"), encoding="utf-8")

    ts = pd.read_csv(res / "temperature_sensitivity.csv")
    tp = pd.read_csv(res / "temperature_sensitivity_paired.csv")
    lab = {"fixed_zero": "Fixed 0", "fixed_within_section_reported": r"Fixed $-0.035$", "fixed_pooled_reported": r"Fixed $+0.047$",
           "none": "Training only, none", "pooled": "Training only, pooled", "within": "Training only, within section", "band_group": "Training only, band groups"}
    rows = []
    for (an, rg), g in ts.groupby(["analysis", "regime"], sort=False):
        for t in ("structural", "acoustic"):
            q = g[g["target"] == t].set_index("model")["rmse"]
            c = tp[(tp["analysis"] == an) & (tp["regime"] == rg) & (tp["target"] == t) & (tp["model_b"] == "ridge")].iloc[0]
            order_ = ">".join({"ridge": "R", "elastic_net": "E", "residual_decomposition": "D"}[m] for m in q.drop("persistence").sort_values().index.tolist())
            rows.append([lab[rg] if t == "structural" else "", "S" if t == "structural" else "A", f(q["persistence"]), f(q["ridge"]), f(q["residual_decomposition"]),
                         f(c["delta_pair_weighted"], 3) + " " + _ci(c["pw_ci_lo"], c["pw_ci_hi"], 3), order_])
    (out / "table_temperature.tex").write_text(table(
        "Temperature calibration sensitivity in Experiment 1 (S stiffness, A OBSI level). Order lists the learned models by RMSE, best first (R ridge, E elastic net, D decomposition).",
        "tab:temperature", ["Regime", "Target", "Persist.", "Ridge", "Decomp.", r"$\Delta$ D$-$R [95\% CI]", "Order"], rows, "llccccc"), encoding="utf-8")
    bg = pd.read_csv(res / "band_group_slopes.csv")
    rows = [[r["band_group"], "within section" if r["estimator"] == "within_cell" else "pooled", f(r["slope_db_per_c"], 3), _ci(r["ci_lo"], r["ci_hi"], 3)] for _, r in bg.iterrows()]
    (out / "table_band_slopes.tex").write_text(table(
        "Temperature slope by band group (dBA per degree Celsius) on all declared sections, descriptive.",
        "tab:bandslopes", ["Band group", "Estimator", "Slope", "95\\% interval"], rows, "llcc"), encoding="utf-8")

    if (res / "covariate_coupling_metrics.csv").exists():
        cm = pd.read_csv(res / "covariate_coupling_metrics.csv")
        cp = pd.read_csv(res / "covariate_coupling_paired.csv")
        names = [("residual_no_coupling", "Coupling removed"), ("residual_basin_coupling", "Basin-only coupling"),
                 ("residual_covariate_coupling", "Covariate-only coupling"), ("residual_decomposition", "Full coupling"), ("ridge", "Ridge, all features")]
        rows = []
        for key, nm in names:
            q = cm[cm["model"] == key].set_index("target")["rmse"]
            if key == "residual_no_coupling":
                dl = "reference"
            elif key == "ridge":
                dl = "n/a"
            else:
                c = cp[(cp["target"] == "acoustic") & (cp["model_a"] == key) & (cp["model_b"] == "residual_no_coupling")].iloc[0]
                dl = f(c["delta_pair_weighted"], 3) + " " + _ci(c["pw_ci_lo"], c["pw_ci_hi"], 3)
            rows.append([nm, f(q["structural"]), f(q["acoustic"]), dl])
        (out / "table_covariate_coupling.tex").write_text(table(
            "Coupling ablation by input set in Experiment 1. Delta is the acoustic RMSE minus that of the uncoupled model.",
            "tab:covcoupling", ["Model", "Stiffness RMSE", "OBSI RMSE (dBA)", r"$\Delta$ OBSI vs uncoupled [95\% CI]"], rows, "lccc"), encoding="utf-8")
    if (res / "campaign_loco_metrics.csv").exists():
        lm = pd.read_csv(res / "campaign_loco_metrics.csv")
        lp = pd.read_csv(res / "campaign_loco_paired.csv")
        rows = []
        for mod in ("persistence", "train_mean", "ridge", "elastic_net", "residual_decomposition"):
            a = lm[(lm["model"] == mod) & (lm["target"] == "structural")].iloc[0]
            b = lm[(lm["model"] == mod) & (lm["target"] == "acoustic")].iloc[0]
            rows.append([NAMES.get(mod, tex_escape(mod)), f(a["rmse"]), f(a["skill_vs_persistence"], 2), f(b["rmse"]), f(b["skill_vs_persistence"], 2)])
        (out / "table_campaign_loco.tex").write_text(table(
            "Campaign-held-out evaluation over " + str(int(lm["n"].iloc[0])) + " test pairs in " + str(int(lm["sections"].iloc[0])) + " sections.",
            "tab:loco", ["Model", "Stiffness RMSE", "Skill", "OBSI RMSE (dBA)", "Skill"], rows, "lcccc"), encoding="utf-8")

    isd = pd.read_csv(res / "information_set.csv")
    ip = pd.read_csv(res / "information_set_paired.csv")
    rows = []
    for info, nm in (("conditional_retrospective", "Conditional retrospective"), ("ex_ante_t0_only", "Ex-ante, $t_0$ only")):
        for t in ("structural", "acoustic"):
            q = isd[(isd["information_set"] == info) & (isd["target"] == t)].set_index("model")["rmse"]
            c = ip[(ip["information_set"] == info) & (ip["target"] == t) & (ip["model_b"] == "ridge")].iloc[0]
            rows.append([nm if t == "structural" else "", "S" if t == "structural" else "A", f(q["persistence"]), f(q["ridge"]), f(q["residual_decomposition"]),
                         f(c["delta_pair_weighted"], 3) + " " + _ci(c["pw_ci_lo"], c["pw_ci_hi"], 3)])
    (out / "table_information_set.tex").write_text(table(
        "Conditional retrospective and ex-ante covariates in Experiment 1 (S stiffness, A OBSI level).",
        "tab:infoset", ["Information set", "Target", "Persist.", "Ridge", "Decomp.", r"$\Delta$ D$-$R [95\% CI]"], rows, "llcccc"), encoding="utf-8")


def main(root: Path = REPO) -> int:
    root = Path(root)
    require_go(root)
    st = json.loads((root / "reports" / "stage0b_status.json").read_text(encoding="utf-8"))
    res = root / "results"
    out = root / "manuscript" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    gen = root / "manuscript" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    g, logs = st["gates"], st["logs"]
    cv = pd.read_csv(res / "cv_metrics.csv")
    abl = pd.read_csv(res / "ablation_metrics.csv")
    gen_m = pd.read_csv(res / "generalization_metrics.csv")
    ext_m = pd.read_csv(res / "external_metrics.csv") if (res / "external_metrics.csv").stat().st_size > 5 else pd.DataFrame()
    cal = json.loads((res / "calibration_diagnostics.json").read_text(encoding="utf-8"))
    man = json.loads((res / "run_manifest.json").read_text(encoding="utf-8"))
    cov = st["coverage"]

    # ---- Table 1: data funnel
    o, fw, v, c, mt = logs["obsi"], logs["fwd"], logs["van"], logs["cm"], logs["maintenance"]
    rows1 = [
        ["FIELD\\_\\allowbreak{}NOISE\\_\\allowbreak{}OBSI\\_\\allowbreak{}DATA\\_\\allowbreak{}MV", f"{o['rows_in']:,} band rows", f"{o['visits_full_band_set']:,} visits, SRTT, 14 bands, no composite or grinding rows"],
        ["FIELD\\_\\allowbreak{}STIFFNESS\\_\\allowbreak{}FWD\\_\\allowbreak{}MV", f"{fw['rows_in']:,} session rows", f"{fw['visits']:,} visits, surface layer at the OBSI wheelpath, 40 kN normalized"],
        ["FIELD\\_\\allowbreak{}TEXTURE\\_\\allowbreak{}VAN\\_\\allowbreak{}MV", f"{v['rows_in']:,} runs", f"{v['visits']:,} section visits, macrotexture depth (mm)"],
        ["FIELD\\_\\allowbreak{}TEXTURE\\_\\allowbreak{}CIRCULAR\\_\\allowbreak{}METR\\_\\allowbreak{}MV", f"{c['rows_in']:,} readings", f"{c['visits']:,} section visits, circular-meter MPD (mm)"],
        ["SECTION\\_\\allowbreak{}TIMELINE\\_\\allowbreak{}MV", f"{mt['events_total']:,} events", f"{mt['events_breaking']:,} events that break a pair"],
    ]
    (out / "table1_sources.tex").write_text(table(
        "MnROAD tables used, raw record counts, and the visit counts that remain after the admissibility filters.",
        "tab:sources", ["Table", "Raw records", "After filters"], rows1, ">{\\raggedright\\arraybackslash}p{0.30\\linewidth}>{\\raggedright\\arraybackslash}p{0.16\\linewidth}>{\\raggedright\\arraybackslash}p{0.44\\linewidth}"), encoding="utf-8")

    # ---- Table 2: gates
    g1, g2, g3, g4 = g["G1_coverage"], g["G2_matched_triples"], g["G3_sections"], g["G4_clean_pairs"]
    g4h = json.loads((root / "reports" / "gate_g4_history.json").read_text(encoding="utf-8"))
    rows2 = [
        ["G1 coverage", f"{g1['states']} state, {len(g1['loops_meeting_min'])} loops, {len(g1['families_meeting_min'])} families, "
         f"each with $\\geq$ {g1['min_sections_per_group']} sections", r"$\geq$ 1 state, 2 loops, 2 families", "pass" if g1["pass"] else "fail"],
        ["G2 matched triples", str(g2["value"]), f"$\\geq$ {g2['threshold']}", "pass" if g2["pass"] else "fail"],
        ["G3 independent sections", str(g3["value"]), f"$\\geq$ {g3['threshold']}", "pass" if g3["pass"] else "fail"],
        ["G4 clean 1-year pairs, original", str(g4["value_1yr"]), f"$\\geq$ {g4h['original_thresholds']['one_year']}", "fail" if g4["value_1yr"] < g4h["original_thresholds"]["one_year"] else "pass"],
        ["G4 clean 2-year pairs, original", str(g4["value_2yr"]), f"$\\geq$ {g4h['original_thresholds']['two_year']}", "fail" if g4["value_2yr"] < g4h["original_thresholds"]["two_year"] else "pass"],
        ["G4 clean 1-year pairs, revised post hoc", str(g4["value_1yr"]), f"$\\geq$ {g4['threshold_1yr']}", "pass" if g4["value_1yr"] >= g4["threshold_1yr"] else "fail"],
        ["G4 clean 2-year pairs, revised post hoc", str(g4["value_2yr"]), f"$\\geq$ {g4['threshold_2yr']}", "pass" if g4["value_2yr"] >= g4["threshold_2yr"] else "fail"],
    ]
    pl = cov["per_loop"]
    pf = cov["per_family"]
    rows2 += [["Sections per loop", f"Mainline {pl.get('Mainline', 0)}, Low Volume Road {pl.get('LowVolumeRoad', 0)}", "", ""],
              ["Sections per family", f"Flexible {pf.get('Flexible', 0)}, Rigid {pf.get('Rigid', 0)}", "", ""]]
    (out / "table3_gates.tex").write_text(table(
        "Stage 0B sufficiency gates for the MnROAD cohort. The original G4 rows are a reconstructed evaluation, and the revised G4 thresholds are post hoc.",
        "tab:gates", ["Gate", "Observed", "Threshold", "Status"], rows2, ">{\\raggedright\\arraybackslash}p{0.20\\linewidth}>{\\raggedright\\arraybackslash}p{0.34\\linewidth}>{\\raggedright\\arraybackslash}p{0.26\\linewidth}l"), encoding="utf-8")

    # ---- Table 4: calibration
    fits = cal["fits"]
    rows3 = []
    for mode, nm in (("within_cell", "Within section"), ("pooled", "Pooled")):
        ft = fits[mode]
        sel = " (selected)" if cal["selected"] == mode else ""
        rows3.append([nm + sel, f(ft["slope_temp"], 3), interval(*ft["ci_temp"], 3), "not estimable"])
    (out / "table4_calibration.tex").write_text(table(
        "Temperature calibration of the overall OBSI level (95 percent cluster bootstrap over sections).",
        "tab:calibration", ["Estimator", "Temperature slope (dBA per $^\\circ$C)", "95\\% interval", "Speed slope"], rows3, "lccc"), encoding="utf-8")

    # ---- Tables 5 and 6: nested CV and ablation
    order = ["persistence", "train_mean", "ridge", "elastic_net", "random_forest", "lightgbm", "residual_decomposition"]
    t4 = metric_table(cv, order, "Nested section-grouped cross-validation. RMSE in ln units (S, stiffness loss) and dBA (A, OBSI level), with 95 percent section-bootstrap intervals in brackets.", "tab:cv")
    arows = []
    for mod in ["residual_decomposition", "residual_no_coupling", "residual_basin_coupling", "residual_db_averaged_bands", "ridge_structural_only", "ridge_spectral_only", "ridge_date_proxy_only"]:
        sub = abl[abl["model"] == mod] if mod != "residual_decomposition" else cv[cv["model"] == mod]
        row = [NAMES[mod]]
        for t in ("structural", "acoustic"):
            r = sub[sub["target"] == t]
            row += [f(r["rmse"].iloc[0]) if len(r) else "n/a", f(r["skill_vs_persistence"].iloc[0], 2) if len(r) else "n/a"]
        arows.append(row)
    t4b = table("Ablation of the coupling under the same folds.",
                "tab:ablation", ["Variant", "RMSE (S)", "Skill (S)", "RMSE (A)", "Skill (A)"], arows, "lcccc")
    (out / "table5_cv.tex").write_text(t4, encoding="utf-8")
    (out / "table6_ablation.tex").write_text(t4b, encoding="utf-8")

    # ---- Table 9: generalization and external
    rows6 = []
    allg = pd.concat([gen_m.assign(group=gen_m["split"]), ext_m.assign(group="External US-169")], ignore_index=True) if len(ext_m) else gen_m.assign(group=gen_m["split"])
    for grp in allg["group"].unique():
        sub = allg[allg["group"] == grp]
        n_pairs, n_sec = int(sub["n"].iloc[0]), int(sub["sections"].iloc[0])
        for mod in ("persistence", "ridge", "residual_decomposition"):
            r = sub[sub["model"] == mod]
            if r.empty:
                continue
            s, a = r[r["target"] == "structural"].iloc[0], r[r["target"] == "acoustic"].iloc[0]
            rows6.append([tex_escape(grp.replace("_to_", " to ")) if mod == "persistence" else "", f"{n_pairs} / {n_sec}" if mod == "persistence" else "",
                          NAMES[mod], f(s["rmse"]), f(s["skill_vs_persistence"], 2) if mod != "persistence" else "0",
                          f(a["rmse"]), f(a["skill_vs_persistence"], 2) if mod != "persistence" else "0"])
    (out / "table9_generalization.tex").write_text(table(
        "Cross-class generalization and external holdout (descriptive). Pairs / sections are the test sizes.",
        "tab:generalization", ["Split", "Pairs / sections", "Model", "RMSE (S)", "Skill (S)", "RMSE (A)", "Skill (A)"], rows6, _L(0.2) + "lccccc"), encoding="utf-8")


    # ---- Table 2: cohort summary by loop and family (one row per matched triple, OBSI-visit covariates)
    proc = root / "data" / "processed"
    trip = pd.read_csv(proc / "matched_triples.csv", dtype={"cell": str}, parse_dates=["date_obsi"])
    vis = pd.read_csv(proc / "visit_features.csv", dtype={"cell": str}, parse_dates=["date_obsi"])
    tv = trip[["cell", "date_obsi", "loop", "family"]].merge(vis, on=["cell", "date_obsi"], how="left")
    tv["esal_m"] = tv["esal"] / 1e6
    groups = [("Flexible", tv["family"] == "Flexible"), ("Rigid", tv["family"] == "Rigid"),
              ("Mainline", tv["loop"] == "Mainline"), ("Low Volume Road", tv["loop"] == "LowVolumeRoad"), ("All", tv["cell"].notna())]
    def mq(x, d):
        x = x.dropna()
        return "n/a" if x.empty else f"{x.median():.{d}f} [{x.quantile(.25):.{d}f}, {x.quantile(.75):.{d}f}]"
    rows_c = [["Matched triples"] + [str(int(m.sum())) for _, m in groups],
              ["Sections"] + [str(tv[m]["cell"].nunique()) for _, m in groups]]
    for lab, col, d in (("$D_0$ ($\\mu$m)", "D0_um", 0), ("SCI ($\\mu$m)", "SCI_um", 0), ("BDI ($\\mu$m)", "BDI_um", 0),
                        ("BCI ($\\mu$m)", "BCI_um", 0), ("AREA (mm)", "AREA_mm", 0), ("Overall OBSI (dBA)", "L_overall_raw", 1),
                        ("OBSI below 630 Hz (dBA)", "L_low_raw", 1), ("OBSI 630 to 2000 Hz (dBA)", "L_mid_raw", 1),
                        ("OBSI 2000 Hz and above (dBA)", "L_high_raw", 1), ("Van macrotexture depth (mm)", "macrotexture_mm", 2),
                        ("Section age (years)", "age_yr", 1), ("Cumulative ESAL ($10^6$)", "esal_m", 2)):
        rows_c.append([lab] + [mq(tv[m][col], d) for _, m in groups])
    # secondary triples (FWD, OBSI, circular-meter MPD): a separate matching, so it gets its own count row
    cmt = pd.read_csv(proc / "matched_triples_circular_meter.csv", dtype={"cell": str})
    cmv = pd.read_csv(proc / "texture_cm_visits.csv", dtype={"cell": str})[["rec_id", "mpd_mm"]]
    cmt = cmt.merge(cmv, left_on="mpd_rec", right_on="rec_id", how="left")
    cm_groups = [cmt["family"] == "Flexible", cmt["family"] == "Rigid", cmt["loop"] == "Mainline",
                 cmt["loop"] == "LowVolumeRoad", cmt["cell"].notna()]
    rows_c.append(["Triples with circular-meter MPD"] + [str(int(m.sum())) for m in cm_groups])
    rows_c.append(["Circular-meter MPD (mm)"] + [mq(cmt[m]["mpd_mm"], 2) for m in cm_groups])
    (out / "table2_cohort.tex").write_text(table(
        "Summary of the matched MnROAD cohort by loop and pavement family. Medians with quartiles in brackets. All rows except the last two are over matched triples at the OBSI visit. The last two rows are over the separate secondary triples that use the circular meter.",
        "tab:cohort", ["Quantity"] + [g for g, _ in groups], rows_c, _L(0.24) + _C(0.12) * 5), encoding="utf-8")

    # ---- Table 8: symmetric acoustic increment (Experiment 1 only)
    dl = pd.read_csv(res / "delta_obsi_metrics.csv")
    rows8 = []
    for mod in order:
        r = dl[(dl["split"] == "nested_cv") & (dl["model"] == mod)].iloc[0]
        rows8.append([NAMES.get(mod, tex_escape(mod)), f(r["rmse"]) + " " + interval(r["rmse_lo"], r["rmse_hi"], 3), f(r["r2"], 2),
                      f(r["skill_vs_persistence"], 2) if mod != "persistence" else "0"])
    (out / "table8_delta_obsi.tex").write_text(table(
        "Predicting the acoustic increment $\\Delta$OBSI (dBA) under the Experiment 1 folds. Intervals are 95 percent section-bootstrap intervals on RMSE.",
        "tab:delta", ["Model", "RMSE", "$R^2$", "Skill"], rows8, "lccc"), encoding="utf-8")

    write_audit_tables(root, out)

    # ---- numbers for the text
    best = lambda m, t: m[(m["target"] == t) & (m["model"] != "persistence")].sort_values("rmse").iloc[0]
    nums = {"nTriples": g2["value"], "nSections": g3["value"], "nPairsOne": g4["value_1yr"], "nPairsTwo": g4["value_2yr"],
            "nMainline": pl.get("Mainline", 0), "nLVR": pl.get("LowVolumeRoad", 0), "nFlexible": pf.get("Flexible", 0), "nRigid": pf.get("Rigid", 0),
            "nModelPairs": man["model_table"]["pairs_with_all_required_values"], "nExternalTriples": st["external_us169"]["triples"]}
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in nums.items()]
    (gen / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("tables written to", out)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except StageGateError as exc:
        print(f"STATUS: AWAITING_REAL_DATA\n{exc}")
        sys.exit(2)
