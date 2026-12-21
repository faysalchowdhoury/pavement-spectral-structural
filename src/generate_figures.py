"""Figure generation. Figure 1 is a schematic. Figures 2 to 6 need a GO status from Stage 0B.

All figures: white background, Okabe-Ito palette, 300 DPI PNG plus vector PDF.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "savefig.facecolor": "#FFFFFF",
    "font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})


class StageGateError(RuntimeError):
    pass


def require_go(root: Path) -> None:
    path = Path(root) / "reports" / "stage0b_status.json"
    status = json.loads(path.read_text(encoding="utf-8")).get("status") if path.exists() else "AWAITING_REAL_DATA"
    if status != "GO":
        raise StageGateError(f"Stage 0B status is {status}. Empirical figures are blocked.")


def save(fig, root: Path, stem: str) -> None:
    out = Path(root) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.png", dpi=300, facecolor="#FFFFFF")
    fig.savefig(out / f"{stem}.pdf", facecolor="#FFFFFF")
    plt.close(fig)


# ------------------------------------------------------------ Figures 2 to 6

def figure2_cohort_coverage(root: Path = REPO) -> None:
    require_go(root)
    t = pd.read_csv(Path(root) / "data" / "processed" / "matched_triples.csv", dtype={"cell": str},
                    parse_dates=["date_obsi"])
    order = (t.groupby("cell").agg(loop=("loop", "first"), family=("family", "first"), first=("date_obsi", "min"))
             .reset_index().sort_values(["loop", "family", "first"]).reset_index(drop=True))
    pos = {c: i for i, c in enumerate(order["cell"])}
    colors = {"Flexible": OI["blue"], "Rigid": OI["vermillion"]}
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for c, g in t.groupby("cell"):
        fam = g["family"].iloc[0]
        ax.plot(g["date_obsi"], [pos[c]] * len(g), "-", lw=0.6, color=colors[fam], alpha=0.6)
        ax.plot(g["date_obsi"], [pos[c]] * len(g), "o", ms=2.4, color=colors[fam])
    edges = order.groupby("loop").size().cumsum().tolist()
    for e in edges[:-1]:
        ax.axhline(e - 0.5, color=OI["black"], lw=0.7, ls="--")
    start = 0
    for loop, e in zip(order["loop"].unique(), edges):
        ax.text(ax.get_xlim()[0], (start + e) / 2, loop.replace("LowVolumeRoad", "Low Volume\nRoad"), rotation=90, va="center",
                ha="right", fontsize=7)
        start = e
    ax.set_yticks([])
    ax.set_xlabel("OBSI test date of each matched FWD, OBSI and texture triple")
    ax.set_ylabel(f"{len(order)} independent sections", labelpad=26)
    ax.plot([], [], "o", color=colors["Flexible"], label="Flexible")
    ax.plot([], [], "o", color=colors["Rigid"], label="Rigid")
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, root, "figure2_cohort_coverage")


def figure3_calibration(root: Path = REPO) -> None:
    require_go(root)
    d = json.loads((Path(root) / "results" / "calibration_diagnostics.json").read_text(encoding="utf-8"))
    folds = pd.read_csv(Path(root) / "results" / "calibration_by_fold.csv")
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for i, (mode, color) in enumerate((("within_cell", OI["blue"]), ("pooled", OI["orange"]))):
        f = d["fits"][mode]
        est, (lo, hi) = f["slope_temp"], f["ci_temp"]
        ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="o", color=color, capsize=3)
    ax.scatter(folds["slope_temp"], np.full(len(folds), 2.0), s=18, color=OI["green"], zorder=3)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["within section\n(all sections)", "pooled\n(all sections)", "selected slope,\neach training fold"], fontsize=7)
    ax.axvline(0, color=OI["black"], lw=0.6)
    ax.set_xlabel("Temperature slope of the overall OBSI level (dBA per \u00b0C)")
    ax.set_ylim(-0.6, 2.6)
    fig.tight_layout()
    save(fig, root, "figure3_calibration")


def figure4_model_skill(root: Path = REPO) -> None:
    require_go(root)
    m = pd.read_csv(Path(root) / "results" / "cv_metrics.csv")
    targets = list(m["target"].unique())
    models = list(m["model"].unique())
    fig, axes = plt.subplots(1, len(targets), figsize=(3.3 * len(targets), 3.0), squeeze=False)
    colors = list(OI.values())[1:]
    for ax, tgt in zip(axes[0], targets):
        s = m[m["target"] == tgt].set_index("model").loc[models]
        x = np.arange(len(models))
        ax.bar(x, s["rmse"], yerr=[s["rmse"] - s["rmse_lo"], s["rmse_hi"] - s["rmse"]],
               color=[colors[i % len(colors)] for i in range(len(models))], capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=35, ha="right", fontsize=6)
        ax.set_ylabel("RMSE of $\\ln(D_0^{t_1}/D_0^{t_0})$" if tgt == "structural" else "RMSE of OBSI level (dBA)")
        ax.set_title("Stiffness-loss target" if tgt == "structural" else "OBSI level target", fontsize=8)
    fig.tight_layout()
    save(fig, root, "figure4_model_skill")


def figure5_pred_vs_obs(root: Path = REPO) -> None:
    require_go(root)
    p = pd.read_csv(Path(root) / "results" / "cv_predictions.csv")
    targets = list(p["target"].unique())
    fig, axes = plt.subplots(1, len(targets), figsize=(3.2 * len(targets), 3.2), squeeze=False)
    for ax, tgt in zip(axes[0], targets):
        s = p[p["target"] == tgt]
        ax.scatter(s["y_true"], s["y_pred"], s=6, color=OI["blue"], alpha=0.6, edgecolors="none")
        lim = [min(s["y_true"].min(), s["y_pred"].min()), max(s["y_true"].max(), s["y_pred"].max())]
        ax.plot(lim, lim, color=OI["black"], lw=0.8)
        unit = "$\\ln(D_0^{t_1}/D_0^{t_0})$" if tgt == "structural" else "OBSI level (dBA)"
        ax.set_xlabel(f"Observed {unit}")
        ax.set_ylabel(f"Predicted {unit}")
    fig.tight_layout()
    save(fig, root, "figure5_pred_vs_obs")


BAND_TICKS = [250, 400, 630, 1000, 2000, 3150, 5000]


def band_ticks(ax) -> None:
    """Log frequency axis with integer tick labels and no minor-tick clutter."""
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator
    ax.set_xscale("log")
    ax.set_xlim(220, 5700)
    ax.xaxis.set_major_locator(FixedLocator(BAND_TICKS))
    ax.xaxis.set_major_formatter(FixedFormatter([str(b) for b in BAND_TICKS]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", labelrotation=40)
    for lab in ax.get_xticklabels():
        lab.set_ha("right")


def figure6_spectral_residuals(root: Path = REPO) -> None:
    require_go(root)
    r = pd.read_csv(Path(root) / "results" / "band_residuals.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1))
    ax = axes[0]
    ax.errorbar(r["band_hz"], r["mean_resid_db"], yerr=[r["mean_resid_db"] - r["lo"], r["hi"] - r["mean_resid_db"]],
                fmt="o-", color=OI["vermillion"], capsize=2, ms=3)
    ax.axhline(0, color=OI["black"], lw=0.6)
    band_ticks(ax)
    ax.set_xlabel("Band centre frequency (Hz)")
    ax.set_ylabel("Mean residual (dBA)")
    ax.set_title("Bias", fontsize=8)
    _panel(ax, "(a)")
    ax = axes[1]
    ax.plot(r["band_hz"], r["rmse_db"], "s-", color=OI["blue"], ms=3)
    band_ticks(ax)
    ax.set_xlabel("Band centre frequency (Hz)")
    ax.set_ylabel("Residual RMSE (dBA)")
    ax.set_title("Spread", fontsize=8)
    _panel(ax, "(b)")
    fig.tight_layout()
    save(fig, root, "figure6_spectral_residuals")


# ------------------------------------------------------- Figures 7 to 10 (real pipeline outputs only)

def _panel(ax, label: str) -> None:
    ax.text(-0.02, 1.06, label, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def _triple_visits(root: Path) -> pd.DataFrame:
    proc = Path(root) / "data" / "processed"
    t = pd.read_csv(proc / "matched_triples.csv", dtype={"cell": str}, parse_dates=["date_obsi"])
    v = pd.read_csv(proc / "visit_features.csv", dtype={"cell": str}, parse_dates=["date_obsi"])
    return t[["cell", "date_obsi", "loop", "family"]].merge(v, on=["cell", "date_obsi"], how="left")


GROUPS = [("Flexible", "family", "blue"), ("Rigid", "family", "vermillion"),
          ("Mainline", "loop", "green"), ("Low Volume Road", "loop", "purple")]


def figure7_cohort_distributions(root: Path = REPO) -> None:
    require_go(root)
    tv = _triple_visits(root)
    mt = pd.read_csv(Path(root) / "data" / "processed" / "model_table.csv", dtype={"cell": str})
    mt["d_obsi"] = mt["L_overall_raw_t1"] - mt["L_overall_raw_t0"]
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.6))
    specs = [("D0_um", "Centre deflection $D_0$ ($\\mu$m)"), ("L_overall_raw", "Overall OBSI level (dBA)"),
             ("macrotexture_mm", "Van macrotexture depth (mm)")]
    ylabels = []
    for g, key, col in GROUPS:
        sub = tv[tv[key] == ("LowVolumeRoad" if g == "Low Volume Road" else g)]
        ylabels.append(f"{g}\n({sub['cell'].nunique()} sections)")
    for k, (ax, (col, lab)) in enumerate(zip(axes.flat[:3], specs)):
        for i, (g, key, c) in enumerate(GROUPS):
            sub = tv[tv[key] == ("LowVolumeRoad" if g == "Low Volume Road" else g)][col].dropna()
            ypos = i + (0.35 if i >= 2 else 0.0)
            ax.boxplot(sub, orientation="horizontal", positions=[ypos], widths=0.5, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor="#FFFFFF", edgecolor=OI[c]), medianprops=dict(color=OI[c], lw=1.4),
                       whiskerprops=dict(color=OI[c]), capprops=dict(color=OI[c]))
            ax.scatter(sub, ypos + rng.uniform(-0.18, 0.18, len(sub)), s=4, color=OI[c], alpha=0.45, edgecolors="none")
        ax.set_yticks([0, 1, 2.35, 3.35])
        ax.set_yticklabels(ylabels if k % 2 == 0 else [""] * 4, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel(lab)
        _panel(ax, "(" + "abc"[k] + ")")
    ax = axes.flat[3]
    for fam, c in (("Flexible", "blue"), ("Rigid", "vermillion")):
        for hz, mk in ((1.0, "o"), (2.0, "s")):
            s_ = mt[(mt["family"] == fam) & (mt["horizon_years"].round() == hz)]
            ax.scatter(s_["y_struct"], s_["d_obsi"], s=14, marker=mk, color=OI[c], alpha=0.75, edgecolors="none",
                       label=f"{fam}, {int(hz)} y")
    ax.axhline(0, color=OI["black"], lw=0.5)
    ax.axvline(0, color=OI["black"], lw=0.5)
    ax.set_xlabel("$\\ln(D_0^{t_1}/D_0^{t_0})$")
    ax.set_ylabel("$\\Delta$OBSI (dBA)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    _panel(ax, "(d)")
    fig.tight_layout()
    save(fig, root, "fig7_cohort_distributions")


def figure8_spectral_profiles(root: Path = REPO) -> None:
    require_go(root)
    tv = _triple_visits(root)
    bands = [250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000]
    cols = [f"L_{b}Hz_raw" for b in bands]
    cut = float(tv["age_yr"].median())
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
    for ax, fam, lab in zip(axes, ("Flexible", "Rigid"), ("(a)", "(b)")):
        for young, c, name in ((True, "sky", f"Age below {cut:.1f} y"), (False, "vermillion", f"Age {cut:.1f} y or more")):
            s_ = tv[(tv["family"] == fam) & ((tv["age_yr"] < cut) == young)][cols].dropna()
            q1, med, q3 = (s_.quantile(q).to_numpy() for q in (0.25, 0.5, 0.75))
            ax.fill_between(bands, q1, q3, color=OI[c], alpha=0.25, lw=0)
            ax.plot(bands, s_.mean().to_numpy(), "-o", color=OI[c], ms=2.5, lw=1.2, label=f"{name} (n = {len(s_)})")
        band_ticks(ax)
        ax.set_xlabel("One-third octave band (Hz)")
        ax.set_title(fam, fontsize=8)
        ax.legend(frameon=False, fontsize=6.5, loc="lower center")
        _panel(ax, lab)
    axes[0].set_ylabel("Sound intensity level (dBA)")
    fig.tight_layout()
    save(fig, root, "fig8_spectral_profiles")


def _texture_pairs(root: Path, window_days: int = 30) -> pd.DataFrame:
    proc = Path(root) / "data" / "processed"
    van = pd.read_csv(proc / "texture_van_visits.csv", dtype={"cell": str}, parse_dates=["date"])
    cm = pd.read_csv(proc / "texture_cm_visits.csv", dtype={"cell": str}, parse_dates=["date"])
    m = van.merge(cm, on="cell", suffixes=("_van", "_cm"))
    m["gap"] = (m["date_van"] - m["date_cm"]).abs().dt.days
    return (m[m["gap"] <= window_days].sort_values("gap").drop_duplicates(["cell", "date_van"])
            .drop_duplicates(["cell", "date_cm"]))


def figure9_texture_agreement(root: Path = REPO) -> None:
    require_go(root)
    m = _texture_pairs(root)
    ref = json.loads((Path(root) / "results" / "texture_comparison.json").read_text(encoding="utf-8"))
    assert len(m) == ref["paired_visits"] and m["cell"].nunique() == ref["sections"], "pairing differs from the audited run"
    x, y = m["mpd_mm"].to_numpy(float), m["macrotexture_mm"].to_numpy(float)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.1))
    ax = axes[0]
    ax.scatter(x, y, s=16, color=OI["blue"], alpha=0.8, edgecolors="none")
    lim = [0, max(x.max(), y.max()) * 1.05]
    ax.plot(lim, lim, color=OI["black"], lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Circular track meter MPD (mm)")
    ax.set_ylabel("Van macrotexture depth (mm)")
    ax.text(0.04, 0.95, f"n = {len(m)} visits, {m['cell'].nunique()} sections\nPearson r = {ref['pearson_r']:.2f}\n"
            f"Spearman $\\rho$ = {ref['spearman_rho']:.2f}", transform=ax.transAxes, va="top", fontsize=7)
    _panel(ax, "(a)")
    ax = axes[1]
    mean, diff = (x + y) / 2, y - x
    bias, sd = diff.mean(), diff.std(ddof=1)
    ax.scatter(mean, diff, s=16, color=OI["vermillion"], alpha=0.8, edgecolors="none")
    ax.axhline(bias, color=OI["black"], lw=0.9)
    for k in (-1.96, 1.96):
        ax.axhline(bias + k * sd, color=OI["black"], lw=0.7, ls="--")
    ax.text(ax.get_xlim()[0] + 0.02, bias + 0.03, f"bias {bias:+.2f} mm", va="bottom", ha="left", fontsize=7)
    ax.set_xlabel("Mean of the two instruments (mm)")
    ax.set_ylabel("Van minus circular meter (mm)")
    _panel(ax, "(b)")
    fig.tight_layout()
    save(fig, root, "fig9_texture_agreement")


MODEL_ORDER = ["train_mean", "ridge", "elastic_net", "random_forest", "lightgbm", "residual_decomposition"]
MODEL_LABEL = {"train_mean": "Train mean", "ridge": "Ridge", "elastic_net": "Elastic net", "random_forest": "Random forest",
               "lightgbm": "LightGBM", "residual_decomposition": "Residual decomp."}


def _rel(df: pd.DataFrame, target: str) -> pd.Series:
    s = df[df["target"] == target].set_index("model")["rmse"]
    return (s / s["persistence"]).reindex(MODEL_ORDER)


def figure10_cv_and_transfer(root: Path = REPO) -> None:
    """RMSE relative to persistence under Experiment 1 and under the transfer splits. Experiment 2 is BLOCKED and has no panel."""
    require_go(root)
    res = Path(root) / "results"
    cv, gn = (pd.read_csv(res / f) for f in ("cv_metrics.csv", "generalization_metrics.csv"))
    x = np.arange(len(MODEL_ORDER))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3))
    ax = axes[0]
    for tgt, mk, lab in (("structural", "o", "stiffness"), ("acoustic", "s", "OBSI level")):
        ax.plot(x, _rel(cv, tgt), mk, color=OI["blue"], ms=4.5, label=f"Nested CV, {lab}")
    ax2 = axes[1]
    for tgt, mk, lab in (("structural", "o", "stiffness"), ("acoustic", "s", "OBSI level")):
        for sp, c, nm in (("Flexible_to_Rigid", "green", "Flexible to Rigid"), ("Rigid_to_Flexible", "purple", "Rigid to Flexible")):
            g = gn[gn["split"] == sp]
            ax2.plot(x + (-0.08 if sp.startswith("Flex") else 0.08), _rel(g, tgt), mk, color=OI[c], ms=4.5,
                     label=f"{nm}, {lab}")
    for a, lab in ((ax, "(a)"), (ax2, "(b)")):
        a.axhline(1.0, color=OI["black"], lw=0.8)
        a.set_yscale("log")
        a.set_xticks(x)
        a.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER], rotation=40, ha="right", fontsize=6.5)
        a.set_ylabel("RMSE relative to persistence (log scale)")
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi * 7)
        a.legend(frameon=False, fontsize=5.8, loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.3)
        _panel(a, lab)
    fig.tight_layout()
    save(fig, root, "fig10_cv_and_transfer_diagnostics")


def main() -> int:
    print("Figure 1 is a TikZ schematic in manuscript/main.tex.")
    for fn in (figure2_cohort_coverage, figure3_calibration, figure4_model_skill,
               figure5_pred_vs_obs, figure6_spectral_residuals, figure7_cohort_distributions,
               figure8_spectral_profiles, figure9_texture_agreement, figure10_cv_and_transfer):
        try:
            fn(REPO)
            print(f"{fn.__name__} written.")
        except StageGateError as exc:
            print(f"Skipped Figures 2 to 6: {exc}")
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
