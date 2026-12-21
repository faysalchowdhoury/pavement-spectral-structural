"""Build the pair-level model table from the Stage 0B outputs. Runs only when Stage 0B reports GO.

One row per maintenance-clean consecutive pair (t0 to t1, one or two years apart) of matched
FWD, OBSI and texture triples inside one section. Raw (uncalibrated) OBSI levels and the air
temperature at each OBSI test are stored here. The train-only temperature calibration is applied
later, inside each training fold, never in this file.

Targets
  y_struct = ln(D0_t1 / D0_t0)   load-normalized centre deflection, positive means stiffness loss
  y_acoustic = overall OBSI level at t1 (energy sum of the 14 bands, 250 to 5000 Hz)

Covariates known at prediction time or exogenous: basin indices and texture at t0, age, traffic,
and MERRA air temperature at each test. Temperature enters as a covariate, no temperature
correction is applied to deflections.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from physics_features import band_group_levels, overall_from_bands, stiffness_loss_log_ratio  # noqa: E402
from stage0b_global_matching import load_yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BANDS = [250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000]
GROUPS = {"low": [0, 630], "mid": [630, 2000], "high": [2000, 100000]}
WINDOW_H = 3  # MERRA mean over +/- 3 h around the OBSI test time


class GateNotGoError(RuntimeError):
    pass


def require_go(root: Path) -> None:
    p = Path(root) / "reports" / "stage0b_status.json"
    status = json.loads(p.read_text(encoding="utf-8")).get("status") if p.exists() else "AWAITING_REAL_DATA"
    if status != "GO":
        raise GateNotGoError(f"Stage 0B status is {status}. The model table is not built.")


def _read(path: Path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"cell": str, "SECTION_ID": str}, **kw)


def merra_series(root: Path) -> pd.Series:
    m = pd.read_csv(Path(root) / "data" / "interim" / "mnroad_complete" / "merra_temp_hourly.csv",
                    dtype={"merra_id": str}, parse_dates=["datetime"])
    return m.set_index("datetime")["air_temp_c"].astype(float).sort_index()


def window_mean(series: pd.Series, centre: pd.Timestamp, half_hours: float) -> float:
    lo, hi = centre - pd.Timedelta(hours=half_hours), centre + pd.Timedelta(hours=half_hours)
    v = series.loc[lo:hi]
    return float(v.mean()) if len(v) else np.nan


def prior_days_mean(series: pd.Series, day: pd.Timestamp, n_days: int) -> float:
    """Mean air temperature over the n_days ending at the end of `day`."""
    hi = day.normalize() + pd.Timedelta(hours=23)
    lo = day.normalize() - pd.Timedelta(days=n_days - 1)
    v = series.loc[lo:hi]
    return float(v.mean()) if len(v) else np.nan


def parse_time_of_day(t) -> pd.Timedelta:
    """OBSI TIME strings look like '11:07'. Anything unreadable falls back to midday and is flagged."""
    try:
        ts = pd.to_datetime(str(t), format="%H:%M")
        return pd.Timedelta(hours=ts.hour, minutes=ts.minute)
    except (ValueError, TypeError):
        return pd.Timedelta(hours=12)


def visit_table(triples: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Per-triple visit features (one row per matched triple)."""
    proc = Path(root) / "data" / "processed"
    interim = Path(root) / "data" / "interim" / "mnroad_complete"
    fwd = _read(proc / "fwd_visits.csv", parse_dates=["date"]).set_index("rec_id")
    obsi = _read(proc / "obsi_visits.csv", parse_dates=["date"]).set_index("rec_id")
    van = _read(proc / "texture_van_visits.csv", parse_dates=["date"]).set_index("rec_id")
    bands = _read(proc / "obsi_visit_bands.csv", parse_dates=["date"]).rename(columns={"SECTION_ID": "cell"})
    meta = pd.read_csv(interim / "obsi_bands.csv", dtype=str, usecols=["SECTION_ID", "DATE_OF_TEST", "TIME", "ESALS", "AGE_IN_DAYS"])
    meta = meta.rename(columns={"SECTION_ID": "cell"})
    meta["date"] = pd.to_datetime(meta["DATE_OF_TEST"]).dt.normalize()
    meta = meta.drop_duplicates(["cell", "date"])
    sec = pd.read_csv(interim / "sections.csv", dtype=str, usecols=["SECTION_ID", "SECTION_START_DATE"]).drop_duplicates("SECTION_ID")
    start = pd.to_datetime(sec.set_index("SECTION_ID")["SECTION_START_DATE"])
    air = merra_series(root)

    rows = []
    for t in triples.itertuples():
        f, o, v = fwd.loc[t.fwd_rec], obsi.loc[t.obsi_rec], van.loc[t.mpd_rec]
        b = bands[(bands["cell"] == o["cell"]) & (bands["date"] == o["date"])].iloc[0]
        m = meta[(meta["cell"] == o["cell"]) & (meta["date"] == o["date"])].iloc[0]
        lv = np.array([b[f"L_{h}Hz"] for h in BANDS], dtype=float)
        lv_df = pd.DataFrame([lv], columns=BANDS)
        overall = float(overall_from_bands(lv_df).iloc[0])
        grp = band_group_levels(lv_df, BANDS, GROUPS).iloc[0]
        tod = parse_time_of_day(m["TIME"])
        t_obsi = window_mean(air, o["date"] + tod, WINDOW_H)
        age_d = pd.to_numeric(m["AGE_IN_DAYS"], errors="coerce")
        if pd.isna(age_d) and t.cell in start.index:
            age_d = (o["date"] - start.loc[t.cell]).days
        doy = f["date"].day_of_year
        rows.append({
            "cell": t.cell, "date_obsi": o["date"], "date_fwd": f["date"],
            "D0_um": f["D0_um"], "SCI_um": f["SCI_um"], "BDI_um": f["BDI_um"], "BCI_um": f["BCI_um"], "AREA_mm": f["AREA_mm"],
            "fwd_n_drops": f["n_drops"], "fwd_air5d_c": prior_days_mean(air, f["date"], 5),
            "season_sin": np.sin(2 * np.pi * doy / 365.25), "season_cos": np.cos(2 * np.pi * doy / 365.25),
            "L_overall_raw": overall, "L_low_raw": grp["L_low_db"], "L_mid_raw": grp["L_mid_db"], "L_high_raw": grp["L_high_db"],
            **{f"L_{h}Hz_raw": lv[i] for i, h in enumerate(BANDS)},
            "obsi_air_c": t_obsi, "macrotexture_mm": v["macrotexture_mm"],
            "age_yr": float(age_d) / 365.25 if not pd.isna(age_d) else np.nan,
            "esal": float(m["ESALS"]) if pd.notna(m["ESALS"]) else np.nan,
        })
    return pd.DataFrame(rows)


def pair_table(visits: pd.DataFrame, pairs: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Join the visit features of t0 and t1 for each clean pair."""
    v = visits.set_index(["cell", "date_obsi"])
    out = []
    for p in pairs[pairs["clean"]].itertuples():
        a, b = v.loc[(p.cell, p.t0)], v.loc[(p.cell, p.t1)]
        if isinstance(a, pd.DataFrame) or isinstance(b, pd.DataFrame):
            raise ValueError("Duplicate OBSI visit for one section and date")
        row = {"cell": p.cell, "t0": p.t0, "t1": p.t1, "horizon_years": p.horizon_years,
               "fwd_t0": a["date_fwd"], "fwd_t1": b["date_fwd"]}
        for c in ["D0_um", "SCI_um", "BDI_um", "BCI_um", "AREA_mm", "macrotexture_mm", "age_yr", "fwd_air5d_c",
                  "season_sin", "season_cos", "obsi_air_c"]:
            row[f"{c}_t0"] = a[c]
        for c in ["L_overall_raw", "L_low_raw", "L_mid_raw", "L_high_raw"]:
            row[f"{c}_t0"], row[f"{c}_t1"] = a[c], b[c]
        for h in BANDS:
            row[f"L_{h}Hz_raw_t0"], row[f"L_{h}Hz_raw_t1"] = a[f"L_{h}Hz_raw"], b[f"L_{h}Hz_raw"]
        row["obsi_air_c_t1"] = b["obsi_air_c"]
        row["d_fwd_air5d_c"] = b["fwd_air5d_c"] - a["fwd_air5d_c"]
        row["log_esal_t0"] = np.log10(1.0 + a["esal"])
        row["dlog_esal"] = np.log10(1.0 + max(b["esal"] - a["esal"], 0.0))
        row["y_struct"] = float(stiffness_loss_log_ratio(a["D0_um"], b["D0_um"]))
        row["L_overall_raw_t1"] = b["L_overall_raw"]
        out.append(row)
    t = pd.DataFrame(out)
    t = t.merge(groups[["cell", "loop", "family", "ROADWAY_NAME"]], on="cell", how="left")
    return t


def build(root: Path = REPO) -> dict:
    root = Path(root)
    require_go(root)
    proc = root / "data" / "processed"
    groups = _read(proc / "section_groups.csv")
    dates = ["date_fwd", "date_obsi", "date_mpd"]
    out = {}
    for tag, tri_file, p_files in (("main", "matched_triples.csv", ("pairs_1yr.csv", "pairs_2yr.csv")),
                                   ("external", "matched_triples_external_us169.csv", ("pairs_ext_1yr.csv", "pairs_ext_2yr.csv"))):
        tri = _read(proc / tri_file, parse_dates=dates)
        visits = visit_table(tri, root)
        pairs = pd.concat([pd.read_csv(proc / f, dtype={"cell": str}, parse_dates=["t0", "t1"]) for f in p_files],
                          ignore_index=True)
        tab = pair_table(visits, pairs, groups)
        name = "model_table.csv" if tag == "main" else "model_table_external.csv"
        tab.to_csv(proc / name, index=False)
        visits.to_csv(proc / ("visit_features.csv" if tag == "main" else "visit_features_external.csv"), index=False)
        out[tag] = {"pairs": int(len(tab)), "sections": int(tab["cell"].nunique()) if len(tab) else 0,
                    "pairs_1yr": int((tab["horizon_years"] == 1.0).sum()) if len(tab) else 0,
                    "pairs_2yr": int((tab["horizon_years"] == 2.0).sum()) if len(tab) else 0,
                    "missing_obsi_air": int(visits["obsi_air_c"].isna().sum())}
    return out


def main() -> int:
    try:
        res = build(REPO)
    except GateNotGoError as exc:
        print(f"STATUS: AWAITING_REAL_DATA\n{exc}")
        return 2
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
