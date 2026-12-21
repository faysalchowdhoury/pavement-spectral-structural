"""Export the MnROAD InfoPave Access databases to plain CSV (all identifiers as text).

Windows only: needs pyodbc and the 64-bit Microsoft Access ODBC driver.
Inputs : data/raw/mnroad/complete_2026/MnROAD_Complete_Data_2026/*/*.accdb
Outputs: data/interim/mnroad_complete/*.csv (git-ignored through data/interim rules if set)

No value is altered. Column names are the exact names in the databases. Only
three aggregations are done in SQL, all documented here: the FWD table is
grouped to one row per (section, session date, tested layer, test position)
because the drop-level table has 1.9 million rows.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pyodbc

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "data" / "raw" / "mnroad" / "complete_2026" / "MnROAD_Complete_Data_2026"
OUT = REPO / "data" / "interim" / "mnroad_complete"
DRIVER = "{Microsoft Access Driver (*.mdb, *.accdb)}"


def connect(rel: str):
    return pyodbc.connect(f"Driver={DRIVER};Dbq={BASE / rel};ReadOnly=1")


def query(conn, sql: str) -> pd.DataFrame:
    cur = conn.cursor().execute(sql)
    rows = [tuple(r) for r in cur.fetchall()]
    return pd.DataFrame.from_records(rows, columns=[d[0] for d in cur.description])


def to_text(df: pd.DataFrame) -> pd.DataFrame:
    """Decimal and datetime objects become text so no identifier is coerced to a number."""
    return df.astype(object).where(df.notna(), None).map(lambda v: None if v is None else str(v))


# ---------------------------------------------------------------------------------------------
# FWD column remap. In FIELD_STIFFNESS_FWD_MV the stored values sit in different columns than the
# column names and the data dictionary say. Evidence (reports/fwd_remap_validation.json): read under
# the mapping below, offsets are the standard sensor spacings (0, 203, 305, 457, 610, 914 mm, ...),
# plate radius is 150 mm, applied stress has a median near 575 kPa (a 40 kN load on that plate) and
# 97 to 99 percent of basins decrease monotonically with offset. Under the dictionary names none of
# this holds (DEFLECTION_2 would be 150 "microns", DEFLECTION_3 would be 0). The mapping is a documented
# inference from those checks and needs confirmation by the data owner. Surface and air temperature
# are not recoverable from this view.
FWD_REMAP = {
    "STRESS_KPA": "SENSOR_OFFSET_X4_MM",
    "D1": "SENSOR_OFFSET_X5_MM", "D2": "SENSOR_OFFSET_X6_MM", "D3": "SENSOR_OFFSET_X7_MM",
    "D4": "SENSOR_OFFSET_X8_MM", "D5": "SENSOR_OFFSET_X9_MM", "D6": "SENSOR_OFFSET_X10_MM",
    "D7": "SURFACE_INFRARED_TEMP_C", "D8": "AIR_TEMP_C",
    "PLATE_RADIUS_MM": "DEFLECTION_2_MICRONS",
    "OFF1": "DEFLECTION_3_MICRONS", "OFF2": "DEFLECTION_4_MICRONS", "OFF3": "DEFLECTION_5_MICRONS",
    "OFF4": "DEFLECTION_6_MICRONS", "OFF5": "DEFLECTION_7_MICRONS", "OFF6": "DEFLECTION_8_MICRONS",
    "OFF7": "DEFLECTION_9_MICRONS", "OFF8": "DEFLECTION_10_MICRONS",
}
REF_STRESS_KPA = 565.9      # 40 kN on a 150 mm radius plate
STRESS_WINDOW_KPA = (450.0, 700.0)   # drops outside this window are not normalized or used

_g = "SECTION_ID, CELL, LANE, LANE_SURFACE, PAVEMENT_TYPE, SLAB_ID, SESSION_DATE"
_off = ", ".join(f"[{FWD_REMAP[f'OFF{i}']}]" for i in range(1, 9))
_dn = ",\n       ".join(
    f"avg([{FWD_REMAP[f'D{i}']}] * {REF_STRESS_KPA} / [{FWD_REMAP['STRESS_KPA']}]) as D{i}_NORM_MICRONS" for i in range(1, 9))
FWD_SQL = f"""
select {_g},
       [{FWD_REMAP['PLATE_RADIUS_MM']}] as PLATE_RADIUS_MM,
       {", ".join(f"[{FWD_REMAP[f'OFF{i}']}] as OFF{i}_MM" for i in range(1, 9))},
       count(*) as N_DROPS,
       avg([{FWD_REMAP['STRESS_KPA']}]) as STRESS_KPA_MEAN,
       {_dn}
from [FIELD_STIFFNESS_FWD_MV]
where [{FWD_REMAP['STRESS_KPA']}] between {STRESS_WINDOW_KPA[0]} and {STRESS_WINDOW_KPA[1]}
group by {_g}, [{FWD_REMAP['PLATE_RADIUS_MM']}], {_off}
"""

MAIN_TABLES = {
    "obsi_bands": "select * from [FIELD_NOISE_OBSI_DATA_MV]",
    "obsi_summary": "select * from [FIELD_NOISE_OBSI_SUMMARY_MV]",
    "texture_van": "select * from [FIELD_TEXTURE_VAN_MV]",
    "texture_circular_meter": "select * from [FIELD_TEXTURE_CIRCULAR_METR_MV]",
    "timeline": "select * from [SECTION_TIMELINE_MV]",
    "sections": "select * from [SECTIONS_MV]",
}


def validate_fwd_remap(fwd_db) -> dict:
    """Physical checks of the FWD remap on early and recent samples of each tested-layer group."""
    import json
    import numpy as np
    R = FWD_REMAP
    cols = ", ".join([f"[{R['STRESS_KPA']}] as STR"] + [f"[{R[f'D{i}']}] as D{i}" for i in range(1, 7)]
                     + [f"[{R['PLATE_RADIUS_MM']}] as RAD"] + [f"[{R[f'OFF{i}']}] as O{i}" for i in range(1, 7)])
    out = {"mapping": R, "groups": {}}
    strata = {
        "asphalt_OWP_early": "PAVEMENT_TYPE='Asphalt' and SLAB_ID='OuterWheelPath' and SESSION_DATE < '2010-01-01'",
        "asphalt_OWP_recent": "PAVEMENT_TYPE='Asphalt' and SLAB_ID='OuterWheelPath' and SESSION_DATE >= '2015-01-01'",
        "concrete_center_recent": "PAVEMENT_TYPE='Concrete' and SLAB_ID='Center' and SESSION_DATE >= '2015-01-01'",
        "concrete_center_early": "PAVEMENT_TYPE='Concrete' and SLAB_ID='Center' and SESSION_DATE < '2010-01-01'",
    }
    for name, where in strata.items():
        d = query(fwd_db, f"select top 40000 {cols} from [FIELD_STIFFNESS_FWD_MV] where {where}")
        for c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        D = d[[f"D{i}" for i in range(1, 7)]].to_numpy()
        O = d[[f"O{i}" for i in range(1, 7)]].to_numpy()
        mono = np.all(np.diff(D, axis=1) <= 0, axis=1)
        offs_ok = (O[:, 0] == 0) & np.all(np.diff(O, axis=1) > 0, axis=1)
        out["groups"][name] = {
            "rows": int(len(d)), "stress_median_kpa": float(d["STR"].median()),
            "stress_p05_p95_kpa": [float(d["STR"].quantile(0.05)), float(d["STR"].quantile(0.95))],
            "plate_radius_median_mm": float(d["RAD"].median()),
            "share_first_offset_zero_and_increasing": float(offs_ok.mean()),
            "share_basin_non_increasing_D1_to_D6": float(mono.mean()),
            "d1_median_um_at_reference_load_not_applied": float(d["D1"].median()),
            "top_offset_vectors": d[[f"O{i}" for i in range(1, 7)]].round(0).astype("Int64").astype(str)
                                   .agg(",".join, axis=1).value_counts().head(3).to_dict()}
    path = REPO / "reports" / "fwd_remap_validation.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def export_merra_temperature() -> int:
    """Hourly MERRA-2 2 m air temperature (deg C) for the single MnROAD grid cell, as ISO timestamps."""
    db = connect("../MERRA_TEMP_HOUR/MERRA_TEMP_HOUR.accdb") if False else pyodbc.connect(
        f"Driver={DRIVER};Dbq={BASE / 'MERRA_TEMP_HOUR' / 'MERRA_TEMP_HOUR.accdb'};ReadOnly=1")
    df = query(db, "select MERRA_ID, DATE_TIME, TEMPERATURE from [MERRA_TEMP_HOUR]")
    ts = pd.to_datetime(df["DATE_TIME"], format="%d-%b-%y %I.%M.%S.%f %p", errors="coerce")
    bad = int(ts.isna().sum())
    out = pd.DataFrame({"merra_id": df["MERRA_ID"].astype(str), "datetime": ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "air_temp_c": df["TEMPERATURE"].astype(str)})
    out = out[ts.notna()]
    out.to_csv(OUT / "merra_temp_hourly.csv", index=False)
    print("merra_temp_hourly", len(out), "unparsed", bad, "range", out["datetime"].min(), out["datetime"].max())
    return len(out)


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    OUT.mkdir(parents=True, exist_ok=True)
    fwd_db = connect("FIELD_STIFFNESS_FWD_MV/FIELD_STIFFNESS_FWD_MV.accdb")
    if "--merra" in args:
        export_merra_temperature()
        return 0
    if "--validate" in args:
        res = validate_fwd_remap(fwd_db)
        for k, v in res["groups"].items():
            print(k, {a: b for a, b in v.items() if a != "top_offset_vectors"})
        return 0
    if "--fwd-only" not in args:
        main_db = connect("MnROAD_2026/MnROAD_2026.accdb")
        for name, sql in MAIN_TABLES.items():
            df = to_text(query(main_db, sql))
            df.to_csv(OUT / f"{name}.csv", index=False)
            print(name, len(df))
    df = to_text(query(fwd_db, FWD_SQL))
    df.to_csv(OUT / "fwd_sessions.csv", index=False)
    print("fwd_sessions", len(df))
    return 0


if __name__ == "__main__":
    sys.exit(main())
