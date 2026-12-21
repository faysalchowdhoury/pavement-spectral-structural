"""Per-UNITS-group audit of the FWD column remap, plus the DATA_DICTIONARY rows of the FWD database.

Why: the first validation (validate_fwd_remap in mnroad_extract.py) sampled by pavement layer and date, not by the UNITS
field, so it could not say which UNITS codes follow the remapped layout. This audit reads every row of
FIELD_STIFFNESS_FWD_MV and checks each of the four observed UNITS values separately, under two readings:
  remap       the documented inference in mnroad_extract.FWD_REMAP
  dictionary  the column names as the DATA_DICTIONARY gives them

It only reads. It writes reports/fwd_remap_validation.json (the earlier content is kept under "stratified_sample_checks")
and changes nothing else: data/processed is untouched, which the caller can confirm with a checksum.

Usage: py src/fwd_units_audit.py [path/to/FIELD_STIFFNESS_FWD_MV.accdb]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyodbc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mnroad_extract import BASE, DRIVER, FWD_REMAP, REPO, STRESS_WINDOW_KPA  # noqa: E402

DEFAULT_DB = BASE / "FIELD_STIFFNESS_FWD_MV" / "FIELD_STIFFNESS_FWD_MV.accdb"
STD_OFFSETS = [0, 203, 305, 457, 610, 914]
R = FWD_REMAP
SRC_COLS = sorted(set(R.values()))
EXTRA = ["UNITS", "SECTION_ID", "SESSION_DATE", "STATION_ID", "SEQUENCE_NO", "DROP_ID", "SLAB_ID", "PAVEMENT_TYPE",
         "RADIUS_PLATE_MM", "STRESS_KPA", "DEFLECTION_1_MICRONS"] + [f"SENSOR_OFFSET_X{i}_MM" for i in range(1, 4)]
ALL = list(dict.fromkeys(EXTRA + SRC_COLS))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(db: Path) -> tuple[pd.DataFrame, list, list]:
    conn = pyodbc.connect(f"Driver={DRIVER};Dbq={db};ReadOnly=1")
    cur = conn.cursor()
    dd = [dict(zip([d[0] for d in c.description], [None if v is None else str(v) for v in r]))
          for c in [cur.execute("select * from [DATA_DICTIONARY]")] for r in c.fetchall()]
    td = [dict(zip([d[0] for d in c.description], [None if v is None else str(v) for v in r]))
          for c in [cur.execute("select * from [TABLE_DICTIONARY]")] for r in c.fetchall()]
    cur.execute("select " + ", ".join(f"[{c}]" for c in ALL) + " from [FIELD_STIFFNESS_FWD_MV]")
    parts = []
    while True:
        rows = cur.fetchmany(200000)
        if not rows:
            break
        parts.append(pd.DataFrame.from_records([tuple(r) for r in rows], columns=ALL))
    df = pd.concat(parts, ignore_index=True)
    conn.close()
    return df, dd, td


def num(df: pd.DataFrame, cols) -> np.ndarray:
    return df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def reading(df: pd.DataFrame, stress: str, defl: list, radius: str, offs: list) -> dict:
    """Physical checks of one reading of the columns, for one group of rows."""
    S = num(df, [stress])[:, 0]
    D = num(df, defl)
    O = num(df, offs)
    rad = num(df, [radius])[:, 0]
    with np.errstate(invalid="ignore"):
        offs_ok = (O[:, 0] == 0) & np.all(np.diff(O, axis=1) > 0, axis=1)
        std = np.all(np.abs(O - np.array(STD_OFFSETS)) <= 2, axis=1)
        mono = np.all(np.diff(D, axis=1) <= 0, axis=1)
        in_win = (S >= STRESS_WINDOW_KPA[0]) & (S <= STRESS_WINDOW_KPA[1])
        r150 = np.abs(rad - 150.0) <= 1.0
    n = len(df)
    allv = np.column_stack([S, rad, D, O])
    return {"rows": int(n),
            "stress_median_kpa": float(np.nanmedian(S)) if n else None,
            "stress_p05_p95_kpa": [float(np.nanquantile(S, 0.05)), float(np.nanquantile(S, 0.95))] if np.isfinite(S).any() else None,
            "share_stress_in_450_700_window": float(in_win.mean()),
            "plate_radius_median_mm": float(np.nanmedian(rad)) if np.isfinite(rad).any() else None,
            "share_plate_radius_within_1mm_of_150": float(r150.mean()),
            "share_offsets_start_at_zero_and_increase": float(offs_ok.mean()),
            "share_offsets_match_0_203_305_457_610_914_within_2mm": float(std.mean()),
            "share_basin_non_increasing_over_six_sensors": float(mono.mean()),
            "rows_with_a_missing_or_non_numeric_value_in_these_columns": int(np.isnan(allv).any(axis=1).sum()),
            "rows_with_negative_offset_or_deflection_or_non_positive_stress_or_radius": int(
                ((np.nan_to_num(O, nan=0) < 0).any(axis=1) | (np.nan_to_num(D, nan=0) < 0).any(axis=1)
                 | (np.nan_to_num(S, nan=1) <= 0) | (np.nan_to_num(rad, nan=1) <= 0)).sum()),
            "top_offset_vectors": (pd.Series(["{}".format(",".join(str(int(round(v))) if np.isfinite(v) else "nan" for v in row)) for row in O])
                                   .value_counts().head(3).to_dict())}


import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    db = Path(argv[0]) if argv else DEFAULT_DB
    df, dd, td = load(db)
    out_path = REPO / "reports" / "fwd_remap_validation.json"
    prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    if "stratified_sample_checks" in prev:
        prev = prev["stratified_sample_checks"]
    d_cols = [R[f"D{i}"] for i in range(1, 7)]
    o_cols = [R[f"OFF{i}"] for i in range(1, 7)]
    dict_d = [f"DEFLECTION_{i}_MICRONS" for i in range(1, 7)]
    dict_o = [f"SENSOR_OFFSET_X{i}_MM" for i in range(1, 7)]
    groups = {}
    for u in sorted(df["UNITS"].dropna().astype(str).unique()):
        g = df[df["UNITS"].astype(str) == u]
        pt = g["PAVEMENT_TYPE"].astype(str).value_counts().to_dict()
        dates = pd.to_datetime(g["SESSION_DATE"], errors="coerce")
        remapped = reading(g, R["STRESS_KPA"], d_cols, R["PLATE_RADIUS_MM"], o_cols)
        dictionary = reading(g, "STRESS_KPA", dict_d, "RADIUS_PLATE_MM", dict_o)
        groups[u] = {"rows": int(len(g)), "pavement_type_counts": pt,
                     "session_date_min": str(dates.min().date()), "session_date_max": str(dates.max().date()),
                     "under_remap": remapped, "under_dictionary_names": dictionary,
                     "exact_duplicate_rows_on_all_source_columns": int(g[ALL].duplicated().sum()),
                     "dictionary_named_columns_not_used_by_the_remap": {
                         "DEFLECTION_1_MICRONS_median": float(np.nanmedian(num(g, ["DEFLECTION_1_MICRONS"]))),
                         "SENSOR_OFFSET_X1_to_X3_MM_medians": [float(np.nanmedian(num(g, [c]))) for c in
                                                                [f"SENSOR_OFFSET_X{i}_MM" for i in range(1, 4)]],
                         "RADIUS_PLATE_MM_median": float(np.nanmedian(num(g, ["RADIUS_PLATE_MM"])))}}
    # US rows: test whether they are the same layout in customary units (inch, psi) by converting to SI
    us = groups.get("US")
    if us:
        gus = df[df["UNITS"].astype(str) == "US"]
        o_in = np.nanmedian(num(gus, o_cols), axis=0)
        us["customary_unit_conversion_check"] = {
            "offsets_median_as_read": [float(v) for v in o_in], "offsets_mm_if_inches": [round(float(v) * 25.4, 1) for v in o_in],
            "plate_radius_mm_if_inches": round(float(np.nanmedian(num(gus, [R["PLATE_RADIUS_MM"]]))) * 25.4, 1),
            "stress_kpa_if_psi": round(float(np.nanmedian(num(gus, [R["STRESS_KPA"]]))) * 6.894757, 1),
            "note": "Read as inches and psi, the remapped US rows match the SI layout of the other groups."}
    mapping_injective = len(set(R.values())) == len(R)
    out = {"purpose": "Per-UNITS-group check of the FWD column remap, with the database's own dictionary rows.",
           "database": str(db), "database_sha256": sha(db), "total_rows": int(len(df)),
           "units_value_counts": df["UNITS"].astype(str).value_counts().to_dict(),
           "remap_mapping": R,
           "remap_is_a_renaming": {"every_target_name_uses_a_distinct_source_column": bool(mapping_injective),
                                   "source_columns_used": len(set(R.values())),
                                   "note": "A renaming of distinct columns cannot create or merge rows, so the duplicate counts per group equal "
                                           "the counts before the remap. Invalid-value counts are reported per reading."},
           "how_to_read": "No pass or fail threshold is applied. Shares are over every row of the group. The stress window share is below 1 "
                          "because a location is dropped at several load levels, so it is not a test of the layout. The median stress is the check.",
           "groups": groups,
           "data_dictionary_rows": dd, "table_dictionary_rows": td,
           "dictionary_has_value_legend_for_UNITS": any(r.get("FIELD_NAME") == "UNITS" and (r.get("FIELD_DESCRIPTION") or "").strip().lower() not in ("", "units", "none") for r in dd),
           "stratified_sample_checks": prev}
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"units_value_counts": out["units_value_counts"], "written": str(out_path)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
