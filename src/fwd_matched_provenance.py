"""Read-only provenance trace of the FWD endpoints behind the 95 matched pairs, plus an exhaustive offset diagnostic.

What it answers: which FIELD_STIFFNESS_FWD_MV UNITS codes contributed to the FWD visit at each pair endpoint.

How it traces (no inference): the surviving interim exports (fwd_sessions.csv, fwd_visits.csv) keep only visit keys
(SECTION_ID, session date); UNITS, DROP_ID and station identifiers were dropped by the extraction SQL. The raw view still
holds them. For each endpoint the script takes the raw rows with the same SECTION_ID and SESSION_DATE and re-applies the
pipeline's own recorded rules (config/multiloop.yaml and mnroad_extract.FWD_SQL: stress window, surface layer and
wheelpath position, at least 3 drops per group, the four required offsets). It then compares the reproduced drop count and
D0 with the stored visit. Only an exact reproduction is classed TRACED. Plausibility of offsets, stress or dates is never
used to choose rows.

Status values per endpoint:
  TRACED         raw rows exist, the pipeline rules reproduce the stored n_drops and D0 within tolerance
  AMBIGUOUS      raw rows exist but the pipeline rules do not reproduce the stored visit
  NOT_TRACEABLE  no raw row with that SECTION_ID and date passes the pipeline rules
  UNAVAILABLE    the endpoint has no stored FWD visit or the raw database could not be read

Nothing under data/ is written. The Access file is opened with ReadOnly=1. SHA-256 of model_table.csv and of every
.accdb is taken before and after and the script stops if either changes.

Usage: py src/fwd_matched_provenance.py [--raw-cache file.pkl]
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyodbc
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mnroad_extract import BASE, DRIVER, FWD_REMAP, REF_STRESS_KPA, REPO, STRESS_WINDOW_KPA  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "1.0"
FWD_DB = BASE / "FIELD_STIFFNESS_FWD_MV" / "FIELD_STIFFNESS_FWD_MV.accdb"
R = FWD_REMAP
STD_MM = np.array([0, 203, 305, 457, 610, 914], dtype=float)
GUIDE_IN = np.array([0, 8, 12, 18, 24, 36], dtype=float)
KEYS = ["SECTION_ID", "CELL", "LANE", "LANE_SURFACE", "PAVEMENT_TYPE", "SLAB_ID", "SESSION_DATE"]
RAW_COLS = list(dict.fromkeys(["UNITS", "STATION_ID", "SEQUENCE_NO", "DROP_ID"] + KEYS + sorted(set(R.values()))))
OFF = [R[f"OFF{i}"] for i in range(1, 9)]
DEF = [R[f"D{i}"] for i in range(1, 9)]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hash_all(root: Path) -> dict:
    out = {"data/processed/model_table.csv": sha(root / "data" / "processed" / "model_table.csv")}
    for p in sorted(BASE.rglob("*.accdb")):
        out[str(p.relative_to(root)).replace("\\", "/")] = sha(p)
    return out


def load_raw(db: Path, cache: Path | None) -> pd.DataFrame:
    if cache is not None and cache.exists():
        return pd.read_pickle(cache)
    conn = pyodbc.connect(f"Driver={DRIVER};Dbq={db};ReadOnly=1")
    cur = conn.cursor()
    cur.execute("select " + ", ".join(f"[{c}]" for c in RAW_COLS) + " from [FIELD_STIFFNESS_FWD_MV]")
    parts = []
    while True:
        rows = cur.fetchmany(200000)
        if not rows:
            break
        parts.append(pd.DataFrame.from_records([tuple(r) for r in rows], columns=RAW_COLS))
    conn.close()
    return pd.concat(parts, ignore_index=True)


def fnum(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


# --------------------------------------------------------------- task 2: exhaustive offset diagnostic
CATS = ["expected_sensor_offsets", "documented_minus_305mm_or_minus_12in_sensor10", "missing_sensor_spacing",
        "unmatched_or_nonstandard_spacing", "insufficient_information_to_classify"]


def classify_offsets(df: pd.DataFrame) -> pd.Series:
    """One category per row, evaluated in this order (so the categories are mutually exclusive and exhaustive).

    Offsets are the six remapped sensor offsets OFF1..OFF6 (the six that carry deflections under the remap).
      missing_sensor_spacing        any of the six is null
      insufficient_information      all six present and equal to the guide's INCH positions 0,8,12,18,24,36 (+-0.5). The same
                                    numbers are not a millimetre spacing, and reading them as inches would assume the meaning of an
                                    undocumented UNITS code, so the row is not classified
      expected_sensor_offsets       all six within 2 mm of 0,203,305,457,610,914
      documented_minus_305mm...     exactly one of the six differs from that standard and it equals -305 mm (+-2): the guide puts
                                    Sensor 10 at -12 in.
      unmatched_or_nonstandard      everything else
    """
    O = fnum(df, OFF[:6])
    miss = np.isnan(O).any(axis=1)
    with np.errstate(invalid="ignore"):
        inch = np.all(np.abs(O - GUIDE_IN) <= 0.5, axis=1) & ~miss
        dev = np.abs(O - STD_MM) > 2
        std = ~dev.any(axis=1) & ~miss
        m305 = (dev.sum(axis=1) == 1) & (np.abs(np.where(dev, O, 0).sum(axis=1) + 305) <= 2) & ~miss
    cat = np.full(len(df), CATS[3], dtype=object)
    cat[m305] = CATS[1]
    cat[std] = CATS[0]
    cat[inch] = CATS[4]
    cat[miss] = CATS[2]
    return pd.Series(cat, index=df.index)


def offset_diagnostic(df: pd.DataFrame) -> dict:
    cat = classify_offsets(df)
    out = {"purpose": "Descriptive validation diagnostic of the remapped sensor offsets, not a pass rate and not proof of the schema.",
           "offsets_used": "remapped OFF1..OFF6 (the six offsets that carry deflections D1..D6 under FWD_REMAP)",
           "standard_mm": STD_MM.tolist(), "guide_inch_positions": GUIDE_IN.tolist(),
           "rule_order": ["missing_sensor_spacing", "insufficient_information_to_classify", "expected_sensor_offsets",
                          "documented_minus_305mm_or_minus_12in_sensor10", "unmatched_or_nonstandard_spacing"],
           "rules": classify_offsets.__doc__.strip(), "by_units": {}}
    for u in sorted(df["UNITS"].dropna().astype(str).unique()):
        m = df["UNITS"].astype(str) == u
        c = cat[m].value_counts()
        counts = {k: int(c.get(k, 0)) for k in CATS}
        total = int(m.sum())
        assert sum(counts.values()) == total
        O = fnum(df[m], OFF[:6])
        top = (pd.Series([",".join("nan" if np.isnan(v) else str(int(round(v))) for v in r) for r in O])
               .loc[(cat[m] == CATS[3]).to_numpy()].value_counts().head(3).to_dict())
        out["by_units"][u] = {"total_rows": total, "categories": counts,
                              "descriptive_share_of_rows": {k: round(counts[k] / total, 6) for k in CATS},
                              "reconciles_to_total": True, "top_unmatched_vectors": {k: int(v) for k, v in top.items()}}
    nul = int(df["UNITS"].isna().sum())
    out["rows_with_null_UNITS"] = nul
    out["total_rows_all_codes"] = int(len(df))
    return out


# --------------------------------------------------------------- task 1: endpoint trace
def reproduce_visit(rows: pd.DataFrame, f: dict) -> dict:
    """Re-apply FWD_SQL and prep_fwd to the raw rows of one (SECTION_ID, date). Returns the reproduced visit."""
    rows = rows.copy()
    S = fnum(rows, [R["STRESS_KPA"]])[:, 0]
    w = (S >= STRESS_WINDOW_KPA[0]) & (S <= STRESS_WINDOW_KPA[1])
    res = {"raw_rows": int(len(rows)), "rows_in_stress_window": int(w.sum())}
    rows, S = rows[w], S[w]
    if not len(rows):
        return {**res, "groups_total": 0, "groups_contributing": 0, "n_drops": 0, "D0": np.nan, "units": {}, "cols": []}
    Dn = fnum(rows, DEF) * REF_STRESS_KPA / S[:, None]
    for i in range(8):
        rows[f"_D{i + 1}"] = Dn[:, i]
    rows["_S"] = S
    gk = KEYS + [R["PLATE_RADIUS_MM"]] + OFF
    rows["_g"] = rows.groupby(gk, dropna=False).ngroup()
    rows["_GN"] = rows["_g"].map(rows["_g"].value_counts())
    gi = rows.groupby("_g").agg(n=("_g", "size"), ptype=("PAVEMENT_TYPE", "first"), slab=("SLAB_ID", "first"),
                                S=("_S", "mean"), **{f"D{i}": (f"_D{i}", "mean") for i in range(1, 9)})
    offs = rows.groupby("_g")[OFF].first().apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    res["groups_total"] = int(len(gi))
    ok = np.zeros(len(gi), dtype=bool)
    for ptype, pos in f["position"].items():
        ok |= ((gi["ptype"] == ptype) & gi["slab"].isin(pos)).to_numpy()
    ok &= gi["ptype"].isin(f["surface_layers"]).to_numpy() & (gi["n"].to_numpy() >= f["min_drops_per_visit"])
    need = [float(x) for x in f["basin_offsets_mm"]]
    tol = f["offset_tolerance_mm"]
    pick = np.full((len(gi), len(need)), -1)
    vals = np.full((len(gi), len(need)), np.nan)
    D = gi[[f"D{i}" for i in range(1, 9)]].to_numpy(dtype=float)
    for j, o in enumerate(need):
        hit = np.abs(offs - o) <= tol
        one = hit.sum(axis=1) == 1
        idx = hit.argmax(axis=1)
        pick[one, j] = idx[one]
        vals[one, j] = D[np.arange(len(gi))[one], idx[one]]
    have = ~np.isnan(vals).any(axis=1)
    keep = ok & have
    res["groups_contributing"] = int(keep.sum())
    if not keep.any():
        return {**res, "n_drops": 0, "D0": np.nan, "units": {}, "cols": []}
    n = gi["n"].to_numpy()[keep]
    res["n_drops"] = int(n.sum())
    res["D0"] = float((vals[keep, 0] * n).sum() / n.sum())
    kg = gi.index.to_numpy()[keep]
    sel = rows[rows["_g"].isin(kg)]
    res["units"] = {str(k): int(v) for k, v in sel["UNITS"].fillna("NULL").astype(str).value_counts().items()}
    res["cols"] = sorted({DEF[p] for p in pick[keep, 0]})
    res["drop_id_null_rows"] = int(sel["DROP_ID"].isna().sum())
    res["station_ids"] = int(sel["STATION_ID"].nunique())
    return res


def label(units: dict) -> str:
    ks = sorted(units)
    return ks[0] if len(ks) == 1 else "MIXED:" + "+".join(ks)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cache = Path(argv[argv.index("--raw-cache") + 1]) if "--raw-cache" in argv else None
    root = REPO
    before = hash_all(root)
    cfg = yaml.safe_load(open(root / "config" / "multiloop.yaml", encoding="utf-8"))["filters"]["fwd"]
    proc = root / "data" / "processed"
    mt = pd.read_csv(proc / "model_table.csv", dtype={"cell": str})
    tri = pd.read_csv(proc / "matched_triples.csv", dtype={"cell": str}, parse_dates=["date_obsi", "date_fwd"])
    fv = pd.read_csv(proc / "fwd_visits.csv", dtype={"cell": str}).set_index("rec_id")
    vf = pd.read_csv(proc / "visit_features.csv", dtype={"cell": str}, parse_dates=["date_obsi"])
    t_key = tri.set_index(["cell", "date_obsi"])
    card = {"model_table_rows_pairs": int(len(mt)), "matched_triples_rows": int(len(tri)), "fwd_visits_rows": int(len(fv)),
            "visit_features_rows": int(len(vf)),
            "triples_unique_on_cell_and_obsi_date": bool(not t_key.index.duplicated().any()),
            "fwd_visits_has_UNITS_column": bool("UNITS" in fv.columns),
            "interim_exports_retain_session_or_drop_ids": False,
            "identifiers_in_interim_exports": ["cell (SECTION_ID)", "date", "pavement", "n_drops (drops summed per section-date)"]}

    raw = load_raw(FWD_DB, cache)
    card["raw_fwd_rows"] = int(len(raw))
    raw["_k"] = raw["SECTION_ID"].astype(str) + "|" + raw["SESSION_DATE"].astype(str)

    eps = []
    for i, p in enumerate(mt.itertuples()):
        for end, d_obsi, d_fwd in (("t0", p.t0, p.fwd_t0), ("t1", p.t1, p.fwd_t1)):
            d_obsi = pd.Timestamp(d_obsi)
            row = {"pair_row": i, "cell": p.cell, "end": end, "obsi_date": d_obsi, "fwd_date": pd.Timestamp(d_fwd)}
            try:
                rec = int(t_key.loc[(p.cell, d_obsi), "fwd_rec"])
                row["fwd_rec"] = rec
                row["stored_date_ok"] = pd.Timestamp(fv.loc[rec, "date"]) == row["fwd_date"] and fv.loc[rec, "cell"] == p.cell
                row["stored_n"] = int(fv.loc[rec, "n_drops"])
                row["stored_D0"] = float(fv.loc[rec, "D0_um"])
            except KeyError:
                row.update({"fwd_rec": None, "stored_date_ok": False})
            eps.append(row)
    ep = pd.DataFrame(eps)
    card["endpoints"] = int(len(ep))
    card["unique_visits"] = int(ep[["cell", "fwd_date"]].drop_duplicates().shape[0])
    card["t0_endpoints_with_stored_fwd_record"] = int(ep[(ep.end == "t0")]["fwd_rec"].notna().sum())
    card["t1_endpoints_with_stored_fwd_record"] = int(ep[(ep.end == "t1")]["fwd_rec"].notna().sum())

    cache_v: dict = {}
    for (c, d) in ep[["cell", "fwd_date"]].drop_duplicates().itertuples(index=False):
        cache_v[(c, d)] = reproduce_visit(raw[raw["_k"] == f"{c}|{d.date()}"], cfg)

    recs = []
    for r in ep.itertuples():
        v = cache_v[(r.cell, r.fwd_date)]
        if r.fwd_rec is None or pd.isna(r.fwd_rec):
            st, note, lab = "UNAVAILABLE", "no stored FWD visit for this endpoint", "UNAVAILABLE"
        elif v["raw_rows"] == 0 or v["n_drops"] == 0:
            st, lab = "NOT_TRACEABLE", "NOT_TRACEABLE"
            note = f"raw rows with this SECTION_ID and date: {v['raw_rows']}; none pass the pipeline rules"
        elif v["n_drops"] == r.stored_n and abs(v["D0"] - r.stored_D0) <= 1e-6 * max(1.0, abs(r.stored_D0)):
            st, lab = "TRACED", label(v["units"])
            note = (f"reproduced n_drops={v['n_drops']} and D0 exactly; {v['groups_contributing']} of {v['groups_total']} "
                    f"raw groups contribute; UNITS drops {json.dumps(v['units'], sort_keys=True)}; "
                    f"DROP_ID null in {v['drop_id_null_rows']} of {v['n_drops']} drops")
        else:
            st, lab = "AMBIGUOUS", "AMBIGUOUS"
            note = (f"raw rows reproduce n_drops={v['n_drops']}, D0={v['D0']:.6f} but the stored visit has n_drops={r.stored_n}, "
                    f"D0={r.stored_D0:.6f}; contributing drops cannot be identified")
        recs.append({"status": st, "units": lab, "note": note, "groups": v.get("groups_contributing", 0),
                     "n_raw_drops": v.get("n_drops", 0), "cols": ",".join(v.get("cols", [])),
                     "unit_counts": v.get("units", {})})
    ep = pd.concat([ep.reset_index(drop=True), pd.DataFrame(recs)], axis=1)

    ver = "FWD_REMAP v1 (src/mnroad_extract.py, sha256:" + hashlib.sha256(json.dumps(R, sort_keys=True).encode()).hexdigest()[:12] + ")"
    rows = []
    for i, g in ep.groupby("pair_row"):
        a, b = g[g.end == "t0"].iloc[0], g[g.end == "t1"].iloc[0]
        passed = "TRUE" if (a.status == "TRACED" and b.status == "TRACED") else "UNKNOWN"
        rows.append({"pair_row": i, "cell": a.cell, "t0": a.obsi_date.date(), "t1": b.obsi_date.date(),
                     "fwd_t0": a.fwd_date.date(), "fwd_t1": b.fwd_date.date(),
                     "fwd_rec_t0": a.fwd_rec, "fwd_rec_t1": b.fwd_rec, "units_t0": a.units, "units_t1": b.units,
                     "raw_deflection_cols_t0": a.cols, "raw_deflection_cols_t1": b.cols,
                     "remapping_version_t0": ver, "remapping_version_t1": ver,
                     "trace_status_t0": a.status, "trace_status_t1": b.status,
                     "trace_note_t0": a.note, "trace_note_t1": b.note, "passed_analysis_filters": passed})
    out = pd.DataFrame(rows)
    out.to_csv(root / "reports" / "matched_pair_fwd_provenance.csv", index=False)

    # cardinality at endpoint level
    card["endpoints_by_trace_status"] = {k: int(v) for k, v in ep["status"].value_counts().items()}
    traced = ep[ep.status == "TRACED"]
    card["endpoints_with_no_candidate_fwd_record_in_raw"] = int((ep.status == "NOT_TRACEABLE").sum())
    card["endpoints_with_multiple_candidate_raw_groups"] = int((traced.groups > 1).sum())
    card["candidate_raw_groups_per_traced_endpoint"] = {str(k): int(v) for k, v in traced.groups.value_counts().sort_index().items()}
    card["endpoints_with_conflicting_UNITS_across_drops"] = int(traced.units.str.startswith("MIXED").sum())
    card["endpoints_where_units_could_not_be_established"] = int((ep.status != "TRACED").sum())
    vis = ep.drop_duplicates(["cell", "fwd_date"])
    pair_lab = out.assign(k=lambda d: "(" + d.units_t0 + ", " + d.units_t1 + ")")
    brk = {"endpoint_level": {"denominator": int(len(ep)), "counts": {k: int(v) for k, v in ep["units"].value_counts().items()}},
           "unique_visit_level": {"denominator": int(len(vis)), "counts": {k: int(v) for k, v in vis["units"].value_counts().items()}},
           "pair_level_ordered_t0_t1": {"denominator": int(len(out)), "counts": {k: int(v) for k, v in pair_lab["k"].value_counts().items()}},
           "note": "MIXED:a+b means drops with more than one UNITS code contributed to that visit. No dominant code is assigned."}
    all_traced = bool((ep.status == "TRACED").all())

    after = hash_all(root)
    assert before == after, "a hashed file changed during the audit"
    off = offset_diagnostic(raw)

    jp = root / "reports" / "fwd_remap_validation.json"
    d = json.loads(jp.read_text(encoding="utf-8"))
    d["matched_pair_provenance"] = {
        "script": "src/fwd_matched_provenance.py", "script_version": VERSION,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_database": str(FWD_DB.relative_to(root)).replace("\\", "/"), "opened_with": "pyodbc ReadOnly=1 (never written)" if cache is None else "raw rows read from a local pickle of the same ReadOnly=1 query (cache: " + str(cache.name) + ")",
        "sha256_before": before, "sha256_after": after, "all_hashes_identical_before_and_after": before == after,
        "trace_method": __doc__.split("How it traces")[1].split("Status values")[0].strip(),
        "join_cardinality": card, "units_breakdowns": brk, "all_190_endpoints_traced": all_traced,
        "offset_diagnostic": off,
    }
    jp.write_text(json.dumps(d, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"cardinality": card, "breakdowns": brk}, indent=1, default=str))
    print("hashes identical:", before == after)
    return 0


if __name__ == "__main__":
    sys.exit(main())
