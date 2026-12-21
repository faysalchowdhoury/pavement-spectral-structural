"""Stage 0B: global one-to-one minimum-weight tripartite matching and four-gate audit.

Records from three sources (FWD, OBSI, MPD) are matched into triples inside each
cell. Within a cell the problem is solved exactly as an integer program that
first maximizes the number of triples and then minimizes the total absolute
date gap. Every record is used at most once, so the matching is global and
one-to-one. Cells are independent, so the union of per-cell optima is the global
optimum.

Identifiers are read as strings and never normalized.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

REPO = Path(__file__).resolve().parents[1]

STATUS_GO = "GO"
STATUS_NO_GO = "NO_GO"
STATUS_AWAITING = "AWAITING_REAL_DATA"

REQUIRED_STAGE0B_SOURCES = ("mnroad_fwd", "mnroad_obsi", "mnroad_mpd", "mnroad_maintenance")
RAW_SUFFIXES = (".csv", ".txt", ".xlsx", ".xls")


class SchemaNotVerifiedError(RuntimeError):
    """Raised when a source schema is unverified or has unset required keys."""


class MatchingSizeError(RuntimeError):
    """Raised when a cell has more candidate triples than the configured limit."""


# --------------------------------------------------------------------------- IO

def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def read_raw_table(path, sheet_name=0) -> pd.DataFrame:
    """Read a raw CSV or XLSX file with every cell as an untouched string."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".csv", ".txt"):
        return pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype=str, sheet_name=sheet_name,
                             keep_default_na=False, na_filter=False)
    raise ValueError(f"Unsupported raw file type: {path.name}")


def list_raw_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in RAW_SUFFIXES)


def require_verified(schema: dict, source: str) -> dict:
    """Return the source block only if it is verified and fully mapped."""
    block = schema["sources"][source]
    if not block.get("verified", False):
        raise SchemaNotVerifiedError(f"Source '{source}' is not verified in data_schema.yaml")
    for key in block.get("required", []):
        if key in block.get("columns", {}):
            if block["columns"][key] in (None, ""):
                raise SchemaNotVerifiedError(f"Source '{source}': required column '{key}' is unset")
        else:
            value = block.get(key)
            if value in (None, "", [], {}):
                raise SchemaNotVerifiedError(f"Source '{source}': required entry '{key}' is unset")
    return block


def canonicalize(raw: pd.DataFrame, mapping: dict, id_key: str = "cell",
                 drop_bad_dates: bool = True) -> tuple[pd.DataFrame, int]:
    """Rename mapped raw columns to canonical keys and parse dates.

    The identifier column is carried through as the original string. Returns the
    frame and the number of rows whose date could not be parsed.
    """
    out = pd.DataFrame(index=raw.index)
    for canon, rawname in mapping.items():
        if rawname in (None, ""):
            continue
        if rawname not in raw.columns:
            raise KeyError(f"Mapped column '{rawname}' for '{canon}' not found in raw file")
        out[canon] = raw[rawname]
    out["rec_id"] = np.arange(len(out))
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    n_bad = int(out["date"].isna().sum())
    if drop_bad_dates:
        out = out[out["date"].notna()].copy()
    if id_key in out.columns:
        assert out[id_key].map(lambda v: isinstance(v, str)).all()
    return out, n_bad


def read_source(root: Path, schema: dict, source: str, drop_bad_dates: bool = True):
    block = require_verified(schema, source)
    files = list_raw_files(root / block["dir"])
    if not files:
        raise FileNotFoundError(f"No raw files for source '{source}' in {block['dir']}")
    frames = []
    for f in files:
        raw = read_raw_table(f)
        df, _ = canonicalize(raw, block["columns"], drop_bad_dates=False)
        df["source_file"] = f.name
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["rec_id"] = np.arange(len(out))
    n_bad = int(out["date"].isna().sum())
    if drop_bad_dates:
        out = out[out["date"].notna()].copy()
    return out, n_bad


# ---------------------------------------------------------------- matching core

def _lane_ok(a, b, crosswalk: dict) -> bool:
    if a == b:
        return True
    return crosswalk.get(a) == b or crosswalk.get(b) == a


def _days(a: pd.Timestamp, b: pd.Timestamp) -> int:
    return abs(int((a - b).days))


def match_cell(F: pd.DataFrame, O: pd.DataFrame, M: pd.DataFrame, win: dict,
               use_lane: bool, crosswalk: dict, max_candidates: int) -> list[tuple]:
    """Exact min-weight one-to-one tripartite matching inside one cell."""
    cands = []
    for o in O.itertuples():
        fs = [f for f in F.itertuples()
              if _days(f.date, o.date) <= win["fwd_obsi"]
              and (not use_lane or _lane_ok(f.lane, o.lane, crosswalk))]
        ms = [m for m in M.itertuples()
              if _days(m.date, o.date) <= win["obsi_mpd"]
              and (not use_lane or _lane_ok(m.lane, o.lane, crosswalk))]
        for f in fs:
            for m in ms:
                if _days(f.date, m.date) <= win["fwd_mpd"]:
                    w = _days(f.date, o.date) + _days(o.date, m.date) + _days(f.date, m.date)
                    cands.append((f.rec_id, o.rec_id, m.rec_id, float(w)))
                    if len(cands) > max_candidates:
                        raise MatchingSizeError("Too many candidate triples in one cell")
    if not cands:
        return []
    w = np.array([c[3] for c in cands])
    big = float(w.sum()) + 1.0          # cardinality dominates total weight
    cost = w - big
    rows, cols = [], []
    index = {}
    for j, (f, o, m, _) in enumerate(cands):
        for tag, rid in (("f", f), ("o", o), ("m", m)):
            r = index.setdefault((tag, rid), len(index))
            rows.append(r)
            cols.append(j)
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(index), len(cands))).tocsr()
    res = milp(c=cost, constraints=LinearConstraint(A, -np.inf, 1.0),
               integrality=np.ones(len(cands)), bounds=Bounds(0, 1))
    if not res.success:
        raise RuntimeError(f"Matching solver failed: {res.message}")
    return [cands[j] for j in range(len(cands)) if res.x[j] > 0.5]


def match_triples(fwd: pd.DataFrame, obsi: pd.DataFrame, mpd: pd.DataFrame,
                  windows_days: dict, lane_crosswalk: dict | None = None,
                  max_candidates_per_cell: int = 20000) -> pd.DataFrame:
    """Match FWD, OBSI and MPD records. Cell identifiers must be exactly equal."""
    crosswalk = lane_crosswalk or {}
    use_lane = all("lane" in d.columns for d in (fwd, obsi, mpd))
    cells = sorted(set(fwd["cell"]) & set(obsi["cell"]) & set(mpd["cell"]))
    out = []
    for cell in cells:
        F, O, M = (d[d["cell"] == cell] for d in (fwd, obsi, mpd))
        for f, o, m, w in match_cell(F, O, M, windows_days, use_lane, crosswalk, max_candidates_per_cell):
            out.append({
                "cell": cell,
                "fwd_rec": f, "obsi_rec": o, "mpd_rec": m,
                "date_fwd": F.loc[F["rec_id"] == f, "date"].iloc[0],
                "date_obsi": O.loc[O["rec_id"] == o, "date"].iloc[0],
                "date_mpd": M.loc[M["rec_id"] == m, "date"].iloc[0],
                "weight_days": w,
            })
    cols = ["cell", "fwd_rec", "obsi_rec", "mpd_rec", "date_fwd", "date_obsi", "date_mpd", "weight_days"]
    res = pd.DataFrame(out, columns=cols)
    return res.sort_values(["cell", "date_obsi"]).reset_index(drop=True)


# ----------------------------------------------------------- maintenance logic

def build_forecast_pairs(triples: pd.DataFrame, maint: pd.DataFrame,
                         post_event_exclusion_days: int = 90) -> pd.DataFrame:
    """Consecutive matched triples per cell, flagged clean or maintenance-affected.

    A pair (t0, t1) is excluded when
      * a maintenance event falls in (t0, t1],
      * the t0 observation lies within the post-event window of an earlier event, or
      * the cell has any maintenance row with an unknown date (whole cell excluded).
    Cells absent from the maintenance log are treated as having no recorded events.
    """
    maint = maint.copy()
    unknown_cells = set(maint.loc[maint["date"].isna(), "cell"])
    events = {c: np.sort(g["date"].dropna().values) for c, g in maint.groupby("cell")}
    rows = []
    for cell, g in triples.groupby("cell"):
        g = g.sort_values("date_obsi").reset_index()
        ev = events.get(cell, np.array([], dtype="datetime64[ns]"))
        for i in range(len(g) - 1):
            t0, t1 = g.loc[i, "date_obsi"], g.loc[i + 1, "date_obsi"]
            reason = ""
            if cell in unknown_cells:
                reason = "maintenance_date_unknown"
            elif ((ev > np.datetime64(t0)) & (ev <= np.datetime64(t1))).any():
                reason = "maintenance_between_observations"
            elif post_event_exclusion_days > 0 and (
                    (ev <= np.datetime64(t0)) &
                    (ev >= np.datetime64(t0 - pd.Timedelta(days=post_event_exclusion_days)))).any():
                reason = "post_event_window"
            rows.append({"cell": cell, "t0": t0, "t1": t1,
                         "triple_i": int(g.loc[i, "index"]), "triple_j": int(g.loc[i + 1, "index"]),
                         "clean": reason == "", "reason": reason})
    return pd.DataFrame(rows, columns=["cell", "t0", "t1", "triple_i", "triple_j", "clean", "reason"])


# ------------------------------------------------------------------------ gates

def evaluate_gates(triples: pd.DataFrame, pairs: pd.DataFrame, gcfg: dict) -> dict:
    n_triples = int(len(triples))
    g1 = n_triples >= gcfg["g1_min_matched_triples"]

    counts = triples.groupby("cell").size() if n_triples else pd.Series(dtype=int)
    deep = counts[counts >= gcfg["g2_min_repeats_per_cell"]]
    g2 = len(deep) >= gcfg["g2_min_cells"]

    if len(deep):
        sub = triples[triples["cell"].isin(deep.index)]
        spans = sub.groupby("cell")["date_obsi"].agg(lambda s: (s.max() - s.min()).days / 365.25)
        median_span = float(spans.median())
    else:
        median_span = float("nan")
    g3 = bool(len(deep)) and median_span >= gcfg["g3_min_median_span_years"]

    clean = pairs[pairs["clean"]] if len(pairs) else pairs
    n_clean = int(len(clean))
    n_clean_cells = int(clean["cell"].nunique()) if n_clean else 0
    g4 = n_clean >= gcfg["g4_min_clean_pairs"] and n_clean_cells >= gcfg["g4_min_cells"]

    gates = {
        "G1_relational_yield": {"pass": bool(g1), "value": n_triples, "threshold": gcfg["g1_min_matched_triples"]},
        "G2_longitudinal_depth": {"pass": bool(g2), "value": int(len(deep)), "threshold": gcfg["g2_min_cells"]},
        "G3_temporal_span": {"pass": bool(g3), "value": median_span, "threshold": gcfg["g3_min_median_span_years"]},
        "G4_clean_pairs": {"pass": bool(g4), "value": n_clean, "cells": n_clean_cells,
                           "threshold": gcfg["g4_min_clean_pairs"]},
    }
    gates["all_pass"] = all(v["pass"] for k, v in gates.items() if k != "all_pass")
    return gates


# ----------------------------------------------------------------------- report

def write_status(root: Path, status: str, detail: dict) -> None:
    path = root / "reports" / "stage0b_status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"status": status, **detail}, fh, indent=2, default=str)


def write_report(root: Path, status: str, lines: list[str]) -> None:
    path = root / "reports" / "stage0b_matching_audit.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "# Stage 0B matching audit\n\n" + f"**STATUS: {status}**\n\n" + "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")


def inventory_headers(root: Path, schema: dict) -> Path:
    """Write the true header strings of every raw file so the schema can be filled."""
    out = ["# Raw header inventory", "",
           "Generated by `--inspect`. Copy exact strings into config/data_schema.yaml.", ""]
    raw_root = root / "data" / "raw"
    files = list_raw_files(raw_root)
    if not files:
        out.append("No raw files found under data/raw/.")
    for f in files:
        out.append(f"## {f.relative_to(root).as_posix()}")
        try:
            df = read_raw_table(f)
            out.append(f"rows: {len(df)}")
            out.extend(f"- `{c}`" for c in df.columns)
        except Exception as exc:  # report and continue
            out.append(f"could not read: {exc}")
        out.append("")
    path = root / "reports" / "raw_header_inventory.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def run_stage0b(root: Path = REPO) -> str:
    schema = load_yaml(root / "config" / "data_schema.yaml")
    mcfg = load_yaml(root / "config" / "matching.yaml")

    missing = [s for s in REQUIRED_STAGE0B_SOURCES
               if not list_raw_files(root / schema["sources"][s]["dir"])]
    if missing:
        lines = ["Raw exports are missing. No empirical number is produced.", "",
                 "Missing sources:"] + [f"- {s} ({schema['sources'][s]['dir']})" for s in missing]
        write_report(root, STATUS_AWAITING, lines)
        write_status(root, STATUS_AWAITING, {"reason": "missing_raw_files", "missing": missing})
        return STATUS_AWAITING

    try:
        data, bad = {}, {}
        for s in REQUIRED_STAGE0B_SOURCES:
            data[s], bad[s] = read_source(root, schema, s, drop_bad_dates=(s != "mnroad_maintenance"))
    except SchemaNotVerifiedError as exc:
        lines = [f"Schema not verified: {exc}", "",
                 "Run `python src/stage0b_global_matching.py --inspect`, fill config/data_schema.yaml from the real headers, and set verified: true."]
        write_report(root, STATUS_AWAITING, lines)
        write_status(root, STATUS_AWAITING, {"reason": "schema_unverified", "detail": str(exc)})
        return STATUS_AWAITING

    ip = mcfg["identifier_policy"]
    crosswalk = ip["lane_crosswalk"] if ip.get("lane_crosswalk_verified") else {}
    triples = match_triples(data["mnroad_fwd"], data["mnroad_obsi"], data["mnroad_mpd"],
                            mcfg["windows_days"], crosswalk, mcfg["solver"]["max_candidates_per_cell"])
    pairs = build_forecast_pairs(triples, data["mnroad_maintenance"],
                                 mcfg["maintenance"]["post_event_exclusion_days"])
    gates = evaluate_gates(triples, pairs, mcfg["gates"])
    status = STATUS_GO if gates["all_pass"] else STATUS_NO_GO

    proc = root / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    triples.to_csv(proc / "matched_triples.csv", index=False)
    pairs.to_csv(proc / "forecast_pairs.csv", index=False)

    lines = ["## Record counts"] + [f"- {s}: {len(data[s])} rows, {bad[s]} unparseable dates" for s in data]
    lines += ["", "## Matching", f"- matched triples: {len(triples)}",
              f"- cells with triples: {triples['cell'].nunique() if len(triples) else 0}",
              f"- forecast pairs: {len(pairs)} (clean: {int(pairs['clean'].sum()) if len(pairs) else 0})", "",
              "## Gates"]
    for k, v in gates.items():
        if k != "all_pass":
            lines.append(f"- {k}: {'PASS' if v['pass'] else 'FAIL'} (value {v['value']}, threshold {v['threshold']})")
    if len(pairs):
        lines += ["", "## Exclusion reasons"] + [f"- {r or 'clean'}: {n}" for r, n in pairs["reason"].value_counts().items()]
    write_report(root, status, lines)
    write_status(root, status, {"gates": gates})
    return status


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO)
    ap.add_argument("--inspect", action="store_true", help="write raw header inventory and exit")
    args = ap.parse_args(argv)
    if args.inspect:
        schema = load_yaml(args.root / "config" / "data_schema.yaml")
        print(f"Wrote {inventory_headers(args.root, schema)}")
        return 0
    status = run_stage0b(args.root)
    print(f"STATUS: {status}")
    return 0 if status == STATUS_GO else 2


if __name__ == "__main__":
    sys.exit(main())
