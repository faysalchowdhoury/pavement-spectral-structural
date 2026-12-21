"""Stage 0B multi-state gate.

Loads real files declared in config/multistate.yaml, matches FWD, OBSI and MPD
records one-to-one inside each (state, section) key, excludes maintenance
affected intervals, and evaluates four sufficiency gates:

  G1 at least N states with verified real records
  G2 at least N matched triples
  G3 at least N independent sections
  G4 at least N maintenance-clean 1-year pairs and N maintenance-clean 2-year pairs

The matching itself is an exact integer program (HiGHS through SciPy milp) over
triples. A bipartite assignment cannot enforce a three-way match, so
linear_sum_assignment is not used. Nothing is written for Stage 1 onward unless
the status is GO.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage0b_global_matching import (  # noqa: E402
    STATUS_AWAITING, STATUS_GO, STATUS_NO_GO, SchemaNotVerifiedError, canonicalize,
    inventory_headers, list_raw_files, load_yaml, match_triples, read_raw_table,
)

REPO = Path(__file__).resolve().parents[1]
SEP = "|"
KINDS = ("fwd", "obsi", "mpd", "maintenance")


# ------------------------------------------------------------------ provenance

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_records(path: Path) -> dict:
    """Count records without interpreting values: rows per sheet, pages, or archive entries."""
    suffix = path.suffix.lower()
    try:
        if suffix in (".xlsx", ".xlsm"):
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            # max_row trusts the stored dimension tag, which is wrong in some exports.
            # Count non-empty rows (including the header row) directly.
            recs = {}
            for ws in wb.worksheets:
                ws.reset_dimensions()  # ignore the stored (sometimes wrong) dimension tag
                recs[ws.title] = sum(1 for r in ws.iter_rows(values_only=True) if any(c is not None for c in r))
            return {"kind": "workbook", "records": recs}
        if suffix == ".xlsb":
            from pyxlsb import open_workbook
            with open_workbook(str(path)) as wb:
                return {"kind": "workbook", "records": {n: sum(1 for _ in wb.get_sheet(n).rows()) for n in wb.sheets}}
        if suffix == ".pdf":
            from pypdf import PdfReader
            return {"kind": "pdf", "records": {"pages": len(PdfReader(str(path)).pages)}}
        if suffix == ".zip":
            import zipfile
            return {"kind": "archive", "records": {"entries": len(zipfile.ZipFile(path).infolist())}}
        if suffix in (".csv", ".txt"):
            with open(path, "rb") as fh:
                return {"kind": "text", "records": {"lines": sum(1 for _ in fh)}}
    except Exception as exc:  # report, never guess
        return {"kind": "unreadable", "records": {"error": type(exc).__name__}}
    return {"kind": "other", "records": {}}


def write_provenance(root: Path, raw_dirs) -> list[dict]:
    rows = []
    for d in raw_dirs:
        base = Path(root) / d
        files = sorted(p for p in base.rglob("*") if p.is_file() and p.name != ".gitkeep") if base.exists() else []
        for f in files:
            rows.append({"path": f.relative_to(root).as_posix(), "bytes": f.stat().st_size,
                         "sha256": sha256_file(f), **count_records(f)})
    out = Path(root) / "reports" / "data_provenance.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"files": rows}, indent=2), encoding="utf-8")
    return rows


# ---------------------------------------------------------------------- loading

def add_cell_key(df: pd.DataFrame, state: str) -> pd.DataFrame:
    """Composite key STATE|SECTION. The section string is carried through untouched."""
    out = df.copy()
    out["state"] = state
    out["cell"] = state + SEP + out["section"].astype(str)
    return out


def load_sources(root: Path, cfg: dict) -> dict:
    by_kind = {k: [] for k in KINDS}
    for s in cfg["sources"]:
        if not s.get("verified", False):
            raise SchemaNotVerifiedError(f"Source '{s.get('name')}' is not verified")
        for key in ("section", "date"):
            if not s.get("columns", {}).get(key):
                raise SchemaNotVerifiedError(f"Source '{s['name']}': column '{key}' is unset")
        if s["kind"] not in KINDS or not s.get("state"):
            raise SchemaNotVerifiedError(f"Source '{s['name']}': kind or state is unset")
        files = list_raw_files(Path(root) / s["dir"])
        if not files:
            raise FileNotFoundError(f"No files for source '{s['name']}' in {s['dir']}")
        for f in files:
            df, _ = canonicalize(read_raw_table(f), s["columns"], id_key="section",
                                 drop_bad_dates=(s["kind"] != "maintenance"))
            by_kind[s["kind"]].append(add_cell_key(df, s["state"]))
    return {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in by_kind.items()}


# ------------------------------------------------------------ horizon pairs

def build_horizon_pairs(triples: pd.DataFrame, maint: pd.DataFrame, horizon_years: float,
                        tolerance_days: int, post_event_exclusion_days: int) -> pd.DataFrame:
    """Pairs of matched triples one `horizon_years` apart in OBSI date, flagged clean or not."""
    maint = maint.copy() if len(maint) else pd.DataFrame({"cell": [], "date": pd.to_datetime([])})
    unknown = set(maint.loc[maint["date"].isna(), "cell"])
    events = {c: np.sort(g["date"].dropna().values) for c, g in maint.groupby("cell")}
    target = horizon_years * 365.25
    rows = []
    for cell, g in triples.groupby("cell"):
        g = g.sort_values("date_obsi").reset_index(drop=True)
        ev = events.get(cell, np.array([], dtype="datetime64[ns]"))
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                dt = (g.loc[j, "date_obsi"] - g.loc[i, "date_obsi"]).days
                if abs(dt - target) > tolerance_days:
                    continue
                t0, t1 = g.loc[i, "date_obsi"], g.loc[j, "date_obsi"]
                reason = ""
                if cell in unknown:
                    reason = "maintenance_date_unknown"
                elif ((ev > np.datetime64(t0)) & (ev <= np.datetime64(t1))).any():
                    reason = "maintenance_between_observations"
                elif post_event_exclusion_days > 0 and (
                        (ev <= np.datetime64(t0)) &
                        (ev >= np.datetime64(t0 - pd.Timedelta(days=post_event_exclusion_days)))).any():
                    reason = "post_event_window"
                rows.append({"cell": cell, "t0": t0, "t1": t1, "horizon_years": horizon_years,
                             "clean": reason == "", "reason": reason})
    return pd.DataFrame(rows, columns=["cell", "t0", "t1", "horizon_years", "clean", "reason"])


# ------------------------------------------------------------------------ gates

def evaluate_multistate_gates(states_with_records, triples, pairs1, pairs2, gcfg: dict) -> dict:
    n_states = len(set(states_with_records))
    n_triples = int(len(triples))
    n_sections = int(triples["cell"].nunique()) if n_triples else 0
    c1 = int(pairs1["clean"].sum()) if len(pairs1) else 0
    c2 = int(pairs2["clean"].sum()) if len(pairs2) else 0
    gates = {
        "G1_states": {"pass": n_states >= gcfg["g1_min_states"], "value": n_states,
                      "threshold": gcfg["g1_min_states"]},
        "G2_matched_triples": {"pass": n_triples >= gcfg["g2_min_triples"], "value": n_triples,
                               "threshold": gcfg["g2_min_triples"]},
        "G3_sections": {"pass": n_sections >= gcfg["g3_min_sections"], "value": n_sections,
                        "threshold": gcfg["g3_min_sections"]},
        "G4_clean_pairs": {"pass": c1 >= gcfg["g4_min_clean_pairs_1yr"] and c2 >= gcfg["g4_min_clean_pairs_2yr"],
                           "value_1yr": c1, "value_2yr": c2,
                           "threshold_1yr": gcfg["g4_min_clean_pairs_1yr"],
                           "threshold_2yr": gcfg["g4_min_clean_pairs_2yr"]},
    }
    gates["all_pass"] = all(v["pass"] for k, v in gates.items() if k != "all_pass")
    return gates


# ----------------------------------------------------------------------- report

def _write(root: Path, status: str, md_lines: list[str], payload: dict) -> None:
    rep = Path(root) / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "stage0b_matching_audit.md").write_text(
        "# Stage 0B matching audit\n\n" + f"**STATUS: {status}**\n\n" + "\n".join(md_lines) + "\n", encoding="utf-8")
    (rep / "stage0b_matching_audit.json").write_text(json.dumps({"status": status, **payload}, indent=2, default=str),
                                                     encoding="utf-8")
    (rep / "stage0b_status.json").write_text(json.dumps({"status": status, **payload}, indent=2, default=str),
                                             encoding="utf-8")


def run(root: Path = REPO) -> str:
    cfg = load_yaml(Path(root) / "config" / "multistate.yaml")
    prov = write_provenance(root, cfg["raw_dirs_checked"])
    if not prov or not cfg["sources"]:
        lines = [f"Files found on disk under {', '.join(cfg['raw_dirs_checked'])}: {len(prov)}",
                 f"Verified sources declared in config/multistate.yaml: {len(cfg['sources'])}", "",
                 "No empirical number is produced. Download real files by hand and declare them.",
                 "", "Pages to browse (automated access was blocked or offline when checked):"]
        lines += [f"- {u}" for u in cfg["manual_download_pages"]]
        g = cfg["gates"]
        lines += ["", "## Gate metrics (no verified matchable source, so every count is zero)",
                  f"- G1 states with verified matched records: 0 of {g['g1_min_states']} required (missing {g['g1_min_states']})",
                  f"- G2 matched triples: 0 of {g['g2_min_triples']} required (missing {g['g2_min_triples']})",
                  f"- G3 independent sections: 0 of {g['g3_min_sections']} required (missing {g['g3_min_sections']})",
                  f"- G4 maintenance-clean 1-year pairs: 0 of {g['g4_min_clean_pairs_1yr']}; 2-year pairs: 0 of {g['g4_min_clean_pairs_2yr']}"]
        notes = cfg.get("source_notes", [])
        if notes:
            lines += ["", "## Why the files on disk cannot be declared as verified sources"] + [f"- {n}" for n in notes]
        lines += ["", "Then run `python src/stage0b_global_matching.py --inspect` to list true headers, fill",
                  "config/multistate.yaml (state, kind, columns, verified: true), and rerun this gate."]
        _write(root, STATUS_AWAITING, lines, {"reason": "no_verified_sources", "files_on_disk": len(prov)})
        return STATUS_AWAITING
    try:
        data = load_sources(root, cfg)
    except (SchemaNotVerifiedError, FileNotFoundError) as exc:
        _write(root, STATUS_AWAITING, [f"Blocked: {exc}"], {"reason": "schema_or_files", "detail": str(exc)})
        return STATUS_AWAITING

    states = sorted({s["state"] for s in cfg["sources"]})
    for k in ("fwd", "obsi", "mpd"):
        if data[k].empty:
            _write(root, STATUS_AWAITING, [f"No verified {k} records loaded."], {"reason": f"missing_{k}"})
            return STATUS_AWAITING
    triples = match_triples(data["fwd"], data["obsi"], data["mpd"], cfg["windows_days"])
    maint = data["maintenance"]
    h = cfg["horizons"]["tolerance_days"]
    post = cfg["maintenance"]["post_event_exclusion_days"]
    p1 = build_horizon_pairs(triples, maint, 1.0, h, post)
    p2 = build_horizon_pairs(triples, maint, 2.0, h, post)
    gates = evaluate_multistate_gates(states, triples, p1, p2, cfg["gates"])
    status = STATUS_GO if gates["all_pass"] else STATUS_NO_GO

    proc = Path(root) / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    triples.to_csv(proc / "matched_triples.csv", index=False)
    p1.to_csv(proc / "pairs_1yr.csv", index=False)
    p2.to_csv(proc / "pairs_2yr.csv", index=False)

    lines = ["## Records"] + [f"- {k}: {len(v)} rows" for k, v in data.items()]
    lines += ["", f"- states: {', '.join(states)}", f"- matched triples: {len(triples)}",
              f"- 1-year pairs: {len(p1)} (clean {int(p1['clean'].sum()) if len(p1) else 0})",
              f"- 2-year pairs: {len(p2)} (clean {int(p2['clean'].sum()) if len(p2) else 0})", "", "## Gates"]
    for k, v in gates.items():
        if k != "all_pass":
            lines.append(f"- {k}: {'PASS' if v['pass'] else 'FAIL'} {json.dumps({a: b for a, b in v.items() if a != 'pass'})}")
    _write(root, status, lines, {"gates": gates, "states": states})
    return status


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    if "--inspect" in args:
        print(f"Wrote {inventory_headers(REPO, {})}")
        return 0
    status = run(REPO)
    print(f"STATUS: {status}")
    if status == STATUS_AWAITING:
        print((REPO / "reports" / "stage0b_matching_audit.md").read_text(encoding="utf-8"))
    return 0 if status == STATUS_GO else 2


if __name__ == "__main__":
    sys.exit(main())
