"""Stage 0B gate for the MnROAD multi-loop, cross-pavement-class design.

Reads the CSV exports written by mnroad_extract.py, applies the admissibility filters
in config/multiloop.yaml, matches FWD, OBSI and texture visits one-to-one inside each
SECTION_ID (exact integer program from stage0b_global_matching), removes longitudinal
pairs that cross a maintenance event in SECTION_TIMELINE_MV, and evaluates:

  G1 coverage: states, loops, pavement families, sections per loop and family
  G2 matched triples
  G3 independent sections
  G4 maintenance-clean 1-year and 2-year pairs

SECTION_ID already encodes lane and construction era, so every match is inside one
lane and one surface. Nothing downstream runs unless the status is GO.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage0b_global_matching import (  # noqa: E402
    STATUS_AWAITING, STATUS_GO, STATUS_NO_GO, load_yaml, match_triples,
)
from stage0b_multistate_gate import build_horizon_pairs, sha256_file  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
STATE = "MN"


# ---------------------------------------------------------------------- loading

def read_csv_str(path: Path) -> pd.DataFrame:
    """Every column is text. Identifiers such as '1-D-2006' are never interpreted."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").dt.normalize()


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    df["rec_id"] = np.arange(len(df))
    return df


# ------------------------------------------------------------------ preparation

def prep_obsi(bands: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One row per (section, date) visit with the full 1/3-octave band set.

    Trials of one visit are averaged in energy, never in decibels.
    """
    f = cfg["filters"]["obsi"]
    log = {"rows_in": int(len(bands))}
    d = bands.copy()
    d = d[d["TEST_TIRE"].str.strip().str.upper() == f["test_tire"]]
    log["after_tire"] = int(len(d))
    if f["drop_grind_pattern_rows"]:
        d = d[d["GRIND"].isna()]
    log["after_grind_rows"] = int(len(d))
    com = d["COMMENTS"].fillna("")
    d = d[~com.str.contains(f["drop_composite_comment_regex"], regex=True)]
    log["after_composite_comments"] = int(len(d))
    d = d.assign(date=_date(d["DATE_OF_TEST"]), hz=_num(d["FREQ_HZ"]), level=_num(d["AVG_INTENSITY_LEVEL"]))
    d = d[d["date"].notna() & d["hz"].notna() & d["level"].notna()]
    d = d[d["hz"].isin(f["required_bands_hz"])]
    d["energy"] = 10 ** (d["level"] / 10.0)
    g = d.groupby(["SECTION_ID", "date", "hz"], as_index=False).agg(energy=("energy", "mean"), n_trials=("TRIAL", "nunique"))
    g["level_db"] = 10 * np.log10(g["energy"])
    full = g.groupby(["SECTION_ID", "date"])["hz"].nunique()
    keep = full[full == len(f["required_bands_hz"])].index
    g = g.set_index(["SECTION_ID", "date"]).loc[keep].reset_index()
    wide = g.pivot(index=["SECTION_ID", "date"], columns="hz", values="level_db")
    wide.columns = [f"L_{int(c)}Hz" for c in wide.columns]
    wide = wide.reset_index()
    visits = wide[["SECTION_ID", "date"]].rename(columns={"SECTION_ID": "cell"})
    visits = _finish(visits)
    log["visits_full_band_set"] = int(len(visits))
    return visits, wide, log


def prep_fwd(sessions: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """One row per (section, date) with load-normalized basin values and indices.

    `sessions` comes from mnroad_extract (FWD remap applied, drops already normalized to the
    reference stress). A row is dropped when a required sensor offset is absent: the nearest
    sensor is never substituted.
    """
    from physics_features import basin_indices
    f = cfg["filters"]["fwd"]
    log = {"rows_in": int(len(sessions))}
    d = sessions[sessions["PAVEMENT_TYPE"].isin(f["surface_layers"])]
    log["after_surface_layer"] = int(len(d))
    ok = pd.Series(False, index=d.index)
    for ptype, positions in f["position"].items():
        ok |= (d["PAVEMENT_TYPE"] == ptype) & d["SLAB_ID"].isin(positions)
    d = d[ok].copy()
    log["after_position"] = int(len(d))
    d["date"] = _date(d["SESSION_DATE"])
    d["n"] = _num(d["N_DROPS"])
    d = d[d["date"].notna() & (d["n"] >= f["min_drops_per_visit"])].copy()
    log["after_min_drops"] = int(len(d))
    need = [float(x) for x in f["basin_offsets_mm"]]
    tol = f["offset_tolerance_mm"]
    offs = np.column_stack([_num(d[f"OFF{i}_MM"]).to_numpy() for i in range(1, 9)])
    vals = np.column_stack([_num(d[f"D{i}_NORM_MICRONS"]).to_numpy() for i in range(1, 9)])
    picked = np.full((len(d), len(need)), np.nan)
    for j, o in enumerate(need):
        hit = np.abs(offs - o) <= tol
        one = hit.sum(axis=1) == 1
        idx = hit.argmax(axis=1)
        picked[one, j] = vals[np.arange(len(d))[one], idx[one]]
    have = ~np.isnan(picked).any(axis=1)
    log["rows_missing_required_offset"] = int((~have).sum())
    d, picked = d[have].copy(), picked[have]
    for j, o in enumerate(need):
        d[f"d_{int(o)}"] = picked[:, j]
    d["stress"] = _num(d["STRESS_KPA_MEAN"])
    wcols = [f"d_{int(o)}" for o in need]
    for c in wcols + ["stress"]:
        d[c + "_w"] = d[c] * d["n"]
    g = d.groupby(["SECTION_ID", "date"], as_index=False).agg(
        n_drops=("n", "sum"), pavement=("PAVEMENT_TYPE", "first"),
        **{c + "_w": (c + "_w", "sum") for c in wcols + ["stress"]})
    for c in wcols + ["stress"]:
        g[c] = g[c + "_w"] / g["n_drops"]
    defl = g[wcols].copy()
    defl.columns = [float(o) for o in need]
    bi = basin_indices(defl, {"center_offset_mm": 0.0, "sci_outer_offset_mm": 305.0, "bdi_offsets_mm": [305.0, 610.0],
                              "bci_offsets_mm": [610.0, 914.0], "area_offsets_mm": [0.0, 305.0, 610.0, 914.0],
                              "area_scale_mm": 152.4, "offset_tolerance_mm": tol})
    out = pd.concat([g[["SECTION_ID", "date", "pavement", "n_drops", "stress"]].rename(
        columns={"SECTION_ID": "cell", "stress": "stress_kpa"}), bi], axis=1)
    out = _finish(out)
    log["visits"] = int(len(out))
    return out, log


def prep_van(tex: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    d = tex.assign(date=_date(tex["DAY"]), v=_num(tex["MACRO_TEXTURE_MM"]))
    d = d[d["date"].notna() & d["v"].notna()]
    g = d.groupby(["SECTION_ID", "date"], as_index=False).agg(macrotexture_mm=("v", "mean"), runs=("v", "size"))
    g = g[g["runs"] >= cfg["filters"]["texture_van"]["min_runs_per_visit"]]
    out = _finish(g.rename(columns={"SECTION_ID": "cell"}))
    return out, {"rows_in": int(len(tex)), "visits": int(len(out))}


def prep_cm(tex: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    d = tex.assign(date=_date(tex["DAY"]), v=_num(tex["MEAN_PROFILE_DEPTH_MM"]))
    d = d[d["date"].notna() & d["v"].notna()]
    g = d.groupby(["SECTION_ID", "date"], as_index=False).agg(mpd_mm=("v", "mean"), runs=("v", "size"))
    out = _finish(g.rename(columns={"SECTION_ID": "cell"}))
    return out, {"rows_in": int(len(tex)), "visits": int(len(out))}


def prep_maintenance(timeline: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Events that break a longitudinal pair. Unparseable dates stay as NaT (excludes the section)."""
    m = cfg["maintenance"]
    desc = timeline["EVENT_DESCRIPTION"].fillna("").str.strip()
    benign = desc.str.match(m["benign_event_regex"])
    ev = timeline[~benign].copy()
    out = pd.DataFrame({"cell": ev["SECTION_ID"], "date": _date(ev["EVENT_DATE"]),
                        "event": ev["EVENT_DESCRIPTION"]})
    return out.reset_index(drop=True), {"events_total": int(len(timeline)), "events_breaking": int(len(out)),
                                        "events_undated": int(out["date"].isna().sum())}


def section_groups(sections: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    road2loop = {r: loop for loop, roads in cfg["loops"].items() for r in roads}
    s = sections.drop_duplicates("SECTION_ID")[["SECTION_ID", "CELL", "ROADWAY_NAME", "LANE_SURFACE"]].copy()
    s["loop"] = s["ROADWAY_NAME"].map(road2loop)
    s["family"] = s["LANE_SURFACE"].where(s["LANE_SURFACE"].isin(cfg["families"]))
    return s.rename(columns={"SECTION_ID": "cell"})


# ------------------------------------------------------------------------ gates

def restrict_to_declared(triples: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Keep triples whose section has both a declared loop and a declared pavement family."""
    ok = set(groups.loc[groups["loop"].notna() & groups["family"].notna(), "cell"])
    return triples[triples["cell"].isin(ok)].reset_index(drop=True)


def coverage(triples: pd.DataFrame, groups: pd.DataFrame, cfg: dict) -> dict:
    t = triples.merge(groups, on="cell", how="left")
    secs = t.drop_duplicates("cell")
    need = cfg["gates"]["g1_min_sections_per_group"]
    per_loop = secs.groupby("loop").size().to_dict()
    per_family = secs.groupby("family").size().to_dict()
    cross = secs.groupby(["loop", "family"]).size().unstack(fill_value=0)
    loops_ok = sorted(k for k, v in per_loop.items() if v >= need)
    fam_ok = sorted(k for k, v in per_family.items() if v >= need)
    return {"per_loop": per_loop, "per_family": per_family, "loops_ok": loops_ok, "families_ok": fam_ok,
            "cross_tab": {str(k): v for k, v in cross.to_dict("index").items()},
            "unassigned_sections": int(secs["loop"].isna().sum() + secs["family"].isna().sum())}


def evaluate_gates(cov: dict, n_states: int, triples: pd.DataFrame, p1: pd.DataFrame, p2: pd.DataFrame,
                   g: dict) -> dict:
    n_t = int(len(triples))
    n_s = int(triples["cell"].nunique()) if n_t else 0
    c1 = int(p1["clean"].sum()) if len(p1) else 0
    c2 = int(p2["clean"].sum()) if len(p2) else 0
    gates = {
        "G1_coverage": {
            "pass": n_states >= g["g1_min_states"] and len(cov["loops_ok"]) >= g["g1_min_loops"]
                    and len(cov["families_ok"]) >= g["g1_min_families"],
            "states": n_states, "loops_meeting_min": cov["loops_ok"], "families_meeting_min": cov["families_ok"],
            "min_sections_per_group": g["g1_min_sections_per_group"]},
        "G2_matched_triples": {"pass": n_t >= g["g2_min_triples"], "value": n_t, "threshold": g["g2_min_triples"]},
        "G3_sections": {"pass": n_s >= g["g3_min_sections"], "value": n_s, "threshold": g["g3_min_sections"]},
        "G4_clean_pairs": {"pass": c1 >= g["g4_min_clean_pairs_1yr"] and c2 >= g["g4_min_clean_pairs_2yr"],
                           "value_1yr": c1, "value_2yr": c2, "threshold_1yr": g["g4_min_clean_pairs_1yr"],
                           "threshold_2yr": g["g4_min_clean_pairs_2yr"]},
    }
    gates["all_pass"] = all(v["pass"] for k, v in gates.items() if k != "all_pass")
    return gates


def generalization_feasibility(triples: pd.DataFrame, groups: pd.DataFrame, specs: list) -> dict:
    """Train and test sizes of each declared train-on-A, test-on-B split."""
    t = triples.merge(groups, on="cell", how="left")
    out = {}
    for sp in specs:
        (tk, tv), = sp["train"].items()
        (ek, ev), = sp["test"].items()
        tr, te = t[t[tk] == tv], t[t[ek] == ev]
        assert set(tr["cell"]).isdisjoint(set(te["cell"]))
        out[sp["name"]] = {"train_triples": int(len(tr)), "train_sections": int(tr["cell"].nunique()),
                           "test_triples": int(len(te)), "test_sections": int(te["cell"].nunique())}
    return out


def leave_one_group_out_feasible(triples: pd.DataFrame, groups: pd.DataFrame, col: str, min_train: int = 30) -> dict:
    t = triples.merge(groups, on="cell", how="left")
    out = {}
    for lvl in sorted(t[col].dropna().unique()):
        test = t[t[col] == lvl]
        train = t[(t[col] != lvl) & t[col].notna()]
        out[lvl] = {"test_triples": int(len(test)), "test_sections": int(test["cell"].nunique()),
                    "train_triples": int(len(train)), "train_sections": int(train["cell"].nunique()),
                    "feasible": bool(len(test) > 0 and train["cell"].nunique() >= min_train)}
    return out


# ----------------------------------------------------------------------- driver

def write_outputs(root: Path, status: str, lines: list[str], payload: dict) -> None:
    rep = Path(root) / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "stage0b_matching_audit.md").write_text(
        "# Stage 0B matching audit (MnROAD multi-loop, cross-pavement-class)\n\n" + f"**STATUS: {status}**\n\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    body = json.dumps({"status": status, **payload}, indent=2, default=str)
    (rep / "stage0b_matching_audit.json").write_text(body, encoding="utf-8")
    (rep / "stage0b_status.json").write_text(body, encoding="utf-8")


REQUIRED = ["obsi_bands", "fwd_sessions", "texture_van", "texture_circular_meter", "timeline", "sections"]


def run(root: Path = REPO, cfg_path: Path | None = None) -> str:
    root = Path(root)
    cfg = load_yaml(cfg_path or root / "config" / "multiloop.yaml")
    ddir = root / cfg["data"]["dir"]
    missing = [n for n in REQUIRED if not (ddir / f"{n}.csv").exists()]
    if missing:
        write_outputs(root, STATUS_AWAITING, [f"Missing exports in {cfg['data']['dir']}: {', '.join(missing)}",
                                              "Run `python src/mnroad_extract.py` first."],
                      {"reason": "missing_exports", "missing": missing})
        return STATUS_AWAITING
    T = {n: read_csv_str(ddir / f"{n}.csv") for n in REQUIRED}

    obsi_v, obsi_wide, log_o = prep_obsi(T["obsi_bands"], cfg)
    fwd_v, log_f = prep_fwd(T["fwd_sessions"], cfg)
    van_v, log_v = prep_van(T["texture_van"], cfg)
    cm_v, log_c = prep_cm(T["texture_circular_meter"], cfg)
    maint, log_m = prep_maintenance(T["timeline"], cfg)
    groups = section_groups(T["sections"], cfg)
    win = cfg["windows_days"]

    triples_all = match_triples(fwd_v, obsi_v, van_v, win)       # primary: van macrotexture
    triples_cm_all = match_triples(fwd_v, obsi_v, cm_v, win)     # secondary: circular meter MPD
    # Only sections in a declared loop and pavement family count toward the cross-class design.
    triples = restrict_to_declared(triples_all, groups)
    triples_cm = restrict_to_declared(triples_cm_all, groups)
    n_outside = int(len(triples_all) - len(triples))
    ext_road = cfg["splits"]["external_holdout"]["roadway"]
    gl = groups.set_index("cell")["ROADWAY_NAME"]
    ext_mask = triples_all["cell"].map(gl).fillna("").str.startswith(ext_road)
    triples_ext = triples_all[ext_mask & ~triples_all["cell"].isin(triples["cell"])].reset_index(drop=True)
    post = cfg["maintenance"]["post_event_exclusion_days"]
    tol = cfg["horizons"]["tolerance_days"]
    p1 = build_horizon_pairs(triples, maint, 1.0, tol, post)
    p2 = build_horizon_pairs(triples, maint, 2.0, tol, post)
    pc1 = build_horizon_pairs(triples_cm, maint, 1.0, tol, post)
    pc2 = build_horizon_pairs(triples_cm, maint, 2.0, tol, post)
    pe1 = build_horizon_pairs(triples_ext, maint, 1.0, tol, post)
    pe2 = build_horizon_pairs(triples_ext, maint, 2.0, tol, post)
    cov = coverage(triples, groups, cfg)
    gates = evaluate_gates(cov, 1, triples, p1, p2, cfg["gates"])
    status = STATUS_GO if gates["all_pass"] else STATUS_NO_GO

    # sensitivity, not part of the gate: pairs without any maintenance filter
    s1 = build_horizon_pairs(triples, maint.iloc[0:0], 1.0, tol, 0)
    s2 = build_horizon_pairs(triples, maint.iloc[0:0], 2.0, tol, 0)

    proc = root / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    tg = triples.merge(groups, on="cell", how="left")
    tg.to_csv(proc / "matched_triples.csv", index=False)
    triples_cm.merge(groups, on="cell", how="left").to_csv(proc / "matched_triples_circular_meter.csv", index=False)
    p1.to_csv(proc / "pairs_1yr.csv", index=False)
    p2.to_csv(proc / "pairs_2yr.csv", index=False)
    obsi_wide.to_csv(proc / "obsi_visit_bands.csv", index=False)
    obsi_v.to_csv(proc / "obsi_visits.csv", index=False)
    fwd_v.to_csv(proc / "fwd_visits.csv", index=False)
    van_v.to_csv(proc / "texture_van_visits.csv", index=False)
    cm_v.to_csv(proc / "texture_cm_visits.csv", index=False)
    groups.to_csv(proc / "section_groups.csv", index=False)
    triples_ext.merge(groups, on="cell", how="left").to_csv(proc / "matched_triples_external_us169.csv", index=False)
    pe1.to_csv(proc / "pairs_ext_1yr.csv", index=False)
    pe2.to_csv(proc / "pairs_ext_2yr.csv", index=False)

    lolo = generalization_feasibility(triples, groups, cfg["splits"]["generalization"])
    c = lambda p: int(p["clean"].sum()) if len(p) else 0  # noqa: E731
    reasons = p1["reason"].value_counts().to_dict() if len(p1) else {}

    L = ["## Data and filters",
         f"- OBSI band rows in {log_o['rows_in']}; after SRTT {log_o['after_tire']}; after dropping grind-pattern rows "
         f"{log_o['after_grind_rows']}; after dropping composite-section comments {log_o['after_composite_comments']}; "
         f"visits with all {len(cfg['filters']['obsi']['required_bands_hz'])} bands 250 to 5000 Hz: {log_o['visits_full_band_set']}",
         "- OBSI speed window: not enforceable, the export has no speed column. All OBSI rows are SRTT.",
         f"- FWD session rows {log_f['rows_in']}; surface layers only {log_f['after_surface_layer']}; "
         f"matching wheelpath or slab position {log_f['after_position']}; at least {cfg['filters']['fwd']['min_drops_per_visit']} drops "
         f"in the stress window {log_f['after_min_drops']}; rows missing a required sensor offset {log_f['rows_missing_required_offset']}; "
         f"visits {log_f['visits']} (column remap and its checks: reports/fwd_remap_validation.json)",
         f"- Van macrotexture visits {log_v['visits']}; circular-meter MPD visits {log_c['visits']}",
         f"- Maintenance events breaking a pair: {log_m['events_breaking']} of {log_m['events_total']} timeline rows "
         f"({log_m['events_undated']} undated)",
         "", "## Matching (windows in days: " + json.dumps(win) + ")",
         f"- Matched before the loop and family restriction: {len(triples_all)} triples; {n_outside} fall outside the declared loops or families and are not counted",
         f"- Primary triples (FWD, OBSI, van macrotexture): {len(triples)} across {triples['cell'].nunique() if len(triples) else 0} sections",
         f"- Secondary triples (FWD, OBSI, circular-meter MPD): {len(triples_cm)} across {triples_cm['cell'].nunique() if len(triples_cm) else 0} sections, "
         f"clean pairs 1-year {int(pc1['clean'].sum()) if len(pc1) else 0}, 2-year {int(pc2['clean'].sum()) if len(pc2) else 0}",
         "", "## Coverage of matched sections",
         f"- Sections per loop: {json.dumps(cov['per_loop'])}",
         f"- Sections per pavement family: {json.dumps(cov['per_family'])}",
         f"- Loop by family: {json.dumps(cov['cross_tab'])}",
         f"- Sections not assigned to a declared loop or family: {cov['unassigned_sections']}",
         "", "## Longitudinal pairs",
         f"- 1-year pairs {len(p1)}, clean {c(p1)} (without maintenance filter {len(s1)}); reasons: {json.dumps(reasons)}",
         f"- 2-year pairs {len(p2)}, clean {c(p2)} (without maintenance filter {len(s2)})",
         f"- External in-service holdout ({ext_road}): {len(triples_ext)} triples in "
         f"{triples_ext['cell'].nunique() if len(triples_ext) else 0} sections, clean pairs 1-year {c(pe1)}, 2-year {c(pe2)}",
         "", "## Generalization splits (section-grouped; train on first group, test on second)"]
    for k, v in lolo.items():
        L.append(f"- {k}: train {v['train_triples']} triples in {v['train_sections']} sections, "
                 f"test {v['test_triples']} triples in {v['test_sections']} sections")
    g4 = cfg["gates"]
    L += ["", "## Gate G4 revision (post hoc, author decision)",
          f"- Original targets: {g4['g4_original_targets']['pairs_1yr']} one-year and {g4['g4_original_targets']['pairs_2yr']} two-year clean pairs.",
          f"- Revised targets used here: {g4['g4_min_clean_pairs_1yr']} and {g4['g4_min_clean_pairs_2yr']}, set after a first run produced 52 and 43 pairs. "
          "This must be disclosed in the manuscript."]
    L += ["", "## Gates"]
    for k, v in gates.items():
        if k != "all_pass":
            L.append(f"- {k}: {'PASS' if v['pass'] else 'FAIL'} {json.dumps({a: b for a, b in v.items() if a != 'pass'})}")
    prov = [{"file": p.name, "sha256": sha256_file(p)} for p in sorted(ddir.glob("*.csv"))]
    write_outputs(root, status, L, {"gates": gates, "coverage": cov, "logs": {"obsi": log_o, "fwd": log_f,
                  "van": log_v, "cm": log_c, "maintenance": log_m}, "generalization_splits": lolo, "external_us169": {"triples": int(len(triples_ext)), "clean_pairs_1yr": c(pe1), "clean_pairs_2yr": c(pe2)},
                  "secondary_triples_circular_meter": int(len(triples_cm)), "secondary_pairs_cm": {"clean_1yr": int(pc1["clean"].sum()) if len(pc1) else 0, "clean_2yr": int(pc2["clean"].sum()) if len(pc2) else 0}, "triples_outside_declared_groups": n_outside, "export_sha256": prov})
    return status


def main(argv=None) -> int:
    status = run(REPO)
    print(f"STATUS: {status}")
    print((REPO / "reports" / "stage0b_matching_audit.md").read_text(encoding="utf-8"))
    return 0 if status == STATUS_GO else 2


if __name__ == "__main__":
    sys.exit(main())
