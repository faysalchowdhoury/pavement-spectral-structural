"""Split construction and audit for the two experiments. Every count is computed from the pair table, never hard-coded.

Experiment 1  section-independent nested cross-validation (grouped by section). Asserts zero section overlap and zero
              shared-visit overlap across every outer and inner boundary.
Experiment 2  within-section chronological temporal holdout. The final eligible pair of every section is the test pair.
              The embargo is derived from the visit dates of the matched triples:
                boundary B = earliest component visit date (OBSI, FWD, texture) of the test pair's t0 triple.
                A candidate training pair is dropped when
                  - it is the final held-out pair of any section (a held-out target never feeds any training operation),
                  - any component visit of the pair is on or after B (its interval overlaps or crosses the boundary),
                    with the subtype "shares a visit with the test pair" when it is a same-section visit.
              Hyperparameter tuning and out-of-fold residual generation must then use chronological expanding-window
              splits inside the eligible pool. A block is the set of pairs whose OBSI t1 is one campaign day. Its training
              set is every eligible pair whose latest component visit precedes the earliest component visit of the block.
              The experiment is BLOCKED for a test pair when that protocol cannot be run, and nothing is approximated.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models import grouped_folds

COMP0 = ["t0", "fwd_t0", "mpd_t0"]
COMP1 = ["t1", "fwd_t1", "mpd_t1"]


def attach_visit_dates(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Add the texture visit date of each side of a pair from the matched triples (cell, OBSI date key)."""
    tri = pd.read_csv(Path(root) / "data" / "processed" / "matched_triples.csv", dtype={"cell": str},
                      parse_dates=["date_fwd", "date_obsi", "date_mpd"])
    key = tri.drop_duplicates(["cell", "date_obsi"]).set_index(["cell", "date_obsi"])["date_mpd"]
    out = df.copy()
    for side in ("t0", "t1"):
        out[f"mpd_{side}"] = [key.get((c, d), pd.NaT) for c, d in zip(out["cell"], out[side])]
    if out[["mpd_t0", "mpd_t1"]].isna().any().any():
        raise ValueError("A pair has no matched texture visit date")
    return out


def pair_dates(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=df.index)
    d["start_min"] = df[COMP0].min(axis=1)
    d["start_max"] = df[COMP0].max(axis=1)
    d["end_min"] = df[COMP1].min(axis=1)
    d["end_max"] = df[COMP1].max(axis=1)
    return d


def visit_keys(df: pd.DataFrame, idx) -> set:
    sub = df.iloc[idx]
    return set(zip(sub["cell"], sub["t0"])) | set(zip(sub["cell"], sub["t1"]))


# ------------------------------------------------------------------------------ Experiment 1

def exp1_audit(df: pd.DataFrame, outer: int, inner: int, seed: int) -> dict:
    cells = df["cell"].to_numpy()
    rec = {"design": "section-independent nested cross-validation", "pairs": int(len(df)), "sections": int(df["cell"].nunique()),
           "outer_splits": outer, "inner_splits": inner, "outer_folds": []}
    seen = np.zeros(len(df), int)
    for k, (tr, te) in enumerate(grouped_folds(cells, outer, seed)):
        st, se = set(cells[tr]), set(cells[te])
        assert not (st & se), f"section overlap in outer fold {k}"
        assert not (visit_keys(df, tr) & visit_keys(df, te)), f"shared visit in outer fold {k}"
        seen[te] += 1
        folds = []
        for j, (itr, iva) in enumerate(grouped_folds(cells[tr], inner, seed + 100 * k + 11)):
            a, b = tr[itr], tr[iva]
            assert not (set(cells[a]) & set(cells[b])), f"section overlap in inner fold {k}.{j}"
            assert not (visit_keys(df, a) & visit_keys(df, b)), f"shared visit in inner fold {k}.{j}"
            folds.append({"inner_fold": j, "train_pairs": int(len(a)), "validation_pairs": int(len(b)),
                          "train_sections": int(len(set(cells[a]))), "validation_sections": int(len(set(cells[b]))),
                          "section_overlap": 0, "shared_visit_overlap": 0})
        rec["outer_folds"].append({"outer_fold": k, "train_pairs": int(len(tr)), "test_pairs": int(len(te)),
                                   "train_sections": int(len(st)), "test_sections": int(len(se)),
                                   "section_overlap": 0, "shared_visit_overlap": 0, "inner": folds})
    assert (seen == 1).all(), "a pair is not tested exactly once"
    rec["every_pair_tested_exactly_once"] = True
    return rec


# ------------------------------------------------------------------------------ Experiment 2

def final_pair_mask(df: pd.DataFrame, last_n: int = 1) -> np.ndarray:
    rank = df.groupby("cell")["t1"].rank(method="first", ascending=False)
    return (rank <= last_n).to_numpy()


def eligible_training_pairs(df: pd.DataFrame, test_pos: int, final_mask: np.ndarray, dates: pd.DataFrame):
    """Return (eligible positions, exclusion record per candidate) for one test pair."""
    boundary = dates["start_min"].iloc[test_pos]
    test_cell = df["cell"].iloc[test_pos]
    elig, reasons = [], {}
    own_visits = {df["t0"].iloc[test_pos]}
    for q in range(len(df)):
        if q == test_pos:
            reasons[q] = "is_the_test_pair"
        elif final_mask[q]:
            reasons[q] = "final_held_out_pair_of_a_section"
        elif dates["end_max"].iloc[q] >= boundary:
            same = df["cell"].iloc[q] == test_cell and df["t1"].iloc[q] in own_visits
            if same:
                reasons[q] = "shares_a_visit_with_the_test_pair"
            elif dates["start_min"].iloc[q] < boundary:
                reasons[q] = "interval_crosses_the_boundary"
            else:
                reasons[q] = "interval_starts_on_or_after_the_boundary"
        else:
            elig.append(q)
    return elig, reasons


def chronological_blocks(df: pd.DataFrame, elig: list, dates: pd.DataFrame, min_train: int):
    """Expanding-window inner folds inside the eligible pool. Returns a list of dicts."""
    if not elig:
        return []
    sub = pd.DataFrame({"pos": elig, "end": df["t1"].iloc[elig].to_numpy()})
    out = []
    for end, g in sub.groupby("end"):
        val = list(g["pos"])
        start = dates["start_min"].iloc[val].min()
        tr = [q for q in elig if dates["end_max"].iloc[q] < start]
        out.append({"validation_end_date": str(pd.Timestamp(end).date()), "validation_pairs": len(val),
                    "training_pairs": len(tr), "training_sections": int(df["cell"].iloc[tr].nunique()) if tr else 0,
                    "usable": len(tr) >= min_train})
    return out


def exp2_protocol(df: pd.DataFrame, cfg: dict) -> dict:
    """Evaluate, per test pair, the embargoed pool and the feasibility of the chronological protocol."""
    t = cfg["temporal_holdout"]
    dates = pair_dates(df)
    final = final_pair_mask(df, t["last_n_pairs_per_cell"])
    min_folds, min_train, min_oof = t["min_inner_folds"], t["min_inner_train_pairs"], t["min_oof_pairs"]
    per_pair, sections = [], {}
    for pos in np.where(final)[0]:
        elig, reasons = eligible_training_pairs(df, pos, final, dates)
        counts = pd.Series(list(reasons.values())).value_counts().to_dict()
        blocks = chronological_blocks(df, elig, dates, min_train)
        usable = [b for b in blocks if b["usable"]]
        oof = int(sum(b["validation_pairs"] for b in usable))
        why = []
        if not elig:
            why.append("no eligible training pair after the embargo")
        if len(usable) < min_folds:
            why.append(f"{len(usable)} usable chronological inner folds, {min_folds} required")
        if oof < min_oof:
            why.append(f"{oof} out-of-fold residual pairs, {min_oof} required")
        rec = {"section": df["cell"].iloc[pos], "test_t0": str(df["t0"].iloc[pos].date()), "test_t1": str(df["t1"].iloc[pos].date()),
               "boundary_earliest_component_visit_of_t0": str(dates["start_min"].iloc[pos].date()),
               "latest_component_visit_of_t0": str(dates["start_max"].iloc[pos].date()),
               "eligible_training_pairs": len(elig), "eligible_training_sections": int(df["cell"].iloc[elig].nunique()) if elig else 0,
               "same_section_eligible_pairs": int((df["cell"].iloc[elig] == df["cell"].iloc[pos]).sum()) if elig else 0,
               "excluded_by_reason": {k: int(v) for k, v in counts.items()},
               "latest_eligible_component_visit": str(dates["end_max"].iloc[elig].max().date()) if elig else None,
               "chronological_inner_blocks": blocks, "oof_residual_pairs": oof,
               "status": "BLOCKED" if why else "FEASIBLE", "blocked_reasons": why}
        per_pair.append(rec)
        sections[rec["section"]] = {"cutoff": rec["boundary_earliest_component_visit_of_t0"], "status": rec["status"]}
    n_ok = sum(r["status"] == "FEASIBLE" for r in per_pair)
    pool = int((~final).sum())
    return {"design": "within-section chronological temporal holdout with a data-derived embargo",
            "thresholds": {"min_inner_folds": min_folds, "min_inner_train_pairs": min_train, "min_oof_pairs": min_oof},
            "eligible_pairs_total": int(len(df)), "test_pairs": int(final.sum()), "test_sections": int(df.loc[final, "cell"].nunique()),
            "non_final_pairs_available_for_training": pool,
            "sections_in_both_train_pool_and_test": int(len(set(df.loc[~final, "cell"]) & set(df.loc[final, "cell"]))),
            "feasible_test_pairs": int(n_ok), "blocked_test_pairs": int(len(per_pair) - n_ok),
            "status": "BLOCKED" if n_ok == 0 else ("PARTIAL" if n_ok < len(per_pair) else "FEASIBLE"),
            "per_test_pair": per_pair, "per_section_cutoff": sections}
