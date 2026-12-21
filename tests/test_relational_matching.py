import json
import pandas as pd

from stage0b_global_matching import evaluate_gates, match_triples, run_stage0b

WIN = {"fwd_obsi": 30, "obsi_mpd": 30, "fwd_mpd": 60}


def recs(cell_dates):
    rows = [{"cell": c, "date": pd.Timestamp(d), "rec_id": i} for i, (c, d) in enumerate(cell_dates)]
    return pd.DataFrame(rows)


def test_one_to_one_and_cardinality_first():
    # Two OBSI records, two FWD, two MPD. The best total weight is the pairing in order.
    fwd = recs([("A", "2020-01-01"), ("A", "2020-07-01")])
    obsi = recs([("A", "2020-01-05"), ("A", "2020-07-03")])
    mpd = recs([("A", "2020-01-02"), ("A", "2020-07-02")])
    t = match_triples(fwd, obsi, mpd, WIN)
    assert len(t) == 2
    for col in ("fwd_rec", "obsi_rec", "mpd_rec"):
        assert t[col].is_unique
    assert (t["date_obsi"].dt.month.tolist()) == [1, 7]


def test_min_weight_choice():
    fwd = recs([("A", "2020-01-10"), ("A", "2020-01-20")])
    obsi = recs([("A", "2020-01-12")])
    mpd = recs([("A", "2020-01-12")])
    t = match_triples(fwd, obsi, mpd, WIN)
    assert len(t) == 1
    assert t.loc[0, "date_fwd"] == pd.Timestamp("2020-01-10")


def test_no_cross_cell_or_normalized_id_matching():
    fwd = recs([("0102", "2020-01-01")])
    obsi = recs([("102", "2020-01-02")])
    mpd = recs([("102A", "2020-01-02")])
    assert len(match_triples(fwd, obsi, mpd, WIN)) == 0


def test_window_is_enforced():
    fwd = recs([("A", "2020-01-01")])
    obsi = recs([("A", "2020-06-01")])
    mpd = recs([("A", "2020-06-01")])
    assert len(match_triples(fwd, obsi, mpd, WIN)) == 0


def test_gates_fail_on_empty():
    g = evaluate_gates(pd.DataFrame(columns=["cell", "date_obsi"]),
                       pd.DataFrame(columns=["cell", "clean"]),
                       {"g1_min_matched_triples": 1, "g2_min_repeats_per_cell": 2, "g2_min_cells": 1,
                        "g3_min_median_span_years": 1.0, "g4_min_clean_pairs": 1, "g4_min_cells": 1})
    assert not g["all_pass"]


def test_missing_raw_data_gives_awaiting_status(tmp_path):
    (tmp_path / "config").mkdir()
    for f in ("data_schema.yaml", "matching.yaml"):
        src = __import__("pathlib").Path(__file__).resolve().parents[1] / "config" / f
        (tmp_path / "config" / f).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    assert run_stage0b(tmp_path) == "AWAITING_REAL_DATA"
    status = json.loads((tmp_path / "reports" / "stage0b_status.json").read_text())
    assert status["status"] == "AWAITING_REAL_DATA"
    assert "AWAITING_REAL_DATA" in (tmp_path / "reports" / "stage0b_matching_audit.md").read_text()
