"""Multi-state gate logic. Fixtures are hand-made unit-test inputs only."""
import json
from pathlib import Path

import pandas as pd

from stage0b_multistate_gate import (add_cell_key, build_horizon_pairs, evaluate_multistate_gates,
                                     run, sha256_file)

GCFG = {"g1_min_states": 4, "g2_min_triples": 2, "g3_min_sections": 2,
        "g4_min_clean_pairs_1yr": 1, "g4_min_clean_pairs_2yr": 1}


def test_composite_key_keeps_identifier_text():
    df = pd.DataFrame({"section": ["0102", "102A"]})
    out = add_cell_key(df, "MN")
    assert list(out["cell"]) == ["MN|0102", "MN|102A"]
    assert list(out["section"]) == ["0102", "102A"]


def test_same_section_code_in_two_states_stays_separate():
    a = add_cell_key(pd.DataFrame({"section": ["0001"]}), "MN")
    b = add_cell_key(pd.DataFrame({"section": ["0001"]}), "AL")
    assert a.loc[0, "cell"] != b.loc[0, "cell"]


def tri(cell, dates):
    return pd.DataFrame({"cell": cell, "date_obsi": pd.to_datetime(dates)})


def test_horizon_pairs_respect_horizon_and_maintenance():
    t = tri("MN|1", ["2018-01-01", "2019-01-05", "2020-01-02"])
    m = pd.DataFrame({"cell": ["MN|1"], "date": [pd.Timestamp("2018-07-01")]})
    p1 = build_horizon_pairs(t, m, 1.0, 30, 0)
    p2 = build_horizon_pairs(t, m, 2.0, 30, 0)
    assert len(p1) == 2 and len(p2) == 1
    assert p1["clean"].tolist() == [False, True]       # first pair crosses the event
    assert p2["clean"].tolist() == [False]


def test_unknown_event_date_excludes_cell_pairs():
    t = tri("MN|1", ["2018-01-01", "2019-01-01"])
    m = pd.DataFrame({"cell": ["MN|1"], "date": [pd.NaT]})
    assert not build_horizon_pairs(t, m, 1.0, 30, 0)["clean"].any()


def test_g1_needs_four_distinct_states():
    triples = pd.concat([tri("MN|1", ["2018-01-01"]), tri("AL|1", ["2018-01-01"])])
    p = pd.DataFrame({"clean": [True]})
    g = evaluate_multistate_gates(["MN", "AL", "CA"], triples, p, p, GCFG)
    assert not g["G1_states"]["pass"] and not g["all_pass"]
    g = evaluate_multistate_gates(["MN", "AL", "CA", "WA"], triples, p, p, GCFG)
    assert g["all_pass"]


def test_no_files_gives_awaiting_status_and_provenance(tmp_path):
    root = tmp_path
    (root / "config").mkdir()
    src = Path(__file__).resolve().parents[1] / "config" / "multistate.yaml"
    (root / "config" / "multistate.yaml").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    assert run(root) == "AWAITING_REAL_DATA"
    assert json.loads((root / "reports" / "data_provenance.json").read_text())["files"] == []
    assert json.loads((root / "reports" / "stage0b_status.json").read_text())["status"] == "AWAITING_REAL_DATA"


def test_sha256_is_stable(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    assert sha256_file(p) == sha256_file(p) and len(sha256_file(p)) == 64
