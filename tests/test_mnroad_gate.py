"""MnROAD multi-loop gate logic. Fixtures are hand-made unit-test inputs only and feed no result."""
import numpy as np
import pandas as pd
import pytest

from stage0b_global_matching import load_yaml
from stage0b_mnroad_gate import (coverage, evaluate_gates, leave_one_group_out_feasible, prep_fwd,
                                 prep_maintenance, prep_obsi, run, section_groups)
from stage0b_multistate_gate import build_horizon_pairs
from pathlib import Path

CFG = load_yaml(Path(__file__).resolve().parents[1] / "config" / "multiloop.yaml")
BANDS = CFG["filters"]["obsi"]["required_bands_hz"]


def obsi_rows(section, date, trial, level, tire="SRTT", grind=None, comment=None, bands=BANDS):
    return [{"SECTION_ID": section, "DATE_OF_TEST": date, "FREQ_HZ": str(b), "AVG_INTENSITY_LEVEL": str(level),
             "TRIAL": str(trial), "TEST_TIRE": tire, "GRIND": grind, "COMMENTS": comment} for b in bands]


def test_obsi_filters_tire_grind_composite_and_band_completeness():
    rows = (obsi_rows("1-D-2006", "2010-05-01", 1, 90)
            + obsi_rows("2-D-2006", "2010-05-01", 1, 90, tire="OTHER")
            + obsi_rows("3-D-2006", "2010-05-01", 1, 90, grind="1")
            + obsi_rows("4-D-2006", "2010-05-01", 1, 90, comment="CELLS 114-914 MEASURED AS A COMPOSITE SECTION")
            + obsi_rows("5-D-2006", "2010-05-01", 1, 90, bands=BANDS[:5]))
    visits, wide, log = prep_obsi(pd.DataFrame(rows), CFG)
    assert list(visits["cell"]) == ["1-D-2006"]
    assert wide.shape[1] == 2 + len(BANDS)


def test_obsi_trials_are_averaged_in_energy_not_decibels():
    rows = obsi_rows("1-D-2006", "2010-05-01", 1, 80, bands=BANDS) + obsi_rows("1-D-2006", "2010-05-01", 2, 90, bands=BANDS)
    _, wide, _ = prep_obsi(pd.DataFrame(rows), CFG)
    expected = 10 * np.log10((10 ** 8 + 10 ** 9) / 2)
    assert wide["L_1000Hz"].iloc[0] == pytest.approx(expected)
    assert abs(wide["L_1000Hz"].iloc[0] - 85.0) > 1.0   # the decibel mean would be 85


def test_section_identifier_stays_text():
    rows = obsi_rows("0102-D-1991", "2010-05-01", 1, 90)
    visits, _, _ = prep_obsi(pd.DataFrame(rows), CFG)
    assert visits["cell"].iloc[0] == "0102-D-1991"


def fwd_row(section, ptype, slab, date, n, offs=(0, 203, 305, 457, 610, 914, 1219, 1524)):
    r = {"SECTION_ID": section, "PAVEMENT_TYPE": ptype, "SLAB_ID": slab, "SESSION_DATE": date,
         "N_DROPS": str(n), "STRESS_KPA_MEAN": "566", "PLATE_RADIUS_MM": "150"}
    for i, o in enumerate(offs, 1):
        r[f"OFF{i}_MM"] = str(o)
        r[f"D{i}_NORM_MICRONS"] = str(400.0 / (i + 1))
    return r


def test_fwd_keeps_only_surface_layer_at_the_obsi_wheelpath_with_required_offsets():
    df = pd.DataFrame([
        fwd_row("A", "Asphalt", "OuterWheelPath", "2010-01-01", 5),                      # kept
        fwd_row("B", "Asphalt", "Midlane", "2010-01-01", 5),                             # wrong position
        fwd_row("C", "Subgrade", "OuterWheelPath", "2010-01-01", 5),                     # construction layer
        fwd_row("D", "Concrete", "Center", "2010-01-01", 5),                             # kept
        fwd_row("E", "Concrete", "Corner", "2010-01-01", 5),                             # joint or corner
        fwd_row("G", "Asphalt", "OuterWheelPath", "2010-01-01", 2),                      # too few drops
        fwd_row("H", "Asphalt", "OuterWheelPath", "2010-01-01", 5, offs=(0, 200, 300, 450, 600, 900, 1200, 1500)),  # 305 absent
    ])
    v, log = prep_fwd(df, CFG)
    assert sorted(v["cell"]) == ["A", "D"]
    assert log["rows_missing_required_offset"] == 1


def test_fwd_basin_uses_the_sensor_at_each_required_offset():
    df = pd.DataFrame([fwd_row("A", "Asphalt", "OuterWheelPath", "2010-01-01", 5)])
    v, _ = prep_fwd(df, CFG)
    # D_i = 400/(i+1) with offsets 0, 203, 305, 457, 610, 914: D0 is sensor 1, D305 sensor 3, D610 sensor 5, D914 sensor 6
    assert v["D0_um"].iloc[0] == pytest.approx(200.0)
    assert v["SCI_um"].iloc[0] == pytest.approx(200.0 - 100.0)
    assert v["BDI_um"].iloc[0] == pytest.approx(100.0 - 400.0 / 6)
    assert v["BCI_um"].iloc[0] == pytest.approx(400.0 / 6 - 400.0 / 7)


def test_maintenance_keeps_grinding_and_drops_benign_events():
    tl = pd.DataFrame({"SECTION_ID": ["A", "A", "A", "A", "A"],
                       "EVENT_DATE": ["2010-01-01", "2011-01-01", "2012-01-01", "2013-01-01", "not a date"],
                       "EVENT_DESCRIPTION": ["Section Constructed", "Crack Sealing", "Diamond Grinding",
                                             "HMA Mill and Fill", "Fog Seal first 100' from the east"]})
    m, log = prep_maintenance(tl, CFG)
    assert sorted(m["event"]) == sorted(["Diamond Grinding", "HMA Mill and Fill", "Fog Seal first 100' from the east"])
    assert log["events_undated"] == 1


def test_pair_crossing_a_grinding_event_is_not_clean():
    t = pd.DataFrame({"cell": "A", "date_obsi": pd.to_datetime(["2010-01-01", "2011-01-03", "2012-01-02"])})
    m = pd.DataFrame({"cell": ["A"], "date": [pd.Timestamp("2010-07-01")], "event": ["Diamond Grinding"]})
    p = build_horizon_pairs(t, m, 1.0, 30, 0)
    assert p["clean"].tolist() == [False, True]


def test_loops_and_families_come_from_the_declared_mapping():
    s = pd.DataFrame({"SECTION_ID": ["1-D-1", "2-D-1", "3-D-1"], "CELL": ["1", "2", "3"],
                      "ROADWAY_NAME": ["MnROAD Mainline - Interstate 94", "MnROAD Low Volume Road - North", "TH-6"],
                      "LANE_SURFACE": ["Flexible", "Rigid", "Unbound"]})
    g = section_groups(s, CFG).set_index("cell")
    assert g.loc["1-D-1", "loop"] == "Mainline" and g.loc["2-D-1", "family"] == "Rigid"
    assert pd.isna(g.loc["3-D-1", "loop"]) and pd.isna(g.loc["3-D-1", "family"])


GC = dict(CFG["gates"], g1_min_sections_per_group=2, g2_min_triples=3, g3_min_sections=2,
          g4_min_clean_pairs_1yr=1, g4_min_clean_pairs_2yr=1)


def toy_triples():
    return pd.DataFrame({"cell": ["a", "a", "b", "c", "d"], "date_obsi": pd.to_datetime(["2010-01-01"] * 5)})


def toy_groups():
    return pd.DataFrame({"cell": list("abcd"), "loop": ["Mainline", "Mainline", "LowVolumeRoad", "LowVolumeRoad"],
                         "family": ["Flexible", "Rigid", "Flexible", "Rigid"]})


def test_g1_needs_two_loops_and_two_families():
    t, g = toy_triples(), toy_groups()
    cov = coverage(t, g, dict(CFG, gates=GC))
    p = pd.DataFrame({"clean": [True]})
    assert evaluate_gates(cov, 1, t, p, p, GC)["G1_coverage"]["pass"]
    one_loop = g.assign(loop="Mainline")
    cov2 = coverage(t, one_loop, dict(CFG, gates=GC))
    assert not evaluate_gates(cov2, 1, t, p, p, GC)["G1_coverage"]["pass"]


def test_leave_one_loop_out_never_shares_a_section_between_train_and_test():
    t, g = toy_triples(), toy_groups()
    out = leave_one_group_out_feasible(t, g, "loop", min_train=1)
    assert out["Mainline"]["test_sections"] == 2 and out["Mainline"]["train_sections"] == 2
    tg = t.merge(g, on="cell")
    for lvl in ("Mainline", "LowVolumeRoad"):
        assert set(tg[tg.loop == lvl].cell).isdisjoint(set(tg[tg.loop != lvl].cell))


def test_missing_exports_gives_awaiting_status(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "multiloop.yaml").write_text(
        (Path(__file__).resolve().parents[1] / "config" / "multiloop.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    assert run(tmp_path) == "AWAITING_REAL_DATA"


def test_triples_outside_declared_loops_are_not_counted():
    from stage0b_mnroad_gate import restrict_to_declared
    t = pd.DataFrame({"cell": ["a", "b", "c"]})
    g = pd.DataFrame({"cell": ["a", "b", "c"], "loop": ["Mainline", None, "LowVolumeRoad"],
                      "family": ["Flexible", "Flexible", None]})
    assert list(restrict_to_declared(t, g)["cell"]) == ["a"]


def test_generalization_splits_never_share_a_section_and_use_declared_groups():
    from stage0b_mnroad_gate import generalization_feasibility
    t, g = toy_triples(), toy_groups()
    out = generalization_feasibility(t, g, CFG["splits"]["generalization"])
    assert set(out) == {"Mainline_to_LowVolumeRoad", "Flexible_to_Rigid", "Rigid_to_Flexible"}
    assert out["Mainline_to_LowVolumeRoad"]["test_sections"] == 2
    assert "LowVolumeRoad_to_Mainline" not in out


def test_g4_thresholds_are_the_revised_values_and_the_original_is_recorded():
    g = CFG["gates"]
    assert (g["g4_min_clean_pairs_1yr"], g["g4_min_clean_pairs_2yr"]) == (45, 35)
    assert g["g4_original_targets"] == {"pairs_1yr": 100, "pairs_2yr": 75}
