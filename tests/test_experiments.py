"""Training and evaluation guards. Fixtures are hand-made unit-test inputs only and feed no result."""
import json

import numpy as np
import pandas as pd
import pytest

import run_experiments as rx
from calibration_freeze import CalibrationLeakageError, FrozenCalibration


def make_pairs(cells, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in cells:
        for k in range(3):
            t0 = pd.Timestamp("2014-03-26") + pd.Timedelta(days=365 * k)
            row = {"cell": c, "t0": t0, "t1": t0 + pd.Timedelta(days=365), "horizon_years": 1.0}
            for col in rx.STRUCT_COLS:
                row.setdefault(col, float(rng.normal()))
            row.update({"D0_um_t0": 200 + 10 * rng.normal(), "macrotexture_mm_t0": 0.9, "obsi_air_c_t0": 5.0 + 10 * k,
                        "obsi_air_c_t1": 8.0 + 10 * k, "L_overall_raw_t0": 104.0 + 0.1 * (5 + 10 * k),
                        "L_low_raw_t0": 98.0, "L_mid_raw_t0": 100.0, "L_high_raw_t0": 99.0,
                        "L_overall_raw_t1": 104.5 + 0.1 * (8 + 10 * k), "y_struct": 0.1 * rng.normal()})
            for h in rx.BANDS:
                row[f"L_{h}Hz_raw_t0"] = 90.0
            rows.append(row)
    return pd.DataFrame(rows)


def test_build_xy_shifts_every_level_by_the_frozen_temperature_term():
    df = make_pairs(["a"])
    cal = FrozenCalibration("pooled", 0.0, 0.1, 60.0, rx.TEMP_REF_C, (0, 0), (0, 0), ("a",), 3)
    X, Y = rx.build_xy(df, cal)
    shift0 = 0.1 * (df["obsi_air_c_t0"] - rx.TEMP_REF_C)
    assert np.allclose(X["L_overall_t0"], df["L_overall_raw_t0"] - shift0)
    assert np.allclose(X["L_low_t0"], df["L_low_raw_t0"] - shift0)
    assert np.allclose(Y[:, 1], df["L_overall_raw_t1"] - 0.1 * (df["obsi_air_c_t1"] - rx.TEMP_REF_C))


def test_calibration_cache_fits_only_the_supplied_training_sections():
    df = make_pairs(["a", "b", "c", "d"])
    cache = rx.CalibrationCache(n_boot=20, ci_level=0.95, seed=0)
    cal, _ = cache.get(df[df["cell"].isin(["a", "b", "c"])])
    assert set(cal.train_cells) == {"a", "b", "c"}


def test_evaluation_sections_must_not_overlap_calibration_sections():
    df = make_pairs(["a", "b", "c", "d", "e", "f"])
    cache = rx.CalibrationCache(n_boot=20, ci_level=0.95, seed=0)
    cache.inner_boot = 10
    cfg = {"cv": {"inner_splits": 2}}
    specs = {"persistence": {"model": "persistence"}}
    with pytest.raises(CalibrationLeakageError):
        rx.run_models(df[df["cell"].isin(list("abcd"))], df[df["cell"].isin(list("de"))], specs, cache, cfg)
    p, _, cal, _, yev = rx.run_models(df[df["cell"].isin(list("abcd"))], df[df["cell"].isin(list("ef"))], specs, cache, cfg)
    assert set(cal.train_cells) == set("abcd") and p["persistence"].shape == yev.shape


def test_persistence_predicts_zero_stiffness_change_and_the_current_calibrated_level():
    df = make_pairs(["a", "b"])
    cal = FrozenCalibration("pooled", 0.0, 0.05, 60.0, rx.TEMP_REF_C, (0, 0), (0, 0), ("a", "b"), 6)
    X, _ = rx.build_xy(df, cal)
    ctx = rx.index_sets(list(X.columns))
    p = rx.PersistenceBaseline(ctx["persist_level_idx"]).predict(X.to_numpy())
    assert np.all(p[:, 0] == 0.0) and np.allclose(p[:, 1], X["L_overall_t0"])


def test_db_mean_variant_differs_from_energy_integration_for_unequal_bands():
    df = make_pairs(["a"])
    df["L_250Hz_raw_t0"] = 80.0
    cal = FrozenCalibration("pooled", 0.0, 0.0, 60.0, rx.TEMP_REF_C, (0, 0), (0, 0), ("a",), 3)
    Xe, _ = rx.build_xy(df, cal, "energy")
    Xd, _ = rx.build_xy(df, cal, "db_mean")
    assert not np.allclose(Xe["L_low_t0"], Xd["L_low_t0"])


def test_training_is_blocked_unless_stage0b_is_go(tmp_path):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "stage0b_status.json").write_text(json.dumps({"status": "NO_GO"}), encoding="utf-8")
    with pytest.raises(rx.StageGateError):
        rx.require_go(tmp_path)
    (tmp_path / "reports" / "stage0b_status.json").write_text(json.dumps({"status": "GO"}), encoding="utf-8")
    rx.require_go(tmp_path)


def test_tables_are_blocked_unless_stage0b_is_go(tmp_path):
    import make_tables
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "stage0b_status.json").write_text(json.dumps({"status": "NO_GO"}), encoding="utf-8")
    with pytest.raises(make_tables.StageGateError):
        make_tables.require_go(tmp_path)


def test_delta_obsi_target_is_level_minus_level_and_persistence_is_zero():
    df = make_pairs(["a", "b"])
    cal = type("C", (), {"slope_temp": 0.05})()
    X, Y_level = rx.build_xy(df, cal, "energy")
    Xd, Y_delta = rx.build_xy(df, cal, "energy_delta")
    np.testing.assert_allclose(Y_delta[:, 1], Y_level[:, 1] - Xd["L_overall_t0"].to_numpy())
    np.testing.assert_allclose(Y_delta[:, 0], Y_level[:, 0])          # structural target unchanged
    pred = rx.PersistenceBaseline(None).predict(Xd.to_numpy())
    assert np.all(pred == 0.0)
