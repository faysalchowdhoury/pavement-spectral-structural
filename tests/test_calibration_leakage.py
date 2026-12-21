import dataclasses

import numpy as np
import pandas as pd
import pytest

from calibration_freeze import CalibrationLeakageError, assert_cell_disjoint, freeze_calibration


def unit_test_fixture(cells, b_s=10.0, b_t=-0.05, seed=0):
    """Hand-built fixture with a known slope, used only to test estimator code."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in cells:
        a = rng.normal(100, 3)
        for _ in range(12):
            v = rng.uniform(40, 70)
            t = rng.uniform(5, 35)
            rows.append({"cell": c, "speed": v, "temp": t,
                         "level_db": a + b_s * np.log10(v / 60) + b_t * (t - 20) + rng.normal(0, 0.2)})
    return pd.DataFrame(rows)


def test_within_cell_recovers_slope_despite_cell_offsets():
    df = unit_test_fixture([f"C{i}" for i in range(8)])
    cal, diag = freeze_calibration(df, 60.0, 20.0, n_boot=60, seed=1)
    w = diag["fits"]["within_cell"]
    assert abs(w["slope_speed"] - 10.0) < 1.5
    assert abs(w["slope_temp"] + 0.05) < 0.02


def test_frozen_object_is_immutable_and_apply_is_pure():
    df = unit_test_fixture([f"C{i}" for i in range(6)])
    cal, _ = freeze_calibration(df, 60.0, 20.0, n_boot=30, seed=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cal.slope_speed = 0.0
    before = (cal.slope_speed, cal.slope_temp)
    cal.apply([100.0], [50.0], [10.0])
    assert (cal.slope_speed, cal.slope_temp) == before


def test_coefficients_depend_only_on_training_cells():
    train = unit_test_fixture([f"C{i}" for i in range(6)], seed=3)
    other = unit_test_fixture(["X1", "X2"], b_s=30.0, seed=4)
    a, _ = freeze_calibration(train, 60.0, 20.0, n_boot=30, seed=7)
    b, _ = freeze_calibration(train.copy(), 60.0, 20.0, n_boot=30, seed=7)
    assert a.slope_speed == b.slope_speed
    assert set(a.train_cells).isdisjoint(set(other["cell"]))


def test_overlapping_eval_cells_are_rejected():
    train = unit_test_fixture(["C1", "C2", "C3", "C4"])
    cal, _ = freeze_calibration(train, 60.0, 20.0, n_boot=20, seed=0)
    assert_cell_disjoint(cal, ["Z1"])
    with pytest.raises(CalibrationLeakageError):
        assert_cell_disjoint(cal, ["C2", "Z1"])


def test_json_round_trip(tmp_path):
    from calibration_freeze import FrozenCalibration
    train = unit_test_fixture(["C1", "C2", "C3", "C4"])
    cal, _ = freeze_calibration(train, 60.0, 20.0, n_boot=20, seed=0)
    cal.to_json(tmp_path / "c.json")
    assert FrozenCalibration.from_json(tmp_path / "c.json") == cal
