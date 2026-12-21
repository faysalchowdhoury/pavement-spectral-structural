import numpy as np
import pandas as pd
import pytest

from physics_features import (MissingSensorError, a_weight_db, band_energy_fractions, band_group_levels,
                              basin_indices, db_to_energy, load_to_kn, normalize_to_reference_load,
                              overall_from_bands, spectral_centroid_hz, stiffness_loss_log_ratio,
                              to_micrometers)

CFG = {"reference_load_kn": 40.0, "center_offset_mm": 0.0, "sci_outer_offset_mm": 305.0,
       "bdi_offsets_mm": [305.0, 610.0], "bci_offsets_mm": [610.0, 914.0],
       "area_offsets_mm": [0.0, 305.0, 610.0, 914.0], "area_scale_mm": 152.4, "offset_tolerance_mm": 2.0}


def basin():
    return pd.DataFrame({0.0: [400.0], 305.0: [300.0], 610.0: [200.0], 914.0: [150.0], 1219.0: [100.0]})


def test_basin_indices_values():
    b = basin_indices(basin(), CFG)
    assert b.loc[0, "SCI_um"] == 100.0
    assert b.loc[0, "BDI_um"] == 100.0
    assert b.loc[0, "BCI_um"] == 50.0
    expected = 152.4 * (1 + 2 * 300 / 400 + 2 * 200 / 400 + 150 / 400)
    assert b.loc[0, "AREA_mm"] == pytest.approx(expected)


def test_missing_sensor_raises_instead_of_substituting():
    d = basin().drop(columns=[610.0])
    with pytest.raises(MissingSensorError):
        basin_indices(d, CFG)


def test_unit_conversion_and_load_normalization():
    assert to_micrometers(10, "mil") == pytest.approx(254.0)
    assert load_to_kn(9000, "lbf") == pytest.approx(40.0, rel=1e-3)
    assert normalize_to_reference_load(100.0, 20.0, 40.0) == pytest.approx(200.0)
    assert np.isnan(normalize_to_reference_load(100.0, 0.0, 40.0))
    with pytest.raises(ValueError):
        to_micrometers(1, "furlong")


def test_stiffness_loss_sign():
    assert stiffness_loss_log_ratio(100.0, 120.0) > 0
    assert np.isnan(stiffness_loss_log_ratio(0.0, 120.0))


def test_energy_sum_is_linear_not_db_average():
    bands = pd.DataFrame({"a": [80.0], "b": [80.0]})
    assert overall_from_bands(bands).iloc[0] == pytest.approx(83.0103, abs=1e-3)   # not 80
    assert db_to_energy(90.0) / db_to_energy(80.0) == pytest.approx(10.0)


def test_nan_band_gives_nan_overall():
    assert np.isnan(overall_from_bands(pd.DataFrame({"a": [80.0], "b": [np.nan]})).iloc[0])


def test_group_levels_and_fractions_conserve_energy():
    freqs = [500, 1000, 2500]
    bands = pd.DataFrame([[70.0, 75.0, 72.0]], columns=["x", "y", "z"])
    groups = {"low": [0, 630], "mid": [630, 2000], "high": [2000, 1e5]}
    f = band_energy_fractions(bands, freqs, groups)
    assert f.sum(axis=1).iloc[0] == pytest.approx(1.0)
    lv = band_group_levels(bands, freqs, groups)
    total = 10 * np.log10(sum(db_to_energy(lv[c].iloc[0]) for c in lv.columns))
    assert total == pytest.approx(overall_from_bands(bands).iloc[0])


def test_centroid_and_a_weighting_reference_points():
    c = spectral_centroid_hz(pd.DataFrame([[80.0, 80.0]]), [1000, 2000])
    assert c.iloc[0] == pytest.approx(1500.0)
    assert a_weight_db(1000.0) == pytest.approx(0.0, abs=0.1)
    assert a_weight_db(100.0) == pytest.approx(-19.1, abs=0.2)
