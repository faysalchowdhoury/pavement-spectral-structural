"""Metadata-verified FWD basin indices and linear-energy acoustic band features."""
from __future__ import annotations

import numpy as np
import pandas as pd

LENGTH_TO_MICROMETER = {"um": 1.0, "mm": 1000.0, "mil": 25.4, "in": 25400.0}
LOAD_TO_KN = {"kn": 1.0, "n": 1.0e-3, "lbf": 4.4482216152605e-3}


class MissingSensorError(KeyError):
    """Raised when a required sensor offset is absent. Nearest sensors are never substituted."""


# ------------------------------------------------------------------------- FWD

def to_micrometers(values, unit: str):
    key = str(unit).lower()
    if key not in LENGTH_TO_MICROMETER:
        raise ValueError(f"Unknown deflection unit: {unit}")
    return np.asarray(values, dtype=float) * LENGTH_TO_MICROMETER[key]


def load_to_kn(values, unit: str):
    key = str(unit).lower()
    if key not in LOAD_TO_KN:
        raise ValueError(f"Unknown load unit: {unit}")
    return np.asarray(values, dtype=float) * LOAD_TO_KN[key]


def normalize_to_reference_load(deflection, load_kn, reference_load_kn: float):
    """Scale deflections linearly to a reference load. Non-positive loads give NaN."""
    load = np.asarray(load_kn, dtype=float)
    d = np.asarray(deflection, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(load > 0, d * reference_load_kn / load, np.nan)
    return out


def _col(defl: pd.DataFrame, offset: float, tol: float):
    hits = [c for c in defl.columns if abs(float(c) - float(offset)) <= tol]
    if len(hits) != 1:
        raise MissingSensorError(f"Required sensor offset {offset} mm found {len(hits)} times")
    return defl[hits[0]]


def basin_indices(defl_um: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compute D0, SCI, BDI, BCI and AREA.

    defl_um: deflections in micrometers, columns are sensor offsets in mm taken
    from verified file metadata. cfg is the `fwd` block of features.yaml.
    """
    tol = cfg["offset_tolerance_mm"]
    d0 = _col(defl_um, cfg["center_offset_mm"], tol)
    sci_outer = _col(defl_um, cfg["sci_outer_offset_mm"], tol)
    b1, b2 = (_col(defl_um, o, tol) for o in cfg["bdi_offsets_mm"])
    c1, c2 = (_col(defl_um, o, tol) for o in cfg["bci_offsets_mm"])
    a0, a1, a2, a3 = (_col(defl_um, o, tol) for o in cfg["area_offsets_mm"])
    with np.errstate(divide="ignore", invalid="ignore"):
        area = cfg["area_scale_mm"] * (1.0 + 2.0 * a1 / a0 + 2.0 * a2 / a0 + a3 / a0)
    return pd.DataFrame({
        "D0_um": d0,
        "SCI_um": d0 - sci_outer,
        "BDI_um": b1 - b2,
        "BCI_um": c1 - c2,
        "AREA_mm": area,
    })


def stiffness_loss_log_ratio(d0_start, d0_end):
    """ln(D0_end / D0_start). Positive values mean stiffness loss (larger deflection).

    Reported as a predictive target, not a causal effect. No temperature
    adjustment is applied here, temperature enters as a covariate instead.
    """
    a = np.asarray(d0_start, dtype=float)
    b = np.asarray(d0_end, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((a > 0) & (b > 0), np.log(b / a), np.nan)


# -------------------------------------------------------------------- acoustics

def db_to_energy(level_db):
    return np.power(10.0, np.asarray(level_db, dtype=float) / 10.0)


def energy_to_db(energy):
    e = np.asarray(energy, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(e > 0, 10.0 * np.log10(e), np.nan)


def a_weight_db(freq_hz):
    """IEC 61672 A-weighting in dB."""
    f2 = np.asarray(freq_hz, dtype=float) ** 2
    num = (12194.0 ** 2) * f2 ** 2
    den = (f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2)
    return 20.0 * np.log10(num / den) + 2.0


def overall_from_bands(band_db: pd.DataFrame) -> pd.Series:
    """Linear-space energy sum across bands, returned in dB. Rows with any NaN band give NaN."""
    energy = db_to_energy(band_db.to_numpy())
    total = np.where(np.isnan(energy).any(axis=1), np.nan, energy.sum(axis=1))
    return pd.Series(energy_to_db(total), index=band_db.index)


def band_group_levels(band_db: pd.DataFrame, freqs_hz, groups_hz: dict) -> pd.DataFrame:
    """Linear-energy level of each frequency group. Group bounds are [lower, upper)."""
    freqs = np.asarray(freqs_hz, dtype=float)
    if band_db.shape[1] != len(freqs):
        raise ValueError("Number of band columns must equal number of frequencies")
    out = {}
    for name, (lo, hi) in groups_hz.items():
        mask = (freqs >= lo) & (freqs < hi)
        if not mask.any():
            out[f"L_{name}_db"] = np.full(len(band_db), np.nan)
            continue
        e = db_to_energy(band_db.to_numpy()[:, mask]).sum(axis=1)
        out[f"L_{name}_db"] = energy_to_db(e)
    return pd.DataFrame(out, index=band_db.index)


def band_energy_fractions(band_db: pd.DataFrame, freqs_hz, groups_hz: dict) -> pd.DataFrame:
    """Share of total linear energy in each group. Fractions sum to one when groups tile the range."""
    freqs = np.asarray(freqs_hz, dtype=float)
    energy = db_to_energy(band_db.to_numpy())
    total = energy.sum(axis=1)
    out = {}
    for name, (lo, hi) in groups_hz.items():
        mask = (freqs >= lo) & (freqs < hi)
        out[f"frac_{name}"] = energy[:, mask].sum(axis=1) / total
    return pd.DataFrame(out, index=band_db.index)


def spectral_centroid_hz(band_db: pd.DataFrame, freqs_hz) -> pd.Series:
    freqs = np.asarray(freqs_hz, dtype=float)
    energy = db_to_energy(band_db.to_numpy())
    return pd.Series((energy * freqs).sum(axis=1) / energy.sum(axis=1), index=band_db.index)


def check_overall_consistency(band_dba: pd.DataFrame, reported_overall, tol_db: float) -> pd.Series:
    """True where the energy sum of A-weighted bands matches the reported overall within tol_db."""
    recomputed = overall_from_bands(band_dba)
    return (recomputed - pd.Series(np.asarray(reported_overall, dtype=float), index=band_dba.index)).abs() <= tol_db
