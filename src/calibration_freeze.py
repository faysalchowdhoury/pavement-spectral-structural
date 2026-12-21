"""Train-only OBSI speed and temperature calibration with frozen coefficients.

Model: L = a_cell + b_s * log10(v / v_ref) + b_t * (T - T_ref) + e

Slopes are estimated twice on the training cells only: within cell (cell
intercepts removed) and pooled (one intercept). Cluster bootstrap over cells
gives uncertainty intervals. The selected coefficients are frozen into an
immutable object and are never refit on validation, test or external data.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


class CalibrationLeakageError(RuntimeError):
    """Raised when a frozen calibration is applied to data that share cells with its training set."""


@dataclass(frozen=True)
class FrozenCalibration:
    mode: str                      # "within_cell" or "pooled"
    slope_speed: float             # dB per decade of speed
    slope_temp: float              # dB per temperature unit
    speed_ref: float
    temp_ref: float
    ci_speed: tuple
    ci_temp: tuple
    train_cells: tuple
    n_train_rows: int

    def apply(self, level_db, speed, temp):
        """Return level adjusted to the reference speed and temperature."""
        level = np.asarray(level_db, dtype=float)
        v = np.asarray(speed, dtype=float)
        t = np.asarray(temp, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return level - self.slope_speed * np.log10(v / self.speed_ref) - self.slope_temp * (t - self.temp_ref)

    def to_json(self, path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)

    @staticmethod
    def from_json(path) -> "FrozenCalibration":
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        for k in ("ci_speed", "ci_temp", "train_cells"):
            d[k] = tuple(d[k])
        return FrozenCalibration(**d)


def _design(df: pd.DataFrame, speed_ref: float, temp_ref: float) -> np.ndarray:
    return np.column_stack([np.log10(df["speed"].astype(float) / speed_ref),
                            df["temp"].astype(float) - temp_ref])


def _slopes(df: pd.DataFrame, mode: str, speed_ref: float, temp_ref: float):
    y = df["level_db"].astype(float).to_numpy()
    X = _design(df, speed_ref, temp_ref)
    if mode == "within_cell":
        g = df["cell"].to_numpy()
        keep = pd.Series(g).map(pd.Series(g).value_counts()).to_numpy() >= 2
        y, X, g = y[keep], X[keep], g[keep]
        if len(y) < 3:
            return np.array([np.nan, np.nan])
        codes = pd.factorize(g)[0]
        n = codes.max() + 1
        cnt = np.bincount(codes, minlength=n)
        y = y - (np.bincount(codes, weights=y, minlength=n) / cnt)[codes]
        X = X - np.column_stack([(np.bincount(codes, weights=X[:, j], minlength=n) / cnt)[codes]
                                 for j in range(X.shape[1])])
    elif mode == "pooled":
        X = np.column_stack([np.ones(len(y)), X])
    else:
        raise ValueError(mode)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta[-2:]


def cluster_bootstrap(df: pd.DataFrame, mode: str, speed_ref: float, temp_ref: float,
                      n_boot: int, ci_level: float, seed: int):
    rng = np.random.default_rng(seed)
    cells = df["cell"].unique()
    groups = {c: g for c, g in df.groupby("cell")}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(cells, size=len(cells), replace=True)
        boot = pd.concat([groups[c].assign(cell=f"{c}#{i}") for i, c in enumerate(pick)], ignore_index=True)
        draws.append(_slopes(boot, mode, speed_ref, temp_ref))
    draws = np.array(draws)
    a = (1 - ci_level) / 2
    lo = np.nanquantile(draws, a, axis=0)
    hi = np.nanquantile(draws, 1 - a, axis=0)
    return lo, hi


def _overlap(a, b) -> bool:
    return max(a[0], b[0]) <= min(a[1], b[1])


def freeze_calibration(train_df: pd.DataFrame, speed_ref: float, temp_ref: float,
                       n_boot: int = 2000, ci_level: float = 0.95, seed: int = 0):
    """Estimate slopes on training cells only and return (FrozenCalibration, diagnostics).

    train_df needs columns: cell (str), level_db, speed, temp.
    Selection rule: use the within-cell fit unless the pooled slope interval
    overlaps the within-cell interval for both slopes, in which case the more
    efficient pooled fit is used. Both fits are reported.
    """
    need = {"cell", "level_db", "speed", "temp"}
    if not need.issubset(train_df.columns):
        raise KeyError(f"train_df needs columns {sorted(need)}")
    df = train_df.dropna(subset=list(need)).copy()
    df["cell"] = df["cell"].astype(str)

    fits = {}
    for mode in ("within_cell", "pooled"):
        beta = _slopes(df, mode, speed_ref, temp_ref)
        lo, hi = cluster_bootstrap(df, mode, speed_ref, temp_ref, n_boot, ci_level, seed)
        fits[mode] = {"slope_speed": float(beta[0]), "slope_temp": float(beta[1]),
                      "ci_speed": (float(lo[0]), float(hi[0])), "ci_temp": (float(lo[1]), float(hi[1]))}
    w, p = fits["within_cell"], fits["pooled"]
    same = _overlap(w["ci_speed"], p["ci_speed"]) and _overlap(w["ci_temp"], p["ci_temp"])
    mode = "pooled" if same else "within_cell"
    sel = fits[mode]
    cal = FrozenCalibration(mode=mode, slope_speed=sel["slope_speed"], slope_temp=sel["slope_temp"],
                            speed_ref=float(speed_ref), temp_ref=float(temp_ref),
                            ci_speed=sel["ci_speed"], ci_temp=sel["ci_temp"],
                            train_cells=tuple(sorted(df["cell"].unique())), n_train_rows=int(len(df)))
    return cal, {"fits": fits, "selected": mode}


def assert_cell_disjoint(cal: FrozenCalibration, eval_cells) -> None:
    """Call before cell-held-out or external evaluation."""
    overlap = set(map(str, eval_cells)) & set(cal.train_cells)
    if overlap:
        raise CalibrationLeakageError(f"Evaluation cells overlap calibration training cells: {sorted(overlap)[:5]}")
