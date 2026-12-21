"""Symmetric acoustic increment target: dOBSI = OBSI(t1) - OBSI(t0), both at the reference temperature.

Uses the same pair table, the same section-grouped outer folds (same seed), and the same
train-only calibration as run_experiments.py. Only the acoustic target changes. Persistence predicts zero change.
Output: results/delta_obsi_metrics.csv (acoustic rows only; the structural target is unchanged and reported elsewhere).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as rx  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
VARIANT = "energy_delta"


def main(root: Path = REPO) -> int:
    root = Path(root)
    rx.require_go(root)
    cfg = rx.load_yaml(root / "config" / "experiments.yaml")
    seed = int(cfg["seed"])
    res = root / "results"
    df, _ = rx.load_table(root / "data" / "processed" / "model_table.csv")
    cache = rx.CalibrationCache(500, 0.95, seed)
    cache.inner_boot = 100
    specs = rx.main_models(cfg)
    rows = []

    preds, ytrue, folds, _ = rx.nested_cv(df, specs, cache, cfg, seed, VARIANT)
    rows += rx.metric_rows("nested_cv", preds, ytrue, df["cell"].to_numpy(), cfg["bootstrap"]["n_boot"], seed)
    long = [pd.DataFrame({"model": m, "cell": df["cell"].to_numpy(), "fold": folds, "y_true": ytrue[:, 1], "y_pred": p[:, 1]})
            for m, p in preds.items()]
    pd.concat(long, ignore_index=True).to_csv(res / "delta_obsi_predictions.csv", index=False)

    out = pd.DataFrame(rows)
    out = out[out["target"] == "acoustic"].copy()
    out["target"] = "delta_obsi"
    out["sd_target"] = float(np.nan)
    out.loc[out["split"] == "nested_cv", "sd_target"] = float(np.std(ytrue[:, 1]))
    out.to_csv(res / "delta_obsi_metrics.csv", index=False)
    print("wrote", res / "delta_obsi_metrics.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
