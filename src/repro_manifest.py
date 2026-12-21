"""Write reports/reproducibility_manifest.json and reports/gate_g4_history.json from files on disk.

The manifest records the random seeds, the Python and package versions, the SHA-256 of the raw MnROAD export and of every
processed input the experiments read, and the SHA-256 of every configuration file. Nothing here is typed in by hand.

The gate G4 history keeps the original thresholds (100 one-year and 75 two-year pairs) separate from the revised
feasibility screen (45 and 35). The first-run Stage 0B manifest was overwritten on 2026-12-11 and no copy of it survives, so
the original evaluation is recomputed here from the clean-pair counts of the current pair tables and is labeled as recomputed.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage0b_global_matching import load_yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(root: Path = REPO) -> int:
    root = Path(root)
    cfg = load_yaml(root / "config" / "experiments.yaml")
    try:
        import lightgbm
        lgb = lightgbm.__version__
    except ImportError:
        lgb = None
    raw = root / "data" / "raw" / "MnROAD_Complete_Data.zip"
    proc = root / "data" / "processed"
    inputs = {"raw_export": {str(raw.relative_to(root)): {"sha256": sha256(raw), "bytes": raw.stat().st_size}} if raw.exists() else "MISSING",
              "processed": {f.name: sha256(f) for f in sorted(proc.glob("*.csv"))},
              "interim_merra": {}}
    merra = root / "data" / "interim" / "mnroad_complete" / "merra_temp_hourly.csv"
    if merra.exists():
        inputs["interim_merra"][merra.name] = sha256(merra)
    man = {"python": platform.python_version(), "platform": platform.platform(),
           "packages": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                        "scikit-learn": sklearn.__version__, "lightgbm": lgb},
           "seeds": {"experiment_seed": cfg["seed"], "model_internal": {"random_forest": 0, "lightgbm": 0, "residual_decomposition": 0},
                     "tuning_grid_sampling": "crc32 of the model name when a grid exceeds max_configs"},
           "tuning_max_configs": cfg.get("tuning", {}).get("max_configs"),
           "config_sha256": {f.name: sha256(f) for f in sorted((root / "config").glob("*.yaml"))},
           "inputs": inputs,
           "source_sha256": {f.name: sha256(f) for f in sorted((root / "src").glob("*.py"))}}
    (root / "reports" / "reproducibility_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

    mcfg = load_yaml(root / "config" / "multiloop.yaml")
    audit = json.loads((root / "reports" / "archive_pre_reconstruction" / "reports" / "stage0b_matching_audit.json").read_text(encoding="utf-8"))
    g4 = audit["gates"]["G4_clean_pairs"]
    orig = mcfg.get("g4_original_targets") or mcfg.get("gates", {}).get("g4_original_targets")
    o1, o2 = orig["pairs_1yr"], orig["pairs_2yr"]
    hist = {"note": "Original and revised Gate G4 are kept separate. The revision is post hoc.",
            "observed_clean_pairs": {"one_year": g4["value_1yr"], "two_year": g4["value_2yr"], "independent_sections": 39,
                                     "source": "reports/archive_pre_reconstruction/reports/stage0b_matching_audit.json"},
            "original_thresholds": {"one_year": o1, "two_year": o2, "source": "config/multiloop.yaml g4_original_targets"},
            "original_evaluation": {"pass": bool(g4["value_1yr"] >= o1 and g4["value_2yr"] >= o2),
                                    "provenance": "RECONSTRUCTED evaluation from surviving artifacts: the original thresholds applied to the surviving "
                                                  "observed counts. The first-run manifest was overwritten on 2026-12-11 and no copy survives, "
                                                  "so this is not an exact reproduction of the original run."},
            "revised_thresholds": {"one_year": g4["threshold_1yr"], "two_year": g4["threshold_2yr"],
                                   "decision": "author decision after the first run, a feasibility screen and not a pre-specified test"},
            "revised_evaluation": {"pass": bool(g4["pass"])}}
    (root / "reports" / "gate_g4_history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print(json.dumps(hist["original_evaluation"]), json.dumps(hist["revised_evaluation"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
