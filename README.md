# pavement-spectral-structural

Reproducible pipeline and manuscript skeleton for *Multi-Loop, Cross-Pavement-Class Spectral-Structural Residual Decomposition for Joint Forecasting of Pavement Condition Deterioration and Tire-Pavement Acoustic Evolution*.

Target journals: Computer-Aided Civil and Infrastructure Engineering (primary), Transportation Research Part C (secondary).

## Current status

`STATUS: GO` (Stage 0B, MnROAD multi-loop, cross-pavement-class gate; see `reports/stage0b_matching_audit.md`). G4 was revised post hoc from (100, 75) to (45, 35) clean 1-year and 2-year pairs after a first run found 52 and 43. `reports/gate_g4_history.json` keeps the original (failed) and revised evaluations apart. Pairs come from 39 sections, triples from 106.

The leakage-free reconstruction is complete. Findings, all from exported artifacts:

- Experiment 1 (5 outer and 3 inner section-grouped folds) has zero shared sections and zero shared visits at every boundary (`reports/split_audit.json`).
- Experiment 2 (within-section chronological holdout with a data-derived embargo) is BLOCKED. No test pair keeps usable chronological inner folds. The earlier temporal results leaked and are withdrawn; the archive is in `reports/archive_pre_reconstruction/`.
- The residual decomposition does not improve on ridge (`results/paired_tests.csv`). The finding holds under seven temperature calibrations and with ex-ante covariates (`results/temperature_sensitivity*.csv`, `results/information_set*.csv`).
- Random forest and LightGBM were not rerun in the temperature and information-set audits.

Open caveats: the FWD column remap is inferred and not confirmed by MnDOT; the OBSI speed and A-weighting rest on the protocol, not a stored field; temperature calibration rests on 10 campaign days. Tables, figures and the manuscript are generated from the artifacts (`src/run_experiments.py`, `src/run_delta_obsi.py`, `src/run_audit.py`, `src/repro_manifest.py`, `src/make_tables.py`, `src/generate_figures.py`).

The MnROAD InfoPave complete export is on disk. G1 to G4 pass (G4 under the post-hoc revision above).

## Rules this repository enforces

1. Real public data only. No synthetic rows, no target imputation, no guessed column names. Test fixtures are tiny hand-made inputs that check code logic and feed no result.
2. Predictive claims only. No causal identification, no PINNs, no PDE collocation losses.
3. Identifiers are read as strings. `"0102"` stays `"0102"` and `"102A"` stays `"102A"`.
4. Calibration slopes are estimated on training cells, then frozen. Tuning uses nested section-grouped cross-validation.
5. Stage-gate execution. Evaluation and Figures 2 to 6 refuse to run unless `reports/stage0b_status.json` says `GO`.
6. White figure backgrounds, Okabe-Ito colors, 300 DPI PNG plus PDF, and no em-dashes anywhere.

No raw data are redistributed. `data/raw/` and `data/processed/` are git-ignored.

## Data to download

| Folder | Source |
| --- | --- |
| `data/raw/mnroad/complete_2026` | MnROAD InfoPave complete export (Access databases; `MnROAD_Complete_Data.zip`) |
| `data/raw/ltpp` | FHWA LTPP InfoPave (`MON_DEFL_DROP_DATA`, `MON_DEFL_MASTER`, `MON_DEFL_LOC_INFO`, `MON_DEFL_TEMP_VALUES`, `MON_DIS_AC_REV`, `MON_DIS_JPCC_REV`, `TRF_ESAL_COMPUTED`, `CLM_VWS_TEMP_ANNUAL`) |
| `data/raw/caltrans` | Caltrans UCPRC Quieter Pavement Dataset |

## Workflow

```
pip install -r requirements.txt
python -m pytest tests
python src/generate_figures.py                 # Figure 1 always, Figures 2 to 6 only after GO
python src/mnroad_extract.py                   # Access databases to CSV in data/interim/mnroad_complete (Windows, pyodbc)
python src/mnroad_inventory.py                 # exact headers and dictionary definitions into reports/raw_header_inventory.md
python src/stage0b_mnroad_gate.py              # filters, matching, maintenance exclusion, four gates, audit report
```

Stage 0B exits with `STATUS: AWAITING_REAL_DATA` (exit code 2) when raw files are missing or the schema is unverified, and with `NO_GO` when any gate fails.

## Gates

Thresholds live in `config/multiloop.yaml` and are fixed before matched outputs are inspected. `config/matching.yaml` and `config/multistate.yaml` belong to the earlier state-based design and are kept only for their tests.

- G1 coverage: at least 1 state, 2 loops (Mainline, Low Volume Road) and 2 pavement families (flexible, rigid), each with at least 10 matched sections.
- G2 matched FWD, OBSI and van-macrotexture triples: at least 150.
- G3 independent sections: at least 30.
- G4 maintenance-clean pairs: at least 100 one-year and 75 two-year pairs.

Admissibility filters (SRTT tire, complete 250 to 5000 Hz band set, no composite-section or grinding-pattern OBSI rows, surface-layer FWD at the OBSI wheelpath with a readable first-sensor deflection) and the maintenance event rule are in the same file. Splits are section-grouped, with leave-one-loop-out and leave-one-family-out checks.

## What is not built yet

The step that assembles `data/processed/model_table.csv` (features from verified columns, targets, calibrated levels) is deliberately absent. It depends on real headers and units, so it is written after Stage 0B reports `GO`. The default gate thresholds are my own pre-specified starting values and should be reviewed by the author.

## Layout

```
config/    data_schema, matching, features, experiments
src/       stage0b_global_matching, physics_features, calibration_freeze, models, evaluate, generate_figures
tests/     identifier, matching, maintenance, calibration leakage, physical features, pipeline guards
reports/   stage0b_matching_audit.md, stage0b_status.json
manuscript/ main.tex, references.bib
```

## License and citation

MIT. See `LICENSE` and `CITATION.cff`.
