# pavement-spectral-structural

Reproducible pipeline and manuscript for *Empirical Benchmarking and Confounding Audit of Spectral-Structural Residual Decomposition for Joint Pavement Stiffness and Tire-Pavement Noise Prediction*.

The study is predictive only. Its main result is negative: a two-stage spectral-structural residual decomposition does not improve on ridge regression on the public MnROAD cohort.

## Current status

`STATUS: GO` (Stage 0B, MnROAD multi-loop, cross-pavement-class gate; see `reports/stage0b_matching_audit.md`). G4 was revised post hoc from (100, 75) to (45, 35) clean 1-year and 2-year pairs after a first run found 52 and 43. `reports/gate_g4_history.json` keeps the original (failed) and revised evaluations apart. Pairs come from 39 sections, triples from 106.

The leakage-free reconstruction is complete. Findings, all from exported artifacts:

- Experiment 1 (5 outer and 3 inner section-grouped folds) has zero shared sections and zero shared visits at every boundary (`reports/split_audit.json`).
- Experiment 2 (within-section chronological holdout with a data-derived embargo) is BLOCKED. No test pair keeps usable chronological inner folds. The earlier temporal results leaked and are withdrawn; the archive is in `reports/archive_pre_reconstruction/`.
- The residual decomposition does not improve on ridge (`results/paired_tests.csv`). The finding holds under seven temperature calibrations and with ex-ante covariates (`results/temperature_sensitivity*.csv`, `results/information_set*.csv`).
- Random forest and LightGBM were not rerun in the temperature and information-set audits.

Open caveats (none of them is resolved by this repository): the cohort is 95 pairs from 39 sections and every matched OBSI visit falls on one of nine campaign dates; the chronological holdout is blocked, so out-of-time generalization is not evaluated; the FWD column remap is inferred and not confirmed by MnDOT (all 95 pairs trace to rows coded Metric); the OBSI speed and A-weighting rest on the protocol, not a stored field; temperature calibration rests on 10 campaign days (the pooled and within-section slopes differ in sign). Tables, figures and the manuscript are generated from the artifacts (`src/run_experiments.py`, `src/run_delta_obsi.py`, `src/run_audit.py`, `src/repro_manifest.py`, `src/make_tables.py`, `src/generate_figures.py`).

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

## Gates

Thresholds live in `config/multiloop.yaml`. G1 to G3 were set before matched outputs were inspected. G4 was revised after the first run, as stated below. `config/matching.yaml` and `config/multistate.yaml` belong to the earlier state-based design and are kept only for their tests.

- G1 coverage: at least 1 state, 2 loops (Mainline, Low Volume Road) and 2 pavement families (flexible, rigid), each with at least 10 matched sections.
- G2 matched FWD, OBSI and van-macrotexture triples: at least 150.
- G3 independent sections: at least 30.
- G4 maintenance-clean pairs: at least 45 one-year and 35 two-year pairs. This is a post-hoc feasibility screen. The original targets were 100 and 75. The first run found 52 and 43 pairs. The original evaluation is recomputed, not an exact copy, because the first-run manifest was overwritten (`reports/gate_g4_history.json`).

Admissibility filters (SRTT tire, complete 250 to 5000 Hz band set, no composite-section or grinding-pattern OBSI rows, surface-layer FWD at the OBSI wheelpath with a readable first-sensor deflection) and the maintenance event rule are in the same file. Splits are section-grouped, with leave-one-loop-out and leave-one-family-out checks.

## Reproducing the results

Raw, interim and processed data are not redistributed (`data/raw/`, `data/interim/` and `data/processed/` are git-ignored). Download the MnROAD InfoPave complete export first. Then run, in this order (Windows and pyodbc are needed for the first step):

```
pip install -r requirements.txt
python src/mnroad_extract.py          # Access databases to CSV in data/interim/mnroad_complete
python src/mnroad_inventory.py        # exact headers into reports/raw_header_inventory.md
python src/stage0b_mnroad_gate.py     # gates G1 to G4, writes reports/stage0b_status.json
python src/build_model_table.py       # data/processed/model_table.csv (runs only after GO)
python src/run_experiments.py         # Experiment 1 nested CV, transfer splits; Experiment 2 reports BLOCKED
python src/run_delta_obsi.py          # symmetric acoustic increment target
python src/run_audit.py               # paired tests, stage metrics, temperature and information-set audits
python src/run_campaign_audit.py      # campaign-day confounding audit
python src/fwd_units_audit.py         # per-UNITS-code FWD validation
python src/fwd_matched_provenance.py  # UNITS code of the endpoints of the matched pairs
python src/repro_manifest.py          # seeds, versions, SHA-256 of inputs, G4 history
python src/make_tables.py             # tables from results/
python src/generate_figures.py        # figures from results/
python src/make_docx.py               # DOCX copy of the manuscript
```

Exported results, reports and the manuscript PDF are committed, so the numbers can be checked without the raw data. The 83 tests (`python -m pytest -q`) use tiny hand-made fixtures and do not need the raw data.

## Layout

```
config/    multiloop.yaml (current design); matching and multistate (earlier design, kept for tests)
src/       matching and gates, build_model_table, calibration_freeze, models, splits, run_* experiments and audits, make_tables, generate_figures
tests/     identifier, matching, maintenance, calibration leakage, physical features, pipeline guards
reports/   gate status, split audit, G4 history, FWD validation, reproducibility manifest
results/   metrics, paired tests and audit outputs
manuscript/ main.tex, main.pdf, main.docx, references.bib, tables, figures
```

## License and citation

MIT. See `LICENSE` and `CITATION.cff`.
