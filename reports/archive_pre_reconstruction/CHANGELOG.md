# Pre-reconstruction archive and change log

Archived on 2026-12-11 before any report or result was regenerated. The archive holds byte copies of `reports/`,
`results/`, `config/` and the manuscript (`main.tex`, `main.pdf`, `references.bib`, `tables/`) as they stood. `SHA256SUMS.txt` lists
the checksum of every archived file. Nothing in this folder was edited after it was written, apart from this change log.

## Order of events that the archive does not cover

Four source files were edited before this archive was taken. The reports and results were untouched at that point, and the
archive copies them as they were. The edits, in order:

1. `src/evaluate.py`: added a forward-chaining split helper. Removed later (see below).
2. `src/models.py`: `ResidualDecomposition` stored its out-of-fold predictions and gained `predict_parts`.
3. `src/run_experiments.py` and `src/run_delta_obsi.py`: a forward-chaining temporal holdout replaced the earlier within-section
   holdout. A run of this code was started and stopped before it wrote any result. No file under `results/` or `reports/` changed.

The earlier within-section holdout (last pair per section with a same-section embargo) let pairs of other sections that end on or
after the test target date enter training and calibration. In that design 27 of the 42 training pairs ended on a campaign day that
is also a test-target day. Its results (`results/temporal_metrics.csv`, the temporal columns of `results/delta_obsi_metrics.csv`
and the temporal figures and tables in the archived manuscript) are superseded and are not evidence.

## Gate G4

The original thresholds were 100 one-year and 75 two-year pairs. The first-run Stage 0B manifest was overwritten on 2026-12-11
and no copy survives, so `reports/gate_g4_history.json` recomputes the original evaluation from the observed counts and says so.
The revised thresholds of 45 and 35 are a post-hoc feasibility screen. They are never presented as the original protocol.

## Changed or added files and why

| File | Change | Reason |
|---|---|---|
| `config/experiments.yaml` | `tuning.max_configs` added. `temporal_holdout` replaced by the strict chronological design and its feasibility thresholds | equal tuning budget for every model, and the embargo protocol of Experiment 2 |
| `src/splits.py` | new | split construction, embargo derived from visit dates, Experiment 1 overlap assertions, Experiment 2 feasibility |
| `src/models.py` | out-of-fold fold ids and training indices stored, `predict_parts` added | observation-level provenance and stage diagnostics |
| `src/evaluate.py` | forward-chaining helper removed, `temporal_split` marked superseded | the earlier design leaked calendar information |
| `src/run_experiments.py` | capped tuning grid, split audit, Experiment 2 status in place of the temporal fit, OOF and stage export | the reconstruction |
| `src/run_delta_obsi.py` | temporal block removed | Experiment 2 is blocked |
| `src/run_audit.py` | new | paired section-level inference, stage metrics, temperature and information-set sensitivity, availability register |
| `src/repro_manifest.py` | new | reproducibility manifest and the G4 history |
| `src/make_tables.py`, `src/generate_figures.py` | temporal table and panel removed, new tables from the exported artifacts | zero manual transcription |
| `tests/test_reconstruction.py` | new | guards for the new guarantees |
| `reports/split_audit.json`, `reports/oof_and_test_audit.csv`, `reports/feature_availability_register.json`, `reports/reproducibility_manifest.json`, `reports/gate_g4_history.json` | new | machine-readable evidence |
| `manuscript/main.tex`, `manuscript/tables/*` | rewritten from the verified artifacts | last step, after the artifacts existed |

## Later changes, after the artifacts were verified

| File | Change | Reason |
|---|---|---|
| `tests/test_reconstruction.py` | Experiment 2 feasibility fixture given gaps between pairs, band-level fixtures for the temperature tests | the first fixtures chained pairs inside one visit window, which the strict embargo correctly treats as overlapping, and lacked band-level t1 columns |
| `src/make_tables.py` | temperature and information-set tables reshaped to one row per regime and target, shorter captions | the wide layouts shrank to an unreadable size |
| `manuscript/main.tex` | Abstract, Introduction, Sections 3.2, 3.5, 4.4, 4.5, 5.2, 5.3, 5.5, Results, Discussion, Conclusion, availability statement | reflect only the verified artifacts, and state that Experiment 2 is blocked |
| `README.md` | status section rewritten | matches the reconstruction outcome |

## Submission-readiness edits

| File | Change | Reason |
|---|---|---|
| `manuscript/main.tex` | "forecast" replaced by "prediction", related-work comparison table, G4 provenance wording, Experiment 2 feasibility-rule wording, sensitivity-analysis scope, FWD mapping caveat in Results and Discussion, generative-AI declaration removed on request | framing and disclosure |
| `manuscript/references.bib` | em-dash (`---`) in one title replaced by an en-dash | zero em-dash rule, the PDF rendered the dash |
| `src/repro_manifest.py`, `reports/gate_g4_history.json` | original G4 evaluation labelled a reconstructed evaluation | the first-run manifest was overwritten |
| `src/make_tables.py`, `manuscript/tables/table3_gates.tex`, `table8_delta_obsi.tex` | caption wording only | same |
| `src/make_docx.py` | new | builds `manuscript/main.docx` from `main.tex` |

## FWD provenance update

| File | Change | Reason |
|---|---|---|
| `src/fwd_units_audit.py` | new | audits the four `UNITS` codes separately over every FWD row, exports the database's own dictionary rows |
| `reports/fwd_remap_validation.json` | rewritten, earlier stratified-sample checks kept under `stratified_sample_checks` | the first validation sampled by layer and date, not by `UNITS` code |
| `manuscript/references.bib` | two MnDOT entries added (FWD testing guide, 2006 database guide) | provenance of the sensor geometry and the metadata tables |
| `manuscript/main.tex` | FWD paragraph in Section 3.2 rewritten, caveat wording aligned in the Abstract, Introduction, Section 6.1, Section 7, Section 8, availability statement | the remapping is inferred per code group and unconfirmed |
`data/processed/model_table.csv` was not touched (SHA-256 `e41dba65...ed80a` before and after).

## Matched-pair FWD code provenance trace (2026-12-11)

Read-only. `data/processed/model_table.csv` and all seven `.accdb` files have identical SHA-256 before and after (recorded in `reports/fwd_remap_validation.json` under `matched_pair_provenance`; model_table `e41dba65...ed80a`).

- `src/fwd_matched_provenance.py` (new, version 1.0): traces the 190 endpoints (95 pairs, 127 unique visits) to raw FWD rows. The interim exports keep no UNITS code or drop identifier, so each visit was reproduced by re-applying the pipeline's recorded filters to the raw rows with the same SECTION_ID and date, and accepted only when the reproduced n_drops and D0 equal the stored values. No plausibility inference is used.
- Result: 190 of 190 endpoints TRACED, each from one raw group, all UNITS = Metric. Visit level 127 of 127 Metric. Pair level 95 of 95 (Metric, Metric). No mixed-code endpoint, no ambiguous or untraceable endpoint. `passed_analysis_filters` is TRUE for all 95 pairs because the filters were reproduced.
- `reports/matched_pair_fwd_provenance.csv` (new): one row per pair with the requested endpoint columns.
- `reports/fwd_remap_validation.json`: new key `matched_pair_provenance` (script version, UTC timestamp, hashes, join cardinality, three UNITS breakdowns, five-category offset diagnostic reconciling to 1,095,278 / 213,062 / 604,670 / 48 rows). All earlier keys are kept.
- `manuscript/main.tex`: Section 3.2 FWD paragraph rewritten with the requested base wording, the exhaustive offset counts, the trace result and the closing sentence. Short aligned notes in the abstract, Section 1 and the Section 7 limitation. No numbers, tables, figures or model outputs changed.
- `manuscript/main.pdf` and `manuscript/main.docx` rebuilt.

## Campaign-held-out and covariate-only coupling audits (2026-12-20)
- Added src/run_campaign_audit.py, tests/test_campaign_audit.py, and results/campaign_loco_*.csv/json, results/covariate_coupling_*.csv.
- make_tables.py writes table_covariate_coupling.tex and table_campaign_loco.tex from those results.
- main.tex: ten campaign days corrected to nine dates for the 95 pairs; mechanism claim now backed by the covariate-only coupling run; calibration RMSE comparison removed; paired-test wording and bootstrap-draw disclosure corrected; new Results subsection on the campaign-held-out audit.
- No existing result file, model fit or processed data changed. model_table.csv SHA-256 unchanged.
