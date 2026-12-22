# AUDIT 03: scientific contribution and novelty

Scope: Phase 3 only. No manuscript, data, code, figure or result was changed. No commits or pushes. This file is the only addition.
All numbers below are taken from the exported results already verified in Phase 1 (`results/*.csv`).
Status labels: VERIFIED, PARTIALLY VERIFIED, UNVERIFIED, NOT ESTABLISHED, NOT AVAILABLE, REQUIRES AUTHOR CONFIRMATION.

## 1. Executive assessment

The research does not demonstrate a predictive or mechanistic contribution. It does demonstrate a methodological and empirical one: a leakage-controlled protocol for paired FWD, OBSI and texture records, and a confounding audit that shows why an apparent coupling gain is not evidence of stiffness-to-noise information. That contribution is real, modest in scope, and supported by exported evidence. It is potentially publishable in IJPE if the paper is reframed around the audit, and it is insufficiently demonstrated if the paper is read as a proposal of a decomposition method.

Classification (explicit evidence in sections 3 to 9):
- Decomposition as a method: **insufficiently demonstrated**.
- Joint structural-acoustic characterization: **insufficiently demonstrated** (hypothesized, tested, null).
- Leakage-resistant benchmarking and confounding audit: **potentially publishable with reframing**.
- Overall: **potentially publishable with reframing**, conditional on the author accepting a lower-claim identity.

## 2. Existing contribution (what the repository actually delivers)

1. A screening and matching protocol for MnROAD InfoPave: 234 triples in 106 sections, 95 maintenance-clean pairs in 39 sections, with fail-fast gates and a documented post hoc revision of G4 (VERIFIED: `reports/gate_g4_history.json`, `reports/stage0b_matching_audit.json`).
2. A leakage-controlled evaluation: section-grouped 5x3 nested CV with zero section and shared-visit overlap (VERIFIED: `reports/split_audit.json`), train-only temperature calibration and scalers, equal tuning cap of 12 configurations, cross-fitted OOF residuals, and refit base learners for test prediction.
3. Evidence that an earlier chronological holdout leaked and was withdrawn, and that the corrected version has no feasible folds (VERIFIED: `results/temporal_status.json`).
4. Results: the decomposition equals ridge on OBSI (0.657 against 0.652 dBA) and is slightly worse on stiffness (0.295 against 0.278). The decomposition's acoustic gain over its own spectral-only base (0.950 to 0.657 dBA) is reproduced by a covariate-only coupling (0.650 dBA) and absent when coupling uses basin indices alone (0.865 dBA). The conclusion survives seven temperature regimes and an ex-ante information set (VERIFIED, with the reduced model coverage disclosed in the manuscript).
5. A leave-one-campaign-out audit: ridge OBSI skill over persistence falls from 0.55 in section CV to 0.38 on unseen campaigns (VERIFIED, one partition, sections not held out).
6. A documented FWD field-layout inference with per-code physical checks and a read-only trace of the 95 pairs to `Metric` rows (VERIFIED as description; the mapping itself REQUIRES AUTHOR CONFIRMATION).

## 3. Pathway-by-pathway assessment

| # | Pathway | Demonstrated or hypothesized | Evidence |
|---|---|---|---|
| 1 | Structural-acoustic pavement characterization | Hypothesized, not demonstrated | Basin-only coupling does not help OBSI (0.865 against 0.875 dBA uncoupled) and does not help stiffness. Any stiffness-to-noise association is not detected; the data cannot rule one out. Mechanistic language is excluded by design. |
| 2 | Spectral-structural residual decomposition | Tested and not supported | Equals ridge on OBSI, worse on stiffness, worse than ridge under ex-ante inputs (+0.070 dBA, CI 0.006 to 0.134, Holm 0.114). The gain over the uncoupled model comes from age, traffic, season and temperature. |
| 3 | Joint prediction of stiffness and acoustic evolution | Tested and not supported as a benefit of joint modelling | Ridge fitted separately to each target performs as well as the joint structure. Out-of-time skill NOT ESTABLISHED. |
| 4 | Leakage-resistant empirical benchmarking | Demonstrated as a protocol, with a documented near-miss | Split audit, withdrawn leaking holdout, equal tuning budgets, paired section-level inference. Novelty is incremental (see section 5). |
| 5 | Identification of limitations and confounding | Best demonstrated pathway | Covariate-only reproduction of the gain; campaign-date confounding (nine dates); pooled and within-section temperature slopes of opposite sign; skill loss on unseen campaigns; G4 sensitivity disclosed. |

## 4. Demonstrated novelty

Claims the evidence supports:
- A worked example that a coupling gain in a two-stage model can come entirely from non-basin covariates, shown by an ablation with basin-only and covariate-only coupling under identical folds. This is a clear, checkable, transferable result.
- A concrete quantification of how much cross-validated skill falls when whole OBSI campaigns are held out (0.55 to 0.38 for ridge on OBSI).
- A transparent record of how a chronological holdout on this kind of data can silently leak, and why corrected folds do not exist for this cohort.
- A provenance-complete cohort definition for paired FWD, OBSI and texture on MnROAD, with the post hoc gate revision disclosed.

## 5. Unsupported novelty claims and prior art

Do not claim:
- "Novel decomposition." The decomposition is cross-fitted stacking: base learners, out-of-fold residuals, and a second-stage corrector fitted on those residuals, with test predictions from refitted base learners. This is standard stacking and residual-learning practice (A. Methodological novelty below). Its only specific feature is that each corrector uses the other domain's inputs and predictions. That is a design choice, not a new method.
- Superiority, or even parity-with-added-value, over ridge. Parity on OBSI and inferiority on stiffness is the result.
- A causal or mechanistic stiffness-to-noise link.
- Out-of-time or future-campaign prediction (NOT ESTABLISHED).
- "First" paired FWD and OBSI study. NOT ESTABLISHED either way; the searches found none, which is an absence in my search only.
- Novelty of leakage-aware validation in general. Related work exists: a 2026 data entry on leakage in machine-learning modelling of LTPP sections and a 2025 benchmark of data-driven pavement performance forecasting on LTPP (both surfaced by search; peer-review status and content PARTIALLY VERIFIED, not read in full). The novelty here is domain-specific: paired FWD, OBSI and texture on MnROAD with a confounding audit.

## 6. Comparison with established approaches (existing results only)

| Model | OBSI RMSE (dBA) | Stiffness RMSE | Note |
|---|---|---|---|
| Persistence | 1.451 | 0.411 | Reference. |
| Train mean | 1.779 | 0.384 | |
| Ridge | 0.652 | 0.278 | Best or tied best linear model. |
| Elastic net | 0.652 | 0.276 | Same as ridge. |
| Random forest | 0.767 | 0.250 | Best on stiffness point estimate, wider intervals. |
| LightGBM | 0.756 | 0.264 | |
| Residual decomposition | 0.657 | 0.295 | Not better than ridge; paired tests find no difference on OBSI and a Holm-adjusted section MSE difference of 0.247 against ridge on stiffness (not significant). |

Observation (VERIFIED): random forest has the lowest stiffness RMSE (0.250) but its interval overlaps ridge and the decomposition. No claim of ranking is warranted. Conventional pavement deterioration baselines (for example, mechanistic-empirical or simple age-based models) were not run and are not recommended as additions in this phase.

A. Methodological novelty: the decomposition is conceptually and mathematically standard cross-fitted stacking. The manuscript's own description matches this. It is not distinct from existing residual-modelling practice in a way a methods reviewer would credit.

## 7. Structural engineering significance

- The paper shows that deflection-basin indices from this FWD cohort add no detectable information about next-visit acoustic level beyond age, traffic, season and temperature. That is a negative but informative statement for people who might hope FWD can stand in for acoustic condition.
- On stiffness, the cohort supports the usual finding that persistence is a weak baseline and simple regression with age, traffic, season and temperature does much better.
- Limits: every stiffness figure is conditional on an inferred FWD layout (REQUIRES AUTHOR CONFIRMATION), uses a grid air-temperature proxy, and cannot show out-of-time prediction.
- Significance rating: low to moderate; informative as a caution, not as a design or management tool.

## 8. Acoustic engineering significance

- OBSI level is predicted to about 0.65 dBA RMSE by ridge from age, traffic, season, temperature and band-group levels at t0. That number is mainly a persistence-plus-trend result on nine campaign dates, and it degrades on unseen campaigns (skill 0.38).
- The band-group and macrotexture inputs add little. The paper's own cross-instrument texture comparison shows van macrotexture and circular-meter MPD are not interchangeable (r 0.85, limits of agreement -0.86 to +0.96 mm).
- The documentation gaps (OBSI speed and weighting not stored fields; no FWD or pavement temperature) are practically useful findings about what a public dataset needs to support joint analysis.
- Significance rating: low to moderate.

## 9. Methodological significance

- The strongest asset. The paper demonstrates, with exported fold manifests, how to keep calibration, scalers, tuning and OOF generation inside training partitions for paired multi-sensor pavement data, how to resample at section level, and how a chronological holdout fails when visit dates do not allow embargoed folds.
- Weaknesses a methods reviewer will name: single partition and seed; 95 pairs; some audits cover only ridge, elastic net and the decomposition; the Experiment 2 feasibility thresholds were set after inspection.
- Rating: moderate and the most defensible contribution.

## 10. IJPE suitability

Verified evidence:
- IJPE scope text (retrieved earlier): pavement structures, analytical and computational techniques, mechanics, material characterization, NDT, design, construction and rehabilitation (PARTIALLY VERIFIED; snippet truncated).
- IJPE has published tire-pavement noise work that uses OBSI: *In-door laboratory high-speed testing of tire-pavement noise*, IJPE vol. 23 no. 2 (VERIFIED by the Taylor & Francis abstract page, DOI 10.1080/10298436.2020.1745207). A second item, a FEM-BEM study of tyre-pavement noise on porous asphalt with textures, is listed as IJPE 2019 vol. 20 no. 9 (PARTIALLY VERIFIED, from a ResearchGate listing and abstract snippet only).
- Therefore noise research is not outside IJPE scope. That corrects the "NOT ESTABLISHED" status in Phase 2 for the acoustic half: acoustic topics are PARTIALLY VERIFIED as in scope.

Not verified:
- Any IJPE article that couples FWD stiffness with OBSI noise, or that is a data-driven audit or negative-result paper on MnROAD (NOT ESTABLISHED; searches found none).
- Current editorial appetite for machine-learning benchmarking papers on small cohorts (UNVERIFIED).
- Whether IJPE's review process values negative or audit-type articles (NOT AVAILABLE).

Assessment: topic fit is plausible. Fit of the contribution type (audit and protocol rather than method or mechanistic study) is the open question, and I cannot resolve it from retrieved evidence.

## 11. Alternative research positioning

| Identity | Supported by existing evidence? | Strength | Risk |
|---|---|---|---|
| A. Pavement structural prediction contribution | Weak. Stiffness is predicted no better than ridge, and the FWD mapping is unconfirmed. | Low | R3 mapping, no out-of-time evidence. |
| B. Pavement surface/acoustic performance contribution | Weak to moderate. OBSI level prediction works within campaigns, fails more on new campaigns. | Low to moderate | Nine campaign dates, texture instrument mismatch. |
| C. Joint structural-acoustic modelling contribution | Not supported. Joint structure gives no gain. | Low | Direct conflict with the null result. |
| D. Empirical benchmarking and methodological audit | Supported. | Moderate | Contribution-type fit with the journal, small n. |

Recommended identity: **D, with a structural-versus-acoustic question as the engineering hook** ("does FWD basin information carry anything about acoustic evolution beyond routine covariates").

Title direction (not a rewrite; one candidate form):
"Do deflection-basin indices add information to tire-pavement noise prediction? A leakage-controlled audit of paired FWD and OBSI records on MnROAD."
This states the engineering question, signals an audit, keeps "prediction" and avoids "forecasting", and does not advertise the decomposition as a contribution. The decomposition stays in the paper as the tested coupling design.

## 12. Recommended scientific contribution statement

Draft for author review (not yet placed in the manuscript):
"We screened public MnROAD records for paired FWD, OBSI and texture observations on maintenance-free sections and built a leakage-controlled benchmark of 95 longitudinal pairs from 39 sections. Within this cohort, coupling a structural and an acoustic prediction through a two-stage residual design does not improve on ridge regression, and the apparent acoustic gain of the coupled model is reproduced by non-basin covariates alone. Because all OBSI visits fall on nine campaign dates and chronological validation is not feasible, the results describe within-cohort predictive structure, not future-campaign performance or any stiffness-to-noise mechanism. We report the screening gates, the post hoc revision of one gate, and the measurement-documentation gaps that limit joint FWD and OBSI analysis."

## 13. Critical weaknesses that cannot be resolved with existing evidence

1. Unconfirmed FWD column mapping and `UNITS` semantics (needs MnDOT or an authoritative dictionary).
2. Nine campaign dates, so campaign, season and age are not separable (needs more OBSI days).
3. No chronological or future-campaign validation (needs more visits per section on more dates).
4. Cohort of 95 pairs from 39 sections with dependent pairs (needs a larger paired cohort).
5. No pavement or site temperature at FWD tests (needs external site records).
6. IJPE-specific limits, template, fee, AI-disclosure policy and precedent for audit-type papers (needs the author to supply the Instructions for Authors and read recent issues).

## 14. Final recommendation

- Do not present the decomposition as the contribution. It is a tested design that did not outperform ridge.
- Present the paper as an empirical benchmarking and confounding audit of paired FWD and OBSI records, with the structural question as the engineering hook, and the protocol and measurement-documentation gaps as practical outputs.
- Classification: **potentially publishable with reframing**. Evidence: pathways 4 and 5 are demonstrated by exported artifacts; pathways 1 to 3 are tested and null; acoustic topics have IJPE precedent (VERIFIED for at least one OBSI paper); no IJPE precedent for a joint FWD and OBSI audit was found.
- Remaining risk: a pavement-engineering editor may judge an audit on 95 pairs as too narrow for the journal, regardless of framing. That judgment cannot be tested from here.

Stopped after Phase 3 as instructed.

## Sources used in this phase
- IJPE in-door high-speed tire-pavement noise testing (vol. 23 no. 2): https://www.tandfonline.com/doi/abs/10.1080/10298436.2020.1745207
- IJPE aims and scope: https://www.tandfonline.com/journals/gpav20/about-this-journal
- Leakage in ML modelling of LTPP sections (data entry, not read in full): https://data.mendeley.com/datasets/8v8sn92bc2
- FEM-BEM tyre-pavement noise on porous asphalt (listing only): https://www.researchgate.net/publication/320429940_FEM-BEM_analysis_of_tyre-pavement_noise_on_porous_asphalt_surfaces_with_different_textures
