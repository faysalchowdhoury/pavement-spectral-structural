# AUDIT 02: IJPE editorial rejection audit

Scope: Phase 2 only. Nothing existing was modified. This file is the only addition.
Manuscript audited: *Empirical Benchmarking and Confounding Audit of Spectral-Structural Residual Decomposition for Joint Pavement Stiffness and Tire-Pavement Noise Prediction* (`manuscript/main.pdf`, 38 pages, about 15,000 words including table and figure text, 53 references, 9 figures, 17 table files).

Status labels: VERIFIED, PARTIALLY VERIFIED, UNVERIFIED, NOT ESTABLISHED, NOT AVAILABLE, REQUIRES AUTHOR CONFIRMATION.

## 1. What is and is not verified about the journal

| Item | Status | Evidence or gap |
|---|---|---|
| Journal identity (International Journal of Pavement Engineering, Taylor & Francis, code gpav20) | VERIFIED | Taylor & Francis aims-and-scope page, retrieved by search. |
| Scope statement | PARTIALLY VERIFIED | The search snippet reads: research and development in pavement structures, advanced analytical and computational techniques, pavement mechanics, material characterization, non-destructive testing, novel design approaches, construction and rehabilitation. The snippet was truncated, so the full text is unread. |
| Triple-anonymized peer review | VERIFIED | Same page. |
| Tire-pavement noise or acoustics in scope | NOT ESTABLISHED | Not named in the retrieved snippet. This matters (see R2). |
| Machine learning explicitly in scope | NOT ESTABLISHED | Not named in the retrieved snippet. The sister journal Road Materials and Pavement Design does name it. |
| Word, page, abstract, figure, table or reference limits | NOT AVAILABLE | The Instructions for Authors page is blocked to automated access (bot challenge). No limit is assumed here. |
| Reference style, template, font, spelling convention | NOT AVAILABLE | Same reason. |
| Open-access fee, submission fee | NOT AVAILABLE | Same reason. |
| Any IJPE article that couples FWD stiffness with OBSI noise | NOT ESTABLISHED | Two searches found none. This is an absence in my search, not proof that none exists. |

Third-party recommendations that are NOT journal requirements and must not be cited as such: a 25-page ceiling, a 200-word abstract, 3 to 6 keywords, Times New Roman 12 pt, British spelling. They appeared in the master prompt as working targets only.

Consequence: every statement below about "IJPE expects" is a judgment about what a pavement-engineering journal of this type usually expects, not a verified IJPE rule.

## 2. Evaluation against actual IJPE publications

UNVERIFIED. I could not retrieve a set of recent IJPE articles to compare against. What I can say:
- The retrieved scope centres on pavement structures, mechanics, NDT and design. The structural half of this paper (FWD stiffness, basin indices) sits inside that scope.
- The acoustic half (OBSI, band spectra, macrotexture) is adjacent. Without a recent IJPE precedent for noise papers, this is a fit risk rather than a confirmed mismatch.
- Before submission the author should read the last two to three years of IJPE tables of contents and note (a) how many papers use grouped cross-validation, (b) whether any are negative-result or audit papers, (c) typical length. That check requires open web access I do not have.

## 3. Section-by-section assessment

### 3.1 Title and abstract
- Title: accurate and no longer overclaims ("Prediction", "Benchmarking", "Confounding Audit"). It is long (24 words) and carries three framings at once. MODERATE.
- Abstract: about 300 words. It states the null result first, which is honest. It is dense with caveats (campaign dates, withdrawn holdout, G4, FWD mapping) and ends without an engineering takeaway. An editor reading only the abstract sees a paper whose headline is "our method does not work and the data are thin". MAJOR for desk-screening, because the abstract does not say what a pavement engineer gains.
- The abstract also uses a macro-driven placeholder style for counts; confirm the compiled PDF shows the numbers (it does).

### 3.2 Introduction
- Motivation (separate monitoring programs for stiffness and noise) is reasonable.
- The research gap is stated as "no joint dataset or test of coupling". That is a data-availability gap, not an engineering-knowledge gap. MAJOR.
- Contributions list leads with the null result. Honest, but an IJPE editor may read it as "no contribution" unless the engineering value of the protocol is argued.

### 3.3 Literature review
- 53 references, three thematic subsections, one comparison table with a stated caveat that it is not a systematic review.
- Reference-by-reference verification of DOIs and claims is Phase 7 and is NOT YET DONE here. Status of the bibliography: UNVERIFIED in this phase.
- Recent IJPE and Road Materials and Pavement Design literature on ML for FWD and pavement prediction is thin in the list. Risk that a reviewer names missing prior work. MODERATE.

### 3.4 Materials and methods
- Data provenance is unusually well documented (VERIFIED: split audit, G4 history, FWD remap validation, matched-pair trace).
- Weak points:
  - FWD column remap is inferred, not confirmed (REQUIRES AUTHOR CONFIRMATION, see R3).
  - Maintenance rules are author-chosen.
  - Temperature is a MERRA-2 grid proxy and FWD pavement temperature is missing.
  - OBSI speed and A-weighting come from protocol, not stored fields.
  - G4 thresholds were lowered after a first run (post hoc).
- Length: Section 3 (cohort and matching) is about 1,800 words, longer than Related Work. It reads as an audit appendix inside the main text.

### 3.5 Results and discussion
- Results are about 3,800 words, a quarter of the paper, and include material that supports the main message only indirectly (campaign-held-out audit, information-set comparison, temperature-regime table, transfer splits, texture instrument comparison, band residuals).
- Statistics are careful (section-clustered bootstrap, Holm correction, both pair-weighted and section-balanced estimands). Reported numbers match the exported CSVs (VERIFIED in Phase 1).
- The discussion states what cannot be concluded. The engineering-implications content is thin.

### 3.6 Conclusions
- Honest and short (185 words). Supported by results. Ends on benchmarking protocol and negative finding. No overclaim found.

## 4. Rejection risks

### CRITICAL (likely rejection without correction)

**R1. The central proposed method does not beat a simple baseline, and the paper's contribution is therefore a negative result on thin data.**
Evidence (VERIFIED): OBSI RMSE 0.657 dBA (decomposition) against 0.652 (ridge); stiffness 0.295 against 0.278 (ridge); paired tests find no gain; stiffness stage 2 shows a nominally significant MSE test (Holm 0.044) with no MAE support (0.503). Under ex-ante inputs the decomposition is worse than ridge on OBSI by 0.070 dBA (CI 0.006 to 0.134, Holm 0.114).
Why it is critical: many engineering journals expect a demonstrated advance, a validated insight, or a dataset others can reuse. A reviewer may judge a null result on 95 pairs as insufficient novelty or significance, regardless of rigour.
Can existing evidence fix it? Partly. The framing can move from "method" to "protocol and audit", which the manuscript already does. It cannot create a positive result and must not try.

**R2. Scope and audience fit is not established for the acoustic half.**
Verified IJPE scope text names structures, mechanics, NDT and design. Tire-pavement noise is not named in the retrieved text. A structural-engineering editor may route the paper to a noise or transportation-environment venue, or reject on scope.
Can existing evidence fix it? Partly, by foregrounding the structural question (does stiffness change carry information about future surface condition) and presenting noise as the second condition measurement. Requires the author to verify scope precedent by reading recent IJPE issues (external, not available to me).

**R3. All stiffness and basin results rest on an unconfirmed FWD field remapping.**
Evidence (VERIFIED, with REQUIRES AUTHOR CONFIRMATION): the FWD view stores deflection values in columns other than those the dictionary names. The remap was inferred from per-code physical checks (plate radius 150 mm, offset ordering, stress medians, monotone basins). MnDOT's guide documents the sensor geometry but not the database layout or the `UNITS` codes. No authoritative legend was found by search (Phase 2 of the earlier session and again here). All 95 pairs trace to the `Metric` code group only.
Why it is critical: a reviewer who knows FWD data will ask whether the numbers are deflections at all. The physical checks are strong evidence of plausibility, not confirmation.
Can existing evidence fix it? No. It needs external documentation (MnDOT data team, a data dictionary, or an independent source of the same deflections). The manuscript can only keep the conditional language it already has.

### MAJOR (substantial scientific weakness)

**R4. Cohort size and independence.** 95 pairs from 39 sections; pairs overlap within sections; 52 one-year and 43 two-year pairs. Confidence intervals are wide and several conclusions rest on single-partition CV. VERIFIED limits. Existing analysis already uses section as the resampling unit. Cannot be fixed with the public data.

**R5. Nine campaign dates confound season, age and campaign.** VERIFIED: every OBSI visit among the clean pairs falls on one of nine dates. Calibration slopes disagree in sign (pooled and within-section). The leave-one-campaign-out audit shows ridge skill falls from 0.55 to 0.38 on unseen campaigns. Cannot be fixed without more campaigns.

**R6. Temporal validation is blocked.** VERIFIED: Experiment 2 has no feasible chronological folds. Temporal or future-campaign generalization is NOT ESTABLISHED. The paper says so. An engineering reviewer will say that a "prediction" paper with no out-of-time test has not shown predictive value. Cannot be fixed with this cohort; the existing leave-one-campaign-out audit is the closest available evidence and is already reported.

**R7. Post hoc gate revision.** VERIFIED and disclosed: G4 moved from (100, 75) to (45, 35) after the first run found (52, 43). The original evaluation is a reconstruction because the first-run manifest was overwritten. This is honest but invites the objection that the cohort definition was fitted to the data. Documentation is already as complete as the surviving evidence allows.

**R8. Length and structure for a journal article.** 15,000 words and 38 pages with 9 figures and 17 table files in the main text. Journal limits are NOT AVAILABLE, so the exact breach is unknown, but the audit material (temperature regimes, information sets, campaign holdout, stage breakdown, transfer, texture comparison) is presented at the same weight as the main result. Correctable from existing evidence by moving audits to a supplement. No numbers change.

**R9. Anonymization and submission components.** The review copy carries author name and affiliation. The repository URL in the data-availability statement is a private repo at present and is identifying. Correctable from existing information. Needs a separate title page and an anonymized manuscript (Phase 13).

### MODERATE

**R10. Literature coverage and novelty claims are not yet verified.** 53 entries; DOI and claim checks are pending (Phase 7). The related-work table asserts a distinction from prior studies; those claims need checking.

**R11. Engineering implications are thin.** The paper says what the data cannot show. It says less about what a pavement manager should do with FWD and OBSI records: for example, record FWD temperature and OBSI speed fields, align test dates, and plan campaigns on more days. These recommendations follow from existing results and need no new analysis.

**R12. Temperature proxy and missing FWD temperature.** MERRA-2 air temperature stands in for pavement temperature. Disclosed. Correctable only by external data (site pavement temperatures), which are not available in the export.

**R13. Single partition, one seed, no repeats; some audits omit RF and LightGBM.** Disclosed in the limitations. A repeated-partition run is possible with existing data and would change point estimates, so it is a Phase 8 decision, not a Phase 2 recommendation.

**R14. Stale repository files.** README and CITATION.cff still carry the old title and name CA-CIE as target. A reviewer opening the repository sees inconsistency. Correctable from existing information.

### MINOR

- Abstract and title length. Abstract about 300 words with eight caveats.
- Mixed terminology across sections ("prediction", "ex-ante", "conditional retrospective") is defined but used densely.
- Numerical formatting of counts relies on macros; compiled output is correct.
- Figure and table density; several floats could be supplementary.
- Generative-AI declaration: removed at the author's request. If IJPE or Taylor & Francis requires a disclosure, the statement must be restored and kept accurate. REQUIRES AUTHOR CONFIRMATION against the official policy (NOT AVAILABLE to me).

## 5. Implications of the specific limits you asked about

| Limit | What it does to the paper | Reviewer's likely question | Honest position |
|---|---|---|---|
| 95 pairs, 39 sections | Wide intervals; low power for small effects. A null result cannot be read as evidence of no effect. | "Is the null informative?" | The paper already says the data cannot rule out an association. Keep it. |
| Nine campaign dates | Season, age and campaign cannot be separated; calibration is weakly identified. | "Are your temperature and age effects just campaign effects?" | Cannot be answered with these data. Leave-one-campaign-out shows skill drops; report it. |
| Unresolved FWD mapping | Every stiffness number is conditional. | "Are these deflections?" | Physical checks support plausibility only. Needs MnDOT or an independent source. |
| Blocked temporal validation | No evidence of out-of-time prediction. | "What is predicted, and when?" | The title says prediction, not forecasting. State plainly that out-of-time skill is NOT ESTABLISHED. |
| Ridge outperforms the decomposition | The proposed method has no demonstrated advantage. | "Why publish it?" | Publish the protocol and the audit, not the method. Do not describe the decomposition as useful. |

## 6. Prioritized rejection-risk ranking

1. R1 negative result on thin data (contribution risk).
2. R3 unconfirmed FWD mapping (validity risk).
3. R2 scope fit of the acoustic half (editorial risk).
4. R6 no out-of-time evidence.
5. R5 nine campaign dates.
6. R4 cohort size and dependence.
7. R8 length and structure.
8. R7 post hoc G4.
9. R9 anonymization.
10. R10 literature verification, R11 engineering implications, R12 to R14, then minor items.

## 7. What can be corrected with existing evidence, and what cannot

**Correctable with existing evidence (no new data, no changed numbers):**
- R8 restructure: main paper of the core protocol and the null result, audits in a supplement.
- R9 anonymized manuscript, separate title page, remove the repository link from the review copy.
- R11 strengthen engineering implications and measurement-practice recommendations.
- R14 align README and CITATION.cff with the current title and target.
- R10 verify references and the related-work claims (needs open web access to publishers, which I can attempt in Phase 7).
- Abstract and introduction reframing toward the protocol and the audit.

**Cannot be corrected without external documentation or data:**
- R3 FWD mapping confirmation (needs MnDOT or an authoritative dictionary).
- R2 scope precedent (needs the author to read recent IJPE issues and the full aims page; the official instructions are blocked to me).
- R12 site pavement temperature at FWD tests.
- R5 and R6 more OBSI campaign days and a chronological holdout (need new measurements).
- R4 a larger paired cohort.
- Official IJPE limits, template, reference style, fees and AI-disclosure policy (needs the author to paste the Instructions for Authors).

**Must not be attempted:** adding data, simulating campaigns, relaxing the filters to enlarge the cohort, or tuning the decomposition until it beats ridge. None of these is recommended.

## 8. Overall editorial judgment (Phase 2)

As it stands, the paper is more likely to be rejected than sent out for review at a structures-focused journal, mainly on contribution (R1) and fit (R2), not on rigour. Its strengths are real and uncommon: leakage-controlled validation, section-clustered inference, explicit disclosure of every post hoc decision, and full provenance. Those strengths fit a methods-and-data-quality paper better than a modelling paper. The decision about framing, and whether to accept a lower-profile outlet, belongs to the author.

Stopped after Phase 2 as instructed. No commits or pushes were made.
