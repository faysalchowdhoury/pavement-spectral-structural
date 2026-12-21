# Stage 0B matching audit (MnROAD multi-loop, cross-pavement-class)

**STATUS: GO**

## Data and filters
- OBSI band rows in 165492; after SRTT 165492; after dropping grind-pattern rows 161334; after dropping composite-section comments 140689; visits with all 14 bands 250 to 5000 Hz: 2287
- OBSI speed window: not enforceable, the export has no speed column. All OBSI rows are SRTT.
- FWD session rows 53537; surface layers only 53441; matching wheelpath or slab position 20769; at least 3 drops in the stress window 19779; rows missing a required sensor offset 613; visits 18265 (column remap and its checks: reports/fwd_remap_validation.json)
- Van macrotexture visits 8439; circular-meter MPD visits 631
- Maintenance events breaking a pair: 629 of 1681 timeline rows (0 undated)

## Matching (windows in days: {"fwd_obsi": 30, "obsi_mpd": 30, "fwd_mpd": 60})
- Matched before the loop and family restriction: 285 triples; 51 fall outside the declared loops or families and are not counted
- Primary triples (FWD, OBSI, van macrotexture): 234 across 106 sections
- Secondary triples (FWD, OBSI, circular-meter MPD): 56 across 37 sections, clean pairs 1-year 3, 2-year 10

## Coverage of matched sections
- Sections per loop: {"LowVolumeRoad": 15, "Mainline": 91}
- Sections per pavement family: {"Flexible": 67, "Rigid": 39}
- Loop by family: {"LowVolumeRoad": {"Flexible": 15, "Rigid": 0}, "Mainline": {"Flexible": 52, "Rigid": 39}}
- Sections not assigned to a declared loop or family: 0

## Longitudinal pairs
- 1-year pairs 52, clean 52 (without maintenance filter 52); reasons: {"": 52}
- 2-year pairs 48, clean 43 (without maintenance filter 48)
- External in-service holdout (US-169): 51 triples in 28 sections, clean pairs 1-year 2, 2-year 0

## Generalization splits (section-grouped; train on first group, test on second)
- Mainline_to_LowVolumeRoad: train 212 triples in 91 sections, test 22 triples in 15 sections
- Flexible_to_Rigid: train 151 triples in 67 sections, test 83 triples in 39 sections
- Rigid_to_Flexible: train 83 triples in 39 sections, test 151 triples in 67 sections

## Gate G4 revision (post hoc, author decision)
- Original targets: 100 one-year and 75 two-year clean pairs.
- Revised targets used here: 45 and 35, set after a first run produced 52 and 43 pairs. This must be disclosed in the manuscript.

## Gates
- G1_coverage: PASS {"states": 1, "loops_meeting_min": ["LowVolumeRoad", "Mainline"], "families_meeting_min": ["Flexible", "Rigid"], "min_sections_per_group": 10}
- G2_matched_triples: PASS {"value": 234, "threshold": 150}
- G3_sections: PASS {"value": 106, "threshold": 30}
- G4_clean_pairs: PASS {"value_1yr": 52, "value_2yr": 43, "threshold_1yr": 45, "threshold_2yr": 35}
