# Project development history

This repository preserves the analytical progression, not just the last script.

## Phase 1 — Source construction

The project began by filtering the original NEISS and CPSRMS worksheets to recent bicycle/e-bike incidents and translating each system's injury information to a common three-level ordered outcome. Narrative rules separated bicycle/e-bike events from stand-alone scooters and motorcycles, identified non-incidents, and derived human-, equipment-, and environment-related factors.

## Phase 2 — Harmonization and enrichment

Common demographic, temporal, location, road-condition, and narrative variables were created. Missing and unknown codes were normalized, reference categories were encoded consistently, and source-specific tables were stacked into a common modeling table.

## Phase 3 — Baseline models and specification search

The work moved from source-specific ordered logits to joint Ben-Akiva/Morikawa-style scaled models. Multiple scripts tested structured versus narrative predictors, forward and backward selection, threshold-first construction, sparse-category safeguards, and plausible bounds for the relative scale.

## Phase 4 — Significance-focused models

The `significance_focused_models` workflow formalized fixed complete-case samples, stability screening, likelihood-ratio and robust-Wald checks, AIC-guided expansion, and searches over coefficient-equality restrictions. This stage produced compact independent models and nested joint specifications.

## Phase 5 — Revised final specification

The final revision retained source-appropriate variables, removed number of modes, kept street/highway as a NEISS-only coefficient, added rural to the NEISS utility and spring/weekend to the CPSRMS utility, and excluded Black race from joint models to avoid reducing the joint estimation sample. Model 3 unified environment; Model 4 additionally unified wet road and age 18–24.

The CPSRMS gender coding was audited and corrected using source-specific numeric coding. The correction, validation counts, and preservation rules are recorded in `final_models/GENDER_CORRECTION_2026-11-04.md`.

## Phase 6 — Identification and likelihood validation

The joint likelihood was checked in three equivalent forms: explicit source selection, literal RP/SP-style alternative availability, and a two-utility availability implementation. The committed summaries show numerical agreement within tolerance. Separate sensitivity tests examined scale identification, alternative anchors, threshold equality, and source-specific versus unified coefficients.

## Phase 7 — Manuscript output

Final parameter tables, model comparisons, scale tests, equality tests, and a four-model publication table were exported. The current manuscript artifact is `final_models/manuscript_tables/four_model_comparison_table.tex`.

