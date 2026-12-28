# Repository map

## Data construction

| File | Purpose |
|---|---|
| `build_cpsrms_from_original.py` | Filter, deduplicate, classify, and enrich CPSRMS records. |
| `build_neiss_from_original.py` | Filter, classify, harmonize, and enrich NEISS records. |
| `export_modeling_cpsrms.py` | Export common source-specific modeling columns. |
| `prepare_combined_data.py` | Pool the NEISS and CPSRMS modeling tables. |
| `modeling_columns.py` | Define common columns and export helpers. |
| `modeling_dummies.py` | Build modeling indicators and reference categories. |
| `modeling_missing.py` | Normalize missing and unknown codes. |

## Feature modules

Files beginning with `cpsrms_` or `neiss_` implement age, gender, severity, product, location, time, weather, transportation-mode, parent/child, and narrative logic. `build_narrative_features.py` adds supplemental text-derived indicators, while `review_narrative_classifications.py` generates a row-level audit file in the ignored data directory.

## Model development

`ordered_logit_models.py` contains the earlier Statsmodels/SciPy implementation. `biogeme_ordered_models.py` contains reusable Biogeme routines. The root `run_*.py` scripts preserve the sequence of baseline models, predictor searches, scale searches, structured/narrative comparisons, and sensitivity checks.

## Final models and communication

| Directory | Purpose |
|---|---|
| `final_models/significance_focused_models/` | Formal specification-search workflow and audit tables. |
| `final_models/revised_final_models/` | Final four models, LR tests, scale tests, and publication outputs. |
| `final_models/rp_sp_availability_models/` | Equivalent literal-availability and two-utility checks. |
| `final_models/advisor_code/` | Standalone and step-by-step joint model explanations. |
| `final_models/manuscript_tables/` | LaTeX manuscript table and effective CPSRMS coefficients. |

Compact CSV, text, HTML, and PDF outputs needed to understand the reported results are included. Large intermediate HTML files, pickled estimators, optimizer restart files, raw data, and caches are not included.

