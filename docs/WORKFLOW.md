# End-to-end workflow

Run commands from the repository root. Stages 1–4 rebuild the modeling data; stages 5–8 reproduce the analysis trail and final outputs.

## 1. Filter the two source systems

```bash
python build_cpsrms_from_original.py
python build_neiss_from_original.py
```

The filters retain bicycle/e-bike incidents from 2017 onward, remove stand-alone scooter/moped records, harmonize injury severity to three ordered levels, classify narrative factors, and exclude known duplicate or non-incident CPSRMS reports. CPSRMS linked parent/child reports are reconciled before duplicates are removed.

## 2. Enrich and harmonize variables

The source-build scripts call the helper modules directly:

- `cpsrms_age.py` and `cpsrms_gender.py`: rider demographics.
- `cpsrms_narrative_classifier.py`: human, equipment, and environment factors.
- `cpsrms_transportation_modes.py`: transportation-mode extraction.
- `cpsrms_temporal.py`: season and weekend indicators.
- `cpsrms_rural_urban.py` and `neiss_hospital_geo.py`: location proxies and rural/urban status.
- `cpsrms_weather.py` and `neiss_weather.py`: weather-derived road conditions.
- `cpsrms_severity.py` and `neiss_severity.py`: common three-level severity outcome.

Location and weather enrichment can use public web services. To refresh only those cached enrichments, use `refresh_rural_urban.py` and `refresh_weather.py`.

## 3. Export modeling tables and pool sources

```bash
python export_modeling_cpsrms.py --source both
python prepare_combined_data.py
```

`modeling_columns.py`, `modeling_dummies.py`, and `modeling_missing.py` enforce common columns, documented reference categories, and consistent missing-value handling. `prepare_combined_data.py` stacks NEISS and CPSRMS records and adds shared Biogeme fields.

Optional descriptive and documentation outputs are produced by:

```bash
python build_descriptive_table.py
python build_variable_dictionary.py
```

## 4. Curate the final analysis file

The final model entry point is `Data/combined_modeling_ebike_only.csv`. In the working project this file preserved 3,086 bicycle/e-bike records after manual record review and targeted exclusions. It is intentionally excluded from this public repository.

The gender-code correction and validation are documented in `final_models/GENDER_CORRECTION_2026-11-04.md`; the executable correction is `correct_cpsrms_gender_data.py`. That script updates an existing curated file and should be run only on a backed-up data copy.

## 5. Baseline, structured/narrative, and sensitivity models

The root-level analysis scripts record the development path:

- `run_models.py`: initial source-specific and joint ordered-logit models.
- `run_biogeme_models.py`: Biogeme implementation and stepwise selection.
- `run_structured_narrative_models.py`: structured-only followed by narrative-augmented models.
- `run_single_max_significant.py`: source-specific significance-focused searches.
- `run_joint_threshold_build.py`: build the joint model from thresholds only.
- `run_joint_max_significant.py`: maximize significant joint predictors.
- `run_joint_scale_staged.py`, `run_joint_scale_no_cap_forward.py`, and `run_joint_sensible_scale_search.py`: relative-scale identification and sensitivity searches.
- `run_morikawa_sensitivity.py`: scale-bound and common-coefficient sensitivity.
- `run_llm_validation.py`: validate narrative-derived features against structured fields.

These scripts are retained to make analytical decisions traceable. They are not all required to regenerate the final four models.

## 6. Specification-focused model development

```bash
python final_models/significance_focused_models/fit_models.py
```

This stage fixes source-specific complete-case samples, screens sparse or unstable candidates, performs forward and cleanup passes, evaluates AIC-guided expansions, and searches coefficient-equality restrictions for the joint models. Its README explains the selection safeguards and the post-selection-inference caveat.

## 7. Estimate and test the final four models

```bash
python final_models/revised_final_models/fit_revised_models.py
python final_models/revised_final_models/test_additional_joint_variables.py
python final_models/revised_final_models/test_no_black_joint_additions.py
python final_models/revised_final_models/verify_explicit_selection.py
```

The reported revision estimates two independent and two joint models. Joint Model 3 unifies `environment_related` to identify the relative scale. Model 4 also unifies `dummy_wet` and `dummy_age_18_24`. Age under 18 remains source-specific; its equality likelihood-ratio test is reported separately.

## 8. Validate availability and export tables

```bash
python final_models/rp_sp_availability_models/fit_availability_joint_models.py
python final_models/rp_sp_availability_models/fit_two_utility_joint_models.py
python final_models/revised_final_models/make_publication_table.py
python final_models/revised_final_models/make_combined_excel.py
```

The availability checks encode NEISS outcomes as alternatives 1–3 and CPSRMS outcomes as alternatives 4–6, making the other source's alternatives unavailable for each observation. The resulting likelihoods and coefficients agree with the explicit source-selection formulation within the recorded tolerance.

The final LaTeX table used for manuscript integration is `final_models/manuscript_tables/four_model_comparison_table.tex`.

