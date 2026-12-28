# Bicycle and e-bike injury severity

This study uses three-level injury outcomes from the National Electronic Injury Surveillance System (NEISS) and the Consumer Product Safety Risk Management System (CPSRMS). The manuscript compares separate ordered logits and two joint ordered logits with source-specific thresholds and an estimated CPSRMS scale. The estimation sample includes 1,181 NEISS and 278 CPSRMS observations.

## Manuscript results

| Manuscript model | Specification | Estimates |
| --- | --- | --- |
| 1 | CPSRMS only | [Parameters](final_models/manuscript_tables/estimates/model_1_cpsrms_parameters.csv) |
| 2 | NEISS only | [Parameters](final_models/manuscript_tables/estimates/model_2_neiss_parameters.csv) |
| 3 | Joint, with shared coefficients for ages under 18 and 18–24 | [Parameters](final_models/manuscript_tables/estimates/model_3_joint_parameters.csv) |
| 4 | Joint, with shared environment, wet-road, and age 18–24 coefficients | [Parameters](final_models/manuscript_tables/estimates/model_4_joint_parameters.csv) |

The [LaTeX comparison table](final_models/manuscript_tables/four_model_comparison_table.tex) follows the manuscript’s model numbering. The [revised model comparison](final_models/revised_final_models/results/model_comparison.csv) lists NEISS first and uses an environment-only shared coefficient in its Model 3. The age-anchor model provides the manuscript’s Model 3.

## Workflow

1. Filter NEISS and CPSRMS records from 2017 onward for bicycle and e-bike incidents. Exclude stand-alone mopeds and scooters and reconcile duplicate CPSRMS reports.
2. Harmonize injury severity and construct demographics, location, weather, temporal, and narrative-derived predictors. Export source-specific tables and pool them in `Data/combined_modeling.csv`.
3. Use the curated modeling file for estimation. The study team reviewed records and corrected the source-specific gender coding. [Data instructions](Data/README.md)
4. Compare structured and narrative predictors, screen sparse or unstable terms, and test scale anchors and coefficient restrictions. The archived model-search stage was exploratory.
5. Fit the manuscript specifications and compare coefficients and fit statistics. The joint models use separate source utilities and normalize the NEISS scale to one.

## Run the code

Set up a Python 3.12 environment from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To rebuild the pooled modeling table from the private workbook, use the following commands. The source builds may use geocoding and historical-weather services. [Data instructions](Data/README.md)

```bash
python src/build_cpsrms_from_original.py
python src/build_neiss_from_original.py
python src/export_modeling_cpsrms.py --source both
python src/prepare_combined_data.py
```

With the curated `Data/combined_modeling_ebike_only.csv` in place, run these two scripts. They write new estimates to the ignored `Results/` directory.

```bash
python final_models/revised_final_models/fit_revised_models.py
python final_models/manuscript_tables/fit_age_anchor_models.py
```

Use the CPSRMS, NEISS, and partially unified joint results from the first script for manuscript Models 1, 2, and 4. Use the two-age-anchor result from the second script for manuscript Model 3. The LaTeX file is the manuscript table as prepared by the study team.

Git tracks the instructions in `Data/README.md`. The workbook, curated records, and data caches belong in the ignored `Data/` directory.

