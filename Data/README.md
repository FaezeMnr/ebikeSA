# Data placement

This directory is intentionally data-free in Git. The repository `.gitignore` excludes every file here except this README.

## Starting from the original workbook

Place the original workbook at:

```text
Data/ebike_2017to231031.XLSX
```

It must contain worksheets named `CPSRMS` and `NEISS`. For the study's original parent/child deduplication decisions, also supply `Data/CPSRMS_parent_child_decisions.csv`. The build scripts generate these tables.

```text
Data/CPSRMS_from_original_filtered.csv
Data/NEISS_from_original_filtered.csv
Data/CPSRMS_modeling.csv
Data/NEISS_modeling.csv
Data/combined_modeling.csv
```

They may also generate audit and cache files for narrative review, parent/child deduplication, rural/urban classification, hospital-location proxies, and weather matching.

## Running the final models directly

The final-model scripts require:

```text
Data/combined_modeling_ebike_only.csv
```

The analysis copy used for the reported results had 3,086 rows and 45 columns before model-specific complete-case filtering. The four-model workflow used 1,181 NEISS and 278 CPSRMS complete cases.

The study team curated this file after pooling the source tables. Run the workbook build to reproduce the pre-curation table and obtain the exact curated input separately for an exact refit. The correction script at `src/correct_cpsrms_gender_data.py` documents the source-specific gender correction and updates an existing curated file. The input for the manuscript estimates already includes this correction.

## Confirm that Git ignores the data

After placing a file here, run:

```bash
git check-ignore -v Data/combined_modeling_ebike_only.csv
```

Git should report the `/Data/**` rule from `.gitignore`.

