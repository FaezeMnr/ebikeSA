# Bicycle and E-bike Injury-Severity Modeling

This repository documents the project from source-data preparation through the final manuscript table. It compares three-level injury severity in the National Electronic Injury Surveillance System (NEISS) and the Consumer Product Safety Risk Management System (CPSRMS), using source-specific ordered-logit models and joint scaled ordered-logit models.

The repository contains the complete analysis code, the model-development trail, the final compact results, and the manuscript-ready table. Individual-level source and modeling data are deliberately excluded by `.gitignore`.

## Analysis at a glance

```mermaid
flowchart LR
    A[Original workbook<br/>NEISS + CPSRMS] --> B[Filter bicycle/e-bike records]
    B --> C[Harmonize severity and predictors]
    C --> D[Add narrative, location, weather,<br/>age, gender, and time features]
    D --> E[Create source-specific<br/>modeling files]
    E --> F[Pool and curate<br/>final modeling sample]
    F --> G[Explore and select specifications]
    G --> H[Estimate four final<br/>ordered-logit models]
    H --> I[Validate source availability<br/>and scale identification]
    I --> J[Export publication and<br/>manuscript tables]
```

The final estimation sample has 1,181 NEISS observations and 278 CPSRMS observations (1,459 combined complete cases). The four reported models are:

1. NEISS-only ordered logit.
2. CPSRMS-only ordered logit.
3. Joint source-restricted ordered logit with a relative CPSRMS scale and `environment_related` unified across sources.
4. Joint partially unified ordered logit, additionally unifying wet-road and age 18–24 effects.

Model 4 estimates a CPSRMS relative scale of 3.548. Its robust Wald test against a scale of one has p = 0.032. See [`model_comparison.csv`](final_models/revised_final_models/results/model_comparison.csv) and [`SUMMARY.txt`](final_models/revised_final_models/results/SUMMARY.txt) for the compact final results.

## Repository contents

- Root-level Python files reproduce filtering, enrichment, harmonization, exploratory modeling, and sensitivity analyses.
- `final_models/significance_focused_models/` records the specification-search stage and its safeguards.
- `final_models/revised_final_models/` contains the four final model definitions, equality tests, scale tests, and publication outputs.
- `final_models/rp_sp_availability_models/` verifies the joint likelihood using literal source-specific alternative availability.
- `final_models/advisor_code/` gives a self-contained and a step-by-step explanation of the joint model.
- `final_models/manuscript_tables/` contains the manuscript-ready LaTeX comparison table.
- `docs/` explains the workflow, project history, and file organization.
- `Data/` contains instructions only. All actual data placed there remain ignored by Git.

## Reproducing the analysis

Python 3.11 or 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place the required source or curated modeling files in `Data/` as described in [`Data/README.md`](Data/README.md). For the complete raw-to-model workflow, run from the repository root:

```bash
python build_cpsrms_from_original.py
python build_neiss_from_original.py
python export_modeling_cpsrms.py --source both
python prepare_combined_data.py
```

The enrichment stage can call external geocoding and historical-weather services; cached responses are kept in `Data/` and are also ignored.

The final model workflow starts from the curated file `Data/combined_modeling_ebike_only.csv`:

```bash
python final_models/significance_focused_models/fit_models.py
python final_models/revised_final_models/fit_revised_models.py
python final_models/revised_final_models/verify_explicit_selection.py
python final_models/rp_sp_availability_models/fit_availability_joint_models.py
python final_models/revised_final_models/make_publication_table.py
python final_models/revised_final_models/make_combined_excel.py
```

Some model searches are computationally expensive. The committed compact result tables let readers inspect the final findings without rerunning every exploratory fit. Full execution order and optional analyses are in [`docs/WORKFLOW.md`](docs/WORKFLOW.md).

## Data and privacy

No row-level data are included. The `.gitignore` excludes `Data/`, lowercase data directories, common statistical-data formats, caches, serialized model objects, optimizer restart files, and local environment files. Before pushing to GitHub, verify with:

```bash
git status --short
git check-ignore -v Data/combined_modeling_ebike_only.csv
```

## Uploading to GitHub

This folder is already initialized as a local Git repository on the `main` branch. After creating an empty repository on GitHub, run:

```bash
git add .
git commit -m "Initial public research repository"
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Do not use GitHub's “Add a README” option when creating the remote repository, because this folder already contains one.

## Interpretation cautions

- The NEISS and CPSRMS severity measures originate from different reporting systems; source-specific thresholds are therefore estimated.
- The joint model normalizes the NEISS scale to one and estimates the CPSRMS relative scale.
- Predictor selection and inference use the same data, so post-selection p-values are exploratory.
- Weather and location variables depend on proxy locations and external services.
- The literal availability implementation reproduces the selected-likelihood formulation within the stated numerical tolerance; see [`availability_equivalence_summary.csv`](final_models/rp_sp_availability_models/results/availability_equivalence_summary.csv).

