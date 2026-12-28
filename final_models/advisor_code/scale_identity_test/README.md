# Joint-model scale identity test

This diagnostic duplicates the final-model NEISS sample:

- Data 1 = NEISS
- Data 2 = an exact copy of the same NEISS observations
- both utilities have the same variables and share every beta coefficient
- Data 1 scale is fixed to 1
- Data 2 scale is estimated as `exp(LOG_SCALE_DATA2)`

If the joint source-selection and scale mechanism are implemented correctly,
the estimated Data 2 scale should be approximately 1.

Run from the project root:

```bash
python3 final_models/advisor_code/scale_identity_test/identity_scale_test.py
```

This diagnostic does not modify or replace any final model.

## Test with separate coefficients

`identity_scale_test_separate_betas.py` is the closer Model 3 check. It gives
Data 1 and Data 2 separate coefficients for every variable except
`environment_related`. That coefficient remains shared because at least one
common coefficient is required to identify the relative scale.

```bash
python3 final_models/advisor_code/scale_identity_test/identity_scale_test_separate_betas.py
```

Its outputs are written to `separate_beta_results/`.

## All coefficients separate with literal availability

`identity_test_all_separate_with_availability.py` copies Dataset 1 exactly into
Dataset 2, estimates every coefficient separately, and estimates a free Dataset
2 scale. It also uses a literal Biogeme availability dictionary with six
source-specific ordered outcomes. The script runs from three scale starting
values and creates an advisor-ready Excel workbook in
`all_separate_identical_data_results/`.
