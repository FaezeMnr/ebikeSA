# CPSRMS gender correction and model rerun

Date: 2026-11-04

## Correction

The source systems use different numeric gender codes:

- CPSRMS `pv_genderid`: `1 = Female`, `2 = Male`.
- NEISS `sex`: `1 = Male`, `2 = Female`.

The former shared mapping treated both sources as if they used the NEISS
coding. The gender helper now requires source-specific coding, and the CPSRMS
derived data were rebuilt from the original Excel workbook.

## Data validation

In `Data/combined_modeling_ebike_only.csv`:

- exactly 451 CPSRMS rows changed;
- only `gender` and `dummy_female` changed;
- no NEISS values changed;
- no other CPSRMS variables changed;
- corrected CPSRMS counts are 375 Male, 78 Female, and 257 unknown.

The previous data and model outputs are preserved under
`final_models/gender_correction_backup_2026-11-04/`.

## Rerun results

The revised four-model set and preferred two-age-anchor joint model were
rerun. Their estimates are substantively unchanged because CPSRMS gender is
not included in those final CPSRMS/joint specifications. The preferred joint
model continues to estimate a relative scale of 2.007515
(`LOG_MORIKAWA_RATIO = 0.696898`, robust p-value = 0.118864).

The earlier preferred CPSRMS-only model includes `dummy_female` and was also
rerun. Its corrected female coefficient is 0.129888 (robust t = 0.241142,
p = 0.809445), so it remains statistically insignificant. The corrected model
has N = 292 and log likelihood = -131.748504.

## Updated outputs

- `final_models/results_ebike_only/preferred/cpsrms/`
- `final_models/revised_final_models/results/`
- `final_models/advisor_code/alternative_anchor_models/results/`
- `final_models/advisor_code/alternative_anchor_models/advisor_three_model_comparison_tables.xlsx`

The manuscript's CPSRMS descriptive gender figures and text must be updated:
among observations with known gender, male riders—not female riders—form the
majority.
