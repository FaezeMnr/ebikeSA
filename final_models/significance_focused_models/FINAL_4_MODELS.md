# Final four models

Only these four parameter files are designated final:

1. `results/NEISS_expanded_parameters.csv`
2. `results/CPSRMS_expanded_parameters.csv`
3. `results/Joint_scale_significant_parameters.csv`
4. `results/Joint_expanded_partially_unified_parameters.csv`

The final independent models balance richness and significance: the NEISS model
contains 8 predictors (4 significant at 5% and 5 at 10%), and the CPSRMS model
contains 9 predictors (6 significant at 5%). The requested CPSRMS age-60+ term
is included but is not significant (robust p = 0.411). Both models converged and passed the
coefficient-stability checks, and preserve the compact model's absolute number
of 5%-significant coefficients. The detailed selection paths are in
`results/independent_richness_audit.csv` and
`results/independent_balanced_expansion_audit.csv`.

## Relationship between the two joint models

The two joint models use the identical e-bike-only estimation sample (N = 1,445),
the same source-specific predictor sets, separate NEISS/CPSRMS thresholds, and an
estimated Morikawa scale. NEISS has nine predictors and CPSRMS has ten. Both
include female, age 60+, and age 18–24; recreation/sport is included for CPSRMS
only because its NEISS category is too sparse for stable estimation.

`Joint_scale_significant_parameters.csv` unifies:

- `human_related`
- `environment_related`

`Joint_expanded_partially_unified_parameters.csv` is nested in that model and
adds five equality restrictions:

- `street_highway_dummy`
- `dummy_wet`
- `dummy_age_under18`
- `dummy_age_18_24`
- `dummy_age_above59`

Thus, model 4 has seven unified variables in total—the maximum sensible set
with matching source-specific signs. The five added restrictions are not
rejected jointly against model 3 (LR p = 0.285). The scale remains significant:
model 3 has k = 6.620 (robust Wald p = 0.0126), while model 4 has k = 2.400
(robust Wald p = 0.0375; LR p versus k=1 = 0.0281).

