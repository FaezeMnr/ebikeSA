# Significance-focused severity models

This folder is intentionally self-contained. It does not modify or overwrite any
of the existing final-model scripts or results.

The workflow fits compact and expanded exploratory ordered-logit specifications to
`Data/combined_modeling_ebike_only.csv`:

1. a selected NEISS-only model;
2. a selected CPSRMS-only model;
3. a joint NEISS/CPSRMS model with source-specific predictor sets, one shared
   anchor coefficient, and an estimated Morikawa scale; and
4. a partially unified joint model that adds statistically supportable common
   coefficients.

The workflow also reports a dedicated scale-significant sensitivity model. It
uses the established eight-variable joint specification, `human_related` as the
identification anchor, and searches all combinations of four same-direction
common-effect candidates. A candidate is eligible only when the model converges,
has stable coefficients, the scale passes both robust Wald and likelihood-ratio
tests at 5%, and the added equality restrictions are not rejected at 5%. For
the fourth final model, the eligible strict superset with the largest number of
unified coefficients is retained. Ties favor more significant pooled
coefficients and then lower AIC. All trials are exported.

The two final joint files are strictly nested and use the same expanded
source-specific predictor sets. Both include the original eight predictors plus
`dummy_age_18_24` for both sources; CPSRMS also includes
`recreation_sport_dummy`. Recreation is CPSRMS-only because the NEISS category
is too sparse for a stable coefficient. `Joint_scale_significant` unifies
`human_related` plus `environment_related`. `Joint_expanded_partially_unified`
uses the identical data and predictors and maximally unifies seven
directionally compatible effects: human, environment, street/highway, wet,
age under 18, age 18–24, and age 60+. Female and equipment remain
source-specific because their source-specific signs conflict.

For each source, the compact model prioritizes 5% significance and an
intermediate expansion adds variables while they reduce AIC. The final
independent model then maximizes the number of stable predictors while retaining
at least as many 5%-significant coefficients as the compact model. Separated terms
and essentially null terms with robust p >= .99 are removed. This final step is
deliberately richness-focused and exploratory. A final capped expansion produces
the requested balance: 8 NEISS predictors and 8 automatically selected CPSRMS
predictors, without reducing either the 5% or 10% significance count of the
preceding stable model. The substantively requested CPSRMS `dummy_age_above59`
term is then added as a ninth predictor subject to the same safeguards.

## Run

From the repository root:

```bash
python3 final_models/significance_focused_models/fit_models.py
```

Outputs are written only to `significance_focused_models/results/`.

## Selection safeguards

- Each source uses one fixed complete-case sample for every candidate model.
- Sparse binary candidates (fewer than 10 observations in either level) and
  constant candidates are excluded before selection.
- Candidate fits with a predictor coefficient magnitude above 5 are rejected as
  separation/instability warnings; this prevents a sparse category from looking
  artificially significant because its estimate diverged.
- Forward additions must pass both a 5% likelihood-ratio test and a 5% robust
  Wald test for the added coefficient, while increasing the total number of
  significant predictor coefficients.
- A cleanup pass removes remaining non-significant predictors when their removal
  is not rejected at 5%.
- Expanded variants then add predictors greedily while AIC strictly improves;
  expanded predictors are not guaranteed to be individually significant.
- Final independent variants search backward from the eligible full model and
  retain the largest converged, stable specification that preserves the compact
  model's number of 5%-significant coefficients and has no p-value >= .99.
- A capped forward expansion then adds predictors by lowest AIC while preserving
  both the 5% and 10% significance counts. Its trials are recorded in
  `results/independent_balanced_expansion_audit.csv`.
- Substantively required additions are retained only if convergence, stability,
  and both significance counts are preserved. They are recorded in
  `results/independent_required_predictors_audit.csv`.
- Thresholds and the scale parameter are never counted as significant
  explanatory variables.
- Common coefficients in the partially unified model are selected by a global
  likelihood-ratio test against the fully source-specific joint model.
- Every joint model estimates `LOG_MORIKAWA_RATIO` and keeps at least one common
  coefficient for scale identification. Raw source-specific coefficient p-values
  can become less precise when scale uncertainty is included.

Because selection and inference use the same sample, the reported p-values are
exploratory/post-selection. Confirmatory inference should use a holdout sample,
bootstrap stability analysis, or a pre-registered specification.

The dedicated scale-significant model is especially subject to this warning
because scale significance is one of its explicit screening criteria.

