# Revised final four models

The previous final-model files remain unchanged. The revised final results are:

1. `results/Model_1_NEISS_revised_ordered_logit.html`
2. `results/Model_2_CPSRMS_revised_ordered_logit.html`
3. `results/Model_3_Joint_source_restricted_revised_ordered_logit.html`
4. `results/Model_4_Joint_partially_unified_revised_ordered_logit.html`

The corresponding parameter files use the same `Model_1` through `Model_4`
prefixes. The combined journal-style table is
`results/Revised_4_models_publication_table.pdf`.

Model 3 unifies only `environment_related`. Model 4 additionally unifies
`dummy_wet` and `dummy_age_18_24`. `dummy_age_under18` remains source-specific
in both joint models; its equality LR test is in
`results/age_under18_equality_LR_test.csv`.
