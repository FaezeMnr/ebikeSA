# Alternative age-anchor joint models

This folder contains two advisor-facing sensitivity models:

1. age under 18 is the sole shared coefficient and scale anchor;
2. age under 18 and age 18--24 are shared scale anchors.

All other coefficients and both threshold systems remain source-specific. The
models use literal Biogeme source availability with six source-specific ordered
outcomes. Existing final models are not modified.

Run:

```bash
python3 final_models/advisor_code/alternative_anchor_models/fit_age_anchor_models.py
```

## Identical-data validation

`identity_test_two_age_anchors.py` copies the NEISS estimation sample exactly
into both dataset positions. It keeps the same two age anchors, estimates every
other coefficient separately, and estimates the relative scale. A correct
implementation should recover a relative scale of approximately one and
matching effective coefficients for the two copies. Its files are written to
`identity_test_results/`.
