# Revised final models

This folder contains the requested revision and does not overwrite any files in
`final_models/significance_focused_models`.

Run:

```bash
python3 final_models/revised_final_models/fit_revised_models.py
```

The four final HTML files, parameter CSVs, model comparison, scale tests, and
age-under-18 equality likelihood-ratio test are written to `results/`.

Street/highway is treated as a NEISS-only coefficient in the joint models and
is re-estimated within the joint likelihood. It is not fixed mechanically to
the independent-model point estimate, because doing so would ignore estimation
uncertainty.

Dataset-source restrictions apply to the joint models only. The independent
models retain their prior variables, add wet condition to both, add
street/highway to NEISS, and remove number of modes.

The joint models include Rural for NEISS and Spring/Weekend for CPSRMS. Black
race remains in the NEISS independent model but is excluded from the joint
models to avoid reducing the joint estimation sample.

The revised joint likelihood uses Biogeme's explicit `Elem` source-selection
expression. An exact comparison with the earlier indicator-gated expression is
stored in `availability_verification/`; coefficients and log-likelihoods match
exactly for Models 3 and 4.
