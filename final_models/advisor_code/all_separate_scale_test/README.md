# All-separate coefficients with a free scale

This is a deliberate non-identification diagnostic. Every NEISS and CPSRMS
coefficient, including `environment_related`, is separate, while the CPSRMS
scale is also estimated.

The NEISS and CPSRMS utilities use exactly the same variables and complete-case
samples as independent Models 1 and 2. Therefore, the diagnostic also verifies
that the NEISS joint coefficients reproduce Model 1 and that
`scale * joint CPSRMS coefficient` reproduces Model 2.

The script repeats the estimation from three starting log-scale values. If the
model is unidentified, it can return different raw scale/coefficient
decompositions with essentially identical likelihoods and identical effective
coefficients (`scale * CPSRMS beta`).

Run:

```bash
python3 final_models/advisor_code/all_separate_scale_test/all_separate_free_scale_test.py
```

This diagnostic does not modify any final model.
