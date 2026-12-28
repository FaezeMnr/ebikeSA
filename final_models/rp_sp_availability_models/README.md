# Joint models with literal RP/SP-style availability

This folder preserves all earlier models and implements the source-selection
approach described in the linked Biogeme discussion.

The pooled choice coding is:

- alternatives 1--3: NEISS severity categories 1--3;
- alternatives 4--6: CPSRMS severity categories 1--3.

For a NEISS observation, alternatives 1--3 have availability 1 and alternatives
4--6 have availability 0. For a CPSRMS observation, the availability pattern is
reversed. Models 3 and 4 retain the same variables, coefficient restrictions,
source-specific thresholds, and relative scale as the revised final models.

Run:

```bash
python3 final_models/rp_sp_availability_models/fit_availability_joint_models.py
```

HTML results, parameter tables, and comparisons with the existing `Elem`
formulation are written to `results/`.

After fitting the models, create the four-model Excel comparison with:

```bash
python3 final_models/rp_sp_availability_models/make_combined_excel.py
```

The workbook keeps the existing independent Models 1 and 2 and uses the
literal-availability estimates for joint Models 3 and 4.
