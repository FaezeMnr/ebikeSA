# Standalone joint-model code for advisor review

The file `joint_ordered_model_standalone.py` is self-contained. It reads the
combined e-bike dataset directly and does not import any other project model.

It shows, in order:

1. the final NEISS and CPSRMS variable specifications;
2. construction of the pooled dataset;
3. separate NEISS and CPSRMS latent utility functions;
4. the estimated relative scale on the CPSRMS utility;
5. mutually exclusive source availability;
6. ordered-logit thresholds and probabilities; and
7. estimation of joint Models 3 and 4.

Run from the project root:

```bash
python3 final_models/advisor_code/joint_ordered_model_standalone.py
```

The generated HTML and parameter CSV files are placed in `results/` within
this folder. Existing final-model files are not modified.

For a longer, numbered version that writes out every variable, coefficient,
utility, threshold, scale, probability, and availability expression, use
`joint_ordered_model_step_by_step.py`. Set `MODEL_TO_ESTIMATE` to `3` or `4`
near the top and run:

```bash
python3 final_models/advisor_code/joint_ordered_model_step_by_step.py
```

Its outputs are placed in `step_by_step_results/`.
