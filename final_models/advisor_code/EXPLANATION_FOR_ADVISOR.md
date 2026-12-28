# How to explain the standalone joint model

## 1. Two data-source utilities

The model contains two distinct latent severity utilities:

\[
U_N = \sum_k \beta_{Nk}x_{Nk}
\]

for NEISS, and

\[
U_C = \mu_C\sum_k \beta_{Ck}x_{Ck},
\qquad
\mu_C=\exp(\text{LOG\_MORIKAWA\_RATIO})
\]

for CPSRMS. NEISS is the reference scale. The two utilities are defined in
`model_1_neiss_utility` and `model_2_cpsrms_utility`.

## 2. Ordered outcomes

Each utility is passed separately to Biogeme's `models.ordered_logit`. Each
source has its own thresholds (`TAU_NEISS` and `TAU_CPSRMS`). Biogeme creates
the second ordered threshold through the positive difference parameter
`TAU_*_diff_2`.

## 3. Availability

The pooled data use six source-specific outcome IDs:

- 1, 2, 3: NEISS mild, moderate, severe;
- 4, 5, 6: CPSRMS mild, moderate, severe.

For a NEISS observation, only IDs 1--3 are available. For a CPSRMS
observation, only IDs 4--6 are available. Therefore, an observation can
contribute only to its own source utility and ordered probability.

## 4. Unified coefficients

- Model 3 unifies `environment_related`, providing the common coefficient
  needed to identify the relative scale.
- Model 4 additionally unifies `dummy_wet` and `dummy_age_18_24`.
- All other coefficients remain source-specific.

## 5. Main code sections

- Final variables and equality restrictions: lines 42--74.
- Pooled data and source-specific outcome IDs: `prepare_joint_data`.
- NEISS utility: `model_1_neiss_utility`.
- CPSRMS utility and relative scale: `model_2_cpsrms_utility`.
- Ordered probabilities and availability: `joint_log_likelihood`.
- Biogeme estimation: `estimate_one_joint_model`.

The estimation sample contains 1,181 NEISS observations and 278 CPSRMS
observations, for a combined sample of 1,459.
