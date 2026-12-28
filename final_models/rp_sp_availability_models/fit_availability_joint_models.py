#!/usr/bin/env python3
"""Fit the joint ordered models using literal RP/SP-style availability.

This is a separate implementation of revised Models 3 and 4.  It follows
Michel Bierlaire's RP/SP advice literally: each data source receives its own
set of alternatives, and the alternatives belonging to the other source are
unavailable for the current observation.

For this ordered-response application, the six alternatives are:

    1--3: NEISS severity categories 1--3
    4--6: CPSRMS severity categories 1--3

The utility supplied to ``models.loglogit`` for each of these alternatives is
the logarithm of the corresponding ordered-logit probability.  Because the
three probabilities within each source sum to one, the availability-based
likelihood is exactly the selected ordered-logit likelihood for that source.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from biogeme import models
from biogeme.expressions import Beta, Variable, exp, log


HERE = Path(__file__).resolve().parent
REVISED_DIR = HERE.parent / "revised_final_models"
sys.path.insert(0, str(REVISED_DIR))
import fit_revised_models as revised  # noqa: E402


base = revised.base
RESULTS = HERE / "results"
CHOICE_COLUMN = "SOURCE_SEVERITY_CHOICE"
# Independent optimizer runs can stop at points that differ in the fourth
# decimal place while attaining the same likelihood to substantially better
# than one millionth.  This tolerance is only for the verification report; it
# does not affect estimation.
TOLERANCE = 1.0e-3


def availability_joint_frame(
    source_frames: dict[str, pd.DataFrame],
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
) -> pd.DataFrame:
    """Pool both sources and encode source-specific severity alternatives."""
    frame = revised.explicit_joint_frame(
        source_frames, neiss_predictors, cpsrms_predictors
    )
    # NEISS choices retain IDs 1, 2, 3. CPSRMS choices become IDs 4, 5, 6.
    frame[CHOICE_COLUMN] = (
        frame["severity_level"] + 3 * frame["IS_CPSRMS"]
    ).astype(int)
    return frame


def build_source_utilities(
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
    unified: set[str],
    *,
    with_scale: bool,
):
    """Build source-specific latent utilities with optional common betas."""
    utility_neiss = 0
    utility_cpsrms = 0

    for variable in neiss_predictors:
        parameter = (
            base.beta_name(variable)
            if variable in unified
            else base.beta_neiss(variable)
        )
        utility_neiss += Beta(parameter, 0, None, None, 0) * Variable(variable)

    for variable in cpsrms_predictors:
        parameter = (
            base.beta_name(variable)
            if variable in unified
            else base.beta_cpsrms(variable)
        )
        utility_cpsrms += Beta(parameter, 0, None, None, 0) * Variable(variable)

    if with_scale:
        utility_cpsrms *= exp(Beta(base.SCALE_PARAM, 0, None, None, 0))

    return utility_neiss, utility_cpsrms


def build_availability_loglike(
    neiss_predictors: list[str],
    cpsrms_predictors: list[str],
    unified: set[str],
    *,
    with_scale: bool = True,
):
    """Create a six-alternative likelihood with source availability flags."""
    if with_scale and not unified:
        raise ValueError("An estimated relative scale requires a unified coefficient")
    if not unified.issubset(set(neiss_predictors) & set(cpsrms_predictors)):
        raise ValueError("Unified variables must occur in both source utilities")

    utility_neiss, utility_cpsrms = build_source_utilities(
        neiss_predictors,
        cpsrms_predictors,
        unified,
        with_scale=with_scale,
    )
    probabilities_neiss = base.ordered_logit(
        utility_neiss, Beta("TAU_NEISS", 1, None, None, 0)
    )
    probabilities_cpsrms = base.ordered_logit(
        utility_cpsrms, Beta("TAU_CPSRMS", -1, None, None, 0)
    )

    is_cpsrms = Variable("IS_CPSRMS")
    is_neiss = 1 - is_cpsrms

    # The first three alternatives exist only for NEISS observations. The
    # second three exist only for CPSRMS observations, exactly as in a pooled
    # RP/SP model with source-specific alternative availability.
    log_probability_utilities = {
        1: log(probabilities_neiss[1]),
        2: log(probabilities_neiss[2]),
        3: log(probabilities_neiss[3]),
        4: log(probabilities_cpsrms[1]),
        5: log(probabilities_cpsrms[2]),
        6: log(probabilities_cpsrms[3]),
    }
    availability = {
        1: is_neiss,
        2: is_neiss,
        3: is_neiss,
        4: is_cpsrms,
        5: is_cpsrms,
        6: is_cpsrms,
    }
    return models.loglogit(
        log_probability_utilities,
        availability,
        Variable(CHOICE_COLUMN),
    )


def fit_availability_model(
    source_frames: dict[str, pd.DataFrame],
    unified: set[str],
    model_name: str,
) -> base.Fit:
    """Estimate one joint model using literal availability selection."""
    frame = availability_joint_frame(
        source_frames, revised.NEISS_JOINT, revised.CPSRMS_JOINT
    )
    loglike = build_availability_loglike(
        revised.NEISS_JOINT,
        revised.CPSRMS_JOINT,
        unified,
        with_scale=True,
    )
    fit = base.estimate(frame, loglike, model_name, RESULTS, html=True)
    fit.predictors = revised.NEISS_JOINT + revised.CPSRMS_JOINT
    return fit


def compare_with_existing(
    model_label: str,
    availability_fit: base.Fit,
    existing_csv: Path,
    existing_ll: float,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compare the literal availability estimates with the current model."""
    old = pd.read_csv(existing_csv, index_col=0).sort_index()
    new = availability_fit.parameters.sort_index()
    if list(old.index) != list(new.index):
        raise RuntimeError(f"{model_label}: parameter names differ")

    comparison = pd.DataFrame(index=old.index)
    comparison.index.name = "parameter"
    common_columns = [
        column
        for column in ("Value", "Rob. Std err", "Rob. t-test", "Rob. p-value")
        if column in old.columns and column in new.columns
    ]
    for column in common_columns:
        slug = column.lower().replace(".", "").replace(" ", "_").replace("-", "_")
        comparison[f"current_{slug}"] = old[column]
        comparison[f"availability_{slug}"] = new[column]
        comparison[f"absolute_difference_{slug}"] = np.abs(old[column] - new[column])

    coefficient_difference = float(comparison["absolute_difference_value"].max())
    ll_difference = abs(existing_ll - availability_fit.ll)
    summary = {
        "model": model_label,
        "N": int(base.general_stat(availability_fit.results, "Sample size")),
        "current_Elem_log_likelihood": existing_ll,
        "availability_log_likelihood": availability_fit.ll,
        "absolute_log_likelihood_difference": ll_difference,
        "maximum_absolute_coefficient_difference": coefficient_difference,
        "tolerance": TOLERANCE,
        "equivalent_within_tolerance": (
            ll_difference < TOLERANCE and coefficient_difference < TOLERANCE
        ),
    }
    return comparison, summary


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(revised.DATA)
    frames = {
        "NEISS": base.fixed_sample(raw, "NEISS", revised.NEISS_JOINT),
        "CPSRMS": base.fixed_sample(raw, "CPSRMS", revised.CPSRMS_JOINT),
    }

    definitions = [
        (
            "Model 3",
            revised.MODEL3_UNIFIED,
            "Model_3_Joint_literal_availability_ordered_logit",
            revised.RESULTS / "Model_3_Joint_revised_parameters.csv",
            -878.3857167423891,
        ),
        (
            "Model 4",
            {"environment_related", "dummy_wet", "dummy_age_18_24"},
            "Model_4_Joint_literal_availability_ordered_logit",
            revised.RESULTS / "Model_4_Joint_revised_parameters.csv",
            -878.4165155923114,
        ),
    ]

    summaries: list[dict[str, object]] = []
    specifications: dict[str, object] = {
        "source": "https://groups.google.com/g/biogeme/c/VrN-va-IyOQ",
        "choice_encoding": {
            "1": "NEISS severity 1",
            "2": "NEISS severity 2",
            "3": "NEISS severity 3",
            "4": "CPSRMS severity 1",
            "5": "CPSRMS severity 2",
            "6": "CPSRMS severity 3",
        },
        "availability": {
            "NEISS_rows": {"1": 1, "2": 1, "3": 1, "4": 0, "5": 0, "6": 0},
            "CPSRMS_rows": {"1": 0, "2": 0, "3": 0, "4": 1, "5": 1, "6": 1},
        },
        "relative_scale": "CPSRMS latent utility multiplied by exp(LOG_MORIKAWA_RATIO)",
    }

    for label, unified, model_name, existing_csv, existing_ll in definitions:
        fit = fit_availability_model(frames, unified, model_name)
        fit.parameters.to_csv(RESULTS / f"{model_name}_parameters.csv")
        comparison, summary = compare_with_existing(
            label, fit, existing_csv, existing_ll
        )
        comparison.to_csv(RESULTS / f"{model_name}_comparison_with_Elem.csv")
        summaries.append(summary)
        specifications[label] = {"unified_coefficients": sorted(unified)}

    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(RESULTS / "availability_equivalence_summary.csv", index=False)
    (RESULTS / "availability_specification.json").write_text(
        json.dumps(specifications, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS / "SUMMARY.txt").write_text(
        "LITERAL RP/SP-STYLE AVAILABILITY IMPLEMENTATION\n\n"
        "NEISS alternatives 1-3 are unavailable for CPSRMS rows; CPSRMS "
        "alternatives 4-6 are unavailable for NEISS rows. Existing model "
        "files were not changed.\n\n"
        + summary_frame.to_string(index=False)
        + "\n",
        encoding="utf-8",
    )
    print(summary_frame.to_string(index=False))
    if not bool(summary_frame["equivalent_within_tolerance"].all()):
        raise RuntimeError(
            "Availability and Elem estimates were not equivalent within tolerance"
        )


if __name__ == "__main__":
    main()
