#!/usr/bin/env python3
"""Standalone joint NEISS-CPSRMS ordered-logit models for advisor review.

The script is intentionally self-contained: it imports no project modeling
code.  It estimates the two final joint specifications using:

1. a distinct latent utility for NEISS (Model 1 source),
2. a distinct latent utility for CPSRMS (Model 2 source),
3. mutually exclusive source availability,
4. source-specific ordered thresholds, and
5. an estimated CPSRMS-to-NEISS relative scale.

Model 3 unifies only the environment coefficient, which identifies the
relative scale. Model 4 additionally unifies wet condition and age 18--24.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import biogeme.biogeme as bio
import biogeme.database as db
from biogeme import models
from biogeme.expressions import Beta, Variable, exp, log
from biogeme.parameters import Parameters
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Files and final specifications
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DATA_FILE = PROJECT_ROOT / "Data" / "combined_modeling_ebike_only.csv"
OUTPUT_DIR = HERE / "results"

CATEGORIES = [1, 2, 3]  # Mild, moderate, severe

# Utility 1: variables retained for NEISS in the joint model.
MODEL_1_NEISS_VARIABLES = [
    "environment_related",
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_above59",
    "dummy_female",
    "dummy_rural",
]

# Utility 2: variables retained for CPSRMS in the joint model.
MODEL_2_CPSRMS_VARIABLES = [
    "environment_related",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "human_related",
    "equipment_related",
    "recreation_sport_dummy",
    "dummy_season_spring",
    "dummy_weekend",
]

# A shared coefficient is required to identify a relative scale. Model 4 adds
# equality restrictions that passed the likelihood-ratio tests.
MODEL_3_UNIFIED = {"environment_related"}
MODEL_4_UNIFIED = {
    "environment_related",
    "dummy_wet",
    "dummy_age_18_24",
}


# ---------------------------------------------------------------------------
# 2. Data preparation and source-specific choice availability
# ---------------------------------------------------------------------------

def prepare_joint_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Pool the two source samples and construct source-specific choices."""
    all_variables = sorted(
        set(MODEL_1_NEISS_VARIABLES) | set(MODEL_2_CPSRMS_VARIABLES)
    )
    source_parts: list[pd.DataFrame] = []

    for source, source_variables in (
        ("NEISS", MODEL_1_NEISS_VARIABLES),
        ("CPSRMS", MODEL_2_CPSRMS_VARIABLES),
    ):
        # Missingness is evaluated only for variables used by this source.
        columns = ["severity_level", *source_variables]
        part = raw.loc[raw["dataset_origin"] == source, columns].copy()
        for column in columns:
            part[column] = pd.to_numeric(part[column], errors="coerce")
        part = part.dropna().reset_index(drop=True)

        # Variables absent from a source utility are filled with zero so both
        # samples can be stored in one Biogeme database.
        for variable in all_variables:
            if variable not in source_variables:
                part[variable] = 0.0

        part["IS_CPSRMS"] = int(source == "CPSRMS")

        # Choice IDs 1--3 belong to Utility 1 (NEISS). Choice IDs 4--6
        # belong to Utility 2 (CPSRMS). This permits literal availability:
        # only one three-category outcome set is available on each row.
        part["SOURCE_SEVERITY_CHOICE"] = (
            part["severity_level"] + 3 * part["IS_CPSRMS"]
        ).astype(int)
        source_parts.append(
            part[
                [
                    "severity_level",
                    "IS_CPSRMS",
                    "SOURCE_SEVERITY_CHOICE",
                    *all_variables,
                ]
            ]
        )

    return pd.concat(source_parts, ignore_index=True)


# ---------------------------------------------------------------------------
# 3. Parameter names and the two distinct utility functions
# ---------------------------------------------------------------------------

def generic_beta_name(variable: str) -> str:
    return f"B_{variable.upper()}"


def beta_for_source(variable: str, source: str, unified: set[str]) -> Beta:
    """Return a shared beta or a source-specific beta."""
    if variable in unified:
        name = generic_beta_name(variable)
    else:
        name = f"{generic_beta_name(variable)}_{source}"
    return Beta(name, 0, None, None, 0)


def model_1_neiss_utility(unified: set[str]):
    """Latent severity utility available only for NEISS observations."""
    utility = 0
    for variable in MODEL_1_NEISS_VARIABLES:
        utility += (
            beta_for_source(variable, "NEISS", unified) * Variable(variable)
        )
    return utility


def model_2_cpsrms_utility(unified: set[str]):
    """Latent severity utility available only for CPSRMS observations."""
    utility = 0
    for variable in MODEL_2_CPSRMS_VARIABLES:
        utility += (
            beta_for_source(variable, "CPSRMS", unified) * Variable(variable)
        )

    # NEISS is the reference scale (mu_NEISS = 1). Positivity is imposed by
    # estimating log(mu_CPSRMS / mu_NEISS) and exponentiating it.
    log_relative_scale = Beta("LOG_MORIKAWA_RATIO", 0, None, None, 0)
    relative_scale = exp(log_relative_scale)
    return relative_scale * utility


# ---------------------------------------------------------------------------
# 4. Ordered-logit probabilities and joint availability likelihood
# ---------------------------------------------------------------------------

def ordered_probabilities(latent_utility, first_threshold: Beta):
    """Call ordered_logit under either Biogeme 3.2 or 3.3 syntax."""
    try:
        # Biogeme 3.2.x installed for this project.
        return models.ordered_logit(
            latent_utility, CATEGORIES, first_threshold
        )
    except TypeError:
        # Biogeme 3.3.x adds an explicit ordered-response scale argument.
        # It is fixed to one here because the cross-source relative scale is
        # already included in the CPSRMS utility above.
        return models.ordered_logit(
            latent_utility, 1.0, CATEGORIES, first_threshold
        )


def joint_log_likelihood(unified: set[str]):
    """Construct a joint likelihood with two mutually exclusive utilities."""
    utility_model_1 = model_1_neiss_utility(unified)
    utility_model_2 = model_2_cpsrms_utility(unified)

    probability_model_1 = ordered_probabilities(
        utility_model_1,
        Beta("TAU_NEISS", 1, None, None, 0),
    )
    probability_model_2 = ordered_probabilities(
        utility_model_2,
        Beta("TAU_CPSRMS", -1, None, None, 0),
    )

    # The source indicator creates two mutually exclusive availability rules.
    model_2_available = Variable("IS_CPSRMS")
    model_1_available = 1 - model_2_available

    # For an ordered model, each latent utility generates three outcome
    # probabilities. We represent them as six source-specific alternatives.
    # Using log(probability) as the logit utility is exact here because the
    # three probabilities within the available source sum to one.
    log_probability_utilities = {
        1: log(probability_model_1[1]),
        2: log(probability_model_1[2]),
        3: log(probability_model_1[3]),
        4: log(probability_model_2[1]),
        5: log(probability_model_2[2]),
        6: log(probability_model_2[3]),
    }
    availability = {
        1: model_1_available,
        2: model_1_available,
        3: model_1_available,
        4: model_2_available,
        5: model_2_available,
        6: model_2_available,
    }

    return models.loglogit(
        log_probability_utilities,
        availability,
        Variable("SOURCE_SEVERITY_CHOICE"),
    )


# ---------------------------------------------------------------------------
# 5. Estimation and output
# ---------------------------------------------------------------------------

@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    path.mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def estimated_parameters(results) -> pd.DataFrame:
    getter = getattr(results, "getEstimatedParameters", None) or getattr(
        results, "get_estimated_parameters"
    )
    table = getter()
    if "Name" in table.columns:
        table = table.set_index("Name")
    return table


def estimate_one_joint_model(
    data: pd.DataFrame,
    model_name: str,
    unified: set[str],
) -> pd.DataFrame:
    """Estimate one specification and write its HTML and parameter CSV."""
    database = db.Database(model_name, data)
    loglike = joint_log_likelihood(unified)

    with working_directory(OUTPUT_DIR):
        # Keep this review folder readable when the script is rerun.
        for pattern in (f"{model_name}*.html", f"{model_name}*.pickle"):
            for previous_output in OUTPUT_DIR.glob(pattern):
                previous_output.unlink()
        biogeme = bio.BIOGEME(
            database,
            loglike,
            parameters=Parameters(),
            optimization_algorithm="simple_bounds",
            generate_html=False,
            generate_yaml=False,
            save_iterations=False,
        )
        if hasattr(biogeme, "model_name"):
            biogeme.model_name = model_name
        else:
            biogeme.modelName = model_name
        results = biogeme.estimate()

        html_writer = getattr(results, "writeHtml", None) or getattr(
            results, "write_html", None
        )
        if html_writer:
            # Some Biogeme versions create an HTML file during estimation even
            # when generation is disabled. Remove it before the explicit write
            # so Biogeme does not create a redundant ~00 copy.
            for previous_html in OUTPUT_DIR.glob(f"{model_name}*.html"):
                previous_html.unlink()
            html_writer()

    parameters = estimated_parameters(results)
    parameters.to_csv(OUTPUT_DIR / f"{model_name}_parameters.csv")
    return parameters


def main() -> None:
    raw = pd.read_csv(DATA_FILE)
    joint_data = prepare_joint_data(raw)

    print(
        "Joint sample:",
        f"NEISS={(joint_data['IS_CPSRMS'] == 0).sum()},",
        f"CPSRMS={(joint_data['IS_CPSRMS'] == 1).sum()},",
        f"total={len(joint_data)}",
    )

    specifications = {
        "Model_3_Joint_two_utilities": MODEL_3_UNIFIED,
        "Model_4_Joint_partially_unified_two_utilities": MODEL_4_UNIFIED,
    }
    for model_name, unified in specifications.items():
        print(f"Estimating {model_name}; unified={sorted(unified)}")
        parameters = estimate_one_joint_model(joint_data, model_name, unified)
        print(parameters[["Value", "Rob. Std err", "Rob. p-value"]].to_string())

    print(f"Results written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
