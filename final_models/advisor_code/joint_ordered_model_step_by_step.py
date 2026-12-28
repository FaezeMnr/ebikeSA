#!/usr/bin/env python3
"""Step-by-step joint NEISS-CPSRMS ordered-logit model.

This advisor-facing script deliberately favors explicit equations over compact
loops.  Change MODEL_TO_ESTIMATE to 3 or 4 below, then run this file.

Important data structure: NEISS and CPSRMS observations are pooled, not paired.
Consequently, each row contributes either its NEISS log probability or its
CPSRMS log probability.  It must not contribute both probabilities.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import biogeme.biogeme as bio
import biogeme.database as db
import pandas as pd
from biogeme.distributions import logisticcdf
from biogeme.expressions import Beta, Elem, Variable, exp, log
from biogeme.parameters import Parameters

# Biogeme 3.3 provides this explicit-threshold helper.  The project currently
# uses Biogeme 3.2, so the small mathematically identical fallback below keeps
# this standalone example runnable in either version.
try:
    from biogeme.models.ordered import log_ordered_logit_from_thresholds
except ImportError:
    log_ordered_logit_from_thresholds = None


# Choose the specification to estimate:
#   3 = separate coefficients except for environment
#   4 = additionally unify wet condition and age 18--24
MODEL_TO_ESTIMATE = 3

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DATA_FILE = PROJECT_ROOT / "Data" / "combined_modeling_ebike_only.csv"
OUTPUT_DIR = HERE / "step_by_step_results"


# ---------------------------------------------------------------------------
# 0. Prepare the pooled data
# ---------------------------------------------------------------------------

NEISS_COLUMNS = [
    "environment_related",
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_above59",
    "dummy_female",
    "dummy_rural",
]

CPSRMS_COLUMNS = [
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

ALL_EXPLANATORY_COLUMNS = sorted(set(NEISS_COLUMNS) | set(CPSRMS_COLUMNS))


def prepare_pooled_data(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Keep each source's complete cases and stack the two source samples."""
    pooled_parts = []

    for source_name, required_variables in (
        ("NEISS", NEISS_COLUMNS),
        ("CPSRMS", CPSRMS_COLUMNS),
    ):
        required_columns = ["severity_level", *required_variables]
        source_data = raw_data.loc[
            raw_data["dataset_origin"] == source_name, required_columns
        ].copy()

        for column in required_columns:
            source_data[column] = pd.to_numeric(
                source_data[column], errors="coerce"
            )
        source_data = source_data.dropna().reset_index(drop=True)

        # A variable that is not in one source's utility is set to zero in that
        # source. This allows both sources to live in one Biogeme database.
        for column in ALL_EXPLANATORY_COLUMNS:
            if column not in source_data.columns:
                source_data[column] = 0.0

        source_data["IS_CPSRMS"] = int(source_name == "CPSRMS")
        pooled_parts.append(
            source_data[
                ["severity_level", "IS_CPSRMS", *ALL_EXPLANATORY_COLUMNS]
            ]
        )

    return pd.concat(pooled_parts, ignore_index=True)


# ---------------------------------------------------------------------------
# 1. Define independent variables and the observed ordinal outcome
# ---------------------------------------------------------------------------

ENVIRONMENT_RELATED = Variable("environment_related")
STREET_HIGHWAY = Variable("street_highway_dummy")
WET = Variable("dummy_wet")
AGE_UNDER18 = Variable("dummy_age_under18")
AGE_18_24 = Variable("dummy_age_18_24")
AGE_ABOVE59 = Variable("dummy_age_above59")
FEMALE = Variable("dummy_female")
RURAL = Variable("dummy_rural")

HUMAN_RELATED = Variable("human_related")
EQUIPMENT_RELATED = Variable("equipment_related")
RECREATION = Variable("recreation_sport_dummy")
SPRING = Variable("dummy_season_spring")
WEEKEND = Variable("dummy_weekend")

OUTCOME = Variable("severity_level")       # Values 1, 2, or 3
IS_CPSRMS = Variable("IS_CPSRMS")          # 0 for NEISS; 1 for CPSRMS


# ---------------------------------------------------------------------------
# 2. Define structural parameters and two latent utility functions
# ---------------------------------------------------------------------------

# Environment is unified in both joint Models 3 and 4. A common coefficient is
# needed to identify the relative scale between the two datasets.
B_ENVIRONMENT = Beta("B_ENVIRONMENT_RELATED", 0, None, None, 0)

# NEISS-only or NEISS-specific coefficients.
B_STREET_NEISS = Beta("B_STREET_HIGHWAY_DUMMY_NEISS", 0, None, None, 0)
B_AGE_UNDER18_NEISS = Beta("B_DUMMY_AGE_UNDER18_NEISS", 0, None, None, 0)
B_AGE_ABOVE59_NEISS = Beta("B_DUMMY_AGE_ABOVE59_NEISS", 0, None, None, 0)
B_FEMALE_NEISS = Beta("B_DUMMY_FEMALE_NEISS", 0, None, None, 0)
B_RURAL_NEISS = Beta("B_DUMMY_RURAL_NEISS", 0, None, None, 0)

# CPSRMS-only or CPSRMS-specific coefficients.
B_AGE_UNDER18_CPSRMS = Beta(
    "B_DUMMY_AGE_UNDER18_CPSRMS", 0, None, None, 0
)
B_HUMAN_CPSRMS = Beta("B_HUMAN_RELATED_CPSRMS", 0, None, None, 0)
B_EQUIPMENT_CPSRMS = Beta("B_EQUIPMENT_RELATED_CPSRMS", 0, None, None, 0)
B_RECREATION_CPSRMS = Beta(
    "B_RECREATION_SPORT_DUMMY_CPSRMS", 0, None, None, 0
)
B_SPRING_CPSRMS = Beta("B_DUMMY_SEASON_SPRING_CPSRMS", 0, None, None, 0)
B_WEEKEND_CPSRMS = Beta("B_DUMMY_WEEKEND_CPSRMS", 0, None, None, 0)

# Model 3 estimates separate wet and age-18--24 coefficients. Model 4 imposes
# one common coefficient for each variable across the two datasets.
if MODEL_TO_ESTIMATE == 3:
    B_WET_NEISS = Beta("B_DUMMY_WET_NEISS", 0, None, None, 0)
    B_WET_CPSRMS = Beta("B_DUMMY_WET_CPSRMS", 0, None, None, 0)
    B_AGE_18_24_NEISS = Beta("B_DUMMY_AGE_18_24_NEISS", 0, None, None, 0)
    B_AGE_18_24_CPSRMS = Beta("B_DUMMY_AGE_18_24_CPSRMS", 0, None, None, 0)
elif MODEL_TO_ESTIMATE == 4:
    B_WET_SHARED = Beta("B_DUMMY_WET", 0, None, None, 0)
    B_WET_NEISS = B_WET_SHARED
    B_WET_CPSRMS = B_WET_SHARED

    B_AGE_18_24_SHARED = Beta("B_DUMMY_AGE_18_24", 0, None, None, 0)
    B_AGE_18_24_NEISS = B_AGE_18_24_SHARED
    B_AGE_18_24_CPSRMS = B_AGE_18_24_SHARED
else:
    raise ValueError("MODEL_TO_ESTIMATE must be 3 or 4")

# Utility 1: available only to NEISS observations.
continuous_NEISS = (
    B_ENVIRONMENT * ENVIRONMENT_RELATED
    + B_STREET_NEISS * STREET_HIGHWAY
    + B_WET_NEISS * WET
    + B_AGE_UNDER18_NEISS * AGE_UNDER18
    + B_AGE_18_24_NEISS * AGE_18_24
    + B_AGE_ABOVE59_NEISS * AGE_ABOVE59
    + B_FEMALE_NEISS * FEMALE
    + B_RURAL_NEISS * RURAL
)

# Utility 2: available only to CPSRMS observations.
continuous_CPSRMS_without_scale = (
    B_ENVIRONMENT * ENVIRONMENT_RELATED
    + B_WET_CPSRMS * WET
    + B_AGE_UNDER18_CPSRMS * AGE_UNDER18
    + B_AGE_18_24_CPSRMS * AGE_18_24
    + B_HUMAN_CPSRMS * HUMAN_RELATED
    + B_EQUIPMENT_CPSRMS * EQUIPMENT_RELATED
    + B_RECREATION_CPSRMS * RECREATION
    + B_SPRING_CPSRMS * SPRING
    + B_WEEKEND_CPSRMS * WEEKEND
)


# ---------------------------------------------------------------------------
# 3. Define ordered thresholds (cut-points)
# ---------------------------------------------------------------------------

# For each source, the second threshold is the first plus a nonnegative
# increment. This guarantees TAU_2 >= TAU_1 during estimation.
TAU_1_NEISS = Beta("TAU_NEISS", 1, None, None, 0)
DELTA_2_NEISS = Beta("TAU_NEISS_diff_2", 1, 0, None, 0)
TAU_2_NEISS = TAU_1_NEISS + DELTA_2_NEISS

TAU_1_CPSRMS = Beta("TAU_CPSRMS", -1, None, None, 0)
DELTA_2_CPSRMS = Beta("TAU_CPSRMS_diff_2", 1, 0, None, 0)
TAU_2_CPSRMS = TAU_1_CPSRMS + DELTA_2_CPSRMS


# ---------------------------------------------------------------------------
# 4. Define the relative scale parameter
# ---------------------------------------------------------------------------

# NEISS is the reference scale and is fixed to 1. The exponential guarantees
# that the estimated CPSRMS-to-NEISS scale ratio remains positive.
SCALE_NEISS = 1.0
LOG_RELATIVE_SCALE = Beta("LOG_MORIKAWA_RATIO", 0, None, None, 0)
SCALE_CPSRMS = exp(LOG_RELATIVE_SCALE)

# This is the same scale convention as the existing final models: scale the
# CPSRMS utility while keeping the ordered-error scale fixed to one.
continuous_NEISS_scaled = SCALE_NEISS * continuous_NEISS
continuous_CPSRMS_scaled = SCALE_CPSRMS * continuous_CPSRMS_without_scale


# ---------------------------------------------------------------------------
# 5. Build each source's ordered-logit log-probabilities
# ---------------------------------------------------------------------------

def explicit_ordered_log_probabilities(
    continuous_value, threshold_1, threshold_2
):
    """Return {category: log(probability)} using explicit cut-points."""
    if log_ordered_logit_from_thresholds is not None:
        # Biogeme 3.3 syntax from the official ordered-model documentation.
        return log_ordered_logit_from_thresholds(
            continuous_value=continuous_value,
            scale_parameter=1.0,
            list_of_discrete_values=[1, 2, 3],
            threshold_parameters=[threshold_1, threshold_2],
        )

    # Biogeme 3.2 fallback: the same three ordered-logit equations written
    # explicitly. F(z) is the standard logistic cumulative distribution.
    cdf_at_threshold_1 = logisticcdf(continuous_value - threshold_1)
    cdf_at_threshold_2 = logisticcdf(continuous_value - threshold_2)
    return {
        1: log(1 - cdf_at_threshold_1),
        2: log(cdf_at_threshold_1 - cdf_at_threshold_2),
        3: log(cdf_at_threshold_2),
    }


logprob_NEISS_dict = explicit_ordered_log_probabilities(
    continuous_NEISS_scaled,
    TAU_1_NEISS,
    TAU_2_NEISS,
)

logprob_CPSRMS_dict = explicit_ordered_log_probabilities(
    continuous_CPSRMS_scaled,
    TAU_1_CPSRMS,
    TAU_2_CPSRMS,
)


# ---------------------------------------------------------------------------
# 6. Select the probability of the observed severity category
# ---------------------------------------------------------------------------

log_p_NEISS = Elem(logprob_NEISS_dict, OUTCOME)
log_p_CPSRMS = Elem(logprob_CPSRMS_dict, OUTCOME)


# ---------------------------------------------------------------------------
# 7. Form the pooled joint likelihood using source availability
# ---------------------------------------------------------------------------

NEISS_AVAILABLE = 1 - IS_CPSRMS
CPSRMS_AVAILABLE = IS_CPSRMS

# On a NEISS row: 1 * log_p_NEISS + 0 * log_p_CPSRMS.
# On a CPSRMS row: 0 * log_p_NEISS + 1 * log_p_CPSRMS.
# Therefore, each pooled row contributes exactly one source likelihood.
joint_log_likelihood = (
    NEISS_AVAILABLE * log_p_NEISS
    + CPSRMS_AVAILABLE * log_p_CPSRMS
)


# ---------------------------------------------------------------------------
# 8. Estimate the selected joint model
# ---------------------------------------------------------------------------

@contextmanager
def working_directory(path: Path):
    previous_directory = Path.cwd()
    path.mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous_directory)


def get_parameter_table(results) -> pd.DataFrame:
    getter = getattr(results, "getEstimatedParameters", None) or getattr(
        results, "get_estimated_parameters"
    )
    parameter_table = getter()
    if "Name" in parameter_table.columns:
        parameter_table = parameter_table.set_index("Name")
    return parameter_table


def main() -> None:
    raw_data = pd.read_csv(DATA_FILE)
    pooled_data = prepare_pooled_data(raw_data)
    database = db.Database("NEISS_CPSRMS_joint", pooled_data)

    model_name = f"Model_{MODEL_TO_ESTIMATE}_step_by_step_joint"
    print(
        f"Estimating {model_name}: "
        f"NEISS={(pooled_data['IS_CPSRMS'] == 0).sum()}, "
        f"CPSRMS={(pooled_data['IS_CPSRMS'] == 1).sum()}, "
        f"total={len(pooled_data)}"
    )

    with working_directory(OUTPUT_DIR):
        biogeme_object = bio.BIOGEME(
            database,
            joint_log_likelihood,
            parameters=Parameters(),
            optimization_algorithm="simple_bounds",
            generate_html=False,
            generate_yaml=False,
            save_iterations=False,
        )
        if hasattr(biogeme_object, "model_name"):
            biogeme_object.model_name = model_name
        else:
            biogeme_object.modelName = model_name

        results = biogeme_object.estimate()

        # Write one readable HTML report for the selected specification.
        for old_html in OUTPUT_DIR.glob(f"{model_name}*.html"):
            old_html.unlink()
        html_writer = getattr(results, "writeHtml", None) or getattr(
            results, "write_html", None
        )
        if html_writer:
            html_writer()

    parameter_table = get_parameter_table(results)
    parameter_table.to_csv(OUTPUT_DIR / f"{model_name}_parameters.csv")
    print(parameter_table[["Value", "Rob. Std err", "Rob. p-value"]])
    print(f"Results written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
