#!/usr/bin/env python3
"""Identity check for the joint ordered-logit scale implementation.

Data 1 is the final-model NEISS estimation sample. Data 2 is an exact copy of
Data 1. Both utilities use the same variables and the same beta parameters.
Data 1 has scale 1, while Data 2 has scale exp(LOG_SCALE_DATA2).

Because the observations and utility specification are identical, a correctly
implemented joint scale model should estimate LOG_SCALE_DATA2 close to zero,
which is equivalent to SCALE_DATA2 close to one.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import biogeme.biogeme as bio
import biogeme.database as db
import numpy as np
import pandas as pd
from biogeme.distributions import logisticcdf
from biogeme.expressions import Beta, Elem, Variable, exp, log
from biogeme.parameters import Parameters


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
DATA_FILE = PROJECT_ROOT / "Data" / "combined_modeling_ebike_only.csv"
OUTPUT_DIR = HERE / "results"
MODEL_NAME = "NEISS_duplicated_as_Data2_scale_identity_test"

VARIABLE_NAMES = [
    "environment_related",
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_above59",
    "dummy_female",
    "dummy_rural",
]


def prepare_identity_data(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Create Data 1 and an exactly identical Data 2 from the NEISS sample."""
    columns = ["severity_level", *VARIABLE_NAMES]
    data_1 = raw_data.loc[
        raw_data["dataset_origin"] == "NEISS", columns
    ].copy()
    for column in columns:
        data_1[column] = pd.to_numeric(data_1[column], errors="coerce")
    data_1 = data_1.dropna().reset_index(drop=True)

    data_1["IS_DATA2"] = 0
    data_2 = data_1.copy(deep=True)
    data_2["IS_DATA2"] = 1
    return pd.concat([data_1, data_2], ignore_index=True)


# Database variables.
Y = Variable("severity_level")
IS_DATA2 = Variable("IS_DATA2")
ENVIRONMENT = Variable("environment_related")
STREET = Variable("street_highway_dummy")
WET = Variable("dummy_wet")
AGE_UNDER18 = Variable("dummy_age_under18")
AGE_18_24 = Variable("dummy_age_18_24")
AGE_ABOVE59 = Variable("dummy_age_above59")
FEMALE = Variable("dummy_female")
RURAL = Variable("dummy_rural")

# The same beta parameters are used in Data 1 and Data 2.
B_ENVIRONMENT = Beta("B_ENVIRONMENT", 0, None, None, 0)
B_STREET = Beta("B_STREET", 0, None, None, 0)
B_WET = Beta("B_WET", 0, None, None, 0)
B_AGE_UNDER18 = Beta("B_AGE_UNDER18", 0, None, None, 0)
B_AGE_18_24 = Beta("B_AGE_18_24", 0, None, None, 0)
B_AGE_ABOVE59 = Beta("B_AGE_ABOVE59", 0, None, None, 0)
B_FEMALE = Beta("B_FEMALE", 0, None, None, 0)
B_RURAL = Beta("B_RURAL", 0, None, None, 0)

BASE_UTILITY = (
    B_ENVIRONMENT * ENVIRONMENT
    + B_STREET * STREET
    + B_WET * WET
    + B_AGE_UNDER18 * AGE_UNDER18
    + B_AGE_18_24 * AGE_18_24
    + B_AGE_ABOVE59 * AGE_ABOVE59
    + B_FEMALE * FEMALE
    + B_RURAL * RURAL
)

# Data 1 is the reference. Data 2 estimates a strictly positive scale.
UTILITY_DATA1 = BASE_UTILITY
LOG_SCALE_DATA2 = Beta("LOG_SCALE_DATA2", 0, None, None, 0)
SCALE_DATA2 = exp(LOG_SCALE_DATA2)
UTILITY_DATA2 = SCALE_DATA2 * BASE_UTILITY

# Each copy is allowed its own thresholds. With identical data, the estimated
# thresholds should also be effectively identical.
TAU1_DATA1 = Beta("TAU1_DATA1", 1, None, None, 0)
DELTA2_DATA1 = Beta("DELTA2_DATA1", 1, 0, None, 0)
TAU2_DATA1 = TAU1_DATA1 + DELTA2_DATA1

TAU1_DATA2 = Beta("TAU1_DATA2", 1, None, None, 0)
DELTA2_DATA2 = Beta("DELTA2_DATA2", 1, 0, None, 0)
TAU2_DATA2 = TAU1_DATA2 + DELTA2_DATA2


def ordered_log_probabilities(utility, tau1, tau2):
    """Three-category ordered-logit log-probabilities."""
    cdf1 = logisticcdf(utility - tau1)
    cdf2 = logisticcdf(utility - tau2)
    return {
        1: log(1 - cdf1),
        2: log(cdf1 - cdf2),
        3: log(cdf2),
    }


LOGPROB_DATA1 = ordered_log_probabilities(
    UTILITY_DATA1, TAU1_DATA1, TAU2_DATA1
)
LOGPROB_DATA2 = ordered_log_probabilities(
    UTILITY_DATA2, TAU1_DATA2, TAU2_DATA2
)

LOG_P_DATA1 = Elem(LOGPROB_DATA1, Y)
LOG_P_DATA2 = Elem(LOGPROB_DATA2, Y)

# Exactly one of the two identical-source likelihoods contributes on each row.
JOINT_LOG_LIKELIHOOD = (
    (1 - IS_DATA2) * LOG_P_DATA1 + IS_DATA2 * LOG_P_DATA2
)


@contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    path.mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def parameter_table(results) -> pd.DataFrame:
    getter = getattr(results, "getEstimatedParameters", None) or getattr(
        results, "get_estimated_parameters"
    )
    table = getter()
    if "Name" in table.columns:
        table = table.set_index("Name")
    return table


def main() -> None:
    raw_data = pd.read_csv(DATA_FILE)
    identity_data = prepare_identity_data(raw_data)
    database = db.Database("scale_identity_data", identity_data)

    number_data1 = int((identity_data["IS_DATA2"] == 0).sum())
    number_data2 = int((identity_data["IS_DATA2"] == 1).sum())
    assert identity_data.loc[
        identity_data["IS_DATA2"] == 0,
        ["severity_level", *VARIABLE_NAMES],
    ].reset_index(drop=True).equals(
        identity_data.loc[
            identity_data["IS_DATA2"] == 1,
            ["severity_level", *VARIABLE_NAMES],
        ].reset_index(drop=True)
    )

    print(
        f"Identity data verified: Data 1={number_data1}, "
        f"Data 2={number_data2}, total={len(identity_data)}"
    )

    with working_directory(OUTPUT_DIR):
        biogeme_object = bio.BIOGEME(
            database,
            JOINT_LOG_LIKELIHOOD,
            parameters=Parameters(),
            optimization_algorithm="simple_bounds",
            generate_html=False,
            generate_yaml=False,
            save_iterations=False,
        )
        if hasattr(biogeme_object, "model_name"):
            biogeme_object.model_name = MODEL_NAME
        else:
            biogeme_object.modelName = MODEL_NAME
        results = biogeme_object.estimate()

        for old_html in OUTPUT_DIR.glob(f"{MODEL_NAME}*.html"):
            old_html.unlink()
        html_writer = getattr(results, "writeHtml", None) or getattr(
            results, "write_html", None
        )
        if html_writer:
            html_writer()

    estimates = parameter_table(results)
    estimates.to_csv(OUTPUT_DIR / f"{MODEL_NAME}_parameters.csv")

    log_scale = float(estimates.loc["LOG_SCALE_DATA2", "Value"])
    robust_se = float(estimates.loc["LOG_SCALE_DATA2", "Rob. Std err"])
    robust_p = float(estimates.loc["LOG_SCALE_DATA2", "Rob. p-value"])
    scale = float(np.exp(log_scale))
    ci_low = float(np.exp(log_scale - 1.96 * robust_se))
    ci_high = float(np.exp(log_scale + 1.96 * robust_se))

    summary = pd.DataFrame(
        {
            "quantity": [
                "Data 1 observations",
                "Data 2 observations",
                "Estimated log scale",
                "Estimated Data 2 scale",
                "Difference from 1",
                "Robust p-value for log scale = 0",
                "Approximate scale CI lower",
                "Approximate scale CI upper",
            ],
            "value": [
                number_data1,
                number_data2,
                log_scale,
                scale,
                scale - 1.0,
                robust_p,
                ci_low,
                ci_high,
            ],
        }
    )
    summary.to_csv(OUTPUT_DIR / "scale_identity_test_summary.csv", index=False)

    print(summary.to_string(index=False))
    print(f"Results written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
