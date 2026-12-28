#!/usr/bin/env python3
"""Scale identity test with Model-3-style separate beta coefficients.

Data 2 is an exact copy of Data 1. Coefficients are source-specific except for
environment_related, which is shared to identify the relative scale. This
mirrors the coefficient structure of the final joint Model 3.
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
OUTPUT_DIR = HERE / "separate_beta_results"
MODEL_NAME = "NEISS_duplicate_separate_betas_scale_identity_test"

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


# Observed variables.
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

# This single common coefficient anchors and identifies the relative scale.
B_ENVIRONMENT = Beta("B_ENVIRONMENT", 0, None, None, 0)

# Data 1 coefficients.
B_STREET_DATA1 = Beta("B_STREET_DATA1", 0, None, None, 0)
B_WET_DATA1 = Beta("B_WET_DATA1", 0, None, None, 0)
B_AGE_UNDER18_DATA1 = Beta("B_AGE_UNDER18_DATA1", 0, None, None, 0)
B_AGE_18_24_DATA1 = Beta("B_AGE_18_24_DATA1", 0, None, None, 0)
B_AGE_ABOVE59_DATA1 = Beta("B_AGE_ABOVE59_DATA1", 0, None, None, 0)
B_FEMALE_DATA1 = Beta("B_FEMALE_DATA1", 0, None, None, 0)
B_RURAL_DATA1 = Beta("B_RURAL_DATA1", 0, None, None, 0)

# Separate Data 2 coefficients.
B_STREET_DATA2 = Beta("B_STREET_DATA2", 0, None, None, 0)
B_WET_DATA2 = Beta("B_WET_DATA2", 0, None, None, 0)
B_AGE_UNDER18_DATA2 = Beta("B_AGE_UNDER18_DATA2", 0, None, None, 0)
B_AGE_18_24_DATA2 = Beta("B_AGE_18_24_DATA2", 0, None, None, 0)
B_AGE_ABOVE59_DATA2 = Beta("B_AGE_ABOVE59_DATA2", 0, None, None, 0)
B_FEMALE_DATA2 = Beta("B_FEMALE_DATA2", 0, None, None, 0)
B_RURAL_DATA2 = Beta("B_RURAL_DATA2", 0, None, None, 0)

UTILITY_DATA1 = (
    B_ENVIRONMENT * ENVIRONMENT
    + B_STREET_DATA1 * STREET
    + B_WET_DATA1 * WET
    + B_AGE_UNDER18_DATA1 * AGE_UNDER18
    + B_AGE_18_24_DATA1 * AGE_18_24
    + B_AGE_ABOVE59_DATA1 * AGE_ABOVE59
    + B_FEMALE_DATA1 * FEMALE
    + B_RURAL_DATA1 * RURAL
)

UTILITY_DATA2_WITHOUT_SCALE = (
    B_ENVIRONMENT * ENVIRONMENT
    + B_STREET_DATA2 * STREET
    + B_WET_DATA2 * WET
    + B_AGE_UNDER18_DATA2 * AGE_UNDER18
    + B_AGE_18_24_DATA2 * AGE_18_24
    + B_AGE_ABOVE59_DATA2 * AGE_ABOVE59
    + B_FEMALE_DATA2 * FEMALE
    + B_RURAL_DATA2 * RURAL
)

# Data 1 is the reference scale; Data 2 has the estimated positive scale.
LOG_SCALE_DATA2 = Beta("LOG_SCALE_DATA2", 0, None, None, 0)
SCALE_DATA2 = exp(LOG_SCALE_DATA2)
UTILITY_DATA2 = SCALE_DATA2 * UTILITY_DATA2_WITHOUT_SCALE

# Source-specific ordered thresholds, as in the final joint model.
TAU1_DATA1 = Beta("TAU1_DATA1", 1, None, None, 0)
DELTA2_DATA1 = Beta("DELTA2_DATA1", 1, 0, None, 0)
TAU2_DATA1 = TAU1_DATA1 + DELTA2_DATA1

TAU1_DATA2 = Beta("TAU1_DATA2", 1, None, None, 0)
DELTA2_DATA2 = Beta("DELTA2_DATA2", 1, 0, None, 0)
TAU2_DATA2 = TAU1_DATA2 + DELTA2_DATA2


def ordered_log_probabilities(utility, tau1, tau2):
    cdf1 = logisticcdf(utility - tau1)
    cdf2 = logisticcdf(utility - tau2)
    return {
        1: log(1 - cdf1),
        2: log(cdf1 - cdf2),
        3: log(cdf2),
    }


LOG_P_DATA1 = Elem(
    ordered_log_probabilities(UTILITY_DATA1, TAU1_DATA1, TAU2_DATA1), Y
)
LOG_P_DATA2 = Elem(
    ordered_log_probabilities(UTILITY_DATA2, TAU1_DATA2, TAU2_DATA2), Y
)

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
    database = db.Database("separate_beta_identity_data", identity_data)

    data_1 = identity_data.loc[identity_data["IS_DATA2"] == 0]
    data_2 = identity_data.loc[identity_data["IS_DATA2"] == 1]
    assert data_1[["severity_level", *VARIABLE_NAMES]].reset_index(
        drop=True
    ).equals(
        data_2[["severity_level", *VARIABLE_NAMES]].reset_index(drop=True)
    )
    print(
        f"Identical samples verified: Data 1={len(data_1)}, "
        f"Data 2={len(data_2)}, total={len(identity_data)}"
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
                len(data_1),
                len(data_2),
                log_scale,
                scale,
                scale - 1.0,
                robust_p,
                np.exp(log_scale - 1.96 * robust_se),
                np.exp(log_scale + 1.96 * robust_se),
            ],
        }
    )
    summary.to_csv(
        OUTPUT_DIR / "separate_beta_scale_identity_summary.csv", index=False
    )
    print(summary.to_string(index=False))
    print(f"Results written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
