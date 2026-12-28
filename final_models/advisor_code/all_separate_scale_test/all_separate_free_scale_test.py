#!/usr/bin/env python3
"""Diagnostic: all coefficients separate while estimating a relative scale.

This deliberately unidentified specification is estimated from three starting
values for log(scale). If scale is not identified, the optimizer can return
different scale/coefficient decompositions with essentially the same maximum
log likelihood and effective CPSRMS coefficients.

Each source utility exactly matches its independent final specification. This
allows a direct comparison of scale * joint CPSRMS beta with Model 2's beta.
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
MODEL1_PARAMETERS = (
    PROJECT_ROOT
    / "final_models/revised_final_models/results/Model_1_NEISS_revised_parameters.csv"
)
MODEL2_PARAMETERS = (
    PROJECT_ROOT
    / "final_models/revised_final_models/results/Model_2_CPSRMS_revised_parameters.csv"
)

NEISS_VARIABLES = [
    "environment_related",
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_above59",
    "dummy_female",
    "dummy_rural",
    "dummy_race_black",
]

CPSRMS_VARIABLES = [
    "environment_related",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_above59",
    "human_related",
    "equipment_related",
    "recreation_sport_dummy",
    "dummy_season_spring",
    "dummy_weekend",
]

ALL_VARIABLES = sorted(set(NEISS_VARIABLES) | set(CPSRMS_VARIABLES))
STARTING_LOG_SCALES = [-1.0, 0.0, 1.0]


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for source, source_variables in (
        ("NEISS", NEISS_VARIABLES),
        ("CPSRMS", CPSRMS_VARIABLES),
    ):
        columns = ["severity_level", *source_variables]
        part = raw.loc[raw["dataset_origin"] == source, columns].copy()
        for column in columns:
            part[column] = pd.to_numeric(part[column], errors="coerce")
        part = part.dropna().reset_index(drop=True)
        for variable in ALL_VARIABLES:
            if variable not in part.columns:
                part[variable] = 0.0
        part["IS_CPSRMS"] = int(source == "CPSRMS")
        parts.append(part[["severity_level", "IS_CPSRMS", *ALL_VARIABLES]])
    return pd.concat(parts, ignore_index=True)


X = {name: Variable(name) for name in ALL_VARIABLES}
Y = Variable("severity_level")
IS_CPSRMS = Variable("IS_CPSRMS")


def ordered_log_probabilities(utility, tau1, tau2):
    cdf1 = logisticcdf(utility - tau1)
    cdf2 = logisticcdf(utility - tau2)
    return {
        1: log(1 - cdf1),
        2: log(cdf1 - cdf2),
        3: log(cdf2),
    }


def build_likelihood(starting_log_scale: float):
    """Build a likelihood with no coefficient shared across datasets."""
    beta_neiss = {
        variable: Beta(
            f"B_{variable.upper()}_NEISS", 0, None, None, 0
        )
        for variable in NEISS_VARIABLES
    }
    beta_cpsrms = {
        variable: Beta(
            f"B_{variable.upper()}_CPSRMS", 0, None, None, 0
        )
        for variable in CPSRMS_VARIABLES
    }

    utility_neiss = sum(
        beta_neiss[variable] * X[variable]
        for variable in NEISS_VARIABLES
    )
    utility_cpsrms_unscaled = sum(
        beta_cpsrms[variable] * X[variable]
        for variable in CPSRMS_VARIABLES
    )

    log_scale = Beta(
        "LOG_SCALE_CPSRMS", starting_log_scale, None, None, 0
    )
    utility_cpsrms = exp(log_scale) * utility_cpsrms_unscaled

    tau_neiss = Beta("TAU_NEISS", 1, None, None, 0)
    delta_neiss = Beta("TAU_NEISS_diff_2", 1, 0, None, 0)
    tau_cpsrms = Beta("TAU_CPSRMS", -1, None, None, 0)
    delta_cpsrms = Beta("TAU_CPSRMS_diff_2", 1, 0, None, 0)

    log_p_neiss = Elem(
        ordered_log_probabilities(
            utility_neiss, tau_neiss, tau_neiss + delta_neiss
        ),
        Y,
    )
    log_p_cpsrms = Elem(
        ordered_log_probabilities(
            utility_cpsrms, tau_cpsrms, tau_cpsrms + delta_cpsrms
        ),
        Y,
    )
    return (1 - IS_CPSRMS) * log_p_neiss + IS_CPSRMS * log_p_cpsrms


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


def estimate_from_start(database, starting_log_scale: float):
    label = str(starting_log_scale).replace("-", "minus_").replace(".", "p")
    model_name = f"all_separate_scale_start_{label}"
    likelihood = build_likelihood(starting_log_scale)

    with working_directory(OUTPUT_DIR):
        biogeme_object = bio.BIOGEME(
            database,
            likelihood,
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

    estimates = parameter_table(results)
    estimates.to_csv(OUTPUT_DIR / f"{model_name}_parameters.csv")

    estimated_log_scale = float(
        estimates.loc["LOG_SCALE_CPSRMS", "Value"]
    )
    scale = float(np.exp(estimated_log_scale))
    effective = {}
    for variable in CPSRMS_VARIABLES:
        parameter = f"B_{variable.upper()}_CPSRMS"
        raw_beta = float(estimates.loc[parameter, "Value"])
        effective[variable] = scale * raw_beta

    return {
        "start_log_scale": starting_log_scale,
        "estimated_log_scale": estimated_log_scale,
        "estimated_scale": scale,
        "final_log_likelihood": float(results.data.logLike),
        "converged": bool(results.data.convergence),
        "estimates": estimates,
        "effective": effective,
    }


def main() -> None:
    raw = pd.read_csv(DATA_FILE)
    data = prepare_data(raw)
    database = db.Database("all_separate_scale_test", data)
    print(
        f"Sample: NEISS={(data['IS_CPSRMS'] == 0).sum()}, "
        f"CPSRMS={(data['IS_CPSRMS'] == 1).sum()}, total={len(data)}"
    )

    runs = []
    for starting_value in STARTING_LOG_SCALES:
        print(f"Estimating from LOG_SCALE_CPSRMS={starting_value}")
        runs.append(estimate_from_start(database, starting_value))

    run_summary = pd.DataFrame(
        [
            {
                "starting_log_scale": run["start_log_scale"],
                "estimated_log_scale": run["estimated_log_scale"],
                "estimated_scale": run["estimated_scale"],
                "final_log_likelihood": run["final_log_likelihood"],
                "converged": run["converged"],
            }
            for run in runs
        ]
    )
    run_summary.to_csv(OUTPUT_DIR / "all_separate_scale_run_summary.csv", index=False)

    effective_table = pd.DataFrame(
        {
            f"start_{run['start_log_scale']}": run["effective"]
            for run in runs
        }
    )
    effective_table.index.name = "CPSRMS variable"
    effective_table.to_csv(
        OUTPUT_DIR / "effective_CPSRMS_coefficients_by_start.csv"
    )

    # Compare the identified products with the independently estimated Model 2
    # coefficients. The first unnamed CSV column contains parameter names.
    model2 = pd.read_csv(MODEL2_PARAMETERS, index_col=0)
    comparison_rows = []
    for variable in CPSRMS_VARIABLES:
        independent_name = f"B_{variable.upper()}"
        independent_value = float(model2.loc[independent_name, "Value"])
        row = {
            "variable": variable,
            "Model_2_independent_coefficient": independent_value,
        }
        for run in runs:
            label = f"start_{run['start_log_scale']}"
            effective_value = run["effective"][variable]
            row[f"{label}_scale_times_joint_beta"] = effective_value
            row[f"{label}_difference_from_Model_2"] = (
                effective_value - independent_value
            )
        comparison_rows.append(row)
    model2_comparison = pd.DataFrame(comparison_rows)
    model2_comparison.to_csv(
        OUTPUT_DIR / "Model_2_vs_scaled_joint_coefficients.csv", index=False
    )

    # Data 1 has scale one, so its joint coefficients should directly reproduce
    # independent Model 1 when its utility and estimation sample are identical.
    model1 = pd.read_csv(MODEL1_PARAMETERS, index_col=0)
    model1_rows = []
    for variable in NEISS_VARIABLES:
        independent_name = f"B_{variable.upper()}"
        independent_value = float(model1.loc[independent_name, "Value"])
        row = {
            "variable": variable,
            "Model_1_independent_coefficient": independent_value,
        }
        joint_name = f"B_{variable.upper()}_NEISS"
        for run in runs:
            label = f"start_{run['start_log_scale']}"
            joint_value = float(run["estimates"].loc[joint_name, "Value"])
            row[f"{label}_joint_coefficient"] = joint_value
            row[f"{label}_difference_from_Model_1"] = (
                joint_value - independent_value
            )
        model1_rows.append(row)
    pd.DataFrame(model1_rows).to_csv(
        OUTPUT_DIR / "Model_1_vs_joint_coefficients.csv", index=False
    )

    print("\nScale and likelihood results:")
    print(run_summary.to_string(index=False))
    print("\nEffective CPSRMS coefficients (scale times raw beta):")
    print(effective_table.to_string())
    print("\nModel 2 versus scale times joint CPSRMS coefficient:")
    print(model2_comparison.to_string(index=False))
    print(f"\nResults written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
