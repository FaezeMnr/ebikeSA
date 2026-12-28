#!/usr/bin/env python3
"""Fit alternative joint models using age variables as scale anchors.

Candidate A shares only age under 18 across NEISS and CPSRMS.
Candidate B additionally shares age 18--24.

Every other coefficient and both ordered-threshold systems are source-specific.
The likelihood uses a literal Biogeme availability dictionary with three NEISS
outcomes and three CPSRMS outcomes.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import biogeme.biogeme as bio
import biogeme.database as db
import numpy as np
import pandas as pd
from biogeme import models
from biogeme.distributions import logisticcdf
from biogeme.expressions import Beta, Variable, exp, log
from biogeme.parameters import Parameters
from scipy.stats import chi2


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
DATA_FILE = PROJECT_ROOT / "Data" / "combined_modeling_ebike_only.csv"
OUTPUT_DIR = PROJECT_ROOT / "Results" / "age_anchor_models"
EXCEL_FILE = OUTPUT_DIR / "age_anchor_model_comparison.xlsx"

NEISS_VARIABLES = [
    "environment_related",
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_above59",
    "dummy_female",
    "dummy_rural",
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
X = {name: Variable(name) for name in ALL_VARIABLES}
IS_CPSRMS = Variable("IS_CPSRMS")
SOURCE_SEVERITY_CHOICE = Variable("SOURCE_SEVERITY_CHOICE")


def prepare_joint_data(raw: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for source, variables in (
        ("NEISS", NEISS_VARIABLES),
        ("CPSRMS", CPSRMS_VARIABLES),
    ):
        columns = ["severity_level", *variables]
        part = raw.loc[raw["dataset_origin"] == source, columns].copy()
        for column in columns:
            part[column] = pd.to_numeric(part[column], errors="coerce")
        part = part.dropna().reset_index(drop=True)
        for variable in ALL_VARIABLES:
            if variable not in part.columns:
                part[variable] = 0.0
        part["IS_CPSRMS"] = int(source == "CPSRMS")
        part["SOURCE_SEVERITY_CHOICE"] = (
            part["severity_level"] + 3 * part["IS_CPSRMS"]
        ).astype(int)
        parts.append(
            part[
                [
                    "severity_level",
                    "IS_CPSRMS",
                    "SOURCE_SEVERITY_CHOICE",
                    *ALL_VARIABLES,
                ]
            ]
        )
    return pd.concat(parts, ignore_index=True)


def beta_name(variable: str, source: str, shared: set[str]) -> str:
    stem = f"B_{variable.upper()}"
    return stem if variable in shared else f"{stem}_{source}"


def ordered_probabilities(utility, tau1, tau2):
    cdf1 = logisticcdf(utility - tau1)
    cdf2 = logisticcdf(utility - tau2)
    return {1: 1 - cdf1, 2: cdf1 - cdf2, 3: cdf2}


def build_log_likelihood(shared: set[str]):
    utility_neiss = sum(
        Beta(beta_name(v, "NEISS", shared), 0, None, None, 0) * X[v]
        for v in NEISS_VARIABLES
    )
    utility_cpsrms_unscaled = sum(
        Beta(beta_name(v, "CPSRMS", shared), 0, None, None, 0) * X[v]
        for v in CPSRMS_VARIABLES
    )

    log_scale = Beta("LOG_MORIKAWA_RATIO", 0, None, None, 0)
    utility_cpsrms = exp(log_scale) * utility_cpsrms_unscaled

    tau_neiss = Beta("TAU_NEISS", 1, None, None, 0)
    delta_neiss = Beta("TAU_NEISS_diff_2", 1, 0, None, 0)
    tau_cpsrms = Beta("TAU_CPSRMS", -1, None, None, 0)
    delta_cpsrms = Beta("TAU_CPSRMS_diff_2", 1, 0, None, 0)

    probabilities_neiss = ordered_probabilities(
        utility_neiss, tau_neiss, tau_neiss + delta_neiss
    )
    probabilities_cpsrms = ordered_probabilities(
        utility_cpsrms, tau_cpsrms, tau_cpsrms + delta_cpsrms
    )

    log_probability_utilities = {
        1: log(probabilities_neiss[1]),
        2: log(probabilities_neiss[2]),
        3: log(probabilities_neiss[3]),
        4: log(probabilities_cpsrms[1]),
        5: log(probabilities_cpsrms[2]),
        6: log(probabilities_cpsrms[3]),
    }
    neiss_available = 1 - IS_CPSRMS
    cpsrms_available = IS_CPSRMS
    availability = {
        1: neiss_available,
        2: neiss_available,
        3: neiss_available,
        4: cpsrms_available,
        5: cpsrms_available,
        6: cpsrms_available,
    }
    return models.loglogit(
        log_probability_utilities,
        availability,
        SOURCE_SEVERITY_CHOICE,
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
    table = table.rename(
        columns={
            "Robust std err.": "Rob. Std err",
            "Robust t-stat.": "Rob. t-test",
            "Robust p-value": "Rob. p-value",
        }
    )
    return table


def result_log_likelihood(results) -> float:
    """Read the final log likelihood across supported Biogeme APIs."""
    if hasattr(results, "final_log_likelihood"):
        return float(results.final_log_likelihood)
    if hasattr(results, "data") and hasattr(results.data, "logLike"):
        return float(results.data.logLike)
    getter = getattr(results, "getGeneralStatistics", None) or getattr(
        results, "get_general_statistics"
    )
    value = getter()["Final log likelihood"]
    return float(value.value if hasattr(value, "value") else value)


def result_converged(results) -> bool:
    """Read convergence status across supported Biogeme APIs."""
    if hasattr(results, "algorithm_has_converged"):
        flag = results.algorithm_has_converged
        return bool(flag() if callable(flag) else flag)
    if hasattr(results, "data") and hasattr(results.data, "convergence"):
        return bool(results.data.convergence)
    return False


def estimate_model(database, model_name: str, shared: set[str]):
    with working_directory(OUTPUT_DIR):
        for pattern in (f"{model_name}*.html", f"{model_name}*.pickle"):
            for old_file in OUTPUT_DIR.glob(pattern):
                old_file.unlink()

        biogeme_object = bio.BIOGEME(
            database,
            build_log_likelihood(shared),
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

        for old_html in OUTPUT_DIR.glob(f"{model_name}*.html"):
            old_html.unlink()
        html_writer = getattr(results, "writeHtml", None) or getattr(
            results, "write_html", None
        )
        if html_writer:
            html_writer()
        else:
            from biogeme.results_processing.html_output import generate_html_file

            generate_html_file(
                results,
                str(OUTPUT_DIR / f"{model_name}.html"),
                overwrite=True,
            )

    parameters = parameter_table(results)
    parameters.to_csv(OUTPUT_DIR / f"{model_name}_parameters.csv")
    log_scale = float(parameters.loc["LOG_MORIKAWA_RATIO", "Value"])
    robust_se = float(parameters.loc["LOG_MORIKAWA_RATIO", "Rob. Std err"])
    scale = float(np.exp(log_scale))
    return {
        "name": model_name,
        "shared": shared,
        "results": results,
        "parameters": parameters,
        "log_likelihood": result_log_likelihood(results),
        "number_parameters": len(parameters),
        "log_scale": log_scale,
        "scale": scale,
        "scale_ci_low": float(np.exp(log_scale - 1.96 * robust_se)),
        "scale_ci_high": float(np.exp(log_scale + 1.96 * robust_se)),
        "scale_p_for_one": float(
            parameters.loc["LOG_MORIKAWA_RATIO", "Rob. p-value"]
        ),
        "converged": result_converged(results),
    }


def effective_coefficient_table(model) -> pd.DataFrame:
    parameters = model["parameters"]
    scale = model["scale"]
    rows = []
    for variable in sorted(set(NEISS_VARIABLES) | set(CPSRMS_VARIABLES)):
        row = {"variable": variable}
        if variable in NEISS_VARIABLES:
            neiss_name = beta_name(variable, "NEISS", model["shared"])
            row["NEISS_parameter"] = neiss_name
            row["NEISS_coefficient"] = float(
                parameters.loc[neiss_name, "Value"]
            )
        if variable in CPSRMS_VARIABLES:
            cpsrms_name = beta_name(variable, "CPSRMS", model["shared"])
            raw = float(parameters.loc[cpsrms_name, "Value"])
            row["CPSRMS_parameter"] = cpsrms_name
            row["raw_CPSRMS_coefficient"] = raw
            row["relative_scale"] = scale
            row["effective_CPSRMS_scale_times_beta"] = scale * raw
        row["shared_restriction"] = variable in model["shared"]
        rows.append(row)
    return pd.DataFrame(rows)


def format_excel(path: Path) -> None:
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill

    workbook = load_workbook(path)
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    for worksheet in workbook.worksheets:
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions
        for cell in worksheet[1]:
            cell.font = Font(bold=True)
            cell.fill = header_fill
        for cells in worksheet.columns:
            width = min(max(len(str(c.value or "")) for c in cells) + 2, 52)
            worksheet.column_dimensions[cells[0].column_letter].width = width
    workbook.save(path)


def main() -> None:
    raw = pd.read_csv(DATA_FILE)
    joint_data = prepare_joint_data(raw)
    database = db.Database("age_anchor_joint_data", joint_data)
    print(
        f"Sample: NEISS={(joint_data['IS_CPSRMS'] == 0).sum()}, "
        f"CPSRMS={(joint_data['IS_CPSRMS'] == 1).sum()}, "
        f"total={len(joint_data)}"
    )

    model_a = estimate_model(
        database,
        "Joint_anchor_age_under18_only",
        {"dummy_age_under18"},
    )
    model_b = estimate_model(
        database,
        "Joint_anchor_age_under18_and_age18_24",
        {"dummy_age_under18", "dummy_age_18_24"},
    )

    lr_statistic = max(
        2 * (model_a["log_likelihood"] - model_b["log_likelihood"]), 0.0
    )
    lr_p_value = float(chi2.sf(lr_statistic, 1))

    summary = pd.DataFrame(
        [
            {
                "model": model["name"],
                "shared_coefficients": ", ".join(sorted(model["shared"])),
                "number_parameters": model["number_parameters"],
                "log_likelihood": model["log_likelihood"],
                "AIC": -2 * model["log_likelihood"] + 2 * model["number_parameters"],
                "BIC": (
                    -2 * model["log_likelihood"]
                    + np.log(len(joint_data)) * model["number_parameters"]
                ),
                "estimated_log_scale": model["log_scale"],
                "estimated_relative_scale": model["scale"],
                "scale_95pct_CI_low": model["scale_ci_low"],
                "scale_95pct_CI_high": model["scale_ci_high"],
                "p_value_scale_equals_1": model["scale_p_for_one"],
                "converged": model["converged"],
            }
            for model in (model_a, model_b)
        ]
    )
    lr_test = pd.DataFrame(
        [
            {
                "null_hypothesis": (
                    "Age 18-24 can be shared in addition to age under 18"
                ),
                "unrestricted_model": model_a["name"],
                "restricted_model": model_b["name"],
                "LR_statistic": lr_statistic,
                "degrees_of_freedom": 1,
                "p_value": lr_p_value,
                "decision_at_5pct": (
                    "Do not reject; sharing age 18-24 is supported"
                    if lr_p_value >= 0.05
                    else "Reject; keep age 18-24 separate"
                ),
            }
        ]
    )

    effects_a = effective_coefficient_table(model_a)
    effects_b = effective_coefficient_table(model_b)
    summary.to_csv(OUTPUT_DIR / "age_anchor_model_summary.csv", index=False)
    lr_test.to_csv(OUTPUT_DIR / "age18_24_anchor_LR_test.csv", index=False)
    effects_a.to_csv(
        OUTPUT_DIR / "age_under18_anchor_effective_coefficients.csv", index=False
    )
    effects_b.to_csv(
        OUTPUT_DIR / "two_age_anchors_effective_coefficients.csv", index=False
    )

    with pd.ExcelWriter(EXCEL_FILE, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Model comparison", index=False)
        lr_test.to_excel(writer, sheet_name="LR test", index=False)
        effects_a.to_excel(writer, sheet_name="Under18 anchor effects", index=False)
        effects_b.to_excel(writer, sheet_name="Two age anchor effects", index=False)
        model_a["parameters"].reset_index().to_excel(
            writer, sheet_name="Under18 parameters", index=False
        )
        model_b["parameters"].reset_index().to_excel(
            writer, sheet_name="Two age parameters", index=False
        )
    format_excel(EXCEL_FILE)

    print("\nModel comparison:")
    print(summary.to_string(index=False))
    print("\nLR test:")
    print(lr_test.to_string(index=False))
    print(f"\nWorkbook: {EXCEL_FILE}")


if __name__ == "__main__":
    main()
