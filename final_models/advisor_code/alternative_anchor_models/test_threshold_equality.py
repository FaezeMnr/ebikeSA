#!/usr/bin/env python3
"""Likelihood-ratio tests of NEISS/CPSRMS ordered-threshold equality.

The coefficient specification is the preferred two-age-anchor joint model.
Four nested models are estimated on the same sample:

1. both thresholds source-specific (unrestricted),
2. threshold 1 shared,
3. threshold gap shared,
4. threshold 1 and threshold gap both shared.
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
PROJECT_ROOT = HERE.parents[2]
DATA_FILE = PROJECT_ROOT / "Data" / "combined_modeling_ebike_only.csv"
OUTPUT_DIR = HERE / "threshold_equality_tests"
EXCEL_FILE = OUTPUT_DIR / "threshold_equality_LR_tests.xlsx"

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
SHARED_BETAS = {"dummy_age_under18", "dummy_age_18_24"}
ALL_VARIABLES = sorted(set(NEISS_VARIABLES) | set(CPSRMS_VARIABLES))

X = {name: Variable(name) for name in ALL_VARIABLES}
IS_CPSRMS = Variable("IS_CPSRMS")
SOURCE_SEVERITY_CHOICE = Variable("SOURCE_SEVERITY_CHOICE")


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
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


def beta_name(variable: str, source: str) -> str:
    stem = f"B_{variable.upper()}"
    return stem if variable in SHARED_BETAS else f"{stem}_{source}"


def ordered_probabilities(utility, tau1, tau2):
    cdf1 = logisticcdf(utility - tau1)
    cdf2 = logisticcdf(utility - tau2)
    return {1: 1 - cdf1, 2: cdf1 - cdf2, 3: cdf2}


def build_log_likelihood(share_tau1: bool, share_gap: bool):
    utility_neiss = sum(
        Beta(beta_name(v, "NEISS"), 0, None, None, 0) * X[v]
        for v in NEISS_VARIABLES
    )
    utility_cpsrms_unscaled = sum(
        Beta(beta_name(v, "CPSRMS"), 0, None, None, 0) * X[v]
        for v in CPSRMS_VARIABLES
    )
    log_scale = Beta("LOG_MORIKAWA_RATIO", 0, None, None, 0)
    utility_cpsrms = exp(log_scale) * utility_cpsrms_unscaled

    if share_tau1:
        tau_neiss = tau_cpsrms = Beta("TAU_COMMON", 0, None, None, 0)
    else:
        tau_neiss = Beta("TAU_NEISS", 1, None, None, 0)
        tau_cpsrms = Beta("TAU_CPSRMS", -1, None, None, 0)

    if share_gap:
        gap_neiss = gap_cpsrms = Beta(
            "TAU_DIFF_2_COMMON", 1, 0, None, 0
        )
    else:
        gap_neiss = Beta("TAU_NEISS_diff_2", 1, 0, None, 0)
        gap_cpsrms = Beta("TAU_CPSRMS_diff_2", 1, 0, None, 0)

    probabilities_neiss = ordered_probabilities(
        utility_neiss, tau_neiss, tau_neiss + gap_neiss
    )
    probabilities_cpsrms = ordered_probabilities(
        utility_cpsrms, tau_cpsrms, tau_cpsrms + gap_cpsrms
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


def estimate(
    database,
    name: str,
    share_tau1: bool,
    share_gap: bool,
    number_observations: int,
):
    with working_directory(OUTPUT_DIR):
        for pattern in (f"{name}*.html", f"{name}*.pickle"):
            for old_file in OUTPUT_DIR.glob(pattern):
                old_file.unlink()
        model = bio.BIOGEME(
            database,
            build_log_likelihood(share_tau1, share_gap),
            parameters=Parameters(),
            optimization_algorithm="simple_bounds",
            generate_html=False,
            generate_yaml=False,
            save_iterations=False,
        )
        if hasattr(model, "model_name"):
            model.model_name = name
        else:
            model.modelName = name
        results = model.estimate()
        for old_html in OUTPUT_DIR.glob(f"{name}*.html"):
            old_html.unlink()
        html_writer = getattr(results, "writeHtml", None) or getattr(
            results, "write_html", None
        )
        if html_writer:
            html_writer()

    parameters = parameter_table(results)
    parameters.to_csv(OUTPUT_DIR / f"{name}_parameters.csv")
    log_likelihood = result_log_likelihood(results)
    number_parameters = len(parameters)
    return {
        "model": name,
        "share_threshold_1": share_tau1,
        "share_threshold_gap": share_gap,
        "number_parameters": number_parameters,
        "log_likelihood": log_likelihood,
        "AIC": 2 * number_parameters - 2 * log_likelihood,
        "BIC": number_parameters * np.log(number_observations) - 2 * log_likelihood,
        "converged": result_converged(results),
        "parameters": parameters,
    }


def format_excel(path: Path):
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill

    workbook = load_workbook(path)
    fill = PatternFill("solid", fgColor="D9EAF7")
    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True)
            cell.fill = fill
        for column_cells in sheet.columns:
            width = min(
                max(len(str(cell.value or "")) for cell in column_cells) + 2,
                48,
            )
            sheet.column_dimensions[column_cells[0].column_letter].width = width
    workbook.save(path)


def main():
    raw = pd.read_csv(DATA_FILE)
    joint_data = prepare_data(raw)
    database = db.Database("threshold_equality_joint_data", joint_data)
    print(
        f"Sample: NEISS={(joint_data['IS_CPSRMS'] == 0).sum()}, "
        f"CPSRMS={(joint_data['IS_CPSRMS'] == 1).sum()}, total={len(joint_data)}"
    )

    specifications = [
        ("Thresholds_unrestricted", False, False),
        ("Threshold_1_shared", True, False),
        ("Threshold_gap_shared", False, True),
        ("Both_thresholds_shared", True, True),
    ]
    fitted = [
        estimate(database, name, share_tau1, share_gap, len(joint_data))
        for name, share_tau1, share_gap in specifications
    ]
    unrestricted = fitted[0]

    model_summary = pd.DataFrame(
        [
            {key: model[key] for key in (
                "model",
                "share_threshold_1",
                "share_threshold_gap",
                "number_parameters",
                "log_likelihood",
                "AIC",
                "BIC",
                "converged",
            )}
            for model in fitted
        ]
    )

    tests = []
    hypotheses = {
        "Threshold_1_shared": "Threshold 1 is equal across NEISS and CPSRMS",
        "Threshold_gap_shared": "Threshold gap is equal across NEISS and CPSRMS",
        "Both_thresholds_shared": "Both ordered thresholds are equal across NEISS and CPSRMS",
    }
    for restricted in fitted[1:]:
        degrees_of_freedom = (
            unrestricted["number_parameters"]
            - restricted["number_parameters"]
        )
        statistic = 2 * (
            unrestricted["log_likelihood"]
            - restricted["log_likelihood"]
        )
        p_value = float(chi2.sf(statistic, degrees_of_freedom))
        tests.append(
            {
                "null_hypothesis": hypotheses[restricted["model"]],
                "unrestricted_model": unrestricted["model"],
                "restricted_model": restricted["model"],
                "unrestricted_log_likelihood": unrestricted["log_likelihood"],
                "restricted_log_likelihood": restricted["log_likelihood"],
                "LR_statistic": statistic,
                "degrees_of_freedom": degrees_of_freedom,
                "p_value": p_value,
                "decision_at_5pct": (
                    "Reject equality"
                    if p_value < 0.05
                    else "Do not reject equality"
                ),
            }
        )
    tests = pd.DataFrame(tests)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_summary.to_csv(OUTPUT_DIR / "threshold_model_summary.csv", index=False)
    tests.to_csv(OUTPUT_DIR / "threshold_equality_LR_tests.csv", index=False)
    with pd.ExcelWriter(EXCEL_FILE, engine="openpyxl") as writer:
        tests.to_excel(writer, sheet_name="LR tests", index=False)
        model_summary.to_excel(writer, sheet_name="Model comparison", index=False)
        for model in fitted:
            model["parameters"].reset_index().to_excel(
                writer,
                sheet_name=model["model"][:31],
                index=False,
            )
    format_excel(EXCEL_FILE)

    print("\nModel comparison:")
    print(model_summary.to_string(index=False))
    print("\nLikelihood-ratio tests:")
    print(tests.to_string(index=False))
    print(f"\nWorkbook: {EXCEL_FILE}")


if __name__ == "__main__":
    main()
