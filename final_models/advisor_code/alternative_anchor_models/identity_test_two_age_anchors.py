#!/usr/bin/env python3
"""Identity test for the two-age-anchor joint ordered-logit model.

Data 2 is an exact copy of Data 1 (the NEISS estimation sample). Age under 18
and age 18--24 are shared scale anchors. Every other beta and both threshold
systems are source-specific. Data 1 scale is fixed to one; Data 2 scale is
estimated. A literal Biogeme availability dictionary activates only the three
ordered outcomes belonging to the observation's source.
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


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
DATA_FILE = PROJECT_ROOT / "Data" / "combined_modeling_ebike_only.csv"
OUTPUT_DIR = HERE / "identity_test_results"
MODEL_NAME = "NEISS_as_both_datasets_two_age_anchors"
EXCEL_FILE = OUTPUT_DIR / "NEISS_as_both_datasets_identity_test.xlsx"

VARIABLES = [
    "environment_related",
    "street_highway_dummy",
    "dummy_wet",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_above59",
    "dummy_female",
    "dummy_rural",
]
SHARED_ANCHORS = {"dummy_age_under18", "dummy_age_18_24"}

X = {name: Variable(name) for name in VARIABLES}
IS_DATA2 = Variable("IS_DATA2")
SOURCE_SEVERITY_CHOICE = Variable("SOURCE_SEVERITY_CHOICE")


def prepare_identical_data(raw: pd.DataFrame) -> pd.DataFrame:
    columns = ["severity_level", *VARIABLES]
    data1 = raw.loc[raw["dataset_origin"] == "NEISS", columns].copy()
    for column in columns:
        data1[column] = pd.to_numeric(data1[column], errors="coerce")
    data1 = data1.dropna().reset_index(drop=True)
    data1["IS_DATA2"] = 0
    data1["SOURCE_SEVERITY_CHOICE"] = data1["severity_level"].astype(int)

    data2 = data1.copy(deep=True)
    data2["IS_DATA2"] = 1
    data2["SOURCE_SEVERITY_CHOICE"] = (
        data2["severity_level"] + 3
    ).astype(int)
    return pd.concat([data1, data2], ignore_index=True)


def beta_name(variable: str, source: str) -> str:
    stem = f"B_{variable.upper()}"
    return stem if variable in SHARED_ANCHORS else f"{stem}_{source}"


def ordered_probabilities(utility, tau1, tau2):
    cdf1 = logisticcdf(utility - tau1)
    cdf2 = logisticcdf(utility - tau2)
    return {1: 1 - cdf1, 2: cdf1 - cdf2, 3: cdf2}


def build_log_likelihood():
    utility1 = sum(
        Beta(beta_name(v, "DATA1"), 0, None, None, 0) * X[v]
        for v in VARIABLES
    )
    utility2_unscaled = sum(
        Beta(beta_name(v, "DATA2"), 0, None, None, 0) * X[v]
        for v in VARIABLES
    )

    log_scale2 = Beta("LOG_SCALE_DATA2", 0, None, None, 0)
    utility2 = exp(log_scale2) * utility2_unscaled

    tau1_data1 = Beta("TAU1_DATA1", 1, None, None, 0)
    delta2_data1 = Beta("DELTA2_DATA1", 1, 0, None, 0)
    tau1_data2 = Beta("TAU1_DATA2", 1, None, None, 0)
    delta2_data2 = Beta("DELTA2_DATA2", 1, 0, None, 0)

    probabilities1 = ordered_probabilities(
        utility1, tau1_data1, tau1_data1 + delta2_data1
    )
    probabilities2 = ordered_probabilities(
        utility2, tau1_data2, tau1_data2 + delta2_data2
    )

    log_probability_utilities = {
        1: log(probabilities1[1]),
        2: log(probabilities1[2]),
        3: log(probabilities1[3]),
        4: log(probabilities2[1]),
        5: log(probabilities2[2]),
        6: log(probabilities2[3]),
    }
    data1_available = 1 - IS_DATA2
    data2_available = IS_DATA2
    availability = {
        1: data1_available,
        2: data1_available,
        3: data1_available,
        4: data2_available,
        5: data2_available,
        6: data2_available,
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
        for column_cells in worksheet.columns:
            width = min(
                max(len(str(cell.value or "")) for cell in column_cells) + 2,
                48,
            )
            worksheet.column_dimensions[column_cells[0].column_letter].width = width
    workbook.save(path)


def main() -> None:
    raw = pd.read_csv(DATA_FILE)
    identity_data = prepare_identical_data(raw)
    database = db.Database("NEISS_as_both_datasets", identity_data)

    comparison_columns = ["severity_level", *VARIABLES]
    data1 = identity_data.loc[
        identity_data["IS_DATA2"] == 0, comparison_columns
    ].reset_index(drop=True)
    data2 = identity_data.loc[
        identity_data["IS_DATA2"] == 1, comparison_columns
    ].reset_index(drop=True)
    assert data1.equals(data2)
    print(
        f"Identical datasets verified: Data 1={len(data1)}, "
        f"Data 2={len(data2)}, total={len(identity_data)}"
    )

    with working_directory(OUTPUT_DIR):
        for pattern in (f"{MODEL_NAME}*.html", f"{MODEL_NAME}*.pickle"):
            for old_file in OUTPUT_DIR.glob(pattern):
                old_file.unlink()
        biogeme_object = bio.BIOGEME(
            database,
            build_log_likelihood(),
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

    parameters = parameter_table(results)
    parameters.to_csv(OUTPUT_DIR / f"{MODEL_NAME}_parameters.csv")

    log_scale = float(parameters.loc["LOG_SCALE_DATA2", "Value"])
    robust_se = float(parameters.loc["LOG_SCALE_DATA2", "Rob. Std err"])
    scale = float(np.exp(log_scale))
    summary = pd.DataFrame(
        [
            {
                "Data1_observations": len(data1),
                "Data2_observations": len(data2),
                "estimated_log_scale": log_scale,
                "estimated_Data2_scale": scale,
                "difference_from_1": scale - 1,
                "scale_95pct_CI_low": float(
                    np.exp(log_scale - 1.96 * robust_se)
                ),
                "scale_95pct_CI_high": float(
                    np.exp(log_scale + 1.96 * robust_se)
                ),
                "p_value_scale_equals_1": float(
                    parameters.loc["LOG_SCALE_DATA2", "Rob. p-value"]
                ),
                "log_likelihood": float(results.data.logLike),
                "converged": bool(results.data.convergence),
            }
        ]
    )

    rows = []
    for variable in VARIABLES:
        name1 = beta_name(variable, "DATA1")
        name2 = beta_name(variable, "DATA2")
        beta1 = float(parameters.loc[name1, "Value"])
        beta2 = float(parameters.loc[name2, "Value"])
        effective2 = scale * beta2
        rows.append(
            {
                "variable": variable,
                "shared_anchor": variable in SHARED_ANCHORS,
                "Data1_parameter": name1,
                "Data1_coefficient": beta1,
                "Data2_parameter": name2,
                "raw_Data2_coefficient": beta2,
                "estimated_Data2_scale": scale,
                "scale_times_Data2_coefficient": effective2,
                "effective_difference_Data2_minus_Data1": effective2 - beta1,
            }
        )
    comparison = pd.DataFrame(rows)

    summary.to_csv(OUTPUT_DIR / "identity_test_summary.csv", index=False)
    comparison.to_csv(
        OUTPUT_DIR / "identity_test_coefficient_comparison.csv", index=False
    )
    with pd.ExcelWriter(EXCEL_FILE, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Scale summary", index=False)
        comparison.to_excel(
            writer, sheet_name="Coefficient comparison", index=False
        )
        parameters.reset_index().to_excel(
            writer, sheet_name="Parameter estimates", index=False
        )
    format_excel(EXCEL_FILE)

    print("\nScale result:")
    print(summary.to_string(index=False))
    print("\nCoefficient identity check:")
    print(comparison.to_string(index=False))
    print(f"\nWorkbook: {EXCEL_FILE}")


if __name__ == "__main__":
    main()
