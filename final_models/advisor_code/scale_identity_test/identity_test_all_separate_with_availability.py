#!/usr/bin/env python3
"""Advisor test: identical datasets, all betas separate, free relative scale.

Dataset 1 is the NEISS joint-model sample. Dataset 2 is an exact copy. Every
beta and both ordered thresholds are source-specific. Dataset 1 scale is fixed
to one and Dataset 2 scale is estimated. Literal Biogeme availability is used:
categories 1--3 are available only for Dataset 1, while categories 4--6 are
available only for Dataset 2.

The model is deliberately unidentified. Running from several scale starting
values demonstrates that the effective effects (scale * Dataset 2 beta) are
stable while the raw scale/beta decomposition is not unique.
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
OUTPUT_DIR = HERE / "all_separate_identical_data_results"
EXCEL_FILE = OUTPUT_DIR / "advisor_identity_test_all_separate.xlsx"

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

STARTING_LOG_SCALES = [-1.0, 0.0, 1.0]
X = {name: Variable(name) for name in VARIABLES}
IS_DATA2 = Variable("IS_DATA2")
SOURCE_SEVERITY_CHOICE = Variable("SOURCE_SEVERITY_CHOICE")


def prepare_identical_datasets(raw: pd.DataFrame) -> pd.DataFrame:
    """Create two exactly identical samples and source-specific choice IDs."""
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


def ordered_probabilities(utility, tau1, tau2):
    cdf1 = logisticcdf(utility - tau1)
    cdf2 = logisticcdf(utility - tau2)
    return {
        1: 1 - cdf1,
        2: cdf1 - cdf2,
        3: cdf2,
    }


def build_log_likelihood(starting_log_scale: float):
    """Build two fully separate utilities plus literal source availability."""
    beta1 = {
        variable: Beta(f"B_{variable.upper()}_DATA1", 0, None, None, 0)
        for variable in VARIABLES
    }
    beta2 = {
        variable: Beta(f"B_{variable.upper()}_DATA2", 0, None, None, 0)
        for variable in VARIABLES
    }

    utility1 = sum(beta1[v] * X[v] for v in VARIABLES)
    utility2_unscaled = sum(beta2[v] * X[v] for v in VARIABLES)
    log_scale2 = Beta(
        "LOG_SCALE_DATA2", starting_log_scale, None, None, 0
    )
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

    # Six source-specific ordered outcomes.
    log_probability_utilities = {
        1: log(probabilities1[1]),
        2: log(probabilities1[2]),
        3: log(probabilities1[3]),
        4: log(probabilities2[1]),
        5: log(probabilities2[2]),
        6: log(probabilities2[3]),
    }

    # Literal Biogeme availability: only one source's three outcomes are active.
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


def estimate_one(database, starting_log_scale: float):
    start_label = str(starting_log_scale).replace("-", "minus_").replace(
        ".", "p"
    )
    model_name = f"identical_data_all_separate_start_{start_label}"
    log_likelihood = build_log_likelihood(starting_log_scale)

    with working_directory(OUTPUT_DIR):
        for pattern in (f"{model_name}*.html", f"{model_name}*.pickle"):
            for old_file in OUTPUT_DIR.glob(pattern):
                old_file.unlink()

        biogeme_object = bio.BIOGEME(
            database,
            log_likelihood,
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

    estimates = parameter_table(results)
    estimates.to_csv(OUTPUT_DIR / f"{model_name}_parameters.csv")
    log_scale = float(estimates.loc["LOG_SCALE_DATA2", "Value"])
    scale = float(np.exp(log_scale))

    comparisons = []
    for variable in VARIABLES:
        beta1_name = f"B_{variable.upper()}_DATA1"
        beta2_name = f"B_{variable.upper()}_DATA2"
        coefficient1 = float(estimates.loc[beta1_name, "Value"])
        coefficient2 = float(estimates.loc[beta2_name, "Value"])
        effective2 = scale * coefficient2
        comparisons.append(
            {
                "variable": variable,
                "Data1_coefficient": coefficient1,
                "raw_Data2_coefficient": coefficient2,
                "estimated_Data2_scale": scale,
                "scale_times_Data2_coefficient": effective2,
                "effective_difference_Data2_minus_Data1": (
                    effective2 - coefficient1
                ),
            }
        )

    return {
        "starting_log_scale": starting_log_scale,
        "estimated_log_scale": log_scale,
        "estimated_scale": scale,
        "final_log_likelihood": float(results.data.logLike),
        "converged": bool(results.data.convergence),
        "parameters": estimates,
        "comparisons": pd.DataFrame(comparisons),
    }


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
    identity_data = prepare_identical_datasets(raw)
    database = db.Database("identical_data_all_separate", identity_data)

    data1 = identity_data.loc[identity_data["IS_DATA2"] == 0, [
        "severity_level", *VARIABLES
    ]].reset_index(drop=True)
    data2 = identity_data.loc[identity_data["IS_DATA2"] == 1, [
        "severity_level", *VARIABLES
    ]].reset_index(drop=True)
    assert data1.equals(data2)
    print(
        f"Identical datasets verified: Data 1={len(data1)}, "
        f"Data 2={len(data2)}, total={len(identity_data)}"
    )

    runs = []
    for starting_log_scale in STARTING_LOG_SCALES:
        print(f"Estimating from log scale {starting_log_scale}")
        runs.append(estimate_one(database, starting_log_scale))

    summary = pd.DataFrame(
        [
            {
                "starting_log_scale": run["starting_log_scale"],
                "estimated_log_scale": run["estimated_log_scale"],
                "estimated_scale": run["estimated_scale"],
                "final_log_likelihood": run["final_log_likelihood"],
                "converged": run["converged"],
            }
            for run in runs
        ]
    )
    summary.to_csv(OUTPUT_DIR / "identity_test_run_summary.csv", index=False)

    wide_comparison = runs[0]["comparisons"][["variable"]].copy()
    for run in runs:
        label = f"start_{run['starting_log_scale']}"
        comparison = run["comparisons"]
        wide_comparison[f"{label}_Data1_beta"] = comparison[
            "Data1_coefficient"
        ]
        wide_comparison[f"{label}_scale"] = run["estimated_scale"]
        wide_comparison[f"{label}_raw_Data2_beta"] = comparison[
            "raw_Data2_coefficient"
        ]
        wide_comparison[f"{label}_scale_times_Data2_beta"] = comparison[
            "scale_times_Data2_coefficient"
        ]
        wide_comparison[f"{label}_effective_difference"] = comparison[
            "effective_difference_Data2_minus_Data1"
        ]
    wide_comparison.to_csv(
        OUTPUT_DIR / "identity_test_coefficient_comparison.csv", index=False
    )

    with pd.ExcelWriter(EXCEL_FILE, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Scale summary", index=False)
        wide_comparison.to_excel(
            writer, sheet_name="Coefficient comparison", index=False
        )
        for run in runs:
            label = str(run["starting_log_scale"]).replace("-", "m").replace(
                ".", "p"
            )
            run["parameters"].reset_index().to_excel(
                writer, sheet_name=f"Parameters start {label}", index=False
            )
    format_excel(EXCEL_FILE)

    print("\nScale results:")
    print(summary.to_string(index=False))
    print("\nData 1 versus scale * Data 2 coefficients:")
    print(wide_comparison.to_string(index=False))
    print(f"\nAdvisor workbook: {EXCEL_FILE}")


if __name__ == "__main__":
    main()
