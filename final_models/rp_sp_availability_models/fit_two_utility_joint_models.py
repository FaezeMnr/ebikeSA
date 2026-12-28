#!/usr/bin/env python3
"""Joint ordered models with two explicit, source-available utilities.

Model 1 contributes the NEISS latent utility only on NEISS observations.
Model 2 contributes the CPSRMS latent utility only on CPSRMS observations.
The two utilities are jointly estimated, may share selected coefficients, and
retain the estimated CPSRMS-to-NEISS relative scale.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
from biogeme import models
from biogeme.expressions import Beta, Variable, exp, log
from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
REVISED_DIR = HERE.parent / "revised_final_models"
sys.path.insert(0, str(REVISED_DIR))
sys.path.insert(0, str(HERE))
import fit_availability_joint_models as prior  # noqa: E402
import fit_revised_models as revised  # noqa: E402


base = revised.base
RESULTS = HERE / "two_utility_results"
CHOICE_COLUMN = "SOURCE_SEVERITY_CHOICE"


def model_1_neiss_utility(unified: set[str]):
    """Define the first utility, available only for NEISS observations."""
    utility = 0
    for variable in revised.NEISS_JOINT:
        parameter = (
            base.beta_name(variable)
            if variable in unified
            else base.beta_neiss(variable)
        )
        utility += Beta(parameter, 0, None, None, 0) * Variable(variable)
    return utility


def model_2_cpsrms_utility(unified: set[str], *, with_scale: bool = True):
    """Define the second utility, available only for CPSRMS observations."""
    utility = 0
    for variable in revised.CPSRMS_JOINT:
        parameter = (
            base.beta_name(variable)
            if variable in unified
            else base.beta_cpsrms(variable)
        )
        utility += Beta(parameter, 0, None, None, 0) * Variable(variable)
    if with_scale:
        utility *= exp(Beta(base.SCALE_PARAM, 0, None, None, 0))
    return utility


def two_utility_availability_loglike(
    unified: set[str], *, with_scale: bool = True
):
    """Build the likelihood from two distinct utilities and availability rules."""
    if with_scale and not unified:
        raise ValueError("An estimated relative scale requires a unified coefficient")
    if not unified.issubset(
        set(revised.NEISS_JOINT) & set(revised.CPSRMS_JOINT)
    ):
        raise ValueError("Unified variables must occur in both utility functions")

    utility_model_1 = model_1_neiss_utility(unified)
    utility_model_2 = model_2_cpsrms_utility(unified, with_scale=with_scale)

    probabilities_model_1 = base.ordered_logit(
        utility_model_1, Beta("TAU_NEISS", 1, None, None, 0)
    )
    probabilities_model_2 = base.ordered_logit(
        utility_model_2, Beta("TAU_CPSRMS", -1, None, None, 0)
    )

    model_2_available = Variable("IS_CPSRMS")
    model_1_available = 1 - model_2_available

    # Each utility generates its own three ordered-severity probabilities.
    # Availability activates exactly one utility's outcome set on each row.
    log_probability_utilities = {
        1: log(probabilities_model_1[1]),
        2: log(probabilities_model_1[2]),
        3: log(probabilities_model_1[3]),
        4: log(probabilities_model_2[1]),
        5: log(probabilities_model_2[2]),
        6: log(probabilities_model_2[3]),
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
        Variable(CHOICE_COLUMN),
    )


def fit_model(
    frames: dict[str, pd.DataFrame], unified: set[str], model_name: str
) -> base.Fit:
    frame = prior.availability_joint_frame(
        frames, revised.NEISS_JOINT, revised.CPSRMS_JOINT
    )
    loglike = two_utility_availability_loglike(unified, with_scale=True)
    fit = base.estimate(frame, loglike, model_name, RESULTS, html=True)
    fit.predictors = revised.NEISS_JOINT + revised.CPSRMS_JOINT
    return fit


def load_parameters(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {row[""]: row for row in csv.DictReader(stream)}


def make_excel(model_3_csv: Path, model_4_csv: Path) -> Path:
    """Create the familiar combined table using the two-utility estimates."""
    module_path = REVISED_DIR / "make_combined_excel.py"
    spec = importlib.util.spec_from_file_location("revised_excel_template", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Excel template: {module_path}")
    excel_template = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(excel_template)

    output = RESULTS / "Two_utility_availability_4_models_combined_table.xlsx"
    excel_template.MODELS = {
        "m1": load_parameters(
            revised.RESULTS / "Model_1_NEISS_revised_parameters.csv"
        ),
        "m2": load_parameters(
            revised.RESULTS / "Model_2_CPSRMS_revised_parameters.csv"
        ),
        "m3": load_parameters(model_3_csv),
        "m4": load_parameters(model_4_csv),
    }
    excel_template.OUTPUT = output
    excel_template.main()

    workbook = load_workbook(output)
    sheet = workbook["All four models"]
    sheet["A1"] = "Final ordered-logit models — two source-available utilities"
    sheet["A2"] = (
        "M1: NEISS utility available on NEISS rows | "
        "M2: CPSRMS utility available on CPSRMS rows | "
        "M3–M4: jointly estimated with relative scale | Green: p<0.05"
    )
    workbook.save(output)
    return output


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
            "Model_3_Joint_two_utility_availability_ordered_logit",
            revised.RESULTS / "Model_3_Joint_revised_parameters.csv",
            -878.3857167423891,
        ),
        (
            "Model 4",
            {"environment_related", "dummy_wet", "dummy_age_18_24"},
            "Model_4_Joint_two_utility_availability_ordered_logit",
            revised.RESULTS / "Model_4_Joint_revised_parameters.csv",
            -878.4165155923114,
        ),
    ]

    summaries = []
    parameter_files: dict[str, Path] = {}
    for label, unified, model_name, existing_csv, existing_ll in definitions:
        fit = fit_model(frames, unified, model_name)
        parameter_file = RESULTS / f"{model_name}_parameters.csv"
        fit.parameters.to_csv(parameter_file)
        comparison, summary = prior.compare_with_existing(
            label, fit, existing_csv, existing_ll
        )
        comparison.to_csv(RESULTS / f"{model_name}_comparison_with_Elem.csv")
        summaries.append(summary)
        parameter_files[label] = parameter_file

    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(RESULTS / "two_utility_equivalence_summary.csv", index=False)
    specification = {
        "model_1_utility": {
            "source": "NEISS",
            "available_when": "IS_CPSRMS == 0",
            "predictors": revised.NEISS_JOINT,
        },
        "model_2_utility": {
            "source": "CPSRMS",
            "available_when": "IS_CPSRMS == 1",
            "predictors": revised.CPSRMS_JOINT,
            "relative_scale": "exp(LOG_MORIKAWA_RATIO)",
        },
        "model_3_unified": sorted(revised.MODEL3_UNIFIED),
        "model_4_unified": [
            "dummy_age_18_24",
            "dummy_wet",
            "environment_related",
        ],
    }
    (RESULTS / "two_utility_specification.json").write_text(
        json.dumps(specification, indent=2) + "\n", encoding="utf-8"
    )
    excel = make_excel(parameter_files["Model 3"], parameter_files["Model 4"])
    (RESULTS / "SUMMARY.txt").write_text(
        "TWO EXPLICIT SOURCE-AVAILABLE UTILITIES\n\n"
        "Utility 1: NEISS, available only when IS_CPSRMS=0.\n"
        "Utility 2: CPSRMS, available only when IS_CPSRMS=1 and carrying the "
        "estimated relative scale.\n\n"
        + summary_frame.to_string(index=False)
        + f"\n\nExcel: {excel}\n",
        encoding="utf-8",
    )
    print(summary_frame.to_string(index=False))
    print(excel)
    if not bool(summary_frame["equivalent_within_tolerance"].all()):
        raise RuntimeError("Two-utility availability results failed verification")


if __name__ == "__main__":
    main()
