#!/usr/bin/env python3
"""Create publication-style Model 1, Model 2, and joint-model Excel tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
REVISED_RESULTS = PROJECT_ROOT / "final_models" / "revised_final_models" / "results"
ACTUAL_RESULTS = HERE / "results"
IDENTITY_RESULTS = HERE / "identity_test_results"
OUTPUT = HERE / "advisor_three_model_comparison_tables.xlsx"

M1 = REVISED_RESULTS / "Model_1_NEISS_revised_parameters.csv"
M2 = REVISED_RESULTS / "Model_2_CPSRMS_revised_parameters.csv"
M3 = ACTUAL_RESULTS / "Joint_anchor_age_under18_and_age18_24_parameters.csv"
IDENTITY_INDEPENDENT = (
    IDENTITY_RESULTS / "NEISS_identity_independent_model_parameters.csv"
)
IDENTITY_JOINT = (
    IDENTITY_RESULTS / "NEISS_as_both_datasets_two_age_anchors_parameters.csv"
)

ACTUAL_ROWS = [
    ("Human related", None, "B_HUMAN_RELATED", ("c", "B_HUMAN_RELATED_CPSRMS")),
    ("Environment related", "B_ENVIRONMENT_RELATED", "B_ENVIRONMENT_RELATED", ("s", "B_ENVIRONMENT_RELATED_NEISS", "B_ENVIRONMENT_RELATED_CPSRMS")),
    ("Street/highway", "B_STREET_HIGHWAY_DUMMY", None, ("n", "B_STREET_HIGHWAY_DUMMY_NEISS")),
    ("Wet condition", "B_DUMMY_WET", "B_DUMMY_WET", ("s", "B_DUMMY_WET_NEISS", "B_DUMMY_WET_CPSRMS")),
    ("Age under 18", "B_DUMMY_AGE_UNDER18", "B_DUMMY_AGE_UNDER18", ("u", "B_DUMMY_AGE_UNDER18")),
    ("Age 18–24", "B_DUMMY_AGE_18_24", "B_DUMMY_AGE_18_24", ("u", "B_DUMMY_AGE_18_24")),
    ("Age above 59", "B_DUMMY_AGE_ABOVE59", "B_DUMMY_AGE_ABOVE59", ("n", "B_DUMMY_AGE_ABOVE59_NEISS")),
    ("Female", "B_DUMMY_FEMALE", None, ("n", "B_DUMMY_FEMALE_NEISS")),
    ("Equipment related", None, "B_EQUIPMENT_RELATED", ("c", "B_EQUIPMENT_RELATED_CPSRMS")),
    ("Recreation/sport", None, "B_RECREATION_SPORT_DUMMY", ("c", "B_RECREATION_SPORT_DUMMY_CPSRMS")),
    ("Rural", "B_DUMMY_RURAL", None, ("n", "B_DUMMY_RURAL_NEISS")),
    ("Black race", "B_DUMMY_RACE_BLACK", None, None),
    ("Spring season", None, "B_DUMMY_SEASON_SPRING", ("c", "B_DUMMY_SEASON_SPRING_CPSRMS")),
    ("Weekend", None, "B_DUMMY_WEEKEND", ("c", "B_DUMMY_WEEKEND_CPSRMS")),
    ("Threshold 1", "TAU_NEISS", "TAU_CPSRMS", ("s", "TAU_NEISS", "TAU_CPSRMS", "threshold")),
    ("Threshold difference 2", "TAU_NEISS_diff_2", "TAU_CPSRMS_diff_2", ("s", "TAU_NEISS_diff_2", "TAU_CPSRMS_diff_2", "threshold")),
    ("Relative scale μCPSRMS (μNEISS = 1)", None, None, ("scale", "LOG_MORIKAWA_RATIO")),
]

IDENTITY_ROWS = [
    ("Environment related", "B_ENVIRONMENT_RELATED", ("s", "B_ENVIRONMENT_RELATED_DATA1", "B_ENVIRONMENT_RELATED_DATA2")),
    ("Street/highway", "B_STREET_HIGHWAY_DUMMY", ("s", "B_STREET_HIGHWAY_DUMMY_DATA1", "B_STREET_HIGHWAY_DUMMY_DATA2")),
    ("Wet condition", "B_DUMMY_WET", ("s", "B_DUMMY_WET_DATA1", "B_DUMMY_WET_DATA2")),
    ("Age under 18", "B_DUMMY_AGE_UNDER18", ("u", "B_DUMMY_AGE_UNDER18")),
    ("Age 18–24", "B_DUMMY_AGE_18_24", ("u", "B_DUMMY_AGE_18_24")),
    ("Age above 59", "B_DUMMY_AGE_ABOVE59", ("s", "B_DUMMY_AGE_ABOVE59_DATA1", "B_DUMMY_AGE_ABOVE59_DATA2")),
    ("Female", "B_DUMMY_FEMALE", ("s", "B_DUMMY_FEMALE_DATA1", "B_DUMMY_FEMALE_DATA2")),
    ("Rural", "B_DUMMY_RURAL", ("s", "B_DUMMY_RURAL_DATA1", "B_DUMMY_RURAL_DATA2")),
    ("Threshold 1", "TAU1", ("s", "TAU1_DATA1", "TAU1_DATA2", "threshold")),
    ("Threshold difference 2", "DELTA2", ("s", "DELTA2_DATA1", "DELTA2_DATA2", "threshold")),
    ("Relative scale μData2 (μData1 = 1)", None, ("scale", "LOG_SCALE_DATA2")),
]

NAVY = "1F4E78"
BLUE = "D9EAF7"
GREEN = "E2F0D9"
GOLD = "FFF2CC"
WHITE = "FFFFFF"
THIN = Side(style="thin", color="A6A6A6")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)


def stars(p_value: float) -> str:
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""


def coefficient(parameters: pd.DataFrame, key: str | None) -> str:
    if key is None or key not in parameters.index:
        return ""
    row = parameters.loc[key]
    return f'{float(row["Value"]):.3f}{stars(float(row["Rob. p-value"]))}'


def t_stat(parameters: pd.DataFrame, key: str | None) -> str:
    if key is None or key not in parameters.index:
        return ""
    return f'{float(parameters.loc[key, "Rob. t-test"]):.2f}'


def joint_cells(parameters: pd.DataFrame, spec, scale: float) -> tuple[str, str]:
    if spec is None:
        return "", ""
    kind, *keys = spec
    if kind == "scale":
        row = parameters.loc[keys[0]]
        return f"{scale:.3f}", f'{float(row["Rob. t-test"]):.2f}'
    threshold = len(keys) > 2 and keys[-1] == "threshold"
    if threshold:
        keys = keys[:-1]
    if kind == "n":
        return f"N: {coefficient(parameters, keys[0])}", f"N: {t_stat(parameters, keys[0])}"
    if kind == "c":
        key = keys[0]
        raw = float(parameters.loc[key, "Value"])
        return (
            f"C raw: {coefficient(parameters, key)}\nC effective: {scale * raw:.3f}",
            f"C raw: {t_stat(parameters, key)}",
        )
    if kind == "u":
        key = keys[0]
        raw = float(parameters.loc[key, "Value"])
        return (
            f"Common raw: {coefficient(parameters, key)}\nC effective: {scale * raw:.3f}",
            f"Common: {t_stat(parameters, key)}",
        )
    key1, key2 = keys
    if threshold:
        return (
            f"N: {coefficient(parameters, key1)}\nC: {coefficient(parameters, key2)}",
            f"N: {t_stat(parameters, key1)}\nC: {t_stat(parameters, key2)}",
        )
    raw2 = float(parameters.loc[key2, "Value"])
    return (
        f"N: {coefficient(parameters, key1)}\nC raw: {coefficient(parameters, key2)}\nC effective: {scale * raw2:.3f}",
        f"N: {t_stat(parameters, key1)}\nC raw: {t_stat(parameters, key2)}",
    )


def identity_joint_cells(parameters: pd.DataFrame, spec, scale: float) -> tuple[str, str]:
    kind, *keys = spec
    if kind == "scale":
        row = parameters.loc[keys[0]]
        return f"{scale:.6f}", f'{float(row["Rob. t-test"]):.2f}'
    threshold = len(keys) > 2 and keys[-1] == "threshold"
    if threshold:
        keys = keys[:-1]
    if kind == "u":
        key = keys[0]
        raw = float(parameters.loc[key, "Value"])
        return (
            f"Common raw: {coefficient(parameters, key)}\nD2 effective: {scale * raw:.3f}",
            f"Common: {t_stat(parameters, key)}",
        )
    key1, key2 = keys
    if threshold:
        return (
            f"D1: {coefficient(parameters, key1)}\nD2: {coefficient(parameters, key2)}",
            f"D1: {t_stat(parameters, key1)}\nD2: {t_stat(parameters, key2)}",
        )
    raw2 = float(parameters.loc[key2, "Value"])
    return (
        f"D1: {coefficient(parameters, key1)}\nD2 raw: {coefficient(parameters, key2)}\nD2 effective: {scale * raw2:.3f}",
        f"D1: {t_stat(parameters, key1)}\nD2 raw: {t_stat(parameters, key2)}",
    )


def make_header(sheet, start_row: int, title: str, subtitles: tuple[str, str, str]) -> int:
    sheet.merge_cells(start_row=start_row, start_column=1, end_row=start_row, end_column=7)
    cell = sheet.cell(start_row, 1, title)
    cell.fill = PatternFill("solid", fgColor=NAVY)
    cell.font = Font(color=WHITE, bold=True, size=14)
    cell.alignment = Alignment(horizontal="center", vertical="center")

    sheet.merge_cells(start_row=start_row + 1, start_column=1, end_row=start_row + 2, end_column=1)
    sheet.cell(start_row + 1, 1, "Model information")
    for index, (model, subtitle) in enumerate(zip(("Model 1", "Model 2", "Model 3"), subtitles)):
        first = 2 + index * 2
        sheet.merge_cells(start_row=start_row + 1, start_column=first, end_row=start_row + 1, end_column=first + 1)
        sheet.cell(start_row + 1, first, model)
        sheet.merge_cells(start_row=start_row + 2, start_column=first, end_row=start_row + 2, end_column=first + 1)
        sheet.cell(start_row + 2, first, subtitle)
    headers = ["Coeff.", "Robust t-stat"] * 3
    for offset, value in enumerate(headers, start=2):
        sheet.cell(start_row + 3, offset, value)
    sheet.cell(start_row + 3, 1, "Variable")

    for row in range(start_row + 1, start_row + 4):
        for column in range(1, 8):
            cell = sheet.cell(row, column)
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.fill = PatternFill("solid", fgColor=BLUE if column < 6 else GOLD)
            if row in (start_row + 1, start_row + 3):
                cell.font = Font(bold=True)
    return start_row + 4


def write_actual_table(sheet, start_row: int) -> int:
    m1, m2, m3 = load(M1), load(M2), load(M3)
    summary = pd.read_csv(ACTUAL_RESULTS / "age_anchor_model_summary.csv")
    summary = summary.loc[summary["model"] == "Joint_anchor_age_under18_and_age18_24"].iloc[0]
    scale = float(summary["estimated_relative_scale"])
    row = make_header(
        sheet,
        start_row,
        "Actual-data comparison: independent and joint ordered-logit models",
        ("NEISS only", "CPSRMS only", "Joint: separate betas + two shared age anchors + scale"),
    )
    for label, m1_key, m2_key, spec in ACTUAL_ROWS:
        joint_coefficient, joint_t = joint_cells(m3, spec, scale)
        values = [
            label,
            coefficient(m1, m1_key),
            t_stat(m1, m1_key),
            coefficient(m2, m2_key),
            t_stat(m2, m2_key),
            joint_coefficient,
            joint_t,
        ]
        for column, value in enumerate(values, 1):
            cell = sheet.cell(row, column, value)
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="left" if column == 1 else "center", vertical="center", wrap_text=True)
        sheet.row_dimensions[row].height = 43 if "\n" in joint_coefficient else 24
        row += 1
    note = (
        "Notes: N = NEISS; C = CPSRMS. The joint-model CPSRMS effective coefficient is μCPSRMS × raw beta. "
        "Age under 18 and age 18–24 are the shared scale anchors. Stars refer to raw estimated parameters: "
        "* p<0.10, ** p<0.05, *** p<0.01. The scale-row t-stat tests log(μCPSRMS)=0, equivalent to μCPSRMS=1."
    )
    sheet.merge_cells(start_row=row, start_column=1, end_row=row + 1, end_column=7)
    sheet.cell(row, 1, note)
    sheet.cell(row, 1).alignment = Alignment(wrap_text=True, vertical="top")
    sheet.cell(row, 1).font = Font(italic=True, size=9)
    return row + 3


def write_identity_table(sheet, start_row: int) -> int:
    independent, joint = load(IDENTITY_INDEPENDENT), load(IDENTITY_JOINT)
    summary = pd.read_csv(IDENTITY_RESULTS / "identity_test_summary.csv").iloc[0]
    scale = float(summary["estimated_Data2_scale"])
    row = make_header(
        sheet,
        start_row,
        "Identity validation: Dataset 1 copied exactly into Dataset 2",
        ("Dataset 1 only", "Dataset 2 only (identical copy)", "Joint identity model + estimated scale"),
    )
    for label, independent_key, spec in IDENTITY_ROWS:
        joint_coefficient, joint_t = identity_joint_cells(joint, spec, scale)
        values = [
            label,
            coefficient(independent, independent_key),
            t_stat(independent, independent_key),
            coefficient(independent, independent_key),
            t_stat(independent, independent_key),
            joint_coefficient,
            joint_t,
        ]
        for column, value in enumerate(values, 1):
            cell = sheet.cell(row, column, value)
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="left" if column == 1 else "center", vertical="center", wrap_text=True)
        sheet.row_dimensions[row].height = 43 if "\n" in joint_coefficient else 24
        row += 1
    max_difference = pd.read_csv(
        IDENTITY_RESULTS / "identity_test_coefficient_comparison.csv"
    )["effective_difference_Data2_minus_Data1"].abs().max()
    note = (
        f"Notes: D1 = Dataset 1; D2 = Dataset 2. The estimated relative scale is {scale:.6f}; "
        f"the maximum absolute effective coefficient difference is {max_difference:.6f}. "
        "Stars: * p<0.10, ** p<0.05, *** p<0.01. The scale-row t-stat tests log(μData2)=0."
    )
    sheet.merge_cells(start_row=row, start_column=1, end_row=row + 1, end_column=7)
    sheet.cell(row, 1, note)
    sheet.cell(row, 1).alignment = Alignment(wrap_text=True, vertical="top")
    sheet.cell(row, 1).font = Font(italic=True, size=9)
    return row + 3


def format_sheet(sheet) -> None:
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "B5"
    widths = [34, 17, 15, 17, 15, 31, 21]
    for column, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    sheet.print_area = f"A1:G{sheet.max_row}"


def main() -> None:
    workbook = Workbook()

    actual = workbook.active
    actual.title = "Actual data - 3 models"
    write_actual_table(actual, 1)
    format_sheet(actual)

    identity = workbook.create_sheet("Identity test - 3 models")
    write_identity_table(identity, 1)
    format_sheet(identity)

    combined = workbook.create_sheet("Both tables")
    next_row = write_actual_table(combined, 1)
    write_identity_table(combined, next_row)
    format_sheet(combined)

    workbook.save(OUTPUT)
    checked = load_workbook(OUTPUT, read_only=True, data_only=True)
    checked.close()
    print(OUTPUT)


if __name__ == "__main__":
    main()
