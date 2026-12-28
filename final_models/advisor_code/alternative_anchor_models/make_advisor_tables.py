#!/usr/bin/env python3
"""Create advisor-ready tables for the actual and identical-data models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


HERE = Path(__file__).resolve().parent
ACTUAL_DIR = HERE / "results"
IDENTITY_DIR = HERE / "identity_test_results"
OUTPUT = HERE / "advisor_joint_model_validation_tables.xlsx"

ACTUAL_PARAMETER_FILE = (
    ACTUAL_DIR / "Joint_anchor_age_under18_and_age18_24_parameters.csv"
)
IDENTITY_PARAMETER_FILE = (
    IDENTITY_DIR / "NEISS_as_both_datasets_two_age_anchors_parameters.csv"
)

VARIABLES = [
    ("Human related", "human_related", False, True),
    ("Environment related", "environment_related", True, True),
    ("Street/highway", "street_highway_dummy", True, False),
    ("Wet condition", "dummy_wet", True, True),
    ("Age under 18", "dummy_age_under18", True, True),
    ("Age 18–24", "dummy_age_18_24", True, True),
    ("Age above 59", "dummy_age_above59", True, False),
    ("Female", "dummy_female", True, False),
    ("Equipment related", "equipment_related", False, True),
    ("Recreation/sport", "recreation_sport_dummy", False, True),
    ("Rural", "dummy_rural", True, False),
    ("Spring season", "dummy_season_spring", False, True),
    ("Weekend", "dummy_weekend", False, True),
]
IDENTITY_VARIABLES = [row for row in VARIABLES if row[2]]
SHARED_ANCHORS = {"dummy_age_under18", "dummy_age_18_24"}

NAVY = "1F4E78"
BLUE = "D9EAF7"
GREEN = "E2F0D9"
GOLD = "FFF2CC"
PURPLE = "E4DFEC"
SIG_GREEN = "C6EFCE"
WHITE = "FFFFFF"
GRAY = "666666"
THIN = Side(style="thin", color="A6A6A6")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def load_parameters(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)


def metrics(parameters: pd.DataFrame, name: str | None):
    if name is None or name not in parameters.index:
        return [None, None, None]
    row = parameters.loc[name]
    return [
        float(row["Value"]),
        float(row["Rob. t-test"]),
        float(row["Rob. p-value"]),
    ]


def actual_name(variable: str, source: str) -> str:
    stem = f"B_{variable.upper()}"
    return stem if variable in SHARED_ANCHORS else f"{stem}_{source}"


def identity_name(variable: str, source: str) -> str:
    stem = f"B_{variable.upper()}"
    return stem if variable in SHARED_ANCHORS else f"{stem}_{source}"


def actual_table(parameters: pd.DataFrame, scale: float) -> pd.DataFrame:
    rows = []
    for label, variable, in_neiss, in_cpsrms in VARIABLES:
        neiss_name = actual_name(variable, "NEISS") if in_neiss else None
        cps_name = actual_name(variable, "CPSRMS") if in_cpsrms else None
        n_beta, n_t, n_p = metrics(parameters, neiss_name)
        c_beta, c_t, c_p = metrics(parameters, cps_name)
        rows.append(
            {
                "Variable": label,
                "Restriction": (
                    "Shared scale anchor"
                    if variable in SHARED_ANCHORS
                    else "Separate"
                ),
                "NEISS coefficient": n_beta,
                "NEISS robust t": n_t,
                "NEISS robust p": n_p,
                "CPSRMS raw coefficient": c_beta,
                "CPSRMS robust t": c_t,
                "CPSRMS robust p": c_p,
                "CPSRMS effective coefficient (scale × beta)": (
                    scale * c_beta if c_beta is not None else None
                ),
            }
        )
    return pd.DataFrame(rows)


def identity_table(parameters: pd.DataFrame, scale: float) -> pd.DataFrame:
    rows = []
    for label, variable, _, _ in IDENTITY_VARIABLES:
        name1 = identity_name(variable, "DATA1")
        name2 = identity_name(variable, "DATA2")
        beta1, t1, p1 = metrics(parameters, name1)
        beta2, t2, p2 = metrics(parameters, name2)
        effective2 = scale * beta2
        rows.append(
            {
                "Variable": label,
                "Restriction": (
                    "Shared scale anchor"
                    if variable in SHARED_ANCHORS
                    else "Separate"
                ),
                "Dataset 1 coefficient": beta1,
                "Dataset 1 robust t": t1,
                "Dataset 1 robust p": p1,
                "Dataset 2 raw coefficient": beta2,
                "Dataset 2 robust t": t2,
                "Dataset 2 robust p": p2,
                "Dataset 2 effective coefficient (scale × beta)": effective2,
                "Effective difference (Dataset 2 − Dataset 1)": (
                    effective2 - beta1
                ),
            }
        )
    return pd.DataFrame(rows)


def threshold_table(
    actual_parameters: pd.DataFrame, identity_parameters: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    actual_rows = []
    for label, neiss_name, cps_name in (
        ("Threshold 1", "TAU_NEISS", "TAU_CPSRMS"),
        (
            "Threshold difference 2",
            "TAU_NEISS_diff_2",
            "TAU_CPSRMS_diff_2",
        ),
    ):
        n_beta, n_t, n_p = metrics(actual_parameters, neiss_name)
        c_beta, c_t, c_p = metrics(actual_parameters, cps_name)
        actual_rows.append(
            {
                "Threshold": label,
                "NEISS estimate": n_beta,
                "NEISS robust t": n_t,
                "NEISS robust p": n_p,
                "CPSRMS estimate": c_beta,
                "CPSRMS robust t": c_t,
                "CPSRMS robust p": c_p,
            }
        )

    identity_rows = []
    for label, data1_name, data2_name in (
        ("Threshold 1", "TAU1_DATA1", "TAU1_DATA2"),
        ("Threshold difference 2", "DELTA2_DATA1", "DELTA2_DATA2"),
    ):
        b1, t1, p1 = metrics(identity_parameters, data1_name)
        b2, t2, p2 = metrics(identity_parameters, data2_name)
        identity_rows.append(
            {
                "Threshold": label,
                "Dataset 1 estimate": b1,
                "Dataset 1 robust t": t1,
                "Dataset 1 robust p": p1,
                "Dataset 2 estimate": b2,
                "Dataset 2 robust t": t2,
                "Dataset 2 robust p": p2,
                "Difference (Dataset 2 − Dataset 1)": b2 - b1,
            }
        )
    return pd.DataFrame(actual_rows), pd.DataFrame(identity_rows)


def style_title(sheet, row: int, start: int, end: int, title: str) -> None:
    sheet.merge_cells(
        start_row=row, start_column=start, end_row=row, end_column=end
    )
    cell = sheet.cell(row, start, title)
    cell.fill = PatternFill("solid", fgColor=NAVY)
    cell.font = Font(color=WHITE, bold=True, size=13)
    cell.alignment = Alignment(horizontal="center", vertical="center")


def write_table(sheet, frame: pd.DataFrame, row: int, column: int) -> None:
    for offset, header in enumerate(frame.columns):
        cell = sheet.cell(row, column + offset, header)
        cell.fill = PatternFill("solid", fgColor=BLUE)
        cell.font = Font(bold=True)
        cell.border = BORDER
        cell.alignment = Alignment(
            horizontal="center", vertical="center", wrap_text=True
        )

    for row_offset, values in enumerate(frame.itertuples(index=False), 1):
        for column_offset, value in enumerate(values):
            cell = sheet.cell(row + row_offset, column + column_offset)
            if value is not None and not (
                isinstance(value, float) and np.isnan(value)
            ):
                cell.value = value
            cell.border = BORDER
            cell.alignment = Alignment(
                horizontal="left" if column_offset == 0 else "center",
                vertical="center",
                wrap_text=True,
            )
            if isinstance(value, (float, np.floating)):
                cell.number_format = "0.0000"

        # Highlight rows with a statistically significant p-value.
        for header_offset, header in enumerate(frame.columns):
            value = frame.iloc[row_offset - 1, header_offset]
            if "robust p" in header.lower() and pd.notna(value) and value < 0.05:
                sheet.cell(
                    row + row_offset, column + header_offset
                ).fill = PatternFill("solid", fgColor=SIG_GREEN)


def add_summary_box(
    sheet, row: int, column: int, title: str, items: list[tuple[str, object]]
) -> None:
    sheet.merge_cells(
        start_row=row, start_column=column, end_row=row, end_column=column + 1
    )
    title_cell = sheet.cell(row, column, title)
    title_cell.fill = PatternFill("solid", fgColor=GOLD)
    title_cell.font = Font(bold=True)
    title_cell.alignment = Alignment(horizontal="center")
    for offset, (label, value) in enumerate(items, 1):
        sheet.cell(row + offset, column, label)
        sheet.cell(row + offset, column + 1, value)
        if isinstance(value, (float, np.floating)):
            sheet.cell(row + offset, column + 1).number_format = "0.0000"
        for col in (column, column + 1):
            sheet.cell(row + offset, col).border = BORDER


def format_sheet(sheet) -> None:
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "A4"
    for column in range(1, sheet.max_column + 1):
        width = 12
        for cell in sheet[get_column_letter(column)]:
            width = max(width, min(len(str(cell.value or "")) + 2, 35))
        sheet.column_dimensions[get_column_letter(column)].width = width
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    sheet.print_title_rows = "1:3"


def main() -> None:
    actual_parameters = load_parameters(ACTUAL_PARAMETER_FILE)
    identity_parameters = load_parameters(IDENTITY_PARAMETER_FILE)

    actual_summary = pd.read_csv(ACTUAL_DIR / "age_anchor_model_summary.csv")
    actual_summary = actual_summary.loc[
        actual_summary["model"]
        == "Joint_anchor_age_under18_and_age18_24"
    ].iloc[0]
    identity_summary = pd.read_csv(
        IDENTITY_DIR / "identity_test_summary.csv"
    ).iloc[0]

    actual_scale = float(actual_summary["estimated_relative_scale"])
    identity_scale = float(identity_summary["estimated_Data2_scale"])
    actual = actual_table(actual_parameters, actual_scale)
    identity = identity_table(identity_parameters, identity_scale)
    actual_thresholds, identity_thresholds = threshold_table(
        actual_parameters, identity_parameters
    )

    actual.to_csv(ACTUAL_DIR / "advisor_actual_joint_table.csv", index=False)
    identity.to_csv(
        IDENTITY_DIR / "advisor_identity_joint_table.csv", index=False
    )

    workbook = Workbook()
    both = workbook.active
    both.title = "Both results"
    style_title(
        both,
        1,
        1,
        9,
        "Actual NEISS–CPSRMS joint model (two age anchors)",
    )
    style_title(
        both,
        1,
        11,
        20,
        "Identity test: NEISS used as both Dataset 1 and Dataset 2",
    )
    write_table(both, actual, 3, 1)
    write_table(both, identity, 3, 11)
    add_summary_box(
        both,
        19,
        1,
        "Actual-model scale result",
        [
            ("Relative CPSRMS scale", actual_scale),
            ("95% CI lower", actual_summary["scale_95pct_CI_low"]),
            ("95% CI upper", actual_summary["scale_95pct_CI_high"]),
            ("p-value: scale = 1", actual_summary["p_value_scale_equals_1"]),
            ("Log-likelihood", actual_summary["log_likelihood"]),
        ],
    )
    add_summary_box(
        both,
        19,
        11,
        "Identity-test scale result",
        [
            ("Relative Dataset 2 scale", identity_scale),
            ("Difference from 1", identity_summary["difference_from_1"]),
            ("95% CI lower", identity_summary["scale_95pct_CI_low"]),
            ("95% CI upper", identity_summary["scale_95pct_CI_high"]),
            ("p-value: scale = 1", identity_summary["p_value_scale_equals_1"]),
        ],
    )
    format_sheet(both)

    actual_sheet = workbook.create_sheet("Actual joint model")
    style_title(actual_sheet, 1, 1, len(actual.columns), "Actual joint model")
    actual_sheet["A2"] = (
        "NEISS scale = 1; CPSRMS scale estimated. Green p-values indicate p < 0.05."
    )
    actual_sheet["A2"].font = Font(italic=True, color=GRAY)
    write_table(actual_sheet, actual, 3, 1)
    threshold_start = 5 + len(actual)
    style_title(
        actual_sheet,
        threshold_start,
        1,
        len(actual_thresholds.columns),
        "Source-specific thresholds",
    )
    write_table(actual_sheet, actual_thresholds, threshold_start + 1, 1)
    add_summary_box(
        actual_sheet,
        threshold_start,
        len(actual_thresholds.columns) + 2,
        "Scale and fit",
        [
            ("Relative CPSRMS scale", actual_scale),
            ("95% CI lower", actual_summary["scale_95pct_CI_low"]),
            ("95% CI upper", actual_summary["scale_95pct_CI_high"]),
            ("p-value: scale = 1", actual_summary["p_value_scale_equals_1"]),
            ("Log-likelihood", actual_summary["log_likelihood"]),
            ("AIC", actual_summary["AIC"]),
            ("BIC", actual_summary["BIC"]),
        ],
    )
    format_sheet(actual_sheet)

    identity_sheet = workbook.create_sheet("Identity test")
    style_title(
        identity_sheet,
        1,
        1,
        len(identity.columns),
        "Identity validation: identical NEISS samples",
    )
    identity_sheet["A2"] = (
        "Dataset 1 scale = 1; Dataset 2 scale estimated. Effective differences should be approximately zero."
    )
    identity_sheet["A2"].font = Font(italic=True, color=GRAY)
    write_table(identity_sheet, identity, 3, 1)
    threshold_start = 5 + len(identity)
    style_title(
        identity_sheet,
        threshold_start,
        1,
        len(identity_thresholds.columns),
        "Source-specific thresholds",
    )
    write_table(identity_sheet, identity_thresholds, threshold_start + 1, 1)
    add_summary_box(
        identity_sheet,
        threshold_start,
        len(identity_thresholds.columns) + 2,
        "Scale and fit",
        [
            ("Dataset 1 observations", identity_summary["Data1_observations"]),
            ("Dataset 2 observations", identity_summary["Data2_observations"]),
            ("Relative Dataset 2 scale", identity_scale),
            ("Difference from 1", identity_summary["difference_from_1"]),
            ("95% CI lower", identity_summary["scale_95pct_CI_low"]),
            ("95% CI upper", identity_summary["scale_95pct_CI_high"]),
            ("p-value: scale = 1", identity_summary["p_value_scale_equals_1"]),
        ],
    )
    format_sheet(identity_sheet)

    workbook.save(OUTPUT)
    checked = load_workbook(OUTPUT, read_only=True, data_only=True)
    checked.close()
    print(OUTPUT)


if __name__ == "__main__":
    main()
