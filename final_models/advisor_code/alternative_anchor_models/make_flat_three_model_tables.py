#!/usr/bin/env python3
"""Create flat Excel tables matching the requested M1/M2/joint layout."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
REVISED = PROJECT_ROOT / "final_models" / "revised_final_models" / "results"
ACTUAL = HERE / "results"
IDENTITY = HERE / "identity_test_results"
OUTPUT = HERE / "advisor_three_model_comparison_tables.xlsx"


def read_parameters(path: Path) -> pd.DataFrame:
    """Load parameter tables written by old or current Biogeme versions."""
    table = pd.read_csv(path, index_col=0)
    return table.rename(
        columns={
            "Robust std err.": "Rob. Std err",
            "Robust t-stat.": "Rob. t-test",
            "Robust p-value": "Rob. p-value",
        }
    )


M1 = read_parameters(REVISED / "Model_1_NEISS_revised_parameters.csv")
M2 = read_parameters(REVISED / "Model_2_CPSRMS_revised_parameters.csv")
M3 = read_parameters(
    ACTUAL / "Joint_anchor_age_under18_and_age18_24_parameters.csv"
)
IDENTITY_INDEPENDENT = read_parameters(
    IDENTITY / "NEISS_identity_independent_model_parameters.csv"
)
IDENTITY_JOINT = read_parameters(
    IDENTITY / "NEISS_as_both_datasets_two_age_anchors_parameters.csv"
)

# label, dataset, M1 key, M2 key, joint key
ACTUAL_ROWS = [
    ("Human related", "CPSRMS", None, "B_HUMAN_RELATED", "B_HUMAN_RELATED_CPSRMS"),
    ("Environment related", "NEISS", "B_ENVIRONMENT_RELATED", None, "B_ENVIRONMENT_RELATED_NEISS"),
    ("Environment related", "CPSRMS", None, "B_ENVIRONMENT_RELATED", "B_ENVIRONMENT_RELATED_CPSRMS"),
    ("Street/highway", "NEISS", "B_STREET_HIGHWAY_DUMMY", None, "B_STREET_HIGHWAY_DUMMY_NEISS"),
    ("Wet condition", "NEISS", "B_DUMMY_WET", None, "B_DUMMY_WET_NEISS"),
    ("Wet condition", "CPSRMS", None, "B_DUMMY_WET", "B_DUMMY_WET_CPSRMS"),
    ("Age under 18", "NEISS", "B_DUMMY_AGE_UNDER18", None, "B_DUMMY_AGE_UNDER18"),
    ("Age under 18", "CPSRMS", None, "B_DUMMY_AGE_UNDER18", "B_DUMMY_AGE_UNDER18"),
    ("Age 18–24", "NEISS", "B_DUMMY_AGE_18_24", None, "B_DUMMY_AGE_18_24"),
    ("Age 18–24", "CPSRMS", None, "B_DUMMY_AGE_18_24", "B_DUMMY_AGE_18_24"),
    ("Age above 59", "NEISS", "B_DUMMY_AGE_ABOVE59", None, "B_DUMMY_AGE_ABOVE59_NEISS"),
    ("Age above 59", "CPSRMS", None, "B_DUMMY_AGE_ABOVE59", None),
    ("Female", "NEISS", "B_DUMMY_FEMALE", None, "B_DUMMY_FEMALE_NEISS"),
    ("Equipment related", "CPSRMS", None, "B_EQUIPMENT_RELATED", "B_EQUIPMENT_RELATED_CPSRMS"),
    ("Recreation/sport", "CPSRMS", None, "B_RECREATION_SPORT_DUMMY", "B_RECREATION_SPORT_DUMMY_CPSRMS"),
    ("Rural", "NEISS", "B_DUMMY_RURAL", None, "B_DUMMY_RURAL_NEISS"),
    ("Black race", "NEISS", "B_DUMMY_RACE_BLACK", None, None),
    ("Spring season", "CPSRMS", None, "B_DUMMY_SEASON_SPRING", "B_DUMMY_SEASON_SPRING_CPSRMS"),
    ("Weekend", "CPSRMS", None, "B_DUMMY_WEEKEND", "B_DUMMY_WEEKEND_CPSRMS"),
    ("Threshold 1", "NEISS", "TAU_NEISS", None, "TAU_NEISS"),
    ("Threshold 1", "CPSRMS", None, "TAU_CPSRMS", "TAU_CPSRMS"),
    ("Threshold difference 2", "NEISS", "TAU_NEISS_diff_2", None, "TAU_NEISS_diff_2"),
    ("Threshold difference 2", "CPSRMS", None, "TAU_CPSRMS_diff_2", "TAU_CPSRMS_diff_2"),
    ("Log scale ratio", "Joint", None, None, "LOG_MORIKAWA_RATIO"),
]

IDENTITY_VARIABLES = [
    ("Environment related", "environment_related"),
    ("Street/highway", "street_highway_dummy"),
    ("Wet condition", "dummy_wet"),
    ("Age under 18", "dummy_age_under18"),
    ("Age 18–24", "dummy_age_18_24"),
    ("Age above 59", "dummy_age_above59"),
    ("Female", "dummy_female"),
    ("Rural", "dummy_rural"),
]
SHARED = {"dummy_age_under18", "dummy_age_18_24"}

HEADERS = [
    "Variable",
    "Dataset",
    "M1 Value",
    "M1 Robust t",
    "M2 Value",
    "M2 Robust t",
    "M3 Value",
    "M3 Robust t",
]

BLUE = "D9E7F5"
GREEN = "E2F0D9"
PURPLE = "E4DFEC"
SIGNIFICANT = "C6EFCE"
SCALE = "D9E5F6"
NAVY = "1F4E78"
WHITE = "FFFFFF"
THIN = Side(style="thin", color="A6A6A6")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def estimate(parameters: pd.DataFrame, key: str | None):
    if key is None or key not in parameters.index:
        return None, None, None
    row = parameters.loc[key]
    return (
        float(row["Value"]),
        float(row["Rob. t-test"]),
        float(row["Rob. p-value"]),
    )


def actual_records():
    records = []
    for label, dataset, m1_key, m2_key, m3_key in ACTUAL_ROWS:
        m1_value, m1_t, m1_p = estimate(M1, m1_key)
        m2_value, m2_t, m2_p = estimate(M2, m2_key)
        m3_value, m3_t, m3_p = estimate(M3, m3_key)
        records.append(
            {
                "Variable": label,
                "Dataset": dataset,
                "M1 Value": m1_value,
                "M1 Robust t": m1_t,
                "M2 Value": m2_value,
                "M2 Robust t": m2_t,
                "M3 Value": m3_value,
                "M3 Robust t": m3_t,
                "_M1 p": m1_p,
                "_M2 p": m2_p,
                "_M3 p": m3_p,
            }
        )
    return records


def identity_records():
    records = []
    for label, variable in IDENTITY_VARIABLES:
        independent_key = f"B_{variable.upper()}"
        shared_key = independent_key if variable in SHARED else None
        for dataset, suffix in (("Data 1", "DATA1"), ("Data 2", "DATA2")):
            m1_key = independent_key if dataset == "Data 1" else None
            m2_key = independent_key if dataset == "Data 2" else None
            joint_key = shared_key or f"{independent_key}_{suffix}"
            m1_value, m1_t, m1_p = estimate(IDENTITY_INDEPENDENT, m1_key)
            m2_value, m2_t, m2_p = estimate(IDENTITY_INDEPENDENT, m2_key)
            m3_value, m3_t, m3_p = estimate(IDENTITY_JOINT, joint_key)
            records.append(
                {
                    "Variable": label,
                    "Dataset": dataset,
                    "M1 Value": m1_value,
                    "M1 Robust t": m1_t,
                    "M2 Value": m2_value,
                    "M2 Robust t": m2_t,
                    "M3 Value": m3_value,
                    "M3 Robust t": m3_t,
                    "_M1 p": m1_p,
                    "_M2 p": m2_p,
                    "_M3 p": m3_p,
                }
            )

    for label, independent_key, data1_key, data2_key in (
        ("Threshold 1", "TAU1", "TAU1_DATA1", "TAU1_DATA2"),
        ("Threshold difference 2", "DELTA2", "DELTA2_DATA1", "DELTA2_DATA2"),
    ):
        for dataset, joint_key in (("Data 1", data1_key), ("Data 2", data2_key)):
            m1_key = independent_key if dataset == "Data 1" else None
            m2_key = independent_key if dataset == "Data 2" else None
            m1_value, m1_t, m1_p = estimate(IDENTITY_INDEPENDENT, m1_key)
            m2_value, m2_t, m2_p = estimate(IDENTITY_INDEPENDENT, m2_key)
            m3_value, m3_t, m3_p = estimate(IDENTITY_JOINT, joint_key)
            records.append(
                {
                    "Variable": label,
                    "Dataset": dataset,
                    "M1 Value": m1_value,
                    "M1 Robust t": m1_t,
                    "M2 Value": m2_value,
                    "M2 Robust t": m2_t,
                    "M3 Value": m3_value,
                    "M3 Robust t": m3_t,
                    "_M1 p": m1_p,
                    "_M2 p": m2_p,
                    "_M3 p": m3_p,
                }
            )

    value, t_value, p_value = estimate(IDENTITY_JOINT, "LOG_SCALE_DATA2")
    records.append(
        {
            "Variable": "Log scale ratio",
            "Dataset": "Joint",
            "M1 Value": None,
            "M1 Robust t": None,
            "M2 Value": None,
            "M2 Robust t": None,
            "M3 Value": value,
            "M3 Robust t": t_value,
            "_M1 p": None,
            "_M2 p": None,
            "_M3 p": p_value,
        }
    )
    return records


def write_section(
    sheet,
    start_row: int,
    title: str,
    subtitle: str,
    records,
    table_name: str,
):
    end_column = len(HEADERS)
    sheet.merge_cells(
        start_row=start_row,
        start_column=1,
        end_row=start_row,
        end_column=end_column,
    )
    title_cell = sheet.cell(start_row, 1, title)
    title_cell.fill = PatternFill("solid", fgColor=NAVY)
    title_cell.font = Font(color=WHITE, bold=True, size=14)
    title_cell.alignment = Alignment(horizontal="center")

    sheet.merge_cells(
        start_row=start_row + 1,
        start_column=1,
        end_row=start_row + 1,
        end_column=end_column,
    )
    subtitle_cell = sheet.cell(start_row + 1, 1, subtitle)
    subtitle_cell.font = Font(italic=True, color="555555")
    subtitle_cell.alignment = Alignment(horizontal="center")

    header_row = start_row + 2
    header_fills = [BLUE, BLUE, BLUE, BLUE, GREEN, GREEN, PURPLE, PURPLE]
    for column, (header, fill) in enumerate(zip(HEADERS, header_fills), 1):
        cell = sheet.cell(header_row, column, header)
        cell.fill = PatternFill("solid", fgColor=fill)
        cell.font = Font(bold=True)
        cell.border = BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for row_offset, record in enumerate(records, 1):
        excel_row = header_row + row_offset
        for column, header in enumerate(HEADERS, 1):
            value = record[header]
            cell = sheet.cell(excel_row, column, value)
            cell.border = BORDER
            cell.alignment = Alignment(
                horizontal="left" if column == 1 else "center",
                vertical="center",
            )
            if column >= 3 and value is not None:
                cell.number_format = "0.0000"
        sheet.cell(excel_row, 1).font = Font(bold=True)

        for model_index, p_key in enumerate(("_M1 p", "_M2 p", "_M3 p")):
            p_value = record[p_key]
            if p_value is not None and p_value < 0.05:
                value_column = 3 + model_index * 2
                for column in (value_column, value_column + 1):
                    sheet.cell(excel_row, column).fill = PatternFill(
                        "solid", fgColor=SIGNIFICANT
                    )
        if record["Variable"] == "Log scale ratio":
            for column in range(1, end_column + 1):
                sheet.cell(excel_row, column).fill = PatternFill(
                    "solid", fgColor=SCALE
                )

    last_row = header_row + len(records)
    table = Table(
        displayName=table_name,
        ref=f"A{header_row}:H{last_row}",
    )
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=False,
        showColumnStripes=False,
    )
    sheet.add_table(table)
    return last_row + 2


def format_sheet(sheet):
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "C4"
    widths = [29, 14, 15, 16, 15, 16, 15, 16]
    for column, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    sheet.print_area = f"A1:H{sheet.max_row}"


def main():
    actual = actual_records()
    identity = identity_records()
    workbook = Workbook()

    actual_sheet = workbook.active
    actual_sheet.title = "Actual data"
    write_section(
        actual_sheet,
        1,
        "Models 1–3: actual NEISS and CPSRMS data",
        "M1: NEISS independent | M2: CPSRMS independent | M3: Joint, two shared age anchors + scale | Green: p<0.05",
        actual,
        "ActualThreeModelTable",
    )
    format_sheet(actual_sheet)

    identity_sheet = workbook.create_sheet("Identity test")
    write_section(
        identity_sheet,
        1,
        "Models 1–3: identical-data validation",
        "M1: Dataset 1 independent | M2: identical Dataset 2 independent | M3: Joint identity model + scale | Green: p<0.05",
        identity,
        "IdentityThreeModelTable",
    )
    format_sheet(identity_sheet)

    combined = workbook.create_sheet("Both tables")
    next_row = write_section(
        combined,
        1,
        "Models 1–3: actual NEISS and CPSRMS data",
        "M1: NEISS independent | M2: CPSRMS independent | M3: Joint, two shared age anchors + scale | Green: p<0.05",
        actual,
        "CombinedActualTable",
    )
    write_section(
        combined,
        next_row,
        "Models 1–3: identical-data validation",
        "M1: Dataset 1 independent | M2: identical Dataset 2 independent | M3: Joint identity model + scale | Green: p<0.05",
        identity,
        "CombinedIdentityTable",
    )
    format_sheet(combined)

    workbook.save(OUTPUT)
    checked = load_workbook(OUTPUT, read_only=True, data_only=True)
    checked.close()
    print(OUTPUT)


if __name__ == "__main__":
    main()
