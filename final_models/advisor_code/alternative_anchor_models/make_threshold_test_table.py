#!/usr/bin/env python3
"""Create a styled Excel table for the threshold-equality tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
TEST_DIR = HERE / "threshold_equality_tests"
REVISED_DIR = PROJECT_ROOT / "final_models" / "revised_final_models" / "results"
OUTPUT = TEST_DIR / "threshold_equality_LR_tests.xlsx"

M1 = pd.read_csv(REVISED_DIR / "Model_1_NEISS_revised_parameters.csv", index_col=0)
M2 = pd.read_csv(REVISED_DIR / "Model_2_CPSRMS_revised_parameters.csv", index_col=0)
M3 = pd.read_csv(TEST_DIR / "Thresholds_unrestricted_parameters.csv", index_col=0)
M4 = pd.read_csv(TEST_DIR / "Threshold_gap_shared_parameters.csv", index_col=0)
M5 = pd.read_csv(TEST_DIR / "Both_thresholds_shared_parameters.csv", index_col=0)

ROWS = [
    ("Human related", "CPSRMS", None, "B_HUMAN_RELATED", "B_HUMAN_RELATED_CPSRMS", "B_HUMAN_RELATED_CPSRMS"),
    ("Environment related", "NEISS", "B_ENVIRONMENT_RELATED", None, "B_ENVIRONMENT_RELATED_NEISS", "B_ENVIRONMENT_RELATED_NEISS"),
    ("Environment related", "CPSRMS", None, "B_ENVIRONMENT_RELATED", "B_ENVIRONMENT_RELATED_CPSRMS", "B_ENVIRONMENT_RELATED_CPSRMS"),
    ("Street/highway", "NEISS", "B_STREET_HIGHWAY_DUMMY", None, "B_STREET_HIGHWAY_DUMMY_NEISS", "B_STREET_HIGHWAY_DUMMY_NEISS"),
    ("Wet condition", "NEISS", "B_DUMMY_WET", None, "B_DUMMY_WET_NEISS", "B_DUMMY_WET_NEISS"),
    ("Wet condition", "CPSRMS", None, "B_DUMMY_WET", "B_DUMMY_WET_CPSRMS", "B_DUMMY_WET_CPSRMS"),
    ("Age under 18", "NEISS", "B_DUMMY_AGE_UNDER18", None, "B_DUMMY_AGE_UNDER18", "B_DUMMY_AGE_UNDER18"),
    ("Age under 18", "CPSRMS", None, "B_DUMMY_AGE_UNDER18", "B_DUMMY_AGE_UNDER18", "B_DUMMY_AGE_UNDER18"),
    ("Age 18–24", "NEISS", "B_DUMMY_AGE_18_24", None, "B_DUMMY_AGE_18_24", "B_DUMMY_AGE_18_24"),
    ("Age 18–24", "CPSRMS", None, "B_DUMMY_AGE_18_24", "B_DUMMY_AGE_18_24", "B_DUMMY_AGE_18_24"),
    ("Age above 59", "NEISS", "B_DUMMY_AGE_ABOVE59", None, "B_DUMMY_AGE_ABOVE59_NEISS", "B_DUMMY_AGE_ABOVE59_NEISS"),
    ("Age above 59", "CPSRMS", None, "B_DUMMY_AGE_ABOVE59", None, None),
    ("Female", "NEISS", "B_DUMMY_FEMALE", None, "B_DUMMY_FEMALE_NEISS", "B_DUMMY_FEMALE_NEISS"),
    ("Equipment related", "CPSRMS", None, "B_EQUIPMENT_RELATED", "B_EQUIPMENT_RELATED_CPSRMS", "B_EQUIPMENT_RELATED_CPSRMS"),
    ("Recreation/sport", "CPSRMS", None, "B_RECREATION_SPORT_DUMMY", "B_RECREATION_SPORT_DUMMY_CPSRMS", "B_RECREATION_SPORT_DUMMY_CPSRMS"),
    ("Rural", "NEISS", "B_DUMMY_RURAL", None, "B_DUMMY_RURAL_NEISS", "B_DUMMY_RURAL_NEISS"),
    ("Black race", "NEISS", "B_DUMMY_RACE_BLACK", None, None, None),
    ("Spring season", "CPSRMS", None, "B_DUMMY_SEASON_SPRING", "B_DUMMY_SEASON_SPRING_CPSRMS", "B_DUMMY_SEASON_SPRING_CPSRMS"),
    ("Weekend", "CPSRMS", None, "B_DUMMY_WEEKEND", "B_DUMMY_WEEKEND_CPSRMS", "B_DUMMY_WEEKEND_CPSRMS"),
    ("Threshold 1", "NEISS", "TAU_NEISS", None, "TAU_NEISS", "TAU_NEISS"),
    ("Threshold 1", "CPSRMS", None, "TAU_CPSRMS", "TAU_CPSRMS", "TAU_CPSRMS"),
    ("Threshold difference 2", "NEISS", "TAU_NEISS_diff_2", None, "TAU_NEISS_diff_2", "TAU_DIFF_2_COMMON"),
    ("Threshold difference 2", "CPSRMS", None, "TAU_CPSRMS_diff_2", "TAU_CPSRMS_diff_2", "TAU_DIFF_2_COMMON"),
    ("Log scale ratio", "Joint", None, None, "LOG_MORIKAWA_RATIO", "LOG_MORIKAWA_RATIO"),
]

HEADERS = ["Variable", "Dataset"]
for model in range(1, 6):
    HEADERS.extend([f"M{model} Value", f"M{model} Robust t"])

BLUE = "D9E7F5"
GREEN = "E2F0D9"
GOLD = "FFF2CC"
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
    return float(row["Value"]), float(row["Rob. t-test"]), float(row["Rob. p-value"])


def build_records():
    records = []
    for label, dataset, key1, key2, key3, key4 in ROWS:
        if label == "Threshold 1":
            key5 = "TAU_COMMON"
        elif label == "Threshold difference 2":
            key5 = "TAU_DIFF_2_COMMON"
        else:
            key5 = key4
        row = {"Variable": label, "Dataset": dataset}
        p_values = []
        for model_number, (parameters, key) in enumerate(
            zip((M1, M2, M3, M4, M5), (key1, key2, key3, key4, key5)), 1
        ):
            value, t_value, p_value = estimate(parameters, key)
            row[f"M{model_number} Value"] = value
            row[f"M{model_number} Robust t"] = t_value
            p_values.append(p_value)
        row["_p_values"] = p_values
        records.append(row)
    return records


def write_results_table(sheet, records):
    sheet.merge_cells("A1:L1")
    sheet["A1"] = "Threshold-restriction comparison"
    sheet["A1"].fill = PatternFill("solid", fgColor=NAVY)
    sheet["A1"].font = Font(color=WHITE, bold=True, size=14)
    sheet["A1"].alignment = Alignment(horizontal="center")

    sheet.merge_cells("A2:L2")
    sheet["A2"] = (
        "M1: NEISS independent | M2: CPSRMS independent | "
        "M3: Joint, separate thresholds | M4: Joint, shared threshold gap | "
        "M5: Joint, both thresholds shared | Green: p<0.05"
    )
    sheet["A2"].font = Font(italic=True, color="555555")
    sheet["A2"].alignment = Alignment(horizontal="center")

    fills = [
        BLUE,
        BLUE,
        BLUE,
        BLUE,
        GREEN,
        GREEN,
        GOLD,
        GOLD,
        PURPLE,
        PURPLE,
        "FCE4D6",
        "FCE4D6",
    ]
    for column, (header, fill) in enumerate(zip(HEADERS, fills), 1):
        cell = sheet.cell(3, column, header)
        cell.fill = PatternFill("solid", fgColor=fill)
        cell.font = Font(bold=True)
        cell.border = BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for row_offset, record in enumerate(records, 1):
        excel_row = 3 + row_offset
        for column, header in enumerate(HEADERS, 1):
            value = record[header]
            cell = sheet.cell(excel_row, column, value)
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="left" if column == 1 else "center")
            if column >= 3 and value is not None:
                cell.number_format = "0.0000"
        sheet.cell(excel_row, 1).font = Font(bold=True)

        for model_index, p_value in enumerate(record["_p_values"]):
            if p_value is not None and p_value < 0.05:
                value_column = 3 + model_index * 2
                for column in (value_column, value_column + 1):
                    sheet.cell(excel_row, column).fill = PatternFill("solid", fgColor=SIGNIFICANT)
        if record["Variable"] == "Log scale ratio":
            for column in range(1, 13):
                sheet.cell(excel_row, column).fill = PatternFill("solid", fgColor=SCALE)

    last_row = 3 + len(records)
    table = Table(displayName="ThresholdModelResults", ref=f"A3:L{last_row}")
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=False,
        showColumnStripes=False,
    )
    sheet.add_table(table)
    sheet.freeze_panes = "C4"
    sheet.sheet_view.showGridLines = False
    widths = [29, 14] + [15, 16] * 5
    for column, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 1
    sheet.print_area = f"A1:L{last_row}"


def style_data_sheet(sheet):
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor=BLUE)
    for column_cells in sheet.columns:
        width = min(max(len(str(cell.value or "")) for cell in column_cells) + 2, 48)
        sheet.column_dimensions[column_cells[0].column_letter].width = width


def main():
    tests = pd.read_csv(TEST_DIR / "threshold_equality_LR_tests.csv")
    summary = pd.read_csv(TEST_DIR / "threshold_model_summary.csv")
    parameter_files = {
        "Unrestricted parameters": "Thresholds_unrestricted_parameters.csv",
        "Gap-shared parameters": "Threshold_gap_shared_parameters.csv",
        "Threshold1-shared parameters": "Threshold_1_shared_parameters.csv",
        "Both-shared parameters": "Both_thresholds_shared_parameters.csv",
    }

    workbook = Workbook()
    results_sheet = workbook.active
    results_sheet.title = "Results table"
    write_results_table(results_sheet, build_records())

    for title, frame in (("LR tests", tests), ("Model comparison", summary)):
        sheet = workbook.create_sheet(title)
        for column, header in enumerate(frame.columns, 1):
            sheet.cell(1, column, header)
        for row_index, values in enumerate(frame.itertuples(index=False), 2):
            for column, value in enumerate(values, 1):
                sheet.cell(row_index, column, value)
        style_data_sheet(sheet)

    for title, filename in parameter_files.items():
        frame = pd.read_csv(TEST_DIR / filename)
        sheet = workbook.create_sheet(title[:31])
        for column, header in enumerate(frame.columns, 1):
            sheet.cell(1, column, header)
        for row_index, values in enumerate(frame.itertuples(index=False), 2):
            for column, value in enumerate(values, 1):
                sheet.cell(row_index, column, value)
        style_data_sheet(sheet)

    workbook.save(OUTPUT)
    checked = load_workbook(OUTPUT, read_only=True, data_only=True)
    checked.close()
    print(OUTPUT)


if __name__ == "__main__":
    main()
