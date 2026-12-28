#!/usr/bin/env python3
"""Create one aligned Excel table for the four revised final models."""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

from make_publication_table import MODELS


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "Revised_4_models_combined_table.xlsx"

# label, dataset, Model 1 key, Model 2 key, Model 3 key, Model 4 key,
# models in which the coefficient is unified across NEISS and CPSRMS.
ROWS = [
    ("Human related", "CPSRMS", None, "B_HUMAN_RELATED", "B_HUMAN_RELATED_CPSRMS", "B_HUMAN_RELATED_CPSRMS", set()),
    ("Environment related", "NEISS", "B_ENVIRONMENT_RELATED", None, "B_ENVIRONMENT_RELATED", "B_ENVIRONMENT_RELATED", {"m3", "m4"}),
    ("Environment related", "CPSRMS", None, "B_ENVIRONMENT_RELATED", "B_ENVIRONMENT_RELATED", "B_ENVIRONMENT_RELATED", {"m3", "m4"}),
    ("Street/highway", "NEISS", "B_STREET_HIGHWAY_DUMMY", None, "B_STREET_HIGHWAY_DUMMY_NEISS", "B_STREET_HIGHWAY_DUMMY_NEISS", set()),
    ("Wet condition", "NEISS", "B_DUMMY_WET", None, "B_DUMMY_WET_NEISS", "B_DUMMY_WET", {"m4"}),
    ("Wet condition", "CPSRMS", None, "B_DUMMY_WET", "B_DUMMY_WET_CPSRMS", "B_DUMMY_WET", {"m4"}),
    ("Age under 18", "NEISS", "B_DUMMY_AGE_UNDER18", None, "B_DUMMY_AGE_UNDER18_NEISS", "B_DUMMY_AGE_UNDER18_NEISS", set()),
    ("Age under 18", "CPSRMS", None, "B_DUMMY_AGE_UNDER18", "B_DUMMY_AGE_UNDER18_CPSRMS", "B_DUMMY_AGE_UNDER18_CPSRMS", set()),
    ("Age 18–24", "NEISS", "B_DUMMY_AGE_18_24", None, "B_DUMMY_AGE_18_24_NEISS", "B_DUMMY_AGE_18_24", {"m4"}),
    ("Age 18–24", "CPSRMS", None, "B_DUMMY_AGE_18_24", "B_DUMMY_AGE_18_24_CPSRMS", "B_DUMMY_AGE_18_24", {"m4"}),
    ("Age above 59", "NEISS", "B_DUMMY_AGE_ABOVE59", None, "B_DUMMY_AGE_ABOVE59_NEISS", "B_DUMMY_AGE_ABOVE59_NEISS", set()),
    ("Age above 59", "CPSRMS", None, "B_DUMMY_AGE_ABOVE59", None, None, set()),
    ("Female", "NEISS", "B_DUMMY_FEMALE", None, "B_DUMMY_FEMALE_NEISS", "B_DUMMY_FEMALE_NEISS", set()),
    ("Equipment related", "CPSRMS", None, "B_EQUIPMENT_RELATED", "B_EQUIPMENT_RELATED_CPSRMS", "B_EQUIPMENT_RELATED_CPSRMS", set()),
    ("Recreation/sport", "CPSRMS", None, "B_RECREATION_SPORT_DUMMY", "B_RECREATION_SPORT_DUMMY_CPSRMS", "B_RECREATION_SPORT_DUMMY_CPSRMS", set()),
    ("Rural", "NEISS", "B_DUMMY_RURAL", None, "B_DUMMY_RURAL_NEISS", "B_DUMMY_RURAL_NEISS", set()),
    ("Black race", "NEISS", "B_DUMMY_RACE_BLACK", None, None, None, set()),
    ("Spring season", "CPSRMS", None, "B_DUMMY_SEASON_SPRING", "B_DUMMY_SEASON_SPRING_CPSRMS", "B_DUMMY_SEASON_SPRING_CPSRMS", set()),
    ("Weekend", "CPSRMS", None, "B_DUMMY_WEEKEND", "B_DUMMY_WEEKEND_CPSRMS", "B_DUMMY_WEEKEND_CPSRMS", set()),
    ("Threshold 1", "NEISS", "TAU_NEISS", None, "TAU_NEISS", "TAU_NEISS", set()),
    ("Threshold 1", "CPSRMS", None, "TAU_CPSRMS", "TAU_CPSRMS", "TAU_CPSRMS", set()),
    ("Threshold difference 2", "NEISS", "TAU_NEISS_diff_2", None, "TAU_NEISS_diff_2", "TAU_NEISS_diff_2", set()),
    ("Threshold difference 2", "CPSRMS", None, "TAU_CPSRMS_diff_2", "TAU_CPSRMS_diff_2", "TAU_CPSRMS_diff_2", set()),
    ("Log scale ratio", "Joint", None, None, "LOG_MORIKAWA_RATIO", "LOG_MORIKAWA_RATIO", set()),
]

HEADERS = ["Variable", "Dataset"]
for model_number in range(1, 5):
    HEADERS.extend(
        [
            f"M{model_number} Value",
            f"M{model_number} Robust SE",
            f"M{model_number} Robust t",
            f"M{model_number} Robust p",
        ]
    )
HEADERS.append("Unified in")

TITLE_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FILLS = [
    PatternFill("solid", fgColor="D9E7F5"),
    PatternFill("solid", fgColor="E2F0D9"),
    PatternFill("solid", fgColor="FFF2CC"),
    PatternFill("solid", fgColor="E4DFEC"),
]
SIGNIFICANT_FILL = PatternFill("solid", fgColor="C6EFCE")
SCALE_FILL = PatternFill("solid", fgColor="DDEBFF")
THIN_GRAY = Side(style="thin", color="A6A6A6")
BORDER = Border(left=THIN_GRAY, right=THIN_GRAY, top=THIN_GRAY, bottom=THIN_GRAY)


def values(model: str, key: str | None) -> tuple[list[float | None], bool]:
    if key is None or key not in MODELS[model]:
        return [None, None, None, None], False
    row = MODELS[model][key]
    result = [
        float(row["Value"]),
        float(row["Rob. Std err"]),
        float(row["Rob. t-test"]),
        float(row["Rob. p-value"]),
    ]
    return result, result[-1] < 0.05


def main() -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "All four models"
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "C4"

    last_column = len(HEADERS)
    last_letter = get_column_letter(last_column)
    sheet.merge_cells(f"A1:{last_letter}1")
    sheet["A1"] = "Revised final ordered-logit models — one combined table"
    sheet["A1"].fill = TITLE_FILL
    sheet["A1"].font = Font(color="FFFFFF", bold=True, size=14)
    sheet["A1"].alignment = Alignment(horizontal="center", vertical="center")

    sheet.merge_cells(f"A2:{last_letter}2")
    sheet["A2"] = (
        "M1: NEISS independent | M2: CPSRMS independent | "
        "M3: Joint, environment unified | M4: Joint, partial unification | "
        "Green: p<0.05"
    )
    sheet["A2"].font = Font(italic=True, color="555555", size=9)
    sheet["A2"].alignment = Alignment(horizontal="center")

    for column, header in enumerate(HEADERS, start=1):
        cell = sheet.cell(3, column, header)
        if column <= 2 or column == last_column:
            cell.fill = PatternFill("solid", fgColor="D9E7F5")
        else:
            cell.fill = HEADER_FILLS[(column - 3) // 4]
        cell.font = Font(bold=True)
        cell.border = BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for excel_row, (label, dataset, m1, m2, m3, m4, unified) in enumerate(ROWS, start=4):
        sheet.cell(excel_row, 1, label)
        sheet.cell(excel_row, 2, dataset)
        for model_index, (model, key) in enumerate(zip(("m1", "m2", "m3", "m4"), (m1, m2, m3, m4))):
            result, significant = values(model, key)
            start_column = 3 + model_index * 4
            for offset, value in enumerate(result):
                cell = sheet.cell(excel_row, start_column + offset, value)
                cell.number_format = "0.0000"
                if offset == 3 and value is not None and 0 < abs(value) < 0.0001:
                    cell.number_format = "0.00E+00"
                if significant:
                    cell.fill = SIGNIFICANT_FILL

        unified_text = ", ".join(model.upper() for model in ("m3", "m4") if model in unified)
        sheet.cell(excel_row, last_column, unified_text or "—")
        for column in range(1, last_column + 1):
            cell = sheet.cell(excel_row, column)
            cell.border = BORDER
            cell.alignment = Alignment(
                horizontal="left" if column == 1 else "center",
                vertical="center",
                wrap_text=True,
            )
            if label == "Log scale ratio":
                cell.fill = SCALE_FILL
        sheet.cell(excel_row, 1).font = Font(bold=True)

    final_row = 3 + len(ROWS)
    table_ref = f"A3:{last_letter}{final_row}"
    excel_table = Table(displayName="RevisedFinalModelComparison", ref=table_ref)
    excel_table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=False,
        showColumnStripes=False,
    )
    sheet.add_table(excel_table)

    sheet.column_dimensions["A"].width = 24
    sheet.column_dimensions["B"].width = 12
    for column in range(3, last_column):
        sheet.column_dimensions[get_column_letter(column)].width = 13
    sheet.column_dimensions[last_letter].width = 14
    sheet.row_dimensions[1].height = 26
    sheet.row_dimensions[2].height = 20
    sheet.row_dimensions[3].height = 38

    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 1
    sheet.print_title_rows = "1:3"

    workbook.save(OUTPUT)
    checked = load_workbook(OUTPUT, read_only=True, data_only=True)
    checked.close()
    print(OUTPUT)


if __name__ == "__main__":
    main()
