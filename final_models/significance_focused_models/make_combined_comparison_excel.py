#!/usr/bin/env python3
"""Create one numeric Excel table comparing all four final models."""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo

from make_combined_comparison_table import MODELS, ROWS


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "Final_4_models_combined_table.xlsx"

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


def result_values(model: str, key: str | None) -> tuple[list[float | None], bool]:
    if key is None or key not in MODELS[model]:
        return [None, None, None, None], False
    result = MODELS[model][key]
    values = [
        float(result["Value"]),
        float(result["Robust std err."]),
        float(result["Robust t-stat."]),
        float(result["Robust p-value"]),
    ]
    return values, values[-1] < 0.05


def main() -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "One combined table"
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "C4"

    last_column = len(HEADERS)
    last_column_letter = get_column_letter(last_column)
    sheet.merge_cells(f"A1:{last_column_letter}1")
    sheet["A1"] = "Final ordered-logit models — one combined numeric table"
    sheet["A1"].fill = TITLE_FILL
    sheet["A1"].font = Font(color="FFFFFF", bold=True, size=14)
    sheet["A1"].alignment = Alignment(horizontal="center", vertical="center")

    sheet.merge_cells(f"A2:{last_column_letter}2")
    sheet["A2"] = (
        "M1: NEISS independent | M2: CPSRMS independent | "
        "M3: Joint, 2 unified | M4: Joint, 7 unified | Green: p<0.05"
    )
    sheet["A2"].font = Font(italic=True, color="555555", size=9)
    sheet["A2"].alignment = Alignment(horizontal="center")

    for column, header in enumerate(HEADERS, start=1):
        cell = sheet.cell(row=3, column=column, value=header)
        if column <= 2 or column == last_column:
            cell.fill = PatternFill("solid", fgColor="D9E7F5")
        else:
            model_index = (column - 3) // 4
            cell.fill = HEADER_FILLS[model_index]
        cell.font = Font(bold=True)
        cell.border = BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for excel_row, (label, dataset, m1, m2, m3, m4, unified) in enumerate(ROWS, start=4):
        sheet.cell(excel_row, 1, label)
        sheet.cell(excel_row, 2, dataset)

        keys = (m1, m2, m3, m4)
        for model_index, (model, key) in enumerate(zip(("m1", "m2", "m3", "m4"), keys)):
            values, significant = result_values(model, key)
            start_column = 3 + model_index * 4
            for offset, value in enumerate(values):
                cell = sheet.cell(excel_row, start_column + offset, value)
                cell.number_format = "0.0000"
                if offset == 3 and value is not None and 0 < abs(value) < 0.0001:
                    cell.number_format = "0.00E+00"
                if significant:
                    cell.fill = SIGNIFICANT_FILL

        unified_label = ", ".join(model.upper() for model in ("m3", "m4") if model in unified)
        sheet.cell(excel_row, last_column, unified_label or "—")

        is_scale = label == "Log scale ratio"
        for column in range(1, last_column + 1):
            cell = sheet.cell(excel_row, column)
            cell.border = BORDER
            cell.alignment = Alignment(
                horizontal="left" if column == 1 else "center",
                vertical="center",
                wrap_text=True,
            )
            if is_scale:
                cell.fill = SCALE_FILL
        sheet.cell(excel_row, 1).font = Font(bold=True)

    final_row = 3 + len(ROWS)
    table_ref = f"A3:{last_column_letter}{final_row}"
    excel_table = Table(displayName="FinalModelComparison", ref=table_ref)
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
    sheet.column_dimensions[last_column_letter].width = 14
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
