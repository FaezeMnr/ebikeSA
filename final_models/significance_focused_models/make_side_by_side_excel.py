#!/usr/bin/env python3
"""Create an Excel workbook containing the four final tables side by side."""

from __future__ import annotations

import csv
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUTPUT = RESULTS / "Final_4_models_side_by_side.xlsx"

MODELS = [
    ("Model 1 — NEISS independent", "NEISS_expanded_parameters.csv"),
    ("Model 2 — CPSRMS independent", "CPSRMS_expanded_parameters.csv"),
    ("Model 3 — Joint, 2 unified", "Joint_scale_significant_parameters.csv"),
    ("Model 4 — Joint, 7 unified", "Joint_expanded_partially_unified_parameters.csv"),
]

HEADERS = [
    "Id",
    "Name",
    "Value",
    "Robust std err.",
    "Robust t-stat.",
    "Robust p-value",
]

TITLE_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FILL = PatternFill("solid", fgColor="D9E7F5")
SIGNIFICANT_FILL = PatternFill("solid", fgColor="E2F0D9")
SCALE_FILL = PatternFill("solid", fgColor="DDEBFF")
WHITE_FONT = Font(color="FFFFFF", bold=True, size=12)
HEADER_FONT = Font(bold=True)
THIN_GRAY = Side(style="thin", color="A6A6A6")
BORDER = Border(left=THIN_GRAY, right=THIN_GRAY, top=THIN_GRAY, bottom=THIN_GRAY)


def rows(filename: str) -> list[dict[str, str]]:
    with (RESULTS / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def as_number(value: str) -> float | str:
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def main() -> None:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Four models side by side"
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "A4"

    table_width = len(HEADERS)
    gap = 1

    for model_index, (title, filename) in enumerate(MODELS):
        start_col = 1 + model_index * (table_width + gap)
        end_col = start_col + table_width - 1

        sheet.merge_cells(start_row=1, start_column=start_col, end_row=1, end_column=end_col)
        title_cell = sheet.cell(row=1, column=start_col, value=title)
        title_cell.fill = TITLE_FILL
        title_cell.font = WHITE_FONT
        title_cell.alignment = Alignment(horizontal="center", vertical="center")

        sheet.merge_cells(start_row=2, start_column=start_col, end_row=2, end_column=end_col)
        source_cell = sheet.cell(row=2, column=start_col, value=filename)
        source_cell.font = Font(italic=True, color="666666", size=9)
        source_cell.alignment = Alignment(horizontal="center")

        for offset, header in enumerate(HEADERS):
            cell = sheet.cell(row=3, column=start_col + offset, value=header)
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for row_index, result in enumerate(rows(filename), start=4):
            values = [
                row_index - 4,
                result["Name"],
                as_number(result["Value"]),
                as_number(result["Robust std err."]),
                as_number(result["Robust t-stat."]),
                as_number(result["Robust p-value"]),
            ]
            significant = float(result["Robust p-value"]) < 0.05
            is_scale = result["Name"] == "LOG_MORIKAWA_RATIO"

            for offset, value in enumerate(values):
                cell = sheet.cell(row=row_index, column=start_col + offset, value=value)
                cell.border = BORDER
                cell.alignment = Alignment(
                    horizontal="left" if offset == 1 else "right",
                    vertical="center",
                )
                if significant:
                    cell.fill = SIGNIFICANT_FILL
                if is_scale:
                    cell.fill = SCALE_FILL
                if offset >= 2:
                    cell.number_format = "0.0000"
                if offset == 5 and isinstance(value, float) and 0 < abs(value) < 0.0001:
                    cell.number_format = "0.00E+00"

        widths = [5, 39, 13, 16, 15, 17]
        for offset, width in enumerate(widths):
            sheet.column_dimensions[get_column_letter(start_col + offset)].width = width
        if model_index < len(MODELS) - 1:
            sheet.column_dimensions[get_column_letter(end_col + 1)].width = 3

    sheet.row_dimensions[1].height = 24
    sheet.row_dimensions[2].height = 18
    sheet.row_dimensions[3].height = 32
    sheet.auto_filter.ref = "A3:F3"
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 1
    sheet.print_options.horizontalCentered = True
    sheet.sheet_properties.outlinePr.summaryBelow = True
    sheet.oddFooter.center.text = "Green rows: p < 0.05    |    Blue row: scale parameter"

    workbook.save(OUTPUT)

    # Re-open once to ensure the generated workbook is structurally valid.
    checked = load_workbook(OUTPUT, read_only=True)
    checked.close()
    print(OUTPUT)


if __name__ == "__main__":
    main()
