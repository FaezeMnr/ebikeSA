#!/usr/bin/env python3
"""Create the four-model Excel table with availability-based joint models."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from openpyxl import load_workbook


HERE = Path(__file__).resolve().parent
REVISED_DIR = HERE.parent / "revised_final_models"
sys.path.insert(0, str(REVISED_DIR))
import make_combined_excel as template  # noqa: E402


RESULTS = HERE / "results"
OUTPUT = RESULTS / "Availability_4_models_combined_table.xlsx"


def load_parameters(path: Path) -> dict[str, dict[str, str]]:
    """Load one Biogeme parameter CSV, indexed by parameter name."""
    with path.open(newline="", encoding="utf-8") as stream:
        return {row[""]: row for row in csv.DictReader(stream)}


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    template.MODELS = {
        "m1": load_parameters(
            REVISED_DIR / "results" / "Model_1_NEISS_revised_parameters.csv"
        ),
        "m2": load_parameters(
            REVISED_DIR / "results" / "Model_2_CPSRMS_revised_parameters.csv"
        ),
        "m3": load_parameters(
            RESULTS
            / "Model_3_Joint_literal_availability_ordered_logit_parameters.csv"
        ),
        "m4": load_parameters(
            RESULTS
            / "Model_4_Joint_literal_availability_ordered_logit_parameters.csv"
        ),
    }
    template.OUTPUT = OUTPUT
    template.main()

    # Make the source-selection method explicit in the workbook itself.
    workbook = load_workbook(OUTPUT)
    sheet = workbook["All four models"]
    sheet["A1"] = "Final ordered-logit models — literal RP/SP-style availability"
    sheet["A2"] = (
        "M1: NEISS independent | M2: CPSRMS independent | "
        "M3: Joint, environment unified | M4: Joint, partial unification | "
        "M3–M4 use source-specific availability | Green: p<0.05"
    )
    workbook.save(OUTPUT)

    # Confirm that the finished workbook is readable.
    checked = load_workbook(OUTPUT, read_only=True, data_only=True)
    checked.close()
    print(OUTPUT)


if __name__ == "__main__":
    main()
