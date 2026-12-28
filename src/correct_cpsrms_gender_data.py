#!/usr/bin/env python3
"""Rebuild modeling gender fields with source-specific numeric coding.

Only gender-related fields are changed in the existing filtered CPSRMS file and
the e-bike-only combined file.  All other e-bike-only rows and values are
preserved.  The caller is responsible for backing up existing outputs first.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cpsrms_gender import assign_gender
from modeling_columns import export_modeling_dataset
from prepare_combined_data import build_combined


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data"
ORIGINAL_EXCEL = DATA_DIR / "ebike_2017to231031.XLSX"
CPSRMS_FILTERED = DATA_DIR / "CPSRMS_from_original_filtered.csv"
CPSRMS_MODELING = DATA_DIR / "CPSRMS_modeling.csv"
COMBINED = DATA_DIR / "combined_modeling.csv"
EBIKE_ONLY = DATA_DIR / "combined_modeling_ebike_only.csv"


def normalized_id(values: pd.Series) -> pd.Series:
    """Normalize numeric report identifiers for reliable source joins."""
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.astype("Int64").astype("string")


def restore_original_cpsrms_codes() -> pd.DataFrame:
    """Restore raw CPSRMS codes, then impute only genuinely missing values."""
    original = pd.read_excel(
        ORIGINAL_EXCEL,
        sheet_name="CPSRMS",
        usecols=["IR_IncidentReportID", "PV_GenderId"],
    )
    original.columns = [column.strip().lower() for column in original.columns]
    original["_id"] = normalized_id(original["ir_incidentreportid"])
    original = original.drop_duplicates("_id")

    filtered = pd.read_csv(CPSRMS_FILTERED, low_memory=False)
    filtered["_id"] = normalized_id(filtered["ir_incidentreportid"])
    raw_codes = original.set_index("_id")["pv_genderid"]
    restored = filtered["_id"].map(raw_codes)
    if restored.isna().all():
        raise RuntimeError("No CPSRMS report IDs matched the original workbook")

    # Codes other than 1/2 are unknown. assign_gender preserves valid source
    # values and uses unambiguous narrative cues only for unknown records.
    filtered["pv_genderid"] = restored
    filtered = assign_gender(filtered, source="CPSRMS")
    filtered = filtered.drop(columns="_id")
    filtered.to_csv(CPSRMS_FILTERED, index=False)
    return filtered


def update_ebike_only_gender(combined: pd.DataFrame) -> pd.DataFrame:
    """Update only gender fields while preserving the selected e-bike rows."""
    ebike = pd.read_csv(EBIKE_ONLY, low_memory=False)
    ebike["_id"] = normalized_id(ebike["ir_incidentreportid"])

    lookup = combined.copy()
    lookup["_id"] = normalized_id(lookup["ir_incidentreportid"])
    lookup["_key"] = lookup["dataset_origin"].astype(str) + "|" + lookup["_id"]
    lookup = lookup.set_index("_key")[["gender", "dummy_female"]]

    keys = ebike["dataset_origin"].astype(str) + "|" + ebike["_id"]
    missing_keys = ~keys.isin(lookup.index)
    corrected = lookup.reindex(keys.to_numpy())
    if lookup.index.has_duplicates or missing_keys.any():
        raise RuntimeError("Could not match every e-bike-only row to rebuilt data")

    ebike["gender"] = corrected["gender"].to_numpy()
    ebike["dummy_female"] = corrected["dummy_female"].to_numpy()
    ebike = ebike.drop(columns="_id")
    ebike.to_csv(EBIKE_ONLY, index=False)
    return ebike


def validate(ebike: pd.DataFrame) -> None:
    cps = ebike.loc[ebike["dataset_origin"] == "CPSRMS"]
    cross = pd.crosstab(cps["gender"], cps["dummy_female"], dropna=False)
    expected = {"Male": 375, "Female": 78}
    actual = cps["gender"].value_counts().to_dict()
    if actual != expected:
        raise AssertionError(f"Unexpected corrected CPSRMS gender counts: {actual}")
    if not ((cps.loc[cps["gender"] == "Female", "dummy_female"] == 1).all()):
        raise AssertionError("Female labels do not consistently map to dummy_female=1")
    if not ((cps.loc[cps["gender"] == "Male", "dummy_female"] == 0).all()):
        raise AssertionError("Male labels do not consistently map to dummy_female=0")
    print("Corrected CPSRMS gender counts:", actual)
    print(cross.to_string())


def main() -> None:
    restore_original_cpsrms_codes()
    export_modeling_dataset("CPSRMS", output_path=CPSRMS_MODELING)
    combined = build_combined(output_path=COMBINED)
    ebike = update_ebike_only_gender(combined)
    validate(ebike)
    print(f"Updated: {CPSRMS_FILTERED}")
    print(f"Updated: {CPSRMS_MODELING}")
    print(f"Updated: {COMBINED}")
    print(f"Updated: {EBIKE_ONLY}")


if __name__ == "__main__":
    main()
