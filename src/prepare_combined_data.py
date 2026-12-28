"""
Stack NEISS and CPSRMS **modeling** datasets for joint Biogeme analysis.

Source files (read-only; not modified):
  Data/CPSRMS_modeling.csv
  Data/NEISS_modeling.csv

Supplementary fields are joined from the filtered build outputs:
  loc (NEISS) -> incident_locale and location dummies
  ir_localename (CPSRMS) -> incident_locale and location dummies

Output:
  Data/combined_modeling.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cpsrms_gender import assign_gender_label, dummy_female_from_gender
from cpsrms_locale import (
    incident_locale_from_cpsrms_localename,
    incident_locale_from_neiss_loc,
    location_dummies_from_localename,
    location_dummies_from_neiss_loc,
)
from modeling_columns import COMBINED_COLUMNS, MODELING_COLUMNS
from modeling_dummies import add_modeling_dummies
from modeling_missing import clean_unknown_codes

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data"

NEISS_MODELING_PATH = DATA_DIR / "NEISS_modeling.csv"
CPSRMS_MODELING_PATH = DATA_DIR / "CPSRMS_modeling.csv"
NEISS_FILTERED_PATH = DATA_DIR / "NEISS_from_original_filtered.csv"
CPSRMS_FILTERED_PATH = DATA_DIR / "CPSRMS_from_original_filtered.csv"
OUTPUT_PATH = DATA_DIR / "combined_modeling.csv"


def _add_shared_biogeme_columns(df: pd.DataFrame, *, source: str) -> pd.DataFrame:
    out = clean_unknown_codes(df.copy())
    out["n_severity_levels"] = 3
    if "gender" in out.columns:
        out["dummy_female"] = dummy_female_from_gender(
            out["gender"], source=source
        )
    elif "pv_genderid" in out.columns:
        out["dummy_female"] = dummy_female_from_gender(
            out["pv_genderid"], source=source
        )
        out = assign_gender_label(out, source=source)
    return out


def _add_neiss_location_fields(df: pd.DataFrame, loc: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out["incident_locale"] = incident_locale_from_neiss_loc(loc)
    dummies = location_dummies_from_neiss_loc(loc)
    for col in dummies.columns:
        out[col] = dummies[col]
    return out


def _finalize_combined(df: pd.DataFrame) -> pd.DataFrame:
    out = clean_unknown_codes(add_modeling_dummies(df))
    return out[COMBINED_COLUMNS]


def load_neiss_modeling(
    modeling_path: Path = NEISS_MODELING_PATH,
    filtered_path: Path = NEISS_FILTERED_PATH,
) -> pd.DataFrame:
    modeling = pd.read_csv(modeling_path)
    missing = [col for col in MODELING_COLUMNS if col not in modeling.columns]
    if missing:
        raise KeyError(f"Missing columns in {modeling_path}: {missing}")

    loc = pd.read_csv(filtered_path, usecols=["ir_incidentreportid", "loc"])
    loc = loc.drop_duplicates("ir_incidentreportid")
    merged = modeling.merge(loc, on="ir_incidentreportid", how="left", validate="one_to_one")

    out = _add_shared_biogeme_columns(merged[MODELING_COLUMNS].copy(), source="NEISS")
    out = _add_neiss_location_fields(out, merged["loc"])
    return _finalize_combined(out)


def _add_cpsrms_location_fields(df: pd.DataFrame, localename: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out["incident_locale"] = incident_locale_from_cpsrms_localename(localename)
    dummies = location_dummies_from_localename(localename)
    for col in dummies.columns:
        out[col] = dummies[col]
    return out


def load_cpsrms_modeling(
    modeling_path: Path = CPSRMS_MODELING_PATH,
    filtered_path: Path = CPSRMS_FILTERED_PATH,
) -> pd.DataFrame:
    modeling = pd.read_csv(modeling_path)
    missing = [col for col in MODELING_COLUMNS if col not in modeling.columns]
    if missing:
        raise KeyError(f"Missing columns in {modeling_path}: {missing}")

    locale = pd.read_csv(
        filtered_path,
        usecols=["ir_incidentreportid", "ir_localename"],
    ).drop_duplicates("ir_incidentreportid")
    merged = modeling.merge(locale, on="ir_incidentreportid", how="left", validate="one_to_one")

    out = _add_shared_biogeme_columns(merged[MODELING_COLUMNS].copy(), source="CPSRMS")
    out = _add_cpsrms_location_fields(out, merged["ir_localename"])
    return _finalize_combined(out)


def build_combined(output_path: Path = OUTPUT_PATH) -> pd.DataFrame:
    neiss = load_neiss_modeling()
    cpsrms = load_cpsrms_modeling()
    combined = pd.concat([neiss, cpsrms], ignore_index=True)
    combined.to_csv(output_path, index=False)
    return combined


def column_inventory(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        if col == "dataset_origin":
            continue
        for src in ("NEISS", "CPSRMS"):
            sub = df.loc[df["dataset_origin"] == src, col]
            nn = int(sub.notna().sum())
            rows.append(
                {
                    "column": col,
                    "source": src,
                    "non_null_n": nn,
                    "present": nn > 0,
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build_combined()
    inv = column_inventory(df)
    inv_path = DATA_DIR / "combined_modeling_column_inventory.csv"
    inv.to_csv(inv_path, index=False)
    print(f"Saved {OUTPUT_PATH}")
    print(df["dataset_origin"].value_counts().to_dict())
    print(f"shape: {df.shape}  (rows x columns)")
    print(f"Column inventory: {inv_path}")
