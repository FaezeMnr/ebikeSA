"""
Build a filtered NEISS CSV from the original Excel extract with CPSRMS-aligned columns.

Inclusion:
  - Incident year >= 2017 (from dt_trmt)
  - Bike / e-bike mentioned in narrative
  - Excludes stand-alone scooter / moped cases (is_moped_scooter = 1)
  - Excludes unknown NEISS disposition code 9
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from build_cpsrms_from_original import MIN_YEAR, factor_label, is_bike_related
from cpsrms_age import assign_age
from cpsrms_gender import assign_gender
from cpsrms_narrative_classifier import classify_narrative, is_complaint_only
from cpsrms_temporal import assign_season_day
from cpsrms_transportation_modes import extract_transportation_modes
from neiss_hospital_geo import assign_hospital_proxy_location
from neiss_products import product_description_from_row
from neiss_severity import DISP_TO_SEVERITY, assign_neiss_severity
from neiss_weather import assign_neiss_weather

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "Data" / "ebike_2017to231031.XLSX"
OUTPUT_PATH = ROOT / "Data" / "NEISS_from_original_filtered.csv"


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip().lower() for c in out.columns]
    return out


def load_original_neiss(path: Path = SOURCE_PATH) -> pd.DataFrame:
    return _normalize_columns(pd.read_excel(path, sheet_name="NEISS"))


def filter_neiss(df: pd.DataFrame, *, with_enrichments: bool = True) -> pd.DataFrame:
    out = df.copy()
    out["incident_year"] = pd.to_datetime(out["dt_trmt"], errors="coerce").dt.year
    out["bike_related"] = out["narr"].map(is_bike_related)

    keep = (out["incident_year"] >= MIN_YEAR) & out["bike_related"]
    filtered = out.loc[keep].copy()

    classified = filtered.apply(
        lambda row: classify_narrative(
            str(row.get("narr") or ""),
            narrative=str(row.get("narr") or ""),
            product=product_description_from_row(row),
        ),
        axis=1,
    ).apply(pd.Series)
    filtered["equipment_related"] = classified["equipment_related"].astype(int)
    filtered["human_related"] = classified["human_related"].astype(int)
    filtered["environment_related"] = classified["environment_related"].astype(int)
    filtered["vehicle_type_narr"] = classified["vehicle_type_narr"]
    filtered["is_moped_scooter"] = classified["is_moped_scooter"].astype(int)
    filtered["classification_notes"] = classified["classification_notes"]
    filtered["factor_category"] = filtered.apply(factor_label, axis=1)
    filtered["transportationmodes"] = filtered["narr"].map(extract_transportation_modes)
    filtered["numberofmodes"] = filtered["transportationmodes"].map(len).astype(int)
    filtered["complaint_only"] = filtered["narr"].map(is_complaint_only).astype(int)
    filtered = filtered.loc[filtered["is_moped_scooter"] == 0].copy()
    filtered = filtered.loc[filtered["disp"].isin(DISP_TO_SEVERITY)].copy()

    filtered = assign_neiss_severity(filtered)
    filtered.insert(0, "dataset_origin", "NEISS")

    # Harmonize to CPSRMS-style column names used in modeling export.
    filtered["ir_incidentreportnumber"] = filtered["nek"].astype(str)
    filtered["ir_incidentreportid"] = filtered["nek"]
    filtered["ir_incidentdate"] = filtered["dt_trmt"]
    filtered["ir_incidentnarrative"] = filtered["narr"]
    filtered["pv_ageyears"] = filtered["age"]
    filtered["pv_genderid"] = filtered["sex"]
    filtered["pp_productdescription"] = filtered.apply(product_description_from_row, axis=1)
    filtered["iv_raceid"] = filtered["race"]

    if with_enrichments:
        filtered = assign_hospital_proxy_location(filtered)
        filtered = assign_season_day(filtered, date_col="ir_incidentdate")
        filtered = assign_neiss_weather(filtered)
        filtered = assign_age(filtered)
        filtered = assign_gender(
            filtered,
            gender_col="pv_genderid",
            source="NEISS",
        )

    return filtered


def main() -> None:
    original = load_original_neiss()
    filtered = filter_neiss(original)
    filtered.to_csv(OUTPUT_PATH, index=False)

    print(f"Original NEISS rows: {len(original)}")
    print(f"Filtered rows (bike/e-bike, no scooters): {len(filtered)}")
    print(f"Saved: {OUTPUT_PATH}")
    print("\nSeverity distribution:")
    print(filtered["severity_label"].value_counts().to_string())
    if "ruralurban" in filtered.columns:
        matched = int(filtered["hospital_location_matched"].fillna(0).sum())
        print(f"\nHospital city proxy matched: {matched} / {len(filtered)}")
        print(filtered["ruralurban"].value_counts(dropna=False).to_string())
    if "weather_matched" in filtered.columns:
        print(f"\nWeather matched: {int(filtered['weather_matched'].fillna(0).sum())} / {len(filtered)}")
        print(filtered["road_condition_weather"].value_counts(dropna=False).to_string())
    if "age_group" in filtered.columns:
        print(f"\nAge known: {int(filtered['age'].notna().sum())} / {len(filtered)}")
        print(filtered["age_group"].value_counts(dropna=False).to_string())
    if "pv_genderid" in filtered.columns:
        known_gender = int(filtered["pv_genderid"].notna().sum())
        print(f"\nGender known: {known_gender} / {len(filtered)}")
        print(filtered["pv_genderid"].value_counts(dropna=False).sort_index().to_string())


if __name__ == "__main__":
    main()
