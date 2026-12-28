"""
Build a filtered CPSRMS CSV from the original Excel extract.

Inclusion:
  - Incident year >= 2017 (from IR_IncidentDate)
  - Narrative or PP_ProductDescription mentions bike / e-bike / bicycle
  - Severity is not Unspecified, Level of care not known, or No Incident, No Injury
    (Incident, No Injury cases are kept)
  - Excludes is_moped_scooter = 1 (stand-alone scooters / Revel, etc.)
  - Excludes complaint-only narratives with no actual incident event
  - Excludes duplicate reports of the same incident (see DUPLICATE_REPORT_DROPS)
  - Excludes linked parent/child duplicates after merging fields (see parent-child decisions)
  - Excludes specific non-incident reports (see EXCLUDED_INCIDENT_REPORT_NUMBERS)
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from cpsrms_age import assign_age
from cpsrms_gender import assign_gender
from cpsrms_narrative_classifier import classify_narrative, is_complaint_only
from cpsrms_parent_child import enrich_parent_child
from cpsrms_rural_urban import assign_rural_urban
from cpsrms_temporal import assign_season_day
from cpsrms_transportation_modes import count_transportation_modes, extract_transportation_modes
from cpsrms_weather import assign_road_condition_weather

ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATH = ROOT / "Data" / "ebike_2017to231031.XLSX"
OUTPUT_PATH = ROOT / "Data" / "CPSRMS_from_original_filtered.csv"
AUDIT_PATH = ROOT / "Data" / "CPSRMS_narrative_classification_audit.csv"
COMPLAINT_EXCLUDED_PATH = ROOT / "Data" / "CPSRMS_complaint_only_excluded.csv"
DEDUP_EXCLUDED_PATH = ROOT / "Data" / "CPSRMS_duplicate_excluded.csv"
PARENT_CHILD_EXCLUDED_PATH = ROOT / "Data" / "CPSRMS_parent_child_excluded.csv"

# Same person / same event filed twice (date + city + age match). Keep first, drop second.
DUPLICATE_REPORT_DROPS = {
    "X1830024A",  # Danville CA — duplicate of X1830026A
    "H2060079A",  # Silver Spring MD — duplicate of 200708CFE0007
    "X2080541A",  # Malibu CA — duplicate of X2090640A
    "X2120280A",  # Wauconda IL — duplicate of X2130163A
    "X2290751A",  # Fort McCoy FL — duplicate of 2112194141
    "220801CFE0001",  # Melbourne FL — duplicate of X2270980A
    "I2270517A",  # Westfield IN — duplicate of 220804HCC1105
    "X22B1075A",  # Key Biscayne FL — duplicate of 2212183262
    "X22A0683A",  # Manhattan Beach CA — duplicate of X22B0398A
    "X2310970A",  # San Diego CA — duplicate of X2320077A
    "X2360012A",  # San Diego CA — duplicate of X2380607A (e-bike battery fire)
    "X2360295A",  # Kansas City MO — duplicate of X2381454A
}

MIN_YEAR = 2017

EXCLUDED_SEVERITY = {
    "Unspecified",
    "Level of care not known",
    "No Incident, No Injury",
}

EXCLUDED_INCIDENT_REPORT_NUMBERS = {
    "X23A0212A",  # product certification complaint, not an incident
}

from cpsrms_severity import SEVERITY_LEVEL_7_MAP as SEVERITY_LEVEL_MAP, assign_cpsrms_severity

BIKE_PATTERN = re.compile(
    r"(?:"
    r"e[\s-]?bike|electric\s+bike(?:cycle)?|electric\s+bicycle|"
    r"\bbicycle\b|\bbicycles\b|"
    r"\bbike\b|\bbikes\b"
    r")",
    re.IGNORECASE,
)
MOTORCYCLE_PATTERN = re.compile(
    r"\b(?:motorcycle|motorbike|sport\s+bike|motor\s+sport\s+bike)\b",
    re.IGNORECASE,
)
BICYCLE_SIGNAL_PATTERN = re.compile(
    r"\b(?:bicycle|bicycles|e[\s-]?bike|electric\s+bike|electric\s+bicycle|e-bikes)\b",
    re.IGNORECASE,
)

def combined_incident_text(row: pd.Series) -> str:
    parts = [row.get("ir_incidentnarrative"), row.get("pp_productdescription")]
    return " ".join(str(part) for part in parts if pd.notna(part))


def factor_label(row: pd.Series) -> str:
    labels = []
    if row.get("human_related") == 1:
        labels.append("human")
    if row.get("equipment_related") == 1:
        labels.append("equipment")
    if row.get("environment_related") == 1:
        labels.append("environment")
    return "|".join(labels) if labels else "none"


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip().lower() for c in out.columns]
    return out


def is_bike_related(text: object) -> bool:
    if pd.isna(text):
        return False
    s = str(text)
    if not BIKE_PATTERN.search(s):
        return False
    if MOTORCYCLE_PATTERN.search(s) and not BICYCLE_SIGNAL_PATTERN.search(s):
        return False
    return True


def load_original_cpsrms(path: Path = SOURCE_PATH) -> pd.DataFrame:
    return _normalize_columns(pd.read_excel(path, sheet_name="CPSRMS"))


def filter_cpsrms(df: pd.DataFrame, *, with_enrichments: bool = True, source_df: pd.DataFrame | None = None) -> pd.DataFrame:
    out = df.copy()
    out["incident_year"] = pd.to_datetime(out["ir_incidentdate"], errors="coerce").dt.year

    out["bike_match_narrative"] = out["ir_incidentnarrative"].map(is_bike_related)
    out["bike_match_product"] = out["pp_productdescription"].map(is_bike_related)
    out["bike_related"] = out["bike_match_narrative"] | out["bike_match_product"]

    keep = (
        (out["incident_year"] >= MIN_YEAR)
        & out["bike_related"]
        & ~out["pv_severitytypename"].isin(EXCLUDED_SEVERITY)
    )
    filtered = out.loc[keep].copy()

    filtered = assign_cpsrms_severity(filtered)
    filtered["bike_match_source"] = filtered.apply(
        lambda row: "both"
        if row["bike_match_narrative"] and row["bike_match_product"]
        else "narrative"
        if row["bike_match_narrative"]
        else "product",
        axis=1,
    )

    classified = filtered.apply(
        lambda row: classify_narrative(
            combined_incident_text(row),
            narrative=str(row.get("ir_incidentnarrative") or ""),
            product=str(row.get("pp_productdescription") or ""),
            product_codes=f"{row.get('pp_productcode', '')} {row.get('ip_allproductcodes', '')}".strip(),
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
    filtered["transportationmodes"] = filtered["ir_incidentnarrative"].map(extract_transportation_modes)
    filtered["numberofmodes"] = filtered["transportationmodes"].map(len).astype(int)
    filtered["complaint_only"] = filtered["ir_incidentnarrative"].map(is_complaint_only).astype(int)
    filtered.insert(0, "dataset_origin", "CPSRMS")
    filtered = filtered.loc[filtered["is_moped_scooter"] == 0].copy()
    filtered = filtered.loc[
        ~filtered["ir_incidentreportnumber"].isin(EXCLUDED_INCIDENT_REPORT_NUMBERS)
    ].copy()

    complaints = filtered.loc[filtered["complaint_only"] == 1].copy()
    if len(complaints):
        complaints.to_csv(COMPLAINT_EXCLUDED_PATH, index=False)

    filtered = filtered.loc[filtered["complaint_only"] == 0].copy()

    dupes = filtered.loc[
        filtered["ir_incidentreportnumber"].isin(DUPLICATE_REPORT_DROPS)
    ].copy()
    if len(dupes):
        dupes.to_csv(DEDUP_EXCLUDED_PATH, index=False)
    filtered = filtered.loc[
        ~filtered["ir_incidentreportnumber"].isin(DUPLICATE_REPORT_DROPS)
    ].copy()

    if with_enrichments:
        parent_source = source_df if source_df is not None else df
        filtered = enrich_parent_child(filtered, parent_source)
        filtered = assign_rural_urban(filtered)
        filtered = assign_season_day(filtered)
        filtered = assign_road_condition_weather(filtered)
        filtered = assign_age(filtered)
        filtered = assign_gender(filtered)

    return filtered


def write_classification_audit(df: pd.DataFrame, path: Path = AUDIT_PATH) -> None:
    audit = df[
        [
            "ir_incidentreportid",
            "ir_incidentreportnumber",
            "incident_year",
            "severity_label",
            "human_related",
            "equipment_related",
            "environment_related",
            "vehicle_type_narr",
            "is_moped_scooter",
            "factor_category",
            "classification_notes",
            "ir_incidentnarrative",
            "pp_productdescription",
        ]
    ].copy()
    audit.to_csv(path, index=False)


def main() -> None:
    from review_narrative_classifications import review_all

    original = load_original_cpsrms()
    filtered = filter_cpsrms(original, source_df=original)
    filtered.to_csv(OUTPUT_PATH, index=False)
    write_classification_audit(filtered)

    reviewed = review_all(filtered)
    review_path = ROOT / "Data" / "CPSRMS_narrative_review.csv"
    reviewed.to_csv(review_path, index=False)

    print(f"Original CPSRMS rows: {len(original)}")
    print(f"Filtered rows (bike/e-bike, no scooters): {len(filtered)}")
    print(f"Saved: {OUTPUT_PATH}")
    print(f"Audit: {AUDIT_PATH}")
    if COMPLAINT_EXCLUDED_PATH.exists():
        print(f"Complaint-only excluded: {COMPLAINT_EXCLUDED_PATH} ({len(pd.read_csv(COMPLAINT_EXCLUDED_PATH))} rows)")
    if DEDUP_EXCLUDED_PATH.exists():
        print(f"Duplicate reports excluded: {DEDUP_EXCLUDED_PATH} ({len(pd.read_csv(DEDUP_EXCLUDED_PATH))} rows)")
    if PARENT_CHILD_EXCLUDED_PATH.exists():
        print(
            f"Parent/child duplicates excluded: {PARENT_CHILD_EXCLUDED_PATH} "
            f"({len(pd.read_csv(PARENT_CHILD_EXCLUDED_PATH))} rows)"
        )
    print(f"Review: {review_path}")
    needs = reviewed[reviewed["review_status"] == "needs_review"]
    print(
        f"Narratives confirmed: {(reviewed['review_status'] == 'confirmed').sum()} / {len(reviewed)}"
    )
    if len(needs):
        print(f"Needs manual review: {len(needs)}")
    print("\nSeverity distribution:")
    print(filtered["pv_severitytypename"].value_counts().to_string())
    print("\nIncident year distribution:")
    print(filtered["incident_year"].value_counts().sort_index().to_string())
    print("\nBike match source:")
    print(filtered["bike_match_source"].value_counts().to_string())
    print("\nFactor flags:")
    print(f"  human_related=1:        {(filtered['human_related'] == 1).sum()}")
    print(f"  equipment_related=1:  {(filtered['equipment_related'] == 1).sum()}")
    print(f"  environment_related=1:  {(filtered['environment_related'] == 1).sum()}")
    none_flag = (
        (filtered["human_related"] == 0)
        & (filtered["equipment_related"] == 0)
        & (filtered["environment_related"] == 0)
    )
    print(f"  none flagged:           {none_flag.sum()}")
    print("\nFactor category mix:")
    print(filtered["factor_category"].value_counts().head(12).to_string())
    print("\nVehicle type (narrative + product):")
    print(filtered["vehicle_type_narr"].value_counts().to_string())
    print("\nTransportation modes involved:")
    print(filtered["numberofmodes"].value_counts().sort_index().to_string())
    if "dummy_urban" in filtered.columns:
        matched = int(filtered["rural_urban_matched"].fillna(0).sum())
        print("\nRural / urban (Census geography):")
        print(f"  matched: {matched} / {len(filtered)}")
        print(filtered["ruralurban"].value_counts(dropna=False).to_string())
    if "season" in filtered.columns:
        print("\nSeason (from ir_incidentdate):")
        print(filtered["season"].value_counts().to_string())
    if "day_of_week" in filtered.columns:
        print("\nDay of week:")
        print(filtered["day_of_week"].value_counts().to_string())
    if "road_condition_weather" in filtered.columns:
        matched = int(filtered["weather_matched"].fillna(0).sum())
        print("\nRoad condition (Open-Meteo weather proxy):")
        print(f"  matched: {matched} / {len(filtered)}")
        print(filtered["road_condition_weather"].value_counts(dropna=False).to_string())
    if "age_group" in filtered.columns:
        known = int(filtered["age"].notna().sum())
        print(f"\nAge groups (known age: {known} / {len(filtered)}):")
        print(filtered["age_group"].value_counts(dropna=False).to_string())
        print("\nAge source:")
        print(filtered["age_source"].value_counts(dropna=False).to_string())
    if "pv_genderid" in filtered.columns:
        known_gender = int(filtered["pv_genderid"].notna().sum())
        print(f"\nGender known: {known_gender} / {len(filtered)}")
        print(filtered["pv_genderid"].value_counts(dropna=False).sort_index().to_string())
    if "location_from_parent" in filtered.columns:
        filled = int(filtered["location_from_parent"].fillna(0).sum())
        print(f"\nLocation filled from parent report: {filled}")
    if "product_from_parent" in filtered.columns:
        filled = int(filtered["product_from_parent"].fillna(0).sum())
        print(f"Product fields filled from parent report: {filled}")
    if "age_from_parent" in filtered.columns:
        filled = int(filtered["age_from_parent"].fillna(0).sum())
        print(f"Age filled from parent report: {filled}")
    if "fields_from_sibling" in filtered.columns:
        filled = int(filtered["fields_from_sibling"].fillna(0).sum())
        print(f"Fields filled from sibling before parent/child drop: {filled}")
        if filled:
            print(
                filtered.loc[filtered["fields_from_sibling"] == 1, "ir_incidentreportnumber"]
                .tolist()
            )


if __name__ == "__main__":
    main()
