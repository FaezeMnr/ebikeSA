"""Shared modeling columns and export helpers for CPSRMS and NEISS."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cpsrms_gender import assign_gender_label, dummy_female_from_gender
from modeling_dummies import add_modeling_dummies, assign_race_category
from modeling_missing import clean_unknown_codes

ROOT = Path(__file__).resolve().parents[1]

MODELING_DERIVED_COLUMNS = [
    "dummy_female",
    "dummy_race_black",
    "dummy_race_asian",
    "dummy_race_other",
    "dummy_rural",
    "dummy_ebike",
    "dummy_season_spring",
    "dummy_season_summer",
    "dummy_season_winter",
    "dummy_weekend",
    "dummy_wet",
]

MODELING_SOURCE_COLUMNS = [
    "dataset_origin",
    "ir_incidentreportid",
    "ir_incidentdate",
    "incident_year",
    "ir_incidentnarrative",
    "pv_ageyears",
    "age_group",
    "age_group_number",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_25_44",
    "dummy_age_45_59",
    "dummy_age_above59",
    "pv_genderid",  # source only; replaced by gender in modeling exports
    "pp_productdescription",
    "iv_raceid",  # source only; replaced by race_category in modeling exports
    "severity_level",
    "severity_label",
    "equipment_related",
    "human_related",
    "environment_related",
    "vehicle_type_narr",
    "numberofmodes",
    "ruralurban",
    "season",
    "day_of_week",
    "latitude",
    "longitude",
    "road_condition_weather",
]

MODELING_COLUMNS = [
    "dataset_origin",
    "ir_incidentreportid",
    "ir_incidentdate",
    "incident_year",
    "ir_incidentnarrative",
    "pv_ageyears",
    "age_group",
    "age_group_number",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_25_44",
    "dummy_age_45_59",
    "dummy_age_above59",
    "gender",
    "dummy_female",
    "pp_productdescription",
    "race_category",
    "dummy_race_black",
    "dummy_race_asian",
    "dummy_race_other",
    "severity_level",
    "severity_label",
    "equipment_related",
    "human_related",
    "environment_related",
    "vehicle_type_narr",
    "dummy_ebike",
    "numberofmodes",
    "ruralurban",
    "dummy_rural",
    "season",
    "dummy_season_spring",
    "dummy_season_summer",
    "dummy_season_winter",
    "day_of_week",
    "dummy_weekend",
    "latitude",
    "longitude",
    "road_condition_weather",
    "dummy_wet",
]

# Combined-only columns (Biogeme extras + dummies placed beside their source fields).
COMBINED_COLUMNS = [
    "dataset_origin",
    "ir_incidentreportid",
    "ir_incidentdate",
    "incident_year",
    "ir_incidentnarrative",
    "pv_ageyears",
    "age_group",
    "age_group_number",
    "dummy_age_under18",
    "dummy_age_18_24",
    "dummy_age_25_44",
    "dummy_age_45_59",
    "dummy_age_above59",
    "gender",
    "dummy_female",
    "pp_productdescription",
    "race_category",
    "dummy_race_black",
    "dummy_race_asian",
    "dummy_race_other",
    "severity_level",
    "severity_label",
    "n_severity_levels",
    "equipment_related",
    "human_related",
    "environment_related",
    "vehicle_type_narr",
    "dummy_ebike",
    "numberofmodes",
    "ruralurban",
    "dummy_rural",
    "incident_locale",
    "street_highway_dummy",
    "home_dummy",
    "recreation_sport_dummy",
    "season",
    "dummy_season_spring",
    "dummy_season_summer",
    "dummy_season_winter",
    "day_of_week",
    "dummy_weekend",
    "latitude",
    "longitude",
    "road_condition_weather",
    "dummy_wet",
]

DEFAULT_SOURCES = {
    "CPSRMS": ROOT / "Data" / "CPSRMS_from_original_filtered.csv",
    "NEISS": ROOT / "Data" / "NEISS_from_original_filtered.csv",
}

DEFAULT_OUTPUTS = {
    "CPSRMS": ROOT / "Data" / "CPSRMS_modeling.csv",
    "NEISS": ROOT / "Data" / "NEISS_modeling.csv",
}


def export_modeling_dataset(
    source: str,
    *,
    source_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    src = source_path or DEFAULT_SOURCES[source]
    out_path = output_path or DEFAULT_OUTPUTS[source]
    df = pd.read_csv(src)
    missing = [col for col in MODELING_SOURCE_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in {src}: {missing}")
    out = df[MODELING_SOURCE_COLUMNS].copy()
    out = clean_unknown_codes(out)
    out = assign_race_category(out)
    out["dummy_female"] = dummy_female_from_gender(
        out["pv_genderid"], source=source
    )
    out = assign_gender_label(out, source=source)
    out = add_modeling_dummies(out)
    out = out[MODELING_COLUMNS]
    out.to_csv(out_path, index=False)
    return out
