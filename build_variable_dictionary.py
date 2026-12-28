#!/usr/bin/env python3
"""
Build a data dictionary for Data/combined_modeling.csv.

Output:
  Results/combined_modeling_variable_dictionary.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from modeling_columns import COMBINED_COLUMNS
from prepare_combined_data import build_combined, column_inventory

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "Results"
OUTPUT_CSV = RESULTS / "combined_modeling_variable_dictionary.csv"

# Keys: variable, description, type, neiss, cpsrms, source_field, creation_rule, reference_or_values
VARIABLE_DEFINITIONS: list[dict[str, str]] = [
    {
        "variable": "dataset_origin",
        "description": "Data source label",
        "type": "categorical",
        "neiss": "NEISS",
        "cpsrms": "CPSRMS",
        "source_field": "n/a",
        "creation_rule": "Set to 'NEISS' or 'CPSRMS' when each filtered dataset is built (build_neiss_from_original.py, build_cpsrms_from_original.py).",
        "reference_or_values": "NEISS | CPSRMS",
    },
    {
        "variable": "ir_incidentreportid",
        "description": "Unique incident identifier (harmonized key)",
        "type": "identifier",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "NEISS: nek; CPSRMS: ir_incidentreportid",
        "creation_rule": "NEISS maps hospital case number nek to this column. CPSRMS uses the CPSC report ID from the original Excel extract.",
        "reference_or_values": "Integer ID",
    },
    {
        "variable": "ir_incidentdate",
        "description": "Incident / treatment date",
        "type": "date",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "NEISS: dt_trmt; CPSRMS: ir_incidentdate",
        "creation_rule": "Shows the date of the incident. NEISS uses the hospital treatment date (dt_trmt); CPSRMS uses the date on the CPSC incident report (ir_incidentdate).",
        "reference_or_values": "YYYY-MM-DD",
    },
    {
        "variable": "incident_year",
        "description": "Calendar year of incident",
        "type": "integer",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Derived from ir_incidentdate",
        "creation_rule": "Shows the calendar year of the incident, taken from ir_incidentdate. Only cases from 2017 onward are included.",
        "reference_or_values": "2017-2023",
    },
    {
        "variable": "ir_incidentnarrative",
        "description": "Free-text incident narrative",
        "type": "text",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "NEISS: narr; CPSRMS: ir_incidentnarrative",
        "creation_rule": "Copied from source narrative field. Used by narrative classifiers (factors, vehicle type, transport modes, age/gender imputation).",
        "reference_or_values": "Text",
    },
    {
        "variable": "pv_ageyears",
        "description": "Rider age in years",
        "type": "continuous",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "NEISS: age; CPSRMS: pv_ageyears",
        "creation_rule": "cpsrms_age.assign_age(): use structured age when valid; otherwise infer from iv_allvictims and narrative regex (cpsrms_age.py). Unknown codes (-1) set to blank.",
        "reference_or_values": "1-120; blank if unknown",
    },
    {
        "variable": "age_group",
        "description": "Age category label",
        "type": "categorical",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Derived from pv_ageyears",
        "creation_rule": "Bins: Under 18 | 18-24 | 25-44 | 45-59 | Above 59 (cpsrms_age.py).",
        "reference_or_values": "5 group labels",
    },
    {
        "variable": "age_group_number",
        "description": "Numeric age group code",
        "type": "ordinal",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Derived from age_group",
        "creation_rule": "1=Under 18, 2=18-24, 3=25-44, 4=45-59, 5=Above 59. Blank when age unknown.",
        "reference_or_values": "1-5",
    },
    {
        "variable": "dummy_age_under18",
        "description": "Age under 18",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "age_group_number",
        "creation_rule": "1 if age_group_number=1; 0 otherwise; blank if age unknown. Created in cpsrms_age.assign_age().",
        "reference_or_values": "Reference category: 25-44 (dummy_age_25_44)",
    },
    {
        "variable": "dummy_age_18_24",
        "description": "Age 18-24",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "age_group_number",
        "creation_rule": "1 if age_group_number=2; 0 otherwise; blank if age unknown.",
        "reference_or_values": "Reference: 25-44",
    },
    {
        "variable": "dummy_age_25_44",
        "description": "Age 25-44 (reference)",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "age_group_number",
        "creation_rule": "1 if age_group_number=3; 0 otherwise; blank if age unknown. Omitted reference in severity models.",
        "reference_or_values": "Reference category for age",
    },
    {
        "variable": "dummy_age_45_59",
        "description": "Age 45-59",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "age_group_number",
        "creation_rule": "1 if age_group_number=4; 0 otherwise; blank if age unknown.",
        "reference_or_values": "Reference: 25-44",
    },
    {
        "variable": "dummy_age_above59",
        "description": "Age 60+",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "age_group_number",
        "creation_rule": "1 if age_group_number=5; 0 otherwise; blank if age unknown.",
        "reference_or_values": "Reference: 25-44",
    },
    {
        "variable": "gender",
        "description": "Rider gender (harmonized label)",
        "type": "categorical",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "NEISS: sex; CPSRMS: pv_genderid (mapped at export)",
        "creation_rule": "Source-specific mapping: CPSRMS pv_genderid 1=Female and 2=Male; NEISS sex 1=Male and 2=Female. Blank if unknown. Numeric pv_genderid is dropped from combined_modeling.csv. Source files may also impute from narrative (assign_gender in build scripts).",
        "reference_or_values": "Male | Female; reference in models: Male (dummy_female=0)",
    },
    {
        "variable": "dummy_female",
        "description": "Female rider",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "gender",
        "creation_rule": "dummy_female_from_gender(): 1 if female, 0 if male, blank if unknown (modeling_columns.export_modeling_dataset, prepare_combined_data).",
        "reference_or_values": "Reference: male (0)",
    },
    {
        "variable": "pp_productdescription",
        "description": "Product description",
        "type": "text",
        "neiss": "Partial",
        "cpsrms": "Yes",
        "source_field": "CPSRMS: pp_productdescription; NEISS: prod1-prod3",
        "creation_rule": "CPSRMS from original product field. NEISS built via neiss_products.product_description_from_row from product codes.",
        "reference_or_values": "Text",
    },
    {
        "variable": "race_category",
        "description": "Harmonized race/ethnicity (combined dataset)",
        "type": "categorical",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "NEISS: race; CPSRMS: iv_raceid (mapped at export)",
        "creation_rule": "modeling_dummies.assign_race_category(): maps source-specific numeric codes to White, Black, Asian, or Other. Blank when unknown. Raw iv_raceid is not kept in combined_modeling.csv because codes differ by source.",
        "reference_or_values": "White | Black | Asian | Other; reference in models: White",
    },
    {
        "variable": "dummy_race_black",
        "description": "Black (vs White)",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "race_category",
        "creation_rule": "modeling_dummies.add_race_dummies(): 1 if race_category=Black. Blank when race unknown.",
        "reference_or_values": "Reference: White",
    },
    {
        "variable": "dummy_race_asian",
        "description": "Asian (vs White)",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "race_category",
        "creation_rule": "modeling_dummies.add_race_dummies(): 1 if race_category=Asian.",
        "reference_or_values": "Reference: White",
    },
    {
        "variable": "dummy_race_other",
        "description": "Other race (vs White)",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "race_category",
        "creation_rule": "Harmonized race mapping in modeling_dummies.py; remaining non-White coded categories.",
        "reference_or_values": "Reference: White",
    },
    {
        "variable": "severity_level",
        "description": "Ordered injury severity outcome (3 levels)",
        "type": "ordinal outcome",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "NEISS: disp; CPSRMS: pv_severitytypename",
        "creation_rule": (
            "Harmonized 3-level ordered outcome (same codes 1-3 in joint models; labels differ by source). "
            "NEISS (neiss_severity.py, field disp): "
            "1=Mild combines disp 1 (treated and released) + 2 (treated and transferred); "
            "2=Moderate = disp 4 (hospitalized); "
            "3=Severe combines disp 5 (held for observation) + 6 (left without being seen) + 8 (fatality). "
            "CPSRMS (cpsrms_severity.py, field pv_severitytypename) Scheme A: "
            "1=Minor combines police levels 1-2 (Incident No Injury; No First Aid or Medical Attention Received); "
            "2=Outpatient/ED combines levels 3-5 (First Aid by non-medical; Seen by medical professional; ED treatment); "
            "3=Serious combines levels 6-7 (Hospital admission; Death). "
            "See Results/severity_code_harmonization.csv."
        ),
        "reference_or_values": "1, 2, 3 (harmonized ordinal scale)",
    },
    {
        "variable": "severity_label",
        "description": "Text label for severity_level",
        "type": "text",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Same as severity_level",
        "creation_rule": (
            "Paired text for severity_level. "
            "NEISS: 1=Mild, 2=Moderate, 3=Severe. "
            "CPSRMS: 1=Minor (no injury or no medical care), "
            "2=Outpatient/ED (not hospitalized), "
            "3=Serious (hospitalization or death)."
        ),
        "reference_or_values": "NEISS: Mild | Moderate | Severe. CPSRMS: Minor | Outpatient/ED | Serious",
    },
    {
        "variable": "n_severity_levels",
        "description": "Number of ordered severity categories used in models",
        "type": "constant",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "n/a",
        "creation_rule": "Set to 3 for all rows in prepare_combined_data._add_shared_biogeme_columns (harmonized 3-level outcome).",
        "reference_or_values": "3",
    },
    {
        "variable": "equipment_related",
        "description": "Equipment / product contributing factor",
        "type": "binary flag",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Narrative + product text",
        "creation_rule": "cpsrms_narrative_classifier.classify_narrative(): regex for component failures, fires, battery issues, etc. Separate 0/1 flag; overlaps with human/environment allowed.",
        "reference_or_values": "0=not flagged, 1=flagged",
    },
    {
        "variable": "human_related",
        "description": "Human / behavior contributing factor",
        "type": "binary flag",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Narrative text",
        "creation_rule": "classify_narrative(): rider error, loss of control, collision with vehicle/pedestrian, etc. Not mutually exclusive with equipment/environment.",
        "reference_or_values": "0 | 1",
    },
    {
        "variable": "environment_related",
        "description": "Environment / surface / weather contributing factor",
        "type": "binary flag",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Narrative text",
        "creation_rule": "classify_narrative(): terrain, potholes, wet/slippery surface mentioned in narrative, etc.",
        "reference_or_values": "0 | 1",
    },
    {
        "variable": "vehicle_type_narr",
        "description": "Vehicle type from narrative classifier",
        "type": "categorical",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Narrative + product codes",
        "creation_rule": "classify_narrative(): 'ebike' vs 'bike' using e-bike keywords and CPSRMS product code 3215 where available.",
        "reference_or_values": "bike | ebike",
    },
    {
        "variable": "dummy_ebike",
        "description": "Electric bicycle",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "vehicle_type_narr",
        "creation_rule": "modeling_dummies.add_modeling_dummies(): 1 if vehicle_type_narr='ebike', 0 if 'bike'; blank otherwise. Reference: conventional bike.",
        "reference_or_values": "Reference: bike (0)",
    },
    {
        "variable": "numberofmodes",
        "description": "Count of transportation modes mentioned",
        "type": "count",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Narrative text",
        "creation_rule": "len(extract_transportation_modes(narrative)) in cpsrms_transportation_modes.py (bike, car, pedestrian, etc.).",
        "reference_or_values": "Integer >= 0",
    },
    {
        "variable": "ruralurban",
        "description": "Rural or urban classification",
        "type": "categorical",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Geocoded incident/hospital location",
        "creation_rule": "CPSRMS: cpsrms_rural_urban.assign_rural_urban from incident address (Census / FCC logic). NEISS: neiss_hospital_geo.assign_hospital_proxy_location from hospital city/state (and farm locale override).",
        "reference_or_values": "Urban | Rural; blank if not geocoded",
    },
    {
        "variable": "dummy_rural",
        "description": "Rural area",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "ruralurban",
        "creation_rule": "modeling_dummies.add_rural_dummy(): 1 if Rural, 0 if Urban; blank if unknown.",
        "reference_or_values": "Reference: Urban (0)",
    },
    {
        "variable": "incident_locale",
        "description": "Harmonized incident location label (text)",
        "type": "categorical",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "NEISS: loc; CPSRMS: ir_localename",
        "creation_rule": (
            "NEISS: text label mapped from numeric loc in cpsrms_locale.incident_locale_from_neiss_loc "
            "(e.g. 4=Street or Highway, 1=Home, 8=Place of Recreation or Sports); blank if loc=0 or 7. "
            "CPSRMS: ir_localename text from filtered build; blank if Unspecified. "
            "See Results/locale_code_harmonization.csv."
        ),
        "reference_or_values": "Text label; source-specific wording allowed",
    },
    {
        "variable": "street_highway_dummy",
        "description": "Incident at street or highway",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "incident_locale",
        "creation_rule": (
            "NEISS: 1 if loc=4; blank if loc=0 or missing. "
            "CPSRMS: 1 if incident_locale=Street or Highway; 0 for other coded locales; "
            "blank if Unspecified or missing."
        ),
        "reference_or_values": "0 | 1",
    },
    {
        "variable": "home_dummy",
        "description": "Incident at home",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "incident_locale",
        "creation_rule": (
            "NEISS: 1 if loc=1 (Home) or loc=2 (Mobile/Manufactured Home); blank if loc=0 or missing. "
            "CPSRMS: 1 if incident_locale is Home/Apartment/Condominium or Mobile/Manufactured Home; "
            "0 for other coded locales; blank if Unspecified or missing."
        ),
        "reference_or_values": "0 | 1",
    },
    {
        "variable": "recreation_sport_dummy",
        "description": "Incident at recreation or sport location",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "incident_locale",
        "creation_rule": (
            "NEISS: 1 if loc=8; blank if loc=0 or missing. "
            "CPSRMS: 1 if incident_locale=Place of Recreation or Sports; "
            "0 for other coded locales; blank if Unspecified or missing."
        ),
        "reference_or_values": "0 | 1",
    },
    {
        "variable": "season",
        "description": "Meteorological season",
        "type": "categorical",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "ir_incidentdate",
        "creation_rule": "cpsrms_temporal.assign_season_day: month maps to Spring/Summer/Autumn/Winter.",
        "reference_or_values": "Spring | Summer | Autumn | Winter",
    },
    {
        "variable": "dummy_season_spring",
        "description": "Spring season",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "season",
        "creation_rule": "modeling_dummies: 1 if season='Spring'; reference Autumn.",
        "reference_or_values": "Reference: Autumn",
    },
    {
        "variable": "dummy_season_summer",
        "description": "Summer season",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "season",
        "creation_rule": "modeling_dummies: 1 if season='Summer'; reference Autumn.",
        "reference_or_values": "Reference: Autumn",
    },
    {
        "variable": "dummy_season_winter",
        "description": "Winter season",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "season",
        "creation_rule": "modeling_dummies: 1 if season='Winter'; reference Autumn.",
        "reference_or_values": "Reference: Autumn",
    },
    {
        "variable": "day_of_week",
        "description": "Weekday vs weekend",
        "type": "categorical",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "ir_incidentdate",
        "creation_rule": "assign_season_day: Saturday/Sunday = Weekend; Mon-Fri = Weekday.",
        "reference_or_values": "Weekday | Weekend",
    },
    {
        "variable": "dummy_weekend",
        "description": "Weekend day",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "day_of_week",
        "creation_rule": "modeling_dummies: 1 if Weekend; reference Weekday.",
        "reference_or_values": "Reference: Weekday (0)",
    },
    {
        "variable": "latitude",
        "description": "Incident latitude (geocoded)",
        "type": "continuous",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Address / hospital location",
        "creation_rule": "CPSRMS: geocode from incident address (cpsrms_rural_urban / weather pipeline). NEISS: hospital city/state proxy (neiss_hospital_geo). Stored when weather or rural/urban matching succeeds.",
        "reference_or_values": "Decimal degrees; blank if not matched",
    },
    {
        "variable": "longitude",
        "description": "Incident longitude (geocoded)",
        "type": "continuous",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Address / hospital location",
        "creation_rule": "Same geocoding pipeline as latitude.",
        "reference_or_values": "Decimal degrees; blank if not matched",
    },
    {
        "variable": "road_condition_weather",
        "description": "Inferred road surface condition from weather",
        "type": "categorical",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "Open-Meteo archive API",
        "creation_rule": "cpsrms_weather / neiss_weather: daily rain, snow, temperature, and hourly rain/sunshine at geocoded lat/lon on incident date classifies as Dry | Wet | Snow | Ice | Not applicable (indoor). Date-only proxy, not pavement observation.",
        "reference_or_values": "Dry | Wet | Snow | Ice | Not applicable",
    },
    {
        "variable": "dummy_wet",
        "description": "Wet road (weather-inferred)",
        "type": "binary dummy",
        "neiss": "Yes",
        "cpsrms": "Yes",
        "source_field": "road_condition_weather",
        "creation_rule": "modeling_dummies: 1 if Wet, 0 if Dry; blank for Snow, Ice, indoor, or missing weather. Reference: Dry.",
        "reference_or_values": "Reference: Dry (0)",
    },
]


def build_dictionary(df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = build_combined()

    inv = column_inventory(df)
    inv_wide = inv.pivot(index="column", columns="source", values="non_null_n").reset_index()
    inv_wide = inv_wide.rename(columns={"column": "variable"})

    meta = pd.DataFrame(VARIABLE_DEFINITIONS)
    missing_defs = set(COMBINED_COLUMNS) - set(meta["variable"])
    if missing_defs:
        raise KeyError(f"Dictionary missing definitions for: {sorted(missing_defs)}")

    out = meta.merge(inv_wide, on="variable", how="left")
    out = out.rename(columns={"NEISS": "neiss_non_null_n", "CPSRMS": "cpsrms_non_null_n"})
    out["column_order"] = out["variable"].map({v: i for i, v in enumerate(COMBINED_COLUMNS)})
    out = out.sort_values("column_order").drop(columns=["column_order"])
    return out


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    df = build_dictionary()
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote {len(df)} variables -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
