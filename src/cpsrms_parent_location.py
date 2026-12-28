"""
Fill missing fields from a linked parent CPSRMS report.

Uses ir_parentincidentreportid -> parent ir_incidentreportid from the full
original extract so parents outside the filtered subset are still available.
"""

from __future__ import annotations

import pandas as pd

_INVALID_LOCATION_VALUES = {
    "",
    "nan",
    "0",
    "[no data]",
    "unknown",
    "unk",
    "[not reported]",
    "[not specified]",
    "[unknown]",
}

_LOCATION_FIELDS = (
    "ir_addressline1",
    "ir_addressline2",
    "ir_cityname",
    "ir_stateprovinceabbreviation",
    "ir_zipcode",
)

_PRODUCT_FIELDS = (
    "pp_brand",
    "pp_model",
    "pp_productdescription",
    "pp_mfgcompanyname",
)
_AGE_FIELD = "pv_ageyears"


def _clean_location_value(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in _INVALID_LOCATION_VALUES:
        return ""
    return text


def _is_missing_location_value(value: object) -> bool:
    return not _clean_location_value(value)


def _is_missing_text(value: object) -> bool:
    if pd.isna(value):
        return True
    text = str(value).strip()
    return not text or text.lower() in {"nan", "0", "[no data]", "unknown"}


def _is_missing_age(value: object) -> bool:
    if pd.isna(value):
        return True
    try:
        age = float(value)
    except (TypeError, ValueError):
        return True
    return not (0 < age <= 120)


def build_parent_record_lookup(df: pd.DataFrame) -> dict[float, dict[str, object]]:
    """Map parent ir_incidentreportid -> mergeable fields and report number."""
    lookup: dict[float, dict[str, object]] = {}
    for _, row in df.iterrows():
        report_id = row.get("ir_incidentreportid")
        if pd.isna(report_id):
            continue
        lookup[float(report_id)] = {
            "ir_incidentreportnumber": _clean_location_value(row.get("ir_incidentreportnumber")),
            **{field: _clean_location_value(row.get(field)) for field in _LOCATION_FIELDS},
            **{field: row.get(field) for field in _PRODUCT_FIELDS},
            _AGE_FIELD: row.get(_AGE_FIELD),
        }
    return lookup


def build_parent_location_lookup(df: pd.DataFrame) -> dict[float, dict[str, str]]:
    """Backward-compatible location-only lookup."""
    full = build_parent_record_lookup(df)
    return {
        report_id: {
            "ir_incidentreportnumber": parent["ir_incidentreportnumber"],
            **{field: parent[field] for field in _LOCATION_FIELDS},
        }
        for report_id, parent in full.items()
    }


def _parent_has_location(parent: dict[str, str]) -> bool:
    city = parent.get("ir_cityname", "")
    state = parent.get("ir_stateprovinceabbreviation", "")
    street = parent.get("ir_addressline1", "")
    zipcode = parent.get("ir_zipcode", "")
    return bool((city and state) or (street and city and state) or (zipcode and state))


def merge_fields_from_parent(
    df: pd.DataFrame,
    source_df: pd.DataFrame,
) -> pd.DataFrame:
    """Copy missing location, product, and age fields from the parent report."""
    out = df.copy()
    lookup = build_parent_record_lookup(source_df)

    for flag_col in ("location_from_parent", "product_from_parent", "age_from_parent"):
        if flag_col in out.columns:
            out = out.drop(columns=[flag_col])
    if "parent_incident_reportnumber" in out.columns:
        out = out.drop(columns=["parent_incident_reportnumber"])

    out["location_from_parent"] = 0
    out["product_from_parent"] = 0
    out["age_from_parent"] = 0
    out["parent_incident_reportnumber"] = pd.NA

    for idx, row in out.iterrows():
        parent_id = row.get("ir_parentincidentreportid")
        if pd.isna(parent_id):
            continue
        parent = lookup.get(float(parent_id))
        if not parent:
            continue

        parent_number = parent.get("ir_incidentreportnumber", pd.NA)
        location_filled = False
        product_filled = False
        age_filled = False

        if _parent_has_location(parent):
            for field in _LOCATION_FIELDS:
                if _is_missing_location_value(row.get(field)) and parent.get(field):
                    out.at[idx, field] = parent[field]
                    location_filled = True

        for field in _PRODUCT_FIELDS:
            if _is_missing_text(row.get(field)) and not _is_missing_text(parent.get(field)):
                out.at[idx, field] = parent[field]
                product_filled = True

        if _is_missing_age(row.get(_AGE_FIELD)) and not _is_missing_age(parent.get(_AGE_FIELD)):
            out.at[idx, _AGE_FIELD] = parent[_AGE_FIELD]
            age_filled = True

        if location_filled:
            out.at[idx, "location_from_parent"] = 1
        if product_filled:
            out.at[idx, "product_from_parent"] = 1
        if age_filled:
            out.at[idx, "age_from_parent"] = 1
        if location_filled or product_filled or age_filled:
            out.at[idx, "parent_incident_reportnumber"] = parent_number

    return out


def fill_location_from_parent(
    df: pd.DataFrame,
    source_df: pd.DataFrame,
) -> pd.DataFrame:
    """Copy missing address fields from the parent report when available."""
    return merge_fields_from_parent(df, source_df)
