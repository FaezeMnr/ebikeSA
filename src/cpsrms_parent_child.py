"""
Parent-child deduplication for CPSRMS.

Before dropping linked duplicate reports, copy missing fields from the report
being removed into the report being kept (see Data/CPSRMS_parent_child_decisions.csv).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cpsrms_parent_location import (
    _LOCATION_FIELDS,
    _clean_location_value,
    _is_missing_location_value,
    build_parent_record_lookup,
    merge_fields_from_parent,
)

ROOT = Path(__file__).resolve().parents[1]
DECISIONS_PATH = ROOT / "Data" / "CPSRMS_parent_child_decisions.csv"
EXCLUDED_PATH = ROOT / "Data" / "CPSRMS_parent_child_excluded.csv"

_MERGE_TEXT_FIELDS = (
    "pp_brand",
    "pp_model",
    "pp_productdescription",
    "pp_mfgcompanyname",
)
_MERGE_AGE_FIELD = "pv_ageyears"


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


def load_parent_child_drop_reports(
    decisions_path: Path = DECISIONS_PATH,
) -> set[str]:
    decisions = pd.read_csv(decisions_path)
    return set(decisions.loc[decisions["action"] == "DROP", "report"].astype(str))


def _merge_missing_fields(
    target: pd.DataFrame,
    target_idx: object,
    source_row: pd.Series,
) -> list[str]:
    filled: list[str] = []
    for field in _LOCATION_FIELDS:
        if _is_missing_location_value(target.at[target_idx, field]):
            value = _clean_location_value(source_row.get(field))
            if value:
                target.at[target_idx, field] = value
                filled.append(field)

    for field in _MERGE_TEXT_FIELDS:
        if _is_missing_text(target.at[target_idx, field]):
            value = source_row.get(field)
            if not _is_missing_text(value):
                target.at[target_idx, field] = value
                filled.append(field)

    if _is_missing_age(target.at[target_idx, _MERGE_AGE_FIELD]):
        age = source_row.get(_MERGE_AGE_FIELD)
        if not _is_missing_age(age):
            target.at[target_idx, _MERGE_AGE_FIELD] = age
            filled.append(_MERGE_AGE_FIELD)

    return filled


def merge_fields_from_family_drops(
    df: pd.DataFrame,
    decisions_path: Path = DECISIONS_PATH,
) -> pd.DataFrame:
    """Copy missing fields from soon-to-be-dropped siblings into kept rows."""
    if not decisions_path.exists():
        return df

    decisions = pd.read_csv(decisions_path)
    out = df.copy()

    if "fields_from_sibling" not in out.columns:
        out["fields_from_sibling"] = 0
    if "sibling_merged_reportnumbers" not in out.columns:
        out["sibling_merged_reportnumbers"] = pd.NA

    by_number = {
        str(row["ir_incidentreportnumber"]): idx
        for idx, row in out.iterrows()
    }

    for family_parent, group in decisions.groupby("family_parent"):
        keep_reports = group.loc[group["action"] == "KEEP", "report"].astype(str).tolist()
        drop_reports = group.loc[group["action"] == "DROP", "report"].astype(str).tolist()

        for keep_report in keep_reports:
            keep_idx = by_number.get(keep_report)
            if keep_idx is None:
                continue

            merged_from: list[str] = []
            merged_fields: list[str] = []
            for drop_report in drop_reports:
                drop_idx = by_number.get(drop_report)
                if drop_idx is None:
                    continue
                filled = _merge_missing_fields(out, keep_idx, out.loc[drop_idx])
                if filled:
                    merged_from.append(drop_report)
                    merged_fields.extend(filled)

            if merged_from:
                out.at[keep_idx, "fields_from_sibling"] = 1
                existing = out.at[keep_idx, "sibling_merged_reportnumbers"]
                parts = []
                if pd.notna(existing) and str(existing).strip():
                    parts.append(str(existing))
                parts.extend(merged_from)
                out.at[keep_idx, "sibling_merged_reportnumbers"] = ",".join(dict.fromkeys(parts))

    return out


def apply_parent_child_drops(
    df: pd.DataFrame,
    drops: set[str] | None = None,
    *,
    decisions_path: Path = DECISIONS_PATH,
    excluded_path: Path = EXCLUDED_PATH,
) -> pd.DataFrame:
    drop_reports = drops if drops is not None else load_parent_child_drop_reports(decisions_path)
    if not drop_reports:
        return df

    excluded = df.loc[df["ir_incidentreportnumber"].isin(drop_reports)].copy()
    if len(excluded):
        excluded.to_csv(excluded_path, index=False)

    return df.loc[~df["ir_incidentreportnumber"].isin(drop_reports)].copy()


def enrich_parent_child(
    df: pd.DataFrame,
    source_df: pd.DataFrame,
    decisions_path: Path = DECISIONS_PATH,
) -> pd.DataFrame:
    """Merge parent/sibling fields, then drop linked duplicate reports."""
    out = merge_fields_from_parent(df, source_df)
    out = merge_fields_from_family_drops(out, decisions_path)
    return apply_parent_child_drops(out, decisions_path=decisions_path)
