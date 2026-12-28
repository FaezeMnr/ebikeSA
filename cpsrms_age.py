"""
Derive rider age and age groups for CPSRMS rows.

Uses pv_ageyears when available, then iv_allvictims, then ir_incidentnarrative.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

_AGE_PATTERNS = (
    r"\b(\d{1,3})\s*Y\.?\s*O\.?\s*M\.?\b",
    r"\b(\d{1,3})\s*Y\.?\s*O\.?\s*F\.?\b",
    r"\b(\d{1,3})\s*Y[OMF]\b",
    r"\b(\d{1,3})[\s-]?YEAR[\s-]?OLD\b",
    r"\b(\d{1,3})[\s-]?YEARS[\s-]?OLD\b",
    r"\b(\d{1,3})[\s-]?YO\b",
    r"\bAGE[d]?\s*(?:OF\s*)?(\d{1,3})\b",
    r"\b(\d{1,3})[\s-]?Y\.?O\.?\b",
    r"\bDECEDENT[:\s]+(\d{1,3})[\s-]?Y",
    r"\bVICTIM[:\s]+(\d{1,3})[\s-]?Y",
    r"\b(\d{1,3})[\s-]?YEAR[\s-]?OLD\s+(?:MALE|FEMALE|M|F)\b",
)

_AGE_GROUP_BINS = [-1, 17, 24, 44, 59, 200]
_AGE_GROUP_LABELS = ["Under 18", "18-24", "25-44", "45-59", "Above 59"]
_AGE_GROUP_NUMBER = {
    "Under 18": 1,
    "18-24": 2,
    "25-44": 3,
    "45-59": 4,
    "Above 59": 5,
}


_DRIVER_CONTEXT = re.compile(
    r"\b(?:driver|operator)\b.{0,25}\b(?:of\s+)?(?:sedan|car|vehicle|truck|suv|van|bus|motor\s+vehicle|pickup)\b|"
    r"\b(?:sedan|car|vehicle|truck|suv|van|bus|motor\s+vehicle|pickup)\b.{0,25}\b(?:driver|operator)\b|"
    r"\b\d{1,3}\s*Y\.?O\.?\s*(?:driver|operator)\b|"
    r"\b(?:driver|operator)\s+(?:was|were|didn't|did\s+not|sustained|injured|uninjured|not\s+injured)\b",
    re.IGNORECASE,
)

_VICTIM_CONTEXT = re.compile(
    r"\b(?:victim|decedent|bicyclist|cyclist|e-?bike\s+rider|bike\s+rider|rider|pedestrian|"
    r"male\s+bicyclist|female\s+bicyclist|man\s+riding|woman\s+riding|boy|girl)\b",
    re.IGNORECASE,
)

_AGE_RANGE_PATTERN = re.compile(
    r"\b(?:about|approximately|around)?\s*(\d{1,3})\s*[-–]\s*(\d{1,3})\s*(?:years?\s+old|y\.?o\.?)\b",
    re.IGNORECASE,
)

_MONTH_AGE_PATTERNS = (
    r"(?i)^(\d{1,2})mof\b",
    r"(?i)^(\d{1,2})mom\b",
    r"(?i)\b(\d{1,2})\s*month",
    r"(?i)\b(\d{1,2})\s*months?\s+old\b",
    r"(?i)\b(\d{1,2})\s*m\.?o\.?\s*(?:old\s+)?(?:m|f)\b",
    r"(?i)\b(\d{1,2})mom\b",
    r"(?i)\b(\d{1,2})mof\b",
)


def _valid_age(age: int) -> bool:
    return 0 < age <= 120


def _narrative_text(row: pd.Series) -> str:
    for field in ("ir_incidentnarrative", "narr", "iv_allvictims"):
        value = row.get(field)
        if pd.notna(value) and str(value).strip():
            return str(value)
    return ""


def extract_month_age_years(text: object) -> float | None:
    """Return victim age in years when narrative gives age in months (e.g. 14MOF, 20MOM)."""
    if pd.isna(text):
        return None
    raw = str(text).strip()
    if not raw:
        return None
    for pattern in _MONTH_AGE_PATTERNS:
        match = re.search(pattern, raw)
        if not match:
            continue
        months = int(match.group(1))
        if 1 <= months <= 36:
            return months / 12.0
    return None


def decode_neiss_month_age_code(age: float) -> float | None:
    """Some NEISS rows encode infant months as 200 + months (e.g. 214 -> 14 months)."""
    if 200 < age <= 299:
        months = int(age) - 200
        if 1 <= months <= 36:
            return months / 12.0
    return None


def _is_driver_age_match(text: str, match: re.Match[str]) -> bool:
    start = max(0, match.start() - 80)
    end = min(len(text), match.end() + 80)
    window = text[start:end]
    if _DRIVER_CONTEXT.search(window):
        return True
    snippet = match.group(0).lower()
    return "driver" in snippet or "operator" in snippet


def _is_victim_age_match(text: str, match: re.Match[str]) -> bool:
    start = max(0, match.start() - 90)
    end = min(len(text), match.end() + 40)
    window = text[start:end]
    return bool(_VICTIM_CONTEXT.search(window))


def extract_age_from_text(text: object) -> float | None:
    if pd.isna(text):
        return None
    raw = str(text).strip()
    if not raw or raw.lower() in {"unk", "unknown", "nan", "0"}:
        return None

    range_match = _AGE_RANGE_PATTERN.search(raw)
    if range_match:
        low = int(range_match.group(1))
        high = int(range_match.group(2))
        if _valid_age(low) and _valid_age(high) and low <= high:
            start = max(0, range_match.start() - 90)
            window = raw[start:range_match.end()]
            if _VICTIM_CONTEXT.search(window) and not _DRIVER_CONTEXT.search(window):
                return float(round((low + high) / 2))

    victim_matches: list[tuple[int, float]] = []
    neutral_matches: list[tuple[int, float]] = []

    for pattern in _AGE_PATTERNS:
        for match in re.finditer(pattern, raw, re.IGNORECASE):
            age = int(match.group(1))
            if not _valid_age(age):
                continue
            if _is_driver_age_match(raw, match):
                continue
            if _is_victim_age_match(raw, match):
                victim_matches.append((match.start(), float(age)))
            else:
                neutral_matches.append((match.start(), float(age)))

    if victim_matches:
        victim_matches.sort(key=lambda item: item[0])
        return victim_matches[0][1]

    if neutral_matches:
        neutral_matches.sort(key=lambda item: item[0])
        return neutral_matches[0][1]

    return None


def _resolve_age(row: pd.Series) -> tuple[float | None, str | None]:
    narr_text = _narrative_text(row)
    month_age_years = extract_month_age_years(narr_text)
    narr_age = extract_age_from_text(narr_text)

    pv = pd.to_numeric(row.get("pv_ageyears"), errors="coerce")
    if pd.notna(pv) and pv > 0:
        pv_int = int(pv)
        if not _valid_age(pv_int):
            if month_age_years is not None:
                return month_age_years, "narrative_months"
            decoded = decode_neiss_month_age_code(float(pv))
            if decoded is not None:
                return decoded, "neiss_month_decode"
            if narr_age is not None:
                return narr_age, "narrative_override"
            return None, None

        if month_age_years is not None:
            month_as_years_int = int(round(month_age_years * 12))
            if abs(pv_int - month_as_years_int) >= 10 or pv_int > 23:
                return month_age_years, "narrative_months"

        if narr_age is not None and abs(pv - narr_age) >= 10:
            return narr_age, "narrative_override"

        return float(pv), "pv_ageyears"

    iv_age = extract_age_from_text(row.get("iv_allvictims"))
    if iv_age is not None:
        return iv_age, "iv_allvictims"

    if month_age_years is not None:
        return month_age_years, "narrative_months"

    if narr_age is not None:
        return narr_age, "narrative"

    return None, None


def assign_age(df: pd.DataFrame) -> pd.DataFrame:
    """Add age, age_group, and related helper columns."""
    out = df.copy()
    resolved = out.apply(_resolve_age, axis=1, result_type="expand")
    out["age"] = resolved[0]
    out["age_source"] = resolved[1]
    if "pv_ageyears" in out.columns:
        out["pv_ageyears"] = out["age"]

    out["age_group"] = pd.cut(
        out["age"],
        bins=_AGE_GROUP_BINS,
        labels=_AGE_GROUP_LABELS,
    ).astype("object")
    out.loc[out["age"].isna(), "age_group"] = pd.NA

    out["age_group_number"] = out["age_group"].map(_AGE_GROUP_NUMBER).astype("Int64")
    known_age = out["age"].notna()
    age_dummies = {
        "dummy_age_under18": "Under 18",
        "dummy_age_18_24": "18-24",
        "dummy_age_25_44": "25-44",
        "dummy_age_45_59": "45-59",
        "dummy_age_above59": "Above 59",
    }
    for col, label in age_dummies.items():
        out[col] = pd.Series(pd.NA, index=out.index, dtype="Int64")
        out.loc[known_age, col] = (out.loc[known_age, "age_group"] == label).astype(int)
    out["log_age"] = np.where(known_age, np.log1p(out["age"]), np.nan)

    return out
