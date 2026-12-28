"""Resolve rider gender for modeling.

The two source systems use opposite numeric codes:

* CPSRMS ``pv_genderid``: 1 = female, 2 = male.
* NEISS ``sex``: 1 = male, 2 = female.

Unknown values remain missing.  When a source value is unavailable, gender may
be inferred from ``iv_allvictims`` or the incident narrative using the coding
of the requested source.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

GENDER_CODES = {
    "CPSRMS": {"male": 2, "female": 1},
    "NEISS": {"male": 1, "female": 2},
}


def _gender_codes(source: str) -> tuple[int, int]:
    """Return ``(male_code, female_code)`` for a data source."""
    normalized = str(source).strip().upper()
    if normalized not in GENDER_CODES:
        raise ValueError(
            f"Unknown gender coding source {source!r}; expected CPSRMS or NEISS"
        )
    coding = GENDER_CODES[normalized]
    return coding["male"], coding["female"]

_DRIVER_CONTEXT = re.compile(
    r"\b(?:driver|operator)\b.{0,25}\b(?:sedan|car|vehicle|truck|suv|van|bus|motor\s+vehicle|pickup)\b|"
    r"\b(?:sedan|car|vehicle|truck|suv|van|bus|motor\s+vehicle|pickup)\b.{0,25}\b(?:driver|operator)\b|"
    r"\b(?:driver|operator)\s+(?:was|were|didn't|did\s+not|sustained|injured|uninjured|not\s+injured)\b",
    re.IGNORECASE,
)

_FEMALE_PATTERNS = (
    re.compile(r"\b\d{1,3}\s*Y\.?\s*O\.?\s*F\.?\b", re.IGNORECASE),
    re.compile(r"\b\d{1,3}\s*YF\b", re.IGNORECASE),
    re.compile(r"\b\d{1,3}[\s-]?YEAR[\s-]?OLD\s+FEMALE\b", re.IGNORECASE),
    re.compile(r"\bFEMALE\s+(?:BICYCLIST|CYCLIST|RIDER|VICTIM|DECEDENT)\b", re.IGNORECASE),
    re.compile(r"\b(?:BICYCLIST|CYCLIST|RIDER|VICTIM|DECEDENT)\s+(?:WAS\s+)?(?:A\s+)?FEMALE\b", re.IGNORECASE),
    re.compile(r"\bWOMAN\s+(?:WAS\s+)?(?:RIDING|ON\s+(?:A|HER)\s+(?:BIKE|BICYCLE|E-?BIKE))\b", re.IGNORECASE),
    re.compile(r"\bGIRL\s+(?:WAS\s+)?(?:RIDING|ON\s+(?:A|HER)\s+(?:BIKE|BICYCLE|E-?BIKE))\b", re.IGNORECASE),
    re.compile(r"\b(?:HIS|HER)\s+(?:WIFE|MOTHER|DAUGHTER|SISTER)\b", re.IGNORECASE),
    re.compile(r"\bHER\s+(?:HOME|BIKE|BICYCLE|E-?BIKE)\b", re.IGNORECASE),
    re.compile(r"\b(?:MY\s+)?(?:CLIENT|CUSTOMER|CONSUMER)\b.{0,60}\bHER\b", re.IGNORECASE),
    re.compile(r"\b\d+[\s-]?YEAR[\s-]?OLD\s+(?:GIRL|BOY)\b", re.IGNORECASE),
    re.compile(r"\b(?:THE|A)\s+\d+[\s-]?YEAR[\s-]?OLD\s+(?:GIRL|BOY)\b", re.IGNORECASE),
    re.compile(r"\bWOMAN\s+(?:RODE|RIDING|WAS\s+(?:RIDING|STRUCK|HIT|INJURED|KILLED))\b", re.IGNORECASE),
    re.compile(r"\bSHE\s+(?:WAS\s+)?(?:RIDING|OPERATING|ON)\b", re.IGNORECASE),
)

_MALE_PATTERNS = (
    re.compile(r"\b\d{1,3}\s*Y\.?\s*O\.?\s*M\.?\b", re.IGNORECASE),
    re.compile(r"\b\d{1,3}\s*YM\b", re.IGNORECASE),
    re.compile(r"\b\d{1,3}[\s-]?YEAR[\s-]?OLD\s+MALE\b", re.IGNORECASE),
    re.compile(r"\bMALE\s+(?:BICYCLIST|CYCLIST|RIDER|VICTIM|DECEDENT)\b", re.IGNORECASE),
    re.compile(r"\b(?:BICYCLIST|CYCLIST|RIDER|VICTIM|DECEDENT)\s+(?:WAS\s+)?(?:A\s+)?MALE\b", re.IGNORECASE),
    re.compile(r"\bMAN\s+(?:WAS\s+)?(?:RIDING|ON\s+(?:A|HIS)\s+(?:BIKE|BICYCLE|E-?BIKE))\b", re.IGNORECASE),
    re.compile(r"\bBOY\s+(?:WAS\s+)?(?:RIDING|ON\s+(?:A|HIS)\s+(?:BIKE|BICYCLE|E-?BIKE))\b", re.IGNORECASE),
    re.compile(r"\bHE\s+(?:WAS\s+)?(?:RIDING|OPERATING|ON)\b", re.IGNORECASE),
    re.compile(r"\bMAN\s+(?:RODE|RIDING|WAS\s+(?:RIDING|STRUCK|HIT|INJURED|KILLED))\b", re.IGNORECASE),
    re.compile(r"\b\d+[\s-]?YEAR[\s-]?OLD\s+MAN\b", re.IGNORECASE),
)


def _clean_gender_code(value: object, *, source: str) -> float:
    if pd.isna(value):
        return np.nan
    try:
        code = int(value)
    except (TypeError, ValueError):
        return np.nan
    male_code, female_code = _gender_codes(source)
    if code in (male_code, female_code):
        return float(code)
    return np.nan


def _text_fields(row: pd.Series) -> tuple[str, str]:
    narrative = ""
    victims = ""
    for field, target in (("ir_incidentnarrative", "narrative"), ("narr", "narrative"), ("iv_allvictims", "victims")):
        value = row.get(field)
        if pd.notna(value) and str(value).strip():
            if target == "narrative" and not narrative:
                narrative = str(value)
            elif target == "victims" and not victims:
                victims = str(value)
    return narrative, victims


def infer_gender_from_text(text: str, *, source: str = "CPSRMS") -> int | None:
    """Return the source-specific gender code inferred from text, if any."""
    if not text or not str(text).strip():
        return None

    cleaned = _DRIVER_CONTEXT.sub(" ", str(text))
    female_hits = sum(1 for pattern in _FEMALE_PATTERNS if pattern.search(cleaned))
    male_hits = sum(1 for pattern in _MALE_PATTERNS if pattern.search(cleaned))

    male_code, female_code = _gender_codes(source)
    if female_hits and not male_hits:
        return female_code
    if male_hits and not female_hits:
        return male_code
    return None


def resolve_gender(
    row: pd.Series,
    *,
    gender_col: str = "pv_genderid",
    source: str = "CPSRMS",
) -> float:
    """Resolve gender code; unknown stays NaN."""
    known = _clean_gender_code(row.get(gender_col), source=source)
    if not np.isnan(known):
        return known

    _, victims = _text_fields(row)
    inferred = infer_gender_from_text(victims, source=source)
    if inferred is not None:
        return float(inferred)

    narrative, _ = _text_fields(row)
    inferred = infer_gender_from_text(narrative, source=source)
    if inferred is not None:
        return float(inferred)

    return np.nan


def assign_gender(
    df: pd.DataFrame,
    *,
    gender_col: str = "pv_genderid",
    source: str = "CPSRMS",
) -> pd.DataFrame:
    """Fill the source gender code from narrative when it is missing or unknown."""
    out = df.copy()
    resolved = out.apply(
        lambda row: resolve_gender(row, gender_col=gender_col, source=source),
        axis=1,
    )
    out[gender_col] = resolved.astype("Int64")
    return out


def gender_label_from_code(
    value: object,
    *,
    source: str = "CPSRMS",
) -> str | None:
    """Return Male, Female, or None when unknown."""
    code = _clean_gender_code(value, source=source)
    if np.isnan(code):
        return None
    male_code, female_code = _gender_codes(source)
    if code == male_code:
        return "Male"
    if code == female_code:
        return "Female"
    return None


def assign_gender_label(
    df: pd.DataFrame,
    *,
    gender_col: str = "pv_genderid",
    source: str = "CPSRMS",
) -> pd.DataFrame:
    """Add harmonized gender labels; drop numeric pv_genderid from modeling exports."""
    out = df.copy()
    if "gender" not in out.columns and gender_col in out.columns:
        out["gender"] = out[gender_col].map(
            lambda value: gender_label_from_code(value, source=source)
        )
    if gender_col in out.columns:
        out = out.drop(columns=[gender_col])
    return out


def dummy_female_from_gender(
    gender: pd.Series,
    *,
    source: str = "CPSRMS",
) -> pd.Series:
    """Female = 1, male = 0, unknown = NA. Accepts 1/2 codes or Male/Female labels."""
    out = pd.Series(pd.NA, index=gender.index, dtype="Int64")
    text = gender.astype("string").str.strip().str.lower()
    out.loc[text.eq("female")] = 1
    out.loc[text.eq("male")] = 0
    codes = pd.to_numeric(gender, errors="coerce")
    male_code, female_code = _gender_codes(source)
    out.loc[codes == male_code] = 0
    out.loc[codes == female_code] = 1
    return out
