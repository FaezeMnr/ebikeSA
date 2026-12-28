"""
Incident locale: structured CPSRMS field vs narrative-derived indicators.

Database source: ir_localename (CPSC incident report locale).
Narrative source: regex cues in ir_incidentnarrative (LLM/rule-based extraction).
"""

from __future__ import annotations

import re

import pandas as pd

STREET_HIGHWAY_DB_VALUE = "Street or Highway"

HOME_LOCALES = frozenset(
    {
        "Home/Apartment/Condominium",
        "Mobile/Manufactured Home",
    }
)

RECREATION_SPORT_LOCALE = "Place of Recreation or Sports"

# NEISS location-of-incident codes (CPSC NEISS coding manual).
NEISS_LOC_LABELS: dict[int, str | None] = {
    0: None,
    1: "Home",
    2: "Mobile/Manufactured Home",
    4: "Street or Highway",
    5: "School",
    7: None,
    8: "Place of Recreation or Sports",
    9: "Farm/Ranch",
}

_STREET_HIGHWAY_NARR_RE = re.compile(
    r"\b(?:"
    r"street|highway|roadway|intersection|avenue|boulevard|sidewalk|crosswalk|"
    r"traffic|lane|"
    r"struck by (?:a )?(?:car|vehicle|truck|suv|van|bus|motorist)|"
    r"hit by (?:a )?(?:car|vehicle|truck|suv|van|bus|motorist)|"
    r"vehicle collision|motor vehicle|"
    r"on (?:the )?(?:street|highway|road)|at (?:an )?intersection"
    r")\b",
    re.IGNORECASE,
)


def street_highway_from_db(localename: pd.Series) -> pd.Series:
    """1 when ir_localename is Street or Highway; 0 for other coded locales."""
    name = localename.astype("string").str.strip()
    known = name.notna() & name.ne("") & name.ne("Unspecified")
    out = pd.Series(pd.NA, index=localename.index, dtype="Int64")
    out.loc[known] = name.loc[known].eq(STREET_HIGHWAY_DB_VALUE).astype(int)
    return out


def street_highway_from_narrative(narrative: pd.Series) -> pd.Series:
    """1 when narrative mentions street/highway/traffic context; 0 otherwise."""
    text = narrative.fillna("").astype(str)
    has_text = text.str.strip().ne("")
    hit = text.str.contains(_STREET_HIGHWAY_NARR_RE, na=False)
    out = pd.Series(pd.NA, index=narrative.index, dtype="Int64")
    out.loc[has_text] = hit.loc[has_text].astype(int)
    return out


def _known_localename(localename: pd.Series) -> pd.Series:
    name = localename.astype("string").str.strip()
    return name.notna() & name.ne("") & name.ne("Unspecified")


def incident_locale_from_neiss_loc(loc: pd.Series) -> pd.Series:
    """Harmonized locale label from NEISS numeric loc code."""
    codes = pd.to_numeric(loc, errors="coerce")
    out = pd.Series(pd.NA, index=loc.index, dtype="string")
    for code, label in NEISS_LOC_LABELS.items():
        if label is None:
            continue
        out.loc[codes.eq(code)] = label
    return out


def incident_locale_from_cpsrms_localename(localename: pd.Series) -> pd.Series:
    """Harmonized locale label from CPSRMS ir_localename; blank if Unspecified."""
    name = localename.astype("string").str.strip()
    out = name.where(name.notna() & name.ne("") & name.ne("Unspecified"))
    return out


def location_dummies_from_neiss_loc(loc: pd.Series) -> pd.DataFrame:
    """Street/highway, home, and recreation dummies from NEISS loc code."""
    loc_num = pd.to_numeric(loc, errors="coerce")
    loc_ok = loc_num.notna() & loc_num.ne(0)
    street = pd.Series(pd.NA, index=loc.index, dtype="Int64")
    home = pd.Series(pd.NA, index=loc.index, dtype="Int64")
    recreation = pd.Series(pd.NA, index=loc.index, dtype="Int64")
    street.loc[loc_ok] = loc_num.loc[loc_ok].eq(4).astype(int)
    home.loc[loc_ok] = loc_num.loc[loc_ok].isin([1, 2]).astype(int)
    recreation.loc[loc_ok] = loc_num.loc[loc_ok].eq(8).astype(int)
    return pd.DataFrame(
        {
            "street_highway_dummy": street,
            "home_dummy": home,
            "recreation_sport_dummy": recreation,
        }
    )


def location_dummies_from_localename(localename: pd.Series) -> pd.DataFrame:
    """Street/highway, home, and recreation dummies from CPSRMS ir_localename."""
    name = localename.astype("string").str.strip()
    known = _known_localename(localename)

    street = pd.Series(pd.NA, index=localename.index, dtype="Int64")
    home = pd.Series(pd.NA, index=localename.index, dtype="Int64")
    recreation = pd.Series(pd.NA, index=localename.index, dtype="Int64")

    street.loc[known] = name.loc[known].eq(STREET_HIGHWAY_DB_VALUE).astype(int)
    home.loc[known] = name.loc[known].isin(HOME_LOCALES).astype(int)
    recreation.loc[known] = name.loc[known].eq(RECREATION_SPORT_LOCALE).astype(int)

    return pd.DataFrame(
        {
            "street_highway_dummy": street,
            "home_dummy": home,
            "recreation_sport_dummy": recreation,
        }
    )
