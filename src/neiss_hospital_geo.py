"""
Hospital-location proxy for NEISS rows.

NEISS public case files do not include incident street addresses. We approximate
treatment-hospital location using:
  1. Area codes embedded in many NEISS hospital IDs
  2. PSU-letter siblings (first two hid characters) when one hospital in that PSU
     is already geocoded
  3. Three-character hid prefix siblings when unambiguous
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from cpsrms_rural_urban import (
    _AREA_CODE_CITY,
    _geocode_city_state,
    _nominatim_lookup,
)

ROOT = Path(__file__).resolve().parents[1]
HOSPITAL_CACHE_PATH = ROOT / "Data" / "neiss_hospital_cache.csv"

# NEISS location-of-incident code 9 = Farm/Ranch (incident locale, not hospital).
_LOC_RURAL = {9}

# Area-code positions observed in matched NEISS hospital IDs (most common first).
_AREA_CODE_POSITION_PREF = (4, 2, 3, 5, 1, 0)

# Additional NANPA area codes used by NEISS hospital IDs not in the CPSRMS phone map.
_NEISS_EXTRA_AREA_CODES: dict[str, tuple[str, str]] = {
    "210": ("San Antonio", "TX"),
    "225": ("Baton Rouge", "LA"),
    "240": ("Frederick", "MD"),
    "320": ("St Cloud", "MN"),
    "337": ("Lafayette", "LA"),
    "401": ("Providence", "RI"),
    "402": ("Omaha", "NE"),
    "405": ("Oklahoma City", "OK"),
    "410": ("Baltimore", "MD"),
    "501": ("Little Rock", "AR"),
    "505": ("Albuquerque", "NM"),
    "513": ("Cincinnati", "OH"),
    "520": ("Tucson", "AZ"),
    "540": ("Roanoke", "VA"),
    "541": ("Eugene", "OR"),
    "561": ("West Palm Beach", "FL"),
    "562": ("Long Beach", "CA"),
    "610": ("Allentown", "PA"),
    "620": ("Hutchinson", "KS"),
    "662": ("Tupelo", "MS"),
    "701": ("Fargo", "ND"),
    "720": ("Denver", "CO"),
    "810": ("Flint", "MI"),
    "830": ("New Braunfels", "TX"),
    "910": ("Fayetteville", "NC"),
    "920": ("Green Bay", "WI"),
    "930": ("Evansville", "IN"),
    "940": ("Denton", "TX"),
}


def _all_area_codes() -> dict[str, tuple[str, str]]:
    merged = dict(_AREA_CODE_CITY)
    merged.update(_NEISS_EXTRA_AREA_CODES)
    return merged


def city_state_from_hid(hid: object) -> tuple[str, str] | None:
    if pd.isna(hid):
        return None
    text = str(hid)
    area_codes = _all_area_codes()
    hits: list[tuple[int, tuple[str, str]]] = []
    for idx in range(max(0, len(text) - 2)):
        area_code = text[idx : idx + 3]
        if area_code.isdigit() and area_code in area_codes:
            hits.append((idx, area_codes[area_code]))
    if not hits:
        return None
    for pos in _AREA_CODE_POSITION_PREF:
        for idx, city_state in hits:
            if idx == pos:
                return city_state
    return hits[0][1]


def _blank_cache_entry(hid: str) -> dict:
    return {
        "hid": hid,
        "hospital_city": pd.NA,
        "hospital_state": pd.NA,
        "latitude": pd.NA,
        "longitude": pd.NA,
        "ruralurban": pd.NA,
        "urban_area_name": pd.NA,
        "geocode_matched": 0,
        "geocode_source": "missing_hospital_city",
    }


def _geocode_hospital_city(city: str, state: str) -> dict:
    result = _geocode_city_state(city, state)
    if not result.get("matched"):
        return {
            "latitude": pd.NA,
            "longitude": pd.NA,
            "ruralurban": pd.NA,
            "urban_area_name": pd.NA,
            "geocode_matched": 0,
            "geocode_source": result.get("source", "missing_hospital_city"),
        }
    hit = _nominatim_lookup(f"{city}, {state}, USA")
    return {
        "latitude": hit["latitude"] if hit else pd.NA,
        "longitude": hit["longitude"] if hit else pd.NA,
        "ruralurban": result.get("ruralurban"),
        "urban_area_name": result.get("urban_area_name"),
        "geocode_matched": 1,
        "geocode_source": "hospital_city_proxy",
    }


def _copy_geo_from_row(row: pd.Series, *, source: str) -> dict:
    return {
        "hospital_city": row["hospital_city"],
        "hospital_state": row["hospital_state"],
        "latitude": row["latitude"],
        "longitude": row["longitude"],
        "ruralurban": row["ruralurban"],
        "urban_area_name": row.get("urban_area_name", pd.NA),
        "geocode_matched": 1,
        "geocode_source": source,
    }


def _cached_geo_for_city(cache: pd.DataFrame, city: str, state: str) -> pd.Series | None:
    matched = cache[
        (cache["geocode_matched"].fillna(0) == 1)
        & (cache["hospital_city"] == city)
        & (cache["hospital_state"] == state)
    ]
    if matched.empty:
        return None
    return matched.iloc[0]


def _sibling_maps(cache: pd.DataFrame) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    matched = cache[cache["geocode_matched"].fillna(0) == 1].copy()
    matched["hid"] = matched["hid"].astype(str)
    key2_map: dict[str, pd.Series] = {}
    key3_map: dict[str, pd.Series] = {}
    for key_len, target in ((2, key2_map), (3, key3_map)):
        matched[f"key{key_len}"] = matched["hid"].str[:key_len]
        for key, group in matched.groupby(f"key{key_len}"):
            cities = group["hospital_city"].dropna().unique()
            if len(cities) == 1:
                target[str(key)] = group.iloc[0]
    return key2_map, key3_map


def _resolve_from_siblings(hid: str, key2_map: dict[str, pd.Series], key3_map: dict[str, pd.Series]) -> tuple[pd.Series | None, str | None]:
    text = str(hid)
    if text[:2] in key2_map:
        return key2_map[text[:2]], "hospital_psu_proxy"
    if text[:3] in key3_map:
        return key3_map[text[:3]], "hospital_psu_prefix_proxy"
    return None, None


def refresh_hospital_cache(
    df: pd.DataFrame,
    *,
    path: Path = HOSPITAL_CACHE_PATH,
    sleep_seconds: float = 1.05,
    reprocess_unmatched: bool = True,
) -> pd.DataFrame:
    rows: list[dict] = []
    if path.exists():
        rows = pd.read_csv(path).to_dict("records")

    existing = {str(row["hid"]): row for row in rows}
    unique_hids = sorted(df["hid"].dropna().astype(str).unique())

    def needs_update(hid: str) -> bool:
        if hid not in existing:
            return True
        if existing[hid].get("geocode_matched") == 1:
            return False
        return reprocess_unmatched

    pending = [hid for hid in unique_hids if needs_update(hid)]
    for count, hid in enumerate(pending, start=1):
        entry = _blank_cache_entry(hid)
        city_state = city_state_from_hid(hid)
        if city_state:
            city, state = city_state
            cache_df = pd.DataFrame(existing.values())
            cached = _cached_geo_for_city(cache_df, city, state)
            entry["hospital_city"] = city
            entry["hospital_state"] = state
            if cached is not None:
                entry.update(_copy_geo_from_row(cached, source="hospital_city_proxy"))
            else:
                entry.update(_geocode_hospital_city(city, state))
                time.sleep(sleep_seconds)
        existing[hid] = entry
        if count % 10 == 0:
            pd.DataFrame(existing.values()).to_csv(path, index=False)

    for _round in range(3):
        cache_df = pd.DataFrame(existing.values())
        key2_map, key3_map = _sibling_maps(cache_df)
        changed = False
        for hid in unique_hids:
            if existing[hid].get("geocode_matched") == 1:
                continue
            sibling, source = _resolve_from_siblings(hid, key2_map, key3_map)
            if sibling is None or source is None:
                continue
            existing[hid] = _blank_cache_entry(hid)
            existing[hid].update(_copy_geo_from_row(sibling, source=source))
            changed = True
        if not changed:
            break

    cache = pd.DataFrame(existing.values())
    cache.to_csv(path, index=False)
    return cache


def assign_hospital_proxy_location(
    df: pd.DataFrame,
    *,
    cache_path: Path = HOSPITAL_CACHE_PATH,
    refresh: bool = False,
) -> pd.DataFrame:
    out = df.copy()
    if refresh or not cache_path.exists():
        cache = refresh_hospital_cache(out, path=cache_path)
    else:
        cache = pd.read_csv(cache_path)
        missing_hids = set(out["hid"].astype(str)) - set(cache["hid"].astype(str))
        stale_hids = {
            str(hid)
            for hid in out["hid"].dropna().astype(str).unique()
            if str(hid) in set(cache["hid"].astype(str))
            and cache.loc[cache["hid"].astype(str) == str(hid), "geocode_matched"].fillna(0).iloc[0] == 0
        }
        if missing_hids or stale_hids:
            cache = refresh_hospital_cache(out, path=cache_path)

    out = out.merge(cache, on="hid", how="left", suffixes=("", "_hospital"))
    out["ir_cityname"] = out["hospital_city"]
    out["ir_stateprovinceabbreviation"] = out["hospital_state"]
    out["hospital_location_matched"] = out["geocode_matched"].fillna(0).astype(int)

    # Rural/urban for modeling: farm/ranch incident locale (loc=9) always Rural;
    # otherwise use hospital city when geocoded, else default Urban.
    loc_farm = out["loc"].isin(_LOC_RURAL)
    out["rural_urban_source"] = pd.NA
    out["rural_urban_matched"] = 0
    out.loc[
        ~loc_farm & (out["hospital_location_matched"] == 1),
        "rural_urban_source",
    ] = "hospital_city_proxy"
    out.loc[
        ~loc_farm & (out["hospital_location_matched"] == 1),
        "rural_urban_matched",
    ] = 1
    out.loc[~loc_farm & out["ruralurban"].isna(), "ruralurban"] = "Urban"
    out.loc[
        ~loc_farm & (out["hospital_location_matched"] == 0),
        "rural_urban_source",
    ] = "incident_loc_fallback"
    out.loc[loc_farm, "ruralurban"] = "Rural"
    out.loc[loc_farm, "rural_urban_source"] = "incident_loc_farm_ranch"
    out.loc[loc_farm, "rural_urban_matched"] = 1
    return out
