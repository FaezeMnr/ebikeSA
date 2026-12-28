"""
Assign rural / urban classification for CPSRMS incidents using U.S. Census geography.

Uses the Census Bureau geocoder (street address when available, otherwise city/state
via Nominatim coordinates). An incident is **urban** if it falls inside a Census
"Urban Area"; otherwise **rural**.

Results are cached in Data/cpsrms_rural_urban_cache.csv so rebuilds stay fast.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "Data" / "cpsrms_rural_urban_cache.csv"

_CENSUS_ADDRESS = (
    "https://geocoding.geo.census.gov/geocoder/geographies/address"
)
_CENSUS_COORDS = (
    "https://geocoding.geo.census.gov/geocoder/geographies/coordinates"
)
_NOMINATIM = "https://nominatim.openstreetmap.org/search"
_USER_AGENT = "ZichaoCPSRMSResearch/1.0 (academic injury study)"

_AREA_CODE_CITY: dict[str, tuple[str, str]] = {
    "201": ("Jersey City", "NJ"),
    "202": ("Washington", "DC"),
    "206": ("Seattle", "WA"),
    "213": ("Los Angeles", "CA"),
    "214": ("Dallas", "TX"),
    "301": ("Baltimore", "MD"),
    "303": ("Denver", "CO"),
    "305": ("Miami", "FL"),
    "310": ("Los Angeles", "CA"),
    "312": ("Chicago", "IL"),
    "313": ("Detroit", "MI"),
    "314": ("St. Louis", "MO"),
    "323": ("Los Angeles", "CA"),
    "347": ("New York", "NY"),
    "360": ("Olympia", "WA"),
    "404": ("Atlanta", "GA"),
    "408": ("San Jose", "CA"),
    "415": ("San Francisco", "CA"),
    "440": ("Cleveland", "OH"),
    "503": ("Portland", "OR"),
    "510": ("Oakland", "CA"),
    "512": ("Austin", "TX"),
    "516": ("Hempstead", "NY"),
    "602": ("Phoenix", "AZ"),
    "617": ("Boston", "MA"),
    "626": ("Pasadena", "CA"),
    "646": ("New York", "NY"),
    "650": ("San Mateo", "CA"),
    "702": ("Las Vegas", "NV"),
    "703": ("Arlington", "VA"),
    "704": ("Charlotte", "NC"),
    "708": ("Chicago", "IL"),
    "713": ("Houston", "TX"),
    "716": ("Buffalo", "NY"),
    "718": ("New York", "NY"),
    "773": ("Chicago", "IL"),
    "805": ("Santa Barbara", "CA"),
    "818": ("Los Angeles", "CA"),
    "803": ("Columbia", "SC"),
    "828": ("Asheville", "NC"),
    "832": ("Houston", "TX"),
    "847": ("Evanston", "IL"),
    "858": ("San Diego", "CA"),
    "901": ("Memphis", "TN"),
    "916": ("Sacramento", "CA"),
    "918": ("Tulsa", "OK"),
    "949": ("Irvine", "CA"),
}

_CANADIAN_AREA_CODES = {"204", "226", "236", "249", "250", "289", "306", "343", "365", "367", "403", "416", "418", "431", "437", "438", "450", "468", "474", "506", "514", "519", "548", "579", "581", "584", "587", "604", "613", "639", "647", "672", "683", "705", "709", "742", "753", "778", "780", "782", "807", "819", "825", "867", "873", "879", "902", "905"}

_CITY_TYPO_FIXES: dict[tuple[str, str], tuple[str, str]] = {
    ("east harlam", "ny"): ("East Harlem", "NY"),
}

_CITY_FIXES: dict[tuple[str, str], tuple[str, str]] = {
    ("south charlston", "wv"): ("Charleston", "WV"),
    ("near kane", "pa"): ("Kane", "PA"),
    ("happy valle", "or"): ("Happy Valley", "OR"),
    ("pohatcong township", "pa"): ("Warren County", "PA"),
}

_GEOCODE_QUERY_OVERRIDES: dict[tuple[str, str], list[str]] = {
    ("warren county", "pa"): ["Warren County, Pennsylvania, USA"],
    ("east harlem", "ny"): ["East Harlem, Manhattan, New York, USA"],
    ("arlington", ""): ["New York Avenue, Arlington, Virginia, USA"],
}

_FALSE_POSITIVE_CITY_PHRASES = {
    "for example",
    "for instance",
    "such as",
    "e.g.",
}

_NYC_NARRATIVE_PATTERNS = re.compile(
    r"\b(?:delivery(?:man| driver)?|manhattan|brooklyn|queens|bronx|staten island|"
    r"new york city|\bnyc\b|harlem|times square|central park|struck by e-?bike|"
    r"e-?bike.{0,30}pedestrian|pedestrian.{0,30}e-?bike)\b",
    re.IGNORECASE,
)

_INVALID_CITY_TOKENS = {
    "incident",
    "unk",
    "no data",
    "[no data]",
    "[not reported]",
    "[not specified]",
    "[unknown]",
    "unknown",
    "unspecified",
    "redacted",
}

_PARENT_LOOKUP: dict[float, dict[str, str]] = {}

_STATE_NAME_TO_ABBR = {
    "alabama": "AL",
    "alaska": "AK",
    "arizona": "AZ",
    "arkansas": "AR",
    "california": "CA",
    "colorado": "CO",
    "connecticut": "CT",
    "delaware": "DE",
    "florida": "FL",
    "georgia": "GA",
    "hawaii": "HI",
    "idaho": "ID",
    "illinois": "IL",
    "indiana": "IN",
    "iowa": "IA",
    "kansas": "KS",
    "kentucky": "KY",
    "louisiana": "LA",
    "maine": "ME",
    "maryland": "MD",
    "massachusetts": "MA",
    "michigan": "MI",
    "minnesota": "MN",
    "mississippi": "MS",
    "missouri": "MO",
    "montana": "MT",
    "nebraska": "NE",
    "nevada": "NV",
    "new hampshire": "NH",
    "new jersey": "NJ",
    "new mexico": "NM",
    "new york": "NY",
    "north carolina": "NC",
    "north dakota": "ND",
    "ohio": "OH",
    "oklahoma": "OK",
    "oregon": "OR",
    "pennsylvania": "PA",
    "rhode island": "RI",
    "south carolina": "SC",
    "south dakota": "SD",
    "tennessee": "TN",
    "texas": "TX",
    "utah": "UT",
    "vermont": "VT",
    "virginia": "VA",
    "washington": "WA",
    "west virginia": "WV",
    "wisconsin": "WI",
    "wyoming": "WY",
    "district of columbia": "DC",
}

_STATE_ABBR_TO_NAME = {abbr: name.title() for name, abbr in _STATE_NAME_TO_ABBR.items()}


def _clean_str(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "0", "none", "unk", "unknown"}:
        return ""
    return text


def _clean_zip(value: object) -> str:
    text = _clean_str(value)
    if not text:
        return ""
    digits = re.sub(r"\D", "", text.split("-")[0].split(".")[0])
    return digits[:5] if len(digits) >= 5 else ""


def _http_json(url: str, *, headers: dict | None = None) -> dict:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.loads(response.read())


def _urban_from_geographies(geographies: dict) -> tuple[bool, str | None]:
    urban = geographies.get("Urban Areas", [])
    if urban:
        return True, str(urban[0].get("NAME") or "")
    return False, None


def _geocode_census_address(
    street: str,
    city: str,
    state: str,
    zipcode: str,
) -> dict:
    params: dict[str, str] = {
        "benchmark": "Public_AR_Current",
        "vintage": "Current_Current",
        "format": "json",
    }
    if street:
        params["street"] = street
    if city:
        params["city"] = city
    if state:
        params["state"] = state
    if zipcode:
        params["zip"] = zipcode
    if len(params) <= 3:
        return {"matched": False, "source": "census_address"}

    url = f"{_CENSUS_ADDRESS}?{urllib.parse.urlencode(params)}"
    try:
        data = _http_json(url)
    except Exception as exc:
        return {"matched": False, "source": "census_address", "error": str(exc)}

    matches = data.get("result", {}).get("addressMatches", [])
    if not matches:
        return {"matched": False, "source": "census_address"}

    geo = matches[0].get("geographies", {})
    is_urban, urban_name = _urban_from_geographies(geo)
    counties = geo.get("Counties", [{}])
    return {
        "matched": True,
        "source": "census_address",
        "is_urban": is_urban,
        "ruralurban": "Urban" if is_urban else "Rural",
        "urban_area_name": urban_name,
        "county": counties[0].get("NAME") if counties else None,
        "matched_address": matches[0].get("matchedAddress"),
    }


def _geocode_freeform(query: str, *, source: str) -> dict:
    params = urllib.parse.urlencode(
        {
            "q": query,
            "format": "json",
            "limit": 1,
            "countrycodes": "us",
        }
    )
    url = f"{_NOMINATIM}?{params}"
    try:
        results = _http_json(url, headers={"User-Agent": _USER_AGENT})
    except Exception as exc:
        return {"matched": False, "source": source, "error": str(exc)}

    if not results:
        return {"matched": False, "source": source}

    lat = float(results[0]["lat"])
    lon = float(results[0]["lon"])
    params = urllib.parse.urlencode(
        {
            "x": lon,
            "y": lat,
            "benchmark": "Public_AR_Current",
            "vintage": "Current_Current",
            "format": "json",
        }
    )
    try:
        data = _http_json(f"{_CENSUS_COORDS}?{params}")
    except Exception as exc:
        return {"matched": False, "source": source, "error": str(exc)}

    geo = data.get("result", {}).get("geographies", {})
    is_urban, urban_name = _urban_from_geographies(geo)
    counties = geo.get("Counties", [{}])
    return {
        "matched": True,
        "source": source,
        "is_urban": is_urban,
        "ruralurban": "Urban" if is_urban else "Rural",
        "urban_area_name": urban_name,
        "county": counties[0].get("NAME") if counties else None,
        "matched_address": results[0].get("display_name"),
    }


def _geocode_city_state(city: str, state: str) -> dict:
    city = _clean_str(city)
    state = _clean_str(state).upper()
    state_name = _STATE_ABBR_TO_NAME.get(state, state)

    queries: list[str] = []
    key = (city.lower(), state.lower())
    if key in _GEOCODE_QUERY_OVERRIDES:
        queries.extend(_GEOCODE_QUERY_OVERRIDES[key])
    if (city.lower(), "") in _GEOCODE_QUERY_OVERRIDES:
        queries.extend(_GEOCODE_QUERY_OVERRIDES[(city.lower(), "")])

    stripped = re.sub(r"\s+(Township|Borough|City)\b", "", city, flags=re.IGNORECASE).strip()
    for candidate in (city, stripped):
        if not candidate:
            continue
        queries.extend(
            [
                f"{candidate}, {state_name}, USA",
                f"{candidate}, {state}, USA",
            ]
        )

    seen: set[str] = set()
    for query in queries:
        if query in seen:
            continue
        seen.add(query)
        result = _geocode_freeform(query, source="census_coords")
        if result.get("matched"):
            return result

    return {"matched": False, "source": "nominatim_city"}


def _geocode_street_city_state(street: str, city: str, state: str) -> dict:
    state_name = _STATE_ABBR_TO_NAME.get(state.upper(), state)
    queries = [
        f"{street}, {city}, {state_name}, USA",
        f"{street}, {city}, {state}, USA",
    ]
    if city.lower() == "east harlem":
        queries.insert(0, f"East 125th Street, Manhattan, {state}, USA")
    for query in queries:
        result = _geocode_freeform(query, source="census_coords")
        if result.get("matched"):
            result["source"] = "census_coords_street"
            return result
    return {"matched": False, "source": "census_coords_street"}


def set_parent_lookup(df: pd.DataFrame, source_df: pd.DataFrame | None = None) -> None:
    """Map ir_incidentreportid -> address fields for parent-report inheritance."""
    global _PARENT_LOOKUP
    from cpsrms_parent_location import build_parent_location_lookup

    lookup_df = source_df if source_df is not None else df
    raw_lookup = build_parent_location_lookup(lookup_df)
    _PARENT_LOOKUP = {
        parent_id: {
            "ir_addressline1": parent.get("ir_addressline1", ""),
            "ir_cityname": parent.get("ir_cityname", ""),
            "ir_stateprovinceabbreviation": parent.get("ir_stateprovinceabbreviation", ""),
            "ir_zipcode": parent.get("ir_zipcode", ""),
        }
        for parent_id, parent in raw_lookup.items()
    }


def _normalize_city_state(city: str, state: str) -> tuple[str, str]:
    city = _clean_str(city)
    state = _clean_str(state).upper()
    if not city:
        return "", state
    if city.lower() in _INVALID_CITY_TOKENS:
        return "", state
    if city.lower().startswith("near "):
        city = city[5:].strip()
    typo = _CITY_TYPO_FIXES.get((city.lower(), state.lower()))
    if typo:
        return typo
    fixed = _CITY_FIXES.get((city.lower(), state.lower()))
    if fixed:
        return fixed
    return city, state


def _location_from_phone(phone: object) -> tuple[str, str]:
    digits = re.sub(r"\D", "", str(phone or ""))
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    if len(digits) < 10:
        return "", ""
    area = digits[:3]
    if area in _CANADIAN_AREA_CODES:
        return "", ""
    return _AREA_CODE_CITY.get(area, ("", ""))


def _location_from_text(text: object) -> list[tuple[str, str, str]]:
    """Return candidate (city, state, source_tag) tuples from free text."""
    raw = _clean_str(text)
    if not raw:
        return []

    found: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(city: str, state: str, tag: str) -> None:
        city, state = _normalize_city_state(city, state)
        if not city or not state:
            return
        if city.lower() in _FALSE_POSITIVE_CITY_PHRASES:
            return
        key = (city.lower(), state)
        if key in seen:
            return
        seen.add(key)
        found.append((city, state, tag))

    for match in re.finditer(
        r"\b([A-Z][A-Za-z .&'-]{2,50}),\s*([A-Z]{2})\b",
        raw,
    ):
        add(match.group(1).strip(), match.group(2).upper(), "text_city_st")

    for state_name, abbr in _STATE_NAME_TO_ABBR.items():
        county = re.search(
            rf"\b([A-Za-z .&'-]+(?:County|Parish))\b[^.\n]{{0,40}}\b{state_name}\b",
            raw,
            re.IGNORECASE,
        )
        if county:
            add(county.group(1).title(), abbr, "text_county")

        city_state = re.search(
            rf"\b([A-Za-z .'-]{{2,45}}),\s*{state_name}\b",
            raw,
            re.IGNORECASE,
        )
        if city_state:
            add(city_state.group(1).title(), abbr, "text_city_statename")

        in_state = re.search(
            rf"\b(?:in|near|at|from)\s+([A-Za-z .'-]{{2,45}})\s+{state_name}\b",
            raw,
            re.IGNORECASE,
        )
        if in_state:
            add(in_state.group(1).title(), abbr, "text_in_state")

    if re.search(r"\bEV Philly\b", raw, re.IGNORECASE):
        add("Philadelphia", "PA", "text_ev_philly")
    if re.search(r"\bPhiladelphia\b", raw, re.IGNORECASE):
        add("Philadelphia", "PA", "text_philadelphia")

    return found


def _location_candidates(row: pd.Series) -> list[dict]:
    """Ordered location candidates to try geocoding."""
    candidates: list[dict] = []
    seen: set[tuple] = set()

    def add(
        *,
        street: str = "",
        city: str = "",
        state: str = "",
        zipcode: str = "",
        source: str,
    ) -> None:
        city, state = _normalize_city_state(city, state)
        street = _clean_str(street)
        zipcode = _clean_zip(zipcode)
        if not city and not state and not zipcode and not street:
            return
        key = (street.lower(), city.lower(), state, zipcode)
        if key in seen:
            return
        seen.add(key)
        candidates.append(
            {
                "street": street,
                "city": city,
                "state": state,
                "zipcode": zipcode,
                "source": source,
            }
        )

    add(
        street=_clean_str(row.get("ir_addressline1")),
        city=_clean_str(row.get("ir_cityname")),
        state=_clean_str(row.get("ir_stateprovinceabbreviation")),
        zipcode=_clean_zip(row.get("ir_zipcode")),
        source="address_fields",
    )

    parent_id = row.get("ir_parentincidentreportid")
    if pd.notna(parent_id) and float(parent_id) in _PARENT_LOOKUP:
        parent = _PARENT_LOOKUP[float(parent_id)]
        add(
            street=parent.get("ir_addressline1", ""),
            city=parent.get("ir_cityname", ""),
            state=parent.get("ir_stateprovinceabbreviation", ""),
            zipcode=parent.get("ir_zipcode", ""),
            source="parent_report",
        )

    for field, tag in (
        ("ir_incidentnarrative", "narrative"),
        ("pp_productdescription", "product"),
        ("pp_rtlcompanyname", "retailer"),
        ("pp_mfgcompanyname", "manufacturer"),
    ):
        for city, state, subtag in _location_from_text(row.get(field)):
            add(city=city, state=state, source=f"{tag}_{subtag}")

    phone_city, phone_state = _location_from_phone(row.get("is_phonenumber"))
    if phone_city:
        add(city=phone_city, state=phone_state, source="phone_area_code")

    street = _clean_str(row.get("ir_addressline1"))
    city_only = _clean_str(row.get("ir_cityname"))
    state_only = _clean_str(row.get("ir_stateprovinceabbreviation")).upper()
    if city_only.lower() == "arlington" and not state_only and "new york" in street.lower():
        add(street=street, city="Arlington", state="VA", source="street_arlington_va")

    narr = _clean_str(row.get("ir_incidentnarrative"))
    if state_only == "NY" and _NYC_NARRATIVE_PATTERNS.search(narr):
        add(city="New York", state="NY", source="narrative_nyc")

    # zip with state from address fields
    base_state = state_only
    zipcode = _clean_zip(row.get("ir_zipcode"))
    if zipcode and base_state:
        add(city="", state=base_state, zipcode=zipcode, source="zip_state")

    return candidates


def _try_geocode_candidate(candidate: dict) -> dict | None:
    street = candidate.get("street", "")
    city = candidate.get("city", "")
    state = candidate.get("state", "")
    zipcode = candidate.get("zipcode", "")
    base_source = candidate.get("source", "unknown")

    if street and city and state:
        result = _geocode_street_city_state(street, city, state)
        if result.get("matched"):
            result["source"] = (
                "census_address"
                if base_source == "address_fields"
                else f"{base_source}_street"
            )
            return result
        result = _geocode_census_address(street, city, state, zipcode)
        if result.get("matched"):
            result["source"] = base_source if base_source == "address_fields" else f"{base_source}_address"
            return result

    if zipcode and state:
        result = _geocode_census_address("", city, state, zipcode)
        if result.get("matched"):
            result["source"] = f"{base_source}_zip"
            return result

    if city and state:
        result = _geocode_city_state(city, state)
        if result.get("matched"):
            result["source"] = base_source if base_source == "address_fields" else f"{base_source}_city"
            return result

    return None


def _location_from_narrative(text: object) -> tuple[str, str]:
    """Backward-compatible helper: first city/state from text."""
    found = _location_from_text(text)
    if found:
        city, state, _ = found[0]
        return city, state
    return "", ""


def classify_row(row: pd.Series) -> dict:
    locale = _clean_str(row.get("ir_localename"))
    if locale == "Farm/Ranch":
        return {
            "matched": True,
            "source": "locale_farm",
            "is_urban": False,
            "ruralurban": "Rural",
            "urban_area_name": None,
            "county": None,
            "matched_address": locale,
        }

    for candidate in _location_candidates(row):
        result = _try_geocode_candidate(candidate)
        if result:
            return result

    return {"matched": False, "source": "missing_location"}


def _nominatim_lookup(query: str) -> dict | None:
    params = urllib.parse.urlencode(
        {
            "q": query,
            "format": "json",
            "limit": 1,
            "countrycodes": "us",
        }
    )
    url = f"{_NOMINATIM}?{params}"
    try:
        results = _http_json(url, headers={"User-Agent": _USER_AGENT})
    except Exception:
        return None
    if not results:
        return None
    return {
        "latitude": float(results[0]["lat"]),
        "longitude": float(results[0]["lon"]),
        "display_name": results[0].get("display_name"),
    }


def resolve_coordinates(row: pd.Series) -> dict:
    """Return latitude/longitude for a row using the same location candidates as rural/urban."""
    for candidate in _location_candidates(row):
        city = candidate.get("city", "")
        state = candidate.get("state", "")
        street = candidate.get("street", "")
        state_name = _STATE_ABBR_TO_NAME.get(state.upper(), state)
        queries: list[str] = []
        if street and city and state:
            queries.append(f"{street}, {city}, {state_name}, USA")
        if city and state:
            queries.extend(
                [
                    f"{city}, {state_name}, USA",
                    f"{city}, {state}, USA",
                ]
            )
        seen: set[str] = set()
        for query in queries:
            if query in seen:
                continue
            seen.add(query)
            hit = _nominatim_lookup(query)
            if hit:
                return {
                    "matched": True,
                    "latitude": hit["latitude"],
                    "longitude": hit["longitude"],
                    "coord_source": candidate.get("source", "unknown"),
                    "matched_address": hit.get("display_name"),
                }
    return {"matched": False, "coord_source": "missing_location"}


def _to_output_fields(result: dict) -> dict:
    if not result.get("matched"):
        return {
            "ruralurban": pd.NA,
            "ruralurbannumber": pd.NA,
            "dummy_urban": pd.NA,
            "dummy_rural": pd.NA,
            "urban_area_name": pd.NA,
            "rural_urban_source": result.get("source"),
            "rural_urban_matched": 0,
        }

    is_urban = bool(result.get("is_urban"))
    return {
        "ruralurban": result.get("ruralurban"),
        "ruralurbannumber": 1 if is_urban else 3,
        "dummy_urban": int(is_urban),
        "dummy_rural": int(not is_urban),
        "urban_area_name": result.get("urban_area_name"),
        "rural_urban_source": result.get("source"),
        "rural_urban_matched": 1,
    }


def load_cache(path: Path = CACHE_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def save_cache(cache: pd.DataFrame, path: Path = CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cache.to_csv(path, index=False)


def refresh_cache_missing(
    df: pd.DataFrame,
    cache: pd.DataFrame,
    *,
    path: Path = CACHE_PATH,
    sleep_seconds: float = 1.05,
) -> pd.DataFrame:
    """Re-geocode only rows that are missing or previously unmatched."""
    set_parent_lookup(df)
    cache = cache.copy()
    missing_ids = set(
        cache.loc[cache["rural_urban_matched"].fillna(0) == 0, "ir_incidentreportnumber"]
    )
    todo = df[df["ir_incidentreportnumber"].isin(missing_ids)].copy()
    print(f"Retrying {len(todo)} previously unmatched rows...", flush=True)

    for count, (_, row) in enumerate(todo.iterrows(), start=1):
        report = row["ir_incidentreportnumber"]
        result = classify_row(row)
        entry = {"ir_incidentreportnumber": report, **_to_output_fields(result)}
        mask = cache["ir_incidentreportnumber"] == report
        for col, val in entry.items():
            cache.loc[mask, col] = val

        if result.get("source") not in {"locale_farm", "missing_location"} and any(
            token in str(result.get("source", ""))
            for token in ("city", "narrative", "product", "phone", "parent", "retailer", "zip", "text")
        ):
            time.sleep(sleep_seconds)
        elif result.get("matched"):
            time.sleep(0.1)

        if count % 10 == 0:
            print(f"  retried {count}/{len(todo)}", flush=True)
            save_cache(cache, path)

    save_cache(cache, path)
    return cache


def refresh_cache(
    df: pd.DataFrame,
    *,
    path: Path = CACHE_PATH,
    sleep_seconds: float = 1.05,
) -> pd.DataFrame:
    """Geocode every row via Census geography. Nominatim requires ~1 req/sec."""
    set_parent_lookup(df)
    rows: list[dict] = []

    for count, (_, row) in enumerate(df.iterrows(), start=1):
        report = row["ir_incidentreportnumber"]
        result = classify_row(row)
        entry = {"ir_incidentreportnumber": report, **_to_output_fields(result)}
        rows.append(entry)

        if result.get("source") not in {"locale_farm"} and any(
            token in str(result.get("source", ""))
            for token in ("city", "narrative", "product", "phone", "parent", "retailer", "zip", "text")
        ):
            time.sleep(sleep_seconds)
        elif result.get("source") in {"census_address", "address_fields", "address_fields_address"}:
            time.sleep(0.1)

        if count % 25 == 0:
            print(f"  geocoded {count}/{len(df)}", flush=True)
            save_cache(pd.DataFrame(rows), path)

    cache = pd.DataFrame(rows)
    save_cache(cache, path)
    return cache


def assign_rural_urban(
    df: pd.DataFrame,
    *,
    cache_path: Path = CACHE_PATH,
    refresh: bool = False,
) -> pd.DataFrame:
    out = df.copy()
    drop_cols = [
        c
        for c in out.columns
        if c
        in {
            "ruralurban",
            "ruralurbannumber",
            "dummy_urban",
            "dummy_rural",
            "urban_area_name",
            "rural_urban_source",
            "rural_urban_matched",
        }
    ]
    if drop_cols:
        out = out.drop(columns=drop_cols)

    if refresh or not cache_path.exists():
        cache = refresh_cache(out, path=cache_path)
    else:
        cache = load_cache(cache_path)
        missing = set(out["ir_incidentreportnumber"]) - set(cache["ir_incidentreportnumber"])
        if missing:
            subset = out[out["ir_incidentreportnumber"].isin(missing)]
            new_cache = refresh_cache(subset, path=cache_path)
            cache = pd.concat([cache, new_cache], ignore_index=True).drop_duplicates(
                "ir_incidentreportnumber", keep="last"
            )
            save_cache(cache, cache_path)

    out = out.merge(cache, on="ir_incidentreportnumber", how="left")
    return out
