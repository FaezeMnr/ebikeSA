"""
Infer road surface condition (dry / wet / snow / ice) from historical weather.

Uses Open-Meteo archive data at the incident location and date. Because CPSRMS
incident timestamps are date-only, classifications are daily proxies, not
hourly pavement observations.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from datetime import timedelta
from pathlib import Path

import pandas as pd

from cpsrms_rural_urban import resolve_coordinates, set_parent_lookup

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "Data" / "cpsrms_weather_cache.csv"

_OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
_USER_AGENT = "ZichaoCPSRMSResearch/1.0 (academic injury study)"

_INDOOR_LOCALES = {
    "home/apartment/condominium",
    "mobile/manufactured home",
}

_ROAD_CONDITION_NUMBER = {
    "Dry": 1,
    "Wet": 2,
    "Snow": 3,
    "Ice": 4,
}

# Daily thresholds (inches of water equivalent / snow).
_SNOW_INCH = 0.1
# Wet roads need meaningful rain spread over enough of the day; a short shower
# often dries quickly on pavement (especially without an incident time).
_WET_RAIN_INCH = 0.1
_HEAVY_DAILY_RAIN_INCH = 0.2
_HOURLY_RAIN_INCH = 0.004  # ~0.1 mm in an hour counts as a wet hour
_MIN_WET_HOURS = 3
# Warm, sunny conditions dry pavement quickly after rain ends.
_HOT_DRY_F = 70.0
_VERY_HOT_DRY_F = 78.0
_SUNNY_HOUR_SECONDS = 1800.0  # at least 30 minutes of sun in an hour
_SUNNY_DAY_HOURS = 6.0
_MIN_WARM_DRY_HOURS_AFTER_RAIN = 3
# Overcast hours after rain keep pavement damp longer than sunny breaks do.
_CLOUDY_HOUR_MAX_SUN_SECONDS = 600.0  # under 10 minutes of sun counts as cloudy
_MIN_CLOUDY_HOURS_AFTER_RAIN = 2
# Freezing conditions: smaller moisture amounts can still create ice.
_ICE_PRECIP_INCH = 0.01
# Cool/overcast days: light rain may linger on the surface.
_COOL_DAY_F = 55.0
_FREEZE_F = 32.0
_PRIOR_SNOW_DAYS = 3


def _http_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=45) as response:
        return json.loads(response.read())


def _is_indoor(row: pd.Series) -> bool:
    locale = str(row.get("ir_localename") or "").strip().lower()
    return locale in _INDOOR_LOCALES


def _classify_from_daily(
    *,
    rain_in: float,
    snow_in: float,
    precip_in: float,
    temp_min_f: float,
    temp_max_f: float,
    snow_prior_in: float,
    wet_hours: int = 0,
    sunshine_hours: float = 0.0,
    warm_dry_hours_after_rain: int = 0,
    cloudy_hours_after_rain: int = 0,
) -> str:
    if snow_in >= _SNOW_INCH:
        return "Snow"
    if temp_min_f <= _FREEZE_F and (
        snow_prior_in >= _SNOW_INCH
        or precip_in >= _ICE_PRECIP_INCH
    ):
        return "Ice"

    heavy_rain = rain_in >= _HEAVY_DAILY_RAIN_INCH or precip_in >= _HEAVY_DAILY_RAIN_INCH
    sustained_rain = wet_hours >= _MIN_WET_HOURS
    moderate_rain = rain_in >= _WET_RAIN_INCH or precip_in >= _WET_RAIN_INCH
    hot_day = temp_max_f >= _HOT_DRY_F
    very_hot_day = temp_max_f >= _VERY_HOT_DRY_F
    sunny_day = sunshine_hours >= _SUNNY_DAY_HOURS
    dried_after_rain = warm_dry_hours_after_rain >= _MIN_WARM_DRY_HOURS_AFTER_RAIN
    stayed_cloudy_after_rain = cloudy_hours_after_rain >= _MIN_CLOUDY_HOURS_AFTER_RAIN
    had_rain = wet_hours >= 1 or rain_in >= _ICE_PRECIP_INCH

    would_wet = heavy_rain or (sustained_rain and moderate_rain)
    if (
        not would_wet
        and sustained_rain
        and rain_in >= _ICE_PRECIP_INCH
        and temp_max_f <= _COOL_DAY_F
        and snow_in < _SNOW_INCH
    ):
        would_wet = True

    if not would_wet:
        # Cloudy skies after rain slow drying even when totals are modest.
        if (
            had_rain
            and moderate_rain
            and stayed_cloudy_after_rain
            and not dried_after_rain
            and not heavy_rain
        ):
            return "Wet"
        return "Dry"

    # Sunny and warm after rain dries pavement; cloudy afterward keeps it wet.
    if not heavy_rain:
        if dried_after_rain and hot_day:
            return "Dry"
        if stayed_cloudy_after_rain and not dried_after_rain:
            return "Wet"
        if very_hot_day and sunny_day and wet_hours <= 5:
            return "Dry"
        if hot_day and sunny_day and wet_hours < _MIN_WET_HOURS:
            return "Dry"

    return "Wet"


def _hourly_day_stats(hourly: dict, day_key: str) -> dict:
    times = hourly.get("time") or []
    rains = hourly.get("rain") or []
    temps = hourly.get("temperature_2m") or []
    suns = hourly.get("sunshine_duration") or []

    day_indices = [idx for idx, stamp in enumerate(times) if str(stamp).startswith(day_key)]
    wet_hours = 0
    last_rain_idx = None
    sunshine_seconds = 0.0

    for idx in day_indices:
        rain = float(rains[idx] or 0) if idx < len(rains) else 0.0
        sun = float(suns[idx] or 0) if idx < len(suns) else 0.0
        sunshine_seconds += sun
        if rain >= _HOURLY_RAIN_INCH:
            wet_hours += 1
            last_rain_idx = idx

    warm_dry_after = 0
    cloudy_after = 0
    if last_rain_idx is not None:
        for idx in day_indices:
            if idx <= last_rain_idx:
                continue
            temp = float(temps[idx] or 0) if idx < len(temps) else 0.0
            sun = float(suns[idx] or 0) if idx < len(suns) else 0.0
            if temp >= _HOT_DRY_F and sun >= _SUNNY_HOUR_SECONDS:
                warm_dry_after += 1
            if sun < _CLOUDY_HOUR_MAX_SUN_SECONDS:
                cloudy_after += 1

    return {
        "wet_hours": wet_hours,
        "sunshine_hours": sunshine_seconds / 3600.0,
        "warm_dry_hours_after_rain": warm_dry_after,
        "cloudy_hours_after_rain": cloudy_after,
    }


def _wet_hours_on_day(hourly: dict, day_key: str) -> int:
    return int(_hourly_day_stats(hourly, day_key)["wet_hours"])


def _fetch_open_meteo(
    latitude: float,
    longitude: float,
    incident_date: pd.Timestamp,
) -> dict | None:
    start = (incident_date - timedelta(days=_PRIOR_SNOW_DAYS)).strftime("%Y-%m-%d")
    end = incident_date.strftime("%Y-%m-%d")
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start,
        "end_date": end,
        "daily": "precipitation_sum,rain_sum,snowfall_sum,temperature_2m_min,temperature_2m_max",
        "hourly": "rain,temperature_2m,sunshine_duration",
        "temperature_unit": "fahrenheit",
        "precipitation_unit": "inch",
        "timezone": "auto",
    }
    url = f"{_OPEN_METEO_ARCHIVE}?{urllib.parse.urlencode(params)}"
    try:
        data = _http_json(url)
    except Exception as exc:
        return {"error": str(exc)}

    daily = data.get("daily") or {}
    times = daily.get("time") or []
    if not times:
        return None

    by_date = {
        day: idx
        for idx, day in enumerate(times)
    }
    day_key = incident_date.strftime("%Y-%m-%d")
    if day_key not in by_date:
        return None

    idx = by_date[day_key]
    rain = float((daily.get("rain_sum") or [0])[idx] or 0)
    snow = float((daily.get("snowfall_sum") or [0])[idx] or 0)
    precip = float((daily.get("precipitation_sum") or [0])[idx] or 0)
    tmin = float((daily.get("temperature_2m_min") or [0])[idx] or 0)
    tmax = float((daily.get("temperature_2m_max") or [0])[idx] or 0)

    prior_snow = 0.0
    for offset in range(1, _PRIOR_SNOW_DAYS + 1):
        prior_day = (incident_date - timedelta(days=offset)).strftime("%Y-%m-%d")
        if prior_day in by_date:
            prior_snow += float((daily.get("snowfall_sum") or [0])[by_date[prior_day]] or 0)

    hourly_stats = _hourly_day_stats(data.get("hourly") or {}, day_key)

    return {
        "incident_date": day_key,
        "rain_in": rain,
        "snow_in": snow,
        "precip_in": precip,
        "temp_min_f": tmin,
        "temp_max_f": tmax,
        "snow_prior_in": prior_snow,
        "wet_hours": hourly_stats["wet_hours"],
        "sunshine_hours": hourly_stats["sunshine_hours"],
        "warm_dry_hours_after_rain": hourly_stats["warm_dry_hours_after_rain"],
        "cloudy_hours_after_rain": hourly_stats["cloudy_hours_after_rain"],
    }


def classify_row(row: pd.Series) -> dict:
    if _is_indoor(row):
        return {
            "matched": True,
            "weather_source": "indoor_na",
            "road_condition_weather": "Not applicable",
            "road_condition_number": pd.NA,
            "latitude": pd.NA,
            "longitude": pd.NA,
            "coord_source": pd.NA,
        }

    incident_date = pd.to_datetime(row.get("ir_incidentdate"), errors="coerce")
    if pd.isna(incident_date):
        return {
            "matched": False,
            "weather_source": "missing_date",
            "road_condition_weather": pd.NA,
            "road_condition_number": pd.NA,
            "latitude": pd.NA,
            "longitude": pd.NA,
            "coord_source": pd.NA,
        }

    coords = resolve_coordinates(row)
    if not coords.get("matched"):
        return {
            "matched": False,
            "weather_source": "missing_location",
            "road_condition_weather": pd.NA,
            "road_condition_number": pd.NA,
            "latitude": pd.NA,
            "longitude": pd.NA,
            "coord_source": coords.get("coord_source"),
        }

    weather = _fetch_open_meteo(
        coords["latitude"],
        coords["longitude"],
        incident_date.normalize(),
    )
    if not weather or weather.get("error"):
        return {
            "matched": False,
            "weather_source": "open_meteo_error",
            "road_condition_weather": pd.NA,
            "road_condition_number": pd.NA,
            "latitude": coords["latitude"],
            "longitude": coords["longitude"],
            "coord_source": coords.get("coord_source"),
            "weather_error": weather.get("error") if weather else "no_data",
        }

    condition = _classify_from_daily(
        rain_in=weather["rain_in"],
        snow_in=weather["snow_in"],
        precip_in=weather["precip_in"],
        temp_min_f=weather["temp_min_f"],
        temp_max_f=weather["temp_max_f"],
        snow_prior_in=weather["snow_prior_in"],
        wet_hours=int(weather.get("wet_hours") or 0),
        sunshine_hours=float(weather.get("sunshine_hours") or 0),
        warm_dry_hours_after_rain=int(weather.get("warm_dry_hours_after_rain") or 0),
        cloudy_hours_after_rain=int(weather.get("cloudy_hours_after_rain") or 0),
    )
    return {
        "matched": True,
        "weather_source": "open_meteo",
        "road_condition_weather": condition,
        "road_condition_number": _ROAD_CONDITION_NUMBER[condition],
        "latitude": coords["latitude"],
        "longitude": coords["longitude"],
        "coord_source": coords.get("coord_source"),
        **weather,
    }


def _to_cache_row(report: str, result: dict) -> dict:
    return {
        "ir_incidentreportnumber": report,
        "latitude": result.get("latitude"),
        "longitude": result.get("longitude"),
        "coord_source": result.get("coord_source"),
        "rain_in": result.get("rain_in"),
        "snow_in": result.get("snow_in"),
        "precip_in": result.get("precip_in"),
        "temp_min_f": result.get("temp_min_f"),
        "temp_max_f": result.get("temp_max_f"),
        "snow_prior_in": result.get("snow_prior_in"),
        "wet_hours": result.get("wet_hours"),
        "sunshine_hours": result.get("sunshine_hours"),
        "warm_dry_hours_after_rain": result.get("warm_dry_hours_after_rain"),
        "cloudy_hours_after_rain": result.get("cloudy_hours_after_rain"),
        "incident_date": result.get("incident_date"),
        "road_condition_weather": result.get("road_condition_weather"),
        "road_condition_number": result.get("road_condition_number"),
        "weather_source": result.get("weather_source"),
        "weather_matched": int(bool(result.get("matched"))),
    }


def load_cache(path: Path = CACHE_PATH) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def save_cache(cache: pd.DataFrame, path: Path = CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cache.to_csv(path, index=False)


def refresh_cache(
    df: pd.DataFrame,
    *,
    path: Path = CACHE_PATH,
    sleep_seconds: float = 0.25,
) -> pd.DataFrame:
    """Fetch weather for every row (Open-Meteo + Nominatim for coordinates)."""
    set_parent_lookup(df)
    rows: list[dict] = []

    for count, (_, row) in enumerate(df.iterrows(), start=1):
        report = row["ir_incidentreportnumber"]
        result = classify_row(row)
        rows.append(_to_cache_row(report, result))

        if result.get("weather_source") == "open_meteo":
            time.sleep(sleep_seconds)
        elif result.get("coord_source") not in {None, "missing_location"}:
            time.sleep(1.05)

        if count % 25 == 0:
            print(f"  weather {count}/{len(df)}", flush=True)
            save_cache(pd.DataFrame(rows), path)

    cache = pd.DataFrame(rows)
    save_cache(cache, path)
    return cache


def refresh_cache_missing(
    df: pd.DataFrame,
    cache: pd.DataFrame,
    *,
    path: Path = CACHE_PATH,
    sleep_seconds: float = 0.25,
) -> pd.DataFrame:
    set_parent_lookup(df)
    cache = cache.copy()
    missing_ids = set(
        cache.loc[cache["weather_matched"].fillna(0) == 0, "ir_incidentreportnumber"]
    )
    todo = df[df["ir_incidentreportnumber"].isin(missing_ids)].copy()
    print(f"Retrying weather for {len(todo)} rows...", flush=True)

    for count, (_, row) in enumerate(todo.iterrows(), start=1):
        report = row["ir_incidentreportnumber"]
        result = classify_row(row)
        entry = _to_cache_row(report, result)
        mask = cache["ir_incidentreportnumber"] == report
        if mask.any():
            for col, val in entry.items():
                cache.loc[mask, col] = val
        else:
            cache = pd.concat([cache, pd.DataFrame([entry])], ignore_index=True)

        if result.get("weather_source") == "open_meteo":
            time.sleep(sleep_seconds)
        elif result.get("coord_source") not in {None, "missing_location"}:
            time.sleep(1.05)

        if count % 10 == 0:
            print(f"  retried {count}/{len(todo)}", flush=True)
            save_cache(cache, path)

    save_cache(cache, path)
    return cache


def refresh_cache_reclassify(
    df: pd.DataFrame,
    cache: pd.DataFrame,
    *,
    path: Path = CACHE_PATH,
    sleep_seconds: float = 0.25,
) -> pd.DataFrame:
    """Re-fetch hourly weather and reclassify rows previously tagged open_meteo."""
    set_parent_lookup(df)
    cache = cache.copy()
    by_report = df.set_index("ir_incidentreportnumber", drop=False)
    mask = cache["weather_source"] == "open_meteo"
    todo = cache.loc[mask, "ir_incidentreportnumber"].tolist()
    print(f"Reclassifying {len(todo)} open_meteo rows with hourly rain...", flush=True)

    for count, report in enumerate(todo, start=1):
        if report not in by_report.index:
            continue
        row = by_report.loc[report]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        incident_date = pd.to_datetime(row.get("ir_incidentdate"), errors="coerce")
        lat = cache.loc[cache["ir_incidentreportnumber"] == report, "latitude"].iloc[0]
        lon = cache.loc[cache["ir_incidentreportnumber"] == report, "longitude"].iloc[0]
        if pd.isna(incident_date) or pd.isna(lat) or pd.isna(lon):
            continue

        weather = _fetch_open_meteo(float(lat), float(lon), incident_date.normalize())
        if not weather or weather.get("error"):
            continue

        condition = _classify_from_daily(
            rain_in=weather["rain_in"],
            snow_in=weather["snow_in"],
            precip_in=weather["precip_in"],
            temp_min_f=weather["temp_min_f"],
            temp_max_f=weather["temp_max_f"],
            snow_prior_in=weather["snow_prior_in"],
            wet_hours=int(weather.get("wet_hours") or 0),
            sunshine_hours=float(weather.get("sunshine_hours") or 0),
            warm_dry_hours_after_rain=int(weather.get("warm_dry_hours_after_rain") or 0),
            cloudy_hours_after_rain=int(weather.get("cloudy_hours_after_rain") or 0),
        )
        row_mask = cache["ir_incidentreportnumber"] == report
        updates = {
            **weather,
            "road_condition_weather": condition,
            "road_condition_number": _ROAD_CONDITION_NUMBER[condition],
        }
        for col, val in updates.items():
            if col not in cache.columns:
                cache[col] = pd.NA
            cache.loc[row_mask, col] = val

        time.sleep(sleep_seconds)
        if count % 25 == 0:
            print(f"  reclassified {count}/{len(todo)}", flush=True)
            save_cache(cache, path)

    save_cache(cache, path)
    return cache


def assign_road_condition_weather(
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
            "road_condition_weather",
            "roadconditionclass",
            "road_condition_number",
            "latitude",
            "longitude",
            "coord_source",
            "rain_in",
            "snow_in",
            "precip_in",
            "temp_min_f",
            "temp_max_f",
            "snow_prior_in",
            "wet_hours",
            "sunshine_hours",
            "warm_dry_hours_after_rain",
            "cloudy_hours_after_rain",
            "incident_date",
            "weather_source",
            "weather_matched",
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
    # Harmonize with legacy modeling name used in Biogeme scripts.
    out["roadconditionclass"] = out["road_condition_number"]
    return out
