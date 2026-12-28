"""Weather enrichment for NEISS using hospital-proxy coordinates."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from cpsrms_weather import (
    _ROAD_CONDITION_NUMBER,
    _classify_from_daily,
    _fetch_open_meteo,
    _to_cache_row,
    load_cache,
    save_cache,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "Data" / "neiss_weather_cache.csv"


def _classify_neiss_row(row: pd.Series) -> dict:
    incident_date = pd.to_datetime(row.get("ir_incidentdate"), errors="coerce")
    lat = row.get("latitude")
    lon = row.get("longitude")
    if pd.isna(incident_date):
        return {
            "matched": False,
            "weather_source": "missing_date",
            "road_condition_weather": pd.NA,
            "road_condition_number": pd.NA,
        }
    if pd.isna(lat) or pd.isna(lon):
        return {
            "matched": False,
            "weather_source": "missing_location",
            "road_condition_weather": pd.NA,
            "road_condition_number": pd.NA,
            "latitude": pd.NA,
            "longitude": pd.NA,
            "coord_source": "missing_hospital_coords",
        }

    weather = _fetch_open_meteo(float(lat), float(lon), incident_date.normalize())
    if not weather or weather.get("error"):
        return {
            "matched": False,
            "weather_source": "open_meteo_error",
            "road_condition_weather": pd.NA,
            "road_condition_number": pd.NA,
            "latitude": lat,
            "longitude": lon,
            "coord_source": "hospital_city_proxy",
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
        "latitude": lat,
        "longitude": lon,
        "coord_source": "hospital_city_proxy",
        **weather,
    }


def refresh_cache(
    df: pd.DataFrame,
    *,
    path: Path = CACHE_PATH,
    sleep_seconds: float = 0.25,
    existing_cache: pd.DataFrame | None = None,
) -> pd.DataFrame:
    cache = existing_cache.copy() if existing_cache is not None else pd.DataFrame()
    if not cache.empty:
        cache["ir_incidentreportnumber"] = cache["ir_incidentreportnumber"].astype(str)

    rows: list[dict] = []
    for count, (_, row) in enumerate(df.iterrows(), start=1):
        report = str(row["ir_incidentreportnumber"])
        result = _classify_neiss_row(row)
        entry = _to_cache_row(report, result)
        rows.append(entry)
        if not cache.empty:
            mask = cache["ir_incidentreportnumber"] == report
            if mask.any():
                for col, val in entry.items():
                    cache.loc[mask, col] = val
            else:
                cache = pd.concat([cache, pd.DataFrame([entry])], ignore_index=True)
        if result.get("weather_source") == "open_meteo":
            time.sleep(sleep_seconds)
        if count % 25 == 0:
            print(f"  neiss weather {count}/{len(df)}", flush=True)
            save_cache(cache if not cache.empty else pd.DataFrame(rows), path)

    new_cache = pd.DataFrame(rows)
    if cache.empty:
        cache = new_cache
    save_cache(cache, path)
    return new_cache if existing_cache is None else cache


def assign_neiss_weather(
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
            "road_condition_number",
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
        cache["ir_incidentreportnumber"] = cache["ir_incidentreportnumber"].astype(str)
        out["ir_incidentreportnumber"] = out["ir_incidentreportnumber"].astype(str)
        missing = set(out["ir_incidentreportnumber"]) - set(cache["ir_incidentreportnumber"])
        stale_sources = {"missing_location", "missing_date", "open_meteo_error"}
        stale = set(
            cache.loc[cache["weather_source"].isin(stale_sources), "ir_incidentreportnumber"]
        )
        has_coords = out["latitude"].notna() & out["longitude"].notna()
        retry = set(out.loc[has_coords, "ir_incidentreportnumber"]) & stale
        to_fetch = missing | retry
        if to_fetch:
            subset = out[out["ir_incidentreportnumber"].isin(to_fetch)]
            cache = refresh_cache(subset, path=cache_path, existing_cache=cache)
            save_cache(cache, cache_path)

    out["ir_incidentreportnumber"] = out["ir_incidentreportnumber"].astype(str)
    cache["ir_incidentreportnumber"] = cache["ir_incidentreportnumber"].astype(str)
    out = out.merge(cache, on="ir_incidentreportnumber", how="left", suffixes=("", "_wx"))
    if "latitude_wx" in out.columns:
        out["latitude"] = out["latitude"].fillna(out["latitude_wx"])
        out["longitude"] = out["longitude"].fillna(out["longitude_wx"])
        out = out.drop(columns=[c for c in out.columns if c.endswith("_wx")])
    return out
