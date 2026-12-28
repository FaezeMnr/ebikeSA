#!/usr/bin/env python3
"""Refresh weather-based road condition cache for CPSRMS rows (Open-Meteo)."""

from __future__ import annotations

import argparse

from build_cpsrms_from_original import (
    DUPLICATE_REPORT_DROPS,
    filter_cpsrms,
    load_original_cpsrms,
)
from cpsrms_parent_child import enrich_parent_child
from cpsrms_weather import CACHE_PATH, load_cache, refresh_cache, refresh_cache_missing, refresh_cache_reclassify


def _filtered_rows():
    raw = load_original_cpsrms()
    df = filter_cpsrms(raw, with_enrichments=False)
    df = df.loc[df["complaint_only"] == 0].copy()
    df = df.loc[~df["ir_incidentreportnumber"].isin(DUPLICATE_REPORT_DROPS)].copy()
    return enrich_parent_child(df, raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing cache and fetch weather for every row",
    )
    parser.add_argument(
        "--retry-missing",
        action="store_true",
        help="Re-fetch only rows still unmatched in the cache",
    )
    parser.add_argument(
        "--reclassify",
        action="store_true",
        help="Re-fetch hourly rain and reclassify existing open_meteo rows",
    )
    args = parser.parse_args()

    if args.force and CACHE_PATH.exists():
        CACHE_PATH.unlink()

    df = _filtered_rows()
    if args.reclassify and CACHE_PATH.exists():
        cache = load_cache(CACHE_PATH)
        print(f"Reclassifying weather for open_meteo rows...")
        cache = refresh_cache_reclassify(df, cache, path=CACHE_PATH)
    elif args.retry_missing and CACHE_PATH.exists():
        cache = load_cache(CACHE_PATH)
        print(f"Retrying missing weather for up to {len(df)} rows...")
        cache = refresh_cache_missing(df, cache, path=CACHE_PATH)
    else:
        print(f"Fetching weather road conditions for {len(df)} rows...")
        cache = refresh_cache(df, path=CACHE_PATH)

    print(f"Saved cache: {CACHE_PATH}")
    print(cache["road_condition_weather"].value_counts(dropna=False).to_string())
    print(f"Matched: {int(cache['weather_matched'].fillna(0).sum())} / {len(cache)}")
    if "weather_source" in cache.columns:
        print("\nBy source:")
        print(cache["weather_source"].value_counts().to_string())


if __name__ == "__main__":
    main()
