#!/usr/bin/env python3
"""Refresh rural/urban cache for CPSRMS rows (Census geocoder only)."""

from __future__ import annotations

import argparse

from build_cpsrms_from_original import (
    DUPLICATE_REPORT_DROPS,
    filter_cpsrms,
    load_original_cpsrms,
)
from cpsrms_parent_child import enrich_parent_child
from cpsrms_rural_urban import CACHE_PATH, load_cache, refresh_cache, refresh_cache_missing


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
        help="Delete existing cache and geocode every row from scratch",
    )
    parser.add_argument(
        "--retry-missing",
        action="store_true",
        help="Re-geocode only rows still unmatched in the cache",
    )
    args = parser.parse_args()

    if args.force and CACHE_PATH.exists():
        CACHE_PATH.unlink()

    df = _filtered_rows()
    if args.retry_missing and CACHE_PATH.exists():
        cache = load_cache(CACHE_PATH)
        print(f"Retrying unmatched rural/urban for up to {len(df)} rows...")
        cache = refresh_cache_missing(df, cache, path=CACHE_PATH)
    else:
        print(f"Geocoding rural/urban for {len(df)} rows (Census only, no legacy file)...")
        cache = refresh_cache(df, path=CACHE_PATH)
    print(f"Saved cache: {CACHE_PATH}")
    print(cache["ruralurban"].value_counts(dropna=False).to_string())
    print(f"Matched: {int(cache['rural_urban_matched'].fillna(0).sum())} / {len(cache)}")
    if "rural_urban_source" in cache.columns:
        print("\nBy source:")
        print(cache["rural_urban_source"].value_counts().to_string())


if __name__ == "__main__":
    main()
