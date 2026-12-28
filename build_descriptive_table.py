#!/usr/bin/env python3
"""Variable descriptions and descriptive statistics by data source (age in years, not log)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from prepare_combined_data import build_combined

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "Results"

# Variables in the harmonized combined dataset (see prepare_combined_data.py)
VAR_META: list[dict] = [
    {
        "variable": "severity_level",
        "description": "Injury severity level (ordered outcome)",
        "type": "ordinal outcome",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "dummy_female",
        "description": "Female rider (=1); male (=0); blank if unknown",
        "type": "binary",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "pv_ageyears",
        "description": "Rider age in years",
        "type": "continuous",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "dummy_age_under18",
        "description": "Age under 18 (reference: 25–44)",
        "type": "binary",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "dummy_age_18_24",
        "description": "Age 18–24 (reference: 25–44)",
        "type": "binary",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "dummy_age_45_59",
        "description": "Age 45–59 (reference: 25–44)",
        "type": "binary",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "dummy_age_above59",
        "description": "Age 60+ (reference: 25–44)",
        "type": "binary",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "human_related",
        "description": "Human-related contributing factor (=1)",
        "type": "binary",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "equipment_related",
        "description": "Equipment-related contributing factor (=1)",
        "type": "binary",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "both_related",
        "description": "Both human- and equipment-related factors (=1)",
        "type": "binary",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "bikedummy",
        "description": "Conventional bicycle (=1)",
        "type": "binary",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "ebikedummy",
        "description": "Electric bicycle (=1)",
        "type": "binary",
        "neiss": True,
        "cpsrms": True,
    },
    {
        "variable": "street_highway_dummy",
        "description": "Incident at street or highway (NEISS)",
        "type": "binary",
        "neiss": True,
        "cpsrms": False,
    },
    {
        "variable": "home_dummy",
        "description": "Incident at home (NEISS)",
        "type": "binary",
        "neiss": True,
        "cpsrms": False,
    },
    {
        "variable": "recreation_sport_dummy",
        "description": "Incident at recreation or sport location (NEISS)",
        "type": "binary",
        "neiss": True,
        "cpsrms": False,
    },
]


def _fmt_continuous(s: pd.Series) -> str:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return "—"
    return f"Mean {s.mean():.1f}, SD {s.std():.1f} (min {s.min():.0f}, max {s.max():.0f})"


def _fmt_binary(s: pd.Series) -> str:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return "—"
    n = len(s)
    n1 = int(s.sum())
    return f"{100.0 * n1 / n:.1f}% (n = {n1})"


def _fmt_severity(s: pd.Series, n_levels: int) -> str:
    s = pd.to_numeric(s, errors="coerce").dropna().astype(int)
    if s.empty:
        return "—"
    parts = []
    for lev in range(1, n_levels + 1):
        c = int((s == lev).sum())
        parts.append(f"Level {lev}: {100.0 * c / len(s):.1f}% (n = {c})")
    return "; ".join(parts)


def _fmt_categorical(s: pd.Series) -> str:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return "—"
    vc = s.value_counts().sort_index()
    parts = [f"Code {int(k)}: {100.0 * v / len(s):.1f}% (n = {int(v)})" for k, v in vc.items()]
    return "; ".join(parts)


def _describe_col(df: pd.DataFrame, col: str, meta: dict) -> str:
    if col not in df.columns:
        return "—"
    s = df[col]
    if col == "severity_level":
        n_lev = int(df["n_severity_levels"].iloc[0])
        return _fmt_severity(s, n_lev)
    if meta["type"] == "continuous":
        return _fmt_continuous(s)
    if meta["type"] == "binary":
        return _fmt_binary(s)
    return _fmt_categorical(s)


def build_table(df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = build_combined()
    neiss = df[df["dataset_origin"] == "NEISS"]
    cpsrms = df[df["dataset_origin"] == "CPSRMS"]

    rows: list[dict] = [
        {
            "Variable": "Sample size",
            "Description": "Number of crash records",
            "In NEISS": "Yes",
            "In CPSRMS": "Yes",
            "NEISS": f"n = {len(neiss)}",
            "CPSRMS": f"n = {len(cpsrms)}",
        },
        {
            "Variable": "Severity levels",
            "Description": "Number of ordered severity categories",
            "In NEISS": "Yes",
            "In CPSRMS": "Yes",
            "NEISS": "3 levels",
            "CPSRMS": "3 levels (Scheme A collapse from 7 police codes)",
        },
    ]

    for meta in VAR_META:
        col = meta["variable"]
        rows.append(
            {
                "Variable": col,
                "Description": meta["description"],
                "In NEISS": "Yes" if meta["neiss"] else "—",
                "In CPSRMS": "Yes" if meta["cpsrms"] else "—",
                "NEISS": _describe_col(neiss, col, meta) if meta["neiss"] else "—",
                "CPSRMS": _describe_col(cpsrms, col, meta) if meta["cpsrms"] else "—",
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = build_table()
    out = RESULTS / "variable_descriptive_table.csv"
    table.to_csv(out, index=False)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
