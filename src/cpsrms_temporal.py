"""
Derive season and weekday/weekend from CPSRMS incident dates.
"""

from __future__ import annotations

import pandas as pd

_SEASON_BY_MONTH = {
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
    12: "Winter",
    1: "Winter",
    2: "Winter",
}


def assign_season_day(df: pd.DataFrame, *, date_col: str = "ir_incidentdate") -> pd.DataFrame:
    """Add season and weekday/weekend columns from the incident date."""
    out = df.copy()
    dates = pd.to_datetime(out[date_col], errors="coerce")
    month = dates.dt.month
    dow = dates.dt.dayofweek  # Monday=0, Sunday=6

    out["season"] = month.map(_SEASON_BY_MONTH)
    out["day_of_week"] = pd.Series(pd.NA, index=out.index, dtype="object")
    out.loc[dow.notna() & dow.isin([5, 6]), "day_of_week"] = "Weekend"
    out.loc[dow.notna() & ~dow.isin([5, 6]), "day_of_week"] = "Weekday"
    out["dummy_weekend"] = (out["day_of_week"] == "Weekend").astype("Int64")

    return out
