"""Treat missing / unknown values as blank cells in modeling exports."""

from __future__ import annotations

import numpy as np
import pandas as pd

UNKNOWN_NUMERIC = (-1,)


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def clean_unknown_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Replace sentinel unknown codes with blank (NaN) in key fields."""
    out = df.copy()

    if "pv_ageyears" in out.columns:
        age = _to_numeric(out["pv_ageyears"])
        age = age.replace(list(UNKNOWN_NUMERIC), np.nan)
        out["pv_ageyears"] = age

    if "pv_genderid" in out.columns:
        gender = _to_numeric(out["pv_genderid"])
        gender = gender.replace(list(UNKNOWN_NUMERIC), np.nan)
        out.loc[~gender.isin([1, 2]), "pv_genderid"] = np.nan

    if "iv_raceid" in out.columns:
        race = _to_numeric(out["iv_raceid"])
        race = race.replace(list(UNKNOWN_NUMERIC), np.nan)
        out["iv_raceid"] = race

    if "age_group_number" in out.columns:
        group_num = _to_numeric(out["age_group_number"])
        out.loc[group_num.isin(UNKNOWN_NUMERIC), "age_group_number"] = np.nan

    return out


def blank_int_dummy(mask: pd.Series, *, true_when: pd.Series | None = None) -> pd.Series:
    """0/1 dummy with blank cells when the source value is unknown / not applicable."""
    out = pd.Series(pd.NA, index=mask.index, dtype="Int64")
    if true_when is None:
        out.loc[mask] = 1
    else:
        out.loc[mask] = true_when.loc[mask].astype(int)
    return out
