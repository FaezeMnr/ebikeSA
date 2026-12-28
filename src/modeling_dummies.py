"""Dummy-variable encoding for severity modeling (reference categories documented below)."""

from __future__ import annotations

import pandas as pd

from modeling_missing import blank_int_dummy

# Reference categories:
#   race    -> White
#   rural   -> Urban
#   season  -> Autumn
#   day     -> Weekday
#   vehicle -> bike (non-electric)
#   weather -> Dry (only Dry/Wet coded; other weather -> blank)

SEASON_DUMMY_COLUMNS = [
    "dummy_season_spring",
    "dummy_season_summer",
    "dummy_season_winter",
]

RACE_DUMMY_COLUMNS = [
    "dummy_race_black",
    "dummy_race_asian",
    "dummy_race_other",
]

MODELING_DUMMY_COLUMNS = [
    *RACE_DUMMY_COLUMNS,
    "dummy_rural",
    *SEASON_DUMMY_COLUMNS,
    "dummy_weekend",
    "dummy_ebike",
    "dummy_wet",
]

_WET_WEATHER_VALUES = frozenset({"Dry", "Wet"})


def _present_text(series: pd.Series) -> pd.Series:
    text = series.astype("string")
    return text.notna() & text.str.strip().ne("") & text.str.lower().ne("nan")


# Source-specific iv_raceid / race codes -> harmonized race_category (White = reference in models).
# NEISS: 0=unknown, 1=White, 2=Black, 3/4/6=Other, 5=Asian
# CPSRMS: -1=unknown, 1=White, 2=Black, 3=Asian, 7=Other
_RACE_LABELS = ("White", "Black", "Asian", "Other")


def harmonized_race_category(race_id: object, source: str) -> str | None:
    """Map source-specific race codes to harmonized White / Black / Asian / Other."""
    if pd.isna(race_id):
        return None
    try:
        code = int(race_id)
    except (TypeError, ValueError):
        return None

    if source == "NEISS" and code == 0:
        return None

    if code == 1:
        return "White"
    if code == 2:
        return "Black"
    if source == "CPSRMS" and code == 3:
        return "Asian"
    if source == "NEISS" and code == 5:
        return "Asian"
    if source == "CPSRMS" and code == 7:
        return "Other"
    if source == "NEISS" and code in (3, 4, 6):
        return "Other"
    return None


def assign_race_category(df: pd.DataFrame) -> pd.DataFrame:
    """Add harmonized race_category; drop raw iv_raceid from modeling exports."""
    out = df.copy()
    if "race_category" not in out.columns:
        out["race_category"] = out.apply(
            lambda row: harmonized_race_category(
                row.get("iv_raceid"), str(row.get("dataset_origin", ""))
            ),
            axis=1,
        )
    if "iv_raceid" in out.columns:
        out = out.drop(columns=["iv_raceid"])
    return out


def add_race_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """Race dummies with White as reference; blank when race is unknown."""
    out = df.copy()
    if "race_category" in out.columns:
        categories = out["race_category"].astype("string").str.strip()
    else:
        categories = out.apply(
            lambda row: harmonized_race_category(
                row.get("iv_raceid"), str(row.get("dataset_origin", ""))
            ),
            axis=1,
        )
    race_ok = categories.notna() & categories.isin(_RACE_LABELS)
    categories = categories.str.lower()
    out["dummy_race_black"] = blank_int_dummy(race_ok, true_when=categories.eq("black"))
    out["dummy_race_asian"] = blank_int_dummy(race_ok, true_when=categories.eq("asian"))
    out["dummy_race_other"] = blank_int_dummy(race_ok, true_when=categories.eq("other"))
    return out


def add_rural_dummy(df: pd.DataFrame) -> pd.DataFrame:
    """Rural dummy with Urban as reference; blank when rural/urban is unknown."""
    out = df.copy()
    rural = out["ruralurban"].astype("string").str.strip()
    rural_ok = rural.notna() & rural.isin(["Urban", "Rural"])
    out["dummy_rural"] = blank_int_dummy(rural_ok, true_when=rural.eq("Rural"))
    return out


def add_modeling_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """Add harmonized 0/1 dummies; leave blank when the source field is missing or not applicable."""
    out = add_race_dummies(add_rural_dummy(df.copy()))

    season_ok = _present_text(out["season"])
    season = out["season"].astype(str).str.strip()
    out["dummy_season_spring"] = blank_int_dummy(season_ok, true_when=season.eq("Spring"))
    out["dummy_season_summer"] = blank_int_dummy(season_ok, true_when=season.eq("Summer"))
    out["dummy_season_winter"] = blank_int_dummy(season_ok, true_when=season.eq("Winter"))

    day_ok = _present_text(out["day_of_week"])
    day = out["day_of_week"].astype(str).str.strip()
    out["dummy_weekend"] = blank_int_dummy(day_ok, true_when=day.eq("Weekend"))

    vehicle = out["vehicle_type_narr"].astype(str).str.strip().str.lower()
    vehicle_ok = vehicle.isin(["bike", "ebike"])
    out["dummy_ebike"] = blank_int_dummy(vehicle_ok, true_when=vehicle.eq("ebike"))

    weather = out["road_condition_weather"].astype("string").str.strip()
    weather_ok = weather.notna() & weather.isin(_WET_WEATHER_VALUES)
    out["dummy_wet"] = blank_int_dummy(weather_ok, true_when=weather.eq("Wet"))

    return out
