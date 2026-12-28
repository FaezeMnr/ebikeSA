"""
Extract structured binary features from NEISS (`narr`) and CPSRMS
(`ir_incidentnarrative`) narrative text.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from prepare_combined_data import OUTPUT_PATH, build_combined

# Negative helmet cues must be checked before positive cues because
# "unhelmeted" contains "helmeted".
HELMET_NOT_USED_PAT = re.compile(
    r"(?:"
    r"no\s+he\s*l?met|no\s+helmet|unhelmet(?:ed)?|unhelm|"
    r"w/?\s*o\s+helmet|without\s+(?:a\s+)?helmet|not\s+wearing\s+(?:a\s+)?helmet|"
    r"out\s+helmet|-\s*helmet"
    r")",
    re.IGNORECASE,
)
HELMET_USED_PAT = re.compile(
    r"(?:"
    r"\+?\s*helmet|helmeted|w(?:/|\s+)helmet|wearing\s+(?:a\s+)?helmet"
    r")",
    re.IGNORECASE,
)

INTOX_PAT = re.compile(
    r"\b(?:"
    r"etoh|intox(?:icated|'d)?|alcohol|drinking|bac|bal|beer|"
    r"thc|marijuana|meth|cocaine|opiates|cannabis"
    r")\b",
    re.IGNORECASE,
)

MOPED_SCOOTER_PAT = re.compile(
    r"\b(?:moped|scooter|motorized\s+scooter|motorized\s+bicycle|motorized\s+bike)\b",
    re.IGNORECASE,
)


def narrative_text(row: pd.Series) -> str | float:
    if row.get("dataset_origin") == "NEISS":
        return row.get("narr")
    return row.get("ir_incidentnarrative")


def extract_helmet_status(narrative: str | float | None) -> float:
    if pd.isna(narrative):
        return np.nan
    s = str(narrative)
    if HELMET_NOT_USED_PAT.search(s):
        return 0.0
    if HELMET_USED_PAT.search(s):
        return 1.0
    return np.nan


def extract_intoxication_status(narrative: str | float | None) -> float:
    if pd.isna(narrative):
        return np.nan
    if INTOX_PAT.search(str(narrative)):
        return 1.0
    return 0.0


def extract_moped_scooter_type(narrative: str | float | None) -> float:
    if pd.isna(narrative):
        return np.nan
    if MOPED_SCOOTER_PAT.search(str(narrative)):
        return 1.0
    return 0.0


def add_narrative_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["full_narrative"] = out.apply(narrative_text, axis=1)
    out["helmet_used"] = out["full_narrative"].apply(extract_helmet_status)
    out["intoxication_involved"] = out["full_narrative"].apply(extract_intoxication_status)
    out["is_moped_scooter"] = out["full_narrative"].apply(extract_moped_scooter_type)
    return out


def main() -> None:
    combined = build_combined()
    enriched = add_narrative_features(combined)

    out_path = OUTPUT_PATH.parent / "combined_dataset_with_narrative_features.csv"
    enriched.to_csv(out_path, index=False)
    print(f"Saved {out_path}")

    for col in ("helmet_used", "intoxication_involved", "is_moped_scooter"):
        print(f"\n{col}:")
        print(enriched[col].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
